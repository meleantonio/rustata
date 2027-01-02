//! The smoother commands `lowess`, `lpoly`, and `kdensity`: each computes its smooth with
//! [`super::smooth`] (black-box Stata 19.5 rules documented there), optionally stores it in
//! new variables (`generate()`, `se()`), posts its `r()` results, and draws a graph unless
//! `nograph`.
//!
//! - `lowess y x`: the scatter of `y` on `x` and the lowess line (smoothed at every sample
//!   observation, in x order). `generate(newvar)` holds the smooth at each sample observation.
//! - `lpoly y x`: evaluated on `n()` (default `min(_N, 50)`, with `n(1)` also defaulting)
//!   points spanning the sample x, or at the values of `at(var)`; posts `r(degree)`,
//!   `r(ngrid)` (points with an estimate), `r(N)`, `r(bwidth)`, `r(pwidth)` (with `se()` /
//!   `ci`) and `r(kernel)`.
//! - `kdensity x`: the density on `n()` (default `min(_N, 50)`, with `n(<=1)` also defaulting)
//!   points spanning `[min - h, max + h]` or at the non-missing values of `at(var)`; supports
//!   `[aw]` and `[fw]` weights and all 8 kernels; posts `r(scale)` (`1 /` the sum of the
//!   densities), `r(n)`, `r(bwidth)` and `r(kernel)`. `normal` overlays the normal density of
//!   the sample (disallowed with `at()`).

use std::fmt::Write as _;

use super::smooth::{self, Kernel, LowessOptions};
use super::*;
use crate::commands::SelectedRows;
use crate::dataset::{ColumnData, PackedCol, PackedDouble, StataVariable};
use crate::estimation::autocorrelation::{LagSums, Series};
use crate::session::StataMissing;
use crate::session::inner_sorts::Run;
use std::cell::LazyCell;

/// Default `n()` / grid cap of `lpoly` and `kdensity`: `min(_N, 50)`.
const GRID_CAP: usize = 50;

/// Weight kind accepted by `lpoly` (`[aweight]` and `[fweight]`; bare `[weight]` defaults to
/// `[fweight]`, while `[pweight]` / `[iweight]` return `r(101)` — black-box Stata 19.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LpolyWeight {
    Unweighted,
    Aweight,
    Fweight,
}

/// `(rows: Vec<(row_idx, x, y, w_eff)>, n_eff)` for `lpoly`.
pub(super) type WeightedLpolySample = (Vec<(usize, f64, f64, f64)>, f64);

/// Evaluate and normalize an `lpoly` sample `(row, x, y, w_eff)` plus `N_eff` (`r(N)`).
///
/// Black-box Stata 19.5 validates weights over all `if`/`in`-selected rows (even where `x` or
/// `y` is missing: negative weights -> `r(402)`, non-integer fweights -> `r(401)`), drops zero
/// or missing weights from the estimation sample, checks `rows >= 2` (even when one row has
/// `fw > 1`), scales `[aweight]` to sum to `rows.len()`, and leaves `[fweight]` unscaled so
/// `N_eff = sum(fw)`.
fn build_lpoly_weighted_sample(
    session: &StataSession,
    y: &str,
    x: &str,
    mask: &[bool],
    weight: Option<&(String, String)>,
) -> Result<WeightedLpolySample, SessionError> {
    let rows = SelectedRows::Flags(mask, 0);
    let weights = LpolyWeights::new(session, weight)?;
    weights.check(rows.clone())?;
    let (x, y) = (numeric_column(session, x)?, numeric_column(session, y)?);
    Ok(weights.sample(&x, &y, rows))
}

/// The weights of `lpoly`, one for each row of the data.
pub(super) struct LpolyWeights {
    kind: LpolyWeight,
    values: Option<Vec<Option<f64>>>,
}

impl LpolyWeights {
    pub(super) fn new(
        session: &StataSession,
        weight: Option<&(String, String)>,
    ) -> Result<Self, SessionError> {
        let Some((kind, exp)) = weight else {
            let (kind, values) = (LpolyWeight::Unweighted, None);
            return Ok(Self { kind, values });
        };
        let kind = match kind.as_str() {
            "aw" | "aweight" => LpolyWeight::Aweight,
            "fw" | "fweight" | "w" | "weight" => LpolyWeight::Fweight,
            "pw" | "pweight" => {
                return Err(SessionError::runtime(101, "pweights not allowed"));
            }
            "iw" | "iweight" => {
                return Err(SessionError::runtime(101, "iweights not allowed"));
            }
            _ => {
                return Err(SessionError::runtime(101, "weights not allowed"));
            }
        };
        let values = Some(eval_weight_column(session, exp)?);
        Ok(Self { kind, values })
    }

    /// The weights of `rows` have to be allowed.
    pub(super) fn check(&self, rows: impl Iterator<Item = usize>) -> Result<(), SessionError> {
        let Some(values) = &self.values else {
            return Ok(());
        };
        for w in rows.filter_map(|r| values.get(r).copied().flatten()) {
            if w < 0.0 {
                return Err(SessionError::runtime(402, "negative weights encountered"));
            }
            if self.kind == LpolyWeight::Fweight && w.fract() != 0.0 {
                return Err(SessionError::runtime(
                    401,
                    "may not use noninteger frequency weights",
                ));
            }
        }
        Ok(())
    }

    /// The sample in `rows`, which are in the order of the data.
    pub(super) fn sample(
        &self,
        x: &[Option<f64>],
        y: &[Option<f64>],
        rows: impl Iterator<Item = usize>,
    ) -> WeightedLpolySample {
        let mut raw: Vec<(usize, f64, f64, f64)> = Vec::new();
        let mut sum_w = 0.0f64;
        for r in rows {
            let (Some(xv), Some(yv)) = (x[r], y[r]) else {
                continue;
            };
            let w = match &self.values {
                None => 1.0,
                Some(values) => match values.get(r).copied().flatten() {
                    Some(v) if v > 0.0 => v,
                    _ => continue,
                },
            };
            sum_w += w;
            raw.push((r, xv, yv, w));
        }
        let n_eff = match self.kind {
            LpolyWeight::Unweighted => raw.len() as f64,
            LpolyWeight::Fweight => sum_w,
            LpolyWeight::Aweight => {
                if !raw.is_empty() && sum_w > 0.0 {
                    let scale = raw.len() as f64 / sum_w;
                    for row in &mut raw {
                        row.3 *= scale;
                    }
                }
                raw.len() as f64
            }
        };
        (raw, n_eff)
    }
}

/// `varlist [if] [in]` of an unweighted smoother (`lowess`): rejects any weights with `r(101)`.
fn parse_sample(
    session: &StataSession,
    main: &str,
    nvars: usize,
) -> Result<(Vec<String>, Vec<bool>), SessionError> {
    let main = super::split_weight_disallowed(main)?;
    let (varlist, if_expr, in_range) = extract_if_in(&main)?;
    let vars = resolve_varlist(session.dataset(), &varlist, false)?;
    if vars.len() < nvars {
        return Err(too_few_variables());
    }
    if vars.len() > nvars {
        return Err(too_many_variables());
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    Ok((vars, mask))
}

/// `(row, x, y)` of the selected rows where both `x` and `y` are non-missing, in data order.
fn pairs(
    session: &StataSession,
    y: &str,
    x: &str,
    mask: &[bool],
) -> Result<Vec<(usize, f64, f64)>, SessionError> {
    let (xc, yc) = (numeric_column(session, x)?, numeric_column(session, y)?);
    Ok((0..mask.len())
        .filter(|&r| mask[r])
        .filter_map(|r| Some((r, xc[r]?, yc[r]?)))
        .collect())
}

/// New variable names of `generate()`/`se()` (`r(110)` when one exists, `r(198)` when invalid).
fn new_names(session: &StataSession, arg: Option<&str>) -> Result<Vec<String>, SessionError> {
    let names: Vec<String> = arg
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_string)
        .collect();
    for name in &names {
        if !crate::runtime::source::is_valid_stata_name(name) {
            return Err(SessionError::runtime(198, format!("{name} invalid name")));
        }
        if session.dataset().variable(name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("{name} already defined"),
            ));
        }
    }
    Ok(names)
}

/// A new double variable `name` holding `values` (missing elsewhere).
fn add_double(
    session: &mut StataSession,
    name: &str,
    values: &[Option<f64>],
    label: Option<String>,
) -> Result<(), SessionError> {
    let n_obs = session.dataset().n_obs();
    let data: PackedCol<PackedDouble> = (0..n_obs)
        .map(|r| match values.get(r).copied().flatten() {
            Some(v) => PackedDouble::from_f64_lossy(v),
            None => PackedDouble::MISSING_DOT,
        })
        .collect();
    let mut var = StataVariable::new(name.to_string(), ColumnData::Double(data));
    var.label = label;
    session.dataset_mut().add_variable(var)?;
    Ok(())
}

/// `%9.0g`-style text of a bandwidth in a graph note (`.8`, `1.2345`).
fn note_number(v: f64) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    let s = s
        .strip_prefix("0.")
        .map_or_else(|| s.to_string(), |t| format!(".{t}"));
    s.strip_prefix("-0.")
        .map_or(s.clone(), |t| format!("-.{t}"))
}

/// An option of a smoother for the whole graph (`title()`, `saving()`, `name()`, ...), or for the
/// look of its plots, which is ignored.
fn take_graph_option(gopts: &mut GraphOptions, opt: &ParsedOption) -> Result<(), SessionError> {
    refuse_by(opt)?;
    if gopts.take_addplot(opt)? || gopts.take(opt, true)? {
        return Ok(());
    }
    let n = opt.name.as_str();
    let is_plot_option = match &opt.arg {
        None => is_plot_flag(n),
        Some(_) => n == "recast" || is_plot_style(opt),
    };
    if !is_plot_option {
        return Err(SessionError::option_not_allowed(&opt.name));
    }
    gopts.ignored.push(opt.name.clone());
    Ok(())
}

fn scatter_layer(points: Vec<(f64, f64)>, label: String, slot: u8) -> PlotLayer {
    PlotLayer::Scatter {
        label: Some(label),
        points,
        panel: None,
        style: LayerStyle::default(),
        palette_slot: Some(slot),
    }
}

fn line_layer(points: Vec<(f64, f64)>, label: String, slot: u8) -> PlotLayer {
    PlotLayer::Line {
        label: Some(label),
        points,
        panel: None,
        style: LayerStyle::default(),
        palette_slot: Some(slot),
    }
}

/// Finish a smoother graph: titles, legend, and recording.
fn finish_graph(
    session: &mut StataSession,
    mut spec: PlotSpec,
    mut gopts: GraphOptions,
    quiet_legend: bool,
    defaults: (String, String),
    default_title: &str,
    default_note: String,
) -> Result<(), SessionError> {
    let labels: Vec<String> = spec.layers.iter().map(marginsplot::layer_label).collect();
    let shown = (1..=labels.len()).collect();
    finish_layers(
        session,
        &mut spec,
        &mut gopts,
        labels,
        shown,
        quiet_legend,
        true,
    )?;
    apply_graph_options(
        session,
        &mut spec,
        &gopts,
        Some(defaults.0),
        Some(defaults.1),
    )?;
    if gopts.title.is_none() {
        spec.title = Some(default_title.to_string());
    }
    if gopts.note.is_none() {
        spec.note = Some(default_note);
    }
    record_plot(session, spec, gopts.target())
}

// =============================================================================================
// lowess
// =============================================================================================

/// `lowess yvar xvar [if] [in] [, mean noweight bwidth(#) logit adjust generate(newvar)
/// nograph title() saving() name() ...]`.
pub fn exec_lowess(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let command = format!("lowess {}", rest.trim());
    let (main, opts_raw) = split_options(rest);
    let (vars, mask) = parse_sample(session, main, 2)?;
    let (y, x) = (vars[0].clone(), vars[1].clone());
    let mut opts = LowessOptions::default();
    let mut generate: Vec<String> = Vec::new();
    let mut nograph = false;
    let (mut gopts, mut markers) = (GraphOptions::default(), MarkerOptions::default());
    for opt in graph_options(opts_raw)? {
        let n = opt.name.as_str();
        if matches!(n, "m" | "s" | "so" | "sor") && opt.arg.is_none() {
            opts.mean |= n == "m";
        } else if markers.take(session, &opt, true)? || matches!(n, "g" | "ge") {
            // Black-box Stata 19.5: `g(x)` makes no variable.
        } else if opt_is(n, "bwidth", 2) {
            let text = opt.arg.as_deref().unwrap_or("").trim();
            if text.is_empty() {
                return Err(SessionError::runtime(198, "option bwidth() invalid"));
            }
            // Black-box Stata 19.5: `bwidth()` outside the open interval (0, 1) (including 0,
            // 1, negative, `.`, or non-numeric) silently defaults to 0.8.
            opts.bwidth = text
                .parse::<f64>()
                .ok()
                .map_or(0.8, smooth::normalize_lowess_bwidth);
        } else if opt_is(n, "mean", 1) {
            opts.mean = true;
        } else if opt_is(n, "noweight", 3) {
            opts.noweight = true;
        } else if opt_is(n, "logit", 2) {
            opts.logit = true;
        } else if opt_is(n, "adjust", 1) {
            opts.adjust = true;
        } else if opt_is(n, "generate", 3) {
            generate = new_names(session, opt.arg.as_deref())?;
            if generate.len() != 1 {
                return Err(SessionError::runtime(
                    198,
                    "generate() requires one new variable",
                ));
            }
        } else if opt_is(n, "nograph", 3) {
            nograph = true;
        } else if opt_is(n, "lineopts", 5) || opt_is(n, "rlopts", 4) {
        } else if n == "by" && opt.is_given() && !opt.is_blank() {
            return Err(not_yet("lowess", "by()"));
        } else {
            take_graph_option(&mut gopts, &opt)?;
        }
    }
    let mut sample = pairs(session, &y, &x, &mask)?;
    if sample.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let scatter: Vec<(f64, f64)> = sample.iter().map(|&(_, x, y)| (x, y)).collect();
    let scatter_rows: Vec<usize> = sample.iter().map(|&(row, ..)| row).collect();
    if !Run::of(sample.iter().map(|p| p.1)).rises {
        session.skip_sort((sample.len() - 1) / 2);
    }
    sample.sort_by(|a, b| a.1.total_cmp(&b.1));
    let sorted: Vec<(f64, f64)> = sample.iter().map(|&(_, x, y)| (x, y)).collect();
    let smoothed = smooth::lowess(&sorted, opts, session.processors());
    if !nograph {
        (gopts.axis_vars).extend([(0, Some(x.clone())), (1, Some(y.clone()))]);
        gopts.draw_added(session, 2)?;
    }
    if let Some(name) = generate.first() {
        let mut values = vec![None; session.dataset().n_obs()];
        for (&(row, _, _), &v) in sample.iter().zip(&smoothed) {
            values[row] = Some(v);
        }
        let label = format!("lowess {y} {x}");
        add_double(session, name, &values, Some(label))?;
    }
    if nograph {
        return Ok(());
    }
    let line: Vec<(f64, f64)> = sorted
        .iter()
        .zip(&smoothed)
        .filter(|(_, v)| v.is_finite())
        .map(|(p, v)| (p.0, *v))
        .collect();
    let mut spec = PlotSpec::new("", PlotKind::Twoway);
    spec.command = Some(command);
    spec.layers
        .push(scatter_layer(scatter, var_label(session, &y), 0));
    markers.mark(session, &mut spec, 0, scatter_rows.into_iter())?;
    let label = format!("lowess: {}", var_label(session, &y));
    spec.layers.push(line_layer(line, label, 1));
    spec.metadata.insert(
        "lowess".into(),
        json!({
            "y": y, "x": x, "N": sample.len(), "bwidth": opts.bwidth, "mean": opts.mean,
            "noweight": opts.noweight, "logit": opts.logit, "adjust": opts.adjust,
        }),
    );
    let defaults = (var_label(session, &x), var_label(session, &y));
    let note = format!("bandwidth = {}", note_number(opts.bwidth));
    finish_graph(
        session,
        spec,
        gopts,
        true,
        defaults,
        "Lowess smoother",
        note,
    )
}

// =============================================================================================
// lpoly
// =============================================================================================

/// The options of `lpoly` of which only the first counts, besides `level()`.
const LPOLY_ONCE: [(&str, usize); 9] = [
    ("at", 2),
    ("bwidth", 2),
    ("degree", 3),
    ("generate", 3),
    ("kernel", 1),
    ("n", 1),
    ("pwidth", 2),
    ("se", 2),
    ("var", 1),
];

/// `bwidth()` and `var()` of `lpoly`: one number, or a variable with a number for each point.
enum PointValues {
    One(f64),
    Variable(String),
    Each(Vec<Option<f64>>),
}

impl PointValues {
    /// The argument of `opt`; an empty one is as if the option was not there.
    fn parse(opt: &ParsedOption) -> Result<Option<Self>, SessionError> {
        let arg = unquote_stata_string(opt.arg.as_deref().unwrap_or("").trim())?;
        if arg.is_empty() {
            return Ok(None);
        }
        let arg = arg.trim();
        if arg.is_empty() {
            let text = format!("option {}() invalid", opt.name);
            return Err(SessionError::runtime(102, text));
        }
        let is_name = |c: char| c.is_alphabetic() || c == '_';
        if arg.starts_with(is_name) {
            return Ok(Some(Self::Variable(arg.to_string())));
        }
        let number = ParsedOption {
            arg: Some(arg.to_string()),
            ..opt.clone()
        };
        parse_positive(&number).map(|v| Some(Self::One(v)))
    }

    /// Look up the variable. Black-box Stata 19.5: it needs `at()`, several are r(499), texts and
    /// numbers without `at()` are r(198).
    fn find(self, session: &StataSession, name: &str, has_at: bool) -> Result<Self, SessionError> {
        let Self::Variable(names) = self else {
            return Ok(self);
        };
        if names.contains(['.', '(']) {
            let text = format!("option {name}() invalid");
            return Err(SessionError::runtime(101, text));
        }
        if let Some(at) = names.find(['*', '?', '~', '-']) {
            let text = format!("variable {} not found", &names[..=at]);
            return Err(SessionError::runtime(111, text));
        }
        let vars = resolve_varlist(session.dataset(), &names, false)?;
        match (vars.as_slice(), numeric_column(session, &vars[0])) {
            ([_], Ok(values)) if has_at => Ok(Self::Each(values)),
            ([_], _) => {
                let text = format!("{name}() requires a number, or a numeric variable and at()");
                Err(SessionError::runtime(198, text))
            }
            _ => Err(SessionError::runtime(499, format!("{name}() invalid"))),
        }
    }

    /// The value at row `row`.
    fn at(&self, row: usize) -> Option<f64> {
        match self {
            Self::One(v) => Some(*v),
            Self::Variable(_) => None,
            Self::Each(values) => values[row],
        }
    }
}

fn two_kernels() -> SessionError {
    SessionError::runtime(198, "only one kernel may be specified")
}

/// `lpoly yvar xvar [if] [in] [weight] [, kernel() bwidth(#|var) degree(#) n(#) at(var)
/// generate([newvar_x] newvar_s) se(newvar) pwidth(#) var(#|var) nograph noscatter ci level(#)
/// ...]`.
#[allow(clippy::too_many_lines)]
pub fn exec_lpoly(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let command = format!("lpoly {}", rest.trim());
    let (main, opts_raw) = split_options(rest);
    let (main_noweight, weight) = split_weight(main)?;
    // Reject disallowed weight types early before resolving options, matching Stata 19.5.
    if let Some((kind, _)) = &weight {
        match kind.as_str() {
            "aw" | "aweight" | "fw" | "fweight" | "w" | "weight" => {}
            "pw" | "pweight" => {
                return Err(SessionError::runtime(101, "pweights not allowed"));
            }
            "iw" | "iweight" => {
                return Err(SessionError::runtime(101, "iweights not allowed"));
            }
            _ => {
                return Err(SessionError::runtime(101, "weights not allowed"));
            }
        }
    }
    let (varlist, if_expr, in_range) = extract_if_in(&main_noweight)?;
    let vars = resolve_varlist(session.dataset(), &varlist, false)?;
    if vars.len() < 2 {
        return Err(too_few_variables());
    }
    if vars.len() > 2 {
        return Err(too_many_variables());
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let (y, x) = (vars[0].clone(), vars[1].clone());
    let mut kernel = Kernel::Epanechnikov;
    let (mut bwidth, mut variance): (Option<PointValues>, Option<PointValues>) = (None, None);
    let mut degree = 0usize;
    let mut n_grid: Option<usize> = None;
    let mut at: Option<String> = None;
    let mut generate: Vec<String> = Vec::new();
    let mut se_name: Option<String> = None;
    let mut pwidth: Option<f64> = None;
    let mut nograph = false;
    let mut noscatter = false;
    let mut ci = false;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let (mut gopts, mut markers) = (GraphOptions::default(), MarkerOptions::default());
    let (mut seen, mut repeated): (Vec<&str>, Option<String>) = (Vec::new(), None);
    let mut word_kernel: Option<Kernel> = None;
    for opt in graph_options(opts_raw)? {
        let n = opt.name.as_str();
        let mut once = LPOLY_ONCE.iter().filter(|of| opt_is(n, of.0, of.1));
        let is_level = crate::estimation::result::is_level_option(n);
        let once = once.next().map(|of| of.0).or(is_level.then_some("level"));
        if let Some(name) = once.filter(|_| opt.arg.is_some()) {
            if seen.contains(&name) {
                repeated = Some(opt.name.clone());
                continue;
            }
            seen.push(name);
        }
        if markers.take(session, &opt, true)? || matches!(n, "g" | "ge") {
        } else if opt_is(n, "kernel", 1) {
            kernel = parse_kernel(&opt)?;
        } else if let Some(word) = Kernel::parse(n).filter(|_| opt.arg.is_none()) {
            match word_kernel.replace(word) {
                // Black-box Stata 19.5: the same word again is like any other repeated option.
                Some(before) if before == word => repeated = Some(opt.name.clone()),
                Some(_) => return Err(two_kernels()),
                None => {}
            }
        } else if opt_is(n, "bwidth", 2) && opt.arg.is_some() {
            bwidth = PointValues::parse(&opt)?;
        } else if opt_is(n, "var", 1) && opt.arg.is_some() {
            variance = PointValues::parse(&opt)?;
        } else if opt_is(n, "adoonly", 3) {
            // Black-box Stata 19.5: the same numbers.
        } else if opt_is(n, "degree", 3) {
            degree = parse_degree(&opt)?;
        } else if n == "n" {
            n_grid = Some(parse_count(&opt)?);
        } else if n == "at" {
            let word = opt.arg.as_deref().unwrap_or("").trim();
            let v = resolve_varlist(session.dataset(), word, false)?;
            match v.as_slice() {
                [one] => at = Some(one.clone()),
                _ => return Err(SessionError::runtime(198, "at() requires one variable")),
            }
        } else if opt_is(n, "generate", 3) {
            generate = new_names(session, opt.arg.as_deref())?;
        } else if n == "se" {
            let names = new_names(session, opt.arg.as_deref())?;
            match names.as_slice() {
                [one] => se_name = Some(one.clone()),
                _ => return Err(SessionError::runtime(198, "se() requires one new variable")),
            }
        } else if n == "plot" {
            return Err(SessionError::option_not_allowed(n));
        } else if opt_is(n, "pwidth", 2) {
            pwidth = Some(parse_positive(&opt)?);
        } else if opt_is(n, "nograph", 4) {
            nograph = true;
        } else if opt_is(n, "noscatter", 4) {
            noscatter = true;
        } else if n == "ci" {
            ci = true;
        } else if crate::estimation::result::is_level_option(n) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if opt_is(n, "lineopts", 5) || opt_is(n, "ciopts", 4) {
        } else {
            take_graph_option(&mut gopts, &opt)?;
        }
    }
    // Black-box Stata 19.5: a second one goes to the graph, which does not know it.
    if let Some(name) = repeated.filter(|_| !nograph) {
        return Err(SessionError::option_not_allowed(&name));
    }
    if let Some(word) = word_kernel {
        if seen.contains(&"kernel") {
            return Err(two_kernels());
        }
        kernel = word;
    }
    match (at.is_some(), generate.len()) {
        (_, 0) | (true, 1) | (false, 2) => {}
        _ => {
            return Err(SessionError::runtime(
                198,
                "generate() requires newvar_x newvar_s (newvar_s with at())",
            ));
        }
    }
    if se_name.is_some() && generate.is_empty() {
        return Err(SessionError::runtime(
            198,
            "option se() requires generate()",
        ));
    }
    let (sample, n_eff) = build_lpoly_weighted_sample(session, &y, &x, &mask, weight.as_ref())?;
    if sample.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if sample.len() < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let find = |values: Option<PointValues>, name| {
        let values = values.map(|values| values.find(session, name, at.is_some()));
        values.transpose()
    };
    let (widths, variances) = (find(bwidth, "bwidth")?, find(variance, "var")?);
    let mut kept = vec![false; session.dataset().n_obs()];
    sample.iter().for_each(|&(row, ..)| kept[row] = true);
    session.count_lpoly_sorts(&kept, &x);
    if !nograph {
        // Of each line.
        let points = GRID_CAP.min(session.dataset().n_obs());
        session.skip_sort((1 + usize::from(ci)) * ((points - 1) / 2));
    }
    let pts: Vec<(f64, f64, f64)> = sample.iter().map(|&(_, x, y, w)| (x, y, w)).collect();
    let rule_of_thumb =
        LazyCell::new(|| smooth::lpoly_rot_bandwidth_weighted(&pts, degree, kernel));
    let n_obs = session.dataset().n_obs();
    // Evaluation points: `(row to store at, x0)`.
    let mut grid: Vec<(usize, f64)> = match &at {
        Some(var) => {
            let col = numeric_column(session, var)?;
            (0..n_obs).filter_map(|r| col[r].map(|v| (r, v))).collect()
        }
        None => {
            // Black-box Stata 19.5: `n(1)` defaults to `min(_N, 50)`; `n >= 2` is capped at `_N`.
            let n = match n_grid {
                Some(k) if k >= 2 => k.min(n_obs),
                _ => GRID_CAP.min(n_obs),
            };
            let lo = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
            let hi = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
            linspace(lo, hi, n).into_iter().enumerate().collect()
        }
    };
    // Black-box Stata 19.5: a point without a bandwidth or a variance has no estimate either.
    for (name, values) in [("bwidth", &widths), ("var", &variances)] {
        let Some(values) = values else { continue };
        let is_wrong = |&(row, _): &(usize, f64)| values.at(row).is_some_and(|v| v <= 0.0);
        if grid.iter().any(is_wrong) {
            let text = format!("{name}() must be positive at every point");
            return Err(SessionError::runtime(499, text));
        }
        grid.retain(|&(row, _)| values.at(row).is_some());
    }
    if grid.is_empty() {
        return Err(SessionError::runtime(3301, "no point to smooth at"));
    }
    // One bandwidth for all points, if they have the same, and the one in `r(bwidth)`.
    let (h_opt, h_shown): (Option<f64>, Option<f64>) = match &widths {
        Some(widths) => {
            let of_points = || grid.iter().filter_map(|&(row, _)| widths.at(row));
            let first = of_points().next();
            // Black-box Stata 19.5: it is there if `reldif()` of the mean and the first is below
            // 1e-12, also where differences cancel out.
            let mean = of_points().sum::<f64>() / grid.len() as f64;
            let is_mean = |h: &f64| (mean - h).abs() / (h.abs() + 1.0) < 1e-12;
            let same = first.filter(|&h| of_points().all(|other| other == h));
            (same, first.filter(is_mean))
        }
        None => (*rule_of_thumb, *rule_of_thumb),
    };
    let want_se = se_name.is_some() || ci;
    let has_pilot = want_se || variances.is_some() || pwidth.is_some();
    let pw_opt: Option<f64> = if has_pilot {
        pwidth.or_else(|| rule_of_thumb.map(smooth::default_pilot_width))
    } else {
        None
    };
    let pilot = want_se.then(|| pw_opt.unwrap_or(f64::NAN));
    let threads = session.processors();
    let fits = if variances.is_none() && (widths.is_none() || h_opt.is_some()) {
        let xs: Vec<f64> = grid.iter().map(|&(_, x0)| x0).collect();
        let h = h_opt.unwrap_or(f64::NAN);
        smooth::lpoly_at_all(&pts, &xs, (h, pilot), degree, kernel, threads)
    } else {
        let value = |values: &Option<PointValues>, row| values.as_ref()?.at(row);
        let point = |&(row, x): &(usize, f64)| smooth::LocalPoint {
            x,
            h: value(&widths, row).or(h_opt).unwrap_or(f64::NAN),
            variance: value(&variances, row),
        };
        let points: Vec<_> = grid.iter().map(point).collect();
        smooth::lpoly_at_points(&pts, &points, pilot, degree, kernel, threads)
    };
    let (estimates, ses): (Vec<Option<f64>>, Vec<Option<f64>>) = fits.into_iter().unzip();
    let ngrid = estimates.iter().filter(|e| e.is_some()).count();
    if !nograph {
        // Black-box Stata 19.5: without the points as the first plot, the numbers are computed.
        if !noscatter && !ci {
            (gopts.axis_vars).extend([(0, Some(x.clone())), (1, Some(y.clone()))]);
        }
        gopts.draw_added(session, 1 + usize::from(!noscatter))?;
    }

    // New variables.
    let store = |values: &[Option<f64>]| -> Vec<Option<f64>> {
        let mut out = vec![None; n_obs];
        for (&(row, _), v) in grid.iter().zip(values) {
            if row < n_obs {
                out[row] = *v;
            }
        }
        out
    };
    let ylabel = var_label(session, &y);
    if generate.len() == 2 {
        let xs: Vec<Option<f64>> = grid.iter().map(|&(_, x0)| Some(x0)).collect();
        add_double(
            session,
            &generate[0],
            &store(&xs),
            Some("lpoly smoothing grid".to_string()),
        )?;
    }
    if let Some(name) = generate.last() {
        add_double(
            session,
            name,
            &store(&estimates),
            Some(format!("lpoly smooth: {ylabel}")),
        )?;
    }
    if let Some(name) = &se_name {
        add_double(session, name, &store(&ses), Some("lpoly SEs".to_string()))?;
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("degree", StataScalar::from_f64(degree as f64));
    r.set_scalar("ngrid", StataScalar::from_f64(ngrid as f64));
    r.set_scalar("N", StataScalar::from_f64(n_eff));
    let or_missing = |v: Option<f64>| {
        v.map_or(
            StataScalar::Missing(StataMissing::Dot),
            StataScalar::from_f64,
        )
    };
    // Black-box Stata 19.5: without a rule of thumb it is there, and missing.
    if widths.is_none() || h_shown.is_some() {
        r.set_scalar("bwidth", or_missing(h_shown));
    }
    if has_pilot {
        r.set_scalar("pwidth", or_missing(pw_opt));
    }
    r.set_macro("kernel", kernel.name());
    if nograph {
        return Ok(());
    }

    let mut spec = PlotSpec::new("", PlotKind::Twoway);
    spec.command = Some(command);
    let mut slot = 0u8;
    if !noscatter {
        let scatter: Vec<(f64, f64)> = sample.iter().map(|&(_, x, y, _)| (x, y)).collect();
        spec.layers.push(scatter_layer(scatter, ylabel.clone(), 0));
        markers.mark(session, &mut spec, 0, sample.iter().map(|&(row, ..)| row))?;
        slot = 1;
    }
    let mut curve: Vec<(usize, f64, f64)> = grid
        .iter()
        .zip(&estimates)
        .enumerate()
        .filter_map(|(i, (&(_, x0), e))| e.map(|v| (i, x0, v)))
        .collect();
    curve.sort_by(|a, b| a.1.total_cmp(&b.1));
    // Black-box Stata 19.5: unlike that of `twoway lpoly`, the line has a gap where there is no
    // estimate on the grid.
    let starts_of = |places: &[usize]| -> Vec<usize> {
        let is_new = |&k: &usize| at.is_none() && places[k] > places[k - 1] + 1;
        (1..places.len()).filter(is_new).collect()
    };
    let starts = starts_of(&curve.iter().map(|&(i, ..)| i).collect::<Vec<_>>());
    let mut gaps = serde_json::Map::new();
    if ci {
        let z = smooth::z_critical(level);
        let of_point =
            |&(i, x0, v): &(usize, f64, f64)| ses[i].map(|s| (i, (x0, v - z * s, v + z * s)));
        let (places, band): (Vec<usize>, Vec<_>) = curve.iter().filter_map(of_point).unzip();
        gaps.insert(spec.layers.len().to_string(), json!(starts_of(&places)));
        spec.layers.push(PlotLayer::Rarea {
            label: Some(format!("{}% CI", fmt_level(level))),
            intervals: band,
            panel: None,
            style: LayerStyle::default(),
            palette_slot: Some(slot),
        });
    }
    let line: Vec<(f64, f64)> = curve.iter().map(|&(_, x0, v)| (x0, v)).collect();
    gaps.insert(spec.layers.len().to_string(), json!(starts));
    spec.layers
        .push(line_layer(line, "lpoly smooth".to_string(), slot));
    if gaps.values().any(|starts| *starts != json!([])) {
        spec.metadata.insert("subpath_starts".into(), gaps.into());
    }
    let mut meta = json!({
        "y": y, "x": x, "N": n_eff, "degree": degree, "kernel": kernel.name(),
        "ngrid": ngrid,
    });
    if let Some(bv) = h_shown {
        meta["bwidth"] = json!(bv);
    }
    if want_se {
        if let Some(pv) = pw_opt {
            meta["pwidth"] = json!(pv);
        }
        meta["level"] = json!(level);
    }
    spec.metadata.insert("lpoly".into(), meta);
    let defaults = (var_label(session, &x), ylabel);
    let bw_text = h_opt.map_or_else(|| ".".to_string(), note_number);
    let note = format!(
        "kernel = {}, degree = {degree}, bandwidth = {bw_text}",
        kernel.name(),
    );
    finish_graph(
        session,
        spec,
        gopts,
        !ci,
        defaults,
        "Local polynomial smooth",
        note,
    )
}

// =============================================================================================
// kdensity
// =============================================================================================

/// Whether `kdensity rest` runs through the unified handler here: always `true` so both
/// grid-evaluated and `at()`-evaluated `kdensity` share all 8 kernels, `generate()`, `n()`,
/// weights, and `N <= 1` validation.
#[must_use]
pub fn kdensity_draws_graph(_rest: &str) -> bool {
    true
}

/// Weight kind accepted by `kdensity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KdensityWeight {
    Unweighted,
    Aweight,
    Fweight,
    Iweight,
}

/// Evaluate a weight expression across dataset rows (`Some(v)` = finite, `None` = missing).
pub(super) fn eval_weight_column(
    session: &StataSession,
    exp: &str,
) -> Result<Vec<Option<f64>>, SessionError> {
    let trimmed = exp.trim();
    if let Ok(vars) = resolve_varlist(session.dataset(), trimmed, false)
        && vars.len() == 1
    {
        return numeric_column(session, &vars[0]);
    }
    let expr = parse_expr(trimmed)?;
    let n_obs = session.dataset().n_obs();
    let mut out = Vec::with_capacity(n_obs);
    for r in 0..n_obs {
        match eval_expr(&expr, session, Some(r))? {
            StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() => out.push(Some(v)),
            StataValue::Numeric(_) => out.push(None),
            _ => return Err(SessionError::runtime(109, "type mismatch")),
        }
    }
    Ok(out)
}

/// Parse `kdensity`'s `n(#)` option (black-box Stata 19.5): must be a finite integer (`r(198)`
/// otherwise); values `<= 1` silently default to `min(_N, 50)` (`Ok(None)`).
fn parse_kdensity_n(opt: &ParsedOption) -> Result<Option<usize>, SessionError> {
    let v = parse_number(opt)?;
    if v.fract() != 0.0 || v > 1e7 {
        return Err(SessionError::runtime(198, "n() invalid"));
    }
    if v < 2.0 {
        Ok(None)
    } else {
        Ok(Some(v as usize))
    }
}

/// `kdensity varname [if] [in] [weight] [, kernel() bwidth(#) n(#) at(var)
/// generate([newvar_x] newvar_d) nograph normal title() saving() name() ...]`.
#[allow(clippy::too_many_lines)]
pub fn exec_kdensity_graph(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let command = format!("kdensity {}", rest.trim());
    let (main, opts_raw) = split_options(rest);
    let (main, weight) = split_weight(main)?;
    let (wkind, wcol): (KdensityWeight, Option<Vec<Option<f64>>>) = match &weight {
        None => (KdensityWeight::Unweighted, None),
        Some((kind, exp)) => match kind.as_str() {
            "aw" | "aweight" | "w" | "weight" => (
                KdensityWeight::Aweight,
                Some(eval_weight_column(session, exp)?),
            ),
            "fw" | "fweight" => (
                KdensityWeight::Fweight,
                Some(eval_weight_column(session, exp)?),
            ),
            "iw" | "iweight" => (
                KdensityWeight::Iweight,
                Some(eval_weight_column(session, exp)?),
            ),
            "pw" | "pweight" => {
                return Err(SessionError::runtime(101, "pweights not allowed"));
            }
            _ => return Err(not_yet("kdensity", &format!("[{kind}={exp}]"))),
        },
    };
    let (varlist, if_expr, in_range) = extract_if_in(&main)?;
    let vars = resolve_varlist(session.dataset(), &varlist, false)?;
    if vars.is_empty() {
        return Err(too_few_variables());
    }
    if vars.len() > 1 {
        return Err(too_many_variables());
    }
    let var = vars[0].clone();
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    let mut kernel = Kernel::Epanechnikov;
    let mut bwidth: Option<f64> = None;
    let mut n_grid: Option<usize> = None;
    let mut saw_n = false;
    let mut at: Option<String> = None;
    let mut generate: Vec<String> = Vec::new();
    let mut nograph = false;
    let mut normal = false;
    let mut gopts = GraphOptions::default();
    let [mut own, mut of_normal] = [(); 2].map(|()| colors::ColorOptions::default());
    for opt in graph_options(opts_raw)? {
        let n = opt.name.as_str();
        // There are no markers.
        if MarkerOptions::default().take(session, &opt, true)? {
        } else if opt_is(n, "kernel", 1) {
            kernel = parse_kernel(&opt)?;
        } else if opt_is(n, "bwidth", 2) || n == "width" || n == "w" {
            bwidth = Some(parse_positive(&opt)?);
        } else if n == "n" {
            saw_n = true;
            n_grid = parse_kdensity_n(&opt)?;
        } else if n == "at" {
            let word = opt.arg.as_deref().unwrap_or("").trim();
            let v = resolve_varlist(session.dataset(), word, false)?;
            match v.as_slice() {
                [one] => at = Some(one.clone()),
                _ => return Err(SessionError::runtime(198, "at() requires one variable")),
            }
        } else if opt_is(n, "generate", 1) {
            generate = new_names(session, opt.arg.as_deref())?;
        } else if opt_is(n, "nograph", 4) {
            nograph = true;
        } else if opt_is(n, "normal", 3) {
            normal = true;
        } else if opt_is(n, "student", 3) {
            return Err(not_yet("kdensity", "student()"));
        } else if opt_is(n, "epanechnikov", 2) && opt.arg.is_none() {
            kernel = Kernel::Epanechnikov;
        } else if n == "epan2" && opt.arg.is_none() {
            kernel = Kernel::Epan2;
        } else if opt_is(n, "biweight", 2) && opt.arg.is_none() {
            kernel = Kernel::Biweight;
        } else if opt_is(n, "cosine", 3) && opt.arg.is_none() {
            kernel = Kernel::Cosine;
        } else if opt_is(n, "gaussian", 3) && opt.arg.is_none() {
            kernel = Kernel::Gaussian;
        } else if opt_is(n, "parzen", 3) && opt.arg.is_none() {
            kernel = Kernel::Parzen;
        } else if opt_is(n, "rectangle", 3) && opt.arg.is_none() {
            kernel = Kernel::Rectangle;
        } else if opt_is(n, "triangle", 3) && opt.arg.is_none() {
            kernel = Kernel::Triangle;
        } else if opt_is(n, "normopts", 5) {
            for opt in graph_options(opt.arg.as_deref().unwrap_or(""))? {
                of_normal.take(&opt);
            }
        } else if opt_is(n, "lineopts", 5) || opt_is(n, "stopts", 4) || own.take(&opt) {
        } else {
            take_graph_option(&mut gopts, &opt)?;
        }
    }
    if nograph && gopts.has_added() {
        return Err(SessionError::option_not_allowed("addplot"));
    }
    if at.is_some() && saw_n {
        return Err(SessionError::runtime(
            198,
            "options at() and n() may not be combined",
        ));
    }
    if at.is_some() && normal {
        return Err(SessionError::runtime(
            198,
            "options at() and normal may not be combined",
        ));
    }
    match (at.is_some(), generate.len()) {
        (_, 0) | (true, 1 | 2) | (false, 2) => {}
        _ => {
            return Err(SessionError::runtime(
                198,
                "generate() requires newvar_x newvar_d (or newvar_d with at())",
            ));
        }
    }

    let n_obs = session.dataset().n_obs();
    if n_obs == 0 {
        return Err(SessionError::runtime(198, "no observations"));
    }
    let col = numeric_column(session, &var)?;
    let mut sample: Vec<(f64, f64)> = Vec::new();
    for r in 0..mask.len() {
        if !mask[r] {
            continue;
        }
        let Some(x) = col[r] else { continue };
        match (&wkind, &wcol) {
            (KdensityWeight::Unweighted, _) => sample.push((x, 1.0)),
            (KdensityWeight::Aweight | KdensityWeight::Iweight, Some(wc)) => match wc[r] {
                Some(w) if w < 0.0 => {
                    return Err(SessionError::runtime(402, "negative weights encountered"));
                }
                Some(w) if w > 0.0 => sample.push((x, w)),
                _ => {}
            },
            (KdensityWeight::Fweight, Some(wc)) => match wc[r] {
                Some(w) if w < 0.0 => {
                    return Err(SessionError::runtime(402, "negative weights encountered"));
                }
                Some(w) if w.fract() != 0.0 => {
                    return Err(SessionError::runtime(
                        401,
                        "may not use noninteger frequency weights",
                    ));
                }
                Some(w) if w > 0.0 => sample.push((x, w)),
                _ => {}
            },
            _ => unreachable!(),
        }
    }
    if sample.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    session.inner_value_sort(sample.iter().map(|p| p.0));
    let sum_w: f64 = sample.iter().map(|p| p.1).sum();
    let is_fweight = wkind == KdensityWeight::Fweight;
    let n_eff = if is_fweight {
        sum_w
    } else {
        sample.len() as f64
    };
    if n_eff < 2.0 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }

    let h = bwidth.unwrap_or_else(|| match wkind {
        // Black-box Stata 19.5: `kdensity [iw]` computes the default Silverman bandwidth from the
        // unweighted sample summary (since `summarize, detail` does not accept `iweight`).
        KdensityWeight::Unweighted | KdensityWeight::Iweight => {
            let vals: Vec<f64> = sample.iter().map(|p| p.0).collect();
            smooth::kdensity_default_bandwidth(&vals)
        }
        KdensityWeight::Aweight | KdensityWeight::Fweight => {
            smooth::kdensity_default_bandwidth_weighted(&sample, is_fweight)
        }
    });

    // Evaluation points: `(row to store at, x0)`.
    let grid: Vec<(usize, f64)> = match &at {
        Some(at_var) => {
            let at_col = numeric_column(session, at_var)?;
            (0..n_obs)
                .filter_map(|r| at_col[r].map(|v| (r, v)))
                .collect()
        }
        None => {
            let n = n_grid.unwrap_or(GRID_CAP).min(n_obs);
            let lo = sample.iter().map(|p| p.0).fold(f64::INFINITY, f64::min) - h;
            let hi = sample.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max) + h;
            linspace(lo, hi, n).into_iter().enumerate().collect()
        }
    };
    let xs: Vec<f64> = grid.iter().map(|&(_, x)| x).collect();
    let threads = session.processors();
    let density: Vec<f64> = match wkind {
        KdensityWeight::Unweighted => {
            let vals: Vec<f64> = sample.iter().map(|p| p.0).collect();
            smooth::kdensity_eval_grid(&vals, &xs, h, kernel, threads)
        }
        KdensityWeight::Aweight | KdensityWeight::Fweight => {
            smooth::kdensity_eval_grid_weighted(&sample, sum_w, &xs, h, kernel, threads)
        }
        // Black-box Stata 19.5: `iweight` sums `w_i K((x0 - x_i)/h) / h` without dividing by `sum_w`.
        KdensityWeight::Iweight => {
            smooth::kdensity_eval_grid_weighted(&sample, 1.0, &xs, h, kernel, threads)
        }
    };
    let total: f64 = density.iter().sum();
    gopts.draw_added(session, 1 + usize::from(normal))?;

    if !generate.is_empty() {
        let label = var_label(session, &var);
        let mut d_col = vec![None; n_obs];
        let mut x_col = vec![None; n_obs];
        for (&(row, x0), &d) in grid.iter().zip(&density) {
            if row < n_obs {
                x_col[row] = Some(x0);
                d_col[row] = Some(d);
            }
        }
        // Black-box Stata 19.5: the density variable is created before the point variable.
        let d_name = generate.last().expect("non-empty generate");
        add_double(session, d_name, &d_col, Some(format!("density: {label}")))?;
        if generate.len() == 2 {
            add_double(session, &generate[0], &x_col, Some(label))?;
        }
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar(
        "scale",
        if total > 0.0 {
            StataScalar::from_f64(1.0 / total)
        } else {
            StataScalar::Missing(StataMissing::Dot)
        },
    );
    r.set_scalar("n", StataScalar::from_f64(grid.len() as f64));
    r.set_scalar("bwidth", StataScalar::from_f64(h));
    r.set_macro("kernel", kernel.name());
    if nograph {
        return Ok(());
    }
    let mut spec = PlotSpec::new("", PlotKind::Twoway);
    spec.command = Some(command);
    let mut points: Vec<(f64, f64)> = grid
        .iter()
        .map(|&(_, x)| x)
        .zip(density.iter().copied())
        .collect();
    if at.is_some() {
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    spec.layers.push(line_layer(
        points.clone(),
        "Kernel density estimate".to_string(),
        0,
    ));
    own.paint(0, &mut spec.layers[0], "", false, 1.0);
    if normal {
        let (mean, sd) = smooth::mean_sd_weighted(&sample, is_fweight);
        let curve: Vec<(f64, f64)> = points
            .iter()
            .map(|&(x, _)| {
                let z = (x - mean) / sd;
                (
                    x,
                    (-0.5 * z * z).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt()),
                )
            })
            .filter(|p| p.1.is_finite())
            .collect();
        let mut curve = line_layer(curve, "Normal density".to_string(), 1);
        of_normal.paint(0, &mut curve, "", false, 1.0);
        spec.layers.push(curve);
    }
    spec.metadata.insert(
        "kdensity".into(),
        json!({ "x": var, "N": sample.len(), "bwidth": h, "kernel": kernel.name(), "n": grid.len() }),
    );
    let mut note = String::new();
    let _ = write!(
        note,
        "kernel = {}, bandwidth = {}",
        kernel.name(),
        note_number(h)
    );
    let defaults = (var_label(session, &var), "Density".to_string());
    finish_graph(
        session,
        spec,
        gopts,
        !normal,
        defaults,
        "Kernel density estimate",
        note,
    )
}

// =============================================================================================
// ac / pac (correlogram & partial correlogram graphs)
// =============================================================================================

/// Extract `(sorted_time_steps, n_valid)` from active `tsset`/`xtset` metadata for `ac`/`pac`,
/// enforcing `r(111)` when no time variable is set, `r(459)` on multi-panel samples, and `r(451)`
/// on repeated time values (black-box StataNow/SE 19.5).
fn extract_ts_steps(
    session: &StataSession,
    mask: &[bool],
) -> Result<Vec<(i64, usize)>, SessionError> {
    use crate::estimation::timeseries::DeclaredSeries;

    let declared = DeclaredSeries::read(session.dataset())?;
    declared.check_one_panel(mask)?;
    let steps = declared.short_steps(mask);
    if steps.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(SessionError::runtime(451, "repeated time values in sample"));
    }
    Ok(steps)
}

/// The last coefficient of the regression behind `pac`; `None` if singular or exact fit
/// (`rss <= 1e-14 * tss`, matching StataNow/SE 19.5 missing `pac` on zero-residual series).
fn pac_ols_last_coef(sums: &LagSums) -> Option<f64> {
    let (xtx, xty) = sums.normal_equations();
    let p = xty.len();
    let inv = crate::estimation::ml_common::invert(&xtx, p)?;
    let mut beta = vec![0.0_f64; p];
    for a in 0..p {
        let mut s = 0.0;
        for b in 0..p {
            s += inv[a * p + b] * xty[b];
        }
        beta[a] = s;
    }
    let (rss, tss) = sums.residual_and_total(&beta);
    if tss <= 0.0 || rss <= 1e-14 * tss {
        return None;
    }
    let last = beta[p - 2];
    last.is_finite().then_some(last)
}

/// Shared implementation of `ac` (`is_pac = false`) and `pac` (`is_pac = true`).
fn exec_correlogram_graph(
    session: &mut StataSession,
    rest: &str,
    is_pac: bool,
) -> Result<(), SessionError> {
    let cmd_name = if is_pac { "pac" } else { "ac" };
    let command = format!("{cmd_name} {}", rest.trim());
    let rest = crate::runtime::relocate_post_option_qualifiers(rest)?;
    let (main, opts_raw) = split_options(&rest);
    let (vars, mask) = parse_sample(session, main, 1)?;
    let var = vars[0].clone();

    let mut lags_opt: Option<usize> = None;
    let mut gen_name: Option<String> = None;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut use_yw = false;
    let mut gopts = GraphOptions::default();

    for opt in graph_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_is(&l, "nograph", 4) {
            return Err(SessionError::runtime(198, "option nograph not allowed"));
        } else if opt_is(&l, "lags", 2) {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: i64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid lags({raw})")))?;
            if v <= 0 {
                return Err(SessionError::runtime(
                    498,
                    "lags() must be a positive integer",
                ));
            }
            lags_opt = Some(v as usize);
        } else if opt_is(&l, "level", 1) {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid level({raw})")))?;
            if !(10.0..=99.99).contains(&v) {
                return Err(SessionError::runtime(
                    198,
                    "level() must be between 10 and 99.99 inclusive",
                ));
            }
            level = v;
        } else if opt_is(&l, "generate", 3) {
            let names = new_names(session, opt.arg.as_deref())?;
            if names.len() != 1 {
                return Err(SessionError::runtime(
                    198,
                    "generate() requires one new variable name",
                ));
            }
            gen_name = Some(names[0].clone());
        } else if l == "fft" {
            // Accepted on both `ac` and `pac` (black-box StataNow/SE 19.5).
        } else if l == "yw" {
            if !is_pac {
                return Err(SessionError::runtime(198, "option yw not allowed"));
            }
            use_yw = true;
        } else if l == "srv" {
            if !is_pac {
                return Err(SessionError::runtime(198, "option srv not allowed"));
            }
        } else if opt_is(&l, "ciopts", 4)
            || opt_is(&l, "rlopts", 4)
            || opt_is(&l, "needles", 4)
            || opt_is(&l, "needleopts", 6)
            || opt_is(&l, "barwidth", 4)
            || opt_is(&l, "vertical", 4)
            || l == "base"
        {
            gopts.ignored.push(opt.name.clone());
        } else if opt_is(&l, "horizontal", 3) {
            // Stata turns the needles but neither the band nor the titles.
            return Err(not_yet(cmd_name, "horizontal"));
        } else {
            take_graph_option(&mut gopts, &opt)?;
        }
    }

    if gopts.has_added() {
        return Err(not_yet(cmd_name, "addplot()"));
    }
    let t_pairs = extract_ts_steps(session, &mask)?;
    let col = session
        .dataset()
        .variable(&var)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {var} not found")))?;
    let series = Series::new(t_pairs.into_iter().filter_map(|(t, row)| {
        let StataNum::Finite(v) = col.data().get_num(row)? else {
            return None;
        };
        Some((t, v))
    }));
    let n = series.len();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if (is_pac && n < 6) || n < 2 {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let max_default = (n / 2).saturating_sub(2).clamp(1, 40).min(n - 1);
    if let Some(req) = lags_opt
        && req >= n
    {
        return Err(SessionError::runtime(
            498,
            format!("lags({req}) must be less than the number of observations ({n})"),
        ));
    }
    let n_lags = lags_opt.unwrap_or(max_default);
    let nf = n as f64;
    let acs = series.autocorrelations(n_lags);

    let vals: Vec<f64> = if !is_pac {
        acs.clone()
    } else if use_yw {
        // Durbin-Levinson recursion on sample autocorrelations `acs`.
        let mut pacs = Vec::with_capacity(n_lags);
        let mut phi_prev: Vec<f64> = Vec::new();
        let mut broken = false;
        for k in 1..=n_lags {
            if broken || !acs[k - 1].is_finite() {
                broken = true;
                pacs.push(f64::NAN);
                continue;
            }
            if k == 1 {
                let v = acs[0];
                phi_prev.push(v);
                pacs.push(v);
            } else {
                let mut num = acs[k - 1];
                let mut den = 1.0;
                for j in 0..(k - 1) {
                    num -= phi_prev[j] * acs[k - 2 - j];
                    den -= phi_prev[j] * acs[j];
                }
                if !den.is_finite() || den.abs() <= 1e-15 {
                    broken = true;
                    pacs.push(f64::NAN);
                    continue;
                }
                let phi_kk = num / den;
                let mut phi_next = Vec::with_capacity(k);
                for j in 0..(k - 1) {
                    phi_next.push(phi_prev[j] - phi_kk * phi_prev[k - 2 - j]);
                }
                phi_next.push(phi_kk);
                phi_prev = phi_next;
                pacs.push(phi_kk);
            }
        }
        pacs
    } else {
        // Default Stata `pac`: OLS regression of y_t on L1.y .. Lk.y and _cons.
        series.partial_autocorrelations(n_lags, pac_ols_last_coef)
    };

    if let Some(ref gname) = gen_name {
        let n_obs = session.dataset().n_obs();
        let mut out_col = vec![None; n_obs];
        for (idx, &v) in vals.iter().enumerate() {
            if idx < n_obs && v.is_finite() {
                out_col[idx] = Some(v);
            }
        }
        let lbl = if is_pac {
            format!("Partial autocorrelations of {var}")
        } else {
            format!("Autocorrelations of {var}")
        };
        add_double(session, gname, &out_col, Some(lbl))?;
    }

    // Black-box StataNow/SE 19.5: `ac` and `pac` clear `r()` on success.
    session.r_returns_mut().clear();

    // Confidence band: Bartlett SE for `ac`, `1 / sqrt(N)` for `pac`.
    let alpha = 1.0 - level / 100.0;
    let z = Normal::new(0.0, 1.0)
        .map(|d| d.inverse_cdf(1.0 - 0.5 * alpha))
        .unwrap_or(1.959_963_984_540_054);
    let mut ci_band = Vec::with_capacity(n_lags);
    let mut sum_r2 = 0.0_f64;
    for k in 1..=n_lags {
        let se = if is_pac {
            1.0 / nf.sqrt()
        } else {
            ((1.0 + 2.0 * sum_r2) / nf).sqrt()
        };
        if !is_pac && acs[k - 1].is_finite() {
            sum_r2 += acs[k - 1] * acs[k - 1];
        }
        let half = z * se;
        ci_band.push((k as f64, -half, half));
    }
    let finite_pts: Vec<(f64, f64)> = vals
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.is_finite().then_some(((i + 1) as f64, v)))
        .collect();

    let mut spec = PlotSpec::new("", PlotKind::Twoway);
    spec.command = Some(command);
    let ci_label = format!("{level:.0}% CI");
    spec.layers.push(PlotLayer::Rarea {
        label: Some(ci_label),
        intervals: ci_band,
        panel: None,
        style: LayerStyle {
            fill_opacity: Some(0.2),
            ..LayerStyle::default()
        },
        palette_slot: Some(1),
    });
    let series_label = if is_pac {
        format!("Partial autocorrelations of {var}")
    } else {
        format!("Autocorrelations of {var}")
    };
    if !finite_pts.is_empty() {
        spec.layers.push(PlotLayer::Bar {
            label: Some(series_label.clone()),
            bars: finite_pts.clone(),
            bar_width: Some(0.06),
            panel: None,
            style: LayerStyle::default(),
            palette_slot: Some(0),
        });
        spec.layers
            .push(scatter_layer(finite_pts, series_label.clone(), 0));
    }
    gopts.legend.off = gopts.legend.off || !gopts.legend.on;
    spec.metadata.insert(
        cmd_name.into(),
        json!({ "var": var, "N": n, "lags": n_lags, "level": level }),
    );
    let note = if is_pac {
        format!("White noise {level:.0}% confidence bands")
    } else {
        format!("Bartlett's formula for MA(q) {level:.0}% confidence bands")
    };
    let defaults = ("Lag".to_string(), series_label.clone());
    finish_graph(session, spec, gopts, false, defaults, &series_label, note)
}

/// `ac varname [if] [in] [, lags(#) generate(newvar) level(#) fft ciopts(...) graph_options]`.
pub fn exec_ac(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    exec_correlogram_graph(session, rest, false)
}

/// `pac varname [if] [in] [, lags(#) generate(newvar) level(#) yw srv ciopts(...) graph_options]`.
pub fn exec_pac(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    exec_correlogram_graph(session, rest, true)
}

/// Record a `power ..., graph(...)` plot through the shared graphics pipeline.
pub(crate) fn record_power_graph(
    session: &mut StataSession,
    command: String,
    points: Vec<(f64, f64)>,
    x_title: String,
    y_title: String,
    default_title: &str,
    graph_subopts: &str,
) -> Result<(), SessionError> {
    let mut gopts = GraphOptions::default();
    if !graph_subopts.trim().is_empty() {
        for opt in parse_options(graph_subopts)? {
            let l = opt.name.to_ascii_lowercase();
            if matches!(
                l.as_str(),
                "x" | "xdimension"
                    | "y"
                    | "ydimension"
                    | "plot"
                    | "plotdimension"
                    | "bydimension"
                    | "graphdimension"
                    | "horizontal"
                    | "allsimplelabels"
                    | "nosimplelabels"
            ) || !gopts.take_addplot(&opt)? && !gopts.take(&opt, false)?
            {
                gopts.ignored.push(opt.name.clone());
            }
        }
    }
    if gopts.has_added() {
        // Its variables are those of the results of `power`.
        return Err(not_yet("power", "graph(addplot())"));
    }
    let mut spec = PlotSpec::new("", PlotKind::Twoway);
    spec.command = Some(command);
    if !points.is_empty() {
        spec.layers.push(PlotLayer::Connected {
            label: Some(y_title.clone()),
            points,
            panel: None,
            style: LayerStyle::default(),
            palette_slot: Some(0),
        });
    }
    gopts.legend.off = gopts.legend.off || !gopts.legend.on;
    finish_graph(
        session,
        spec,
        gopts,
        false,
        (x_title, y_title),
        default_title,
        String::new(),
    )
}
