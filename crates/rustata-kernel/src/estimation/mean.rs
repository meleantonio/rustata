//! `mean varlist [if] [in] [weight] [, over(varlist [, nolabel]) vce(...) level(#)]`:
//! population-mean estimation with analytic, robust (`[pw]`), or clustered VCEs, optionally
//! stratified over subpopulations (`over()`).
//!
//! Posts `e(b)`, `e(V)`, `e(sd)`, `e(_N)`, optional `e(V_srs)` (for `[pw]` / `vce(cluster)`),
//! optional `e(_N_subp)` (for `[fw]` with `over()`), and the constant survey-style bookkeeping
//! matrices (`e(_N_strata*)`, `e(error)`), along with `e(N)`, `e(df_r)`, `e(rank)`, `e(k_eq)`,
//! `e(N_over)`, `e(version)` and `mean` macros. Observations with a missing value in any
//! estimation or `over()` variable are dropped casewise.

use std::collections::{BTreeMap, BTreeSet};

use crate::commands::{extract_if_in, parse_options, resolve_varlist, split_options};
use crate::dataset::{StataNum, StataValue};
use crate::estimation::coefficient_table::{Style, show_stored_table};
use crate::estimation::factor::FittedDesignSpec;
use crate::estimation::pair_sums::{PairSums, WeightOrder};
use crate::estimation::result::{EstimationResult, PredictionLink};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, build_estimation_sample, build_sample_twice,
};
use crate::session::inner_sorts::sort_keys;
use crate::session::{MatrixCell, SessionError, StataMatrix, StataScalar, StataSession};

mod keys;
mod products;
use keys::{combine_levels, number_cells_by};
use products::{favors_indicators, sum_indicators, sum_products};

fn row_matrix(
    row_name: &str,
    cols: &[(String, String)],
    values: impl IntoIterator<Item = f64>,
) -> StataMatrix {
    StataMatrix {
        rows: 1,
        cols: cols.len(),
        row_stripes: vec![(String::new(), row_name.to_string())],
        col_stripes: cols.to_vec(),
        values: values.into_iter().map(MatrixCell::Finite).collect(),
        notes: Default::default(),
    }
}

fn square_matrix(stripes: &[(String, String)], values: Vec<f64>) -> StataMatrix {
    let n = stripes.len();
    StataMatrix {
        rows: n,
        cols: n,
        row_stripes: stripes.to_vec(),
        col_stripes: stripes.to_vec(),
        values: values.into_iter().map(MatrixCell::Finite).collect(),
        notes: Default::default(),
    }
}

fn constant_matrix(value: f64) -> StataMatrix {
    StataMatrix {
        rows: 1,
        cols: 1,
        row_stripes: vec![(String::new(), "r1".to_string())],
        col_stripes: vec![(String::new(), "c1".to_string())],
        values: vec![MatrixCell::Finite(value)],
        notes: Default::default(),
    }
}

#[derive(Debug, Clone)]
enum MeanVce {
    Analytic,
    Cluster(String),
}

fn parse_vce(arg: Option<&str>) -> Result<MeanVce, SessionError> {
    let raw = arg.unwrap_or("").trim();
    let mut parts = raw.split_whitespace();
    let Some(kind) = parts.next() else {
        return Err(SessionError::syntax("vce() requires a variance type"));
    };
    let lower = kind.to_ascii_lowercase();
    if "analytic".starts_with(&lower) && !lower.is_empty() {
        if parts.next().is_some() {
            return Err(SessionError::syntax("vce(analytic) takes no arguments"));
        }
        return Ok(MeanVce::Analytic);
    }
    if lower.len() >= 2 && "cluster".starts_with(&lower) {
        let Some(cvar) = parts.next() else {
            return Err(SessionError::syntax("vce(cluster) requires a variable"));
        };
        if parts.next().is_some() {
            return Err(SessionError::syntax(
                "vce(cluster) accepts only one variable",
            ));
        }
        return Ok(MeanVce::Cluster(cvar.to_string()));
    }
    Err(SessionError::syntax(format!("vcetype '{raw}' not allowed")))
}

/// The options, with `cluster(varname)` rewritten to the `vce(cluster varname)` it stands for.
/// Black-box Stata 19.5: `cluster()` is ignored, a second `cluster()` or another kind of `vce()`
/// is r(198), and a `vce(cluster ...)` that names another variable is r(100).
fn options_with_cluster(
    session: &StataSession,
    opts_raw: &str,
) -> Result<Vec<crate::commands::ParsedOption>, SessionError> {
    let (clusters, mut opts): (Vec<_>, Vec<_>) = parse_options(opts_raw)?
        .into_iter()
        .partition(|o| o.arg.is_some() && o.name.len() >= 2 && "cluster".starts_with(&o.raw_name));
    if clusters.len() > 1 {
        return Err(SessionError::syntax("option cluster() not allowed"));
    }
    for vce in opts.iter_mut().filter(|o| o.name == "vce") {
        if let MeanVce::Cluster(name) = parse_vce(vce.arg.as_deref())? {
            if name.contains(['*', '?']) {
                return Err(SessionError::syntax(format!("{name} invalid name")));
            }
            let vars = resolve_varlist(session.dataset(), &name, false)?;
            vce.arg = Some(format!("cluster {}", vars.join(" ")));
        }
    }
    for mut opt in clusters {
        let arg = opt.arg.as_deref().unwrap_or_default();
        if arg.trim().is_empty() {
            continue;
        }
        let vars = resolve_varlist(session.dataset(), arg, false)?;
        let [var] = vars.as_slice() else {
            return Err(SessionError::runtime(103, "too many variables specified"));
        };
        for vce in opts.iter().filter(|o| o.name == "vce") {
            match parse_vce(vce.arg.as_deref())? {
                MeanVce::Cluster(other) if other == *var => {}
                MeanVce::Cluster(_) => {
                    return Err(SessionError::runtime(100, "vce() and cluster() differ"));
                }
                MeanVce::Analytic => {
                    return Err(SessionError::syntax("vce() and cluster() differ"));
                }
            }
        }
        opt.arg = Some(format!("cluster {var}"));
        opt.name = "vce".to_string();
        opts.push(opt);
    }
    Ok(opts)
}

fn caller_version_major(session: &StataSession) -> f64 {
    session
        .version()
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(19.5)
}

fn valid_stata_stripe_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || !b.is_ascii())
}

fn validate_mean_cformat(arg: Option<&str>) -> Result<Option<String>, SessionError> {
    let Some(raw) = arg else {
        return Err(SessionError::syntax(
            "option cformat() requires an argument",
        ));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let cf = crate::runtime::macros::unquote_stata_literal(trimmed)
        .trim()
        .to_string();
    if cf.is_empty() {
        return Ok(None);
    }
    let is_hex = matches!(cf.as_str(), "%21x" | "%-21x");
    if !cf.starts_with('%')
        || (!is_hex
            && crate::runtime::expr_ext::format_display(StataNum::Finite(0.0), &cf).is_none())
    {
        return Err(SessionError::runtime(7, format!("invalid format {cf}")));
    }
    Ok(Some(cf))
}

fn cformat_fits_mean_width(cf: &str) -> bool {
    if matches!(cf, "%21x" | "%-21x") {
        return false;
    }
    let body = cf
        .strip_prefix('%')
        .unwrap_or(cf)
        .trim_start_matches(['-', '0', '+']);
    let digits: String = body.chars().take_while(char::is_ascii_digit).collect();
    digits.parse::<u32>().map_or(true, |w| w <= 9)
}

fn attach_mean_display_hints(session: &mut StataSession, cformat: Option<&str>, coeflegend: bool) {
    let eff_cformat = cformat.filter(|cf| cformat_fits_mean_width(cf));
    if (eff_cformat.is_some() || coeflegend)
        && session.output_enabled()
        && let Some(mut disp_est) = session.active_estimation().cloned()
    {
        disp_est.esample.clear();
        disp_est.design.alias_snapshot = None;
        if let Some(cf) = eff_cformat {
            disp_est
                .macros
                .insert("_putdocx_cformat".to_string(), cf.to_string());
        }
        if coeflegend {
            disp_est
                .macros
                .insert("_putdocx_coeflegend".to_string(), "1".to_string());
        }
        session.set_displayed_etable_replayed_est(Some(disp_est));
    }
}

/// Execute `mean`.
pub fn exec_mean(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let res = exec_mean_or_total(session, rest, false);
    if res.is_err() && !split_options(rest).1.trim_start().starts_with(',') {
        session.clear_displayed_etable();
    }
    res
}

/// Execute `total`.
pub fn exec_total(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let res = exec_mean_or_total(session, rest, true);
    if res.is_err() && !split_options(rest).1.trim_start().starts_with(',') {
        session.clear_displayed_etable();
    }
    res
}

/// The most columns of `e(b)`, before a covariance matrix of their square is allocated.
const MAX_MEAN_DIM: usize = if cfg!(target_arch = "wasm32") {
    4_096
} else {
    11_000
};

/// The groups of `over()`: every combination of the levels of its variables, in order. Black-box
/// Stata 19.5: one without observations is an omitted column of zeros, `co.x@2o.g#1o.h`.
pub(super) struct OverCells {
    vars: Vec<String>,
    keys: Vec<Vec<i64>>,
    /// The lowest level of each variable, and whether it is the only one.
    lowest: Vec<(i64, bool)>,
    /// Whether a group has observations, maybe all with weight zero.
    pub(super) has_rows: Vec<bool>,
}

impl OverCells {
    /// `found` are the groups with observations, in order, of `k` variables. Also gives the place of
    /// each among all. There are no other groups with version 15 or `set emptycells drop`.
    pub(super) fn new(
        session: &StataSession,
        vars: &[String],
        found: Vec<Vec<i64>>,
        k: usize,
    ) -> Result<(Self, Vec<usize>), SessionError> {
        let empty_cells = session.set_options().get("emptycells");
        let only_found = caller_version_major(session) < 16.0
            || empty_cells.is_some_and(|setting| setting.trim() == "drop");
        let level = |j: usize| found.iter().map(|key| key[j]).collect::<BTreeSet<i64>>();
        let levels: Vec<BTreeSet<i64>> = (0..vars.len()).map(level).collect();
        let n = if only_found {
            Some(found.len())
        } else {
            let sizes = levels.iter().map(BTreeSet::len);
            sizes.into_iter().try_fold(1, usize::checked_mul)
        };
        if n.and_then(|n| n.checked_mul(k))
            .is_none_or(|p| p > MAX_MEAN_DIM)
        {
            return Err(SessionError::runtime(
                908,
                format!(
                    "matsize too small: {k} variables over all groups exceed matrix limit ({MAX_MEAN_DIM})"
                ),
            ));
        }
        let mut keys = vec![Vec::new()];
        if only_found {
            keys.clone_from(&found);
        } else {
            for levels in &levels {
                let longer = |key: &Vec<i64>| {
                    let key = key.clone();
                    let with = move |level: &i64| [key.as_slice(), &[*level]].concat();
                    levels.iter().map(with).collect::<Vec<_>>()
                };
                keys = keys.iter().flat_map(longer).collect();
            }
        }
        let mut has_rows = vec![false; keys.len()];
        let mut places = Vec::with_capacity(found.len());
        let mut at = 0;
        for key in &found {
            while keys[at] != *key {
                at += 1;
            }
            has_rows[at] = true;
            places.push(at);
        }
        let vars = vars.to_vec();
        let lowest = levels
            .iter()
            .filter_map(|all| Some((*all.first()?, all.len() == 1)));
        let lowest = lowest.collect();
        Ok((
            Self {
                vars,
                keys,
                lowest,
                has_rows,
            },
            places,
        ))
    }

    pub(super) fn len(&self) -> usize {
        self.keys.len()
    }

    /// How many groups have observations.
    pub(super) fn n_found(&self) -> usize {
        self.has_rows.iter().filter(|has| **has).count()
    }

    /// `1bn.g#0bn.h`. The macros mark the lowest level of a variable, `marks_all`, the names of
    /// `e(b)` that of the first group, and only if there are others.
    fn name(&self, cell: usize, marks_all: bool) -> String {
        let omit = if self.has_rows[cell] { "" } else { "o" };
        let part = |(j, var): (usize, &String)| {
            let level = self.keys[cell][j];
            let (lowest, is_alone) = self.lowest[j];
            let is_marked = if marks_all {
                level == lowest
            } else {
                level == self.keys[0][j] && !is_alone
            };
            let base = if is_marked { "bn" } else { "" };
            format!("{level}{base}{omit}.{var}")
        };
        let parts = self.vars.iter().enumerate().map(part);
        parts.collect::<Vec<_>>().join("#")
    }

    /// The names of the columns of `e(b)`.
    pub(super) fn stripes(&self, vars: &[String]) -> Vec<(String, String)> {
        let column = |var: &String, cell: usize| {
            if self.vars.is_empty() {
                return (String::new(), var.clone());
            }
            let omit = if self.has_rows[cell] { "" } else { "o" };
            (
                String::new(),
                format!("c{omit}.{var}@{}", self.name(cell, false)),
            )
        };
        let of_var = |var| (0..self.len()).map(move |cell| column(var, cell));
        vars.iter().flat_map(of_var).collect()
    }

    /// `e(over_namelist)`, the groups with observations, and `e(OVER_NAMELIST)`, all of them.
    pub(super) fn namelists(&self) -> [String; 2] {
        let names = |all: bool| {
            let cells = (0..self.len()).filter(|&cell| all || self.has_rows[cell]);
            let names: Vec<String> = cells.map(|cell| self.name(cell, true)).collect();
            names.join(" ")
        };
        [names(false), names(true)]
    }

    /// `e(error)` for each column: 1 without observations, 3 without weight, 5 for a zero that is
    /// not an estimate because all values are zero.
    pub(super) fn errors(&self, group_w: &[f64], b: &[f64], v: &[f64]) -> Vec<f64> {
        let code = |j: usize| {
            let cell = j % self.len();
            if !self.has_rows[cell] {
                1.0
            } else if group_w[cell] == 0.0 {
                3.0
            } else if b[j] == 0.0 && v[j * b.len() + j] == 0.0 {
                5.0
            } else {
                0.0
            }
        };
        (0..b.len()).map(code).collect()
    }
}

#[allow(clippy::too_many_lines)]
fn exec_mean_or_total(
    session: &mut StataSession,
    rest: &str,
    is_total: bool,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut display = crate::estimation::result::DisplayOptions::default();
    let mut vce_spec = MeanVce::Analytic;
    let mut over_raw: Option<String> = None;
    let mut over_nolabel = false;
    let mut saw_nolegend = false;
    let mut saw_coeflegend = false;
    let mut saw_cformat = false;
    let mut cformat: Option<String> = None;

    for opt in options_with_cluster(session, opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        if let Some(d) = crate::estimation::result::abbreviated_display_option(&lower)
            && opt.arg.is_none()
        {
            display.set(d);
            continue;
        }
        match lower.as_str() {
            "level" | "l" | "le" | "lev" | "leve" => {
                level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
            }
            "vce" => {
                vce_spec = parse_vce(opt.arg.as_deref())?;
            }
            "over" => {
                let arg = opt
                    .arg
                    .as_deref()
                    .ok_or_else(|| SessionError::syntax("over() requires a varlist"))?;
                let (ov_vars, ov_sub) = split_options(arg);
                for sub in parse_options(ov_sub)? {
                    let sl = sub.name.to_ascii_lowercase();
                    if sub.arg.is_none() && sl.len() >= 3 && "nolabel".starts_with(&sl) {
                        over_nolabel = true;
                    } else {
                        return Err(SessionError::syntax(format!(
                            "option {} not allowed in over()",
                            sub.name
                        )));
                    }
                }
                over_raw = Some(ov_vars.trim().to_string());
            }
            "nolegend" => {
                if opt.arg.is_some() || saw_nolegend {
                    return Err(SessionError::syntax("option nolegend not allowed"));
                }
                saw_nolegend = true;
            }
            "coeflegend" => {
                if opt.arg.is_some() || saw_coeflegend {
                    return Err(SessionError::syntax("option coeflegend not allowed"));
                }
                saw_coeflegend = true;
            }
            "cformat" => {
                if saw_cformat {
                    return Err(SessionError::syntax("option cformat() not allowed"));
                }
                saw_cformat = true;
                cformat = validate_mean_cformat(opt.arg.as_deref())?;
            }
            _ => {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
    }

    let cmd_name = if is_total { "total" } else { "mean" };
    if main_raw.trim().is_empty() && over_raw.is_none() && matches!(vce_spec, MeanVce::Analytic) {
        if let Some(est) = session.active_estimation().cloned()
            && est.cmd == cmd_name
        {
            est.replay_display_as(session, cmd_name, level, display)?;
            attach_mean_display_hints(session, cformat.as_deref(), saw_coeflegend);
            return Ok(());
        }
        session.clear_displayed_etable();
        return Err(SessionError::runtime(301, "last estimates not found"));
    }

    let (body, weight) = crate::estimation::sample::extract_weight_clause_with_default(
        main_raw,
        WeightKind::Frequency,
    )?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = match crate::commands::stats::resolve_varlist_as_listed(
        session.dataset(),
        varlist_raw.trim(),
        false,
    ) {
        Ok(v) => v,
        Err(e) => {
            session.clear_displayed_etable();
            return Err(e);
        }
    };
    if let Some(w) = &weight {
        if is_total && matches!(w.kind, WeightKind::Analytic) {
            return Err(SessionError::runtime(101, "aweight not allowed"));
        }
        if !is_total && matches!(w.kind, WeightKind::Importance) {
            return Err(SessionError::runtime(101, "iweight not allowed"));
        }
    }

    let over_vars: Vec<String> = if let Some(ov) = &over_raw {
        let resolved = resolve_varlist(session.dataset(), ov, false)?;
        for ov_name in &resolved {
            let v = session.dataset().variable(ov_name).ok_or_else(|| {
                SessionError::runtime(111, format!("variable {ov_name} not found"))
            })?;
            if v.storage_type().is_string() {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
        }
        resolved
    } else {
        Vec::new()
    };

    let cluster_var: Option<String> = match &vce_spec {
        MeanVce::Analytic => None,
        MeanVce::Cluster(raw_cv) => {
            let resolved = resolve_varlist(session.dataset(), raw_cv, false)?;
            if resolved.len() != 1 {
                return Err(SessionError::syntax(
                    "vce(cluster) requires a single variable",
                ));
            }
            Some(resolved.into_iter().next().unwrap())
        }
    };

    let mut required_numeric_vars = vars.clone();
    required_numeric_vars.extend(over_vars.iter().cloned());
    let mut required_any_type_vars = Vec::new();
    if let Some(cv) = &cluster_var {
        required_any_type_vars.push(cv.clone());
    }

    let mut roles = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars,
        required_any_type_vars,
        weight: weight.clone(),
    };
    let before = session.rng_state();
    let mut sample = build_sample_twice(session, &roles, &[])?;
    if sample.kept_rows().is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let mut row_weights = sample.weights().map(<[f64]>::to_vec);
    if let (Some(w), Some(weights)) = (&weight, &mut row_weights)
        && matches!(w.kind, WeightKind::Frequency | WeightKind::Importance)
    {
        // Black-box Stata 19.5: rows of weight zero are part of the sample, and so are their groups
        // and clusters, even where an estimated variable is missing.
        roles.required_numeric_vars.clone_from(&over_vars);
        let is_zero = format!("({}) == 0", w.expr);
        roles.weight = None;
        roles.if_expr = Some(match roles.if_expr {
            Some(condition) => format!("{is_zero} & ({condition})"),
            None => is_zero,
        });
        // Random numbers in the `if` are those that chose the other rows, not new ones.
        let after = session.rng_state();
        if after != before {
            session.set_rng_state(before);
            build_estimation_sample(session, &roles)?;
        }
        let zero = build_estimation_sample(session, &roles)?;
        session.set_rng_state(after);
        if zero.n_kept() > 0 {
            let used = sample.kept_rows().iter().copied().zip(weights.drain(..));
            let zeros = zero.kept_rows().iter().map(|&row| (row, 0.0));
            let mut all: Vec<(usize, f64)> = used.chain(zeros).collect();
            all.sort_by_key(|(row, _)| *row);
            all.dedup_by_key(|(row, _)| *row);
            let (rows, all_weights) = all.into_iter().unzip();
            sample = SampleIndexMap::from_kept_rows(sample.original_n_obs(), rows);
            *weights = all_weights;
        }
    }
    let rows = sample.kept_rows().to_vec();
    session.inner_sort_by_names(&over_vars);
    if let MeanVce::Cluster(cluster) = &vce_spec {
        // By the clusters, and from there back to the groups.
        let names = std::iter::once(cluster).chain(&over_vars);
        let keys = names.filter_map(|name| session.dataset().variable(name).cloned());
        let keys = sort_keys(session.dataset().n_obs(), keys);
        let groups: Vec<usize> = (1..=over_vars.len()).collect();
        session.inner_sorts_in_turn(keys, &[&[0], &groups]);
    }

    let k = vars.len();
    let ds = session.dataset();
    let mut data: Vec<Vec<f64>> = Vec::with_capacity(k);
    for name in &vars {
        let idx = ds
            .variable_index(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
        let col = ds.variables()[idx].data();
        data.push(
            rows.iter()
                .map(|&r| match col.get_num(r) {
                    Some(StataNum::Finite(x)) => x,
                    // Only a row of weight zero can have a missing value here.
                    _ => 0.0,
                })
                .collect(),
        );
    }

    // Build subpopulation assignments (either 1 trivial subpop or unique sorted tuples of `over()`).
    let n_rows = rows.len();
    let has_over = !over_vars.is_empty();
    let (subpop_keys, mut row_subpop): (Vec<Vec<i64>>, Vec<usize>) = if !has_over {
        (vec![Vec::new()], vec![0usize; n_rows])
    } else {
        let mut levels = Vec::with_capacity(over_vars.len());
        for ov_name in &over_vars {
            let idx = ds.variable_index(ov_name).ok_or_else(|| {
                SessionError::runtime(111, format!("variable {ov_name} not found"))
            })?;
            let col = ds.variables()[idx].data();
            levels.push(number_cells_by(col, &rows, |r| match col.get_num(r) {
                Some(StataNum::Finite(x))
                    if x >= 0.0 && x.fract() == 0.0 && x <= f64::from(i32::MAX) =>
                {
                    Ok(x as i64)
                }
                _ => Err(SessionError::runtime(
                    452,
                    format!(
                        "{ov_name}: factor variables may not contain noninteger or negative values"
                    ),
                )),
            })?);
        }
        combine_levels(n_rows, levels)
    };
    let legacy_v15 = caller_version_major(session) < 16.0;
    let (groups, places) = OverCells::new(session, &over_vars, subpop_keys, k)?;
    for s in &mut row_subpop {
        *s = places[*s];
    }
    let n_sub = groups.len();

    let raw_w = row_weights.unwrap_or_else(|| vec![1.0; n_rows]);
    let is_fw = weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Frequency);
    let is_iw = weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Importance);
    let is_count_wt = is_fw || (is_total && is_iw);
    let is_pw = weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Probability);
    let w_sum: f64 = raw_w.iter().sum();
    let n_total = if is_count_wt { w_sum } else { n_rows as f64 };

    // Group row indices by subpop.
    let mut sub_rows: Vec<Vec<usize>> = vec![Vec::new(); n_sub];
    for (i, &s) in row_subpop.iter().enumerate() {
        sub_rows[s].push(i);
    }

    let p = k * n_sub;
    let p_sq = p * p;
    let mut means = vec![0.0f64; p];
    let mut sd = vec![0.0f64; p];
    let mut sub_n_phys = vec![0.0f64; p];
    let mut sub_n_eff = vec![0.0f64; p];
    let mut sub_w_sum = vec![0.0f64; n_sub];
    let mut v_srs = vec![0.0f64; p_sq];

    for s in 0..n_sub {
        let srows = &sub_rows[s];
        let ns_phys = srows.iter().filter(|&&i| raw_w[i] != 0.0).count() as f64;
        let ws: f64 = srows.iter().map(|&i| raw_w[i]).sum();
        if ws == 0.0 {
            // The group has no observations or no weight: zeros.
            continue;
        }
        sub_w_sum[s] = ws;
        let ns_eff = if is_count_wt { ws } else { ns_phys };
        let w_scale = if is_count_wt { 1.0 } else { ns_eff / ws };
        let dof = ns_eff - 1.0;

        for (vi, col_vi) in data.iter().enumerate().take(k) {
            let slot = vi * n_sub + s;
            let mu = srows.iter().map(|&i| raw_w[i] * col_vi[i]).sum::<f64>() / ws;
            means[slot] = mu;
            sub_n_phys[slot] = ns_phys;
            sub_n_eff[slot] = ns_eff;
        }
        if dof > 0.0 {
            let w: Vec<f64> = srows.iter().map(|&i| raw_w[i] * w_scale).collect();
            let sums = PairSums::new(k, &w, WeightOrder::First, -0.0, |v| {
                let (x, mean) = (&data[v], means[v * n_sub + s]);
                srows.iter().map(move |&i| x[i] - mean)
            });
            for vi in 0..k {
                let slot_i = vi * n_sub + s;
                sd[slot_i] = (sums.get(vi, vi) / dof).sqrt();
                for vj in 0..=vi {
                    let slot_j = vj * n_sub + s;
                    let cov = sums.get(vi, vj) / (ns_eff * dof);
                    v_srs[slot_i * p + slot_j] = cov;
                    v_srs[slot_j * p + slot_i] = cov;
                }
            }
        }
    }

    // Compute final V, df_r, and optional N_clust.
    let use_taylor_vce = is_pw || cluster_var.is_some();
    let mut n_clust: Option<usize> = None;
    let (mut v, df_r) = if !use_taylor_vce {
        (std::mem::take(&mut v_srs), n_total - 1.0)
    } else if let Some(cv) = &cluster_var {
        let cidx = ds
            .variable_index(cv)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {cv} not found")))?;
        let ccol = ds.variables()[cidx].data();
        let (clusters, row_cluster) = number_cells_by(ccol, &rows, |row| {
            Ok(match ccol.get(row) {
                Some(StataValue::Numeric(StataNum::Finite(x))) => {
                    let bits = if x == 0.0 {
                        0.0f64.to_bits()
                    } else {
                        x.to_bits()
                    };
                    let mut kb = Vec::with_capacity(9);
                    kb.push(0);
                    kb.extend_from_slice(&bits.to_be_bytes());
                    kb
                }
                Some(StataValue::Str(s)) => [&[1], s.as_bytes()].concat(),
                Some(StataValue::StrBytes(b)) => [&[1], &b[..]].concat(),
                Some(StataValue::StrL(l)) => [&[1], l.as_bytes()].concat(),
                _ => vec![2],
            })
        })?;
        let mut clust_scores = vec![vec![0.0; p]; clusters.len()];
        for (i, &cluster) in row_cluster.iter().enumerate() {
            let entry = &mut clust_scores[cluster];
            let s = row_subpop[i];
            let ws = sub_w_sum[s];
            let wi = raw_w[i];
            if ws == 0.0 {
                continue;
            }
            for (vi, col_vi) in data.iter().enumerate().take(k) {
                let slot = vi * n_sub + s;
                entry[slot] += wi * (col_vi[i] - means[slot]) / ws;
            }
        }
        let g = clust_scores.len();
        n_clust = Some(g);
        let mut v_cl = vec![0.0f64; p * p];
        if g > 1 {
            let scale = (g as f64) / ((g - 1) as f64);
            // A product with a zero is no number if the other score is not finite.
            if clust_scores.iter().flatten().all(|score| score.is_finite()) {
                let threads = session.processors();
                let upper = sum_products(threads, &clust_scores, p, true, |scores, l, r| {
                    l.copy_from_slice(scores);
                    r.copy_from_slice(scores);
                });
                for a in 0..p {
                    for b in 0..=a {
                        v_cl[a * p + b] = upper[b * p + a];
                    }
                }
            } else {
                for zc in &clust_scores {
                    for a in 0..p {
                        let za = zc[a];
                        if za == 0.0 {
                            continue;
                        }
                        for b in 0..=a {
                            v_cl[a * p + b] += za * zc[b];
                        }
                    }
                }
            }
            for a in 0..p {
                for b in 0..=a {
                    let val = v_cl[a * p + b] * scale;
                    v_cl[a * p + b] = val;
                    v_cl[b * p + a] = val;
                }
            }
        }
        (v_cl, g.saturating_sub(1) as f64)
    } else {
        // `[pw=...]` without `vce(cluster)` -> unclustered robust Taylor linearization.
        let mut v_rob = vec![0.0f64; p * p];
        if n_rows > 1 {
            let scale = (n_rows as f64) / ((n_rows - 1) as f64);
            for (s, (srows, ws)) in sub_rows.iter().zip(&sub_w_sum).enumerate() {
                let ones = vec![1.0; srows.len()];
                let sums = PairSums::new(k, &ones, WeightOrder::First, 0.0, |v| {
                    let (x, w, mean) = (&data[v], &raw_w, means[v * n_sub + s]);
                    srows.iter().map(move |&i| w[i] * (x[i] - mean) / ws)
                });
                for vi in 0..k {
                    let slot_i = vi * n_sub + s;
                    for vj in 0..=vi {
                        v_rob[slot_i * p + vj * n_sub + s] = sums.get(vi, vj);
                    }
                }
            }
            for a in 0..p {
                for b in 0..=a {
                    let val = v_rob[a * p + b] * scale;
                    v_rob[a * p + b] = val;
                    v_rob[b * p + a] = val;
                }
            }
        }
        (v_rob, (n_rows - 1) as f64)
    };

    let b_out = if is_total {
        let mut totals = vec![0.0f64; p];
        for vi in 0..k {
            for (s, &ws) in sub_w_sum.iter().enumerate().take(n_sub) {
                let slot = vi * n_sub + s;
                totals[slot] = means[slot] * ws;
            }
        }
        for a in 0..p {
            let sa = sub_w_sum[a % n_sub];
            for b_idx in 0..p {
                let sb = sub_w_sum[b_idx % n_sub];
                v[a * p + b_idx] *= sa * sb;
            }
        }
        totals
    } else {
        means
    };

    // Build column stripes and `over` macros matching Stata's version convention.
    let mut stripes: Vec<(String, String)> = Vec::with_capacity(p);
    let mut over_namelist_tokens: Vec<String> = Vec::with_capacity(n_sub);
    let mut over_label_tokens: Vec<String> = Vec::with_capacity(n_sub);

    if !has_over || !legacy_v15 {
        stripes = groups.stripes(&vars);
    } else {
        for (s_idx, key) in groups.keys.iter().enumerate() {
            let mut label_parts = Vec::with_capacity(over_vars.len());
            for (j, ov_name) in over_vars.iter().enumerate() {
                let val = key[j];
                let lbl = if !over_nolabel
                    && let Some(var_ref) = ds.variable(ov_name)
                    && let Some(lname) = var_ref.value_label_name.as_deref()
                    && let Some(vtab) = ds.value_labels().get(lname)
                    && let Ok(code) = i32::try_from(val)
                    && let Some(text) = vtab.get(&code)
                {
                    text.clone()
                } else {
                    val.to_string()
                };
                label_parts.push(lbl);
            }
            let joined = label_parts.join(" ");
            over_label_tokens.push(joined.clone());
            let name_tok = if over_vars.len() == 1 && valid_stata_stripe_token(&joined) {
                joined
            } else {
                format!("_subpop_{}", s_idx + 1)
            };
            over_namelist_tokens.push(name_tok);
        }
        for var in &vars {
            for tok in &over_namelist_tokens {
                stripes.push((var.clone(), tok.clone()));
            }
        }
    }

    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::Float(n_total));
    scalars.insert("df_r".to_string(), StataScalar::Float(df_r));
    let n_over = groups.n_found() as f64;
    scalars.insert("N_over".to_string(), StataScalar::Float(n_over));
    if !legacy_v15 {
        scalars.insert("version".to_string(), StataScalar::Float(2.0));
    }
    // `mean x y x, over(g)` of version 15 has the equations `x` and `y`.
    let k_eq = if has_over && legacy_v15 {
        vars.iter().collect::<BTreeSet<_>>().len() as f64
    } else {
        1.0
    };
    scalars.insert("k_eq".to_string(), StataScalar::Float(k_eq));
    if let Some(g) = n_clust {
        scalars.insert("N_clust".to_string(), StataScalar::Float(g as f64));
    }
    let rank = crate::estimation::fixreg_bridge::scale_invariant_rank_row_major(&v, p);
    scalars.insert("rank".to_string(), StataScalar::Float(rank as f64));

    let mut macros = BTreeMap::new();
    let vce_label = if cluster_var.is_some() {
        "cluster"
    } else if is_pw {
        "robust"
    } else {
        "analytic"
    };
    let (cmd_name, depvar_name, title_str) = if is_total {
        ("total", "Total", "Total estimation")
    } else {
        ("mean", "Mean", "Mean estimation")
    };
    for (key, val) in [
        ("cmd", cmd_name),
        ("depvar", depvar_name),
        ("vce", vce_label),
        ("title", title_str),
        ("estat_cmd", "estat_vce_only"),
        ("predict", "_no_predict"),
        ("marginsnotok", "_ALL"),
        ("properties", "b V"),
        ("_r_z__CL", "t"),
        ("_r_z_abs__CL", "|t|"),
    ] {
        macros.insert(key.to_string(), val.to_string());
    }
    macros.insert("varlist".to_string(), vars.join(" "));
    if let Some(cv) = &cluster_var {
        macros.insert("vcetype".to_string(), "Robust".to_string());
        macros.insert("clustvar".to_string(), cv.clone());
        macros.insert("cluster".to_string(), cv.clone());
    }
    if has_over {
        macros.insert("over".to_string(), over_vars.join(" "));
        if over_nolabel {
            macros.insert("over_nolabel".to_string(), "nolabel".to_string());
        }
        if legacy_v15 {
            let names = over_namelist_tokens.join(" ");
            macros.insert("over_namelist".to_string(), names);
            macros.insert("over_labels".to_string(), over_label_tokens.join(" "));
        } else {
            let [found, all] = groups.namelists();
            macros.insert("over_namelist".to_string(), found);
            macros.insert("OVER_NAMELIST".to_string(), all);
        }
        if !legacy_v15 {
            let mdims = if k > 1 {
                format!("{} _term", over_vars.join(" "))
            } else {
                over_vars.join(" ")
            };
            macros.insert("marg_dims".to_string(), mdims);
        }
    } else if k > 1 {
        macros.insert("marg_dims".to_string(), "_term".to_string());
    }
    if let Some(wspec) = &weight {
        macros.insert("wtype".to_string(), wspec.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), wspec.stata_wexp());
    }

    let mut extra = BTreeMap::new();
    if !legacy_v15 && !is_total {
        extra.insert("sd".to_string(), row_matrix("y1", &stripes, sd));
    }
    let n_row = if !has_over && k == 1 {
        vars[0].as_str()
    } else {
        "r1"
    };
    extra.insert("_N".to_string(), row_matrix(n_row, &stripes, sub_n_phys));
    if is_count_wt {
        extra.insert(
            "_N_subp".to_string(),
            row_matrix(n_row, &stripes, sub_n_eff),
        );
    }
    if use_taylor_vce && !is_total {
        extra.insert("V_srs".to_string(), square_matrix(&stripes, v_srs));
    }
    let error_cols: Vec<(String, String)> =
        (1..=p).map(|i| (String::new(), format!("c{i}"))).collect();
    extra.insert(
        "error".to_string(),
        row_matrix("r1", &error_cols, groups.errors(&sub_w_sum, &b_out, &v)),
    );
    extra.insert("_N_strata".to_string(), constant_matrix(1.0));
    extra.insert("_N_strata_single".to_string(), constant_matrix(0.0));
    extra.insert("_N_strata_certain".to_string(), constant_matrix(0.0));

    let result = EstimationResult {
        cmd: cmd_name.to_string(),
        depvar: depvar_name.to_string(),
        title: title_str.to_string(),
        stripes,
        b: b_out,
        v,
        scalars,
        macros,
        extra_matrices: extra,
        esample: sample.kept_mask(),
        design: FittedDesignSpec {
            equation: String::new(),
            columns: Vec::new(),
            factor_levels: BTreeMap::new(),
            include_constant: false,
            aliases: None,
            alias_snapshot: None,
        },
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)?;
    attach_mean_display_hints(session, cformat.as_deref(), saw_coeflegend);
    Ok(())
}

/// Execute `proportion varlist [if] [in] [weight] [, over(varlist [, nolabel]) vce(...) level(#) nolabel missing percent citype(...)]`.
pub fn exec_proportion(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let res = exec_proportion_inner(session, rest);
    if let Err(ref e) = res
        && e.rc() != 199
        && !split_options(rest).1.trim_start().starts_with(',')
    {
        session.clear_displayed_etable();
    }
    res
}

#[allow(clippy::too_many_lines)]
fn exec_proportion_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut vce = MeanVce::Analytic;
    let mut over_vars: Vec<String> = Vec::new();
    let mut over_nolabel = false;
    let mut percent = false;
    let mut citype = default_citype(session).to_string();
    let mut saw_citype = false;
    let mut saw_nolabel = false;
    let mut saw_nolegend = false;
    let mut saw_coeflegend = false;
    let mut saw_cformat = false;
    let mut cformat: Option<String> = None;
    let mut unimpl_citype: Option<String> = None;
    let mut stdize_var: Option<String> = None;
    let mut stdweight_var: Option<String> = None;
    let mut nostdrescale = false;

    for opt in options_with_cluster(session, opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        match lower.as_str() {
            "over" => {
                let raw = opt
                    .arg
                    .as_deref()
                    .ok_or_else(|| SessionError::syntax("over() requires a varlist"))?;
                let (ov_main, ov_sub) = split_options(raw);
                for sub in parse_options(ov_sub)? {
                    if sub.name.eq_ignore_ascii_case("nolabel") && sub.arg.is_none() {
                        over_nolabel = true;
                    } else {
                        return Err(SessionError::syntax(format!(
                            "option {} not allowed in over()",
                            sub.name
                        )));
                    }
                }
                over_vars.extend(resolve_varlist(session.dataset(), ov_main.trim(), false)?);
            }
            "stdize" => {
                let raw = opt
                    .arg
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SessionError::syntax("stdize() requires a variable"))?;
                let resolved = resolve_varlist(session.dataset(), raw, false)?;
                if resolved.len() != 1 {
                    return Err(SessionError::syntax("stdize() requires a single variable"));
                }
                stdize_var = Some(resolved[0].clone());
            }
            "stdweight" => {
                let raw = opt
                    .arg
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| SessionError::syntax("stdweight() requires a variable"))?;
                let resolved = resolve_varlist(session.dataset(), raw, false)?;
                if resolved.len() != 1 {
                    return Err(SessionError::syntax(
                        "stdweight() requires a single variable",
                    ));
                }
                stdweight_var = Some(resolved[0].clone());
            }
            "nostdrescale" => {
                opt.no_arg()?;
                nostdrescale = true;
            }
            "vce" => vce = parse_vce(opt.arg.as_deref())?,
            "l" | "le" | "lev" | "leve" | "level" => {
                level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
            }
            "percent" => {
                if opt.arg.is_some() || percent {
                    return Err(SessionError::syntax("option percent not allowed"));
                }
                percent = true;
            }
            "citype" => {
                let Some(raw_opt) = opt.arg.as_deref() else {
                    return Err(SessionError::syntax("option citype() requires an argument"));
                };
                let raw = raw_opt.trim();
                if raw.is_empty() {
                    citype = default_citype(session).to_string();
                    saw_citype = false;
                } else if matches!(raw, "logit" | "wald" | "normal") {
                    citype = raw.to_string();
                    saw_citype = true;
                } else if matches!(raw, "wilson" | "agresti" | "jeffreys" | "exact" | "clopper") {
                    unimpl_citype = Some(raw.to_string());
                } else {
                    return Err(SessionError::syntax(format!(
                        "option citype({raw}) not allowed"
                    )));
                }
            }
            "nolabel" | "nolab" => {
                saw_nolabel = true;
            }
            "noheader" => {}
            "nolegend" => {
                if opt.arg.is_some() || saw_nolegend {
                    return Err(SessionError::syntax("option nolegend not allowed"));
                }
                saw_nolegend = true;
            }
            "coeflegend" => {
                if opt.arg.is_some() || saw_coeflegend {
                    return Err(SessionError::syntax("option coeflegend not allowed"));
                }
                saw_coeflegend = true;
            }
            "cformat" => {
                if saw_cformat {
                    return Err(SessionError::syntax("option cformat() not allowed"));
                }
                saw_cformat = true;
                cformat = validate_mean_cformat(opt.arg.as_deref())?;
            }
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed on proportion",
                    opt.name
                )));
            }
        }
    }

    if main_raw.trim().is_empty()
        && over_vars.is_empty()
        && matches!(vce, MeanVce::Analytic)
        && stdize_var.is_none()
        && stdweight_var.is_none()
    {
        if let Some(mut est) = session.active_estimation().cloned()
            && est.cmd == "proportion"
        {
            if let Some(uc) = unimpl_citype {
                return Err(SessionError::not_implemented(format!(
                    "proportion, citype({uc})"
                )));
            }
            if saw_nolabel {
                return Err(SessionError::syntax("option nolabel not allowed on replay"));
            }
            let df_r = est
                .scalars
                .get("df_r")
                .and_then(|s| match s {
                    StataScalar::Float(v) => Some(*v),
                    _ => None,
                })
                .unwrap_or(0.0);
            let replay_citype = if saw_citype {
                citype
            } else {
                default_citype(session).to_string()
            };
            publish_proportion_r_table(
                session,
                &est.stripes,
                &est.b,
                &est.v,
                df_r,
                level,
                &replay_citype,
                percent,
            );
            est.esample.clear();
            est.design.alias_snapshot = None;
            est.macros.insert("citype".to_string(), replay_citype);
            if percent {
                est.macros
                    .insert("percent".to_string(), "percent".to_string());
            } else {
                est.macros.remove("percent");
            }
            if let Some(ref cf) = cformat
                && cformat_fits_mean_width(cf)
            {
                est.macros
                    .insert("_putdocx_cformat".to_string(), cf.clone());
            }
            if saw_coeflegend {
                est.macros
                    .insert("_putdocx_coeflegend".to_string(), "1".to_string());
            }
            session.set_displayed_etable_replayed_est(Some(est));
            session.set_last_rc(0);
            return Ok(());
        }
        return Err(SessionError::runtime(301, "last estimates not found"));
    }

    if let Some(uc) = unimpl_citype {
        return Err(SessionError::not_implemented(format!(
            "proportion, citype({uc})"
        )));
    }

    let (body, weight) = crate::estimation::sample::extract_weight_clause(main_raw)?;
    if matches!(weight.as_ref().map(|w| w.kind), Some(WeightKind::Analytic)) {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = match resolve_varlist(session.dataset(), varlist_raw.trim(), false) {
        Ok(v) => v,
        Err(e) => {
            session.clear_displayed_etable();
            return Err(e);
        }
    };
    if vars.is_empty() {
        return Err(SessionError::syntax(
            "proportion requires at least one variable",
        ));
    }
    let _ = over_nolabel;

    let cluster_var = match &vce {
        MeanVce::Cluster(c) => Some(c.clone()),
        MeanVce::Analytic => None,
    };
    if stdweight_var.is_some() && stdize_var.is_none() {
        return Err(SessionError::syntax(
            "option stdweight() requires option stdize()",
        ));
    }
    if stdize_var.is_some() && stdweight_var.is_none() {
        return Err(SessionError::syntax("option stdize() requires stdweight()"));
    }
    let mut required_any_type_vars = Vec::new();
    required_any_type_vars.extend(vars.iter().cloned());
    required_any_type_vars.extend(over_vars.iter().cloned());
    if let Some(sv) = &stdize_var {
        required_any_type_vars.push(sv.clone());
    }
    if let Some(sw) = &stdweight_var {
        required_any_type_vars.push(sw.clone());
    }
    if let Some(cv) = &cluster_var {
        required_any_type_vars.push(cv.clone());
    }
    let spec = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars: Vec::new(),
        required_any_type_vars,
        weight: weight.clone(),
    };
    let categories: Vec<&String> = vars.iter().chain(&over_vars).collect();
    let sample = build_sample_twice(session, &spec, &categories)?;
    let rows = sample.kept_rows().to_vec();
    let n_rows = rows.len();
    if n_rows == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let ds = session.dataset();
    for vname in vars.iter().chain(over_vars.iter()) {
        let v = ds
            .variable(vname)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
        if !v.storage_type().is_numeric() {
            return Err(SessionError::type_mismatch(format!(
                "variable {vname} is string; numeric variable required"
            )));
        }
    }
    let is_pw = matches!(sample.weight_kind(), Some(WeightKind::Probability));
    let is_fw = matches!(sample.weight_kind(), Some(WeightKind::Frequency));
    let is_iw = matches!(sample.weight_kind(), Some(WeightKind::Importance));
    let raw_weights: Vec<f64> = if let Some(w) = sample.weights() {
        w.to_vec()
    } else {
        vec![1.0; n_rows]
    };
    let n_total: f64 = if is_fw || is_iw {
        raw_weights.iter().sum()
    } else {
        n_rows as f64
    };

    // Collect distinct sorted integer categories for each requested variable.
    // Black-box Stata 19.5: `proportion` rejects non-integer numeric outcome values with r(452),
    // while `vce(cluster ...)` preserves exact float/string cluster identities without rounding.
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    enum ExactKey {
        Num(u64),
        Str(String),
    }
    let category = |vname: &str, r: usize| -> Result<i64, SessionError> {
        let v = ds
            .variable(vname)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
        match v.data().get_num(r) {
            Some(StataNum::Finite(x)) => {
                let level = x >= 0.0 && x <= f64::from(i32::MAX);
                if x.fract() != 0.0 || !level {
                    return Err(SessionError::runtime(
                        452,
                        format!("{vname} must contain only nonnegative integer values"),
                    ));
                }
                Ok(x as i64)
            }
            _ => Err(SessionError::runtime(2000, "missing category value")),
        }
    };
    let categories = |vname: &str| {
        let column = ds
            .variable(vname)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
        number_cells_by(column.data(), &rows, |r| category(vname, r))
    };
    // The places of the clusters or strata of the rows, in the order of their keys.
    let number_exactly = |vname: &str| {
        let v = ds
            .variable(vname)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
        let key = |r: usize| match v.data().get(r) {
            Some(StataValue::Numeric(StataNum::Finite(x))) => {
                let norm = if x == 0.0 { 0.0 } else { x };
                Ok(ExactKey::Num(norm.to_bits()))
            }
            Some(StataValue::Str(s)) => Ok(ExactKey::Str(s)),
            Some(StataValue::StrBytes(b)) => Ok(ExactKey::Str(
                crate::byte_text::bytes_to_text(&b).into_owned(),
            )),
            Some(StataValue::StrL(l)) => Ok(ExactKey::Str(
                crate::byte_text::bytes_to_text(l.as_bytes()).into_owned(),
            )),
            _ => Err(SessionError::runtime(2000, "missing cluster value")),
        };
        let (keys, places) = number_cells_by(v.data(), &rows, key)?;
        Ok::<_, SessionError>((keys.len(), places))
    };

    // The error is that of the first row with one.
    let over_levels: Result<Vec<_>, _> = over_vars.iter().map(|ov| categories(ov)).collect();
    let over_levels = over_levels.map_err(|error| {
        let mut cells = rows
            .iter()
            .flat_map(|&r| over_vars.iter().map(move |ov| (ov, r)));
        cells
            .find_map(|(ov, r)| category(ov, r).err())
            .unwrap_or(error)
    })?;
    let (over_groups, row_over_idx) = combine_levels(n_rows, over_levels);

    // Build `(var, category, over_group)` parameter list.
    // Under `version < 16`, Stata `proportion` uses legacy `(eq, col)` stripes where the
    // equation name is the category's value label (or integer/string value) and `over()` columns
    // use single valid label tokens or `_subpop_1`, `_subpop_2`, ... (matching `exec_mean`).
    let legacy_v15 = caller_version_major(session) < 16.0;
    let label_or_number = |vname: &str, k: i64| {
        if let Some(var_ref) = ds.variable(vname)
            && let Some(lname) = var_ref.value_label_name.as_deref()
            && let Some(vtab) = ds.value_labels().get(lname)
            && let Ok(code) = i32::try_from(k)
            && let Some(text) = vtab.get(&code)
        {
            text.clone()
        } else {
            k.to_string()
        }
    };
    let legacy_over_tokens: Vec<String> = if legacy_v15 && !over_vars.is_empty() {
        over_groups
            .iter()
            .enumerate()
            .map(|(oi, og)| {
                let parts: Vec<String> = over_vars
                    .iter()
                    .zip(og)
                    .map(|(ov, &k)| label_or_number(ov, k))
                    .collect();
                let joined = parts.join(" ");
                if over_vars.len() == 1 && valid_stata_stripe_token(&joined) {
                    joined
                } else {
                    format!("_subpop_{}", oi + 1)
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    struct PropSlot {
        var_idx: usize,
        /// Place of the category among those of its variable.
        cat: usize,
        over_idx: usize,
        stripe: (String, String),
    }
    let mut var_cats_per_row: Vec<Vec<usize>> = Vec::with_capacity(vars.len());
    // The slots of a variable: its categories in order, each with all `over()` groups.
    let mut first_slot: Vec<usize> = Vec::with_capacity(vars.len());
    let mut slots: Vec<PropSlot> = Vec::new();
    for (vi, vname) in vars.iter().enumerate() {
        let (uniq, row_vals) = categories(vname)?;
        first_slot.push(slots.len());
        for (ci, k) in uniq.into_iter().enumerate() {
            let cat_prefix = if ci == 0 {
                format!("{k}bn.{vname}")
            } else {
                format!("{k}.{vname}")
            };
            let legacy_cat_label = if legacy_v15 {
                let raw_lbl = label_or_number(vname, k);
                if valid_stata_stripe_token(&raw_lbl) {
                    raw_lbl
                } else {
                    format!("_prop_{}", ci + 1)
                }
            } else {
                String::new()
            };
            if over_vars.is_empty() {
                let stripe = if legacy_v15 {
                    (vname.clone(), legacy_cat_label)
                } else {
                    (String::new(), cat_prefix)
                };
                slots.push(PropSlot {
                    var_idx: vi,
                    cat: ci,
                    over_idx: 0,
                    stripe,
                });
            } else {
                for (oi, og) in over_groups.iter().enumerate() {
                    let stripe = if legacy_v15 {
                        (legacy_cat_label.clone(), legacy_over_tokens[oi].clone())
                    } else {
                        let ov_suffix: String = over_vars
                            .iter()
                            .zip(og)
                            .map(|(ov, k)| {
                                if oi == 0 {
                                    format!("{k}bn.{ov}")
                                } else {
                                    format!("{k}.{ov}")
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("#");
                        (String::new(), format!("{cat_prefix}@{ov_suffix}"))
                    };
                    slots.push(PropSlot {
                        var_idx: vi,
                        cat: ci,
                        over_idx: oi,
                        stripe,
                    });
                }
            }
        }
        var_cats_per_row.push(row_vals);
    }

    let p = slots.len();
    let n_over = over_groups.len();
    let mut group_wsum = vec![0.0_f64; n_over];
    let mut group_n = vec![0.0_f64; n_over];
    for (&oi, w) in row_over_idx.iter().zip(&raw_weights) {
        group_wsum[oi] += w;
        group_n[oi] += 1.0;
    }

    // Compute proportions `b_j` and covariance `V` (supporting direct standardization via
    // `stdize(var)` + optional `stdweight(wvar)`, black-box verified against StataNow/SE 19.5).
    let mut b_out = vec![0.0; p];
    let mut slot_n = vec![0.0; p];
    let mut v = vec![0.0; p * p];
    let mut std_n_strata: Option<usize> = None;
    let threads = session.processors();
    let scaled_scores = |scale: f64, u: &[f64], left: &mut [f64], right: &mut [f64]| {
        right.copy_from_slice(u);
        for (l, u) in left.iter_mut().zip(u) {
            *l = scale * u;
        }
    };
    let mut std_nsum_mat: Option<StataMatrix> = None;
    let mut std_p_mat: Option<StataMatrix> = None;

    let mut group_slots: Vec<Vec<usize>> = vec![Vec::new(); n_over];
    for (j, sl) in slots.iter().enumerate() {
        group_slots[sl.over_idx].push(j);
    }
    // The slots of row `i`, one per variable, and their places among those of the group.
    let own_slots = |i: usize| {
        let first = first_slot.iter().zip(&var_cats_per_row);
        first.map(move |(first, cats)| first / n_over + cats[i])
    };

    let (df_r, n_clust_opt) = if let Some(ref sv) = stdize_var {
        // Group rows by standardization stratum.
        let (n_strata, row_stratum) = number_exactly(sv)?;
        std_n_strata = Some(n_strata);

        // Compute normalized standardization weight `W_s` per stratum.
        let mut raw_sw = vec![0.0_f64; n_strata];
        let mut strat_obs = vec![0.0_f64; n_strata];
        for i in 0..n_rows {
            let s = row_stratum[i];
            strat_obs[s] += raw_weights[i];
        }
        if let Some(ref swv) = stdweight_var {
            let col = ds
                .variable(swv)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {swv} not found")))?;
            let mut seen = vec![false; n_strata];
            for (i, &r) in rows.iter().enumerate() {
                let s = row_stratum[i];
                let val = match col.data().get(r) {
                    Some(StataValue::Numeric(StataNum::Finite(x))) => x,
                    _ => {
                        return Err(SessionError::runtime(
                            2000,
                            "missing standardization weight",
                        ));
                    }
                };
                if val < 0.0 {
                    return Err(SessionError::runtime(
                        459,
                        "stdweight() values must be nonnegative",
                    ));
                }
                if !seen[s] {
                    raw_sw[s] = val;
                    seen[s] = true;
                } else if (raw_sw[s] - val).abs() > 1e-6 * raw_sw[s].abs().max(1.0) {
                    return Err(SessionError::runtime(
                        459,
                        "stdweight() values must be constant within stdize() strata",
                    ));
                }
            }
        } else {
            raw_sw.copy_from_slice(&strat_obs);
        }
        let sw_sum: f64 = raw_sw.iter().sum();
        if sw_sum <= 0.0 {
            return Err(SessionError::runtime(
                459,
                "sum of standardization weights must be positive",
            ));
        }
        let std_w: Vec<f64> = raw_sw.iter().map(|&w| w / sw_sum).collect();

        // Within each (over_group, stratum), compute weight sum and slot proportion `p_{j,s}`.
        let mut og_s_wsum = vec![vec![0.0_f64; n_strata]; n_over];
        for i in 0..n_rows {
            og_s_wsum[row_over_idx[i]][row_stratum[i]] += raw_weights[i];
        }
        // Per-`over()`-group standardization weights:
        // - Default (rescale): normalize `stdweight` over the strata present in each `over()` group
        //   so each group's present strata weights sum to 1.
        // - `nostdrescale`: normalize once across `K_over * sum_{s in og0}(stdweight_s)` where
        //   `og0` is the first `over()` group, without rescaling per subsequent group (black-box
        //   verified to 16 digits against StataNow/SE 19.5 across 2- and 3-group missing-stratum patterns).
        let og0_sw_sum: f64 = (0..n_strata)
            .filter(|&s| og_s_wsum[0][s] > 0.0)
            .map(|s| raw_sw[s])
            .sum();
        let nostd_base = if og0_sw_sum > 0.0 { og0_sw_sum } else { sw_sum };
        let mut std_w_by_og = vec![vec![0.0_f64; n_strata]; n_over];
        for og in 0..n_over {
            if nostdrescale {
                let denom = nostd_base * (n_over as f64);
                for s in 0..n_strata {
                    if og_s_wsum[og][s] > 0.0 {
                        std_w_by_og[og][s] = raw_sw[s] / denom;
                    }
                }
            } else {
                let og_sw_sum: f64 = (0..n_strata)
                    .filter(|&s| og_s_wsum[og][s] > 0.0)
                    .map(|s| raw_sw[s])
                    .sum();
                if og_sw_sum > 0.0 {
                    for s in 0..n_strata {
                        if og_s_wsum[og][s] > 0.0 {
                            std_w_by_og[og][s] = raw_sw[s] / og_sw_sum;
                        }
                    }
                }
            }
        }
        let mut p_js = vec![vec![0.0_f64; n_strata]; p];
        for i in 0..n_rows {
            for place in own_slots(i) {
                p_js[group_slots[row_over_idx[i]][place]][row_stratum[i]] += raw_weights[i];
            }
        }
        for (j, sl) in slots.iter().enumerate() {
            for s in 0..n_strata {
                let d = og_s_wsum[sl.over_idx][s];
                if d > 0.0 {
                    p_js[j][s] /= d;
                }
                b_out[j] += std_w_by_og[sl.over_idx][s] * p_js[j][s];
            }
            slot_n[j] = group_n[sl.over_idx];
        }

        // Covariance under standardization:
        //   u_{ij} = W_{g_j, s(i)} * w_i * (I_{ij} - p_{j,s(i)}) / W_{g_j, s(i)}  for i in g_j.
        let mut row_u = vec![vec![0.0_f64; p]; n_rows];
        for i in 0..n_rows {
            let s = row_stratum[i];
            for (j, sl) in slots.iter().enumerate() {
                if row_over_idx[i] == sl.over_idx {
                    let d = og_s_wsum[sl.over_idx][s];
                    if d > 0.0 {
                        let ind = if var_cats_per_row[sl.var_idx][i] == sl.cat {
                            1.0
                        } else {
                            0.0
                        };
                        row_u[i][j] =
                            std_w_by_og[sl.over_idx][s] * raw_weights[i] * (ind - p_js[j][s]) / d;
                    }
                }
            }
        }
        let res = match (&vce, is_pw) {
            (MeanVce::Cluster(cv), _) => {
                let (n_cl, row_cluster) = number_exactly(cv)?;
                let mut cl_scores = vec![vec![0.0; p]; n_cl];
                for (u, &cluster) in row_u.iter().zip(&row_cluster) {
                    for (sum, u) in cl_scores[cluster].iter_mut().zip(u) {
                        *sum += u;
                    }
                }
                let scale = if n_cl > 1 {
                    (n_cl as f64) / ((n_cl - 1) as f64)
                } else {
                    1.0
                };
                v = sum_products(threads, &cl_scores, p, false, |u, left, right| {
                    scaled_scores(scale, u, left, right);
                });
                ((n_cl.saturating_sub(1)) as f64, Some(n_cl as f64))
            }
            (MeanVce::Analytic, true) => {
                let scale = if n_rows > 1 {
                    (n_rows as f64) / ((n_rows - 1) as f64)
                } else {
                    1.0
                };
                v = sum_products(threads, &row_u, p, false, |u, left, right| {
                    scaled_scores(scale, u, left, right);
                });
                ((n_rows.saturating_sub(1)) as f64, None)
            }
            (MeanVce::Analytic, false) => {
                for i in 0..n_rows {
                    let s = row_stratum[i];
                    for a in 0..p {
                        let sla = &slots[a];
                        if row_over_idx[i] != sla.over_idx {
                            continue;
                        }
                        let d = og_s_wsum[sla.over_idx][s];
                        if d <= 0.0 {
                            continue;
                        }
                        let ia = if var_cats_per_row[sla.var_idx][i] == sla.cat {
                            1.0
                        } else {
                            0.0
                        };
                        let da = ia - p_js[a][s];
                        let w_scale = std_w_by_og[sla.over_idx][s]
                            * std_w_by_og[sla.over_idx][s]
                            * raw_weights[i]
                            / (d * d);
                        for b in a..p {
                            let slb = &slots[b];
                            if slb.over_idx != sla.over_idx {
                                continue;
                            }
                            let ib = if var_cats_per_row[slb.var_idx][i] == slb.cat {
                                1.0
                            } else {
                                0.0
                            };
                            let val = w_scale * da * (ib - p_js[b][s]);
                            v[a * p + b] += val;
                            if b != a {
                                v[b * p + a] += val;
                            }
                        }
                    }
                }
                ((n_total - 1.0).max(0.0), None)
            }
        };
        let rstripes: Vec<(String, String)> = (1..=n_strata)
            .map(|k| (String::new(), format!("r{k}")))
            .collect();
        let cstripes = vec![(String::new(), "c1".to_string())];
        std_nsum_mat = Some(StataMatrix::new(
            n_strata,
            1,
            rstripes.clone(),
            cstripes.clone(),
            strat_obs.into_iter().map(MatrixCell::Finite).collect(),
        ));
        std_p_mat = Some(StataMatrix::new(
            n_strata,
            1,
            rstripes,
            cstripes,
            std_w.into_iter().map(MatrixCell::Finite).collect(),
        ));
        res
    } else {
        for i in 0..n_rows {
            for place in own_slots(i) {
                b_out[group_slots[row_over_idx[i]][place]] += raw_weights[i];
            }
        }
        for (j, sl) in slots.iter().enumerate() {
            let denom = group_wsum[sl.over_idx];
            b_out[j] = if denom > 0.0 { b_out[j] / denom } else { 0.0 };
            slot_n[j] = group_n[sl.over_idx];
        }
        // The indicators of row `i` minus the proportions, for the slots of its group.
        let deviations = |i: usize, out: &mut [f64]| {
            let own = &group_slots[row_over_idx[i]];
            for (dev, &j) in out.iter_mut().zip(own) {
                *dev = 0.0 - b_out[j];
            }
            for place in own_slots(i) {
                out[place] = 1.0 - b_out[own[place]];
            }
        };
        // `u_{ij}` of the slots of the group.
        let scores = |i: usize, out: &mut [f64]| {
            deviations(i, out);
            for u in out {
                *u = raw_weights[i] * *u / group_wsum[row_over_idx[i]];
            }
        };
        let mut group_rows: Vec<Vec<usize>> = vec![Vec::new(); n_over];
        for (i, &oi) in row_over_idx.iter().enumerate() {
            group_rows[oi].push(i);
        }

        // Compute covariance matrix V:
        // - Unweighted / fw (no cluster, no pw): exact multinomial `V_{jk} = (p_j*delta_{jk} - p_j*p_k) / N_g`
        //   for same variable & over-group, and sample indicator covariance across distinct variables!
        // - Clustered or pweight: Taylor-linearized sandwich `(G / (G - 1)) * sum_c u_c u_c'` where
        //   `u_{ij} = w_i * (I_{ij} - b_j) / W_{g_j}` for `i in g_j`, else `0`.
        match (&vce, is_pw) {
            (MeanVce::Cluster(cv), _) => {
                let (n_cl, row_cluster) = number_exactly(cv)?;
                let mut cl_scores = vec![vec![0.0; p]; n_cl];
                let mut u = vec![0.0; p];
                for i in 0..n_rows {
                    let entry = &mut cl_scores[row_cluster[i]];
                    let own = &group_slots[row_over_idx[i]];
                    scores(i, &mut u[..own.len()]);
                    for (&j, u) in own.iter().zip(&u) {
                        entry[j] += u;
                    }
                }
                let scale = if n_cl > 1 {
                    (n_cl as f64) / ((n_cl - 1) as f64)
                } else {
                    1.0
                };
                v = sum_products(threads, &cl_scores, p, false, |u, left, right| {
                    scaled_scores(scale, u, left, right);
                });
                ((n_cl.saturating_sub(1)) as f64, Some(n_cl as f64))
            }
            (MeanVce::Analytic, true) => {
                let scale = if n_rows > 1 {
                    (n_rows as f64) / ((n_rows - 1) as f64)
                } else {
                    1.0
                };
                for (own, own_rows) in group_slots.iter().zip(&group_rows) {
                    let q = own.len();
                    let sums = sum_products(threads, own_rows, q, false, |&i, left, right| {
                        scores(i, right);
                        for (l, u) in left.iter_mut().zip(right) {
                            *l = scale * *u;
                        }
                    });
                    for (&a, sums) in own.iter().zip(sums.chunks_exact(q)) {
                        for (&b, &sum) in own.iter().zip(sums) {
                            v[a * p + b] = sum;
                        }
                    }
                }
                ((n_rows.saturating_sub(1)) as f64, None)
            }
            (MeanVce::Analytic, false) => {
                // Exact Stata `proportion` covariance: `sum_i w_i * (I_ia - b_a) * (I_ib - b_b) / W_g^2`
                // (matches `p_a * (delta_{ab} - p_b) / N_g` for unweighted/fw, and exact cross-var cov).
                for ((own, own_rows), w_sum) in group_slots.iter().zip(&group_rows).zip(&group_wsum)
                {
                    let q = own.len();
                    let w_scale = |i: usize| raw_weights[i] / (w_sum * w_sum);
                    // With equal weights a level has one value in its rows and one in all others.
                    let first = own_rows[0];
                    let alike = |&i: &usize| raw_weights[i] == raw_weights[first];
                    let by_level = favors_indicators(own_rows.len(), vars.len(), q)
                        && own_rows.iter().all(alike);
                    let indicators = by_level.then(|| {
                        let mut members = vec![Vec::new(); q];
                        for (at, &i) in own_rows.iter().enumerate() {
                            for place in own_slots(i) {
                                members[place].push(at);
                            }
                        }
                        let right: Vec<[f64; 2]> = own
                            .iter()
                            .map(|&j| [0.0 - b_out[j], 1.0 - b_out[j]])
                            .collect();
                        let left: Vec<[f64; 2]> = right
                            .iter()
                            .map(|r| r.map(|r| w_scale(first) * r))
                            .collect();
                        sum_indicators(threads, own_rows.len(), &members, [&left, &right])
                    });
                    let sums = indicators.flatten().unwrap_or_else(|| {
                        sum_products(threads, own_rows, q, true, |&i, left, right| {
                            deviations(i, right);
                            for (l, dev) in left.iter_mut().zip(right) {
                                *l = w_scale(i) * *dev;
                            }
                        })
                    });
                    for (at, (&a, sums)) in own.iter().zip(sums.chunks_exact(q)).enumerate() {
                        for (&b, &sum) in own.iter().zip(sums).skip(at) {
                            v[a * p + b] = sum;
                            v[b * p + a] = sum;
                        }
                    }
                }
                ((n_total - 1.0).max(0.0), None)
            }
        }
    };

    let stripes: Vec<(String, String)> = slots.iter().map(|s| s.stripe.clone()).collect();
    let mut scalars = BTreeMap::new();
    scalars.insert("N".to_string(), StataScalar::Float(n_total));
    scalars.insert("df_r".to_string(), StataScalar::Float(df_r));
    scalars.insert("N_over".to_string(), StataScalar::Float(n_over as f64));
    scalars.insert("k_eq".to_string(), StataScalar::Float(1.0));
    scalars.insert("k_eform".to_string(), StataScalar::Float(0.0));
    scalars.insert(
        "rank".to_string(),
        StataScalar::Float(p.saturating_sub(vars.len() * n_over).max(1) as f64),
    );
    scalars.insert(
        "version".to_string(),
        StataScalar::Float(caller_version_major(session)),
    );
    if let Some(nc) = n_clust_opt {
        scalars.insert("N_clust".to_string(), StataScalar::Float(nc));
    }
    if let Some(ns) = std_n_strata {
        scalars.insert("N_stdize".to_string(), StataScalar::Float(ns as f64));
    }

    let mut macros = BTreeMap::new();
    macros.insert("cmd".to_string(), "proportion".to_string());
    macros.insert("varlist".to_string(), vars.join(" "));
    macros.insert("title".to_string(), "Proportion estimation".to_string());
    macros.insert("properties".to_string(), "b V".to_string());
    macros.insert("predict".to_string(), "_no_predict".to_string());
    if !over_vars.is_empty() {
        macros.insert("over".to_string(), over_vars.join(" "));
    }
    if let Some(sv) = stdize_var {
        macros.insert("stdize".to_string(), sv);
    }
    if let Some(sw) = stdweight_var {
        macros.insert("stdweight".to_string(), sw);
    }
    match &vce {
        MeanVce::Analytic => {
            macros.insert("vce".to_string(), "analytic".to_string());
        }
        MeanVce::Cluster(cv) => {
            macros.insert("vce".to_string(), "cluster".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
            macros.insert("cluster".to_string(), cv.clone());
        }
    }
    if let Some(w) = &weight {
        macros.insert("wtype".to_string(), w.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), w.stata_wexp());
    }

    let mut extra = BTreeMap::new();
    extra.insert("_N".to_string(), row_matrix("r1", &stripes, slot_n));
    if let Some(m) = std_nsum_mat {
        extra.insert("_N_stdsum".to_string(), m);
    }
    if let Some(m) = std_p_mat {
        extra.insert("_p_stdize".to_string(), m);
    }
    let result = EstimationResult {
        cmd: "proportion".to_string(),
        depvar: String::new(),
        title: "Proportion estimation".to_string(),
        stripes,
        b: b_out,
        v,
        scalars,
        macros,
        extra_matrices: extra,
        esample: sample.kept_mask(),
        design: FittedDesignSpec {
            equation: String::new(),
            columns: Vec::new(),
            factor_levels: BTreeMap::new(),
            include_constant: false,
            aliases: None,
            alias_snapshot: None,
        },
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let table_stripes = result.stripes.clone();
    let table_b = result.b.clone();
    let table_v = result.v.clone();
    result.publish_with_display(
        session,
        level,
        crate::estimation::result::DisplayOptions::default(),
    )?;

    publish_proportion_r_table(
        session,
        &table_stripes,
        &table_b,
        &table_v,
        df_r,
        level,
        &citype,
        percent,
    );
    if session.output_enabled()
        && let Some(mut disp_est) = session.active_estimation().cloned()
    {
        disp_est.esample.clear();
        disp_est.design.alias_snapshot = None;
        disp_est.macros.insert("citype".to_string(), citype);
        if percent {
            disp_est
                .macros
                .insert("percent".to_string(), "percent".to_string());
        } else {
            disp_est.macros.remove("percent");
        }
        if let Some(ref cf) = cformat
            && cformat_fits_mean_width(cf)
        {
            disp_est
                .macros
                .insert("_putdocx_cformat".to_string(), cf.clone());
        }
        if saw_coeflegend {
            disp_est
                .macros
                .insert("_putdocx_coeflegend".to_string(), "1".to_string());
        }
        session.set_displayed_etable_replayed_est(Some(disp_est));
    }
    Ok(())
}

/// How the limits of `proportion` are formed without `citype()`. Black-box Stata 19.5: the version
/// under which the table is shown decides, also when it is shown again.
pub(crate) fn default_citype(session: &StataSession) -> &'static str {
    if session.version_num() < 13.0 {
        "normal"
    } else {
        "logit"
    }
}

/// Publish proportion-specific `r(table)` (clearing any stale `r()` from prior commands)
/// with logit-transformed CIs by default (`citype(logit)`), Wald CIs for `citype(wald)`,
/// and percentage scaling when `percent` is specified. The table is on screen, too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_proportion_r_table(
    session: &mut StataSession,
    table_stripes: &[(String, String)],
    table_b: &[f64],
    table_v: &[f64],
    df_r: f64,
    level: f64,
    citype: &str,
    percent: bool,
) {
    store_proportion_r_table(
        session,
        table_stripes,
        table_b,
        table_v,
        df_r,
        level,
        citype,
        percent,
    );
    let style = Style {
        limits: if citype == "logit" { "Logit" } else { "Normal" },
        title: if percent { "Percent" } else { "" },
        percent,
    };
    show_stored_table(session, level, style);
}

/// [`publish_proportion_r_table`] without the table on screen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_proportion_r_table(
    session: &mut StataSession,
    table_stripes: &[(String, String)],
    table_b: &[f64],
    table_v: &[f64],
    df_r: f64,
    level: f64,
    citype: &str,
    percent: bool,
) {
    let p = table_b.len();
    let alpha = (100.0 - level) / 100.0;
    let crit = if df_r > 0.0 {
        crate::runtime::expr_ext::eval_inv_t_tail_pub(df_r, alpha / 2.0)
    } else {
        crate::runtime::expr_ext::eval_inv_t_tail_pub(1e12, alpha / 2.0)
    }
    .unwrap_or(f64::NAN);
    let scale = if percent { 100.0 } else { 1.0 };
    let row_names = ["b", "se", "t", "pvalue", "ll", "ul", "df", "crit", "eform"];
    let row_stripes: Vec<(String, String)> = row_names
        .iter()
        .map(|r| (String::new(), (*r).to_string()))
        .collect();
    let mut tvals = vec![MatrixCell::Missing(crate::session::StataMissing::Dot); 9 * p];
    let cell = |v: f64| {
        if v.is_finite() {
            MatrixCell::Finite(v)
        } else {
            MatrixCell::Missing(crate::session::StataMissing::Dot)
        }
    };
    // Black-box Stata 19.5: with a standard error of zero, as where every row is the level, the old
    // limits are the proportion. They are missing for a proportion of zero, for a group of one row, in
    // surveys and without degrees of freedom.
    let is_old = session.version_num() < 13.0;
    let e = session.e_returns();
    let has_limits = is_old
        && citype != "logit"
        && e.get_macro("prefix") != Some("svy")
        && !matches!(e.get_scalar("df_r"), Some(StataScalar::Float(0.0)));
    let rows = e.get_matrix("_N").map(|rows| rows.values.as_slice());
    let has_one_row = |j: usize| match rows.and_then(|rows| rows.get(j)) {
        Some(MatrixCell::Finite(rows)) => *rows < 2.0,
        _ => false,
    };
    let is_exact =
        |j: usize| has_limits && table_b[j] > 0.0 && table_v[j * p + j] == 0.0 && !has_one_row(j);
    let exact: Vec<bool> = (0..p).map(is_exact).collect();
    for j in 0..p {
        let bj = table_b[j];
        let vjj = table_v[j * p + j];
        let sej = if vjj.is_finite() && vjj >= 0.0 {
            vjj.sqrt()
        } else {
            f64::NAN
        };
        let (ll, ul) = if exact[j] {
            (bj, bj)
        } else if sej.is_finite() && sej > 0.0 && crit.is_finite() {
            if citype == "logit" && bj > 0.0 && bj < 1.0 {
                let eta = (bj / (1.0 - bj)).ln();
                let se_eta = sej / (bj * (1.0 - bj));
                let invlogit = |z: f64| 1.0 / (1.0 + (-z).exp());
                (invlogit(eta - crit * se_eta), invlogit(eta + crit * se_eta))
            } else {
                (bj - crit * sej, bj + crit * sej)
            }
        } else {
            (f64::NAN, f64::NAN)
        };
        let t_val = if sej.is_finite() && sej > 0.0 {
            bj / sej
        } else {
            f64::NAN
        };
        let p_val = if t_val.is_finite() {
            crate::estimation::result::two_sided_tail(
                t_val.abs(),
                if df_r > 0.0 { Some(df_r) } else { None },
            )
        } else {
            f64::NAN
        };
        tvals[j] = cell(bj * scale);
        tvals[p + j] = cell(sej * scale);
        tvals[2 * p + j] = cell(t_val);
        tvals[3 * p + j] = cell(p_val);
        tvals[4 * p + j] = cell(ll * scale);
        tvals[5 * p + j] = cell(ul * scale);
        tvals[6 * p + j] = cell(df_r);
        tvals[7 * p + j] = cell(crit);
        tvals[8 * p + j] = cell(0.0);
    }
    let shown = session.output_enabled();
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix(
        "table",
        StataMatrix::new(9, p, row_stripes, table_stripes.to_vec(), tvals),
    );
    r.set_scalar("level", StataScalar::Float(level));
    // `putdocx` names the kind of the limits, which an old version decides here.
    let fit = session
        .active_estimation()
        .filter(|est| is_old && est.cmd == "proportion");
    let replayed_est = fit.cloned().map(|mut est| {
        est.esample.clear();
        est.design.alias_snapshot = None;
        est.macros.insert("citype".to_string(), citype.to_string());
        Box::new(est)
    });
    session.set_displayed_etable(Some(crate::session::DisplayedEtable::Estimation {
        cmd: "proportion".to_string(),
        level,
        eform: false,
        eform_title: None,
        vsquish: false,
        beta: false,
        shown,
        replayed_est,
    }));
}
