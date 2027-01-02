//! `gmm`: the generalized method of moments for residuals that are written as expressions.
//!
//! `gmm ([name:] exp) [([name:] exp) ...] [if] [in] [weight] [, instruments([names:] varlist
//! [, noconstant]) derivative([name]/param = exp) onestep twostep igmm winitial() wmatrix() vce()
//! ...]`, its `predict` and its `estat overid`. Every rule marked black-box was read off
//! StataNow/SE 19.5 runs of synthetic data. What is not implemented (moment-evaluator programs,
//! `xtinstruments()`, `winitial(xt)`, `technique()` other than `gn`, `center`, `sum()` and random
//! numbers in a residual, `predict, scores`) stops with r(199).

use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::Range;
use std::sync::Arc;

use rustata_mata::opt_core::{EvalOutput, OptConfig, OptEvaluator, optimize_derivative};
use rustata_mata::opt_numderiv::{MAX_STEP, NO_DERIVATIVES, Stop, sides, single};

use crate::commands::data_glue::values_in_rows;
use crate::commands::{
    extract_if_in, is_valid_stata_varname, resolve_varlist, split_options, split_options_relocated,
};
use crate::dataset::ts_ops::{materialize_ts_columns, ts_delta, with_ts_columns};
use crate::dataset::{ColumnData, StataNum, StataVariable};
use crate::estimation::count_censored::try_replay_cmd;
use crate::estimation::estat::TimeLayout;
use crate::estimation::factor::{
    FittedColumnSpec, FittedComponent, FittedDesignSpec, ParsedTermList, UnseenLevelPolicy,
    expand_design_matrix, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::with_interrupt_rollback;
use crate::estimation::heavy_math::{aux_column_spec, combine_designs};
use crate::estimation::ivregress::{hac_meat, ts_layout_for};
use crate::estimation::ml::rows::{Numbers, SampleRows};
use crate::estimation::ml_common::{
    VceSpec, abbrev, chi2_tail, cluster_groups, cross, embed, is_ignorable_ml_option, kept_values,
    mat_vec, matmul, parse_vce, put, put_macros, put_weight_macros, screen_collinear,
    sym_invsym_pivoted, transpose,
};
use crate::estimation::postest::matching_close;
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, PredictionLink, is_level_option,
    parse_level_option,
};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::timeseries::{self, is_lost_panel, tsset_names};
use crate::estimation::xb_rows::EquationRows;
use crate::estimation::zero_inflated::typed_number;
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, Expr, eval_expr, expr_mentions_ident, parse_expr,
};
use crate::session::{MatrixCell, SessionError, StataMatrix, StataScalar, StataSession};

fn error(rc: i32, text: impl Into<String>) -> SessionError {
    SessionError::runtime(rc, text)
}

/// The panels, the times and the step of the sample for HAC. Of rows whose panel is lost, the times
/// may not repeat, also outside the sample.
fn hac_rows(session: &StataSession, sample: &SampleIndexMap) -> Result<TimeLayout, SessionError> {
    let [time, panel] = tsset_names(session);
    if !is_lost_panel(session, &panel) {
        return ts_layout_for(session, sample);
    }
    let mut all = timeseries::numbers(session, &time)?;
    all.sort_by(f64::total_cmp);
    if all.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(error(451, "repeated time values in sample"));
    }
    let times = kept_values(session, &time, sample)?;
    Ok((vec![0; times.len()], times, ts_delta(session.dataset())))
}

// Expressions with parameters in braces

/// A parameter `{b}`, or the parameters of a linear combination `{xb: x w _cons}`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Group {
    pub(crate) name: String,
    /// The expression of `{b = exp}`. The last one counts.
    pub(crate) start: Option<String>,
    /// The variables of a linear combination, without `_cons`.
    pub(crate) list: Option<String>,
    pub(crate) constant: bool,
}

/// A part of an expression with parameters.
#[derive(Clone, Debug)]
pub(crate) enum Piece {
    Text(String),
    /// A whole group, by its position.
    Group(usize),
    /// `{xb:x}` after `{xb: x w}`: the coefficient alone.
    Coefficient(usize, String),
}

impl Piece {
    fn group(&self) -> Option<usize> {
        match self {
            Self::Text(_) => None,
            Self::Group(group) | Self::Coefficient(group, _) => Some(*group),
        }
    }
}

fn invalid(text: &str) -> SessionError {
    error(198, format!("{{{text}}} invalid"))
}

/// Split an expression at its braces. A parameter that is new joins `groups`, unless these are
/// `complete`.
pub(crate) fn read_parameters(
    text: &str,
    groups: &mut Vec<Group>,
    complete: bool,
) -> Result<Vec<Piece>, SessionError> {
    if text.contains('"') {
        return Err(error(498, "strings are not allowed in an equation"));
    }
    let mut pieces = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find(['{', '}']) {
        let close = rest[open..].find('}').map(|at| open + at);
        let close = close.filter(|close| *close > open);
        let close = close.ok_or_else(|| error(198, "unbalanced braces"))?;
        pieces.push(Piece::Text(rest[..open].to_string()));
        let inner = &rest[open + 1..close];
        rest = &rest[close + 1..];
        let (name, list) = match inner.split_once(':') {
            Some((name, list)) => (name.trim(), Some(list.trim())),
            None => (inner.trim(), None),
        };
        let (name, start) = match name.split_once('=') {
            Some((name, start)) if list.is_none() => (name.trim(), Some(start.trim().to_string())),
            _ => (name, None),
        };
        let bad_list = list.is_some_and(|list| list.contains(['=', ',', '{']));
        if !(is_valid_stata_varname(name) || name == "_cons") || bad_list {
            return Err(invalid(inner));
        }
        let known = groups.iter().position(|group| group.name == name);
        let words: Vec<&str> = list.unwrap_or("").split_whitespace().collect();
        let piece = match (known, list) {
            (Some(at), None) if groups[at].list.is_none() => {
                if start.is_some() {
                    groups[at].start = start;
                }
                Piece::Group(at)
            }
            (Some(at), Some(_)) if groups[at].list.is_some() => match words[..] {
                [] => Piece::Group(at),
                [word] => Piece::Coefficient(at, word.to_string()),
                _ => return Err(invalid(inner)),
            },
            (Some(_), _) | (None, Some("")) => return Err(invalid(inner)),
            (None, _) if complete => {
                let text = format!("{{{inner}}} is not a parameter of the equations");
                return Err(error(198, text));
            }
            (None, _) => {
                let variables = |word: &&str| *word != "_cons";
                let variables: Vec<&str> = words.iter().copied().filter(variables).collect();
                groups.push(Group {
                    name: name.to_string(),
                    start,
                    list: list.map(|_| variables.join(" ")),
                    constant: words.len() > variables.len(),
                });
                Piece::Group(groups.len() - 1)
            }
        };
        pieces.push(piece);
    }
    pieces.push(Piece::Text(rest.to_string()));
    Ok(pieces)
}

/// The parameters of the groups, as the columns of one design.
#[derive(Clone)]
pub(crate) struct Layout {
    pub(crate) design: FittedDesignSpec,
    pub(crate) groups: Vec<Range<usize>>,
}

impl Layout {
    /// The factor levels of the combinations come from the sample, and their collinear variables,
    /// unless `nl` asks, which keeps them.
    pub(crate) fn new(
        session: &StataSession,
        groups: &[Group],
        lists: &[Option<ParsedTermList>],
        sample: &SampleIndexMap,
        w: &[f64],
        keep: bool,
    ) -> Result<Self, SessionError> {
        let mut design = combine_designs(&groups[0].name, &[], Vec::new());
        let rows: Vec<usize> = (0..sample.n_kept()).collect();
        for (group, list) in groups.iter().zip(lists) {
            let Some(list) = list else {
                design.columns.push(aux_column_spec(&group.name, "_cons"));
                continue;
            };
            let data = session.dataset();
            let mut own = expand_design_matrix(data, sample, list, &group.name, group.constant)?;
            if !keep {
                screen_collinear(&mut own, &rows, w, false);
            }
            design.columns.append(&mut own.spec.columns);
            design.factor_levels.append(&mut own.spec.factor_levels);
        }
        Ok(Self::of(design, groups))
    }

    /// The parameters of a design that lists them group by group.
    pub(crate) fn of(design: FittedDesignSpec, groups: &[Group]) -> Self {
        let mut first = 0;
        let mut ranges = Vec::new();
        for group in groups {
            let own = |c: &&FittedColumnSpec| c.stripe.0 == group.name;
            let own = design.columns[first..].iter().take_while(own);
            // `nl` gives a single parameter another equation.
            let count = if group.list.is_some() { own.count() } else { 1 };
            ranges.push(first..first + count);
            first += count;
        }
        let groups = ranges;
        Self { design, groups }
    }

    /// `equation:term` of a parameter, as in `e(params)`.
    fn name(&self, at: usize) -> String {
        let (equation, term) = &self.design.columns[at].stripe;
        format!("{equation}:{}", without_bn(term))
    }

    /// The column of the data that holds what a parameter multiplies: `None` for a constant.
    fn source(&self, at: usize) -> Option<String> {
        match &self.design.columns[at].components[..] {
            [FittedComponent::Constant] => None,
            [FittedComponent::Continuous { var, .. }] => Some(var.clone()),
            _ => Some(format!("gmm.{at}")),
        }
    }

    /// Add the columns of [`Self::source`] that are not variables, filled in some rows.
    pub(crate) fn add_columns(
        &self,
        session: &mut StataSession,
        rows: &[usize],
    ) -> Result<(), SessionError> {
        let missing = StataNum::from_f64(f64::NAN).to_packed_double();
        for (at, column) in self.design.columns.iter().enumerate() {
            let Some(name) = self.source(at).filter(|name| name.starts_with("gmm.")) else {
                continue;
            };
            let own = FittedDesignSpec {
                columns: vec![column.clone()],
                ..self.design.clone()
            };
            let mut cells = vec![missing; session.dataset().n_obs()];
            for &row in rows {
                let found = own.evaluate_row(session.dataset(), row, UnseenLevelPolicy::Zero)?;
                if let Some(found) = found {
                    cells[row] = StataNum::from_f64(found[0]).to_packed_double();
                }
            }
            let data = session.dataset_mut();
            if data.variable_index(&name).is_some() {
                data.remove_variable(&name)?;
            }
            let column = ColumnData::Double(cells.into_iter().collect());
            data.add_variable(StataVariable::new(name, column))?;
        }
        Ok(())
    }

    /// The text of an expression. Stata puts it together in this way, and a combination of a single
    /// variable gets no parentheses: `1/{xb:x}` is `1/{xb:x}*x`.
    fn text(
        &self,
        pieces: &[Piece],
        parameter: impl Fn(usize) -> String,
        multiplied: impl Fn(usize) -> Option<String>,
    ) -> Result<String, SessionError> {
        let mut out = String::new();
        for (i, piece) in pieces.iter().enumerate() {
            match piece {
                // Black-box: `e(sexp_1)` keeps the blanks after the last parameter.
                Piece::Text(text) if i + 1 == pieces.len() => out.push_str(text.trim_start()),
                Piece::Text(text) => out.extend(text.split_whitespace()),
                Piece::Coefficient(group, term) => {
                    let mut own = self.groups[*group].clone();
                    let found = own.find(|at| self.design.columns[*at].stripe.1 == *term);
                    out.push_str(&parameter(found.ok_or_else(|| invalid(term))?));
                }
                Piece::Group(group) => {
                    let term = |at| match multiplied(at) {
                        Some(column) => format!("{}*{column}", parameter(at)),
                        None => parameter(at),
                    };
                    let terms: Vec<String> = self.groups[*group].clone().map(term).collect();
                    match &terms[..] {
                        [term] => out.push_str(term),
                        _ => out.push_str(&format!("({})", terms.join("+"))),
                    }
                }
            }
        }
        Ok(out)
    }

    /// The text of `e(sexp_1)`.
    fn shown(&self, pieces: &[Piece]) -> Result<String, SessionError> {
        let column = |at: usize| Some(self.design.columns[at].stripe.1.clone());
        let column = |at| column(at).filter(|_| self.source(at).is_some());
        self.text(pieces, |at| format!("{{{}}}", self.name(at)), column)
    }

    /// The expression, with the names of [`parameter_name`] for the parameters. The columns that it
    /// needs join the data. An omitted column stays, since a missing value in it counts.
    pub(crate) fn expression(
        &self,
        session: &mut StataSession,
        pieces: &[Piece],
    ) -> Result<Expr, SessionError> {
        let column = |at| self.source(at).map(|_| format!("gmm_x{at}_"));
        let text = self.text(pieces, parameter_name, column)?;
        let mut parsed = parse_expr(&text)?;
        let mut series = Vec::new();
        replace(&mut parsed, &mut |name| {
            series.push(name.to_string());
            None
        });
        series.retain(|name| name.contains('.'));
        materialize_ts_columns(session, &series)?;
        replace(&mut parsed, &mut |name| {
            let at = name.strip_prefix("gmm_x")?.strip_suffix('_')?;
            Some(Expr::Ident(self.source(at.parse().ok()?)?))
        });
        Ok(parsed)
    }
}

/// Black-box: the first level of `ibn.g` is `1bn.g` in the matrices and `1.g` in the macros.
fn without_bn(term: &str) -> String {
    term.replace("bn.", ".")
}

/// What stands for a parameter in [`Layout::expression`].
fn parameter_name(at: usize) -> String {
    format!("gmm_b{at}_")
}

/// Put other nodes in place of some names. A variable with time-series operators becomes a name,
/// too: that of its column.
pub(super) fn replace(expr: &mut Expr, with: &mut impl FnMut(&str) -> Option<Expr>) {
    let name = match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => return,
        Expr::Ident(name) => name.clone(),
        Expr::TsVar { chain, var } => format!("{}.{var}", chain.prefix()),
        Expr::Subscript { index: own, .. } | Expr::Unary { expr: own, .. } => {
            return replace(own, with);
        }
        Expr::Call { args, .. } => return args.iter_mut().for_each(|own| replace(own, with)),
        Expr::Binary { left, right, .. } => {
            replace(left, with);
            return replace(right, with);
        }
    };
    *expr = with(&name).unwrap_or(Expr::Ident(name));
}

/// An expression with the values of its parameters.
pub(crate) fn with_values(expr: &Expr, b: &[f64]) -> Expr {
    let mut expr = expr.clone();
    replace(&mut expr, &mut |name| {
        let at = name.strip_prefix("gmm_b")?.strip_suffix('_')?;
        let value = b.get(at.parse::<usize>().ok()?)?;
        Some(Expr::Num(StataNum::from_f64(*value)))
    });
    expr
}

/// The values of an expression in some rows, NaN where one is missing.
pub(crate) fn values_at(
    session: &StataSession,
    expr: &Expr,
    b: &[f64],
    rows: &SampleRows,
) -> Result<Vec<f64>, SessionError> {
    let expr = with_values(expr, b);
    if let Some(values) = Numbers::in_blocks(session, &expr) {
        return Ok(values.values(session, rows));
    }
    let rows = rows.rows();
    let number = |value: StataNum| value.finite().unwrap_or(f64::NAN);
    if let Some(bound) = BoundNumExpr::compile(&expr, session, None, false) {
        let context = BoundEvalCtx::from_session(session);
        let n = session.dataset().n_obs();
        if rows.len() < n / 4 {
            // The value of a row does not depend on which others are computed.
            let values = values_in_rows(&bound, &context, rows.iter().copied());
            return Ok(values.into_iter().map(number).collect());
        }
        let mask = SampleIndexMap::from_kept_rows(n, rows.to_vec()).kept_mask();
        let all = bound.eval_pure_vec(&context, Some(&mask), session.processors());
        return Ok(rows.iter().map(|&row| number(all[row])).collect());
    }
    if BoundNumExpr::compile_with_running_sum(&expr, session, None, true).is_some() {
        let text = "sum() or random numbers in an equation with parameters";
        return Err(SessionError::not_implemented(text));
    }
    let value = |&row: &usize| Ok(number(eval_expr(&expr, session, Some(row))?.as_num()?));
    rows.iter().map(value).collect()
}

// The command

/// `instruments([equations:] varlist [, noconstant])`.
struct Instruments {
    equations: Option<Vec<usize>>,
    list: String,
    constant: bool,
}

/// `derivative([equation]/param = exp)`.
struct Derivative {
    equation: usize,
    group: usize,
    pieces: Vec<Piece>,
}

/// How a covariance matrix of the moments is computed.
#[derive(Clone)]
struct Covariance {
    kind: VceSpec,
    independent: bool,
}

/// Whether `independent` follows the kind of a matrix.
fn read_independent(raw: &str) -> Result<(&str, bool), SessionError> {
    let (kind, more) = raw.split_once(',').unwrap_or((raw, ""));
    let independent = abbrev(more.trim(), "independent", 5);
    if !(independent || more.trim().is_empty()) {
        return Err(error(198, format!("{raw} not allowed")));
    }
    Ok((kind.trim(), independent))
}

impl Covariance {
    fn read(raw: &str) -> Result<Self, SessionError> {
        let (kind, independent) = read_independent(raw)?;
        let kind = parse_vce(kind)?;
        let hac = matches!(kind, VceSpec::Hac { .. });
        if matches!(kind, VceSpec::Oim | VceSpec::Eim | VceSpec::Opg) || hac && independent {
            return Err(error(198, format!("{raw} not allowed")));
        }
        Ok(Self { kind, independent })
    }

    /// The text of `e(wmatrix)`.
    fn text(&self, n: usize) -> String {
        match &self.kind {
            VceSpec::Cluster(name) => format!("cluster {name}"),
            VceSpec::Hac { kernel, lags } => format!("hac {kernel} {}", hac_lags(*lags, n)),
            kind => kind.stata_name().to_string(),
        }
    }
}

/// Black-box: without a number all lags count.
pub(super) fn hac_lags(lags: Option<usize>, n: usize) -> usize {
    lags.unwrap_or_else(|| n.saturating_sub(2))
}

struct Options {
    /// As in `e(estimator)`.
    estimator: &'static str,
    instruments: Vec<Instruments>,
    derivatives: Vec<Derivative>,
    /// `winitial()`, with `independent` or without.
    initial: (String, bool),
    wmatrix: Covariance,
    vce: Covariance,
    from: Option<String>,
    config: OptConfig,
    /// `igmmiterate()`, `igmmeps()` and `igmmweps()`.
    iterated: (usize, f64, f64),
    log: bool,
    title: String,
    level: f64,
    /// Whether there is an option that replaying does not have.
    model: bool,
}

/// The equations and the options of a command line.
struct Command {
    groups: Vec<Group>,
    /// The names of the equations: `1`, `2`, ... without others.
    names: Vec<String>,
    equations: Vec<Vec<Piece>>,
    /// `[if] [in] [weight]`.
    qualifiers: String,
    options: Options,
}

impl Command {
    fn read(line: &str) -> Result<Self, SessionError> {
        let (main, raw) = split_options_relocated(line)?;
        let (mut groups, mut names, mut equations) = (Vec::new(), Vec::new(), Vec::new());
        let mut rest = main.trim();
        while rest.starts_with('(') {
            let close = matching_close(rest.as_bytes(), 0, b'(', b')');
            let close = close.ok_or_else(|| error(198, "unbalanced ()"))?;
            let inner = &rest[1..close];
            rest = rest[close + 1..].trim_start();
            let end = inner.find([':', '{', '(', '"']).unwrap_or(0);
            let (name, text) = match inner[end..].strip_prefix(':') {
                Some(text) => (inner[..end].trim().to_string(), text),
                None => ((equations.len() + 1).to_string(), inner),
            };
            if name.is_empty() || name.contains(char::is_whitespace) || names.contains(&name) {
                return Err(error(198, format!("invalid equation name {name}")));
            }
            names.push(name);
            equations.push(read_parameters(text, &mut groups, false)?);
        }
        if equations.is_empty() && !rest.is_empty() {
            return Err(SessionError::not_implemented("gmm with a program"));
        }
        let options = Options::read(&raw, &names, &mut groups)?;
        let qualifiers = rest.to_string();
        Ok(Self {
            groups,
            names,
            equations,
            qualifiers,
            options,
        })
    }
}

/// The position of an equation by its name or number.
fn position(names: &[String], name: &str) -> Option<usize> {
    let named = names.iter().position(|own| own == name);
    let number = name.trim_start_matches('#').parse::<usize>().ok();
    let number = number.and_then(|number| number.checked_sub(1));
    named.or(number.filter(|at| *at < names.len()))
}

impl Options {
    fn read(raw: &str, names: &[String], groups: &mut Vec<Group>) -> Result<Self, SessionError> {
        let robust = Covariance::read("robust")?;
        let mut out = Self {
            estimator: "",
            instruments: Vec::new(),
            derivatives: Vec::new(),
            initial: ("unadjusted".to_string(), false),
            wmatrix: robust.clone(),
            vce: robust,
            from: None,
            config: OptConfig::default(),
            iterated: (300, 1e-6, 1e-6),
            log: true,
            title: "GMM estimation".to_string(),
            level: DEFAULT_CONFIDENCE_LEVEL,
            model: false,
        };
        out.config.maximize = false;
        let (mut wmatrix, mut vce, mut igmm_only) = (None, None, false);
        for OptionToken { name, arg, .. } in split_option_tokens(raw) {
            let word = name.as_str();
            let is = |full: &str, least: usize| abbrev(word, full, least);
            let refused = || error(198, format!("option {word} not allowed"));
            let number = |raw: &str| typed_number(raw).filter(|v| *v >= 0.0).ok_or_else(refused);
            let before = std::mem::replace(&mut out.model, true);
            let mut estimators = ["onestep", "twostep", "igmm"].into_iter();
            let estimator = estimators.find(|full| is(full, 3));
            match (word, arg.as_deref()) {
                (_, None) if estimator.is_some() => {
                    let own = estimator.unwrap_or_default();
                    if !["", own].contains(&out.estimator) {
                        return Err(error(184, "one estimator only"));
                    }
                    out.estimator = own;
                }
                (_, Some(raw)) if is("instruments", 4) => {
                    let (list, more) = split_options(raw);
                    let (own, list) = match list.split_once(':') {
                        Some((own, list)) => (Some(own), list),
                        None => (None, list),
                    };
                    let constant = more.trim().is_empty();
                    if !(constant || abbrev(more.trim(), "noconstant", 5)) {
                        return Err(refused());
                    }
                    let find = |name: &str| {
                        let number = name.starts_with(|c: char| c.is_ascii_digit());
                        let rc = if number { 198 } else { 498 };
                        position(names, name).ok_or_else(|| error(rc, "no such equation"))
                    };
                    let own = own.map(|own| own.split_whitespace().map(find).collect());
                    out.instruments.push(Instruments {
                        equations: own.transpose()?,
                        list: list.trim().to_string(),
                        constant,
                    });
                }
                (_, Some(raw)) if is("derivative", 5) => {
                    let parts = raw.split_once('=').and_then(|(left, right)| {
                        let (equation, name) = left.split_once('/')?;
                        let group = groups.iter().position(|group| group.name == name.trim());
                        Some((equation.trim(), group?, right.trim()))
                    });
                    let wrong = || error(498, "invalid derivative()");
                    let (equation, group, text) = parts.ok_or_else(wrong)?;
                    if text.is_empty() {
                        return Err(refused());
                    }
                    let equation = if equation.is_empty() { "1" } else { equation };
                    out.derivatives.push(Derivative {
                        equation: position(names, equation).ok_or_else(wrong)?,
                        group,
                        pieces: read_parameters(text, groups, true)?,
                    });
                }
                (_, Some(raw)) if is("winitial", 5) => {
                    let (kind, independent) = read_independent(raw)?;
                    let kind = match kind {
                        kind if abbrev(kind, "unadjusted", 2) => "unadjusted",
                        kind if abbrev(kind, "identity", 1) => "identity",
                        kind if kind.split_whitespace().next() == Some("xt") => {
                            return Err(SessionError::not_implemented("gmm, winitial(xt)"));
                        }
                        kind => kind,
                    };
                    out.initial = (kind.to_string(), independent);
                }
                (_, Some(raw)) if is("wmatrix", 4) => wmatrix = Some(Covariance::read(raw)?),
                ("vce", Some(raw)) => vce = Some(Covariance::read(raw)?),
                ("from", Some(raw)) => out.from = Some(raw.trim().trim_matches('"').to_string()),
                (_, Some("gn")) if is("technique", 4) => {}
                (_, _)
                    if is("technique", 4)
                        || is("center", 4)
                        || is("quickderivatives", 6)
                        || is("variables", 3)
                        || is("xtinstruments", 6)
                        || word == "title2" =>
                {
                    return Err(SessionError::not_implemented(format!("gmm, {word}")));
                }
                (_, Some(raw)) if word == "conv_maxiter" || is("iterate", 3) => {
                    out.config.max_iter = number(raw)? as usize;
                }
                (_, Some(raw)) if word == "conv_ptol" || is("tolerance", 3) => {
                    out.config.ptol = number(raw)?;
                }
                ("conv_vtol", Some(raw)) => out.config.vtol = number(raw)?,
                (_, Some(raw)) if is("igmmiterate", 6) => {
                    (out.iterated.0, igmm_only) = (number(raw)? as usize, true);
                }
                ("igmmeps", Some(raw)) => (out.iterated.1, igmm_only) = (number(raw)?, true),
                ("igmmweps", Some(raw)) => (out.iterated.2, igmm_only) = (number(raw)?, true),
                ("title", Some(raw)) => out.title = raw.trim().trim_matches('"').to_string(),
                (_, None) if is("nolog", 5) => out.log = false,
                ("log" | "coeflegend", None) | ("tracelevel", Some(_)) => {}
                _ if is_level_option(word) => {
                    (out.level, out.model) = (parse_level_option(arg.as_deref())?, before);
                }
                ("noheader" | "notable" | "noconstant" | "eform" | "small", _) => {
                    return Err(refused());
                }
                _ if is_ignorable_ml_option(word) => out.model = before,
                _ => return Err(refused()),
            }
        }
        if out.estimator != "igmm" && igmm_only {
            return Err(error(198, "option igmm required"));
        }
        if out.estimator == "onestep" && wmatrix.is_some() {
            return Err(error(198, "wmatrix() not allowed with onestep"));
        }
        if out.estimator.is_empty() {
            out.estimator = "twostep";
        }
        // Black-box: each of the two follows the other one, and both are independent or none.
        if let (Some(w), Some(v)) = (&wmatrix, &vce)
            && w.independent != v.independent
        {
            return Err(error(198, "independent goes in both wmatrix() and vce()"));
        }
        out.wmatrix = wmatrix.clone().or(vce.clone()).unwrap_or(out.wmatrix);
        out.vce = vce.or(wmatrix).unwrap_or(out.vce);
        Ok(out)
    }
}

// The moments

/// An instrument of an equation. One that is omitted has no values.
struct Instrument {
    equation: usize,
    name: String,
    values: Option<Vec<f64>>,
}

/// The equations over the sample.
struct Model {
    sample: SampleIndexMap,
    rows: SampleRows,
    /// The weights, and their sum. Analytic and sampling weights sum to the observations.
    w: Vec<f64>,
    total: f64,
    /// Whether a weight counts observations.
    counts: bool,
    weight: Option<WeightSpec>,
    layout: Layout,
    residuals: Vec<Expr>,
    /// `derivative()`, by equation and by group.
    derivatives: Option<Vec<Vec<Option<Expr>>>>,
    instruments: Vec<Instrument>,
    clusters: Option<(Vec<usize>, usize)>,
    times: Option<TimeLayout>,
    /// The parameters that are not omitted.
    free: Vec<usize>,
}

impl Model {
    /// The instruments that are not omitted.
    fn used(&self) -> impl Iterator<Item = (usize, &Vec<f64>)> {
        let all = self.instruments.iter();
        all.filter_map(|z| Some((z.equation, z.values.as_ref()?)))
    }

    /// Black-box: `e(init)` keeps what `from()` gives an omitted parameter, but its value is zero.
    fn at_start(&self, typed: &[f64]) -> Vec<f64> {
        let mut b = vec![0.0; typed.len()];
        self.free.iter().for_each(|&at| b[at] = typed[at]);
        b
    }

    /// The residuals of the equations, from the values of all parameters.
    fn residuals(&self, session: &StataSession, b: &[f64]) -> Result<Vec<Vec<f64>>, SessionError> {
        let values = |own: &Expr| values_at(session, own, b, &self.rows);
        self.residuals.iter().map(values).collect()
    }

    /// The mean of an instrument times the values of its equation.
    fn moment(&self, z: &[f64], u: &[f64]) -> f64 {
        let products = z.iter().zip(u).zip(&self.w);
        products.map(|((z, u), w)| w * z * u).sum::<f64>() / self.total
    }

    /// The moments. With `known`, only those of the equations with the parameter are new.
    fn moments(
        &self,
        session: &StataSession,
        b: &[f64],
        known: Option<(usize, &[f64])>,
    ) -> Result<Vec<f64>, SessionError> {
        let mut out = Vec::new();
        for (equation, residual) in self.residuals.iter().enumerate() {
            let own = self.used().filter(|(own, _)| *own == equation);
            if let Some((at, known)) = known
                && !expr_mentions_ident(residual, &parameter_name(at))
            {
                out.extend_from_slice(&known[out.len()..][..own.count()]);
                continue;
            }
            let u = values_at(session, residual, b, &self.rows)?;
            out.extend(own.map(|(_, z)| self.moment(z, &u)));
        }
        Ok(out)
    }

    /// The derivatives of the moments (rows) by the free parameters, from `derivative()`.
    fn slopes(&self, session: &StataSession, b: &[f64]) -> Result<Option<Vec<f64>>, SessionError> {
        let Some(derivatives) = &self.derivatives else {
            return Ok(None);
        };
        let k = self.free.len();
        let mut out = vec![0.0; self.used().count() * k];
        for (equation, own) in derivatives.iter().enumerate() {
            for (j, &at) in self.free.iter().enumerate() {
                let group = self.layout.groups.iter().position(|own| own.contains(&at));
                let Some(expr) = group.and_then(|group| own[group].as_ref()) else {
                    continue;
                };
                let mut slope = values_at(session, expr, b, &self.rows)?;
                if let Some(name) = self.layout.source(at) {
                    let x = values_at(session, &Expr::Ident(name), b, &self.rows)?;
                    slope.iter_mut().zip(x).for_each(|(s, x)| *s *= x);
                }
                for (i, (_, z)) in self.used().enumerate().filter(|(_, z)| z.0 == equation) {
                    out[i * k + j] = self.moment(z, &slope);
                }
            }
        }
        if out.iter().any(|slope| slope.is_nan()) {
            return Err(error(416, "derivatives returned missing values"));
        }
        Ok(Some(out))
    }

    /// The derivatives of the moments for the variance, and the last point at which they were found.
    ///
    /// Black-box: as `deriv()` with the bounds 1e-9 and 1e-2, for each moment and parameter.
    fn final_slopes(
        &self,
        session: &StataSession,
        b: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), SessionError> {
        let mut last = b.to_vec();
        if let Some(slopes) = self.slopes(session, b)? {
            return Ok((slopes, last));
        }
        let here = self.moments(session, b, None)?;
        let k = self.free.len();
        let mut out = vec![0.0; here.len() * k];
        for (j, &at) in self.free.iter().enumerate() {
            let unit = (b[at].abs() + 1e-3) * 1e-3;
            // The moments search on their own, but most steps are the same.
            let mut seen: BTreeMap<u64, Vec<f64>> = BTreeMap::new();
            for (i, &f0) in here.iter().enumerate() {
                let mut along = |step: f64| {
                    last.copy_from_slice(b);
                    last[at] += single(step * unit);
                    let moved = match seen.entry(step.to_bits()) {
                        Entry::Occupied(known) => known.into_mut(),
                        Entry::Vacant(new) => {
                            let moved = self.moments(session, &last, Some((at, &here)));
                            new.insert(moved.map_err(Stop::Eval)?)
                        }
                    };
                    Ok(Some(moved[i]).filter(|value| value.is_finite()))
                };
                let found = sides(&mut along, f0, 1.0, [1e-9, 1e-2], None, true);
                let found = found.map_err(|stop| match stop {
                    Stop::Eval(error) => error,
                    Stop::Flat => error(430, NO_DERIVATIVES),
                })?;
                if found.step != 0.0 {
                    let apart = 2.0 * single(found.step * unit);
                    out[i * k + j] = (found.above - found.below) / apart;
                }
            }
        }
        Ok((out, last))
    }

    /// The covariance matrix of the moments of the observations.
    fn covariance(&self, spec: &Covariance, u: &[Vec<f64>]) -> Vec<f64> {
        let used: Vec<(usize, &Vec<f64>)> = self.used().collect();
        let (n, q) = (self.sample.n_kept(), used.len());
        let table = |cell: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            (0..n * q).map(|at| cell(at / q, at % q)).collect()
        };
        let h = |i: usize, a: usize| used[a].1[i] * u[used[a].0][i];
        let mut out = match (&spec.kind, &self.clusters, &self.times) {
            (VceSpec::Unadjusted, _, _) => {
                let z = table(&|i, a| used[a].1[i]);
                let mut out = cross(&z, &z, &self.w, n, q, q);
                for (at, cell) in out.iter_mut().enumerate() {
                    *cell *= self.moment(&u[used[at / q].0], &u[used[at % q].0]);
                }
                out
            }
            (VceSpec::Cluster(_), Some((ids, groups)), _) => {
                let mut sums = vec![0.0; groups * q];
                for (i, id) in ids.iter().enumerate() {
                    (0..q).for_each(|a| sums[id * q + a] += self.w[i] * h(i, a));
                }
                cross(&sums, &sums, &vec![1.0; *groups], *groups, q, q)
            }
            (kind, _, times) => {
                let scale = |w: f64| if self.counts { w.sqrt() } else { w };
                let h = table(&|i, a| scale(self.w[i]) * h(i, a));
                match (kind, times) {
                    // Black-box: unlike in `ivregress`, `delta()` of `tsset` does not scale the lags.
                    (VceSpec::Hac { kernel, lags }, Some((panels, times, _))) => {
                        hac_meat(&h, q, panels, times, 1.0, kernel, hac_lags(*lags, n))
                    }
                    _ => cross(&h, &h, &vec![1.0; n], n, q, q),
                }
            }
        };
        for (at, cell) in out.iter_mut().enumerate() {
            let apart = used[at / q].0 != used[at % q].0;
            *cell *= if apart && spec.independent { 0.0 } else { 1.0 };
            *cell /= self.total;
        }
        out
    }
}

/// `m'Wm`, with Gauss-Newton derivatives.
///
/// Black-box: the derivatives of the moments come from the steps that change their sum by 1e-4 to 1e-3
/// of itself. The scale of a step is kept from one call to the next one.
struct Criterion<'a> {
    session: &'a StataSession,
    model: &'a Model,
    weight: &'a [f64],
    /// The values of all parameters, for those that are omitted.
    all: Vec<f64>,
    scale: Vec<f64>,
    stuck: Option<f64>,
    /// The parameters of the last evaluation.
    last: Vec<f64>,
}

impl Criterion<'_> {
    /// The derivatives of the moments (rows) by the free parameters at `b`.
    fn slopes(&mut self, b: &[f64], here: &[f64]) -> Result<Vec<f64>, Stop<SessionError>> {
        let model = self.model;
        if let Some(slopes) = model.slopes(self.session, b).map_err(Stop::Eval)? {
            return Ok(slopes);
        }
        let k = model.free.len();
        let mut out = vec![0.0; here.len() * k];
        for (j, &at) in model.free.iter().enumerate() {
            let unit = (b[at].abs() + 1e-3) * 1e-3;
            let mut seen: Vec<(f64, Vec<f64>)> = Vec::new();
            let mut along = |step: f64| {
                if step.abs() > MAX_STEP {
                    return Ok(None);
                }
                self.last.copy_from_slice(b);
                self.last[at] += single(step);
                let moved = model.moments(self.session, &self.last, Some((at, here)));
                let moved = moved.map_err(Stop::Eval)?;
                let value: f64 = moved.iter().sum();
                seen.push((step, moved));
                Ok(Some(value).filter(|value| value.is_finite()))
            };
            let (f0, bounds) = (here.iter().sum(), [1e-4, 1e-3]);
            let start = self.scale[j] * unit;
            let found = sides(&mut along, f0, start, bounds, Some(bounds), false)?;
            let side = |step: f64| seen.iter().rev().find(|(own, _)| *own == step);
            if let (Some((_, above)), Some((_, below))) = (side(found.step), side(-found.step)) {
                for (i, (above, below)) in above.iter().zip(below).enumerate() {
                    out[i * k + j] = (above - below) / (2.0 * single(found.step));
                }
            }
            self.scale[j] = found.step / unit;
        }
        Ok(out)
    }
}

impl OptEvaluator<SessionError> for Criterion<'_> {
    fn dim(&self) -> usize {
        self.model.free.len()
    }

    fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, SessionError> {
        let mut all = self.all.clone();
        for (&at, value) in self.model.free.iter().zip(b) {
            all[at] = *value;
        }
        let m = self.model.moments(self.session, &all, None)?;
        self.last.clone_from(&all);
        let mut out = EvalOutput {
            value: Some(form(self.weight, &m)).filter(|value| value.is_finite()),
            grad: None,
            hess: None,
            scores: None,
            opg: None,
        };
        self.stuck = None;
        if let Some(f0) = out.value.filter(|_| todo > 0) {
            let (q, k) = (m.len(), b.len());
            match self.slopes(&all, &m) {
                Ok(slopes) => {
                    let weighted = matmul(&transpose(&slopes, q, k), self.weight, k, q, q);
                    let twice = |cells: Vec<f64>| cells.into_iter().map(|v| 2.0 * v).collect();
                    out.grad = Some(twice(matmul(&weighted, &m, k, q, 1)));
                    out.hess = Some(twice(matmul(&weighted, &slopes, k, q, k)));
                }
                Err(Stop::Flat) => (out.value, self.stuck) = (None, Some(f0)),
                Err(Stop::Eval(error)) => return Err(error),
            }
        }
        Ok(out)
    }

    fn stuck(&self) -> Option<f64> {
        self.stuck
    }

    fn has_grad(&self) -> bool {
        true
    }

    fn has_hess(&self) -> bool {
        true
    }

    fn check_cancel(&self) -> Result<(), SessionError> {
        match self.session.cancel_token().is_cancelled() {
            true => Err(SessionError::interrupted()),
            false => Ok(()),
        }
    }
}

/// `m'Wm`.
fn form(weight: &[f64], m: &[f64]) -> f64 {
    let turned = mat_vec(weight, m, m.len());
    turned.iter().zip(m).map(|(x, y)| x * y).sum()
}

// Estimation

/// Execute `gmm`.
pub(crate) fn exec_gmm(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            let command = Command::read(rest)?;
            if !command.equations.is_empty() {
                let (model, start) = prepare(session, &command)?;
                return fit(session, &command, rest.trim(), &model, &start);
            }
            let options = &command.options;
            let last = session.active_estimation().map(|est| est.cmd.as_str());
            if options.model && last == Some("gmm") {
                return Err(error(198, "invalid syntax"));
            }
            let display = DisplayOptions::default();
            try_replay_cmd(session, "gmm", "", options.level, display).map(|_| ())
        })
    })
}

/// The terms of a varlist. Its time series join the data.
pub fn read_list(session: &mut StataSession, list: &str) -> Result<ParsedTermList, SessionError> {
    let list = expand_plain_wildcards(session.dataset(), list)?;
    let parsed = parse_factor_varlist(&list)?;
    materialize_ts_columns(session, &parsed.referenced_variables())?;
    Ok(parsed)
}

/// What Stata says for whatever is wrong in the expression of an equation.
fn unusable(wrong: SessionError) -> SessionError {
    match wrong.rc() {
        1 | 199 => wrong,
        _ => error(498, format!("invalid equation: {wrong}")),
    }
}

/// The model over the rows `kept`, which have the weights `w`. The lists are those of the linear
/// combinations and those of the instruments.
fn build_model(
    session: &mut StataSession,
    command: &Command,
    (combinations, lists): &(Vec<Option<ParsedTermList>>, Vec<ParsedTermList>),
    kept: &[usize],
    mut w: Vec<f64>,
    weight: Option<WeightSpec>,
) -> Result<Model, SessionError> {
    let n = kept.len();
    let sample = SampleIndexMap::from_kept_rows(session.dataset().n_obs(), kept.to_vec());
    let mut total: f64 = w.iter().sum();
    let kind = weight.as_ref().map(|weight| weight.kind);
    let counts = matches!(kind, Some(WeightKind::Frequency | WeightKind::Importance));
    if !counts {
        w.iter_mut().for_each(|w| *w *= n as f64 / total);
        total = n as f64;
    }
    let layout = Layout::new(session, &command.groups, combinations, &sample, &w, false)?;
    layout.add_columns(session, kept)?;
    let mut residuals = Vec::new();
    for pieces in &command.equations {
        residuals.push(layout.expression(session, pieces).map_err(unusable)?);
    }

    // Black-box: there are derivatives by all parameters of an equation, or none.
    let wrong = |text: &str| error(498, format!("derivative(): {text}"));
    let mut derivatives = vec![vec![None; command.groups.len()]; residuals.len()];
    for own in &command.options.derivatives {
        let expr = layout.expression(session, &own.pieces).map_err(unusable)?;
        if derivatives[own.equation][own.group].replace(expr).is_some() {
            return Err(wrong("given twice"));
        }
    }
    let given = !command.options.derivatives.is_empty();
    for (own, pieces) in derivatives.iter().zip(&command.equations) {
        for (group, expr) in own.iter().enumerate() {
            let has = pieces.iter().any(|piece| piece.group() == Some(group));
            if given && expr.is_some() != has {
                return Err(wrong("one for each parameter of each equation"));
            }
        }
    }

    // Black-box: a collinear instrument leaves its list only, not another list of the equation.
    let rows: Vec<usize> = (0..n).collect();
    let mut instruments = Vec::new();
    let none = ParsedTermList::default();
    for equation in 0..residuals.len() {
        let given = command.options.instruments.iter().zip(lists);
        let given = given.filter(|(own, _)| match &own.equations {
            Some(equations) => equations.contains(&equation),
            None => true,
        });
        let mut own: Vec<_> = given.map(|(own, list)| (list, own.constant)).collect();
        if own.is_empty() {
            own.push((&none, true));
        }
        for (list, constant) in own {
            let mut design = expand_design_matrix(session.dataset(), &sample, list, "", constant)?;
            screen_collinear(&mut design, &rows, &w, false);
            let columns = design.spec.columns.into_iter().zip(design.full_columns);
            instruments.extend(columns.map(|(column, values)| Instrument {
                equation,
                name: column.stripe.1,
                values: (!column.is_omitted).then_some(values),
            }));
        }
    }
    let mut model = Model {
        rows: SampleRows::new(Arc::new(sample.kept_rows().to_vec())),
        sample,
        w,
        total,
        counts,
        weight,
        residuals,
        derivatives: given.then_some(derivatives),
        instruments,
        clusters: None,
        times: None,
        free: layout.design.active_col_indices(),
        layout,
    };
    let mut cluster: Option<String> = None;
    for spec in [&command.options.wmatrix, &command.options.vce] {
        match &spec.kind {
            VceSpec::Cluster(name) => {
                let name = resolve_varlist(session.dataset(), name, false);
                let name = name.map_err(|_| error(198, "invalid cluster()"))?;
                let column = session.dataset().variable(&name[0]);
                let missing = |row: &usize| {
                    let cell = column.and_then(|column| column.data().get(*row));
                    cell.is_none_or(|cell| cell.is_missing())
                };
                if kept.iter().any(missing) {
                    return Err(error(498, format!("{} has missing values", name[0])));
                }
                if cluster
                    .replace(name[0].clone())
                    .is_some_and(|other| other != name[0])
                {
                    return Err(error(
                        498,
                        "wmatrix() and vce() need the same cluster variable",
                    ));
                }
                model.clusters = Some(cluster_groups(session, &name[0], &model.sample, &rows)?);
            }
            VceSpec::Hac { .. } => model.times = Some(hac_rows(session, &model.sample)?),
            _ => {}
        }
    }
    Ok(model)
}

/// The model over its sample, and the starting values.
fn prepare(
    session: &mut StataSession,
    command: &Command,
) -> Result<(Model, Vec<f64>), SessionError> {
    let options = &command.options;
    if command.groups.is_empty() {
        return Err(error(111, "no parameters declared"));
    }
    let (qualifiers, weight) =
        extract_weight_clause_with_default(&command.qualifiers, WeightKind::Analytic)?;
    let kind = weight.as_ref().map(|weight| weight.kind);
    let (left, if_expr, in_range) = extract_if_in(&qualifiers)?;
    if !left.trim().is_empty() {
        return Err(error(198, format!("{left} invalid")));
    }
    let kinds = [&options.wmatrix.kind, &options.vce.kind];
    if kind == Some(WeightKind::Probability) && kinds.contains(&&VceSpec::Unadjusted) {
        return Err(error(404, "unadjusted not allowed with pweights"));
    }
    if kinds.iter().any(|kind| matches!(kind, VceSpec::Hac { .. })) {
        match kind {
            Some(WeightKind::Frequency) => return Err(error(498, "fweights not allowed with hac")),
            Some(WeightKind::Probability) => {
                return Err(error(404, "pweights not allowed with hac"));
            }
            // Black-box: from the first lag on, Stata multiplies the weights of the two rows.
            Some(WeightKind::Importance) => return Err(error(199, "gmm: iweights with hac")),
            _ => {}
        }
    }

    let mut lists = (Vec::new(), Vec::new());
    for group in &command.groups {
        let list = group.list.as_ref().map(|list| read_list(session, list));
        lists.0.push(list.transpose()?);
    }
    for own in &options.instruments {
        lists.1.push(read_list(session, &own.list)?);
    }
    let all = lists.0.iter().flatten().chain(&lists.1);
    let spec = SampleRoleSpec {
        if_expr,
        in_range,
        required_numeric_vars: all.flat_map(ParsedTermList::referenced_variables).collect(),
        required_any_type_vars: Vec::new(),
        weight: weight.clone(),
    };
    let sample = build_estimation_sample(session, &spec)?;

    // Black-box: a row with a residual that is missing at the starting values leaves the sample.
    let mut kept = sample.kept_rows().to_vec();
    let w = sample.weights().map(<[f64]>::to_vec);
    let mut w = w.unwrap_or_else(|| vec![1.0; kept.len()]);
    let (model, start) = loop {
        if kept.is_empty() {
            return Err(error(2000, "no observations"));
        }
        let model = build_model(session, command, &lists, &kept, w.clone(), weight.clone())?;
        let mut start = vec![0.0; model.layout.design.columns.len()];
        for (group, range) in command.groups.iter().zip(&model.layout.groups) {
            if let Some(text) = &group.start {
                let value = eval_expr(&parse_expr(text)?, session, Some(0))?.as_num()?;
                start[range.start] = value.finite().unwrap_or(0.0);
            }
        }
        if let Some(raw) = &options.from {
            read_start(session, raw, &model.layout, &mut start)?;
        }
        let u = model.residuals(session, &model.at_start(&start));
        let u = u.map_err(unusable)?;
        let complete = |i: &usize| u.iter().all(|u| !u[*i].is_nan());
        let complete: Vec<usize> = (0..kept.len()).filter(complete).collect();
        if complete.is_empty() {
            return Err(error(498, "no residuals at the starting values"));
        }
        if complete.len() == kept.len() {
            break (model, start);
        }
        w = complete.iter().map(|&i| w[i]).collect();
        kept = complete.iter().map(|&i| kept[i]).collect();
    };
    let k = model.free.len();
    if kept.len() < k {
        return Err(error(2001, "insufficient observations"));
    }
    if model.used().count() < k {
        return Err(error(481, "more parameters than moments"));
    }
    Ok((model, start))
}

/// The weight matrix of the first step.
fn initial_weight(
    session: &StataSession,
    model: &Model,
    options: &Options,
) -> Result<Vec<f64>, SessionError> {
    let q = model.used().count();
    match options.initial.0.as_str() {
        "identity" => {
            let cell = |at| f64::from(u8::from(at / q == at % q));
            Ok((0..q * q).map(cell).collect())
        }
        "unadjusted" => {
            let spec = Covariance {
                kind: VceSpec::Unadjusted,
                independent: options.initial.1,
            };
            let ones = vec![vec![1.0; model.w.len()]; model.residuals.len()];
            let (inverse, rank) = sym_invsym_pivoted(&model.covariance(&spec, &ones), q);
            if rank < q {
                let none = options.instruments.is_empty();
                let text = "initial weight matrix not positive definite";
                return Err(error(if none { 498 } else { 506 }, text));
            }
            Ok(inverse)
        }
        name => {
            let matrix = session.matrix(name);
            let matrix = matrix.ok_or_else(|| error(198, format!("matrix {name} not found")))?;
            if (matrix.rows, matrix.cols) != (q, q) {
                return Err(error(503, format!("{name} must be {q} x {q}")));
            }
            let cells = numbers(matrix);
            cells.ok_or_else(|| error(504, format!("{name} has missing values")))
        }
    }
}

/// The cells of a matrix without missing values.
fn numbers(matrix: &StataMatrix) -> Option<Vec<f64>> {
    let number = |cell: &MatrixCell| match cell {
        MatrixCell::Finite(value) => Some(*value),
        MatrixCell::Missing(_) => None,
    };
    matrix.values.iter().map(number).collect()
}

/// The starting values of `from()`: pairs of names and values, or a matrix.
fn read_start(
    session: &StataSession,
    raw: &str,
    layout: &Layout,
    b: &mut Vec<f64>,
) -> Result<(), SessionError> {
    let unusable = || error(480, format!("from({raw}) invalid"));
    let words: Vec<&str> = raw.split_whitespace().collect();
    if let [name] = words[..] {
        let row = session.matrix(name).filter(|own| own.rows == 1);
        let cells = row.and_then(numbers);
        *b = cells
            .filter(|own| own.len() == b.len())
            .ok_or_else(unusable)?;
        return Ok(());
    }
    for pair in words.chunks(2) {
        let [name, value] = pair else {
            return Err(unusable());
        };
        let named = |column: &FittedColumnSpec| {
            let (equation, term) = &column.stripe;
            match name.split_once(':') {
                Some((own, other)) => equation == own && term == other,
                None => term == name || equation == name && term == "_cons",
            }
        };
        let at = layout.design.columns.iter().position(named);
        b[at.ok_or_else(unusable)?] = typed_number(value).ok_or_else(unusable)?;
    }
    Ok(())
}

/// The largest relative difference, as Mata's `mreldif()`.
fn difference(new: &[f64], old: &[f64]) -> f64 {
    let each = |(x, y): (&f64, &f64)| (x - y).abs() / (y.abs() + 1.0);
    new.iter().zip(old).map(each).fold(0.0, f64::max)
}

pub(super) type Names = Vec<(String, String)>;

/// `r1`, `r2`, ...
fn numbered(letter: char, count: usize) -> Names {
    let names = (1..=count).map(|i| (String::new(), format!("{letter}{i}")));
    names.collect()
}

pub(super) fn matrix(rows: &Names, cols: &Names, cells: Vec<f64>) -> StataMatrix {
    let cells = cells.into_iter().map(MatrixCell::Finite).collect();
    StataMatrix::new(rows.len(), cols.len(), rows.clone(), cols.clone(), cells)
}

/// Fit the model step by step, and leave the results.
#[allow(clippy::too_many_lines)]
fn fit(
    session: &mut StataSession,
    command: &Command,
    line: &str,
    model: &Model,
    start: &[f64],
) -> Result<(), SessionError> {
    let options = &command.options;
    let (n, k) = (model.sample.n_kept(), model.free.len());
    let q = model.used().count();
    let mut log = Vec::new();
    // The estimates, the point of the last evaluation, and whether the step converged.
    let mut minimize = |weight: &[f64], start: &[f64]| -> Result<_, SessionError> {
        let mut criterion = Criterion {
            session,
            model,
            weight,
            all: start.to_vec(),
            scale: vec![1.0; k],
            stuck: None,
            last: start.to_vec(),
        };
        let from: Vec<f64> = model.free.iter().map(|&at| start[at]).collect();
        let found = optimize_derivative(&mut criterion, &from, &options.config)?;
        if found.error_code != 0 {
            return Err(error(found.return_code, found.error_text));
        }
        let mut b = start.to_vec();
        for (&at, value) in model.free.iter().zip(&found.params) {
            b[at] = *value;
        }
        log.push(found.ilog);
        Ok((b, criterion.last, found.converged))
    };
    let next_weight = |b: &[f64], spec: &Covariance| -> Result<Vec<f64>, SessionError> {
        let matrix = model.covariance(spec, &model.residuals(session, b)?);
        Ok(sym_invsym_pivoted(&matrix, q).0)
    };
    let first = initial_weight(session, model, options)?;
    let mut weight = first.clone();
    let (mut b, mut last, mut converged) = minimize(&weight, &model.at_start(start))?;
    let mut steps = 1;
    let (most, eps, weps) = match options.estimator {
        "igmm" => options.iterated,
        _ => (2, 0.0, 0.0),
    };
    while options.estimator != "onestep" && converged {
        // Black-box: an unadjusted matrix takes the residuals that the last derivative left behind.
        let unadjusted = options.wmatrix.kind == VceSpec::Unadjusted;
        let at = if unadjusted { &last } else { &b };
        let new_weight = next_weight(at, &options.wmatrix)?;
        let (new, new_last, found) = minimize(&new_weight, &b)?;
        // Black-box: it is enough that one of the two has settled.
        let close = difference(&new, &b) < eps || difference(&new_weight, &weight) < weps;
        (b, last, weight, converged) = (new, new_last, new_weight, found);
        steps += 1;
        if close || steps >= most {
            converged &= close || options.estimator == "twostep";
            break;
        }
    }

    // Black-box: after one step the criterion that is reported has an unadjusted matrix, unless the
    // user gave one. The first matrix decides whether e(W) and V have it, too.
    let m = model.moments(session, &b, None)?;
    let (slopes, last) = model.final_slopes(session, &b)?;
    let plain_vce = options.vce.kind == VceSpec::Unadjusted;
    let after_one = |at: &[f64], independent: bool| {
        let kind = VceSpec::Unadjusted;
        next_weight(at, &Covariance { kind, independent })
    };
    let one_step = Some(options.initial.0.as_str()).filter(|_| options.estimator == "onestep");
    let reported = match one_step {
        Some("unadjusted") => after_one(&last, options.initial.1)?,
        Some("identity") => after_one(&b, options.vce.independent)?,
        _ => weight.clone(),
    };
    let identity = one_step == Some("identity");
    let stored = [&weight, &reported][usize::from(identity || plain_vce)];
    let bread = |weight: &[f64]| {
        let left = matmul(&transpose(&slopes, q, k), weight, k, q, q);
        let inverse = sym_invsym_pivoted(&matmul(&left, &slopes, k, q, k), k).0;
        (left, inverse)
    };
    // Black-box: with as many moments as parameters every matrix gives the same variance, and Stata
    // finds it where the last one lacks rank, as with fewer clusters than parameters.
    let lacks = q == k && sym_invsym_pivoted(&weight, q).1 < q;
    let s = model.covariance(&options.vce, &model.residuals(session, &b)?);
    let v = if plain_vce {
        bread([&reported, &weight][usize::from(identity)]).1
    } else {
        let (left, inverse) = bread([&weight, &first][usize::from(lacks)]);
        let half = matmul(&inverse, &left, k, k, q);
        let meat = matmul(&half, &s, k, q, q);
        matmul(&meat, &transpose(&half, k, q), k, q, k)
    };
    let whole = |v: &[f64]| {
        let v: Vec<f64> = v.iter().map(|v| v / model.total).collect();
        embed(&vec![0.0; k], &v, &model.free, b.len()).1
    };

    // The results.
    let (layout, groups) = (&model.layout, &command.groups);
    let columns = layout.design.columns.iter();
    let stripes: Names = columns.map(|column| column.stripe.clone()).collect();
    let q_reported = form(&reported, &m);
    // Black-box: only the parameters after the last variables count.
    let plain = |group: &&Group| group.list.as_ref().is_none_or(String::is_empty);
    let plain = groups.iter().rev().take_while(plain);
    // Black-box: e(J_df) counts the parameters with a variance, not the rank, which clusters limit.
    let varying = (0..k).filter(|i| v[i * k + i] != 0.0).count() as f64;
    let mut scalars = BTreeMap::new();
    for (name, value) in [
        ("N", model.total.trunc()),
        ("k", k as f64),
        ("k_eq", groups.len() as f64),
        ("k_eq_model", 0.0),
        ("k_aux", plain.count() as f64),
        ("n_moments", q as f64),
        ("n_eq", command.equations.len() as f64),
        ("Q", q_reported),
        ("Q_criterion", form(&weight, &m)),
        ("J", model.total * q_reported),
        ("J_df", sym_invsym_pivoted(&reported, q).1 as f64 - varying),
        ("rank", sym_invsym_pivoted(&v, k).1 as f64),
        ("converged", f64::from(u8::from(converged))),
        ("has_xtinst", 0.0),
        ("type", 1.0),
        ("version", 19.5),
    ] {
        put(&mut scalars, name, value);
    }
    if let (VceSpec::Cluster(_), Some((_, groups))) = (&options.vce.kind, &model.clusters) {
        put(&mut scalars, "N_clust", *groups as f64);
    }
    if options.estimator == "igmm" {
        put(&mut scalars, "ic", f64::from(steps as u32));
    }

    let mut macros = BTreeMap::new();
    let named = |own: &[usize]| {
        let columns = own.iter().flat_map(|group| layout.groups[*group].clone());
        let names: Vec<String> = columns.map(|at| layout.name(at)).collect();
        names.join(" ")
    };
    let mut declared = Vec::new();
    for (i, pieces) in command.equations.iter().enumerate() {
        let own = model.instruments.iter().filter(|z| z.equation == i);
        let own: Vec<String> = own.map(|z| without_bn(&z.name)).collect();
        // Black-box: a combination belongs to the equation that lists its variables.
        let mut own_groups: Vec<usize> = Vec::new();
        for group in pieces.iter().filter_map(Piece::group) {
            if !own_groups.contains(&group) {
                own_groups.push(group);
            }
        }
        let count = |sum, group: &usize| sum + layout.groups[*group].len();
        let count = own_groups.iter().fold(0, count) as f64;
        put(&mut scalars, &format!("k_{}", i + 1), count);
        own_groups.retain(|at| groups[*at].list.is_none() || !declared.contains(at));
        declared.extend_from_slice(&own_groups);
        macros.insert(format!("inst_{}", i + 1), own.join(" "));
        macros.insert(format!("sexp_{}", i + 1), layout.shown(pieces)?);
        macros.insert(format!("params_{}", i + 1), named(&own_groups));
    }
    let (winit, winitname) = match options.initial.0.as_str() {
        "unadjusted" => ("Unadjusted", ""),
        "identity" => ("Identity", ""),
        name => ("user", name),
    };
    let (wmatrix, vce) = (options.wmatrix.text(n), options.vce.text(n));
    let (vce, vcetype, cluster) = match &options.vce.kind {
        VceSpec::Hac { .. } => (vce.as_str(), "HAC", ""),
        VceSpec::Cluster(name) => ("cluster", "Robust", name.as_str()),
        VceSpec::Unadjusted => ("unadjusted", "", ""),
        _ => ("robust", "Robust", ""),
    };
    let title = Some(options.title.as_str()).filter(|title| *title != "GMM estimation");
    let all: Vec<usize> = (0..groups.len()).collect();
    let texts = [
        ("cmd", "gmm"),
        ("cmdline", &format!("gmm {line}")),
        ("title", title.unwrap_or("")),
        ("clustvar", cluster),
        ("eqnames", &command.names.join(" ")),
        ("winit", winit),
        ("winitname", winitname),
        ("estimator", options.estimator),
        ("wmatrix", &wmatrix),
        ("vce", vce),
        ("vcetype", vcetype),
        ("params", &named(&all)),
        ("technique", "gn"),
        ("properties", "b V"),
        ("estat_cmd", "gmm_estat"),
        ("predict", "gmm_p"),
        ("scorevers", "version 19.5:"),
        ("marginsok", "xb"),
        ("marginsnotok", "Residuals SCores"),
        ("marginsprop", "allcons nochainrule"),
    ];
    put_macros(&mut macros, &texts);
    macros.retain(|_, text| !text.is_empty());
    put_weight_macros(&mut macros, model.weight.as_ref());

    // The matrices have zeros for whatever is omitted.
    let names = |z: &Instrument| (command.names[z.equation].clone(), z.name.clone());
    let moments: Names = model.instruments.iter().map(names).collect();
    let used = |at: &usize| model.instruments[*at].values.is_some();
    let used: Vec<usize> = (0..moments.len()).filter(used).collect();
    let square = |cells: &[f64]| {
        let all = embed(&vec![0.0; q], cells, &used, moments.len()).1;
        matrix(&moments, &moments, all)
    };
    let mut all_slopes = vec![0.0; moments.len() * b.len()];
    for (cell, slope) in slopes.iter().enumerate() {
        all_slopes[used[cell / k] * b.len() + model.free[cell % k]] = *slope;
    }
    let (rows, cols) = (numbered('r', moments.len()), numbered('c', b.len()));
    let mut matrices = vec![
        ("init", matrix(&numbered('r', 1), &stripes, start.to_vec())),
        ("W", square(stored)),
        ("G", matrix(&rows, &cols, all_slopes)),
    ];
    if !plain_vce {
        let v_model = matrix(&numbered('r', b.len()), &cols, whole(&bread(&weight).1));
        matrices.extend([("S", square(&s)), ("V_modelbased", v_model)]);
    }
    for (step, log) in log.iter().enumerate().filter(|_| options.log) {
        session.write_output_line(&format!("Step {}", step + 1));
        for (i, value) in log.iter().enumerate() {
            let line = format!("Iteration {i}:  GMM criterion Q(b) = {value:>10.7}");
            session.write_output_line(&line);
        }
    }
    let matrices = matrices.into_iter();
    let matrices = matrices.map(|(name, matrix)| (name.to_string(), matrix));
    let result = EstimationResult {
        cmd: "gmm".to_string(),
        depvar: String::new(),
        title: options.title.clone(),
        stripes,
        v: whole(&v),
        b,
        scalars,
        macros,
        extra_matrices: matrices.collect(),
        esample: model.sample.kept_mask(),
        design: layout.design.clone(),
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Unsupported,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_owned_with_display(session, options.level, DisplayOptions::default())
}

// After the estimation

/// Execute `estat overid` after `gmm`: Hansen's J.
pub(crate) fn estat_overid(session: &mut StataSession) -> Result<(), SessionError> {
    let e = session.e_returns();
    let number = |name| match e.get_scalar(name) {
        Some(StataScalar::Float(value)) => *value,
        _ => f64::NAN,
    };
    let (j, df) = (number("J"), number("J_df"));
    // Black-box: the weight matrix has to be the optimal one, or one of the user.
    if e.get_macro("estimator") == Some("onestep") && e.get_macro("winit") != Some("user") {
        return Err(error(498, "Hansen's J not available after onestep"));
    }
    let p = chi2_tail(df, j);
    let r = session.r_returns_mut();
    r.clear();
    for (name, value) in [("J", j), ("J_df", df), ("J_p", p)] {
        r.set_scalar(name, StataScalar::from_f64(value));
    }
    session.write_output_line("");
    session.write_output_line("  Test of overidentifying restriction:");
    let line = format!("  Hansen's J chi2({df}) = {j:.6} (p = {p:.4})");
    session.write_output_line(&line);
    Ok(())
}

/// Execute `predict newvars [if] [in] [, xb residuals equation(name)]`.
pub(crate) fn predict_gmm(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    with_ts_columns(session, false, |session| predict(session, est, rest))
}

fn predict(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    // `bootstrap` leaves the command line of the model in `e(command)`.
    let line = ["command", "cmdline"].map(|name| est.macros.get(name));
    let line = line[0].or(line[1]).map_or("", String::as_str);
    let command = Command::read(line.strip_prefix("gmm ").unwrap_or(line))?;
    let (main, raw) = split_options(rest);
    let (mut xb, mut residuals, mut equation) = (false, false, None);
    for OptionToken { name, arg, .. } in split_option_tokens(raw) {
        match arg {
            None if abbrev(&name, "xb", 2) => xb = true,
            None if abbrev(&name, "residuals", 1) => residuals = true,
            None if abbrev(&name, "scores", 2) => {
                return Err(SessionError::not_implemented("predict, scores after gmm"));
            }
            Some(arg) if abbrev(&name, "equation", 2) => equation = Some(arg.trim().to_string()),
            _ => return Err(error(198, format!("option {name} not allowed"))),
        }
    }
    let (head, mask) = predict_head_and_mask(session, main)?;
    let several = residuals && equation.is_none();
    if xb && residuals || head.contains('*') && !several {
        return Err(error(198, format!("{head} invalid")));
    }
    let count = if several { command.equations.len() } else { 1 };
    let default_type = session.default_numeric_type();
    let vars = parse_predict_targets(session, &head, count, default_type)?.vars;
    if vars.len() != count {
        let rc = if vars.len() > count { 103 } else { 102 };
        return Err(error(rc, "wrong number of variables"));
    }
    let design = &est.design;
    let components = design.columns.iter().flat_map(|c| &c.components);
    let names = components.filter_map(|component| match component {
        FittedComponent::Continuous { var, .. } => Some(var.clone()),
        _ => None,
    });
    let names: Vec<String> = names.collect();
    materialize_ts_columns(session, &names)?;

    let missing = |name: &str| error(303, format!("equation {name} not found"));
    let mut columns: Vec<(Vec<Option<f64>>, String)> = Vec::new();
    let kept: Vec<usize> = (0..mask.len()).filter(|&row| mask[row]).collect();
    if residuals {
        let chosen = match equation.as_deref() {
            None => 0..count,
            Some(name) => {
                let at = position(&command.names, name).ok_or_else(|| missing(name))?;
                at..at + 1
            }
        };
        let layout = Layout::of(design.clone(), &command.groups);
        layout.add_columns(session, &kept)?;
        let rows = SampleRows::new(Arc::new(kept));
        for at in chosen {
            let expr = layout.expression(session, &command.equations[at]);
            let expr = expr.map_err(unusable)?;
            let mut out = vec![None; mask.len()];
            let values = values_at(session, &expr, &est.b, &rows)?;
            for (&row, value) in rows.rows().iter().zip(values) {
                out[row] = Some(value).filter(|value| value.is_finite());
            }
            columns.push((out, format!("Equation {} residuals", at + 1)));
        }
    } else {
        let name = equation.as_deref().unwrap_or("#1");
        let group = match name.strip_prefix('#').map(str::parse::<usize>) {
            Some(Ok(at)) if at > 0 => command.groups.get(at - 1),
            _ => command.groups.iter().find(|group| group.name == name),
        };
        let name = &group.ok_or_else(|| missing(name))?.name;
        let mut out = vec![None; mask.len()];
        let rows = EquationRows::new(est, session.dataset());
        for row in kept {
            out[row] = rows.xb(name, row)?;
        }
        drop(rows);
        columns.push((out, "Linear prediction".to_string()));
    }
    for ((name, storage), (values, label)) in vars.iter().zip(&columns) {
        add_prediction_variable(session, name, *storage, values, label)?;
    }
    Ok(())
}
