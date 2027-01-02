//! Pure-Rust `teffects` treatment-effects estimation (`nnmatch`, `psmatch`),
//! `predict` postestimation, and `tebalance summarize`, clean-room verified
//! against live StataNow/SE 19.5.
//!
//! References (public statistical methods):
//! - Abadie & Imbens (2006, 2011), *Econometrica* / *JBES*: nearest-neighbor
//!   matching estimator, bias-adjusted imputation, and AI robust / iid variance.
//! - Abadie & Imbens (2016), *Econometrica* 84(2): matching on the estimated
//!   propensity score (Theorems 1 & 2 for ATE and ATET asymptotic variance).

use std::collections::{BTreeMap, BinaryHeap};
use std::rc::Rc;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use statrs::distribution::{Continuous, ContinuousCDF, Normal};
use statrs::function::erf::erfc;

use crate::commands::{extract_if_in, is_valid_stata_varname, resolve_varlist, split_options};
use crate::dataset::ts_ops::{
    canonical_term, is_ts_column_name, materialize_ts_columns, with_ts_columns,
};
use crate::dataset::{StataNum, StataStorageType, StataValue};
use crate::estimation::factor::{
    ExpandedDesignMatrix, FactorAtom, FittedComponent, FittedDesignSpec, InteractionTerm,
    ParsedTermList, expand_design_matrix, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_vec;
use crate::estimation::ml_common::{
    abbrev, fmt_value, invert_sym, put, put_macros, put_weight_macros, screen_collinear, sym_eigen,
    sym_invsym_pivoted,
};
use crate::estimation::predict::add_prediction_variable;
use crate::estimation::probit::screen_column_float32;
use crate::estimation::result::{
    DisplayOptions, EstimationResult, PredictionLink, is_level_option, parse_level_option,
};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::runtime::ado_loader::split_option_tokens;
use crate::runtime::ado_spine::confidence_level;
use crate::runtime::expr::{Expr, eval_expr, parse_expr};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

const DEFAULT_DTOLERANCE: f64 = 1.490_116_119_38e-8; // Stata's exact e(dtolerance) default
const DEFAULT_PSTOLERANCE: f64 = 1e-5;
const UNIMPLEMENTED_SUBCMDS: &[&str] = &["ra", "ipw", "ipwra", "aipw", "overlap", "multivalued"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Estimand {
    Ate,
    Atet,
}

impl Estimand {
    fn as_stat(self) -> &'static str {
        match self {
            Self::Ate => "ate",
            Self::Atet => "atet",
        }
    }

    fn as_eq(self) -> &'static str {
        match self {
            Self::Ate => "ATE",
            Self::Atet => "ATET",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TeffectsVce {
    Robust { vnn: usize, explicit_nn: bool },
    Iid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NnMetric {
    Mahalanobis,
    Ivariance,
    Euclidean,
    Matrix(String),
}

impl NnMetric {
    fn stata_macro(&self) -> String {
        match self {
            Self::Mahalanobis => "mahalanobis".to_string(),
            Self::Ivariance => "ivariance".to_string(),
            Self::Euclidean => "euclidean".to_string(),
            Self::Matrix(name) => format!("matrix {name}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PsModelKind {
    Logit,
    Probit,
}

impl PsModelKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Logit => "logit",
            Self::Probit => "probit",
        }
    }
}

// =============================================================================
// Public entry points
// =============================================================================

/// Execute `teffects <subcmd> ...` or `teffects [, replay_options]`.
pub fn exec_teffects(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (head, opts_raw) = split_options(rest);
    let head_trim = head.trim();
    if head_trim.is_empty() {
        return exec_teffects_replay(session, opts_raw, None);
    }
    let (sub, after_sub) = match head_trim.split_once(char::is_whitespace) {
        Some((s, tail)) => (s, tail.trim()),
        None => (head_trim, ""),
    };
    // Black-box verified Stata 19.5: `teffects` subcommand names are case-sensitive lowercase,
    // and `teffects nnmatch [, level(#)]` / `teffects psmatch [, level(#)]` replay active results.
    match sub {
        "nnmatch" => {
            if after_sub.is_empty() {
                return exec_teffects_replay(session, opts_raw, Some("nnmatch"));
            }
            exec_nnmatch(session, after_sub, opts_raw, rest)
        }
        "psmatch" => {
            if after_sub.is_empty() {
                return exec_teffects_replay(session, opts_raw, Some("psmatch"));
            }
            exec_psmatch(session, after_sub, opts_raw, rest)
        }
        s if UNIMPLEMENTED_SUBCMDS.contains(&s) => Err(SessionError::not_implemented(format!(
            "teffects {sub} is not implemented"
        ))),
        _ => Err(SessionError::runtime(
            198,
            format!("teffects: unknown subcommand {sub}"),
        )),
    }
}

/// Post `r(table)` (`9 x 1`) and `r(level)` after `teffects` estimation or replay,
/// reading live `e(b)` and `e(V)` from `session.e_returns()` so `ereturn repost` is honored.
fn post_teffects_r_table(session: &mut StataSession, est: &EstimationResult, level: f64) {
    let (b, col_stripes) = match session.e_returns().get_matrix("b") {
        Some(bm) if bm.rows == 1 && !bm.values.is_empty() => {
            let v = match bm.values[0] {
                MatrixCell::Finite(x) => x,
                MatrixCell::Missing(_) => f64::NAN,
            };
            (v, bm.col_stripes.clone())
        }
        _ => (
            est.b.first().copied().unwrap_or(f64::NAN),
            est.stripes.clone(),
        ),
    };
    let v = match session.e_returns().get_matrix("V") {
        Some(vm) if !vm.values.is_empty() => match vm.values[0] {
            MatrixCell::Finite(x) => x,
            MatrixCell::Missing(_) => f64::NAN,
        },
        _ => est.v.first().copied().unwrap_or(f64::NAN),
    };
    let se = if v.is_finite() && v > 0.0 {
        v.sqrt()
    } else {
        f64::NAN
    };
    let normal = Normal::new(0.0, 1.0).expect("standard normal");
    let crit = normal.inverse_cdf(0.5 + level / 200.0);
    let (z, pval, ll, ul) = if b.is_finite() && se.is_finite() && se > 0.0 {
        let z = b / se;
        // Use `erfc(|z| / sqrt(2))` so far-tail p-values stay accurate beyond |z| = 8.
        let pval = erfc(z.abs() / std::f64::consts::SQRT_2);
        (z, pval, b - crit * se, b + crit * se)
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };
    let cell = |x: f64| {
        if x.is_finite() {
            MatrixCell::Finite(x)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        }
    };
    let row_stripes: Vec<(String, String)> =
        ["b", "se", "z", "pvalue", "ll", "ul", "df", "crit", "eform"]
            .iter()
            .map(|s| (String::new(), (*s).to_string()))
            .collect();
    let values = vec![
        cell(b),
        cell(se),
        cell(z),
        cell(pval),
        cell(ll),
        cell(ul),
        MatrixCell::Missing(StataMissing::Dot),
        cell(crit),
        MatrixCell::Finite(0.0),
    ];
    let table = StataMatrix::new(
        9,
        col_stripes.len().max(1),
        row_stripes,
        col_stripes,
        values,
    );
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_matrix("table", table);
}

/// Apply a `level()` option following Stata's `teffects` duplicate rule:
/// at most one later `level()` equal to `c(level)` is ignored; any other duplicate is `r(198)`.
fn apply_teffects_level_opt(
    level: &mut Option<f64>,
    saw_default_dup: &mut bool,
    opt_arg: Option<&str>,
    default_level: f64,
) -> Result<(), SessionError> {
    let parsed_lvl = match opt_arg {
        Some(raw) if raw.trim().is_empty() => default_level,
        other => parse_level_option(other)?,
    };
    if level.is_some() {
        if !*saw_default_dup && (parsed_lvl - default_level).abs() <= 1e-12 {
            *saw_default_dup = true;
            return Ok(());
        }
        return Err(SessionError::runtime(
            198,
            "option level() specified more than once",
        ));
    }
    *level = Some(parsed_lvl);
    Ok(())
}

/// Replay last `teffects` estimation results (`teffects [subcmd] [, level(#) ...]`).
fn exec_teffects_replay(
    session: &mut StataSession,
    opts_raw: &str,
    expected_subcmd: Option<&str>,
) -> Result<(), SessionError> {
    let missing_rc = if expected_subcmd.is_some() { 301 } else { 198 };
    let missing_msg = if expected_subcmd.is_some() {
        "last estimates not found"
    } else {
        "subcommand required"
    };
    let Some(est) = session.active_estimation().cloned() else {
        return Err(SessionError::runtime(missing_rc, missing_msg));
    };
    if session.e_returns().get_macro("cmd") != Some("teffects") || est.cmd != "teffects" {
        return Err(SessionError::runtime(missing_rc, missing_msg));
    }
    if let Some(want) = expected_subcmd
        && session.e_returns().get_macro("subcmd") != Some(want)
    {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let default_level = confidence_level(session);
    let mut level: Option<f64> = None;
    let mut saw_default_dup = false;
    let display = DisplayOptions::default();
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        if is_level_option(&opt.name) {
            apply_teffects_level_opt(
                &mut level,
                &mut saw_default_dup,
                opt.arg.as_deref(),
                default_level,
            )?;
        } else if is_ignorable_teffects_display_opt(&lower, opt.arg.is_some()) {
            // Display formatting option accepted.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let lvl = level.unwrap_or(default_level);
    est.replay_display_as(session, "teffects", lvl, display)?;
    post_teffects_r_table(session, &est, lvl);
    Ok(())
}

// =============================================================================
// Syntax helpers
// =============================================================================

fn is_ignorable_teffects_display_opt(lower: &str, has_arg: bool) -> bool {
    if !has_arg {
        matches!(
            lower,
            "selegend"
                | "noci"
                | "nopvalues"
                | "noomitted"
                | "noemptycells"
                | "baselevels"
                | "allbaselevels"
                | "nofvlabel"
                | "vsquish"
                | "nolstretch"
                | "nolog"
                | "log"
                | "nodots"
        ) || abbrev(lower, "coeflegend", 5)
            || abbrev(lower, "dmvariables", 3)
    } else {
        matches!(
            lower,
            "cformat" | "pformat" | "sformat" | "fvwrap" | "fvwrapon"
        )
    }
}

/// Extract two leading balanced parenthesized clauses `(clause1) (clause2) tail`.
fn parse_two_parens(raw: &str) -> Result<(String, String, String), SessionError> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut clauses = Vec::with_capacity(2);
    for _ in 0..2 {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'(' {
            return Err(SessionError::runtime(
                198,
                "teffects requires two parenthesized model specifications",
            ));
        }
        i += 1;
        let start = i;
        let mut depth = 1usize;
        let mut in_quote = false;
        while i < bytes.len() && depth > 0 {
            let b = bytes[i];
            if b == b'"' {
                in_quote = !in_quote;
            } else if !in_quote {
                if b == b'(' {
                    depth += 1;
                } else if b == b')' {
                    depth -= 1;
                    if depth == 0 {
                        clauses.push(raw[start..i].trim().to_string());
                        i += 1;
                        break;
                    }
                }
            }
            i += 1;
        }
        if depth != 0 {
            return Err(SessionError::runtime(198, "unbalanced parentheses"));
        }
    }
    let tail = raw[i..].trim().to_string();
    Ok((clauses[0].clone(), clauses[1].clone(), tail))
}

/// Resolve a single variable name (rejecting factor/TS/wildcard-multi-var expressions).
fn resolve_single_var(
    session: &StataSession,
    raw: &str,
    fv_rc: i32,
) -> Result<String, SessionError> {
    let tok = raw.trim();
    if tok.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let canon = canonical_term(tok);
    if is_ts_column_name(&canon) {
        return Err(SessionError::runtime(
            101,
            "time-series operators not allowed",
        ));
    }
    if tok.contains('#') || tok.contains('.') {
        return Err(SessionError::runtime(
            fv_rc,
            "factor-variable and time-series operators not allowed",
        ));
    }
    if tok.contains(['*', '?', '~']) {
        let expanded = expand_plain_wildcards(session.dataset(), tok)?;
        let mut vars = expanded.split_whitespace();
        let Some(first) = vars.next() else {
            return Err(SessionError::runtime(
                111,
                format!("variable {tok} not found"),
            ));
        };
        if vars.next().is_some() {
            return Err(SessionError::runtime(103, "too many variables specified"));
        }
        return Ok(first.to_string());
    }
    let resolved = resolve_varlist(session.dataset(), tok, false)?;
    if resolved.len() != 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    Ok(resolved.into_iter().next().unwrap_or(canon))
}

/// Resolve a clause that must contain exactly one variable (validating variable existence first
/// so `r(111)` fires on unknown names and `r(103)` on >1 valid variables, matching Stata 19.5).
fn resolve_sole_clause_var(
    session: &StataSession,
    raw: &str,
    fv_rc: i32,
) -> Result<String, SessionError> {
    let toks: Vec<&str> = raw.split_whitespace().collect();
    if toks.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let first = resolve_single_var(session, toks[0], fv_rc)?;
    if toks.len() > 1 {
        for &extra in &toks[1..] {
            let _ = resolve_single_var(session, extra, fv_rc)?;
        }
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    Ok(first)
}

fn parse_positive_int(
    raw: Option<&str>,
    opt_name: &str,
    min_val: usize,
) -> Result<usize, SessionError> {
    let s = raw.unwrap_or("").trim();
    if s.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("option {opt_name}() requires a positive integer"),
        ));
    }
    let v: f64 = s
        .parse()
        .map_err(|_| SessionError::runtime(198, format!("{opt_name}({s}) invalid")))?;
    if !v.is_finite() || v.fract() != 0.0 || v < min_val as f64 || v > (usize::MAX as f64) {
        return Err(SessionError::runtime(
            198,
            format!("{opt_name}({s}) must be an integer >= {min_val}"),
        ));
    }
    Ok(v as usize)
}

fn parse_real_opt(raw: Option<&str>, opt_name: &str) -> Result<f64, SessionError> {
    let s = raw.unwrap_or("").trim();
    if s.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("option {opt_name}() requires a number"),
        ));
    }
    let v: f64 = s
        .parse()
        .map_err(|_| SessionError::runtime(198, format!("{opt_name}({s}) invalid")))?;
    if !v.is_finite() {
        return Err(SessionError::runtime(
            198,
            format!("{opt_name}({s}) invalid"),
        ));
    }
    Ok(v)
}

fn parse_teffects_vce(arg: Option<&str>) -> Result<TeffectsVce, SessionError> {
    let raw = arg.unwrap_or("").trim();
    if raw.is_empty() {
        // Black-box verified Stata 19.5: empty `vce()` uses default `vce(robust)`.
        return Ok(TeffectsVce::Robust {
            vnn: 2,
            explicit_nn: false,
        });
    }
    let (head, subopts) = split_options(raw);
    let kind = head.trim();
    // Black-box verified Stata 19.5: `vce(IID)` and `vce(Robust)` are r(198) (case-sensitive).
    if kind == "iid" {
        if !subopts.trim().is_empty() {
            return Err(SessionError::runtime(
                184,
                "option nn() may not be combined with vce(iid)",
            ));
        }
        return Ok(TeffectsVce::Iid);
    }
    if abbrev(kind, "robust", 1) {
        let mut vnn = 2usize;
        let mut saw_nn = false;
        let mut explicit_nn = false;
        for opt in split_option_tokens(subopts) {
            let l = opt.name.to_ascii_lowercase();
            if abbrev(&l, "nn", 2) {
                if saw_nn {
                    return Err(SessionError::runtime(
                        198,
                        "option nn() specified more than once in vce()",
                    ));
                }
                saw_nn = true;
                let a = opt.arg.as_deref().unwrap_or("").trim();
                if !a.is_empty() {
                    vnn = parse_positive_int(Some(a), "nn", 2)?;
                    explicit_nn = true;
                }
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed in vce(robust)", opt.name),
                ));
            }
        }
        return Ok(TeffectsVce::Robust { vnn, explicit_nn });
    }
    if abbrev(kind, "bootstrap", 4) || abbrev(kind, "jackknife", 4) {
        return Err(SessionError::not_implemented(format!(
            "teffects vce({kind}) is not implemented"
        )));
    }
    Err(SessionError::runtime(198, format!("vce({raw}) invalid")))
}

fn parse_nn_metric(arg: Option<&str>) -> Result<NnMetric, SessionError> {
    let raw = arg.unwrap_or("").trim();
    if raw.is_empty() {
        return Err(SessionError::runtime(198, "metric() requires an argument"));
    }
    let parts: Vec<&str> = raw.split_whitespace().collect();
    // Black-box verified Stata 19.5: metric keywords are case-sensitive lowercase with
    // exact min lengths (`maha` 4, `ivar` 4, `eucl` 4, `mat` 3); `metric(matrix)` -> r(100).
    let first = parts[0];
    if abbrev(first, "mahalanobis", 4) && parts.len() == 1 {
        Ok(NnMetric::Mahalanobis)
    } else if abbrev(first, "ivariance", 4) && parts.len() == 1 {
        Ok(NnMetric::Ivariance)
    } else if abbrev(first, "euclidean", 4) && parts.len() == 1 {
        Ok(NnMetric::Euclidean)
    } else if abbrev(first, "matrix", 3) {
        if parts.len() == 1 {
            return Err(SessionError::runtime(
                100,
                "metric(matrix) requires a matrix name",
            ));
        }
        if parts.len() == 2 {
            Ok(NnMetric::Matrix(parts[1].to_string()))
        } else {
            Err(SessionError::runtime(198, format!("metric({raw}) invalid")))
        }
    } else {
        Err(SessionError::runtime(198, format!("metric({raw}) invalid")))
    }
}

/// Canonicalize `-0.0` to `+0.0` for deterministic hashing.
#[inline]
fn f64_key_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Exact-match tolerance predicate (black-box verified Stata 19.5: per-coordinate `|a - b| <= dtol`).
#[inline]
fn ematch_within_tol(a: &[f64], b: &[f64], dtol: f64) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| (x - y).abs() <= dtol)
}

/// Distance tie threshold for `nnmatch` (black-box verified Stata 19.5):
/// additive `d <= d_cut + dtol` when `d_cut < dtol`, else relative `d <= d_cut * (1 + dtol)`.
#[inline]
fn nn_tie_limit(d_cut: f64, dtol: f64) -> f64 {
    if d_cut < dtol {
        d_cut + dtol
    } else {
        d_cut * (1.0 + dtol)
    }
}

/// Compute an order-independent data signature over `vars` (plus optional frequency weights
/// `wexpr`) restricted strictly to `kept_rows` (`e(sample)`), matching Stata's `datasignature`:
/// - Plain single-variable `[fw=wvar]` hashes both values and storage type (`recast` -> `r(459)`).
/// - General expressions (`[fw=fw*2]`, `[fw=(fw)]`, `[fw=cond(...)]`, `[fw=fw+sk]`, `[fw=2]`)
///   hash the evaluated `f64` weight per row so value-preserving `recast` or irrelevant edits pass
///   while scalar/value changes that alter the weights trigger `r(459)`.
/// - Invariant under `sort`, `gsort`, `keep if e(sample)`, dropping out-of-sample rows, and
///   appending rows via `set obs`.
fn compute_teffects_datasignature(
    session: &StataSession,
    vars: &[String],
    wexpr: Option<&str>,
    kept_rows: &[usize],
    missing_var_rc: i32,
) -> Result<String, SessionError> {
    let ds = session.dataset();
    let mut all_vars: Vec<String> = vars.to_vec();
    let mut eval_w_ast: Option<Expr> = None;
    if let Some(we) = wexpr.map(str::trim).filter(|s| !s.is_empty()) {
        let is_plain_var = is_valid_stata_varname(we)
            && !matches!(we, "_n" | "_N" | "_pi" | "_rc")
            && (ds.variable(we).is_some()
                || (session.varabbrev()
                    && resolve_varlist(ds, we, true).is_ok_and(|r| r.len() == 1))
                || !session.scalars().contains_key(we));
        if is_plain_var {
            if !all_vars.iter().any(|s| s == we) {
                all_vars.push(we.to_string());
            }
        } else {
            let ast = parse_expr(we)
                .map_err(|_| SessionError::runtime(missing_var_rc, format!("{we} invalid")))?;
            eval_w_ast = Some(ast);
        }
    }

    let mut meta_h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix_u64 = |h: &mut u64, word: u64| {
        *h ^= word;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix_u64(&mut meta_h, kept_rows.len() as u64);
    mix_u64(&mut meta_h, all_vars.len() as u64);
    mix_u64(&mut meta_h, u64::from(eval_w_ast.is_some()));

    let mut cols = Vec::with_capacity(all_vars.len());
    for vname in &all_vars {
        let var = if let Some(v) = ds.variable(vname) {
            v
        } else if session.varabbrev()
            && let Ok(resolved) = resolve_varlist(ds, vname, true)
            && resolved.len() == 1
            && let Some(v) = ds.variable(&resolved[0])
        {
            v
        } else {
            return Err(SessionError::runtime(
                missing_var_rc,
                format!("variable {vname} not found"),
            ));
        };
        for &b in vname.as_bytes() {
            mix_u64(&mut meta_h, u64::from(b));
        }
        mix_u64(&mut meta_h, 0xff);
        for &b in format!("{:?}", var.storage_type()).as_bytes() {
            mix_u64(&mut meta_h, u64::from(b));
        }
        mix_u64(&mut meta_h, 0xfe);
        cols.push(var.data());
    }

    let eval_w_words: Option<Vec<u64>> = if let Some(ref ast) = eval_w_ast {
        let mut ws = Vec::with_capacity(kept_rows.len());
        for &r in kept_rows {
            let val = eval_expr(ast, session, Some(r))
                .map_err(|e| SessionError::runtime(missing_var_rc, e.to_string()))?;
            let word = match val {
                StataValue::Numeric(StataNum::Finite(x)) => f64_key_bits(x),
                StataValue::Numeric(StataNum::Missing(m)) => {
                    0xdead_beef_0000_0000 | u64::from(m as u8)
                }
                StataValue::Str(_) | StataValue::StrBytes(_) | StataValue::StrL(_) => {
                    0xffff_ffff_ffff_fffe
                }
            };
            ws.push(word);
        }
        Some(ws)
    } else {
        None
    };

    // Order-independent multiset aggregation over `e(sample)` rows: each row hashes all
    // signature variables (and evaluated expression weight, if any) jointly, then combines
    // commutatively.
    let mut sum1: u64 = 0;
    let mut sum2: u64 = 0;
    let mut xor_acc: u64 = 0;
    for (idx, &r) in kept_rows.iter().enumerate() {
        let mut rh1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut rh2: u64 = 0x8422_2325_cbf2_9ce4;
        for col in &cols {
            let word = match col.get_num(r) {
                Some(StataNum::Finite(x)) => f64_key_bits(x),
                Some(StataNum::Missing(m)) => 0xdead_beef_0000_0000 | u64::from(m as u8),
                None => 0xffff_ffff_ffff_ffff,
            };
            rh1 ^= word;
            rh1 = rh1.wrapping_mul(0x0000_0100_0000_01b3);
            rh2 ^= word.rotate_left(23);
            rh2 = rh2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        if let Some(ref ws) = eval_w_words {
            let word = ws[idx];
            rh1 ^= word;
            rh1 = rh1.wrapping_mul(0x0000_0100_0000_01b3);
            rh2 ^= word.rotate_left(23);
            rh2 = rh2.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        // Finalize row hashes with SplitMix64 avalanche before commutative combination.
        rh1 ^= rh1 >> 30;
        rh1 = rh1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        rh1 ^= rh1 >> 27;
        rh2 ^= rh2 >> 30;
        rh2 = rh2.wrapping_mul(0x94d0_49bb_1331_11eb);
        rh2 ^= rh2 >> 31;
        sum1 = sum1.wrapping_add(rh1);
        sum2 = sum2.wrapping_add(rh2);
        xor_acc ^= rh1.rotate_left(13) ^ rh2;
    }

    let c1 = (((meta_h ^ sum1) >> 32) ^ ((meta_h ^ sum1) & 0xffff_ffff)) as u32;
    let c2 = (((sum2 ^ xor_acc) >> 32) ^ ((sum2 ^ xor_acc) & 0xffff_ffff)) as u32;
    Ok(format!("{}:{}:{c1}:{c2}", kept_rows.len(), vars.len()))
}

/// Extract the fweight expression from stored `e()` macros (if any).
fn stored_fweight_expr(est: &EstimationResult) -> Option<String> {
    if est.macros.get("wtype").map(String::as_str) == Some("fweight") {
        est.macros
            .get("wexp")
            .map(|e| e.trim_start_matches('=').trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    }
}

/// Evaluate stored `[fw=<expr>]` weights over `kept_rows` (handles variable names, parenthesized
/// expressions, constants like `[fw=2]`, and arithmetic expressions like `[fw=fw+1]`).
fn eval_stored_fweights(
    session: &StataSession,
    est: &EstimationResult,
    kept_rows: &[usize],
) -> Result<Vec<f64>, SessionError> {
    let Some(wexpr) = stored_fweight_expr(est) else {
        return Ok(vec![1.0; kept_rows.len()]);
    };
    let ast = parse_expr(&wexpr)?;
    let mut out = Vec::with_capacity(kept_rows.len());
    for &orig_r in kept_rows {
        match eval_expr(&ast, session, Some(orig_r))? {
            StataValue::Numeric(StataNum::Finite(v)) if v > 0.0 => out.push(v),
            _ => {
                return Err(SessionError::runtime(
                    459,
                    "invalid frequency weight in stored estimation",
                ));
            }
        }
    }
    Ok(out)
}

/// Verify stored `e(datasignature)` against live data on `kept_rows`; return `r(459)` on drift.
fn verify_teffects_datasignature(
    session: &StataSession,
    est: &EstimationResult,
    kept_rows: &[usize],
    missing_var_rc: i32,
) -> Result<(), SessionError> {
    let Some(expected) = est.macros.get("datasignature") else {
        return Ok(());
    };
    let Some(vars_raw) = est.macros.get("datasignaturevars") else {
        return Ok(());
    };
    let vars: Vec<String> = vars_raw.split_whitespace().map(str::to_string).collect();
    if vars.is_empty() {
        return Ok(());
    }
    let wexpr = stored_fweight_expr(est);
    let actual = compute_teffects_datasignature(
        session,
        &vars,
        wexpr.as_deref(),
        kept_rows,
        missing_var_rc,
    )?;
    if actual != *expected {
        return Err(SessionError::runtime(
            459,
            "data have changed since estimation",
        ));
    }
    Ok(())
}

/// Strip one layer of matching outer double quotes from a level/label token.
fn strip_outer_quotes(raw: &str) -> &str {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

/// Resolve a `control()` / `tlevel()` specification as either an integer literal (unquoted or
/// quoted, e.g. `7` or `"7"`, rejecting non-integer decimal strings like `7.0`) or an exact
/// case-sensitive value label attached to `tvar`.
fn resolve_treatment_level_spec(
    session: &StataSession,
    tvar: &str,
    raw: &str,
    opt_name: &str,
    err_rc: i32,
) -> Result<f64, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("option {opt_name}() requires a level"),
        ));
    }
    let unquoted = strip_outer_quotes(trimmed);
    // Black-box verified Stata 19.5: `control("7")` is accepted as integer 7 while `control(7.0)`
    // is rejected as r(459) unless a value label literally equals `"7.0"`.
    if let Ok(iv) = unquoted.parse::<i64>() {
        return Ok(iv as f64);
    }
    if let Some(var) = session.dataset().variable(tvar)
        && let Some(lbl_name) = var.value_label_name.as_deref()
        && let Some(map) = session.dataset().value_labels().get(lbl_name)
    {
        for (&code, text) in map {
            if text == unquoted {
                return Ok(f64::from(code));
            }
        }
    }
    Err(SessionError::runtime(
        err_rc,
        format!("{opt_name}({trimmed}) is not a valid treatment level"),
    ))
}

type TailSpec = (
    Option<WeightSpec>,
    Option<String>,
    Option<crate::commands::InRange>,
);
type NeighborMatch = (Vec<(usize, f64)>, f64, f64);

/// Reject time-series operators anywhere in a parsed factor varlist (`r(101)`).
fn reject_ts_in_parsed(
    parsed: &crate::estimation::factor::ParsedTermList,
) -> Result<(), SessionError> {
    for v in parsed.referenced_variables() {
        if is_ts_column_name(&v) {
            return Err(SessionError::runtime(
                101,
                "time-series operators not allowed",
            ));
        }
    }
    Ok(())
}

/// Extract `[fw=...]` + `if`/`in` from the tail after the two parenthesized clauses.
fn parse_tail_weights_if_in(tail: &str) -> Result<TailSpec, SessionError> {
    let (body, weight) = extract_weight_clause_with_default(tail, WeightKind::Frequency)?;
    if let Some(w) = &weight
        && w.kind != WeightKind::Frequency
    {
        return Err(SessionError::runtime(
            101,
            format!("{} not allowed", w.kind.stata_name()),
        ));
    }
    let (rem, if_expr, in_range) = extract_if_in(&body)?;
    if !rem.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("unexpected token `{}`", rem.trim()),
        ));
    }
    // Black-box verified Stata 19.5: combining `if` and `in` on `teffects` returns r(198).
    if if_expr.is_some() && in_range.is_some() {
        return Err(SessionError::runtime(
            198,
            "if and in may not be combined with teffects",
        ));
    }
    Ok((weight, if_expr, in_range))
}

/// Validate that `t_vals` takes exactly two nonnegative integer levels (`r(459)` otherwise).
fn validate_binary_treatment_levels(t_vals: &[f64]) -> Result<[f64; 2], SessionError> {
    let mut unique: Vec<f64> = Vec::new();
    for &v in t_vals {
        // Black-box verified Stata 19.5: treatment levels must be nonnegative integers.
        if !v.is_finite() || v.fract() != 0.0 || v < 0.0 {
            return Err(SessionError::runtime(
                459,
                "treatment variable must take two nonnegative integer values",
            ));
        }
        if !unique.contains(&v) {
            unique.push(v);
        }
    }
    unique.sort_by(f64::total_cmp);
    if unique.len() != 2 {
        return Err(SessionError::runtime(
            459,
            format!(
                "treatment variable must have exactly 2 levels; found {}",
                unique.len()
            ),
        ));
    }
    Ok([unique[0], unique[1]])
}

/// Resolve `(control, treated, t_bin)` from pre-validated binary levels and `control()`/`tlevel()`.
fn resolve_binary_treatment_from_levels(
    unique: [f64; 2],
    t_vals: &[f64],
    estimand: Estimand,
    control_opt: Option<f64>,
    tlevel_opt: Option<f64>,
) -> Result<(f64, f64, Vec<u8>), SessionError> {
    if tlevel_opt.is_some() && estimand == Estimand::Ate {
        return Err(SessionError::runtime(
            184,
            "options ate and tlevel() may not be combined",
        ));
    }
    let (mut ctrl, mut trt) = (unique[0], unique[1]);
    if let Some(c) = control_opt {
        if !unique.contains(&c) {
            return Err(SessionError::runtime(
                459,
                format!("control({}) not found in treatment variable", fmt_value(c)),
            ));
        }
        ctrl = c;
        trt = if unique[0] == c { unique[1] } else { unique[0] };
    }
    if let Some(tl) = tlevel_opt {
        if !unique.contains(&tl) {
            return Err(SessionError::runtime(
                459,
                format!("tlevel({}) not found in treatment variable", fmt_value(tl)),
            ));
        }
        if let Some(c) = control_opt
            && c == tl
        {
            return Err(SessionError::runtime(
                198,
                "control() and tlevel() may not specify the same level",
            ));
        }
        trt = tl;
        ctrl = if unique[0] == tl {
            unique[1]
        } else {
            unique[0]
        };
    }
    let t_bin: Vec<u8> = t_vals.iter().map(|&v| u8::from(v == trt)).collect();
    Ok((ctrl, trt, t_bin))
}

fn validate_new_var_free(session: &StataSession, name: &str) -> Result<(), SessionError> {
    if !is_valid_stata_varname(name) {
        return Err(SessionError::runtime(198, format!("{name} invalid name")));
    }
    if session.dataset().variable(name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {name} already defined"),
        ));
    }
    Ok(())
}

/// Write `osample` byte indicator (`1` = violated, `0` = valid sample row, `.` = out of sample).
fn write_osample_var(
    session: &mut StataSession,
    name: &str,
    sample: &SampleIndexMap,
    violated: &[bool],
) -> Result<(), SessionError> {
    let n_obs = session.dataset().n_obs();
    let mut vals = vec![None; n_obs];
    for (kept_idx, &orig_row) in sample.kept_rows().iter().enumerate() {
        vals[orig_row] = Some(if violated[kept_idx] { 1.0 } else { 0.0 });
    }
    add_prediction_variable(
        session,
        name,
        StataStorageType::Byte,
        &vals,
        "overlap violation indicator",
    )?;
    Ok(())
}

/// Pre-validate all `generate(stub)` variable names (`stub1..stubK`) before mutating the dataset.
fn validate_generate_vars_free(
    session: &StataSession,
    stub: &str,
    matches: &[Vec<usize>],
) -> Result<(), SessionError> {
    let max_k = matches.iter().map(Vec::len).max().unwrap_or(0);
    for m in 1..=max_k {
        let nm = format!("{stub}{m}");
        validate_new_var_free(session, &nm)?;
    }
    Ok(())
}

/// Write `generate(stub)` `long` variables storing 1-based dataset row numbers of matched neighbors.
fn write_generate_vars(
    session: &mut StataSession,
    stub: &str,
    sample: &SampleIndexMap,
    matches: &[Vec<usize>],
) -> Result<Vec<String>, SessionError> {
    let max_k = matches.iter().map(Vec::len).max().unwrap_or(0);
    if max_k == 0 {
        return Ok(Vec::new());
    }
    let mut varnames = Vec::with_capacity(max_k);
    for m in 1..=max_k {
        let nm = format!("{stub}{m}");
        validate_new_var_free(session, &nm)?;
        varnames.push(nm);
    }
    let n_obs = session.dataset().n_obs();
    let kept_rows = sample.kept_rows();
    for (col_idx, nm) in varnames.iter().enumerate() {
        let mut vals = vec![None; n_obs];
        for (kept_i, &orig_i) in kept_rows.iter().enumerate() {
            if let Some(&kept_j) = matches[kept_i].get(col_idx) {
                vals[orig_i] = Some((kept_rows[kept_j] + 1) as f64);
            }
        }
        let label = format!("nearest-neighbor index {}", col_idx + 1);
        add_prediction_variable(session, nm, StataStorageType::Long, &vals, &label)?;
    }
    Ok(varnames)
}

/// Collect unique base variable names in order from a `ParsedTermList`.
fn unique_base_vars(parsed: &crate::estimation::factor::ParsedTermList) -> Vec<String> {
    let mut out = Vec::new();
    for v in parsed.referenced_variables() {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Construct an empty [`FittedDesignSpec`] for `teffects` results (which do not use linear `predict`).
fn empty_fitted_design() -> FittedDesignSpec {
    FittedDesignSpec {
        equation: String::new(),
        columns: Vec::new(),
        factor_levels: BTreeMap::new(),
        include_constant: false,
        aliases: None,
        alias_snapshot: None,
    }
}

/// Build an original-row-aligned `e(sample)` boolean mask from [`SampleIndexMap`].
fn sample_esample_mask(sample: &SampleIndexMap) -> Vec<bool> {
    let mut mask = vec![false; sample.original_n_obs()];
    for &r in sample.kept_rows() {
        mask[r] = true;
    }
    mask
}

/// Extract row-major matrix of active (non-omitted) columns from `ExpandedDesignMatrix`.
fn extract_active_rows(expanded: &ExpandedDesignMatrix) -> (Vec<Vec<f64>>, Vec<usize>) {
    let n = expanded.n_rows;
    let active_cols: Vec<usize> = expanded
        .spec
        .columns
        .iter()
        .enumerate()
        .filter_map(|(c, col)| (!col.is_omitted).then_some(c))
        .collect();
    let p = active_cols.len();
    let mut rows = vec![vec![0.0; p]; n];
    for (out_c, &src_c) in active_cols.iter().enumerate() {
        let col = &expanded.full_columns[src_c];
        for i in 0..n {
            rows[i][out_c] = col[i];
        }
    }
    (rows, active_cols)
}

// =============================================================================
// Linear algebra & distance helpers
// =============================================================================

/// Weighted sample covariance matrix `sum w_i (x_i - mu)(x_i - mu)' / (N_eff - 1)`.
fn weighted_cov_matrix(x: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    let n = x.len();
    let p = x.first().map_or(0, Vec::len);
    let n_eff: f64 = w.iter().sum();
    if p == 0 || n_eff <= 1.0 {
        return vec![0.0; p * p];
    }
    let mut mu = vec![0.0; p];
    for i in 0..n {
        let wi = w[i];
        for c in 0..p {
            mu[c] += wi * x[i][c];
        }
    }
    for m in &mut mu {
        *m /= n_eff;
    }
    let mut cov = vec![0.0; p * p];
    for i in 0..n {
        let wi = w[i];
        for a in 0..p {
            let da = x[i][a] - mu[a];
            let wda = wi * da;
            for b in a..p {
                cov[a * p + b] += wda * (x[i][b] - mu[b]);
            }
        }
    }
    let denom = n_eff - 1.0;
    for a in 0..p {
        for b in a..p {
            let v = cov[a * p + b] / denom;
            cov[a * p + b] = v;
            cov[b * p + a] = v;
        }
    }
    cov
}

/// Symmetric positive-semidefinite square root `A^{1/2} = V diag(sqrt(max(lambda, 0))) V'`.
fn sym_psd_sqrt(mat: &[f64], p: usize) -> Vec<f64> {
    if p == 0 {
        return Vec::new();
    }
    let (evals, evecs) = sym_eigen(mat, p);
    let sq: Vec<f64> = evals.iter().map(|&ev| ev.max(0.0).sqrt()).collect();
    let mut out = vec![0.0; p * p];
    for a in 0..p {
        for b in a..p {
            let mut s = 0.0;
            for k in 0..p {
                s += sq[k] * evecs[a * p + k] * evecs[b * p + k];
            }
            out[a * p + b] = s;
            out[b * p + a] = s;
        }
    }
    out
}

/// Build the active `p_act x p_act` distance metric matrix `S` for `nnmatch`.
/// For `NnMetric::Matrix(name)`, validates full `k_full x k_full` dimensions (including omitted/base
/// columns) and positive definiteness, then extracts the active submatrix `active_cols x active_cols`.
fn build_nn_metric_matrix(
    session: &StataSession,
    metric: &NnMetric,
    x: &[Vec<f64>],
    w: &[f64],
    k_full: usize,
    active_cols: &[usize],
) -> Result<Vec<f64>, SessionError> {
    let p = x.first().map_or(0, Vec::len);
    match metric {
        NnMetric::Euclidean => {
            let mut s = vec![0.0; p * p];
            for c in 0..p {
                s[c * p + c] = 1.0;
            }
            Ok(s)
        }
        NnMetric::Ivariance => {
            let cov = weighted_cov_matrix(x, w);
            let mut s = vec![0.0; p * p];
            for c in 0..p {
                let vc = cov[c * p + c];
                s[c * p + c] = if vc > 1e-19 { 1.0 / vc } else { 0.0 };
            }
            Ok(s)
        }
        NnMetric::Mahalanobis => {
            let cov = weighted_cov_matrix(x, w);
            let (inv, _) = sym_invsym_pivoted(&cov, p);
            Ok(inv)
        }
        NnMetric::Matrix(name) => {
            let mat = session
                .matrices()
                .get(name)
                .ok_or_else(|| SessionError::runtime(111, format!("matrix {name} not found")))?;
            if mat.rows != k_full || mat.cols != k_full {
                return Err(SessionError::runtime(503, "conformability error"));
            }
            let mut full_vals = Vec::with_capacity(k_full * k_full);
            for cell in &mat.values {
                match cell {
                    MatrixCell::Finite(v) if v.is_finite() => full_vals.push(*v),
                    _ => {
                        return Err(SessionError::runtime(
                            504,
                            format!("matrix {name} has missing values"),
                        ));
                    }
                }
            }
            for i in 0..k_full {
                for j in (i + 1)..k_full {
                    let a = full_vals[i * k_full + j];
                    let b = full_vals[j * k_full + i];
                    if (a - b).abs() > 1e-8 * (1.0 + a.abs().max(b.abs())) {
                        return Err(SessionError::runtime(
                            505,
                            format!("matrix {name} is not symmetric"),
                        ));
                    }
                }
            }
            // Symmetrize tiny numerical asymmetry before eigencheck.
            for i in 0..k_full {
                for j in (i + 1)..k_full {
                    let avg = 0.5 * (full_vals[i * k_full + j] + full_vals[j * k_full + i]);
                    full_vals[i * k_full + j] = avg;
                    full_vals[j * k_full + i] = avg;
                }
            }
            let (evals, _) = sym_eigen(&full_vals, k_full);
            let max_ev = evals
                .iter()
                .copied()
                .fold(0.0f64, |acc, v| acc.max(v.abs()));
            let tol = 1e-12 * max_ev.max(1.0);
            if evals.iter().any(|&ev| ev <= tol) {
                return Err(SessionError::runtime(
                    506,
                    format!("matrix {name} is not positive definite"),
                ));
            }
            let mut sub = vec![0.0; p * p];
            for (ai, &ri) in active_cols.iter().enumerate() {
                for (bi, &cj) in active_cols.iter().enumerate() {
                    sub[ai * p + bi] = full_vals[ri * k_full + cj];
                }
            }
            Ok(sub)
        }
    }
}

/// Compute squared quadratic form `(xi - xj)' S (xi - xj)` using symmetry of `S` (clamped at 0).
#[inline]
fn quad_dist_sq(xi: &[f64], xj: &[f64], s: &[f64], is_diag: bool) -> f64 {
    let p = xi.len();
    let mut acc = 0.0;
    if is_diag {
        for c in 0..p {
            let d = xi[c] - xj[c];
            acc += d * d * s[c * p + c];
        }
    } else {
        for a in 0..p {
            let da = xi[a] - xj[a];
            if da == 0.0 {
                continue;
            }
            let row = a * p;
            acc += da * da * s[row + a];
            let mut off = 0.0;
            for b in (a + 1)..p {
                off += s[row + b] * (xi[b] - xj[b]);
            }
            acc += 2.0 * da * off;
        }
    }
    acc.max(0.0)
}

/// Compute `sqrt(max(0, (xi - xj)' S (xi - xj)))`.
#[inline]
fn quad_distance(xi: &[f64], xj: &[f64], s: &[f64], is_diag: bool) -> f64 {
    quad_dist_sq(xi, xj, s, is_diag).sqrt()
}

/// [`quad_dist_sq`] from `xi` to eight units at a time, before the clamp at 0. Block `b` of
/// `cells` holds column `c` of its units in `cells[b * p + c]`.
struct BlockDistances<'a> {
    xi: &'a [f64],
    cells: &'a [[f64; 8]],
    s: &'a [f64],
    is_diag: bool,
    /// Buffer for the differences of a block.
    d: &'a mut [[f64; 8]],
    out: &'a mut Vec<[f64; 8]>,
}

/// `WithSimd` only selects the instruction set the body is compiled for.
impl WithSimd for BlockDistances<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let (p, d) = (self.xi.len(), self.d);
        for block in self.cells.chunks_exact(p) {
            for ((d, x), cells) in d.iter_mut().zip(self.xi).zip(block) {
                for (d, cell) in d.iter_mut().zip(cells) {
                    *d = x - cell;
                }
            }
            let mut acc = [0.0; 8];
            for (a, s) in self.s.chunks_exact(p).enumerate() {
                let da = d[a];
                if !self.is_diag && da == [0.0; 8] {
                    continue;
                }
                for (acc, da) in acc.iter_mut().zip(da) {
                    *acc += da * da * s[a];
                }
                if self.is_diag {
                    continue;
                }
                let mut off = [0.0; 8];
                for (sb, db) in s[a + 1..].iter().zip(&d[a + 1..]) {
                    for (off, db) in off.iter_mut().zip(db) {
                        *off += sb * db;
                    }
                }
                for ((acc, da), off) in acc.iter_mut().zip(da).zip(off) {
                    *acc += 2.0 * da * off;
                }
            }
            self.out.push(acc);
        }
    }
}

/// Factor `S = L L'` of a metric (`L` by rows, from the cells of `S` that [`quad_dist_sq`] reads)
/// and `sum(S[a, a] * inv(S)[a, a])`, which limits how much rounding errors of a distance can grow.
/// `None` unless `S` is positive definite.
fn factor_metric(s: &[f64], is_diag: bool, p: usize) -> Option<(Vec<f64>, f64)> {
    let mut l = vec![0.0; p * p];
    for a in 0..p {
        for b in 0..=a {
            let cell = if is_diag && a > b { 0.0 } else { s[b * p + a] };
            let v = cell - (0..b).map(|c| l[a * p + c] * l[b * p + c]).sum::<f64>();
            l[a * p + b] = if a > b {
                v / l[b * p + b]
            } else if v > 0.0 {
                v.sqrt()
            } else {
                return None;
            };
        }
    }
    let mut growth = 0.0;
    for a in 0..p {
        // Column `a` of `inv(L)`; its squares add up to `inv(S)[a, a]`.
        let mut col = vec![0.0; p];
        for r in a..p {
            let v = f64::from(u8::from(r == a));
            let known: f64 = (a..r).map(|c| l[r * p + c] * col[c]).sum();
            col[r] = (v - known) / l[r * p + r];
        }
        growth += s[a * p + a] * col.iter().map(|v| v * v).sum::<f64>();
    }
    Some((l, growth))
}

/// Coordinates of the units in which a search finds out which units are too far away.
///
/// The first one (only with `ematch()`) is a mix of the `ematch()` columns: units that match exactly
/// differ by at most `key_width`. The others are `L' x` with the metric `S = L L'`, where the squared
/// distance is the plain sum of squares, or just `x` if rounding errors would make `L' x` useless.
struct NnCoords {
    dims: usize,
    at: Vec<f64>,
    /// Number of `ematch()` coordinates, 0 or 1.
    key: usize,
    key_width: f64,
    /// Whether the other coordinates are `L' x`.
    plain: bool,
    /// Units whose distance is computed as `d` or less are at most `d * stretch + slack` apart here.
    stretch: f64,
    slack: f64,
    /// Metric of the coordinates after `key`, and whether it is diagonal.
    metric: (Vec<f64>, bool),
}

impl NnCoords {
    fn new(
        x: &[f64],
        n: usize,
        p: usize,
        s: &[f64],
        is_diag: bool,
        exact: Option<&[Vec<f64>]>,
        dtol: f64,
    ) -> Self {
        let largest = |c: usize| (0..n).fold(0.0f64, |m, i| m.max(x[i * p + c].abs()));
        // No coordinate of `L' x` is larger than `size`, and no distance much larger.
        let size: f64 = (0..p).map(|c| largest(c) * s[c * p + c].sqrt()).sum();
        let finite = |v: &[f64]| v.iter().all(|v| v.is_finite());
        let pf = p as f64;
        // Largest relative error of a squared distance: `quad_dist_sq` and `factor_metric` round
        // each term about `p` times, and the terms add up to at most `p * growth` times the result.
        let error = |growth: f64| 8.0 * pf * (pf + 2.0) * growth * f64::EPSILON;
        let factor = if p > 0 && size < 1e140 && finite(x) && finite(s) {
            factor_metric(s, is_diag, p).filter(|&(_, growth)| error(growth) < 1e-4)
        } else {
            None
        };
        let plain = factor.is_some();
        let key = usize::from(exact.is_some());
        let dims = key + p;
        let metric = if plain {
            let unit = |c: usize| f64::from(u8::from(c.is_multiple_of(p + 1)));
            ((0..p * p).map(unit).collect(), true)
        } else {
            (s.to_vec(), is_diag)
        };
        // Any factors up to 1 are right; these keep the levels of a set of dummies apart.
        let mix = |c: usize| 0.5 + 0.5 * ((c + 1) as f64 * 0.618_033_988_749_894_9).fract();
        let mut at = Vec::with_capacity(n * dims);
        let (mut key_size, mut key_cols) = (0.0f64, 0);
        for i in 0..n {
            if let Some(rows) = exact {
                let terms = || rows[i].iter().enumerate().map(|(c, v)| v * mix(c));
                key_size = key_size.max(terms().map(f64::abs).sum());
                key_cols = rows[i].len();
                at.push(terms().sum());
            }
            let xi = &x[i * p..(i + 1) * p];
            match &factor {
                Some((l, _)) => {
                    at.extend((0..p).map(|c| (c..p).map(|b| l[b * p + c] * xi[b]).sum::<f64>()));
                }
                None => at.extend(xi),
            }
        }
        let cols = key_cols as f64;
        Self {
            dims,
            at,
            key,
            key_width: cols * dtol * (1.0 + 1e-9) + 8.0 * (cols + 2.0) * f64::EPSILON * key_size,
            plain,
            stretch: 1.0 + factor.map_or(0.0, |(_, growth)| 4.0 * error(growth)),
            slack: 8.0 * pf * (pf + 1.0) * f64::EPSILON * size,
            metric,
        }
    }

    fn of(&self, i: usize) -> &[f64] {
        &self.at[i * self.dims..(i + 1) * self.dims]
    }
}

struct NnNode {
    /// Units of the node in `NnTree::units`.
    units: std::ops::Range<usize>,
    /// First block of a leaf in `NnTree::cells`.
    block: usize,
    /// The second part of the units; the first part is the next node. 0 in a leaf.
    second: usize,
    /// Whether the units of a leaf all have the same covariates and `ematch()` values.
    same: bool,
}

/// The units of a treatment arm, halved again and again along the longest side of the box around
/// them (a k-d tree). Units with equal coordinates stay together.
struct NnTree {
    /// Ascending within a leaf.
    units: Vec<usize>,
    /// Coordinates after `key` of each leaf in the layout of [`BlockDistances`].
    cells: Vec<[f64; 8]>,
    nodes: Vec<NnNode>,
    /// Smallest and largest coordinates of the units of each node.
    boxes: Vec<[f64; 2]>,
}

impl NnTree {
    fn new(units: &[usize], coords: &NnCoords) -> Self {
        let mut tree = Self {
            units: units.to_vec(),
            cells: Vec::new(),
            nodes: Vec::new(),
            boxes: Vec::new(),
        };
        tree.add(0..units.len(), coords);
        tree
    }

    fn add(&mut self, range: std::ops::Range<usize>, coords: &NnCoords) {
        let p = coords.dims - coords.key;
        let units = &mut self.units[range.clone()];
        let mut sides = vec![[f64::INFINITY, f64::NEG_INFINITY]; coords.dims];
        for &j in &*units {
            for (side, &v) in sides.iter_mut().zip(coords.of(j)) {
                *side = [side[0].min(v), side[1].max(v)];
            }
        }
        let varies = |c: &usize| sides[*c][0] < sides[*c][1];
        let length = |c: usize| sides[c][1] - sides[c][0];
        // The `ematch()` coordinate first: it rules out most units.
        let longest = (0..coords.key).find(varies).or_else(|| {
            (coords.key..coords.dims)
                .filter(|c| coords.plain && varies(c))
                .max_by(|&a, &b| length(a).total_cmp(&length(b)))
        });
        self.boxes.extend(sides);
        let node = self.nodes.len();
        self.nodes.push(NnNode {
            units: range.clone(),
            block: self.cells.len() / p.max(1),
            second: 0,
            same: false,
        });
        if let Some(c) = longest
            && units.len() > 32
        {
            let v = |j: usize| coords.of(j)[c];
            let half = units.len() / 2;
            let (_, &mut middle, _) =
                units.select_nth_unstable_by(half, |&a, &b| v(a).total_cmp(&v(b)));
            let middle = v(middle);
            // Units with the middle value go where that leaves the more even parts.
            let below = units.iter().filter(|&&j| v(j) < middle).count();
            let upto = units.iter().filter(|&&j| v(j) <= middle).count();
            let up = below > 0 && (upto == units.len() || half - below <= upto - half);
            units.sort_unstable_by_key(|&j| if up { v(j) >= middle } else { v(j) > middle });
            let cut = range.start + if up { below } else { upto };
            self.add(range.start..cut, coords);
            self.nodes[node].second = self.nodes.len();
            self.add(cut..range.end, coords);
            return;
        }
        units.sort_unstable();
        for units in units.chunks(8) {
            // The last block repeats its last unit.
            let at = |l: usize| units[l.min(units.len() - 1)];
            let block =
                (coords.key..coords.dims).map(|c| std::array::from_fn(|l| coords.of(at(l))[c]));
            self.cells.extend(block);
        }
    }
}

/// Finds the units of a treatment arm that a unit may be matched with.
struct NnSearch<'a> {
    x: &'a [f64],
    w: &'a [f64],
    s: &'a [f64],
    is_diag: bool,
    /// Rows of the `ematch()` variables.
    exact: Option<&'a [Vec<f64>]>,
    dtol: f64,
    p: usize,
    coords: NnCoords,
    trees: [NnTree; 2],
    /// Buffers of [`BlockDistances`].
    d: Vec<[f64; 8]>,
    dist: Vec<[f64; 8]>,
    /// Buffers of `candidates`: nodes to visit with their squared distance, and squared distances
    /// (as bits, which sort like the numbers) and weights of the closest units so far.
    visit: Vec<(f64, usize)>,
    nearest: BinaryHeap<(u64, u64)>,
    /// Number of distances, for the test that a search does not look at every unit.
    #[cfg(test)]
    measured: usize,
}

impl<'a> NnSearch<'a> {
    fn new(
        x: &'a [f64],
        w: &'a [f64],
        s: &'a [f64],
        is_diag: bool,
        exact: Option<&'a [Vec<f64>]>,
        dtol: f64,
        arms: &[Vec<usize>; 2],
    ) -> Self {
        let n = w.len();
        let p = x.len() / n.max(1);
        let coords = NnCoords::new(x, n, p, s, is_diag, exact, dtol);
        let equal = |a: usize, b: usize| {
            x[a * p..(a + 1) * p] == x[b * p..(b + 1) * p]
                && exact.is_none_or(|rows| rows[a] == rows[b])
        };
        let trees = [0, 1].map(|arm| {
            let mut tree = NnTree::new(&arms[arm], &coords);
            for leaf in tree.nodes.iter_mut().filter(|node| node.second == 0) {
                let units = &tree.units[leaf.units.clone()];
                leaf.same = units.iter().all(|&j| equal(j, units[0]));
            }
            tree
        });
        Self {
            x,
            w,
            s,
            is_diag,
            exact,
            dtol,
            p,
            coords,
            trees,
            d: vec![[0.0; 8]; p],
            dist: Vec::new(),
            visit: Vec::new(),
            nearest: BinaryHeap::new(),
            #[cfg(test)]
            measured: 0,
        }
    }

    fn row(&self, i: usize) -> &'a [f64] {
        &self.x[i * self.p..(i + 1) * self.p]
    }

    /// For each unit the first unit of its leaf if the whole leaf has the same covariates and
    /// `ematch()` values, otherwise the unit itself. Both have the same matches in the other arm.
    fn twins(&self) -> Vec<usize> {
        let mut twins: Vec<usize> = (0..self.w.len()).collect();
        for tree in &self.trees {
            for leaf in tree.nodes.iter().filter(|node| node.same) {
                let units = &tree.units[leaf.units.clone()];
                for &j in units {
                    twins[j] = units[0];
                }
            }
        }
        twins
    }

    /// Squared distance from the coordinates `at` to the box around the units of a node, or `None`
    /// if none of the units can match on `ematch()`.
    fn gap(&self, at: &[f64], tree: &NnTree, node: usize) -> Option<f64> {
        let NnCoords {
            dims, key, plain, ..
        } = self.coords;
        let sides = &tree.boxes[node * dims..(node + 1) * dims];
        let away = |c: usize| (sides[c][0] - at[c]).max(at[c] - sides[c][1]).max(0.0);
        if (0..key).any(|c| away(c) > self.coords.key_width) {
            return None;
        }
        let others = if plain { key..dims } else { 0..0 };
        Some(others.map(|c| away(c) * away(c)).sum())
    }

    /// `(squared distance, unit, weight)` of units of `arm` that match unit `i` exactly on `ematch()`
    /// and lie within `caliper`, in ascending order of the units. Unit `i` itself stands for its other
    /// `w[i] - 1` copies.
    ///
    /// These are all such units if their weights add up to less than `need`, and otherwise at least
    /// those up to the distance where `need` is reached plus its tolerance for ties.
    fn candidates(
        &mut self,
        i: usize,
        arm: usize,
        need: f64,
        caliper: Option<f64>,
        cands: &mut Vec<(f64, usize, f64)>,
    ) {
        cands.clear();
        self.visit.clear();
        self.nearest.clear();
        let (xi, w, plain) = (self.row(i), self.w, self.coords.plain);
        let (stretch, slack) = (self.coords.stretch, self.coords.slack);
        // The largest squared distance of a unit, and of a node, that `limit` leaves in the search.
        let reach = |limit: f64| {
            let apart = limit * stretch + slack;
            (limit * limit * (1.0 + 1e-13) + 1e-300, apart * apart)
        };
        let (mut max_d2, mut max_gap) = reach(caliper.filter(|_| plain).unwrap_or(f64::INFINITY));
        let mut found = 0.0;
        let tree = &self.trees[arm];
        self.visit.push((0.0, 0));
        while let Some((gap, at)) = self.visit.pop() {
            if gap > max_gap {
                continue;
            }
            let node = &tree.nodes[at];
            if node.second != 0 {
                let mut parts = [at + 1, node.second].map(|part| {
                    let gap = self.gap(self.coords.of(i), tree, part);
                    gap.map(|gap| (gap, part))
                });
                // The closer part comes last, so that it is visited first.
                if parts[0].is_some_and(|a| parts[1].is_some_and(|b| a.0 < b.0)) {
                    parts.reverse();
                }
                self.visit.extend(parts.into_iter().flatten());
                continue;
            }
            let units = &tree.units[node.units.clone()];
            // One distance for all units if they are the same, otherwise a first idea of each.
            let one = (node.same || self.p == 0) && !units.is_empty();
            let one = one.then(|| quad_dist_sq(xi, self.row(units[0]), self.s, self.is_diag));
            #[cfg(test)]
            {
                self.measured += if one.is_some() { 1 } else { units.len() };
            }
            if one.is_none() {
                let blocks = node.block..node.block + units.len().div_ceil(8);
                self.dist.clear();
                Arch::new().dispatch(BlockDistances {
                    xi: &self.coords.of(i)[self.coords.key..],
                    cells: &tree.cells[blocks.start * self.p..blocks.end * self.p],
                    s: &self.coords.metric.0,
                    is_diag: self.coords.metric.1,
                    d: &mut self.d,
                    out: &mut self.dist,
                });
            }
            for (k, &j) in units.iter().enumerate() {
                let mut d2 = if let Some(d2) = one {
                    d2
                } else {
                    let d2 = self.dist[k / 8][k % 8];
                    if plain && d2 > max_gap {
                        continue;
                    }
                    // `quad_dist_sq` skips every zero difference, the blocks only those that all
                    // eight units share. A finite sum proves that the others added nothing.
                    if plain || !d2.is_finite() {
                        quad_dist_sq(xi, self.row(j), self.s, self.is_diag)
                    } else {
                        d2.max(0.0)
                    }
                };
                let mut wj = w[j];
                if j == i {
                    if wj <= 1.0 {
                        continue;
                    }
                    (d2, wj) = (0.0, wj - 1.0);
                } else if d2 > max_d2
                    || caliper.is_some_and(|cal| d2.sqrt() > cal)
                    || self
                        .exact
                        .is_some_and(|rows| !ematch_within_tol(&rows[i], &rows[j], self.dtol))
                {
                    continue;
                }
                cands.push((d2, j, wj));
                let farthest = self.nearest.peek().map_or(0, |unit| unit.0);
                if !plain || (found >= need && d2.to_bits() >= farthest) {
                    continue;
                }
                self.nearest.push((d2.to_bits(), wj.to_bits()));
                found += wj;
                while let Some(unit) = self.nearest.peek()
                    && found - f64::from_bits(unit.1) >= need
                {
                    found -= f64::from_bits(unit.1);
                    self.nearest.pop();
                }
                if let Some(unit) = self.nearest.peek()
                    && found >= need
                {
                    let cut = f64::from_bits(unit.0).sqrt();
                    // At least the `nn_tie_limit` of this distance and of every smaller one.
                    let limit = nn_tie_limit(cut.max(self.dtol), self.dtol);
                    let (d2, gap) = reach(limit.max(2.0 * self.dtol));
                    (max_d2, max_gap) = (max_d2.min(d2), max_gap.min(gap));
                }
            }
        }
        // Each leaf is in order already.
        cands.sort_by_key(|&(_, j, _)| j);
    }
}

/// Select `m_req` nearest neighbors from `(dist_sq, idx, weight)` candidates using Stata's tie rule
/// (`d <= d_cut + dtol` if `d_cut < dtol`, else `d <= d_cut * (1 + dtol)`).
/// Uses O(M) linear-scan/selection fast paths for BOTH unit weights and positive integer fweights
/// (`wj >= 1.0`), avoiding O(M log M) full sorts across all `nn(#)` and `vce(robust, nn(#))` queries.
fn select_from_cands_d2(
    cands: &mut [(f64, usize, f64)],
    m_req: f64,
    dtol: f64,
    all_unit_w: bool,
) -> Option<NeighborMatch> {
    if cands.is_empty() {
        return None;
    }
    let collect_ties = |cands: &[(f64, usize, f64)], d_cut: f64| -> Option<NeighborMatch> {
        let limit = nn_tie_limit(d_cut, dtol);
        let limit_hi = limit * limit * (1.0 + 1e-13) + 1e-300;
        let mut picked: Vec<(f64, usize, f64)> = Vec::new();
        for &(d2, j, wj) in cands {
            if d2 <= limit_hi && d2.sqrt() <= limit {
                picked.push((d2, j, wj));
            }
        }
        picked.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let tot_w: f64 = picked.iter().map(|&(_, _, wj)| wj).sum();
        if tot_w < m_req - 1e-12 {
            return None;
        }
        let out = picked.into_iter().map(|(_, j, wj)| (j, wj)).collect();
        Some((out, d_cut, tot_w))
    };

    if m_req <= 1.0 {
        let mut min_d2 = f64::INFINITY;
        for &(d2, _, wj) in cands.iter() {
            if wj > 0.0 && d2 < min_d2 {
                min_d2 = d2;
            }
        }
        if !min_d2.is_finite() {
            return None;
        }
        return collect_ties(cands, min_d2.sqrt());
    }

    if m_req.fract() == 0.0 {
        let k = m_req as usize;
        if k == 2 {
            // Works for BOTH unit weights and positive integer fweights (all wj >= 1.0):
            // the 2nd-weight threshold is either the closest candidate (if w1 >= 2) or the 2nd closest.
            let mut m1 = f64::INFINITY;
            let mut w1 = 0.0;
            let mut m2 = f64::INFINITY;
            let mut w2 = 0.0;
            for &(d2, _, wj) in cands.iter() {
                if wj <= 0.0 {
                    continue;
                }
                if d2 < m1 {
                    m2 = m1;
                    w2 = w1;
                    m1 = d2;
                    w1 = wj;
                } else if d2 < m2 {
                    m2 = d2;
                    w2 = wj;
                }
            }
            if !m1.is_finite() {
                return None;
            }
            if w1 >= m_req - 1e-12 {
                return collect_ties(cands, m1.sqrt());
            }
            if m2.is_finite() && w1 + w2 >= m_req - 1e-12 {
                return collect_ties(cands, m2.sqrt());
            }
            if all_unit_w || !m2.is_finite() {
                return None;
            }
        } else if k > 2 && k <= cands.len() {
            // Every fweight is >= 1.0, so the cumulative weight of the `k` smallest entries is >= k = m_req.
            if all_unit_w {
                let d_cut = cands
                    .select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0))
                    .1
                    .0
                    .sqrt();
                return collect_ties(cands, d_cut);
            }
            let (_, _, _) = cands.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            cands[..k].sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut cum = 0.0;
            let mut d_thresh = None;
            for &(d2, _, wj) in &cands[..k] {
                cum += wj;
                if cum >= m_req - 1e-12 {
                    d_thresh = Some(d2.sqrt());
                    break;
                }
            }
            if let Some(d_cut) = d_thresh {
                return collect_ties(cands, d_cut);
            }
        }
    }

    cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut cum = 0.0;
    let mut d_thresh = None;
    for &(d2, _, wj) in cands.iter() {
        cum += wj;
        if cum >= m_req - 1e-12 {
            d_thresh = Some(d2.sqrt());
            break;
        }
    }
    let d_cut = d_thresh?;
    let limit = nn_tie_limit(d_cut, dtol);
    let mut out = Vec::new();
    let mut tot_w = 0.0;
    for &(d2, j, wj) in cands.iter() {
        if d2.sqrt() <= limit {
            out.push((j, wj));
            tot_w += wj;
        } else {
            break;
        }
    }
    Some((out, d_cut, tot_w))
}

/// Same-arm neighbor selection for AI robust variance (`nnmatch`): matches Stata's fweight clamping
/// rule where a unit with `self_w > 1` succeeds using all available same-arm weight when
/// `tot_other + 1 >= vnn_req`, while a unit with `self_w == 1` strictly requires `tot_other >= vnn_req`.
fn select_from_cands_same_arm_d2(
    cands: &mut [(f64, usize, f64)],
    vnn_req: f64,
    dtol: f64,
    all_unit_w: bool,
    self_w: f64,
) -> Option<NeighborMatch> {
    if let Some(res) = select_from_cands_d2(cands, vnn_req, dtol, all_unit_w) {
        return Some(res);
    }
    if self_w > 1.0 && !cands.is_empty() {
        let tot_w: f64 = cands.iter().map(|&(_, _, wj)| wj).sum();
        if tot_w > 0.0 && tot_w + 1.0 >= vnn_req - 1e-12 {
            cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let d_cut = cands.last().map_or(0.0, |c| c.0.sqrt());
            let out = cands.iter().map(|&(_, j, wj)| (j, wj)).collect();
            return Some((out, d_cut, tot_w));
        }
    }
    None
}

/// Fast `O(log n + M)` 1D sorted-arm neighbor finder for propensity-score matching.
struct SortedArm1D {
    /// Sorted by `(ps_val, kept_idx)`.
    entries: Vec<(f64, usize, f64)>,
}

impl SortedArm1D {
    fn new(ps: &[f64], t_bin: &[u8], w: &[f64], arm: u8) -> Self {
        let mut entries: Vec<(f64, usize, f64)> = (0..ps.len())
            .filter(|&i| t_bin[i] == arm)
            .map(|i| (ps[i], i, w[i]))
            .collect();
        entries.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Self { entries }
    }

    /// Query `m_req` nearest neighbors in propensity-score space.
    /// Black-box verified Stata 19.5: `psmatch` ties strictly on equal distance (`d <= d_cut`,
    /// `tie_tol = 0.0`) so small non-zero propensity-score gaps never create spurious ties.
    fn query_with_ps(
        &self,
        ps: &[f64],
        p0: f64,
        m_req: f64,
        exclude_self: Option<(usize, f64)>,
    ) -> Option<NeighborMatch> {
        let mut selected: Vec<(usize, f64)> = Vec::new();
        let mut cum = 0.0;
        let mut d_cut: Option<f64> = None;

        if let Some((si, sw)) = exclude_self
            && sw > 1.0
        {
            let rem = sw - 1.0;
            selected.push((si, rem));
            cum += rem;
            if cum >= m_req - 1e-12 {
                d_cut = Some(0.0);
            }
        }

        let self_idx = exclude_self.map(|(si, _)| si);
        let len = self.entries.len();
        let pos = self.entries.partition_point(|e| e.0 < p0);
        let mut left: isize = (pos as isize) - 1;
        let mut right: usize = pos;

        loop {
            while left >= 0 && Some(self.entries[left as usize].1) == self_idx {
                left -= 1;
            }
            while right < len && Some(self.entries[right].1) == self_idx {
                right += 1;
            }
            let dl = if left >= 0 {
                (p0 - self.entries[left as usize].0).abs()
            } else {
                f64::INFINITY
            };
            let dr = if right < len {
                (self.entries[right].0 - p0).abs()
            } else {
                f64::INFINITY
            };
            if !dl.is_finite() && !dr.is_finite() {
                break;
            }
            let take_left = dl < dr
                || (dl == dr
                    && left >= 0
                    && right < len
                    && self.entries[left as usize].1 < self.entries[right].1);
            let (d, idx, wj) = if take_left {
                let e = self.entries[left as usize];
                left -= 1;
                (dl, e.1, e.2)
            } else {
                let e = self.entries[right];
                right += 1;
                (dr, e.1, e.2)
            };
            if let Some(cut) = d_cut {
                if d <= cut {
                    selected.push((idx, wj));
                    cum += wj;
                } else {
                    break;
                }
            } else {
                selected.push((idx, wj));
                cum += wj;
                if cum >= m_req - 1e-12 {
                    d_cut = Some(d);
                }
            }
        }

        let cut = d_cut?;
        selected.sort_by(|a, b| {
            let da = (p0 - ps[a.0]).abs();
            let db = (p0 - ps[b.0]).abs();
            da.total_cmp(&db).then_with(|| a.0.cmp(&b.0))
        });
        Some((selected, cut, cum))
    }

    /// Check in `O(log n + k)` whether total arm weight within propensity-score caliper `cal`
    /// (including `sw - 1` self-copies at distance 0 when `exclude_self = Some((si, sw))` with
    /// `sw > 1`) meets `needed_w`.
    fn has_weight_within(
        &self,
        p0: f64,
        cal: f64,
        needed_w: f64,
        exclude_self: Option<(usize, f64)>,
    ) -> bool {
        let mut avail = match exclude_self {
            Some((_, sw)) if sw > 1.0 => sw - 1.0,
            _ => 0.0,
        };
        if avail >= needed_w - 1e-12 {
            return true;
        }
        let self_idx = exclude_self.map(|(si, _)| si);
        let lo = self.entries.partition_point(|e| e.0 < p0 - cal - 1e-15);
        for &(p, idx, wj) in &self.entries[lo..] {
            if p > p0 + cal + 1e-15 {
                break;
            }
            if Some(idx) == self_idx {
                continue;
            }
            if (p0 - p).abs() <= cal {
                avail += wj;
                if avail >= needed_w - 1e-12 {
                    return true;
                }
            }
        }
        false
    }
}

/// Weighted OLS `beta = (Z' W Z)^{-} Z' W y` with weighted mean-centering when `has_cons_last`
/// is true: protects the intercept from being dropped under matched-subsample rank deficiency and
/// uses Stata's largest-diagonal pivoted symmetric inverse on the centered slope Gram matrix.
fn weighted_ols_ordered(
    z: &[Vec<f64>],
    y: &[f64],
    weights: &[f64],
    has_cons_last: bool,
) -> Vec<f64> {
    let p = z.first().map_or(0, Vec::len);
    if p == 0 {
        return Vec::new();
    }
    let w_sum: f64 = weights.iter().copied().filter(|&wi| wi > 0.0).sum();
    if w_sum <= 0.0 {
        return vec![0.0; p];
    }
    if !has_cons_last {
        let mut ztz = vec![0.0; p * p];
        let mut zty = vec![0.0; p];
        for i in 0..y.len() {
            let wi = weights[i];
            if wi <= 0.0 {
                continue;
            }
            let zi = &z[i];
            let wyi = wi * y[i];
            for a in 0..p {
                let wza = wi * zi[a];
                zty[a] += zi[a] * wyi;
                for b in a..p {
                    ztz[a * p + b] += wza * zi[b];
                }
            }
        }
        for a in 0..p {
            for b in (a + 1)..p {
                ztz[b * p + a] = ztz[a * p + b];
            }
        }
        let (inv, _) = sym_invsym_pivoted(&ztz, p);
        let mut beta = vec![0.0; p];
        for a in 0..p {
            let mut s = 0.0;
            for b in 0..p {
                s += inv[a * p + b] * zty[b];
            }
            beta[a] = s;
        }
        return beta;
    }

    let k = p - 1;
    let mut mz = vec![0.0; k];
    let mut my = 0.0;
    for i in 0..y.len() {
        let wi = weights[i];
        if wi <= 0.0 {
            continue;
        }
        my += wi * y[i];
        let zi = &z[i];
        for c in 0..k {
            mz[c] += wi * zi[c];
        }
    }
    my /= w_sum;
    for m in &mut mz {
        *m /= w_sum;
    }
    let mut beta = vec![0.0; p];
    if k > 0 {
        let mut ztz = vec![0.0; k * k];
        let mut zty = vec![0.0; k];
        for i in 0..y.len() {
            let wi = weights[i];
            if wi <= 0.0 {
                continue;
            }
            let zi = &z[i];
            let wdy = wi * (y[i] - my);
            for a in 0..k {
                let da = zi[a] - mz[a];
                let wda = wi * da;
                zty[a] += da * wdy;
                for b in a..k {
                    ztz[a * k + b] += wda * (zi[b] - mz[b]);
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                ztz[b * k + a] = ztz[a * k + b];
            }
        }
        let (inv, _) = sym_invsym_pivoted(&ztz, k);
        for a in 0..k {
            let mut s = 0.0;
            for b in 0..k {
                s += inv[a * k + b] * zty[b];
            }
            beta[a] = s;
        }
    }
    let mut cons = my;
    for c in 0..k {
        cons -= beta[c] * mz[c];
    }
    beta[p - 1] = cons;
    beta
}

// =============================================================================
// Stage-1 Propensity Score MLE (`logit` / `probit`)
// =============================================================================

struct PsFit {
    /// Active fitted coefficients `beta` (`k_act`).
    beta: Vec<f64>,
    /// Final log-likelihood `ll`.
    ll: f64,
    /// Predicted probabilities `p_i = P(t == treated | Z_i)` on kept rows.
    ps: Vec<f64>,
    /// Density `dp_i = f(Z_i' beta)` on kept rows.
    dp: Vec<f64>,
    /// OIM information inverse `I_oim^{-1}` (`k_act x k_act`).
    i_inv: Vec<f64>,
}

/// Fast log-likelihood-only evaluation for `logit`/`probit` line search and forward stepping.
fn ps_ll_only(
    z: &[Vec<f64>],
    t_bin: &[u8],
    w: &[f64],
    beta: &[f64],
    kind: PsModelKind,
    normal: &Normal,
) -> f64 {
    let k = beta.len();
    let mut ll = 0.0;
    for i in 0..t_bin.len() {
        let zi = &z[i];
        let mut xb = 0.0;
        for c in 0..k {
            xb += zi[c] * beta[c];
        }
        let l = match kind {
            PsModelKind::Logit => {
                let log1p_exp = if xb > 0.0 {
                    xb + (-xb).exp().ln_1p()
                } else {
                    xb.exp().ln_1p()
                };
                f64::from(t_bin[i]) * xb - log1p_exp
            }
            PsModelKind::Probit => {
                let (log_p, log_1mp, _, _) = probit_stable_terms(xb, normal);
                if t_bin[i] == 1 { log_p } else { log_1mp }
            }
        };
        ll += w[i] * l;
    }
    ll
}

/// Evaluate `(log_lik, grad, oim_hess)` for binary `logit` or `probit` MLE.
fn ps_ll_grad_hess(
    z: &[Vec<f64>],
    t_bin: &[u8],
    w: &[f64],
    beta: &[f64],
    kind: PsModelKind,
    normal: &Normal,
) -> (f64, Vec<f64>, Vec<f64>) {
    let k = beta.len();
    let mut ll = 0.0;
    let mut grad = vec![0.0; k];
    let mut hess = vec![0.0; k * k];
    for i in 0..t_bin.len() {
        let zi = &z[i];
        let wi = w[i];
        let mut xb = 0.0;
        for c in 0..k {
            xb += zi[c] * beta[c];
        }
        let ti = f64::from(t_bin[i]);
        let (ll_i, score, h_i) = match kind {
            PsModelKind::Logit => {
                // Numerically stable log-likelihood and derivatives.
                let p = if xb >= 0.0 {
                    1.0 / (1.0 + (-xb).exp())
                } else {
                    let ex = xb.exp();
                    ex / (1.0 + ex)
                };
                let log1p_exp = if xb > 0.0 {
                    xb + (-xb).exp().ln_1p()
                } else {
                    xb.exp().ln_1p()
                };
                let l = ti * xb - log1p_exp;
                let dp = p * (1.0 - p);
                (l, ti - p, dp)
            }
            PsModelKind::Probit => {
                let (log_p, log_1mp, r1, r0) = probit_stable_terms(xb, normal);
                let l = if t_bin[i] == 1 { log_p } else { log_1mp };
                let score = if t_bin[i] == 1 { r1 } else { -r0 };
                let h = if t_bin[i] == 1 {
                    r1 * (xb + r1)
                } else {
                    r0 * (r0 - xb)
                };
                (l, score, h.max(0.0))
            }
        };
        ll += wi * ll_i;
        let ws = wi * score;
        let wh = wi * h_i;
        for a in 0..k {
            let za = zi[a];
            grad[a] += ws * za;
            let wha = wh * za;
            for b in a..k {
                hess[a * k + b] += wha * zi[b];
            }
        }
    }
    for a in 0..k {
        for b in (a + 1)..k {
            hess[b * k + a] = hess[a * k + b];
        }
    }
    (ll, grad, hess)
}

/// Stable `(ln Phi(x), ln(1-Phi(x)), phi(x)/Phi(x), phi(x)/(1-Phi(x)))` across extreme tails.
fn probit_stable_terms(x: f64, normal: &Normal) -> (f64, f64, f64, f64) {
    let phi = normal.pdf(x);
    let log_phi = -0.5 * (x * x + (2.0 * std::f64::consts::PI).ln());
    if x < -8.0 {
        // Asymptotic expansion: Phi(x) ~ phi(x) / (-x) * (1 - 1/x^2 + 3/x^4)
        let ax = -x;
        let inv = 1.0 / ax;
        let inv2 = inv * inv;
        let series = 1.0 - inv2 + 3.0 * inv2 * inv2;
        let r1 = ax / series;
        let log_p = log_phi - r1.ln();
        let p = log_p.exp();
        let log_1mp = (-p).ln_1p();
        let r0 = phi / (1.0 - p).max(1e-300);
        (log_p, log_1mp, r1, r0)
    } else if x > 8.0 {
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        let series = 1.0 - inv2 + 3.0 * inv2 * inv2;
        let r0 = x / series;
        let log_1mp = log_phi - r0.ln();
        let q = log_1mp.exp();
        let log_p = (-q).ln_1p();
        let r1 = phi / (1.0 - q).max(1e-300);
        (log_p, log_1mp, r1, r0)
    } else {
        let p = normal.cdf(x).clamp(1e-300, 1.0 - 1e-16);
        let q = normal.cdf(-x).clamp(1e-300, 1.0 - 1e-16);
        (p.ln(), q.ln(), phi / p, phi / q)
    }
}

fn fit_propensity_model(
    z_rows: &[Vec<f64>],
    k: usize,
    t_bin: &[u8],
    w: &[f64],
    kind: PsModelKind,
    max_iter: usize,
) -> Result<PsFit, SessionError> {
    let n = t_bin.len();
    if k == 0 {
        return Err(SessionError::runtime(
            459,
            "treatment model has no active regressors",
        ));
    }
    let normal = Normal::new(0.0, 1.0).expect("standard normal");
    let mut beta = vec![0.0; k];
    // Initialize intercept (last column if constant) at empirical log-odds / probit.
    let n_eff: f64 = w.iter().sum();
    let n1: f64 = (0..n).filter(|&i| t_bin[i] == 1).map(|i| w[i]).sum();
    let p_bar = (n1 / n_eff).clamp(1e-6, 1.0 - 1e-6);
    let is_last_const = z_rows.iter().all(|r| (r[k - 1] - 1.0).abs() < 1e-12);
    if is_last_const {
        beta[k - 1] = match kind {
            PsModelKind::Logit => (p_bar / (1.0 - p_bar)).ln(),
            PsModelKind::Probit => normal.inverse_cdf(p_bar),
        };
    }

    let (mut ll, mut grad, mut hess) = ps_ll_grad_hess(z_rows, t_bin, w, &beta, kind, &normal);
    for _ in 0..max_iter.max(1) {
        let Some(h_inv) = invert_sym(&hess, k) else {
            let (h_inv_p, rank) = sym_invsym_pivoted(&hess, k);
            if rank == 0 {
                if ll > -1e-5 {
                    break;
                }
                return Err(SessionError::runtime(
                    430,
                    "treatment model failed to converge (singular Hessian)",
                ));
            }
            let mut step = vec![0.0; k];
            for a in 0..k {
                for b in 0..k {
                    step[a] += h_inv_p[a * k + b] * grad[b];
                }
            }
            let max_step = step.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if max_step < 1e-12 {
                break;
            }
            for c in 0..k {
                beta[c] += 0.5 * step[c];
            }
            let next = ps_ll_grad_hess(z_rows, t_bin, w, &beta, kind, &normal);
            ll = next.0;
            grad = next.1;
            hess = next.2;
            continue;
        };
        let mut step = vec![0.0; k];
        for a in 0..k {
            let mut s = 0.0;
            for b in 0..k {
                s += h_inv[a * k + b] * grad[b];
            }
            step[a] = s;
        }
        let g_norm = grad.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let s_norm = step.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if s_norm < 1e-12 && g_norm < 1e-9 {
            break;
        }
        // Damped backtracking line search + Stata `ml` forward stepping (0.125, 0.25, 0.5, ...)
        // and Stata's default stopping rule (`(ltol < 1e-7 || tol < 1e-6) && nrtol < 1e-5`).
        let mut scale = 1.0;
        let mut halvings = 0usize;
        let mut accepted = false;
        let mut cand_beta = vec![0.0; k];
        let mut best_ll = f64::NEG_INFINITY;
        for _ in 0..25 {
            for c in 0..k {
                cand_beta[c] = beta[c] + scale * step[c];
            }
            let ll_try = ps_ll_only(z_rows, t_bin, w, &cand_beta, kind, &normal);
            if ll_try.is_finite() && ll_try >= ll - 1e-12 * ll.abs().max(1.0) {
                best_ll = ll_try;
                accepted = true;
                break;
            }
            halvings += 1;
            scale *= 0.5;
        }
        if !accepted {
            break;
        }
        if halvings == 0 && best_ll.is_finite() {
            let mut increment = 0.125;
            let mut best_scale = 1.0;
            let mut trial = vec![0.0; k];
            for _ in 0..60 {
                let trial_scale = best_scale + increment;
                for c in 0..k {
                    trial[c] = beta[c] + trial_scale * step[c];
                }
                let ll_trial = ps_ll_only(z_rows, t_bin, w, &trial, kind, &normal);
                if !(ll_trial.is_finite() && ll_trial > best_ll) {
                    break;
                }
                best_scale = trial_scale;
                best_ll = ll_trial;
                cand_beta.copy_from_slice(&trial);
                increment *= 2.0;
            }
        }
        let (cand_ll, cand_g, cand_h) =
            ps_ll_grad_hess(z_rows, t_bin, w, &cand_beta, kind, &normal);
        let ltol = (cand_ll - ll).abs() / (ll.abs() + 1.0) < 1e-7;
        let tol = cand_beta
            .iter()
            .zip(&beta)
            .map(|(nb, ob)| (nb - ob).abs() / (ob.abs() + 1.0))
            .fold(0.0f64, f64::max)
            < 1e-6;
        let nrtol = if let Some(nh_inv) = invert_sym(&cand_h, k) {
            let q = quad_form_sym(&cand_g, &nh_inv);
            q.is_finite() && q.abs() < 1e-5
        } else {
            let (nh_inv_p, rank) = sym_invsym_pivoted(&cand_h, k);
            if rank == 0 {
                cand_g.iter().fold(0.0f64, |m, v| m.max(v.abs())) < 1e-8
            } else {
                let q = quad_form_sym(&cand_g, &nh_inv_p);
                q.is_finite() && q.abs() < 1e-5
            }
        };
        beta = cand_beta;
        ll = cand_ll;
        grad = cand_g;
        hess = cand_h;
        if (ltol || tol) && nrtol {
            break;
        }
    }

    let (ll_final, _, i_oim) = ps_ll_grad_hess(z_rows, t_bin, w, &beta, kind, &normal);
    let i_inv = invert_sym(&i_oim, k).unwrap_or_else(|| sym_invsym_pivoted(&i_oim, k).0);

    let mut ps = Vec::with_capacity(n);
    let mut dp = Vec::with_capacity(n);
    for zi in z_rows {
        let mut xb = 0.0;
        for c in 0..k {
            xb += zi[c] * beta[c];
        }
        let (p_i, dp_i) = match kind {
            PsModelKind::Logit => {
                let p = if xb >= 0.0 {
                    1.0 / (1.0 + (-xb).exp())
                } else {
                    let ex = xb.exp();
                    ex / (1.0 + ex)
                };
                (p, p * (1.0 - p))
            }
            PsModelKind::Probit => (normal.cdf(xb), normal.pdf(xb)),
        };
        ps.push(p_i);
        dp.push(dp_i);
    }

    Ok(PsFit {
        beta,
        ll: ll_final,
        ps,
        dp,
        i_inv,
    })
}

/// Return `true` iff `col` takes at most 2 distinct finite `f32` values over `alive` rows.
fn col_has_at_most_two_f32_vals(col: &[f64], alive: &[bool]) -> bool {
    let mut v1: Option<f64> = None;
    let mut v2: Option<f64> = None;
    for (&raw, &is_alive) in col.iter().zip(alive.iter()) {
        if !is_alive {
            continue;
        }
        let xf = (raw as f32) as f64;
        if !xf.is_finite() {
            continue;
        }
        if v1 == Some(xf) || v2 == Some(xf) {
            continue;
        }
        if v1.is_none() {
            v1 = Some(xf);
        } else if v2.is_none() {
            v2 = Some(xf);
        } else {
            return false;
        }
    }
    true
}

/// Detect complete (`r(2000)`) or partial/two-valued (`r(459)`) perfect prediction in Stage-1
/// `psmatch` propensity-score regressors using Stata 19.5's `logit`/`probit` float32 screening
/// rule across all non-intercept columns — including reconstructed factor base levels (`1b.g`) and
/// non-binary regressors whose nonzero/tail values share a single treatment arm.
/// Black-box verified Stata 19.5: two-valued separators (`<= 2` distinct values) and factor-level
/// drops yield `r(459)`; `r(2000)` is returned only when a `> 2`-valued covariate completely
/// separates the treatment arms and no two-valued/partial perfect predictor exists.
fn detect_ps_perfect_predictor(
    session: &StataSession,
    sample: &SampleIndexMap,
    tm_expanded: &ExpandedDesignMatrix,
    t_bin: &[u8],
) -> Result<(), SessionError> {
    let n = t_bin.len();
    let y_bin: Vec<bool> = t_bin.iter().map(|&t| t == 1).collect();
    let mut alive = vec![true; n];
    let ds = session.dataset();

    let screen_indices: Vec<usize> = (0..tm_expanded.spec.n_cols())
        .filter(|&i| {
            let c = &tm_expanded.spec.columns[i];
            c.stripe.1 != "_cons" && !c.is_empty && !c.is_duplicate && (c.is_base || !c.is_omitted)
        })
        .collect();

    // Reconstruct {0, 1} indicator columns for factor base levels (`1b.g`), whose `full_columns`
    // entries are zero in `ExpandedDesignMatrix`.
    let mut base_cols: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for &idx in &screen_indices {
        if !tm_expanded.spec.columns[idx].is_base {
            continue;
        }
        let comps = &tm_expanded.spec.columns[idx].components;
        let vals: Vec<f64> = sample
            .kept_rows()
            .iter()
            .map(|&orig_row| {
                let mut matched = true;
                for comp in comps {
                    match comp {
                        FittedComponent::FactorLevel { var, level, .. } => {
                            let ok = ds
                                .variable(var)
                                .and_then(|v| v.data().get_num(orig_row))
                                .is_some_and(|num| {
                                    matches!(num, StataNum::Finite(f) if (f - (*level as f64)).abs() == 0.0)
                                });
                            if !ok {
                                matched = false;
                                break;
                            }
                        }
                        FittedComponent::Continuous { .. } | FittedComponent::Constant => {
                            matched = false;
                            break;
                        }
                    }
                }
                if matched { 1.0 } else { 0.0 }
            })
            .collect();
        base_cols.insert(idx, vals);
    }

    let mut dropped_cols = std::collections::BTreeSet::new();
    let mut any_dropped_obs = false;
    let mut saw_multival_complete_sep = false;
    loop {
        let mut changed = false;
        for &idx in &screen_indices {
            if dropped_cols.contains(&idx) {
                continue;
            }
            let col: &[f64] = if let Some(b) = base_cols.get(&idx) {
                b.as_slice()
            } else {
                tm_expanded.full_columns[idx].as_slice()
            };
            match screen_column_float32(col, &y_bin, &alive) {
                Ok(Some((kept_val, _rule))) => {
                    for (i, is_alive) in alive.iter_mut().enumerate() {
                        if *is_alive && ((col[i] as f32) as f64) != kept_val {
                            *is_alive = false;
                            any_dropped_obs = true;
                        }
                    }
                    dropped_cols.insert(idx);
                    changed = true;
                }
                Ok(None) => {}
                Err(e) if e.rc() == 2000 => {
                    if col_has_at_most_two_f32_vals(col, &alive) {
                        return Err(SessionError::runtime(
                            459,
                            "treatment model has a covariate that predicts treatment perfectly",
                        ));
                    }
                    saw_multival_complete_sep = true;
                }
                Err(e) => return Err(e),
            }
        }
        if !changed {
            break;
        }
    }

    if saw_multival_complete_sep {
        return Err(SessionError::runtime(
            2000,
            "no observations; outcome predicts data perfectly",
        ));
    }
    if any_dropped_obs {
        return Err(SessionError::runtime(
            459,
            "treatment model has a covariate that predicts treatment perfectly",
        ));
    }
    Ok(())
}

/// Weighted sample `(mean_y, var_y, cov_zy)` over a set of `(wt, y, z_row)` points (denom `tot - 1`).
fn weighted_y_z_moments(pts: &[(f64, f64, &[f64])], k: usize) -> Option<(f64, f64, Vec<f64>)> {
    let tot: f64 = pts.iter().map(|p| p.0).sum();
    if tot <= 1.0 {
        return None;
    }
    let my: f64 = pts.iter().map(|p| p.0 * p.1).sum::<f64>() / tot;
    let mut mz = vec![0.0; k];
    for &(wt, _, z) in pts {
        for c in 0..k {
            mz[c] += wt * z[c];
        }
    }
    for m in &mut mz {
        *m /= tot;
    }
    let denom = tot - 1.0;
    let mut sy2 = 0.0;
    let mut cov_zy = vec![0.0; k];
    for &(wt, yv, z) in pts {
        let dy = yv - my;
        sy2 += wt * dy * dy;
        let wdy = wt * dy;
        for c in 0..k {
            cov_zy[c] += wdy * (z[c] - mz[c]);
        }
    }
    sy2 /= denom;
    for c in &mut cov_zy {
        *c /= denom;
    }
    Some((my, sy2, cov_zy))
}

#[inline]
fn quad_form_sym(u: &[f64], mat: &[f64]) -> f64 {
    let k = u.len();
    let mut acc = 0.0;
    for a in 0..k {
        let ua = u[a];
        if ua == 0.0 {
            continue;
        }
        let row = a * k;
        let mut s = 0.0;
        for b in 0..k {
            s += mat[row + b] * u[b];
        }
        acc += ua * s;
    }
    acc
}

// =============================================================================
// `teffects nnmatch`
// =============================================================================

struct NnOptions {
    estimand: Estimand,
    nneighbor: usize,
    metric: NnMetric,
    biasadj: Option<String>,
    ematch: Option<String>,
    caliper: Option<f64>,
    dtolerance: f64,
    osample: Option<String>,
    generate: Option<String>,
    control: Option<String>,
    tlevel: Option<String>,
    vce: TeffectsVce,
    level: f64,
    display: DisplayOptions,
}

fn parse_nnmatch_options(
    session: &StataSession,
    opts_raw: &str,
) -> Result<NnOptions, SessionError> {
    let default_level = confidence_level(session);
    let mut estimand: Option<Estimand> = None;
    let mut nneighbor: Option<usize> = None;
    let mut metric: Option<NnMetric> = None;
    let mut biasadj: Option<String> = None;
    let mut ematch: Option<String> = None;
    let mut caliper: Option<f64> = None;
    let mut dtolerance: Option<f64> = None;
    let mut osample: Option<String> = None;
    let mut generate: Option<String> = None;
    let mut control: Option<String> = None;
    let mut tlevel: Option<String> = None;
    let mut vce: Option<TeffectsVce> = None;
    let mut level: Option<f64> = None;
    let mut saw_default_dup = false;
    let display = DisplayOptions::default();

    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        if lower == "ate" && opt.arg.is_none() {
            match estimand {
                Some(Estimand::Atet) => {
                    return Err(SessionError::runtime(
                        184,
                        "options ate and atet may not be combined",
                    ));
                }
                Some(Estimand::Ate) => {
                    return Err(SessionError::runtime(
                        198,
                        "option ate specified more than once",
                    ));
                }
                None => estimand = Some(Estimand::Ate),
            }
        } else if lower == "atet" && opt.arg.is_none() {
            match estimand {
                Some(Estimand::Ate) => {
                    return Err(SessionError::runtime(
                        184,
                        "options ate and atet may not be combined",
                    ));
                }
                Some(Estimand::Atet) => {
                    return Err(SessionError::runtime(
                        198,
                        "option atet specified more than once",
                    ));
                }
                None => estimand = Some(Estimand::Atet),
            }
        } else if abbrev(&lower, "pomeans", 3) {
            return Err(SessionError::runtime(
                198,
                "option pomeans not allowed with teffects nnmatch",
            ));
        } else if abbrev(&lower, "nneighbor", 2) {
            if nneighbor.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option nneighbor() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            nneighbor = Some(if arg.is_empty() {
                1
            } else {
                parse_positive_int(Some(arg), "nneighbor", 1)?
            });
        } else if abbrev(&lower, "metric", 1) {
            if metric.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option metric() specified more than once",
                ));
            }
            metric = Some(parse_nn_metric(opt.arg.as_deref())?);
        } else if abbrev(&lower, "biasadj", 4) {
            if biasadj.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option biasadj() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "biasadj() requires a varlist"));
            }
            biasadj = Some(arg.to_string());
        } else if abbrev(&lower, "ematch", 1) {
            if ematch.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option ematch() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "ematch() requires a varlist"));
            }
            ematch = Some(arg.to_string());
        } else if abbrev(&lower, "caliper", 3) {
            if caliper.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option caliper() specified more than once",
                ));
            }
            let v = parse_real_opt(opt.arg.as_deref(), "caliper")?;
            if v <= 0.0 {
                return Err(SessionError::runtime(
                    198,
                    "caliper() must be strictly positive",
                ));
            }
            caliper = Some(v);
        } else if abbrev(&lower, "dtolerance", 4) {
            if dtolerance.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option dtolerance() specified more than once",
                ));
            }
            let v = parse_real_opt(opt.arg.as_deref(), "dtolerance")?;
            if v <= 0.0 {
                return Err(SessionError::runtime(
                    198,
                    "dtolerance() must be strictly positive",
                ));
            }
            dtolerance = Some(v);
        } else if abbrev(&lower, "osample", 2) {
            if osample.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option osample() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if !arg.is_empty() {
                validate_new_var_free(session, arg)?;
                osample = Some(arg.to_string());
            }
        } else if abbrev(&lower, "generate", 3) {
            if generate.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option generate() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if !arg.is_empty() {
                if !is_valid_stata_varname(arg) {
                    return Err(SessionError::runtime(198, format!("{arg} invalid name")));
                }
                generate = Some(arg.to_string());
            }
        } else if abbrev(&lower, "control", 3) {
            if control.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option control() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "control() requires a level"));
            }
            control = Some(arg.to_string());
        } else if abbrev(&lower, "tlevel", 3) {
            if tlevel.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option tlevel() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "tlevel() requires a level"));
            }
            tlevel = Some(arg.to_string());
        } else if lower == "vce" {
            if vce.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option vce() specified more than once",
                ));
            }
            vce = Some(parse_teffects_vce(opt.arg.as_deref())?);
        } else if is_level_option(&opt.name) {
            apply_teffects_level_opt(
                &mut level,
                &mut saw_default_dup,
                opt.arg.as_deref(),
                default_level,
            )?;
        } else if is_ignorable_teffects_display_opt(&lower, opt.arg.is_some()) {
            // Accepted display option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    Ok(NnOptions {
        estimand: estimand.unwrap_or(Estimand::Ate),
        nneighbor: nneighbor.unwrap_or(1),
        metric: metric.unwrap_or(NnMetric::Mahalanobis),
        biasadj,
        ematch,
        caliper,
        dtolerance: dtolerance.unwrap_or(DEFAULT_DTOLERANCE),
        osample,
        generate,
        control,
        tlevel,
        vce: vce.unwrap_or(TeffectsVce::Robust {
            vnn: 2,
            explicit_nn: false,
        }),
        level: level.unwrap_or(default_level),
        display,
    })
}

struct NnComputeOutput {
    result: EstimationResult,
    sample: SampleIndexMap,
    matches: Vec<Vec<usize>>,
    violated: Option<Vec<bool>>,
    dsig_base_vars: Vec<String>,
}

fn exec_nnmatch(
    session: &mut StataSession,
    after_sub: &str,
    opts_raw: &str,
    full_rest: &str,
) -> Result<(), SessionError> {
    let opts = parse_nnmatch_options(session, opts_raw)?;
    let (clause1, clause2, tail) = parse_two_parens(after_sub)?;
    if clause1.contains(',') {
        return Err(SessionError::runtime(
            101,
            "options not allowed inside teffects nnmatch outcome parentheses",
        ));
    }
    if clause2.contains(',') {
        return Err(SessionError::runtime(
            198,
            "options not allowed inside teffects nnmatch treatment parentheses",
        ));
    }
    let (weight, if_expr, in_range) = parse_tail_weights_if_in(&tail)?;

    // Parse clause1 = (ovar omvarlist), clause2 = (tvar)
    let clause1 = clause1.trim();
    if clause1.is_empty() {
        return Err(SessionError::syntax("nnmatch requires an outcome variable"));
    }
    let (ovar_raw, omvar_raw) = clause1
        .split_once(char::is_whitespace)
        .unwrap_or((clause1, ""));
    let omvar_raw = omvar_raw.trim();
    // Black-box Stata 19.5: the variables of `ematch()` are enough, and then no distance is measured.
    let only_exact = omvar_raw.is_empty();
    if only_exact && opts.ematch.is_none() {
        return Err(SessionError::runtime(
            100,
            "nnmatch requires matching variables or ematch()",
        ));
    }
    // Black-box Stata 19.5: also where no distance is measured.
    if opts.caliper.is_some_and(|c| c <= opts.dtolerance) {
        return Err(SessionError::syntax(
            "caliper() must be larger than dtolerance()",
        ));
    }
    if only_exact && !matches!(opts.metric, NnMetric::Mahalanobis) {
        return Err(SessionError::syntax(
            "metric() requires matching variables after the outcome variable",
        ));
    }

    // Run computation inside `with_ts_columns(..., true)` so temporary TS columns never dirty `c(changed)`.
    // Any permanent `osample` / `generate` variables are added right after, marking dirty iff created.
    let computed = with_ts_columns(
        session,
        true,
        |session| -> Result<NnComputeOutput, SessionError> {
            let ovar = resolve_single_var(session, ovar_raw, 198)?;
            let tvar = resolve_sole_clause_var(session, &clause2, 101)?;

            let om_expanded_str = expand_plain_wildcards(session.dataset(), omvar_raw)?;
            let parsed_om = if only_exact {
                ParsedTermList::default()
            } else {
                parse_factor_varlist(&om_expanded_str)?
            };
            if parsed_om.terms.is_empty() && !only_exact {
                return Err(SessionError::runtime(
                    198,
                    "nnmatch requires at least one matching variable",
                ));
            }
            reject_ts_in_parsed(&parsed_om)?;
            if parsed_om.referenced_variables().iter().any(|v| v == &tvar) {
                return Err(SessionError::runtime(
                    198,
                    "treatment variable may not appear in matching variables",
                ));
            }

            // Black-box Stata 19.5: `biasadj(i.t)` and `biasadj(c.y#c.x)` are allowed.
            let reject_outcome_and_treatment = |option: &str, list: &ParsedTermList| {
                let is_taken = |term: &InteractionTerm| match term.atoms.as_slice() {
                    [FactorAtom::Continuous { var, omitted, .. }] => {
                        !omitted && (*var == ovar || *var == tvar)
                    }
                    _ => false,
                };
                if list.terms.iter().any(is_taken) {
                    return Err(SessionError::syntax(format!(
                        "{option}() may not contain the outcome or treatment variable"
                    )));
                }
                Ok(())
            };

            let parsed_ba = if let Some(ref ba_raw) = opts.biasadj {
                let exp = expand_plain_wildcards(session.dataset(), ba_raw)?;
                let p = parse_factor_varlist(&exp)?;
                reject_outcome_and_treatment("biasadj", &p)?;
                if p.terms.is_empty() {
                    return Err(SessionError::runtime(198, "biasadj() requires a varlist"));
                }
                reject_ts_in_parsed(&p)?;
                Some(p)
            } else {
                None
            };

            let parsed_em = if let Some(ref em_raw) = opts.ematch {
                let exp = expand_plain_wildcards(session.dataset(), em_raw)?;
                let p = parse_factor_varlist(&exp)?;
                reject_outcome_and_treatment("ematch", &p)?;
                if p.terms.is_empty() {
                    return Err(SessionError::runtime(198, "ematch() requires a varlist"));
                }
                reject_ts_in_parsed(&p)?;
                Some(p)
            } else {
                None
            };

            let mut ts_terms = vec![ovar.clone(), tvar.clone()];
            ts_terms.extend(parsed_om.referenced_variables());
            if let Some(ref p) = parsed_ba {
                ts_terms.extend(p.referenced_variables());
            }
            if let Some(ref p) = parsed_em {
                ts_terms.extend(p.referenced_variables());
            }
            materialize_ts_columns(session, &ts_terms)?;

            let mut required_numeric_vars = vec![ovar.clone(), tvar.clone()];
            required_numeric_vars.extend(parsed_om.referenced_variables());
            if let Some(ref p) = parsed_ba {
                required_numeric_vars.extend(p.referenced_variables());
            }
            if let Some(ref p) = parsed_em {
                required_numeric_vars.extend(p.referenced_variables());
            }

            let sample = build_estimation_sample(
                session,
                &SampleRoleSpec {
                    if_expr: if_expr.clone(),
                    in_range: in_range.clone(),
                    required_numeric_vars,
                    required_any_type_vars: Vec::new(),
                    weight: weight.clone(),
                },
            )?;
            let n = sample.n_kept();
            if n == 0 {
                return Err(SessionError::runtime(2000, "no observations"));
            }
            if n < 4 {
                return Err(SessionError::runtime(2001, "insufficient observations"));
            }

            let y = extract_numeric_vec(session.dataset(), &ovar, sample.kept_rows())?;
            let t_vals = extract_numeric_vec(session.dataset(), &tvar, sample.kept_rows())?;
            let w: Vec<f64> = sample
                .weights()
                .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
            let unique_lvls = validate_binary_treatment_levels(&t_vals)?;
            if opts.tlevel.is_some() && opts.estimand == Estimand::Ate {
                return Err(SessionError::runtime(
                    184,
                    "options ate and tlevel() may not be combined",
                ));
            }
            let control_num = match opts.control.as_deref() {
                Some(raw) => Some(resolve_treatment_level_spec(
                    session, &tvar, raw, "control", 459,
                )?),
                None => None,
            };
            let tlevel_num = match opts.tlevel.as_deref() {
                Some(raw) => Some(resolve_treatment_level_spec(
                    session, &tvar, raw, "tlevel", 459,
                )?),
                None => None,
            };
            let (ctrl_lvl, trt_lvl, t_bin) = resolve_binary_treatment_from_levels(
                unique_lvls,
                &t_vals,
                opts.estimand,
                control_num,
                tlevel_num,
            )?;
            if ovar == tvar {
                return Err(SessionError::runtime(
                    198,
                    "outcome variable and treatment variable may not be the same",
                ));
            }

            let n_ctrl: f64 = (0..n).filter(|&i| t_bin[i] == 0).map(|i| w[i]).sum();
            let n_trt: f64 = (0..n).filter(|&i| t_bin[i] == 1).map(|i| w[i]).sum();
            let n_eff = n_ctrl + n_trt;
            let min_arm = n_ctrl.min(n_trt);
            let nn_req = opts.nneighbor as f64;
            if nn_req > min_arm {
                return Err(SessionError::runtime(
                    198,
                    "nneighbor() exceeds number of observations in a treatment arm",
                ));
            }
            if let TeffectsVce::Robust {
                vnn,
                explicit_nn: true,
            } = opts.vce
                && (vnn as f64) > min_arm
            {
                return Err(SessionError::runtime(
                    198,
                    "vce(robust, nn()) exceeds number of observations in a treatment arm",
                ));
            }

            // Expand matching design matrix and omit collinear / constant columns across ALL metrics.
            let mut om_expanded =
                expand_design_matrix(session.dataset(), &sample, &parsed_om, "", false)?;
            let all_rows: Vec<usize> = (0..n).collect();
            let active_cols = screen_collinear(&mut om_expanded, &all_rows, &w, true);
            let k_full = om_expanded.spec.columns.len();
            let p_act = active_cols.len();
            if p_act == 0 && !only_exact {
                return Err(SessionError::runtime(
                    122,
                    "no active matching variables after omitting collinear/constant levels",
                ));
            }
            let mut x_rows = vec![vec![0.0; p_act]; n];
            let mut x_flat = vec![0.0; n * p_act];
            for (out_c, &src_c) in active_cols.iter().enumerate() {
                let col = &om_expanded.full_columns[src_c];
                for i in 0..n {
                    let v = col[i];
                    x_rows[i][out_c] = v;
                    x_flat[i * p_act + out_c] = v;
                }
            }

            let s_mat =
                build_nn_metric_matrix(session, &opts.metric, &x_rows, &w, k_full, &active_cols)?;
            let is_diag = matches!(opts.metric, NnMetric::Euclidean | NnMetric::Ivariance);
            let all_unit_w = w.iter().all(|&wi| wi == 1.0);

            // Exact matching values (if `ematch()` specified; compared within `dtolerance`).
            let em_rows: Option<Vec<Vec<f64>>> = if let Some(ref pem) = parsed_em {
                let em_exp = expand_design_matrix(session.dataset(), &sample, pem, "", false)?;
                let (rows, _) = extract_active_rows(&em_exp);
                Some(rows)
            } else {
                None
            };

            // Opposite-arm matching: under ATET + vce(iid), Stata only matches treated units
            // (so controls do not trigger caliper/osample violations, leave generate() missing,
            // and do not affect k_nnmin/k_nnmax); under ATE or vce(robust), all units are matched.
            let match_controls =
                opts.estimand == Estimand::Ate || !matches!(opts.vce, TeffectsVce::Iid);
            let arm_idx: [Vec<usize>; 2] = [
                (0..n).filter(|&i| t_bin[i] == 0).collect(),
                (0..n).filter(|&i| t_bin[i] == 1).collect(),
            ];
            let mut matches_w: Vec<Rc<[(usize, f64)]>> = vec![Rc::default(); n];
            let mut violated = vec![false; n];
            let mut any_violated = false;
            let mut cands: Vec<(f64, usize, f64)> = Vec::new();
            let (exact, dtol) = (em_rows.as_deref(), opts.dtolerance);
            let mut search = NnSearch::new(&x_flat, &w, &s_mat, is_diag, exact, dtol, &arm_idx);
            let twins = search.twins();

            for i in 0..n {
                if !match_controls && t_bin[i] == 0 {
                    continue;
                }
                if (i & 63) == 0 && session.cancel_token().is_cancelled() {
                    return Err(SessionError::interrupted());
                }
                if twins[i] < i {
                    violated[i] = violated[twins[i]];
                    matches_w[i] = Rc::clone(&matches_w[twins[i]]);
                    continue;
                }
                search.candidates(i, usize::from(1 - t_bin[i]), nn_req, None, &mut cands);
                match select_from_cands_d2(&mut cands, nn_req, opts.dtolerance, all_unit_w) {
                    Some((sel, d_cut, _)) => {
                        if let Some(cal) = opts.caliper
                            && d_cut > cal
                        {
                            violated[i] = true;
                            any_violated = true;
                        } else {
                            matches_w[i] = sel.into();
                        }
                    }
                    None => {
                        violated[i] = true;
                        any_violated = true;
                    }
                }
            }

            // Stage 1: Main opposite-arm matching (`nn()`). If any observation violates,
            // Stata flags ONLY Stage-1 violators in `osample()` and aborts with `r(459)`.
            if any_violated {
                return Ok(NnComputeOutput {
                    result: empty_teffects_placeholder(),
                    sample,
                    matches: Vec::new(),
                    violated: Some(violated),
                    dsig_base_vars: Vec::new(),
                });
            }

            // Stage 2: Under `vce(robust, nn(v))`, check same-arm neighbor sufficiency (including
            // `ematch()` and `caliper()`, with Stata's `w[i] > 1` clamp `needed_other = vnn - 1`)
            // across ALL observations (both arms, for both ATE and ATET).
            if let TeffectsVce::Robust { vnn, .. } = opts.vce {
                let vnn_req = vnn as f64;
                let mut s2_violated = vec![false; n];
                let mut any_s2 = false;
                for i in 0..n {
                    if (i & 63) == 0 && session.cancel_token().is_cancelled() {
                        return Err(SessionError::interrupted());
                    }
                    let needed_other = if w[i] > 1.0 { vnn_req - 1.0 } else { vnn_req };
                    let avail = if w[i] > 1.0 { w[i] - 1.0 } else { 0.0 };
                    if avail >= needed_other - 1e-12 {
                        continue;
                    }
                    if opts.caliper.is_none() && em_rows.is_none() {
                        let arm_w = if t_bin[i] == 1 { n_trt } else { n_ctrl };
                        if arm_w - 1.0 < needed_other - 1e-12 {
                            s2_violated[i] = true;
                            any_s2 = true;
                        }
                        continue;
                    }
                    let same_arm = usize::from(t_bin[i]);
                    search.candidates(i, same_arm, needed_other, opts.caliper, &mut cands);
                    let avail: f64 = cands.iter().map(|c| c.2).sum();
                    if avail < needed_other - 1e-12 {
                        s2_violated[i] = true;
                        any_s2 = true;
                    }
                }
                if any_s2 {
                    return Ok(NnComputeOutput {
                        result: empty_teffects_placeholder(),
                        sample,
                        matches: Vec::new(),
                        violated: Some(s2_violated),
                        dsig_base_vars: Vec::new(),
                    });
                }
            }

            // Accumulate k_nnmin/k_nnmax over all matched units, and K[j], K_sq[j] over estimand units.
            let mut k_cnt = vec![0.0; n];
            let mut k_sq = vec![0.0; n];
            let mut k_nnmin = f64::INFINITY;
            let mut k_nnmax = 0.0f64;
            for i in 0..n {
                if matches_w[i].is_empty() {
                    continue;
                }
                let tot_wj: f64 = matches_w[i].iter().map(|&(_, wj)| wj).sum();
                k_nnmin = k_nnmin.min(tot_wj);
                k_nnmax = k_nnmax.max(tot_wj);
                if opts.estimand == Estimand::Atet && t_bin[i] == 0 {
                    continue;
                }
                let wi = w[i];
                for &(j, _) in matches_w[i].iter() {
                    k_cnt[j] += wi / tot_wj;
                    k_sq[j] += wi / (tot_wj * tot_wj);
                }
            }

            // Optional bias adjustment (weighted OLS of y on [1, Z_ba] with weights w[j] * K[j]).
            // P2-C: Screen arm-level collinearity/constancy across BOTH arms (even under ATET) so
            // any variable constant or collinear in either arm is marked `o.` and omitted from both.
            let (ba_rows, ba_betas, ba_meta) = if let Some(ref pba) = parsed_ba {
                let mut ba_exp = expand_design_matrix(session.dataset(), &sample, pba, "", true)?;
                let _ = screen_collinear(&mut ba_exp, &arm_idx[0], &w, false);
                let _ = screen_collinear(&mut ba_exp, &arm_idx[1], &w, false);
                let (z_ba, ba_act) = extract_active_rows(&ba_exp);
                let has_cons_last = ba_act
                    .last()
                    .is_some_and(|&c| ba_exp.spec.columns[c].stripe.1 == "_cons");
                let mut betas: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
                for arm in 0..2usize {
                    if opts.estimand == Estimand::Atet && arm == 1 {
                        continue;
                    }
                    let arm_z: Vec<Vec<f64>> =
                        arm_idx[arm].iter().map(|&j| z_ba[j].clone()).collect();
                    let arm_y: Vec<f64> = arm_idx[arm].iter().map(|&j| y[j]).collect();
                    let arm_w: Vec<f64> = arm_idx[arm].iter().map(|&j| w[j] * k_cnt[j]).collect();
                    betas[arm] = weighted_ols_ordered(&arm_z, &arm_y, &arm_w, has_cons_last);
                }
                let ba_non_cons_stripes: Vec<String> = ba_exp
                    .spec
                    .columns
                    .iter()
                    .filter(|c| c.stripe.1 != "_cons")
                    .map(|c| c.stripe.1.clone())
                    .collect();
                (Some(z_ba), betas, Some((ba_non_cons_stripes, ba_act)))
            } else {
                (None, [Vec::new(), Vec::new()], None)
            };

            // Individual treatment effects `tau_i` and point estimate `tau`.
            let mut tau_i = vec![0.0; n];
            for i in 0..n {
                if matches_w[i].is_empty() {
                    continue;
                }
                let opp = usize::from(1 - t_bin[i]);
                let tot_wj: f64 = matches_w[i].iter().map(|&(_, wj)| wj).sum();
                let mut y_imp = 0.0;
                for &(j, wj) in matches_w[i].iter() {
                    let mut adj = y[j];
                    if let Some(ref z_ba) = ba_rows
                        && !ba_betas[opp].is_empty()
                    {
                        let beta = &ba_betas[opp];
                        let zi = &z_ba[i];
                        let zj = &z_ba[j];
                        for c in 0..beta.len() {
                            adj += (zi[c] - zj[c]) * beta[c];
                        }
                    }
                    y_imp += (wj / tot_wj) * adj;
                }
                tau_i[i] = if t_bin[i] == 1 {
                    y[i] - y_imp
                } else {
                    y_imp - y[i]
                };
            }

            let tau = match opts.estimand {
                Estimand::Ate => (0..n).map(|i| w[i] * tau_i[i]).sum::<f64>() / n_eff,
                Estimand::Atet => {
                    (0..n)
                        .filter(|&i| t_bin[i] == 1)
                        .map(|i| w[i] * tau_i[i])
                        .sum::<f64>()
                        / n_trt
                }
            };

            // Variance estimation.
            let var_tau = match opts.vce {
                TeffectsVce::Iid => {
                    // Black-box verified Stata 19.5: `s2` averages pairwise squared residuals
                    // `(s_i * (y_i - y_j_adj) - tau)^2` across each unit's matched neighbors.
                    let mut ss_pair = 0.0;
                    for i in 0..n {
                        if opts.estimand == Estimand::Atet && t_bin[i] == 0 {
                            continue;
                        }
                        if matches_w[i].is_empty() {
                            continue;
                        }
                        let opp = usize::from(1 - t_bin[i]);
                        let s_sign = if t_bin[i] == 1 { 1.0 } else { -1.0 };
                        let tot_wj: f64 = matches_w[i].iter().map(|&(_, wj)| wj).sum();
                        let mut acc = 0.0;
                        for &(j, wj) in matches_w[i].iter() {
                            let mut y_adj = y[j];
                            if let Some(ref z_ba) = ba_rows
                                && !ba_betas[opp].is_empty()
                            {
                                let beta = &ba_betas[opp];
                                let zi = &z_ba[i];
                                let zj = &z_ba[j];
                                for c in 0..beta.len() {
                                    y_adj += (zi[c] - zj[c]) * beta[c];
                                }
                            }
                            let d_ij = s_sign * (y[i] - y_adj);
                            acc += (wj / tot_wj) * (d_ij - tau).powi(2);
                        }
                        ss_pair += w[i] * acc;
                    }
                    match opts.estimand {
                        Estimand::Ate => {
                            let ss_tau: f64 = (0..n).map(|i| w[i] * (tau_i[i] - tau).powi(2)).sum();
                            let s2 = ss_pair / (2.0 * n_eff);
                            let k_sum: f64 = (0..n)
                                .map(|i| w[i] * (k_cnt[i] * k_cnt[i] + 2.0 * k_cnt[i] - k_sq[i]))
                                .sum();
                            (ss_tau + s2 * k_sum) / (n_eff * n_eff)
                        }
                        Estimand::Atet => {
                            let ss_tau: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 1)
                                .map(|i| w[i] * (tau_i[i] - tau).powi(2))
                                .sum();
                            let s2 = ss_pair / (2.0 * n_trt);
                            let k_sum: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 0)
                                .map(|i| w[i] * (k_cnt[i] * k_cnt[i] - k_sq[i]))
                                .sum();
                            (ss_tau + s2 * k_sum) / (n_trt * n_trt)
                        }
                    }
                }
                TeffectsVce::Robust { vnn, .. } => {
                    let vnn_req = vnn as f64;
                    let mut sig2 = vec![0.0; n];
                    for i in 0..n {
                        if (i & 63) == 0 && session.cancel_token().is_cancelled() {
                            return Err(SessionError::interrupted());
                        }
                        // Under ATET, `sig2[i]` is only used for matched controls (`t_bin[i]==0 && k_cnt[i]>0`).
                        // Stage 2 already verified same-arm availability (including `ematch()` & `caliper()`).
                        if opts.estimand == Estimand::Atet && (t_bin[i] == 1 || k_cnt[i] == 0.0) {
                            continue;
                        }
                        let same_arm = usize::from(t_bin[i]);
                        search.candidates(i, same_arm, vnn_req, opts.caliper, &mut cands);
                        let Some((sel, _, tot)) = select_from_cands_same_arm_d2(
                            &mut cands,
                            vnn_req,
                            opts.dtolerance,
                            all_unit_w,
                            w[i],
                        ) else {
                            return Err(SessionError::runtime(
                                459,
                                "not enough same-arm neighbors to compute AI robust variance",
                            ));
                        };
                        let mu = (y[i] + sel.iter().map(|&(j, wj)| wj * y[j]).sum::<f64>())
                            / (tot + 1.0);
                        let ss = (y[i] - mu).powi(2)
                            + sel
                                .iter()
                                .map(|&(j, wj)| wj * (y[j] - mu).powi(2))
                                .sum::<f64>();
                        sig2[i] = ss / tot;
                    }
                    match opts.estimand {
                        Estimand::Ate => {
                            let sum_v: f64 = (0..n)
                                .map(|i| {
                                    w[i] * ((tau_i[i] - tau).powi(2)
                                        + (k_cnt[i] * k_cnt[i] + 2.0 * k_cnt[i] - k_sq[i])
                                            * sig2[i])
                                })
                                .sum();
                            sum_v / (n_eff * n_eff)
                        }
                        Estimand::Atet => {
                            let v_t1: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 1)
                                .map(|i| w[i] * (tau_i[i] - tau).powi(2))
                                .sum();
                            let v_k0: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 0)
                                .map(|i| w[i] * (k_cnt[i] * k_cnt[i] - k_sq[i]) * sig2[i])
                                .sum();
                            (v_t1 + v_k0) / (n_trt * n_trt)
                        }
                    }
                }
            };

            // Assemble EstimationResult (`e()` scalars, macros, and extra matrices).
            let ctrl_s = fmt_value(ctrl_lvl);
            let trt_s = fmt_value(trt_lvl);
            let stripe = (
                opts.estimand.as_eq().to_string(),
                format!("r{trt_s}vs{ctrl_s}.{tvar}"),
            );
            let mut scalars = BTreeMap::new();
            put(&mut scalars, "N", n_eff);
            put(&mut scalars, &format!("n{ctrl_s}"), n_ctrl);
            put(&mut scalars, &format!("n{trt_s}"), n_trt);
            put(&mut scalars, "treated", trt_lvl);
            put(&mut scalars, "control", ctrl_lvl);
            put(&mut scalars, "Nobs", session.dataset().n_obs() as f64);
            put(&mut scalars, "k_nneighbor", opts.nneighbor as f64);
            put(&mut scalars, "k_nnmin", k_nnmin);
            put(&mut scalars, "k_nnmax", k_nnmax);
            put(
                &mut scalars,
                "k_robust",
                match opts.vce {
                    TeffectsVce::Robust { vnn, .. } => vnn as f64,
                    TeffectsVce::Iid => 0.0,
                },
            );
            put(&mut scalars, "k_levels", 2.0);
            put(&mut scalars, "dtolerance", opts.dtolerance);

            let mut extra_matrices = BTreeMap::new();
            let om_col_stripes: Vec<(String, String)> = om_expanded
                .spec
                .columns
                .iter()
                .map(|c| (String::new(), c.stripe.1.clone()))
                .collect();
            let cell = |v: f64| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            };
            // `e(mstats)`: 1 x k_full (`mean`) or 2 x k_full (`mean`, `stddev`) for ivariance.
            let mut mean_full = vec![0.0; k_full];
            let mut sd_full = vec![0.0; k_full];
            for (pos, &src_c) in active_cols.iter().enumerate() {
                let col_vals: Vec<f64> = (0..n).map(|i| x_rows[i][pos]).collect();
                let (mu, var) = weighted_mean_var_n1(&col_vals, &w);
                mean_full[src_c] = mu;
                sd_full[src_c] = if var.is_finite() && var >= 0.0 {
                    var.sqrt()
                } else {
                    0.0
                };
            }
            let mstats_mat = if matches!(opts.metric, NnMetric::Ivariance) {
                let mut vals = Vec::with_capacity(2 * k_full);
                vals.extend(mean_full.iter().map(|&v| cell(v)));
                vals.extend(sd_full.iter().map(|&v| cell(v)));
                StataMatrix::new(
                    2,
                    k_full,
                    vec![
                        (String::new(), "mean".to_string()),
                        (String::new(), "stddev".to_string()),
                    ],
                    om_col_stripes.clone(),
                    vals,
                )
            } else {
                StataMatrix::new(
                    1,
                    k_full,
                    vec![(String::new(), "mean".to_string())],
                    om_col_stripes.clone(),
                    mean_full.iter().map(|&v| cell(v)).collect(),
                )
            };
            if !only_exact {
                extra_matrices.insert("mstats".to_string(), mstats_mat);
            }

            // `e(mscale)`: k_full x k_full symmetric PSD square root for `mahalanobis` & `matrix`.
            if !only_exact && matches!(opts.metric, NnMetric::Mahalanobis | NnMetric::Matrix(_)) {
                let sq_act = sym_psd_sqrt(&s_mat, p_act);
                let mut full_sq = vec![0.0; k_full * k_full];
                for (ai, &ri) in active_cols.iter().enumerate() {
                    for (bi, &cj) in active_cols.iter().enumerate() {
                        full_sq[ri * k_full + cj] = sq_act[ai * p_act + bi];
                    }
                }
                let mscale_mat = StataMatrix::new(
                    k_full,
                    k_full,
                    om_col_stripes.clone(),
                    om_col_stripes,
                    full_sq.iter().map(|&v| cell(v)).collect(),
                );
                extra_matrices.insert("mscale".to_string(), mscale_mat);
            }

            // `e(bias_adj)`: 2 x p_ba (ATE) or 1 x p_ba (ATET), excluding `_cons`.
            if let Some((ref ba_stripes, ref ba_act)) = ba_meta {
                let p_ba = ba_stripes.len();
                let ba_col_stripes: Vec<(String, String)> = ba_stripes
                    .iter()
                    .map(|s| (String::new(), s.clone()))
                    .collect();
                let row_vals = |arm: usize| -> Vec<MatrixCell> {
                    let mut out = vec![0.0; p_ba];
                    for (pos, &src_c) in ba_act.iter().enumerate() {
                        if src_c < p_ba && pos < ba_betas[arm].len() {
                            out[src_c] = ba_betas[arm][pos];
                        }
                    }
                    out.into_iter().map(cell).collect()
                };
                let ba_mat = if opts.estimand == Estimand::Atet {
                    StataMatrix::new(
                        1,
                        p_ba,
                        vec![(String::new(), "control".to_string())],
                        ba_col_stripes,
                        row_vals(0),
                    )
                } else {
                    let mut vals = row_vals(0);
                    vals.extend(row_vals(1));
                    StataMatrix::new(
                        2,
                        p_ba,
                        vec![
                            (String::new(), "control".to_string()),
                            (String::new(), "treated".to_string()),
                        ],
                        ba_col_stripes,
                        vals,
                    )
                };
                extra_matrices.insert("bias_adj".to_string(), ba_mat);
            }

            let mut macros = BTreeMap::new();
            let tlevels_str = if ctrl_lvl < trt_lvl {
                format!("{ctrl_s} {trt_s}")
            } else {
                format!("{trt_s} {ctrl_s}")
            };
            let om_base_vars = unique_base_vars(&parsed_om);
            let mvar_list = om_base_vars.join(" ");
            let fvd_list = om_expanded
                .spec
                .columns
                .iter()
                .map(|c| c.stripe.1.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let metric_s = opts.metric.stata_macro();
            let cmdline = format!("teffects {}", full_rest.trim());
            put_macros(
                &mut macros,
                &[
                    ("cmd", "teffects"),
                    ("subcmd", "nnmatch"),
                    ("stat", opts.estimand.as_stat()),
                    ("depvar", &ovar),
                    ("tvar", &tvar),
                    ("tlevels", &tlevels_str),
                    ("title", "Treatment-effects estimation"),
                    ("type", "population"),
                    ("predict", "teffects_p"),
                    ("estat_cmd", "teffects_estat"),
                    ("marginsnotok", "_ALL"),
                    ("properties", "b V"),
                    ("metric", &metric_s),
                    ("cmdline", &cmdline),
                ],
            );
            if !only_exact {
                put_macros(
                    &mut macros,
                    &[
                        ("mvarlist", &mvar_list),
                        ("dvarlist", &mvar_list),
                        ("fvdvarlist", &fvd_list),
                    ],
                );
            }
            if let TeffectsVce::Robust { .. } = opts.vce {
                put_macros(&mut macros, &[("vce", "robust"), ("vcetype", "AI robust")]);
            }
            if let Some((ref ba_stripes, _)) = ba_meta {
                let ba_fv = ba_stripes.join(" ");
                put_macros(
                    &mut macros,
                    &[("bavarlist", &ba_fv), ("fvbavarlist", &ba_fv)],
                );
            }
            if let Some(ref pem) = parsed_em {
                let em_exp = expand_design_matrix(session.dataset(), &sample, pem, "", false)?;
                let em_fv = em_exp
                    .spec
                    .columns
                    .iter()
                    .map(|c| c.stripe.1.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                put_macros(&mut macros, &[("emvarlist", &em_fv), ("fvematch", &em_fv)]);
            }
            put_weight_macros(&mut macros, weight.as_ref());

            let mut dsig_base_vars = vec![ovar.clone(), tvar.clone()];
            for v in om_base_vars {
                if !dsig_base_vars.contains(&v) {
                    dsig_base_vars.push(v);
                }
            }

            let result = EstimationResult {
                cmd: "teffects".to_string(),
                depvar: ovar,
                title: "Treatment-effects estimation".to_string(),
                stripes: vec![stripe],
                b: vec![tau],
                v: vec![var_tau.max(0.0)],
                scalars,
                macros,
                extra_matrices,
                esample: sample_esample_mask(&sample),
                design: empty_fitted_design(),
                absorbed_fe: Vec::new(),
                absorbed_constant_shift: 0.0,
                prediction_link: PredictionLink::Unsupported,
                use_t_dist: false,
                areg_sample_signature: None,
                ml_model: None,
                anova_state: None,
            };
            // For `generate()` alone: with many ties they are far larger than the data.
            let matches: Vec<Vec<usize>> = matches_w
                .iter()
                .filter(|_| opts.generate.is_some())
                .map(|v| v.iter().map(|&(j, _)| j).collect())
                .collect();
            Ok(NnComputeOutput {
                result,
                sample,
                matches,
                violated: None,
                dsig_base_vars,
            })
        },
    )?;

    // Post-computation variable creation (outside `with_ts_columns` so `c(changed)` is exact).
    if let Some(viol) = computed.violated {
        if let Some(ref os_name) = opts.osample {
            write_osample_var(session, os_name, &computed.sample, &viol)?;
        }
        return Err(SessionError::runtime(
            459,
            "overlap/caliper/ematch assumption violated; no matches found",
        ));
    }

    // Atomicity: validate ALL new variable names (`osample` and `generate`) BEFORE creating any.
    if let Some(ref os_name) = opts.osample {
        validate_new_var_free(session, os_name)?;
    }
    if let Some(ref stub) = opts.generate {
        validate_generate_vars_free(session, stub, &computed.matches)?;
    }

    let mut result = computed.result;
    if let Some(ref os_name) = opts.osample {
        let zeros = vec![false; computed.sample.n_kept()];
        write_osample_var(session, os_name, &computed.sample, &zeros)?;
    }
    let mut dsig_vars = computed.dsig_base_vars;
    if let Some(ref stub) = opts.generate {
        let gen_vars = write_generate_vars(session, stub, &computed.sample, &computed.matches)?;
        if !gen_vars.is_empty() {
            result
                .macros
                .insert("indexvar".to_string(), gen_vars.join(" "));
            for gv in gen_vars {
                if !dsig_vars.contains(&gv) {
                    dsig_vars.push(gv);
                }
            }
        }
    }
    let dsig = compute_teffects_datasignature(
        session,
        &dsig_vars,
        stored_fweight_expr(&result).as_deref(),
        computed.sample.kept_rows(),
        459,
    )?;
    result
        .macros
        .insert("datasignaturevars".to_string(), dsig_vars.join(" "));
    result.macros.insert("datasignature".to_string(), dsig);

    result.publish_with_display(session, opts.level, opts.display)?;
    post_teffects_r_table(session, &result, opts.level);
    Ok(())
}

// =============================================================================
// `teffects psmatch`
// =============================================================================

struct PsOptions {
    estimand: Estimand,
    nneighbor: usize,
    caliper: Option<f64>,
    pstolerance: f64,
    osample: Option<String>,
    generate: Option<String>,
    control: Option<String>,
    tlevel: Option<String>,
    vce: TeffectsVce,
    level: f64,
    display: DisplayOptions,
}

fn parse_psmatch_options(
    session: &StataSession,
    opts_raw: &str,
) -> Result<PsOptions, SessionError> {
    let default_level = confidence_level(session);
    let mut estimand: Option<Estimand> = None;
    let mut nneighbor: Option<usize> = None;
    let mut caliper: Option<f64> = None;
    let mut pstolerance: Option<f64> = None;
    let mut osample: Option<String> = None;
    let mut generate: Option<String> = None;
    let mut control: Option<String> = None;
    let mut tlevel: Option<String> = None;
    let mut vce: Option<TeffectsVce> = None;
    let mut level: Option<f64> = None;
    let mut saw_default_dup = false;
    let display = DisplayOptions::default();

    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        if lower == "ate" && opt.arg.is_none() {
            match estimand {
                Some(Estimand::Atet) => {
                    return Err(SessionError::runtime(
                        184,
                        "options ate and atet may not be combined",
                    ));
                }
                Some(Estimand::Ate) => {
                    return Err(SessionError::runtime(
                        198,
                        "option ate specified more than once",
                    ));
                }
                None => estimand = Some(Estimand::Ate),
            }
        } else if lower == "atet" && opt.arg.is_none() {
            match estimand {
                Some(Estimand::Ate) => {
                    return Err(SessionError::runtime(
                        184,
                        "options ate and atet may not be combined",
                    ));
                }
                Some(Estimand::Atet) => {
                    return Err(SessionError::runtime(
                        198,
                        "option atet specified more than once",
                    ));
                }
                None => estimand = Some(Estimand::Atet),
            }
        } else if abbrev(&lower, "pomeans", 3) {
            return Err(SessionError::runtime(
                198,
                "option pomeans not allowed with teffects psmatch",
            ));
        } else if abbrev(&lower, "nneighbor", 2) {
            if nneighbor.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option nneighbor() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            nneighbor = Some(if arg.is_empty() {
                1
            } else {
                parse_positive_int(Some(arg), "nneighbor", 1)?
            });
        } else if abbrev(&lower, "caliper", 3) {
            if caliper.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option caliper() specified more than once",
                ));
            }
            let v = parse_real_opt(opt.arg.as_deref(), "caliper")?;
            if v <= 0.0 {
                return Err(SessionError::runtime(
                    198,
                    "caliper() must be strictly positive",
                ));
            }
            caliper = Some(v);
        } else if abbrev(&lower, "pstolerance", 5) {
            if pstolerance.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option pstolerance() specified more than once",
                ));
            }
            let v = parse_real_opt(opt.arg.as_deref(), "pstolerance")?;
            if v < 0.0 {
                return Err(SessionError::runtime(
                    198,
                    "pstolerance() must be nonnegative",
                ));
            }
            pstolerance = Some(v);
        } else if abbrev(&lower, "osample", 2) {
            if osample.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option osample() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if !arg.is_empty() {
                validate_new_var_free(session, arg)?;
                osample = Some(arg.to_string());
            }
        } else if abbrev(&lower, "generate", 3) {
            if generate.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option generate() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if !arg.is_empty() {
                if !is_valid_stata_varname(arg) {
                    return Err(SessionError::runtime(198, format!("{arg} invalid name")));
                }
                generate = Some(arg.to_string());
            }
        } else if abbrev(&lower, "control", 3) {
            if control.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option control() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "control() requires a level"));
            }
            control = Some(arg.to_string());
        } else if abbrev(&lower, "tlevel", 3) {
            if tlevel.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option tlevel() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(198, "tlevel() requires a level"));
            }
            tlevel = Some(arg.to_string());
        } else if lower == "vce" {
            if vce.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option vce() specified more than once",
                ));
            }
            vce = Some(parse_teffects_vce(opt.arg.as_deref())?);
        } else if is_level_option(&opt.name) {
            apply_teffects_level_opt(
                &mut level,
                &mut saw_default_dup,
                opt.arg.as_deref(),
                default_level,
            )?;
        } else if is_ignorable_teffects_display_opt(&lower, opt.arg.is_some()) {
            // Accepted display option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    Ok(PsOptions {
        estimand: estimand.unwrap_or(Estimand::Ate),
        nneighbor: nneighbor.unwrap_or(1),
        caliper,
        pstolerance: pstolerance.unwrap_or(DEFAULT_PSTOLERANCE),
        osample,
        generate,
        control,
        tlevel,
        vce: vce.unwrap_or(TeffectsVce::Robust {
            vnn: 2,
            explicit_nn: false,
        }),
        level: level.unwrap_or(default_level),
        display,
    })
}

fn parse_ps_tmodel_opts(raw_opts: &str) -> Result<PsModelKind, SessionError> {
    let mut model: Option<PsModelKind> = None;
    for opt in split_option_tokens(raw_opts) {
        let lower = opt.name.to_ascii_lowercase();
        // Black-box verified Stata 19.5: `logit` and `probit` require full spelling,
        // `noconstant` min-abbrev 5 (`nocon`), `hetprobit()` fails closed with r(199).
        if lower == "logit" && opt.arg.is_none() {
            match model {
                Some(PsModelKind::Probit) => {
                    return Err(SessionError::runtime(
                        184,
                        "options logit and probit may not be combined",
                    ));
                }
                Some(PsModelKind::Logit) => {
                    return Err(SessionError::runtime(
                        198,
                        "option logit specified more than once",
                    ));
                }
                None => model = Some(PsModelKind::Logit),
            }
        } else if lower == "probit" && opt.arg.is_none() {
            match model {
                Some(PsModelKind::Logit) => {
                    return Err(SessionError::runtime(
                        184,
                        "options logit and probit may not be combined",
                    ));
                }
                Some(PsModelKind::Probit) => {
                    return Err(SessionError::runtime(
                        198,
                        "option probit specified more than once",
                    ));
                }
                None => model = Some(PsModelKind::Probit),
            }
        } else if abbrev(&lower, "hetprobit", 4) {
            return Err(SessionError::not_implemented(
                "teffects psmatch hetprobit() treatment model is not implemented",
            ));
        } else if abbrev(&lower, "noconstant", 5) && opt.arg.is_none() {
            // Black-box verified: Stata 19.5 accepts `noconstant` inside psmatch treatment spec.
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed in treatment model", opt.name),
            ));
        }
    }
    Ok(model.unwrap_or(PsModelKind::Logit))
}

fn exec_psmatch(
    session: &mut StataSession,
    after_sub: &str,
    opts_raw: &str,
    full_rest: &str,
) -> Result<(), SessionError> {
    let opts = parse_psmatch_options(session, opts_raw)?;
    let (clause1, clause2, tail) = parse_two_parens(after_sub)?;
    if clause1.contains(',') {
        return Err(SessionError::runtime(
            101,
            "options not allowed inside psmatch outcome specification",
        ));
    }
    let (t_body, t_opts_raw) = split_options(&clause2);
    let ps_kind = parse_ps_tmodel_opts(t_opts_raw)?;
    let (tvar_raw, tmvar_raw) = t_body
        .trim()
        .split_once(char::is_whitespace)
        .ok_or_else(|| SessionError::runtime(198, "psmatch treatment model requires covariates"))?;
    let tmvar_raw = tmvar_raw.trim();
    if tmvar_raw.is_empty() {
        return Err(SessionError::runtime(
            198,
            "psmatch treatment model requires at least one covariate",
        ));
    }
    let (weight, if_expr, in_range) = parse_tail_weights_if_in(&tail)?;

    let computed = with_ts_columns(
        session,
        true,
        |session| -> Result<NnComputeOutput, SessionError> {
            let ovar = resolve_sole_clause_var(session, &clause1, 101)?;
            let tvar = resolve_single_var(session, tvar_raw, 101)?;
            let tm_expanded_str = expand_plain_wildcards(session.dataset(), tmvar_raw)?;
            let parsed_tm = parse_factor_varlist(&tm_expanded_str)?;
            if parsed_tm.terms.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    "psmatch treatment model requires at least one covariate",
                ));
            }
            reject_ts_in_parsed(&parsed_tm)?;
            if parsed_tm.referenced_variables().iter().any(|v| v == &tvar) {
                return Err(SessionError::runtime(
                    198,
                    "treatment variable may not appear in treatment model covariates",
                ));
            }

            let mut ts_terms = vec![ovar.clone(), tvar.clone()];
            ts_terms.extend(parsed_tm.referenced_variables());
            materialize_ts_columns(session, &ts_terms)?;

            let mut required_numeric_vars = vec![ovar.clone(), tvar.clone()];
            required_numeric_vars.extend(parsed_tm.referenced_variables());
            let sample = build_estimation_sample(
                session,
                &SampleRoleSpec {
                    if_expr: if_expr.clone(),
                    in_range: in_range.clone(),
                    required_numeric_vars,
                    required_any_type_vars: Vec::new(),
                    weight: weight.clone(),
                },
            )?;
            let n = sample.n_kept();
            if n == 0 {
                return Err(SessionError::runtime(2000, "no observations"));
            }
            if n < 4 {
                return Err(SessionError::runtime(2001, "insufficient observations"));
            }

            let y = extract_numeric_vec(session.dataset(), &ovar, sample.kept_rows())?;
            let t_vals = extract_numeric_vec(session.dataset(), &tvar, sample.kept_rows())?;
            let w: Vec<f64> = sample
                .weights()
                .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
            let unique_lvls = validate_binary_treatment_levels(&t_vals)?;
            if opts.tlevel.is_some() && opts.estimand == Estimand::Ate {
                return Err(SessionError::runtime(
                    184,
                    "options ate and tlevel() may not be combined",
                ));
            }
            let control_num = match opts.control.as_deref() {
                Some(raw) => Some(resolve_treatment_level_spec(
                    session, &tvar, raw, "control", 459,
                )?),
                None => None,
            };
            let tlevel_num = match opts.tlevel.as_deref() {
                Some(raw) => Some(resolve_treatment_level_spec(
                    session, &tvar, raw, "tlevel", 459,
                )?),
                None => None,
            };
            let (ctrl_lvl, trt_lvl, t_bin) = resolve_binary_treatment_from_levels(
                unique_lvls,
                &t_vals,
                opts.estimand,
                control_num,
                tlevel_num,
            )?;
            if ovar == tvar {
                return Err(SessionError::runtime(
                    198,
                    "outcome variable and treatment variable may not be the same",
                ));
            }

            let n_ctrl: f64 = (0..n).filter(|&i| t_bin[i] == 0).map(|i| w[i]).sum();
            let n_trt: f64 = (0..n).filter(|&i| t_bin[i] == 1).map(|i| w[i]).sum();
            let n_eff = n_ctrl + n_trt;
            let min_arm = n_ctrl.min(n_trt);
            let nn_req = opts.nneighbor as f64;
            if nn_req > min_arm {
                return Err(SessionError::runtime(
                    198,
                    "nneighbor() exceeds number of observations in a treatment arm",
                ));
            }
            if let TeffectsVce::Robust {
                vnn,
                explicit_nn: true,
            } = opts.vce
                && (vnn as f64) > min_arm
            {
                return Err(SessionError::runtime(
                    198,
                    "vce(robust, nn()) exceeds number of observations in a treatment arm",
                ));
            }

            // Expand PS design matrix (with intercept) and screen collinearity.
            let mut tm_expanded =
                expand_design_matrix(session.dataset(), &sample, &parsed_tm, "", true)?;
            let all_rows: Vec<usize> = (0..n).collect();
            let active_cols = screen_collinear(&mut tm_expanded, &all_rows, &w, false);
            let k_full_tm = tm_expanded.spec.columns.len();
            let k = active_cols.len();
            let mut z_rows = vec![vec![0.0; k]; n];
            for (out_c, &src_c) in active_cols.iter().enumerate() {
                let col = &tm_expanded.full_columns[src_c];
                for i in 0..n {
                    z_rows[i][out_c] = col[i];
                }
            }

            // Check for complete (`r(2000)`) or partial (`r(459)`) perfect prediction before
            // Stage-1 MLE (matches Stata's logit/probit screening including factor base levels and
            // non-binary predictors without creating `osample()`).
            detect_ps_perfect_predictor(session, &sample, &tm_expanded, &t_bin)?;

            // Stage 1: logit or probit MLE.
            let fit = fit_propensity_model(&z_rows, k, &t_bin, &w, ps_kind, 100)?;
            // Complete continuous separation (all obs classified with probability ~ 1 and ll ~ 0).
            if fit.ll > -1e-5 && (0..n).all(|i| (f64::from(t_bin[i]) - fit.ps[i]).abs() < 1e-5) {
                return Err(SessionError::runtime(
                    2000,
                    "no observations; treatment completely separated",
                ));
            }

            // Stage 0: `pstolerance` overlap assumption (short-circuits before caliper stages).
            let mut violated = vec![false; n];
            let mut any_violated = false;
            let pstol = opts.pstolerance;
            for (i, viol) in violated.iter_mut().enumerate() {
                let p_i = fit.ps[i];
                let bad = match opts.estimand {
                    Estimand::Ate => p_i < pstol || p_i > 1.0 - pstol,
                    Estimand::Atet => p_i > 1.0 - pstol,
                };
                if bad {
                    *viol = true;
                    any_violated = true;
                }
            }
            if any_violated {
                return Ok(NnComputeOutput {
                    result: empty_teffects_placeholder(),
                    sample,
                    matches: Vec::new(),
                    violated: Some(violated),
                    dsig_base_vars: Vec::new(),
                });
            }

            // Stage 1: Main opposite-arm propensity-score matching (`nn()`).
            // Under ATET + vce(iid), controls are not matched; under ATE or vce(robust), all
            // observations in both arms are matched. Short-circuits before Stage 2 / Stage 3.
            let match_controls =
                opts.estimand == Estimand::Ate || !matches!(opts.vce, TeffectsVce::Iid);
            let sorted_arms = [
                SortedArm1D::new(&fit.ps, &t_bin, &w, 0),
                SortedArm1D::new(&fit.ps, &t_bin, &w, 1),
            ];
            let mut matches_w: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for i in 0..n {
                if !match_controls && t_bin[i] == 0 {
                    continue;
                }
                let opp = usize::from(1 - t_bin[i]);
                match sorted_arms[opp].query_with_ps(&fit.ps, fit.ps[i], nn_req, None) {
                    Some((sel, d_cut, _)) => {
                        if let Some(cal) = opts.caliper
                            && d_cut > cal
                        {
                            violated[i] = true;
                            any_violated = true;
                        } else {
                            matches_w[i] = sel;
                        }
                    }
                    None => {
                        violated[i] = true;
                        any_violated = true;
                    }
                }
            }
            if any_violated {
                return Ok(NnComputeOutput {
                    result: empty_teffects_placeholder(),
                    sample,
                    matches: Vec::new(),
                    violated: Some(violated),
                    dsig_base_vars: Vec::new(),
                });
            }

            // Stage 2 & Stage 3 under `vce(robust, nn(v))` (staged sequentially; first failing
            // stage populates `osample()` with ONLY that stage's violators and aborts `r(459)`):
            //   Stage 2: `vnn`-th nearest opposite-arm score distance, every observation.
            //   Stage 3: `vnn`-th nearest same-arm score distance, every observation (with Stata's
            //            `w[i] > 1` clamp `needed_other = vnn - 1`).
            if let TeffectsVce::Robust { vnn, .. } = opts.vce {
                let vnn_f = vnn as f64;
                if vnn_f > nn_req {
                    let mut s2_violated = vec![false; n];
                    let mut any_s2 = false;
                    for i in 0..n {
                        let opp = usize::from(1 - t_bin[i]);
                        let ok = if let Some(cal) = opts.caliper {
                            sorted_arms[opp].has_weight_within(fit.ps[i], cal, vnn_f, None)
                        } else {
                            let opp_arm_w = if t_bin[i] == 1 { n_ctrl } else { n_trt };
                            opp_arm_w >= vnn_f - 1e-12
                        };
                        if !ok {
                            s2_violated[i] = true;
                            any_s2 = true;
                        }
                    }
                    if any_s2 {
                        return Ok(NnComputeOutput {
                            result: empty_teffects_placeholder(),
                            sample,
                            matches: Vec::new(),
                            violated: Some(s2_violated),
                            dsig_base_vars: Vec::new(),
                        });
                    }
                }

                let mut s3_violated = vec![false; n];
                let mut any_s3 = false;
                for i in 0..n {
                    let same_arm = usize::from(t_bin[i]);
                    let needed_other = if w[i] > 1.0 { vnn_f - 1.0 } else { vnn_f };
                    let ok = if let Some(cal) = opts.caliper {
                        sorted_arms[same_arm].has_weight_within(
                            fit.ps[i],
                            cal,
                            needed_other,
                            Some((i, w[i])),
                        )
                    } else {
                        let arm_w = if t_bin[i] == 1 { n_trt } else { n_ctrl };
                        arm_w - 1.0 >= needed_other - 1e-12
                    };
                    if !ok {
                        s3_violated[i] = true;
                        any_s3 = true;
                    }
                }
                if any_s3 {
                    return Ok(NnComputeOutput {
                        result: empty_teffects_placeholder(),
                        sample,
                        matches: Vec::new(),
                        violated: Some(s3_violated),
                        dsig_base_vars: Vec::new(),
                    });
                }
            }

            // Match counts & point estimate.
            let mut k_cnt = vec![0.0; n];
            let mut k_sq = vec![0.0; n];
            let mut k_nnmin = f64::INFINITY;
            let mut k_nnmax = 0.0f64;
            let mut tau_i = vec![0.0; n];
            for i in 0..n {
                if matches_w[i].is_empty() {
                    continue;
                }
                let tot_wj: f64 = matches_w[i].iter().map(|&(_, wj)| wj).sum();
                k_nnmin = k_nnmin.min(tot_wj);
                k_nnmax = k_nnmax.max(tot_wj);
                let y_imp: f64 = matches_w[i]
                    .iter()
                    .map(|&(j, wj)| (wj / tot_wj) * y[j])
                    .sum();
                tau_i[i] = if t_bin[i] == 1 {
                    y[i] - y_imp
                } else {
                    y_imp - y[i]
                };
                if opts.estimand == Estimand::Ate || t_bin[i] == 1 {
                    let wi = w[i];
                    for &(j, _) in &matches_w[i] {
                        k_cnt[j] += wi / tot_wj;
                        k_sq[j] += wi / (tot_wj * tot_wj);
                    }
                }
            }
            let tau = match opts.estimand {
                Estimand::Ate => (0..n).map(|i| w[i] * tau_i[i]).sum::<f64>() / n_eff,
                Estimand::Atet => {
                    (0..n)
                        .filter(|&i| t_bin[i] == 1)
                        .map(|i| w[i] * tau_i[i])
                        .sum::<f64>()
                        / n_trt
                }
            };

            // Stage 3: Variance (Abadie-Imbens 2016 Theorems 1 & 2, or IID).
            let mut conserv_se = 0.0;
            let var_tau = match opts.vce {
                TeffectsVce::Iid => {
                    let mut ss_pair = 0.0;
                    for i in 0..n {
                        if opts.estimand == Estimand::Atet && t_bin[i] == 0 {
                            continue;
                        }
                        if matches_w[i].is_empty() {
                            continue;
                        }
                        let s_sign = if t_bin[i] == 1 { 1.0 } else { -1.0 };
                        let tot_wj: f64 = matches_w[i].iter().map(|&(_, wj)| wj).sum();
                        let acc: f64 = matches_w[i]
                            .iter()
                            .map(|&(j, wj)| (wj / tot_wj) * (s_sign * (y[i] - y[j]) - tau).powi(2))
                            .sum();
                        ss_pair += w[i] * acc;
                    }
                    match opts.estimand {
                        Estimand::Ate => {
                            let ss_tau: f64 = (0..n).map(|i| w[i] * (tau_i[i] - tau).powi(2)).sum();
                            let s2 = ss_pair / (2.0 * n_eff);
                            let k_sum: f64 = (0..n)
                                .map(|i| w[i] * (k_cnt[i] * k_cnt[i] + 2.0 * k_cnt[i] - k_sq[i]))
                                .sum();
                            (ss_tau + s2 * k_sum) / (n_eff * n_eff)
                        }
                        Estimand::Atet => {
                            let ss_tau: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 1)
                                .map(|i| w[i] * (tau_i[i] - tau).powi(2))
                                .sum();
                            let s2 = ss_pair / (2.0 * n_trt);
                            let k_sum: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 0)
                                .map(|i| w[i] * (k_cnt[i] * k_cnt[i] - k_sq[i]))
                                .sum();
                            (ss_tau + s2 * k_sum) / (n_trt * n_trt)
                        }
                    }
                }
                TeffectsVce::Robust { vnn, .. } => {
                    let vnn_f = vnn as f64;
                    let vnn_m1 = (vnn - 1) as f64;
                    // Stata requires at least `vnn` other same-arm weight for `w[i] == 1` units,
                    // and at least `vnn` total arm weight for `w[i] > 1` fweight units, else r(459).
                    for i in 0..n {
                        let arm_w = if t_bin[i] == 1 { n_trt } else { n_ctrl };
                        let needed = if w[i] > 1.0 { vnn_f } else { vnn_f + 1.0 };
                        if arm_w < needed - 1e-12 {
                            return Err(SessionError::runtime(
                                459,
                                "not enough same-arm neighbors for AI robust variance",
                            ));
                        }
                    }
                    let mut sig2 = vec![0.0; n];
                    let mut c_vec = vec![0.0; k];
                    let mut pts_buf: Vec<(f64, f64, &[f64])> = Vec::with_capacity(vnn + 4);

                    for i in 0..n {
                        if (i & 63) == 0 && session.cancel_token().is_cancelled() {
                            return Err(SessionError::interrupted());
                        }
                        let same_arm = usize::from(t_bin[i]);
                        let opp_arm = 1 - same_arm;
                        // Inclusive same-arm neighborhood: {i (wt 1)} U (vnn - 1) other same-arm units.
                        let Some((sel_inc, _, tot_inc)) = sorted_arms[same_arm].query_with_ps(
                            &fit.ps,
                            fit.ps[i],
                            vnn_m1,
                            Some((i, w[i])),
                        ) else {
                            return Err(SessionError::runtime(
                                459,
                                "not enough same-arm neighbors for AI robust variance",
                            ));
                        };
                        pts_buf.clear();
                        pts_buf.push((1.0, y[i], z_rows[i].as_slice()));
                        for &(j, wj) in &sel_inc {
                            pts_buf.push((wj, y[j], z_rows[j].as_slice()));
                        }
                        let Some((_, s2_i, cov_s)) = weighted_y_z_moments(&pts_buf, k) else {
                            return Err(SessionError::runtime(
                                459,
                                "insufficient neighborhood weight for AI robust variance",
                            ));
                        };
                        sig2[i] = s2_i;

                        // Opposite-arm neighborhood: vnn nearest opposite-arm units.
                        let Some((sel_opp, _, _)) =
                            sorted_arms[opp_arm].query_with_ps(&fit.ps, fit.ps[i], vnn_f, None)
                        else {
                            return Err(SessionError::runtime(
                                459,
                                "not enough opposite-arm neighbors for AI robust variance",
                            ));
                        };
                        pts_buf.clear();
                        for &(j, wj) in &sel_opp {
                            pts_buf.push((wj, y[j], z_rows[j].as_slice()));
                        }
                        let Some((mu_o, _, cov_o)) = weighted_y_z_moments(&pts_buf, k) else {
                            return Err(SessionError::runtime(
                                459,
                                "insufficient opposite-arm neighborhood for AI robust variance",
                            ));
                        };

                        let (cov1, cov0) = if t_bin[i] == 1 {
                            (&cov_s, &cov_o)
                        } else {
                            (&cov_o, &cov_s)
                        };
                        let p_i = fit.ps[i];
                        let wdp = w[i] * fit.dp[i];

                        match opts.estimand {
                            Estimand::Ate => {
                                let inv_p = 1.0 / p_i;
                                let inv_1mp = 1.0 / (1.0 - p_i);
                                for c in 0..k {
                                    c_vec[c] += wdp * (cov1[c] * inv_p + cov0[c] * inv_1mp);
                                }
                            }
                            Estimand::Atet => {
                                // LOO same-arm mean over vnn OTHER same-arm units (or clamped to
                                // all available `vnn - 1` other weight when `w[i] > 1`). When
                                // `caliper()` is active and `w[i] > 1` passed Stage 3 via the
                                // clamp, restrict the LOO set to candidates within `caliper()`.
                                let (mut sel_loo, mut tot_loo) = match sorted_arms[same_arm]
                                    .query_with_ps(&fit.ps, fit.ps[i], vnn_f, Some((i, w[i])))
                                {
                                    Some((s, _, t)) => (s, t),
                                    None if w[i] > 1.0 && tot_inc > 0.0 => (sel_inc, tot_inc),
                                    None => {
                                        return Err(SessionError::runtime(
                                            459,
                                            "not enough same-arm neighbors for ATET AI robust variance",
                                        ));
                                    }
                                };
                                if let Some(cal) = opts.caliper {
                                    sel_loo.retain(|&(j, _)| (fit.ps[i] - fit.ps[j]).abs() <= cal);
                                    tot_loo = sel_loo.iter().map(|&(_, wj)| wj).sum();
                                }
                                let mu_s_loo: f64 =
                                    sel_loo.iter().map(|&(j, wj)| wj * y[j]).sum::<f64>() / tot_loo;
                                let (mu1, mu0) = if t_bin[i] == 1 {
                                    (mu_s_loo, mu_o)
                                } else {
                                    (mu_o, mu_s_loo)
                                };
                                let dm = mu1 - mu0 - tau;
                                let odds = p_i / (1.0 - p_i);
                                for c in 0..k {
                                    c_vec[c] +=
                                        wdp * (z_rows[i][c] * dm + cov1[c] + odds * cov0[c]);
                                }
                            }
                        }
                    }

                    match opts.estimand {
                        Estimand::Ate => {
                            let v_naive: f64 = (0..n)
                                .map(|i| {
                                    w[i] * ((tau_i[i] - tau).powi(2)
                                        + (k_cnt[i] * k_cnt[i] + 2.0 * k_cnt[i] - k_sq[i])
                                            * sig2[i])
                                })
                                .sum::<f64>()
                                / (n_eff * n_eff);
                            let adj = quad_form_sym(&c_vec, &fit.i_inv) / (n_eff * n_eff);
                            let v_corr = v_naive - adj;
                            if v_naive > 0.0 && (!v_corr.is_finite() || v_corr <= 0.0) {
                                conserv_se = 1.0;
                                v_naive
                            } else {
                                v_corr.max(0.0)
                            }
                        }
                        Estimand::Atet => {
                            let v_t1: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 1)
                                .map(|i| w[i] * (tau_i[i] - tau).powi(2))
                                .sum();
                            let v_k0: f64 = (0..n)
                                .filter(|&i| t_bin[i] == 0)
                                .map(|i| w[i] * (k_cnt[i] * k_cnt[i] - k_sq[i]) * sig2[i])
                                .sum();
                            let v_naive = (v_t1 + v_k0) / (n_trt * n_trt);

                            // Abadie-Imbens (2016) Theorem 2 `D = sum w_i dp_i Z_i (tau_x[i] - tau)`,
                            // where `tau_x[i]` uses Euclidean nearest-neighbor matching on active non-intercept X.
                            let non_const_pos: Vec<usize> = active_cols
                                .iter()
                                .enumerate()
                                .filter_map(|(pos, &src_c)| {
                                    (tm_expanded.spec.columns[src_c].stripe.1 != "_cons")
                                        .then_some(pos)
                                })
                                .collect();
                            let p_euc = non_const_pos.len();
                            let mut x_euc_flat = vec![0.0; n * p_euc];
                            for i in 0..n {
                                for (c, &p) in non_const_pos.iter().enumerate() {
                                    x_euc_flat[i * p_euc + c] = z_rows[i][p];
                                }
                            }
                            let all_unit_w = w.iter().all(|&wi| wi == 1.0);
                            let arm_idx: [Vec<usize>; 2] = [
                                (0..n).filter(|&i| t_bin[i] == 0).collect(),
                                (0..n).filter(|&i| t_bin[i] == 1).collect(),
                            ];
                            let mut d_vec = vec![0.0; k];
                            let mut metric = vec![0.0; p_euc * p_euc];
                            for c in 0..p_euc {
                                metric[c * p_euc + c] = 1.0;
                            }
                            let dtol = DEFAULT_DTOLERANCE;
                            let mut search =
                                NnSearch::new(&x_euc_flat, &w, &metric, true, None, dtol, &arm_idx);
                            let mut cands: Vec<(f64, usize, f64)> = Vec::new();
                            for i in 0..n {
                                if (i & 63) == 0 && session.cancel_token().is_cancelled() {
                                    return Err(SessionError::interrupted());
                                }
                                let opp = usize::from(1 - t_bin[i]);
                                search.candidates(i, opp, nn_req, None, &mut cands);
                                let Some((sel, _, tot_wj)) =
                                    select_from_cands_d2(&mut cands, nn_req, dtol, all_unit_w)
                                else {
                                    return Err(SessionError::runtime(
                                        459,
                                        "not enough opposite-arm neighbors for ATET variance",
                                    ));
                                };
                                let ym: f64 = sel.iter().map(|&(j, wj)| (wj / tot_wj) * y[j]).sum();
                                let tx_i = if t_bin[i] == 1 { y[i] - ym } else { ym - y[i] };
                                let factor = w[i] * fit.dp[i] * (tx_i - tau);
                                for c in 0..k {
                                    d_vec[c] += factor * z_rows[i][c];
                                }
                            }
                            let q_d = quad_form_sym(&d_vec, &fit.i_inv) / (n_trt * n_trt);
                            let q_c = quad_form_sym(&c_vec, &fit.i_inv) / (n_trt * n_trt);
                            let v_corr = v_naive + q_d - q_c;
                            if v_naive > 0.0 && (!v_corr.is_finite() || v_corr <= 0.0) {
                                conserv_se = 1.0;
                                v_naive
                            } else {
                                v_corr.max(0.0)
                            }
                        }
                    }
                }
            };

            // Assemble EstimationResult (`e()` scalars, macros, and `e(bps)` / `e(Vps)`).
            let ctrl_s = fmt_value(ctrl_lvl);
            let trt_s = fmt_value(trt_lvl);
            let stripe = (
                opts.estimand.as_eq().to_string(),
                format!("r{trt_s}vs{ctrl_s}.{tvar}"),
            );
            let mut scalars = BTreeMap::new();
            put(&mut scalars, "N", n_eff);
            put(&mut scalars, &format!("n{ctrl_s}"), n_ctrl);
            put(&mut scalars, &format!("n{trt_s}"), n_trt);
            put(&mut scalars, "Nobs", session.dataset().n_obs() as f64);
            if let Some(cal) = opts.caliper {
                put(&mut scalars, "caliper", cal);
            } else {
                scalars.insert(
                    "caliper".to_string(),
                    StataScalar::Missing(StataMissing::Dot),
                );
            }
            put(&mut scalars, "treated", trt_lvl);
            put(&mut scalars, "control", ctrl_lvl);
            put(&mut scalars, "k_nneighbor", opts.nneighbor as f64);
            put(&mut scalars, "k_nnmin", k_nnmin);
            put(&mut scalars, "k_nnmax", k_nnmax);
            put(&mut scalars, "conserv_se", conserv_se);
            put(
                &mut scalars,
                "k_robust",
                match opts.vce {
                    TeffectsVce::Robust { vnn, .. } => vnn as f64,
                    TeffectsVce::Iid => 0.0,
                },
            );
            put(&mut scalars, "k_levels", 2.0);

            let mut extra_matrices = BTreeMap::new();
            let ps_col_stripes: Vec<(String, String)> = tm_expanded
                .spec
                .columns
                .iter()
                .map(|c| (tvar.clone(), c.stripe.1.clone()))
                .collect();
            let cell = |v: f64| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            };
            let mut bps_full = vec![0.0; k_full_tm];
            for (pos, &src_c) in active_cols.iter().enumerate() {
                bps_full[src_c] = fit.beta[pos];
            }
            extra_matrices.insert(
                "bps".to_string(),
                StataMatrix::new(
                    1,
                    k_full_tm,
                    vec![(String::new(), "y1".to_string())],
                    ps_col_stripes.clone(),
                    bps_full.iter().map(|&v| cell(v)).collect(),
                ),
            );
            let mut vps_full = vec![0.0; k_full_tm * k_full_tm];
            for (ai, &ri) in active_cols.iter().enumerate() {
                for (bi, &cj) in active_cols.iter().enumerate() {
                    vps_full[ri * k_full_tm + cj] = fit.i_inv[ai * k + bi];
                }
            }
            extra_matrices.insert(
                "Vps".to_string(),
                StataMatrix::new(
                    k_full_tm,
                    k_full_tm,
                    ps_col_stripes.clone(),
                    ps_col_stripes,
                    vps_full.iter().map(|&v| cell(v)).collect(),
                ),
            );

            let mut macros = BTreeMap::new();
            let tlevels_str = if ctrl_lvl < trt_lvl {
                format!("{ctrl_s} {trt_s}")
            } else {
                format!("{trt_s} {ctrl_s}")
            };
            let tm_base_vars = unique_base_vars(&parsed_tm);
            let tvar_list = tm_base_vars.join(" ");
            let fvt_list = tm_expanded
                .spec
                .columns
                .iter()
                .filter(|c| c.stripe.1 != "_cons")
                .map(|c| c.stripe.1.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let cmdline = format!("teffects {}", full_rest.trim());
            put_macros(
                &mut macros,
                &[
                    ("cmd", "teffects"),
                    ("subcmd", "psmatch"),
                    ("tmodel", ps_kind.as_str()),
                    ("stat", opts.estimand.as_stat()),
                    ("depvar", &ovar),
                    ("tvar", &tvar),
                    ("tlevels", &tlevels_str),
                    ("title", "Treatment-effects estimation"),
                    ("type", "population"),
                    ("predict", "teffects_p"),
                    ("estat_cmd", "teffects_estat"),
                    ("marginsnotok", "_ALL"),
                    ("properties", "b V"),
                    ("tvarlist", &tvar_list),
                    ("fvtvarlist", &fvt_list),
                    ("psvarlist", &tvar_list),
                    ("cmdline", &cmdline),
                ],
            );
            if let TeffectsVce::Robust { .. } = opts.vce {
                put_macros(&mut macros, &[("vce", "robust"), ("vcetype", "AI robust")]);
            }
            put_weight_macros(&mut macros, weight.as_ref());

            let mut dsig_base_vars = vec![ovar.clone(), tvar.clone()];
            for v in tm_base_vars {
                if !dsig_base_vars.contains(&v) {
                    dsig_base_vars.push(v);
                }
            }

            let result = EstimationResult {
                cmd: "teffects".to_string(),
                depvar: ovar,
                title: "Treatment-effects estimation".to_string(),
                stripes: vec![stripe],
                b: vec![tau],
                v: vec![var_tau.max(0.0)],
                scalars,
                macros,
                extra_matrices,
                esample: sample_esample_mask(&sample),
                design: empty_fitted_design(),
                absorbed_fe: Vec::new(),
                absorbed_constant_shift: 0.0,
                prediction_link: PredictionLink::Unsupported,
                use_t_dist: false,
                areg_sample_signature: None,
                ml_model: None,
                anova_state: None,
            };
            let matches: Vec<Vec<usize>> = matches_w
                .into_iter()
                .map(|v| v.into_iter().map(|(j, _)| j).collect())
                .collect();
            Ok(NnComputeOutput {
                result,
                sample,
                matches,
                violated: None,
                dsig_base_vars,
            })
        },
    )?;

    if let Some(viol) = computed.violated {
        if let Some(ref os_name) = opts.osample {
            write_osample_var(session, os_name, &computed.sample, &viol)?;
        }
        return Err(SessionError::runtime(
            459,
            "overlap/caliper assumption violated",
        ));
    }

    // Atomicity: validate ALL new variable names (`osample` and `generate`) BEFORE creating any.
    if let Some(ref os_name) = opts.osample {
        validate_new_var_free(session, os_name)?;
    }
    if let Some(ref stub) = opts.generate {
        validate_generate_vars_free(session, stub, &computed.matches)?;
    }

    let mut result = computed.result;
    if let Some(ref os_name) = opts.osample {
        let zeros = vec![false; computed.sample.n_kept()];
        write_osample_var(session, os_name, &computed.sample, &zeros)?;
    }
    let mut dsig_vars = computed.dsig_base_vars;
    if let Some(ref stub) = opts.generate {
        let gen_vars = write_generate_vars(session, stub, &computed.sample, &computed.matches)?;
        if !gen_vars.is_empty() {
            result
                .macros
                .insert("indexvar".to_string(), gen_vars.join(" "));
            for gv in gen_vars {
                if !dsig_vars.contains(&gv) {
                    dsig_vars.push(gv);
                }
            }
        }
    }
    let dsig = compute_teffects_datasignature(
        session,
        &dsig_vars,
        stored_fweight_expr(&result).as_deref(),
        computed.sample.kept_rows(),
        459,
    )?;
    result
        .macros
        .insert("datasignaturevars".to_string(), dsig_vars.join(" "));
    result.macros.insert("datasignature".to_string(), dsig);

    result.publish_with_display(session, opts.level, opts.display)?;
    post_teffects_r_table(session, &result, opts.level);
    Ok(())
}

fn empty_teffects_placeholder() -> EstimationResult {
    EstimationResult {
        cmd: "teffects".to_string(),
        depvar: String::new(),
        title: String::new(),
        stripes: Vec::new(),
        b: Vec::new(),
        v: Vec::new(),
        scalars: BTreeMap::new(),
        macros: BTreeMap::new(),
        extra_matrices: BTreeMap::new(),
        esample: Vec::new(),
        design: empty_fitted_design(),
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Unsupported,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    }
}

// =============================================================================
// `predict` after `teffects nnmatch | psmatch`
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TeffectsPredictStat {
    Te,
    Po,
    Ps,
    Distance,
}

fn parse_predict_newvars(
    session: &StataSession,
    head: &str,
    expected_stub_count: usize,
    zero_based: bool,
    broadcast_leading_type: bool,
) -> Result<Vec<(String, StataStorageType)>, SessionError> {
    let default_ty = session.default_numeric_type();
    let trimmed = head.trim();
    if trimmed.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }

    // Handle parenthesized typed varlist: `[type] (v1 v2 ...)`
    if let Some(open) = trimmed.find('(') {
        let before = trimmed[..open].trim();
        let after_open = &trimmed[open + 1..];
        let Some(close) = after_open.rfind(')') else {
            return Err(SessionError::runtime(198, "unbalanced parentheses"));
        };
        if !after_open[close + 1..].trim().is_empty() {
            return Err(SessionError::runtime(
                198,
                format!("unexpected token `{}`", after_open[close + 1..].trim()),
            ));
        }
        let storage = if before.is_empty() {
            default_ty
        } else if let Some(st) = StataStorageType::parse(before) {
            if !st.is_numeric() {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
            st
        } else {
            return Err(SessionError::runtime(198, format!("{before} invalid")));
        };
        let inner = after_open[..close].trim();
        let words: Vec<&str> = inner.split_whitespace().collect();
        if words.is_empty() {
            return Err(SessionError::runtime(100, "varlist required"));
        }
        let mut out = Vec::with_capacity(words.len());
        for w in words {
            validate_new_var_free(session, w)?;
            out.push((w.to_string(), storage));
        }
        return Ok(out);
    }

    let words: Vec<&str> = trimmed.split_whitespace().collect();
    // Handle stub form: `[type] stub*`
    if words.len() == 1 && words[0].ends_with('*')
        || (words.len() == 2
            && StataStorageType::parse(words[0]).is_some()
            && words[1].ends_with('*'))
    {
        let (storage, stub_tok) = if words.len() == 2 {
            let st = StataStorageType::parse(words[0]).expect("checked");
            if !st.is_numeric() {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
            (st, words[1])
        } else {
            (default_ty, words[0])
        };
        let stub = &stub_tok[..stub_tok.len() - 1];
        if !is_valid_stata_varname(stub) {
            return Err(SessionError::runtime(
                198,
                format!("{stub_tok} invalid stub"),
            ));
        }
        let mut out = Vec::with_capacity(expected_stub_count);
        for idx in 0..expected_stub_count {
            let suffix = if zero_based { idx } else { idx + 1 };
            let nm = format!("{stub}{suffix}");
            validate_new_var_free(session, &nm)?;
            out.push((nm, storage));
        }
        return Ok(out);
    }

    // Parse `[type1] v1 [type2] v2 ...`:
    // Black-box verified Stata 19.5: `po` and `distance` broadcast the leading variable's storage
    // type across all generated variables, whereas `ps` uses per-variable typing unless parenthesized.
    let mut out: Vec<(String, StataStorageType)> = Vec::new();
    let mut pending_ty: Option<StataStorageType> = None;
    for w in words {
        if let Some(st) = StataStorageType::parse(w) {
            if pending_ty.is_some() {
                return Err(SessionError::runtime(198, format!("{w} invalid name")));
            }
            if !st.is_numeric() {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
            pending_ty = Some(st);
        } else {
            validate_new_var_free(session, w)?;
            let ty = pending_ty.take().unwrap_or(default_ty);
            out.push((w.to_string(), ty));
        }
    }
    if pending_ty.is_some() || out.is_empty() {
        return Err(SessionError::runtime(103, "too few variables specified"));
    }
    if broadcast_leading_type {
        let lead_ty = out[0].1;
        for (_, ty) in &mut out {
            *ty = lead_ty;
        }
    }
    Ok(out)
}

/// Execute `predict [type] newvar(s) [, te po ps distance tlevel(#)]` after `teffects`.
pub(crate) fn predict_teffects(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let subcmd = est.macros.get("subcmd").map(String::as_str).unwrap_or("");
    if subcmd != "nnmatch" && subcmd != "psmatch" {
        return Err(SessionError::not_implemented(format!(
            "predict after teffects {subcmd} is not implemented"
        )));
    }
    let (main_raw, opts_raw) = split_options(rest);
    let (head, if_expr, in_range) = extract_if_in(main_raw)?;
    if if_expr.is_some() || in_range.is_some() {
        return Err(SessionError::runtime(
            101,
            "if and in not allowed with predict after teffects nnmatch/psmatch",
        ));
    }

    let mut stat: Option<TeffectsPredictStat> = None;
    let mut tlevel_opt: Option<f64> = None;
    let set_stat = |slot: &mut Option<TeffectsPredictStat>,
                    next: TeffectsPredictStat,
                    name: &str|
     -> Result<(), SessionError> {
        match *slot {
            Some(prev) if prev == next => Err(SessionError::runtime(
                198,
                format!("option {name} specified more than once"),
            )),
            Some(_) => Err(SessionError::runtime(184, "options may not be combined")),
            None => {
                *slot = Some(next);
                Ok(())
            }
        }
    };
    for opt in split_option_tokens(opts_raw) {
        // Black-box verified Stata 19.5: predict statistic options are case-sensitive lowercase,
        // `tlevel()` allows min-abbrev 2 (`tl()`), duplicate identical stat -> r(198), distinct -> r(184).
        if opt.name == "te" && opt.arg.is_none() {
            set_stat(&mut stat, TeffectsPredictStat::Te, "te")?;
        } else if opt.name == "po" && opt.arg.is_none() {
            set_stat(&mut stat, TeffectsPredictStat::Po, "po")?;
        } else if opt.name == "ps" && opt.arg.is_none() {
            if subcmd != "psmatch" {
                return Err(SessionError::runtime(
                    198,
                    "option ps not allowed after teffects nnmatch",
                ));
            }
            set_stat(&mut stat, TeffectsPredictStat::Ps, "ps")?;
        } else if abbrev(&opt.name, "distance", 4) && opt.arg.is_none() {
            set_stat(&mut stat, TeffectsPredictStat::Distance, "distance")?;
        } else if abbrev(&opt.name.to_ascii_lowercase(), "tlevel", 2) {
            if tlevel_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option tlevel() specified more than once",
                ));
            }
            tlevel_opt = Some(parse_real_opt(opt.arg.as_deref(), "tlevel")?);
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let stat = stat.unwrap_or(TeffectsPredictStat::Te);
    if tlevel_opt.is_some() && !matches!(stat, TeffectsPredictStat::Po | TeffectsPredictStat::Ps) {
        return Err(SessionError::runtime(
            198,
            "option tlevel() only allowed with po or ps",
        ));
    }

    // Black-box verified Stata 19.5: `predict` after `nnmatch`/`psmatch` requires `generate()`.
    let index_vars: Vec<String> = est
        .macros
        .get("indexvar")
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    if index_vars.is_empty() {
        return Err(SessionError::runtime(
            322,
            "predict after teffects nnmatch/psmatch requires the generate() option at estimation",
        ));
    }
    for iv in &index_vars {
        if session.dataset().variable(iv).is_none() {
            return Err(SessionError::runtime(
                459,
                format!("index variable {iv} not found; data have changed since estimation"),
            ));
        }
    }

    let ctrl_lvl = match est.scalars.get("control") {
        Some(StataScalar::Float(v)) => *v,
        _ => 0.0,
    };
    let trt_lvl = match est.scalars.get("treated") {
        Some(StataScalar::Float(v)) => *v,
        _ => 1.0,
    };
    if let Some(tl) = tlevel_opt
        && tl != ctrl_lvl
        && tl != trt_lvl
    {
        return Err(SessionError::runtime(
            198,
            format!("tlevel({}) is not a valid treatment level", fmt_value(tl)),
        ));
    }

    if stat == TeffectsPredictStat::Distance
        && subcmd == "nnmatch"
        && !est.macros.contains_key("mvarlist")
    {
        return Err(SessionError::runtime(
            322,
            "there is no distance without matching variables",
        ));
    }

    let expected_stub = match stat {
        TeffectsPredictStat::Te => 1,
        TeffectsPredictStat::Po | TeffectsPredictStat::Ps => {
            if tlevel_opt.is_some() {
                1
            } else {
                2
            }
        }
        TeffectsPredictStat::Distance => index_vars.len(),
    };
    // Black-box verified Stata 19.5: `predict stub*, po` names variables `stub0 stub1`
    // (0-based), whereas `ps` (`stub1 stub2`) and `distance` (`stub1..stubK`) are 1-based.
    let zero_based = stat == TeffectsPredictStat::Po && tlevel_opt.is_none() && expected_stub == 2;
    let broadcast_leading_type = stat != TeffectsPredictStat::Ps;
    let newvars = parse_predict_newvars(
        session,
        head.trim(),
        expected_stub,
        zero_based,
        broadcast_leading_type,
    )?;

    match stat {
        TeffectsPredictStat::Te => {
            if newvars.len() != 1 {
                return Err(SessionError::runtime(
                    if newvars.len() > 1 { 103 } else { 102 },
                    "predict, te expects exactly 1 variable",
                ));
            }
        }
        TeffectsPredictStat::Po | TeffectsPredictStat::Ps => {
            if tlevel_opt.is_some() && newvars.len() != 1 {
                return Err(SessionError::runtime(
                    103,
                    "only one variable allowed with tlevel()",
                ));
            }
            if newvars.len() > 2 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
        }
        TeffectsPredictStat::Distance => {
            if newvars.len() < index_vars.len() {
                return Err(SessionError::runtime(102, "too few variables specified"));
            }
            if newvars.len() > index_vars.len() {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
        }
    }

    session.materialize_deferred_esample();
    let n_obs = session.dataset().n_obs();
    let esample: Vec<bool> = match session.e_sample() {
        Some(live) if live.len() == n_obs && est.esample.len() == n_obs => live.to_vec(),
        _ if est.esample.len() == n_obs => est.esample.clone(),
        _ => {
            return Err(SessionError::runtime(
                459,
                "dataset size changed since estimation",
            ));
        }
    };
    let kept_rows: Vec<usize> = esample
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect();
    verify_teffects_datasignature(session, est, &kept_rows, 459)?;
    let n = kept_rows.len();
    let mut orig_to_kept: Vec<Option<usize>> = vec![None; n_obs];
    for (ki, &orig) in kept_rows.iter().enumerate() {
        orig_to_kept[orig] = Some(ki);
    }

    let ovar = est
        .macros
        .get("depvar")
        .cloned()
        .unwrap_or_else(|| est.depvar.clone());
    let tvar = est.macros.get("tvar").cloned().unwrap_or_default();

    // Extract weights (if fw; evaluates both plain variable names and expressions like `[fw=fw+1]`).
    let w_vec: Vec<f64> = eval_stored_fweights(session, est, &kept_rows)?;

    // Read match neighbor indices (kept-space) from `e(indexvar)`.
    let mut neighbor_kept: Vec<Vec<usize>> = vec![Vec::new(); n];
    for iv in &index_vars {
        let col = session.dataset().variable(iv).expect("checked").data();
        for (ki, &orig_r) in kept_rows.iter().enumerate() {
            if let Some(StataNum::Finite(v)) = col.get_num(orig_r) {
                let idx_1b = v.round() as isize;
                if idx_1b >= 1
                    && (idx_1b as usize) <= n_obs
                    && let Some(kj) = orig_to_kept[(idx_1b - 1) as usize]
                {
                    neighbor_kept[ki].push(kj);
                }
            }
        }
    }

    let y = extract_numeric_vec(session.dataset(), &ovar, &kept_rows)?;
    let t_vals = extract_numeric_vec(session.dataset(), &tvar, &kept_rows)?;
    let t_bin: Vec<u8> = t_vals.iter().map(|&v| u8::from(v == trt_lvl)).collect();

    // Compute prediction columns inside `with_ts_columns(..., true)` so temporary TS columns stay clean.
    let cols_to_add: Vec<(String, StataStorageType, Vec<Option<f64>>, String)> =
        with_ts_columns(session, true, |session| -> Result<_, SessionError> {
            match stat {
                TeffectsPredictStat::Te | TeffectsPredictStat::Po => {
                    // Optional bias adjustment for nnmatch: read `e(fvbavarlist)` first so factor
                    // variables and interactions are preserved faithfully.
                    let (ba_rows, ba_betas): (Option<Vec<Vec<f64>>>, [Vec<f64>; 2]) = if subcmd
                        == "nnmatch"
                        && let Some(ba_str) = est
                            .macros
                            .get("fvbavarlist")
                            .or_else(|| est.macros.get("bavarlist"))
                        && !ba_str.trim().is_empty()
                    {
                        let parsed_ba = parse_factor_varlist(ba_str)?;
                        materialize_ts_columns(session, &parsed_ba.referenced_variables())?;
                        let dummy_sample = SampleIndexMap::from_kept_rows(n_obs, kept_rows.clone());
                        let ba_exp = expand_design_matrix(
                            session.dataset(),
                            &dummy_sample,
                            &parsed_ba,
                            "",
                            true,
                        )?;
                        let (z_ba, ba_act) = extract_active_rows(&ba_exp);
                        let has_cons_last = ba_act
                            .last()
                            .is_some_and(|&c| ba_exp.spec.columns[c].stripe.1 == "_cons");
                        let is_atet = est.macros.get("stat").map(String::as_str) == Some("atet");
                        let mut k_cnt = vec![0.0; n];
                        for i in 0..n {
                            if is_atet && t_bin[i] == 0 {
                                continue;
                            }
                            let tot_wj: f64 = neighbor_kept[i].iter().map(|&j| w_vec[j]).sum();
                            if tot_wj > 0.0 {
                                for &j in &neighbor_kept[i] {
                                    k_cnt[j] += w_vec[i] / tot_wj;
                                }
                            }
                        }
                        let mut betas: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
                        for (arm, beta_slot) in betas.iter_mut().enumerate() {
                            if is_atet && arm == 1 {
                                continue;
                            }
                            let arm_rows: Vec<usize> =
                                (0..n).filter(|&j| usize::from(t_bin[j]) == arm).collect();
                            let arm_z: Vec<Vec<f64>> =
                                arm_rows.iter().map(|&j| z_ba[j].clone()).collect();
                            let arm_y: Vec<f64> = arm_rows.iter().map(|&j| y[j]).collect();
                            let arm_w: Vec<f64> =
                                arm_rows.iter().map(|&j| w_vec[j] * k_cnt[j]).collect();
                            *beta_slot =
                                weighted_ols_ordered(&arm_z, &arm_y, &arm_w, has_cons_last);
                        }
                        (Some(z_ba), betas)
                    } else {
                        (None, [Vec::new(), Vec::new()])
                    };

                    let mut po0 = vec![None; n_obs];
                    let mut po1 = vec![None; n_obs];
                    let mut te_out = vec![None; n_obs];
                    for (ki, &orig_r) in kept_rows.iter().enumerate() {
                        let opp = usize::from(1 - t_bin[ki]);
                        let tot_wj: f64 = neighbor_kept[ki].iter().map(|&j| w_vec[j]).sum();
                        // Under `atet` + `biasadj()`, treated-arm regression `ba_betas[1]` is not
                        // estimated, so imputed treated potential outcomes for control rows are `.`.
                        let missing_ba = ba_rows.is_some() && ba_betas[opp].is_empty();
                        let y_imp = if tot_wj > 0.0 && !missing_ba {
                            let mut acc = 0.0;
                            for &j in &neighbor_kept[ki] {
                                let mut adj = y[j];
                                if let Some(ref z_ba) = ba_rows
                                    && !ba_betas[opp].is_empty()
                                {
                                    let beta = &ba_betas[opp];
                                    for c in 0..beta.len() {
                                        adj += (z_ba[ki][c] - z_ba[j][c]) * beta[c];
                                    }
                                }
                                acc += (w_vec[j] / tot_wj) * adj;
                            }
                            Some(acc)
                        } else {
                            None
                        };
                        let (y0, y1) = if t_bin[ki] == 1 {
                            (y_imp, Some(y[ki]))
                        } else {
                            (Some(y[ki]), y_imp)
                        };
                        po0[orig_r] = y0;
                        po1[orig_r] = y1;
                        if let (Some(a), Some(b)) = (y1, y0) {
                            te_out[orig_r] = Some(a - b);
                        }
                    }

                    if stat == TeffectsPredictStat::Te {
                        Ok(vec![(
                            newvars[0].0.clone(),
                            newvars[0].1,
                            te_out,
                            "treatment effects".to_string(),
                        )])
                    } else if newvars.len() == 2 {
                        Ok(vec![
                            (
                                newvars[0].0.clone(),
                                newvars[0].1,
                                po0,
                                format!("potential outcome, {tvar}={}", fmt_value(ctrl_lvl)),
                            ),
                            (
                                newvars[1].0.clone(),
                                newvars[1].1,
                                po1,
                                format!("potential outcome, {tvar}={}", fmt_value(trt_lvl)),
                            ),
                        ])
                    } else {
                        let want_trt = tlevel_opt.is_some_and(|tl| tl == trt_lvl);
                        let (vals, lvl) = if want_trt {
                            (po1, trt_lvl)
                        } else {
                            (po0, ctrl_lvl)
                        };
                        Ok(vec![(
                            newvars[0].0.clone(),
                            newvars[0].1,
                            vals,
                            format!("potential outcome, {tvar}={}", fmt_value(lvl)),
                        )])
                    }
                }
                TeffectsPredictStat::Ps => {
                    let ps = refit_ps_for_postest(session, est, &kept_rows, &t_bin, &w_vec)?;
                    let mut p0 = vec![None; n_obs];
                    let mut p1 = vec![None; n_obs];
                    for (ki, &orig_r) in kept_rows.iter().enumerate() {
                        p0[orig_r] = Some(1.0 - ps[ki]);
                        p1[orig_r] = Some(ps[ki]);
                    }
                    if newvars.len() == 2 {
                        Ok(vec![
                            (
                                newvars[0].0.clone(),
                                newvars[0].1,
                                p0,
                                format!("propensity score, {tvar}={}", fmt_value(ctrl_lvl)),
                            ),
                            (
                                newvars[1].0.clone(),
                                newvars[1].1,
                                p1,
                                format!("propensity score, {tvar}={}", fmt_value(trt_lvl)),
                            ),
                        ])
                    } else {
                        let want_trt = tlevel_opt.is_some_and(|tl| tl == trt_lvl);
                        let (vals, lvl) = if want_trt {
                            (p1, trt_lvl)
                        } else {
                            (p0, ctrl_lvl)
                        };
                        Ok(vec![(
                            newvars[0].0.clone(),
                            newvars[0].1,
                            vals,
                            format!("propensity score, {tvar}={}", fmt_value(lvl)),
                        )])
                    }
                }
                TeffectsPredictStat::Distance => {
                    let k_cols = index_vars.len();
                    let mut dist_cols = vec![vec![None; n_obs]; k_cols];
                    let label = if subcmd == "psmatch" {
                        let ps = refit_ps_for_postest(session, est, &kept_rows, &t_bin, &w_vec)?;
                        for (ki, &orig_r) in kept_rows.iter().enumerate() {
                            for (c, &kj) in neighbor_kept[ki].iter().enumerate() {
                                if c < k_cols {
                                    dist_cols[c][orig_r] = Some((ps[ki] - ps[kj]).abs());
                                }
                            }
                        }
                        "nearest-neighbor distance using propensity score".to_string()
                    } else {
                        let metric_str = est
                            .macros
                            .get("metric")
                            .map(String::as_str)
                            .unwrap_or("mahalanobis");
                        let metric = parse_nn_metric(Some(metric_str))?;
                        let fv_str = est
                            .macros
                            .get("fvdvarlist")
                            .or_else(|| est.macros.get("mvarlist"))
                            .map(String::as_str)
                            .unwrap_or("");
                        let parsed = parse_factor_varlist(fv_str)?;
                        materialize_ts_columns(session, &parsed.referenced_variables())?;
                        let dummy_sample = SampleIndexMap::from_kept_rows(n_obs, kept_rows.clone());
                        let om_exp = expand_design_matrix(
                            session.dataset(),
                            &dummy_sample,
                            &parsed,
                            "",
                            false,
                        )?;
                        let k_full = om_exp.spec.columns.len();
                        let (x_rows, active_cols) = extract_active_rows(&om_exp);
                        let s_mat = build_nn_metric_matrix(
                            session,
                            &metric,
                            &x_rows,
                            &w_vec,
                            k_full,
                            &active_cols,
                        )?;
                        let is_diag = matches!(metric, NnMetric::Euclidean | NnMetric::Ivariance);
                        for (ki, &orig_r) in kept_rows.iter().enumerate() {
                            for (c, &kj) in neighbor_kept[ki].iter().enumerate() {
                                if c < k_cols {
                                    dist_cols[c][orig_r] = Some(quad_distance(
                                        &x_rows[ki],
                                        &x_rows[kj],
                                        &s_mat,
                                        is_diag,
                                    ));
                                }
                            }
                        }
                        format!("nearest-neighbor distance using {metric_str}")
                    };
                    Ok(newvars
                        .into_iter()
                        .zip(dist_cols)
                        .map(|((nm, ty), vals)| (nm, ty, vals, label.clone()))
                        .collect())
                }
            }
        })?;

    for (nm, ty, vals, label) in cols_to_add {
        add_prediction_variable(session, &nm, ty, &vals, &label)?;
    }
    Ok(())
}

/// Refit stage-1 propensity scores on `kept_rows` for `predict, ps|distance` and `tebalance`.
fn refit_ps_for_postest(
    session: &mut StataSession,
    est: &EstimationResult,
    kept_rows: &[usize],
    t_bin: &[u8],
    w_vec: &[f64],
) -> Result<Vec<f64>, SessionError> {
    let n_obs = session.dataset().n_obs();
    let n = kept_rows.len();
    let fv_str = est
        .macros
        .get("fvtvarlist")
        .or_else(|| est.macros.get("tvarlist"))
        .map(String::as_str)
        .unwrap_or("");
    let parsed = parse_factor_varlist(fv_str)?;
    materialize_ts_columns(session, &parsed.referenced_variables())?;
    let dummy_sample = SampleIndexMap::from_kept_rows(n_obs, kept_rows.to_vec());
    let mut tm_exp = expand_design_matrix(session.dataset(), &dummy_sample, &parsed, "", true)?;
    let all_rows: Vec<usize> = (0..n).collect();
    let active_cols = screen_collinear(&mut tm_exp, &all_rows, w_vec, false);
    let k = active_cols.len();
    let mut z_rows = vec![vec![0.0; k]; n];
    for (out_c, &src_c) in active_cols.iter().enumerate() {
        let col = &tm_exp.full_columns[src_c];
        for i in 0..n {
            z_rows[i][out_c] = col[i];
        }
    }
    let kind = match est.macros.get("tmodel").map(String::as_str) {
        Some("probit") => PsModelKind::Probit,
        _ => PsModelKind::Logit,
    };
    let fit = fit_propensity_model(&z_rows, k, t_bin, w_vec, kind, 100)?;
    Ok(fit.ps)
}

// =============================================================================
// `tebalance summarize`
// =============================================================================

/// Execute `tebalance summarize [varlist] [, baseline]`.
pub fn exec_tebalance(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (head, opts_raw) = split_options(rest);
    let head_trim = head.trim();
    if head_trim.is_empty() {
        return Err(SessionError::runtime(198, "tebalance subcommand required"));
    }
    let (sub, varlist_raw) = match head_trim.split_once(char::is_whitespace) {
        Some((s, tail)) => (s, tail.trim()),
        None => (head_trim, ""),
    };
    let sub_l = sub.to_ascii_lowercase();
    if abbrev(&sub_l, "summarize", 3) {
        exec_tebalance_summarize(session, varlist_raw, opts_raw)
    } else if matches!(sub_l.as_str(), "box" | "density" | "overid") {
        Err(SessionError::not_implemented(format!(
            "tebalance {sub} is not implemented"
        )))
    } else {
        Err(SessionError::runtime(
            198,
            format!("tebalance: unknown subcommand {sub}"),
        ))
    }
}

/// Format `tebalance summarize` row labels (black-box verified Stata 19.5):
/// for any factor variable whose base level was omitted AND that has `>= 2` distinct non-omitted
/// levels, append `bn` to its first non-omitted level in both standalone terms and `#` interactions.
fn tebalance_row_label(bn_first: &BTreeMap<String, String>, term: &str) -> String {
    if !term.contains('.') {
        return term.to_string();
    }
    let parts: Vec<String> = term
        .split('#')
        .map(|part| {
            if let Some((prefix, var)) = part.split_once('.')
                && !prefix.is_empty()
                && prefix.chars().all(|c| c.is_ascii_digit())
                && bn_first.get(var).map(String::as_str) == Some(prefix)
            {
                format!("{prefix}bn.{var}")
            } else {
                part.to_string()
            }
        })
        .collect();
    parts.join("#")
}

/// Build the `var -> first_active_level` map for `tebalance` `#bn.` labelling.
fn collect_tebalance_bn_map(spec: &FittedDesignSpec) -> BTreeMap<String, String> {
    let mut dropped_bases = std::collections::BTreeSet::new();
    let mut active_levels: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for col_spec in &spec.columns {
        for part in col_spec.stripe.1.split('#') {
            if let Some((prefix, var)) = part.split_once('.') {
                if col_spec.is_omitted {
                    if prefix.ends_with('b') {
                        dropped_bases.insert(var.to_string());
                    }
                } else if !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()) {
                    let lvls = active_levels.entry(var.to_string()).or_default();
                    if !lvls.iter().any(|s| s == prefix) {
                        lvls.push(prefix.to_string());
                    }
                }
            }
        }
    }
    let mut bn_first = BTreeMap::new();
    for var in dropped_bases {
        if let Some(lvls) = active_levels.get(&var)
            && lvls.len() >= 2
        {
            bn_first.insert(var, lvls[0].clone());
        }
    }
    bn_first
}

fn weighted_mean_var_n1(vals: &[f64], wts: &[f64]) -> (f64, f64) {
    let sw: f64 = wts.iter().sum();
    if sw <= 1.0 {
        return (f64::NAN, f64::NAN);
    }
    let mu: f64 = vals.iter().zip(wts).map(|(v, w)| v * w).sum::<f64>() / sw;
    let ss: f64 = vals
        .iter()
        .zip(wts)
        .map(|(v, w)| w * (v - mu) * (v - mu))
        .sum();
    (mu, ss / (sw - 1.0))
}

fn exec_tebalance_summarize(
    session: &mut StataSession,
    varlist_raw: &str,
    opts_raw: &str,
) -> Result<(), SessionError> {
    let Some(est) = session.active_estimation().cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    if session.e_returns().get_macro("cmd") != Some("teffects") || est.cmd != "teffects" {
        return Err(SessionError::runtime(
            322,
            "tebalance is only valid after teffects",
        ));
    }
    let subcmd = est.macros.get("subcmd").map(String::as_str).unwrap_or("");
    if subcmd != "nnmatch" && subcmd != "psmatch" {
        return Err(SessionError::not_implemented(format!(
            "tebalance summarize after teffects {subcmd} is not implemented"
        )));
    }
    if varlist_raw.is_empty() && subcmd == "nnmatch" && !est.macros.contains_key("mvarlist") {
        return Err(SessionError::syntax(
            "a varlist is required after teffects nnmatch without matching variables",
        ));
    }
    let mut baseline = false;
    for opt in split_option_tokens(opts_raw) {
        let l = opt.name.to_ascii_lowercase();
        if abbrev(&l, "baseline", 4) && opt.arg.is_none() {
            baseline = true;
        } else if abbrev(&l, "noheader", 5) && opt.arg.is_none() {
            // Accepted.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    session.materialize_deferred_esample();
    let n_obs = session.dataset().n_obs();
    let esample: Vec<bool> = match session.e_sample() {
        Some(live) if live.len() == n_obs => live.to_vec(),
        _ if est.esample.len() == n_obs => est.esample.clone(),
        _ => {
            return Err(SessionError::runtime(
                459,
                "dataset size changed since estimation",
            ));
        }
    };
    let kept_rows: Vec<usize> = esample
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect();
    let index_vars: Vec<String> = est
        .macros
        .get("indexvar")
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    for iv in &index_vars {
        if session.dataset().variable(iv).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {iv} not found"),
            ));
        }
    }
    verify_teffects_datasignature(session, &est, &kept_rows, 111)?;
    let n = kept_rows.len();
    let tvar = est.macros.get("tvar").cloned().unwrap_or_default();
    let trt_lvl = match est.scalars.get("treated") {
        Some(StataScalar::Float(v)) => *v,
        _ => 1.0,
    };
    let is_atet = est.macros.get("stat").map(String::as_str) == Some("atet");
    let nn_req = match est.scalars.get("k_nneighbor") {
        Some(StataScalar::Float(v)) => *v,
        _ => 1.0,
    };
    let dtol = match est.scalars.get("dtolerance") {
        Some(StataScalar::Float(v)) => *v,
        _ => DEFAULT_DTOLERANCE,
    };
    let w_vec: Vec<f64> = eval_stored_fweights(session, &est, &kept_rows)?;
    let t_vals = extract_numeric_vec(session.dataset(), &tvar, &kept_rows)?;
    let t_bin: Vec<u8> = t_vals.iter().map(|&v| u8::from(v == trt_lvl)).collect();

    let (row_names, table_vals, size_vals): (Vec<String>, Vec<f64>, Vec<f64>) =
        with_ts_columns(session, true, |session| -> Result<_, SessionError> {
            let dummy_sample = SampleIndexMap::from_kept_rows(n_obs, kept_rows.clone());
            // Compute match counts `K[j]`: use `e(indexvar)` directly when stored (matching Stata's
            // exact row-index semantics after `generate()`), else re-match from covariates/PS.
            let mut k_cnt = vec![0.0; n];
            if !index_vars.is_empty() {
                let mut orig_to_kept: Vec<Option<usize>> = vec![None; n_obs];
                for (ki, &orig) in kept_rows.iter().enumerate() {
                    orig_to_kept[orig] = Some(ki);
                }
                let mut nbrs: Vec<usize> = Vec::with_capacity(index_vars.len());
                for (ki, &orig_r) in kept_rows.iter().enumerate() {
                    nbrs.clear();
                    for iv in &index_vars {
                        let col = session.dataset().variable(iv).expect("checked").data();
                        if let Some(StataNum::Finite(v)) = col.get_num(orig_r) {
                            let idx_1b = v.round() as isize;
                            if idx_1b < 1 || (idx_1b as usize) > n_obs {
                                return Err(SessionError::runtime(
                                    459,
                                    "data have changed since estimation",
                                ));
                            }
                            if let Some(kj) = orig_to_kept[(idx_1b - 1) as usize] {
                                nbrs.push(kj);
                            }
                        }
                    }
                    let tot_wj: f64 = nbrs.iter().map(|&j| w_vec[j]).sum();
                    if tot_wj > 0.0 {
                        for &j in &nbrs {
                            k_cnt[j] += w_vec[ki] / tot_wj;
                        }
                    }
                }
            } else if subcmd == "psmatch" {
                let ps = refit_ps_for_postest(session, &est, &kept_rows, &t_bin, &w_vec)?;
                let sorted_arms = [
                    SortedArm1D::new(&ps, &t_bin, &w_vec, 0),
                    SortedArm1D::new(&ps, &t_bin, &w_vec, 1),
                ];
                for i in 0..n {
                    if is_atet && t_bin[i] == 0 {
                        continue;
                    }
                    let opp = usize::from(1 - t_bin[i]);
                    if let Some((sel, _, tot)) =
                        sorted_arms[opp].query_with_ps(&ps, ps[i], nn_req, None)
                    {
                        for (j, _) in sel {
                            k_cnt[j] += w_vec[i] / tot;
                        }
                    }
                }
            } else {
                let metric_str = est
                    .macros
                    .get("metric")
                    .map(String::as_str)
                    .unwrap_or("mahalanobis");
                let metric = parse_nn_metric(Some(metric_str))?;
                let fv_str = est
                    .macros
                    .get("fvdvarlist")
                    .or_else(|| est.macros.get("mvarlist"))
                    .map(String::as_str)
                    .unwrap_or("");
                let parsed = parse_factor_varlist(fv_str)?;
                materialize_ts_columns(session, &parsed.referenced_variables())?;
                let om_exp =
                    expand_design_matrix(session.dataset(), &dummy_sample, &parsed, "", false)?;
                let k_full = om_exp.spec.columns.len();
                let (x_rows, active_cols) = extract_active_rows(&om_exp);
                let p_act = active_cols.len();
                let mut x_flat = vec![0.0; n * p_act];
                for i in 0..n {
                    x_flat[i * p_act..(i + 1) * p_act].copy_from_slice(&x_rows[i]);
                }
                let s_mat = build_nn_metric_matrix(
                    session,
                    &metric,
                    &x_rows,
                    &w_vec,
                    k_full,
                    &active_cols,
                )?;
                let is_diag = matches!(metric, NnMetric::Euclidean | NnMetric::Ivariance);
                let all_unit_w = w_vec.iter().all(|&wi| wi == 1.0);
                let em_rows: Option<Vec<Vec<f64>>> = if let Some(em_s) = est
                    .macros
                    .get("fvematch")
                    .or_else(|| est.macros.get("emvarlist"))
                    && !em_s.trim().is_empty()
                {
                    let pem = parse_factor_varlist(em_s)?;
                    materialize_ts_columns(session, &pem.referenced_variables())?;
                    let em_exp =
                        expand_design_matrix(session.dataset(), &dummy_sample, &pem, "", false)?;
                    let (rows, _) = extract_active_rows(&em_exp);
                    Some(rows)
                } else {
                    None
                };
                let arm_idx: [Vec<usize>; 2] = [
                    (0..n).filter(|&i| t_bin[i] == 0).collect(),
                    (0..n).filter(|&i| t_bin[i] == 1).collect(),
                ];
                let exact = em_rows.as_deref();
                let mut search =
                    NnSearch::new(&x_flat, &w_vec, &s_mat, is_diag, exact, dtol, &arm_idx);
                let mut cands = Vec::new();
                for i in 0..n {
                    if is_atet && t_bin[i] == 0 {
                        continue;
                    }
                    search.candidates(i, usize::from(1 - t_bin[i]), nn_req, None, &mut cands);
                    if let Some((sel, _, tot)) =
                        select_from_cands_d2(&mut cands, nn_req, dtol, all_unit_w)
                    {
                        for (j, _) in sel {
                            k_cnt[j] += w_vec[i] / tot;
                        }
                    }
                }
            }

            // Covariates to summarize.
            let target_raw = if !varlist_raw.is_empty() {
                expand_plain_wildcards(session.dataset(), varlist_raw)?
            } else if subcmd == "psmatch" {
                est.macros
                    .get("fvtvarlist")
                    .or_else(|| est.macros.get("tvarlist"))
                    .cloned()
                    .unwrap_or_default()
            } else {
                est.macros
                    .get("fvdvarlist")
                    .or_else(|| est.macros.get("mvarlist"))
                    .cloned()
                    .unwrap_or_default()
            };
            let parsed_cov = parse_factor_varlist(&target_raw)?;
            materialize_ts_columns(session, &parsed_cov.referenced_variables())?;
            let cov_exp =
                expand_design_matrix(session.dataset(), &dummy_sample, &parsed_cov, "", false)?;
            let bn_first = collect_tebalance_bn_map(&cov_exp.spec);
            let mut row_names = Vec::new();
            let mut table_vals = Vec::new();

            let idx1: Vec<usize> = (0..n).filter(|&i| t_bin[i] == 1).collect();
            let idx0: Vec<usize> = (0..n).filter(|&i| t_bin[i] == 0).collect();
            let raw_w1: Vec<f64> = idx1.iter().map(|&i| w_vec[i]).collect();
            let raw_w0: Vec<f64> = idx0.iter().map(|&i| w_vec[i]).collect();
            let mat_w1: Vec<f64> = idx1
                .iter()
                .map(|&i| {
                    if is_atet {
                        w_vec[i]
                    } else {
                        w_vec[i] * (1.0 + k_cnt[i])
                    }
                })
                .collect();
            let mat_w0: Vec<f64> = idx0
                .iter()
                .map(|&i| {
                    if is_atet {
                        w_vec[i] * k_cnt[i]
                    } else {
                        w_vec[i] * (1.0 + k_cnt[i])
                    }
                })
                .collect();

            for (c, col_spec) in cov_exp.spec.columns.iter().enumerate() {
                if col_spec.is_omitted {
                    continue;
                }
                let col = &cov_exp.full_columns[c];
                let x1: Vec<f64> = idx1.iter().map(|&i| col[i]).collect();
                let x0: Vec<f64> = idx0.iter().map(|&i| col[i]).collect();
                let (rm1, rv1) = weighted_mean_var_n1(&x1, &raw_w1);
                let (rm0, rv0) = weighted_mean_var_n1(&x0, &raw_w0);
                row_names.push(tebalance_row_label(&bn_first, &col_spec.stripe.1));
                if baseline {
                    table_vals.extend_from_slice(&[rm0, rm1, rv0, rv1]);
                } else {
                    let raw_sd = (rm1 - rm0) / (0.5 * (rv1 + rv0)).sqrt();
                    let raw_vr = rv1 / rv0;

                    let (mm1, mv1) = weighted_mean_var_n1(&x1, &mat_w1);
                    let (mm0, mv0) = weighted_mean_var_n1(&x0, &mat_w0);
                    let mat_sd = (mm1 - mm0) / (0.5 * (mv1 + mv0)).sqrt();
                    let mat_vr = mv1 / mv0;
                    table_vals.extend_from_slice(&[raw_sd, mat_sd, raw_vr, mat_vr]);
                }
            }

            let n1_raw: f64 = raw_w1.iter().sum();
            let n0_raw: f64 = raw_w0.iter().sum();
            let n_raw = n1_raw + n0_raw;
            let n1_mat: f64 = mat_w1.iter().sum();
            let n0_mat: f64 = mat_w0.iter().sum();
            let n_mat = n1_mat + n0_mat;
            let size_vals = vec![n_raw, n_mat, n1_raw, n1_mat, n0_raw, n0_mat];
            Ok((row_names, table_vals, size_vals))
        })?;

    let cell = |v: f64| {
        if v.is_finite() {
            MatrixCell::Finite(v)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        }
    };
    let table_cols = if baseline {
        vec![
            ("means".to_string(), "Control".to_string()),
            ("means".to_string(), "Treated".to_string()),
            ("variance".to_string(), "Control".to_string()),
            ("variance".to_string(), "Treated".to_string()),
        ]
    } else {
        vec![
            ("std_diff".to_string(), "Raw".to_string()),
            ("std_diff".to_string(), "Matched".to_string()),
            ("ratio".to_string(), "Raw".to_string()),
            ("ratio".to_string(), "Matched".to_string()),
        ]
    };
    let table_mat = StataMatrix::new(
        row_names.len(),
        4,
        row_names
            .iter()
            .map(|r| (String::new(), r.clone()))
            .collect(),
        table_cols,
        table_vals.iter().map(|&v| cell(v)).collect(),
    );
    let size_mat = StataMatrix::new(
        3,
        2,
        vec![
            (String::new(), "Number of obs".to_string()),
            (String::new(), "Treated obs".to_string()),
            (String::new(), "Control obs".to_string()),
        ],
        vec![
            (String::new(), "Raw".to_string()),
            (String::new(), "Matched".to_string()),
        ],
        size_vals.iter().map(|&v| cell(v)).collect(),
    );

    session.r_returns_mut().clear();
    session.r_returns_mut().set_matrix("table", table_mat);
    session.r_returns_mut().set_matrix("size", size_mat);
    session.write_output_line("Covariate balance summary");
    Ok(())
}

#[cfg(test)]
mod aie279_nn_search_tests {
    use super::*;

    /// Candidates as bits, from one distance per pair of units.
    fn pairwise(
        search: &NnSearch<'_>,
        arms: &[Vec<usize>; 2],
        (i, arm, cal): (usize, usize, Option<f64>),
    ) -> Vec<[u64; 3]> {
        let mut out = Vec::new();
        for &j in &arms[arm] {
            if j == i {
                if search.w[i] > 1.0 {
                    out.push([0, i as u64, (search.w[i] - 1.0).to_bits()]);
                }
                continue;
            }
            if let Some(rows) = search.exact
                && !ematch_within_tol(&rows[i], &rows[j], search.dtol)
            {
                continue;
            }
            let d2 = quad_dist_sq(search.row(i), search.row(j), search.s, search.is_diag);
            if cal.is_some_and(|cal| d2.sqrt() > cal) {
                continue;
            }
            out.push([d2.to_bits(), j as u64, search.w[j].to_bits()]);
        }
        out
    }

    #[test]
    fn blocks_of_units_match_pairwise_distances_bit_for_bit() {
        let n = 45;
        let wave = |i: usize, f: f64| (i as f64 * f).sin();
        let w: Vec<f64> = (0..n).map(|i| [1.0, 2.0, 0.5][i % 3]).collect();
        let arms = [
            (0..n).filter(|i| i % 3 != 1).collect(),
            (0..n).filter(|i| i % 3 == 1).collect(),
        ];
        let levels: Vec<Vec<f64>> = (0..n).map(|i| vec![(i % 4) as f64]).collect();
        let check = |x: &[f64], s: &[f64], is_diag, exact| {
            let mut search = NnSearch::new(x, &w, s, is_diag, exact, 1e-8, &arms);
            let mut cands = Vec::new();
            for (i, arm, cal) in
                (0..4 * n).map(|c| (c % n, c / n % 2, [None, Some(3.0)][c / n / 2]))
            {
                let want = pairwise(&search, &arms, (i, arm, cal));
                search.candidates(i, arm, f64::INFINITY, cal, &mut cands);
                let got = cands
                    .iter()
                    .map(|&(d2, j, w)| [d2.to_bits(), j as u64, w.to_bits()]);
                assert_eq!(
                    got.collect::<Vec<_>>(),
                    want,
                    "unit {i} arm {arm} {cal:?} {x:?} {s:?}"
                );
            }
        };
        for p in [0, 1, 2, 5, 11] {
            // Every third column is constant in the second arm and has few values in the first.
            let mut x: Vec<f64> = (0..n * p)
                .map(|c| match (c % p % 3, c / p) {
                    (0, i) if i % 3 == 1 => 2.0,
                    (0, i) => (i % 5) as f64,
                    _ => wave(c, 1.3) * 4.0,
                })
                .collect();
            // Not positive definite, so that some sums are negative.
            let mut s: Vec<f64> = (0..p * p)
                .map(|c| wave(c / p + c % p, 0.7) * 1.4 + f64::from(u8::from(c / p == c % p)))
                .collect();
            for bad in [0.5, 1e200, f64::INFINITY, f64::NAN] {
                // First one covariate of one unit, then also one cell of the metric.
                for metric in [false, true] {
                    match p {
                        0 => {}
                        _ if metric => s[0] = bad,
                        _ => x[n * p / 2] = bad,
                    }
                    for is_diag in [false, true] {
                        for exact in [None, Some(levels.as_slice())] {
                            check(&x, &s, is_diag, exact);
                        }
                    }
                }
            }
        }
    }

    /// Pseudo-random numbers in [0, 1).
    fn stream(mut state: u64) -> impl FnMut() -> f64 {
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn a_search_for_the_nearest_units_selects_what_all_pairs_select() {
        let n = 260;
        let mut u = stream(271_828);
        let mut trees = 0;
        for case in 0..240 {
            let p = [1, 2, 3, 5, 9][case % 5];
            // Continuous, few values, few values far from 0 on a fine scale, clusters, all equal.
            let kind = case / 5 % 5;
            let x: Vec<f64> = (0..n * p)
                .map(|_| match kind {
                    0 => u() * 4.0 - 2.0,
                    1 => (u() * 3.0).floor(),
                    2 => 1e6 + (u() * 6.0).floor() * 0.1,
                    3 => (u() * 3.0).floor() + (u() * 4.0).floor() * 1e-9,
                    _ => 0.3,
                })
                .collect();
            let is_diag = case % 3 == 0;
            // Positive definite: `A A'` plus a multiple of the identity, close to singular in some.
            let a: Vec<f64> = (0..p * p).map(|_| u() * 2.0 - 1.0).collect();
            let ridge = [1.0, 1e-3, 1e-7][case % 7 % 3];
            let mut s = vec![0.0; p * p];
            for r in 0..p {
                for c in 0..p {
                    s[r * p + c] = match (r == c, is_diag) {
                        (false, true) => 0.0,
                        (true, true) => 0.1 + u(),
                        _ => {
                            let dot: f64 = (0..p).map(|k| a[r * p + k] * a[c * p + k]).sum();
                            dot + f64::from(u8::from(r == c)) * ridge
                        }
                    };
                }
            }
            for r in 0..p {
                for c in 0..r {
                    s[r * p + c] = s[c * p + r];
                }
            }
            let unit_w = case % 2 == 0;
            let w: Vec<f64> = (0..n)
                .map(|_| {
                    if unit_w {
                        1.0
                    } else {
                        1.0 + (u() * 3.0).floor()
                    }
                })
                .collect();
            let few = if case % 11 == 0 { 0.02 } else { 0.4 };
            let mut arms = [Vec::new(), Vec::new()];
            for i in 0..n {
                arms[usize::from(u() < few)].push(i);
            }
            let levels: Vec<Vec<f64>> = (0..n)
                .map(|_| vec![(u() * 4.0).floor(), 2000.0 + (u() * 9.0).floor() / 8.0])
                .collect();
            let exact = [None, None, Some(levels.as_slice())][case % 3];
            let dtol = [DEFAULT_DTOLERANCE, 0.125, 0.0, DEFAULT_DTOLERANCE][case % 4];
            let mut search = NnSearch::new(&x, &w, &s, is_diag, exact, dtol, &arms);
            trees += usize::from(search.coords.plain);
            let twins = search.twins();
            let mut cands = Vec::new();
            for i in 0..n {
                let t = twins[i];
                assert!(t <= i && twins[t] == t, "case {case} unit {i}");
                assert!(arms.iter().any(|arm| arm.contains(&i) && arm.contains(&t)));
                assert_eq!(search.row(i), search.row(t));
                assert!(exact.is_none() || levels[i] == levels[t]);
                for arm in 0..2 {
                    let need = [1.0, 2.0, 3.0, 5.0, 40.0][(i + arm + case) % 5];
                    let cal = [None, Some(0.0), Some(0.4), Some(1.5)][i % 4];
                    let all = pairwise(&search, &arms, (i, arm, cal));
                    let mut all: Vec<(f64, usize, f64)> = all
                        .iter()
                        .map(|c| (f64::from_bits(c[0]), c[1] as usize, f64::from_bits(c[2])))
                        .collect();
                    search.candidates(i, arm, need, cal, &mut cands);
                    let place = format!("case {case} unit {i} arm {arm} need {need} {cal:?}");
                    let reached = |c: &[(f64, usize, f64)]| c.iter().map(|c| c.2).sum::<f64>();
                    assert_eq!(reached(&cands) >= need, reached(&all) >= need, "{place}");
                    let select = |cands: &mut [(f64, usize, f64)]| {
                        select_from_cands_same_arm_d2(cands, need, dtol, unit_w, w[i])
                            .map(|(sel, cut, tot)| (sel, cut.to_bits(), tot.to_bits()))
                    };
                    assert_eq!(select(&mut cands), select(&mut all), "{place}");
                }
            }
        }
        assert!(trees > 200, "{trees}");
    }

    #[test]
    fn a_search_measures_the_distance_to_a_few_units_only() {
        let n = 20_000;
        let mut u = stream(3);
        for (p, exact, most) in [
            (1, false, 60),
            (2, false, 90),
            (5, false, 900),
            (2, true, 90),
        ] {
            let x: Vec<f64> = (0..n * p).map(|_| u()).collect();
            let mut s = vec![0.0; p * p];
            for r in 0..p {
                for c in 0..p {
                    s[r * p + c] = if r == c { 1.0 } else { 0.3 };
                }
            }
            let w = vec![1.0; n];
            let arms = [0, 1].map(|arm| (0..n).filter(|i| i % 2 == arm).collect::<Vec<_>>());
            let levels: Vec<Vec<f64>> = (0..n).map(|_| vec![(u() * 90.0).floor()]).collect();
            let exact = exact.then_some(levels.as_slice());
            let mut search = NnSearch::new(&x, &w, &s, false, exact, DEFAULT_DTOLERANCE, &arms);
            let mut cands = Vec::new();
            for i in 0..n {
                search.candidates(i, i % 2, 2.0, None, &mut cands);
            }
            let each = search.measured / n;
            assert!(each < most, "{each} of {} units with {p} covariates", n / 2);
        }
    }
}
