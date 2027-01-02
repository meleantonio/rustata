//! Pure-Rust `stset` and `stcox`, black-box verified against StataNow/SE 19.5.
//!
//! - `stset timevar [if], [failure(var[==numlist]) id(var) origin([time] exp) enter([time] exp)
//!   exit([time] exp) scale(#) noshow]` / `stset, clear`: creates `_st` / `_d` (byte), `_t` /
//!   `_t0` (smallest exact storage type) with Stata's labels, the `_dta[st_*]` characteristics,
//!   and leaves `r()` from `summarize _t if _st` (`N sum_w sum mean min max`). Weights,
//!   `time0()`, `if()`, `ever()`/`never()`/`after()`/`before()` and non-`time` origins are
//!   `_rc = 199`. With `id()` (string or numeric, grouped by exact stored value; missing ids are
//!   excluded), each record starts where the subject's previous one ended and a subject leaves
//!   at its first failure (later records get `_st = 0`); records of a subject sharing an end
//!   time are all excluded. Any `exit()` (`exit(time #)`, `exit(time var)`, `exit(time .)`)
//!   replaces the leave-at-first-failure rule: id linkage runs on the unclipped records, then
//!   every record ending past the subject's exit time is censored there (`_t` = exit,
//!   `_d = 0`) and kept while it still ends after it starts (black-box: `exit(time 2.5)` keeps
//!   an interval `(2, 3]` as `(2, 2.5]`). Under `id()` a subject's origin, entry and exit times
//!   are each the earliest non-missing `origin()` / `enter()` / `exit()` value over its usable
//!   records, so all of its records share one time coordinate (a later record's larger origin
//!   never moves the exit cutoff of an earlier failure) and records whose own value is missing
//!   are measured and censored too; a subject with no origin or entry time is excluded.
//! - `stcox varlist [if] [in], [breslow|efron nohr strata(varlist) vce(oim|robust|cluster var)]`
//!   (strata: string or numeric variables, grouped by exact stored cells):
//!   Cox partial likelihood (Breslow or Efron ties) with delayed entry, posting `e(cmd) = cox`,
//!   `e(cmd2) = stcox`, `e(ll)`, `e(ll_0)`, LR (or, robust, Wald with dependent constraints
//!   dropped in order) `e(chi2)`, `e(N_sub)`, `e(N_fail)`, `e(risk)`. Robust / cluster VCEs use
//!   the efficient score residuals with `N / (N - 1)` or `G / (G - 1)`; under `stset, id()`,
//!   `vce(robust)` clusters on the subject id; subjects (`e(N_sub)`) and `vce(cluster)` groups
//!   are counted by exact stored value (string and non-integer ids included). Covariates
//!   collinear with the implicit constant (`x = 1e7 + _n`) are omitted (`o.x`, rank 0) at the
//!   shared [`crate::estimation::ml_common::COLLINEAR_TOL`]. `exactm`/`exactp` are `_rc = 199`.
//!   `shared()` is in `survival/frailty.rs`.
//! - `predict` after `stcox`: `hr` (default), `xb`, `stdp`, `basechazard` (Breslow / Efron
//!   increments at `x = 0` per stratum) and `basesurv` (Kalbfleisch-Prentice product after
//!   `breslow`; after `efron`, tied deaths taken in data order against the Efron-reduced risk
//!   set).

mod curve;
mod describe;
mod frailty;
mod numerals;
mod ordered_sum;
mod records;
mod subjects;

pub(super) use self::frailty::of_rows as log_frailties;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Range;
use std::sync::OnceLock;

use self::curve::{EnteredWeights, KmPoint, critical_value};
pub(super) use self::curve::{RiskSets, each_point};
use self::describe::{Spread, describe, described_records};
use self::numerals::push_number;
pub(super) use self::records::{ByTime, Groups, Records, is_missing};
use self::records::{TimedRecord, time_of};
use self::subjects::{Moments, Rows, Subjects, TimeValues};
use crate::commands::inspect::abbreviated_name;
use crate::commands::result_tables::{self, SurvivorTest, survivor_test};
use crate::commands::vars_egen::lookup_value_label;
use crate::commands::{eval_row_mask, extract_if_in, is_valid_stata_varname, split_options};
use crate::dataset::{
    ColumnData, PackedByte, PackedCol, PackedInt, PackedLong, PackedNum, StataNum,
    StataStorageType, StataValue, StataVariable,
};
use crate::estimation::cox_risk::{FAILING, RiskPlan, RiskRecords, RiskSum, Twofold, Twofolds};
use crate::estimation::design_rows::{DesignRows, NonzeroRows};
use crate::estimation::estat::lost_sample;
use crate::estimation::factor::{
    FittedComponent, FittedDesignSpec, expand_design_matrix, expand_plain_wildcards,
    parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::absorbed_group_effects;
use crate::estimation::ml_common::{
    COLLINEAR_TOL, MlDerivs, MlFit, MlProblem, ModelDataSpec, Technique, VceSpec, abbrev,
    build_model_data, chi2_tail, embed, fmt_value, gather_x, is_ignorable_ml_option, kept_values,
    mat_vec, matmul, parse_iterate, parse_vce, put, put_macros, screen_collinear,
    sym_invsym_pivoted, symmetrize, wald_invsym,
};
use crate::estimation::ols_direct::has_factor_terms;
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::result::{EstimationResult, PredictionLink};
use crate::estimation::row_blocks::{
    Block, IndexSums, ROWS, in_row_order, multiply_all, no_derivs, sum_in_order,
};
use crate::estimation::sample::{
    WeightKind, extract_weight_clause, extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::MlTolerances;
use crate::estimation::streg_rows::{self, Logs};
use crate::estimation::tiled_sums::{Change, FEW_COLUMNS, OuterSums};
use crate::estimation::xb_rows::{Covariance, XbRows};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::expr_ext::format_display_padded;
use crate::session::{
    CancelToken, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

const ST_CHARS: &[&str] = &[
    "st_bd", "st_ev", "st_bs", "st_bt", "st_bt0", "st_d", "st_o", "st_s", "st_t", "st_t0",
    "st_ver", "st_id", "st_enter", "st_enexp", "st_envn", "st_ennl", "st_exit", "st_exexp",
    "st_exvn", "st_exnl", "st_orig", "st_orexp", "st_orvn", "st_ornl", "st_ifexp", "st_w", "st_wv",
    "st_wt", "st_show",
];

// ---------------------------------------------------------------------------------------------
// stset
// ---------------------------------------------------------------------------------------------

/// Expression part of `origin()`, `enter()`, `exit()`: missing (`.`), constant, numeric variable,
/// or general Stata numeric expression (e.g. `y(1949)`, `mdy(1,1,1950)`, `tv + 2`).
#[derive(Debug, Clone)]
enum StTimeExpr {
    Missing,
    Num(f64),
    Var(String),
    Expr(crate::runtime::expr::Expr),
    /// The value in each row of an expression that counts rows, see [`counted_times`].
    Values(Vec<Option<f64>>),
}

/// Full specification of `origin()`, `enter()`, or `exit()`.
#[derive(Debug, Clone)]
enum StTimeSpec {
    /// `origin(min)` — global `min(time) - 1` (or `min(time0)` when `time0()` is given).
    Min,
    /// `exit(failure)` — explicit default: subject leaves at first failure.
    Failure,
    /// `[var==numlist] [time exp]` (or bare `var`, equivalent to `time var`).
    EventOrTime {
        event: Option<(String, Vec<StataNum>, String)>,
        time_expr: Option<(StTimeExpr, String)>,
    },
}

fn is_simple_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .enumerate()
            .all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit()))
}

fn parse_stata_missing_literal(s: &str) -> Option<StataMissing> {
    if s == "." {
        return Some(StataMissing::Dot);
    }
    let bytes = s.as_bytes();
    if bytes.len() == 2 && bytes[0] == b'.' && bytes[1].is_ascii_lowercase() {
        return Some(StataMissing::ALL[1 + usize::from(bytes[1] - b'a')]);
    }
    None
}

fn is_stata_missing_literal(s: &str) -> bool {
    parse_stata_missing_literal(s).is_some()
}

fn is_st_var_token(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || matches!(c, '_' | '*' | '?' | '~'))
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '*' | '?' | '~'))
}

/// Resolve a single numeric variable strictly (disallowing `*`, `?`, `~` wildcards, which fail
/// with `r(198)` — matching Stata 19.5 for `stset` weight variables and `time <exp>` variables).
fn require_numeric_var_strict(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    if raw.contains('~') || raw.contains('*') || raw.contains('?') {
        return Err(SessionError::runtime(198, format!("invalid syntax: {raw}")));
    }
    let matches = crate::commands::resolve_varlist(session.dataset(), raw, false)?;
    if matches.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let resolved = matches
        .into_iter()
        .next()
        .ok_or_else(|| SessionError::runtime(111, format!("variable {raw} not found")))?;
    let var = session
        .dataset()
        .variable(&resolved)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {resolved} not found")))?;
    if !var.storage_type().is_numeric() {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    Ok(resolved)
}

/// Resolve a single variable (numeric or string) allowing Stata varlist wildcards (`*`, `?`, `~`),
/// rejecting mixed `~` with `*`/`?` as `r(198)`, ambiguous `~` as `r(111)`, and multi-match `*`/`?`
/// as `r(103)`.
fn require_any_var_wildcard(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    if raw.contains('~') && (raw.contains('*') || raw.contains('?')) {
        return Err(SessionError::runtime(198, format!("invalid syntax: {raw}")));
    }
    let matches = if raw.contains('~') {
        let pat = raw.replace('~', "*");
        let ms = crate::commands::resolve_varlist(session.dataset(), &pat, false)?;
        if ms.len() != 1 {
            return Err(SessionError::runtime(
                111,
                format!("ambiguous abbreviation {raw}"),
            ));
        }
        ms
    } else {
        let ms = crate::commands::resolve_varlist(session.dataset(), raw, false)?;
        if ms.len() > 1 {
            return Err(SessionError::runtime(103, "too many variables specified"));
        }
        ms
    };
    matches
        .into_iter()
        .next()
        .ok_or_else(|| SessionError::runtime(111, format!("variable {raw} not found")))
}

/// Resolve a single numeric variable allowing Stata varlist wildcards (`*`, `?`, `~`), rejecting
/// mixed `~` with `*`/`?` as `r(198)` (matching black-box Stata 19.5 in `stset`, `stcox`, `streg`).
fn require_numeric_var_wildcard(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    let resolved = require_any_var_wildcard(session, raw)?;
    let var = session
        .dataset()
        .variable(&resolved)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {resolved} not found")))?;
    if !var.storage_type().is_numeric() {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    Ok(resolved)
}

/// The name in `x`, `(x)` or `( x )`. Black-box Stata 19.5: `((x))` is r(101).
fn without_parentheses(text: &str) -> Result<&str, SessionError> {
    let inside = text.strip_prefix('(').and_then(|t| t.strip_suffix(')'));
    let name = inside.unwrap_or(text).trim();
    match name.contains('(') {
        true => Err(SessionError::runtime(101, format!("{text} not allowed"))),
        false => Ok(name),
    }
}

/// The variable that the weight of `stset` names, or `None` for `[pw = 1]`.
///
/// Black-box Stata 19.5: the text must be right as an expression of names that exist, and then as a
/// list of one numeric variable. So `w*2` is no product. It finds `w2`, if there is a `w`, too.
pub(crate) fn weight_variable(
    session: &StataSession,
    text: &str,
) -> Result<Option<String>, SessionError> {
    let text = text.trim();
    if text == "1" {
        return Ok(None);
    }
    let invalid = |rc| SessionError::runtime(rc, format!("the weight must be a variable: {text}"));
    if text.matches('(').count() != text.matches(')').count() {
        return Err(invalid(132));
    }
    let name = without_parentheses(text)?;
    if name.contains(['[', '.']) {
        return Err(invalid(101));
    }
    let in_list = |c: char| c.is_alphanumeric() || "_*-".contains(c);
    let number = !name.contains('*') && name.starts_with(|c: char| "-0123456789".contains(c));
    let list = name.strip_prefix('~').unwrap_or(name);
    if let Some(end) = list.find(|c| !in_list(c)).or(number.then_some(0)) {
        // The names before an operator come first.
        if end > 0 && !number && !list[end..].starts_with(['?', '~']) {
            require_any_var_wildcard(session, &list[..end])?;
        }
        return Err(invalid(198));
    }
    let checked = crate::runtime::expr::parse_expr(name).map_err(|_| invalid(198))?;
    if session.dataset().n_obs() > 0
        && crate::runtime::expr::eval_expr(&checked, session, Some(0))?.is_string()
    {
        return Err(invalid(109));
    }
    require_numeric_var_wildcard(session, name).map(Some)
}

const ST_MAX_NUMLIST: usize = 2_500;

/// Parse a Stata event numlist (`3/1`, `2(1)1`, `1(-1)3`, `1[1]3`, `1 2 to 3`, `1 2 : 4`,
/// `1 2 to 4 6 to 8`, `5/1 0`, `1,3`, `1,`, `.`, `.a`–`.z`, `.1(.1).5`, `1 / 3`) via the core
/// `control_flow::visit_numlist` parser and return `(values, canonical_text)`.
fn parse_st_numlist(raw: &str) -> Result<(Vec<StataNum>, String), SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::runtime(
            122,
            "invalid numlist has too few elements",
        ));
    }
    let mut out: Vec<StataNum> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    crate::runtime::control_flow::visit_numlist(trimmed, ST_MAX_NUMLIST, &mut |item| {
        match item {
            crate::runtime::control_flow::NumlistItem::Num(v) => {
                let s = crate::runtime::expr_ext::format_display(StataNum::Finite(v), "%15.0g")
                    .map_or_else(|| fmt_stata_origin(v), |t| t.trim().to_string());
                let canon = s.parse::<f64>().unwrap_or(v);
                out.push(StataNum::Finite(if canon == 0.0 { 0.0 } else { canon }));
                labels.push(s);
            }
            crate::runtime::control_flow::NumlistItem::Missing(code) => {
                let m = StataMissing::ALL
                    .get(code as usize)
                    .copied()
                    .unwrap_or(StataMissing::Dot);
                out.push(StataNum::Missing(m));
                labels.push(m.as_str().to_string());
            }
        }
        Ok(())
    })?;
    if out.is_empty() {
        return Err(SessionError::runtime(
            122,
            "invalid numlist has too few elements",
        ));
    }
    Ok((out, labels.join(" ")))
}

/// Validate Stata's unary-plus rule in `stset` `time <exp>` expressions and return a
/// parser-friendly string (stripping valid unary `+` before numeric literals while keeping
/// binary `+` intact).
///
/// Black-box Stata 19.5:
/// - `+3`, `+ 3`, `+.5`, `+1+ov` -> valid (`rc = 0`, preserving original `st_orexp`)
/// - `+ov`, `-+ov`, `(+ov)`, `+.`, `+.a`, `ov+ +3`, `ov++3`, `3 + +(ov)` -> `r(198)`
/// - `+(3)`, `+(ov)`, `+abs(ov)` -> `r(133)` ("unknown function +()")
fn validate_and_strip_unary_plus(s: &str, what: &str) -> Result<String, SessionError> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut expect_operand = true;
    let mut prev_was_plus = false;
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '"' {
            out.push(ch);
            i += 1;
            while i < chars.len() {
                out.push(chars[i]);
                let end = chars[i] == '"';
                i += 1;
                if end {
                    break;
                }
            }
            expect_operand = false;
            prev_was_plus = false;
            continue;
        }
        if ch.is_ascii_whitespace() {
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '+' && expect_operand {
            if prev_was_plus {
                return Err(SessionError::syntax(format!("{what}({s}) invalid")));
            }
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_whitespace() {
                j += 1;
            }
            match chars.get(j).copied() {
                Some('0'..='9') => {
                    // Valid signed numeric literal (`+3`, `+ 3`, `+1+ov`).
                    i += 1;
                    continue;
                }
                Some('.') if chars.get(j + 1).is_some_and(char::is_ascii_digit) => {
                    // Valid signed decimal literal (`+.5`); `+.` and `+.a` fall through to r(198).
                    i += 1;
                    continue;
                }
                Some('(') => {
                    return Err(SessionError::runtime(133, "unknown function +()"));
                }
                Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                    let mut k = j;
                    while k < chars.len() && (chars[k].is_ascii_alphanumeric() || chars[k] == '_') {
                        k += 1;
                    }
                    if chars.get(k) == Some(&'(') {
                        return Err(SessionError::runtime(133, "unknown function"));
                    }
                    return Err(SessionError::syntax(format!("{what}({s}) invalid")));
                }
                _ => {
                    return Err(SessionError::syntax(format!("{what}({s}) invalid")));
                }
            }
        }
        out.push(ch);
        prev_was_plus = ch == '+';
        expect_operand = matches!(
            ch,
            '(' | ',' | '+' | '-' | '*' | '/' | '^' | '=' | '<' | '>' | '!' | '~' | '&' | '|'
        );
        i += 1;
    }
    Ok(out)
}

fn parse_st_time_expr(
    session: &StataSession,
    body: &str,
    what: &str,
) -> Result<(StTimeExpr, String), SessionError> {
    let body = body.trim();
    if body.is_empty() {
        return Err(SessionError::syntax(format!("{what}({body}) invalid")));
    }
    let norm = body.split_whitespace().collect::<Vec<_>>().join(" ");
    let eval_src = validate_and_strip_unary_plus(&norm, what)?;
    let eval_trim = eval_src.trim();
    if is_stata_missing_literal(eval_trim) {
        return Ok((StTimeExpr::Missing, norm));
    }
    if let Ok(v) = eval_trim.parse::<f64>() {
        return Ok((StTimeExpr::Num(v), norm));
    }
    // `_n`, `_N`, `_pi`, `_cons` and the names of scalars are expressions.
    let scalar = (session.scalars().get(eval_trim))
        .filter(|_| crate::commands::resolve_varlist(session.dataset(), eval_trim, false).is_err());
    if let Some(StataScalar::String(_)) = scalar {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    let is_value = scalar.is_some() || matches!(eval_trim, "_n" | "_N" | "_pi" | "_cons");
    if is_simple_ident(eval_trim) && !is_value {
        let var = require_numeric_var_strict(session, eval_trim)?;
        return Ok((StTimeExpr::Var(var), norm));
    }
    let ast = crate::runtime::expr::parse_expr(eval_trim).map_err(|_| {
        // Black-box Stata 19.5: an operator without its right side, `time x*` too, is r(111).
        let open = eval_trim.len() > 1 && eval_trim.ends_with(['*', '/', '+', '-', '^']);
        SessionError::runtime(
            if open { 111 } else { 198 },
            format!("{what}({body}) invalid"),
        )
    })?;
    // Validate expression variable references and numeric return type up front (even if `if`
    // excludes all rows).
    if session.dataset().n_obs() > 0 {
        match crate::runtime::expr::eval_expr(&ast, session, Some(0))? {
            StataValue::Numeric(_) => {}
            _ => return Err(SessionError::runtime(109, "type mismatch")),
        }
    }
    Ok((StTimeExpr::Expr(ast), norm))
}

/// Split `<numlist> [time <exp>]` after `var==` on the first lowercase `time` keyword (`t`..`time`).
/// Black-box Stata 19.5: `origin(ev==1 time)` with an empty trailing `time` omits `time_expr`.
fn split_event_numlist_and_time(after_eq: &str) -> (&str, Option<&str>) {
    let bytes = after_eq.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if start == i {
            break;
        }
        let tok = &after_eq[start..i];
        if abbrev(tok, "time", 1) {
            let nl_part = after_eq[..start].trim();
            let time_part = after_eq[i..].trim();
            return (nl_part, (!time_part.is_empty()).then_some(time_part));
        }
    }
    (after_eq.trim(), None)
}

fn parse_st_time_spec(
    session: &StataSession,
    raw: &str,
    what: &str,
) -> Result<Option<StTimeSpec>, SessionError> {
    let t = raw.trim();
    // Black-box Stata 19.5: bare `origin(.)` / `enter(.)` / `exit(.)` clears the spec cleanly.
    if t == "." {
        return Ok(None);
    }
    // Black-box Stata 19.5: keywords `min`, `failure`, and `time` are case-sensitive (`MIN`,
    // `FAILURE` resolve as variable names -> r(111); `TIME 3` -> r(198)).
    if what == "origin" && t == "min" {
        return Ok(Some(StTimeSpec::Min));
    }
    if what == "exit" && t == "failure" {
        return Ok(Some(StTimeSpec::Failure));
    }
    // Leading lowercase `time <exp>` (abbreviated down to 1 char `t`..`time`), taking care not to
    // swallow an event test like `t == 1` where `t` is a variable name followed by `=` / `==`.
    if let Some((head, rest)) = t.split_once(char::is_whitespace)
        && abbrev(head, "time", 1)
        && !rest.trim_start().starts_with('=')
    {
        let (expr, text) = parse_st_time_expr(session, rest, what)?;
        return Ok(Some(StTimeSpec::EventOrTime {
            event: None,
            time_expr: Some((expr, text)),
        }));
    }
    // Event syntax `<var> [ws] (=|==) [ws] [=]<numlist> [time <exp>]`:
    // Black-box Stata 19.5 accepts `=`, `==`, `= =1`, `===1`, ` ===1`, `== =1` (extra `=` glued
    // to the numlist, rejecting space after the extra `=`: `ev=== 1`, `ev = = 1` -> r(198)),
    // plus `(ev)==1` and variable wildcards (`un~==2`, `un*==2`, `un?q==2`).
    if let Some(eq_pos) = t.find('=') {
        let prev_byte = eq_pos.checked_sub(1).and_then(|i| t.as_bytes().get(i));
        if matches!(prev_byte, Some(b'!' | b'<' | b'>')) {
            return Err(SessionError::syntax(format!("{what}({raw}) invalid")));
        }
        let lhs_raw = &t[..eq_pos];
        let mut var_raw = lhs_raw.trim();
        if let Some(inner) = var_raw.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
            && !inner.is_empty()
            && inner == inner.trim()
        {
            var_raw = inner;
        }
        let after_first = &t[eq_pos + 1..];
        let after_op = after_first.strip_prefix('=').unwrap_or(after_first);
        let rest_after_ws = after_op.trim_start();
        let after_eq = if let Some(rest_extra) = rest_after_ws.strip_prefix('=') {
            if rest_extra.is_empty()
                || rest_extra.starts_with(char::is_whitespace)
                || rest_extra.starts_with('=')
            {
                return Err(SessionError::syntax(format!("{what}({raw}) invalid")));
            }
            rest_extra
        } else {
            rest_after_ws
        };
        if !is_st_var_token(var_raw) {
            return Err(SessionError::syntax(format!("{what}({raw}) invalid")));
        }
        let var = require_numeric_var_wildcard(session, var_raw)?;
        let (nl_raw, time_part) = split_event_numlist_and_time(after_eq);
        if nl_raw.is_empty() {
            return Err(SessionError::runtime(
                122,
                "invalid numlist has too few elements",
            ));
        }
        let (nums, nl_text) = parse_st_numlist(nl_raw)?;
        let time_expr = match time_part {
            Some(tp) => Some(parse_st_time_expr(session, tp, what)?),
            None => None,
        };
        return Ok(Some(StTimeSpec::EventOrTime {
            event: Some((var, nums, nl_text)),
            time_expr,
        }));
    }
    // Without `time ` prefix or `==`: bare numeric literals and multi-token expressions are
    // syntax errors (`r(198)`); a bare identifier or single tight `(var)` resolves as a numeric
    // variable (`time <var>`), while `((var))` is `r(101)` and `( var )` is `r(198)` in Stata 19.5.
    if t.parse::<f64>().is_ok() {
        return Err(SessionError::syntax(format!("{what}({raw}) invalid")));
    }
    if let Some(inner) = t.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
        if inner.starts_with('(') && inner.ends_with(')') {
            return Err(SessionError::runtime(
                101,
                format!("{what}({raw}) not allowed"),
            ));
        }
        if inner == inner.trim() && is_st_var_token(inner) {
            let var = require_numeric_var_wildcard(session, inner)?;
            return Ok(Some(StTimeSpec::EventOrTime {
                event: None,
                time_expr: Some((StTimeExpr::Var(var.clone()), var)),
            }));
        }
        return Err(SessionError::syntax(format!("{what}({raw}) invalid")));
    }
    if is_st_var_token(t) {
        let var = require_numeric_var_wildcard(session, t)?;
        return Ok(Some(StTimeSpec::EventOrTime {
            event: None,
            time_expr: Some((StTimeExpr::Var(var.clone()), var)),
        }));
    }
    Err(SessionError::syntax(format!("{what}({raw}) invalid")))
}

impl StTimeExpr {
    /// The time in every one of the `wanted` rows, or `None` if it has to be computed row by row.
    fn values(&self, session: &StataSession, wanted: &[bool]) -> Option<TimeValues> {
        Some(match self {
            Self::Missing => TimeValues::Same(None),
            Self::Num(v) => TimeValues::Same(Some(*v)),
            Self::Var(name) => TimeValues::Each(column(session, name).values_or_nan(wanted)),
            Self::Values(values) => {
                let or_nan = |value: &Option<f64>| value.unwrap_or(f64::NAN);
                TimeValues::Each(values.iter().map(or_nan).collect())
            }
            Self::Expr(expr) => {
                let values = crate::runtime::expr::eval_numeric_bound(expr, session)?;
                let or_nan = |value: StataNum| value.finite().unwrap_or(f64::NAN);
                TimeValues::Each(values.into_iter().map(or_nan).collect())
            }
        })
    }
}

/// The data of a variable that the options of the command have found.
fn column<'a>(session: &'a StataSession, name: &str) -> &'a ColumnData {
    let var = session.dataset().variable(name);
    var.expect("a variable that was found").data()
}

/// The `wanted` rows in which `name` has one of the `values`, which may be missing ones.
fn rows_with(
    session: &StataSession,
    name: &str,
    values: &[StataNum],
    wanted: &[bool],
) -> Vec<bool> {
    let cells = column(session, name);
    let has = |row: usize| {
        cells
            .get_num(row)
            .is_some_and(|cell| values.contains(&cell))
    };
    let rows = wanted.iter().enumerate();
    rows.map(|(row, &on)| on && has(row)).collect()
}

/// What `origin()`, `enter()` and `exit()` say about the `wanted` rows.
fn moments(
    session: &StataSession,
    options: [Option<&StTimeSpec>; 3],
    wanted: &[bool],
) -> Result<[Option<Moments>; 3], SessionError> {
    let mut by_row: Vec<(usize, &crate::runtime::expr::Expr)> = Vec::new();
    let mut moments = [None, None, None];
    for (place, option) in options.into_iter().enumerate() {
        let Some(option) = option else {
            continue;
        };
        let (event, time) = match option {
            StTimeSpec::Min | StTimeSpec::Failure => (None, None),
            StTimeSpec::EventOrTime { event, time_expr } => (event.as_ref(), time_expr.as_ref()),
        };
        let event = event.map(|(name, values, _)| rows_with(session, name, values, wanted));
        let time = match time {
            None => TimeValues::Same(None),
            Some((time, _)) => time.values(session, wanted).unwrap_or_else(|| {
                if let StTimeExpr::Expr(expr) = time {
                    by_row.push((place, expr));
                }
                TimeValues::Each(vec![f64::NAN; wanted.len()])
            }),
        };
        moments[place] = Some(Moments { event, time });
    }
    if by_row.is_empty() {
        return Ok(moments);
    }
    // These may draw random numbers: all options of a row before the next row.
    for row in (0..wanted.len()).filter(|&row| wanted[row]) {
        for &(place, expr) in &by_row {
            let value = match crate::runtime::expr::eval_expr(expr, session, Some(row))? {
                StataValue::Numeric(value) => value,
                _ => return Err(SessionError::runtime(109, "type mismatch")),
            };
            if let (StataNum::Finite(value), Some(moments)) = (value, &mut moments[place])
                && let TimeValues::Each(times) = &mut moments.time
            {
                times[row] = value;
            }
        }
    }
    Ok(moments)
}

impl StTimeSpec {
    /// Format `(full_char, exp_char, event_var_and_nl)` for `_dta[st_orig|st_enter|st_exit]`,
    /// `_dta[st_orexp|st_enexp|st_exexp]`, and `_dta[st_orvn/nl|st_envn/nl|st_exvn/nl]`.
    fn format_chars(&self) -> (Option<String>, Option<String>, Option<(String, String)>) {
        match self {
            Self::Min => (Some("min".to_string()), None, None),
            Self::Failure => (None, None, None),
            Self::EventOrTime { event, time_expr } => {
                let ev_pair = event.as_ref().map(|(v, _, nl)| (v.clone(), nl.clone()));
                match (event, time_expr) {
                    (Some((v, _, nl)), None) => (Some(format!("{v}=={nl}")), None, ev_pair),
                    (None, Some((_, et))) => (Some(format!("time {et}")), Some(et.clone()), None),
                    (Some((v, _, nl)), Some((_, et))) => (
                        Some(format!("{v}=={nl} time {et}")),
                        Some(et.clone()),
                        ev_pair,
                    ),
                    (None, None) => (None, None, None),
                }
            }
        }
    }
}

/// The values of a time expression in which the place of a row matters (`_n`, `_N`, `x[...]`,
/// `sum()`). Black-box Stata 19.5: with `id()` it sees the rows of a subject that are in the `if`
/// sample with a time, in the order of time.
fn counted_times(
    session: &mut StataSession,
    expr: &crate::runtime::expr::Expr,
    timevar: &str,
    id: Option<&str>,
    sample: &[bool],
) -> Result<Vec<Option<f64>>, SessionError> {
    use crate::runtime::expr::{
        BoundEvalCtx, BoundNumExpr, ByGroupContext, RunningSumState, eval_expr,
    };
    let n = sample.len();
    let mut order: Vec<usize> = (0..n).collect();
    let mut unsorted = None;
    if let Some(id) = id {
        let mut subjects: BTreeMap<Option<CellKey>, Vec<usize>> = BTreeMap::new();
        for (row, used) in sample.iter().enumerate() {
            let key = cell_key(session, id, row).filter(|_| *used);
            subjects.entry(key).or_default().push(row);
        }
        order.clear();
        let mut starts = Vec::new();
        for rows in subjects.values_mut() {
            rows.sort_by(|&a, &b| {
                let time = |row| num_at(session, timevar, row).unwrap_or(f64::INFINITY);
                time(a).total_cmp(&time(b))
            });
            starts.push(order.len());
            order.append(rows);
        }
        let context = ByGroupContext::from_group_starts(vec![id.to_string()], n, &starts)?;
        let mut sorted = session.dataset().clone();
        sorted.permute_rows(&order)?;
        let data = std::mem::replace(session.dataset_mut(), sorted);
        unsorted = Some((data, session.set_by_group_context(Some(context))));
    }
    let bound = BoundNumExpr::compile_with_running_sum(expr, session, None, false);
    let context = BoundEvalCtx::from_session(session);
    let mut sums = vec![RunningSumState::default(); bound.as_ref().map_or(0, |bound| bound.1)];
    crate::runtime::expr_ext::reset_running_sums();
    let values: Result<Vec<StataNum>, SessionError> = (order.iter().enumerate())
        .map(|(row, &source)| match (&bound, sample[source]) {
            (_, false) => Ok(StataNum::Missing(StataMissing::Dot)),
            (Some((bound, _)), _) => {
                Ok(bound.eval_with_state(&context, None, Some(&mut sums), row))
            }
            (None, _) => eval_expr(expr, session, Some(row))?.as_num(),
        })
        .collect();
    if let Some((data, context)) = unsorted {
        *session.dataset_mut() = data;
        session.set_by_group_context(context);
    }
    let mut out = vec![None; n];
    for (value, row) in values?.into_iter().zip(order) {
        out[row] = match value {
            StataNum::Finite(v) if v.is_finite() => Some(v),
            _ => None,
        };
    }
    Ok(out)
}

fn fmt_stata_origin(v: f64) -> String {
    let s = fmt_value(v);
    if let Some(rest) = s.strip_prefix("0.") {
        format!(".{rest}")
    } else if let Some(rest) = s.strip_prefix("-0.") {
        format!("-.{rest}")
    } else {
        s
    }
}

fn combine_start_time(ev: Option<f64>, tm: Option<f64>) -> Option<f64> {
    match (ev, tm) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

fn combine_exit_time(ev: Option<f64>, tm: Option<f64>) -> Option<f64> {
    match (ev, tm) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn num_at(session: &StataSession, var: &str, row: usize) -> Option<f64> {
    number_of(data_of(session, var), row)
}

/// The data of a variable, for [`number_of`] in a loop over rows.
fn data_of<'a>(session: &'a StataSession, var: &str) -> Option<&'a ColumnData> {
    session.dataset().variable(var).map(StataVariable::data)
}

/// A number, `None` where it is missing or there is no such variable.
fn number_of(data: Option<&ColumnData>, row: usize) -> Option<f64> {
    match data?.get_num(row) {
        Some(StataNum::Finite(v)) => Some(v),
        _ => None,
    }
}

/// Exact grouping key of one stored cell: the canonical bit pattern of a finite number (`-0`
/// folded into `0`) or the exact bytes of a string. Missing numbers (`.`, `.a`–`.z`) and empty
/// strings have no key (black-box Stata 19.5: such `stset, id()` records and `stcox, strata()`
/// observations are excluded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CellKey {
    Num(u64),
    Bytes(Vec<u8>),
}

/// Numbers by value, then strings by their bytes.
impl Ord for CellKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => f64::from_bits(*a).total_cmp(&f64::from_bits(*b)),
            (Self::Bytes(a), Self::Bytes(b)) => a.cmp(b),
            (Self::Num(_), Self::Bytes(_)) => std::cmp::Ordering::Less,
            (Self::Bytes(_), Self::Num(_)) => std::cmp::Ordering::Greater,
        }
    }
}

impl PartialOrd for CellKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// One `predict` record after `stcox`.
struct CoxRecord {
    row: usize,
    t: f64,
    t0: f64,
    failed: bool,
    exp_xb: f64,
    weight: f64,
    strata: Vec<Option<CellKey>>,
}

pub(super) fn cell_key(session: &StataSession, var: &str, row: usize) -> Option<CellKey> {
    let value = session.dataset().variable(var)?.data().get(row)?;
    match value {
        StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() => {
            Some(CellKey::Num(if v == 0.0 { 0.0f64 } else { v }.to_bits()))
        }
        StataValue::Numeric(_) => None,
        StataValue::Str(text) => (!text.is_empty()).then(|| CellKey::Bytes(text.into_bytes())),
        StataValue::StrBytes(bytes) => (!bytes.is_empty()).then_some(CellKey::Bytes(bytes)),
        StataValue::StrL(v) => {
            let bytes = v.as_bytes().to_vec();
            (!bytes.is_empty()).then_some(CellKey::Bytes(bytes))
        }
    }
}

/// Group index of every row in `rows` by the exact stored cell of `var` (string bytes or
/// numeric bits), and the number of groups. No row may miss it (missing ids / cluster values are
/// already outside the estimation sample).
fn exact_groups(
    session: &StataSession,
    var: &str,
    rows: &[usize],
) -> Result<(Vec<usize>, usize), SessionError> {
    if session.dataset().variable(var).is_none() {
        return Err(SessionError::runtime(
            111,
            format!("variable {var} not found"),
        ));
    }
    let cells = column(session, var);
    if cells.has_any_missing() && rows.iter().any(|&row| is_missing(cells, row)) {
        let message = format!("{var} has missing values");
        return Err(SessionError::runtime(459, message));
    }
    let (groups, count) = crate::estimation::group_numbers::number_rows(cells, rows);
    Ok((
        groups.into_iter().map(|group| group as usize).collect(),
        count,
    ))
}

/// Smallest storage type that holds `values` exactly (integers: byte / int / long; else double).
fn compact_type(values: impl Iterator<Item = f64>) -> StataStorageType {
    let (mut low, mut high) = (0, 0);
    for value in values {
        // Whole numbers beyond 32 bits need a double, too.
        let whole = value as i32;
        if f64::from(whole) != value {
            return StataStorageType::Double;
        }
        (low, high) = (whole.min(low), whole.max(high));
    }
    if low >= -127 && high <= 100 {
        StataStorageType::Byte
    } else if low >= -32_767 && high <= 32_740 {
        StataStorageType::Int
    } else if low >= -2_147_483_647 && high <= 2_147_483_620 {
        StataStorageType::Long
    } else {
        StataStorageType::Double
    }
}

/// A column of the type that [`compact_type`] gives for `values`; not a number is missing.
fn compact_column(storage: StataStorageType, values: &[f64]) -> ColumnData {
    fn cells<P: PackedNum>(values: &[f64], cell: impl Fn(f64) -> P) -> PackedCol<P> {
        let cell = |&value: &f64| {
            if value.is_nan() {
                P::MISSING_DOT
            } else {
                cell(value)
            }
        };
        let has_missing = values.iter().any(|value| value.is_nan());
        PackedCol::from_vec_with_hint(values.iter().map(cell).collect(), Some(has_missing))
    }
    match storage {
        StataStorageType::Byte => {
            ColumnData::Byte(cells(values, |value| PackedByte::finite(value as i8)))
        }
        StataStorageType::Int => {
            ColumnData::Int(cells(values, |value| PackedInt::finite(value as i16)))
        }
        StataStorageType::Long => {
            ColumnData::Long(cells(values, |value| PackedLong::finite(value as i32)))
        }
        _ => crate::estimation::rolling::f64_to_column(StataStorageType::Double, values),
    }
}

/// 1 and 0 for each flag, missing without one.
fn flag_column(flags: impl Iterator<Item = Option<bool>>) -> ColumnData {
    let cell = |flag: Option<bool>| match flag {
        Some(flag) => PackedByte::finite(i8::from(flag)),
        None => PackedByte::MISSING_DOT,
    };
    ColumnData::Byte(PackedCol::from(flags.map(cell).collect::<Vec<_>>()))
}

/// `stset, id()` sorts by subject and time (`keys`), the rows out of the sample first, and then by
/// whether the record is used. `sorted` has the rows by these keys.
fn count_stset_sorts(
    session: &StataSession,
    sample: &[bool],
    keys: &[usize],
    sorted: &[usize],
    used: &[bool],
) {
    session.inner_sort_of_sample(sample, keys);
    let in_sample = sorted.iter().filter(|&&row| sample[row]);
    // The rows out of the sample, which are not used, come before these.
    if !in_sample.is_sorted_by_key(|&row| used[row]) {
        session.skip_sort(sorted.len());
    }
}

/// Adds a variable of `stset`.
fn add_st_variable(
    session: &mut StataSession,
    name: &str,
    column: ColumnData,
    label: &str,
) -> Result<(), SessionError> {
    let mut var = StataVariable::new(name, column);
    var.label = Some(label.to_string());
    // Black-box Stata 19.5: `_t` / `_t0` / `_origin` display as `%10.0g` whatever their storage type.
    if name == "_t" || name == "_t0" || name == "_origin" {
        var.display_format = "%10.0g".to_string();
    }
    session.dataset_mut().add_variable_unchecked_valid(var)
}

/// Checks the `weights` of `stset`, which are not a number where they are missing.
fn check_weights(
    kind: WeightKind,
    weights: &[f64],
    id: Option<&ColumnData>,
    usable: &[bool],
) -> Result<(), SessionError> {
    for &weight in weights.iter().filter(|weight| !weight.is_nan()) {
        if weight < 0.0 && kind != WeightKind::Importance {
            return Err(SessionError::runtime(402, "negative weights encountered"));
        }
        if weight.fract() != 0.0 && kind == WeightKind::Frequency {
            let message = "may not use noninteger frequency weights";
            return Err(SessionError::runtime(401, message));
        }
    }
    let Some(id) = id else {
        return Ok(());
    };
    // Black-box Stata 19.5: one weight for each subject, over the rows of `if` that have a time. A
    // missing weight counts as another one.
    let rows: Vec<usize> = (0..usable.len()).filter(|&row| usable[row]).collect();
    let (subjects, _) = crate::estimation::group_numbers::number_rows(id, &rows);
    let mut of_subject = Vec::new();
    for (&row, subject) in rows.iter().zip(subjects) {
        let weight = weights[row];
        if subject as usize == of_subject.len() {
            of_subject.push(weight);
        }
        let first = of_subject[subject as usize];
        if weight != first && !(weight.is_nan() && first.is_nan()) {
            let message = "weights must be the same in all records of a subject";
            return Err(SessionError::runtime(459, message));
        }
    }
    Ok(())
}

fn clear_st(session: &mut StataSession) -> Result<(), SessionError> {
    for v in ["_st", "_d", "_origin", "_t", "_t0"] {
        if session.dataset().variable(v).is_some() {
            session.dataset_mut().remove_variable(v)?;
        }
    }
    let ds = session.dataset_mut();
    ds.remove_characteristic("_dta", "_dta");
    for c in ST_CHARS {
        ds.remove_characteristic("_dta", c);
    }
    Ok(())
}

/// Execute `stset ...`.
#[allow(clippy::too_many_lines)]
pub fn exec_stset(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let opts = split_option_tokens(opts_raw);
    // Black-box Stata 19.5: no option may be given twice, but for `noshow` in `stset, noshow`, the
    // form without a time variable. That one knows only `clear`, `show` and `noshow`.
    let replay = main_raw.trim().is_empty();
    let names = [
        ("failure", 1),
        ("id", 2),
        ("origin", 1),
        ("enter", 2),
        ("exit", 2),
        ("scale", 2),
        ("noshow", 3),
        ("show", 1),
        ("time0", 4),
        ("clear", 5),
    ];
    let full = |opt: &OptionToken| {
        let lower = opt.name.to_ascii_lowercase();
        names
            .iter()
            .position(|&(name, min)| abbrev(&lower, name, min))
    };
    let mut seen = [false; 10];
    for opt in &opts {
        let name = full(opt).map(|k| names[k].0);
        let flag = matches!(name, Some("clear" | "show" | "noshow"));
        if replay && !flag || flag && opt.arg.is_some() {
            let message = format!("option {} not allowed", opt.name);
            return Err(SessionError::runtime(198, message));
        }
        let twice = full(opt).is_some_and(|k| std::mem::replace(&mut seen[k], true));
        if twice && !(replay && name == Some("noshow")) {
            let message = format!("option {} specified more than once", opt.name);
            return Err(SessionError::runtime(198, message));
        }
    }
    if replay {
        if session.dataset().characteristic("_dta", "_dta") != Some("st") {
            return Err(SessionError::runtime(119, "data not st"));
        }
        let [.., noshow, show, _, clear] = seen;
        if clear {
            return clear_st(session);
        }
        if noshow && show {
            return Err(SessionError::syntax(
                "options show and noshow may not be combined",
            ));
        }
        let ds = session.dataset_mut();
        if noshow {
            ds.set_characteristic("_dta", "st_show", "noshow");
        } else if show {
            ds.remove_characteristic("_dta", "st_show");
        }
        return Ok(());
    }
    let (body_no_wt, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    if let Some(w) = &weight
        && w.kind == WeightKind::Analytic
    {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }
    let (head, if_expr, in_range) = extract_if_in(&body_no_wt)?;
    if in_range.is_some() {
        return Err(SessionError::runtime(101, "in not allowed"));
    }
    let timevar_raw = head.trim();
    if timevar_raw.split_whitespace().count() != 1 {
        return Err(SessionError::syntax("stset requires one time variable"));
    }
    let timevar = require_numeric_var_wildcard(session, timevar_raw)?;
    let mut failure: Option<(String, Option<Vec<StataNum>>, String)> = None;
    let mut id: Option<String> = None;
    let mut origin: Option<StTimeSpec> = None;
    let mut enter: Option<StTimeSpec> = None;
    let mut exit: Option<StTimeSpec> = None;
    let mut scale = (1.0f64, "1".to_string());
    let mut saw_show = false;
    let mut saw_noshow = false;
    let mut time0_var: Option<String> = None;
    for opt in opts {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().unwrap_or("").trim().to_string();
        if abbrev(&lower, "failure", 1) {
            if arg.is_empty() {
                failure = None;
                continue;
            }
            let (var_raw, list) = match arg.split_once("==") {
                Some((v, l)) => (v.trim().to_string(), Some(l.trim().to_string())),
                None => match arg.split_once('=') {
                    Some((v, l)) => (v.trim().to_string(), Some(l.trim().to_string())),
                    None => (arg.clone(), None),
                },
            };
            if var_raw.split_whitespace().count() != 1 {
                return Err(SessionError::syntax(format!("failure({arg}) invalid")));
            }
            let var = require_numeric_var_wildcard(session, without_parentheses(&var_raw)?)?;
            let (nums, ev_text) = match &list {
                Some(l) => {
                    if l.is_empty() {
                        return Err(SessionError::runtime(
                            122,
                            "invalid numlist has too few elements",
                        ));
                    }
                    let (parsed, ev) = parse_st_numlist(l)?;
                    (Some(parsed), ev)
                }
                None => (None, String::new()),
            };
            failure = Some((var, nums, ev_text));
        } else if lower == "id" {
            if arg.is_empty() {
                id = None;
                continue;
            }
            let name = without_parentheses(&arg)?;
            if name.split_whitespace().count() > 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            let resolved = require_any_var_wildcard(session, name)?;
            id = Some(resolved);
        } else if abbrev(&lower, "origin", 1) {
            if arg.is_empty() {
                origin = None;
                continue;
            }
            origin = parse_st_time_spec(session, &arg, "origin")?;
        } else if abbrev(&lower, "enter", 2) {
            if arg.is_empty() {
                enter = None;
                continue;
            }
            enter = parse_st_time_spec(session, &arg, "enter")?;
        } else if abbrev(&lower, "exit", 2) {
            if arg.is_empty() {
                exit = None;
                continue;
            }
            exit = parse_st_time_spec(session, &arg, "exit")?;
        } else if abbrev(&lower, "scale", 2) {
            if arg.is_empty() {
                return Err(SessionError::syntax("scale() invalid"));
            }
            if is_stata_missing_literal(&arg) {
                scale = (f64::NAN, arg);
            } else {
                let v: f64 = arg
                    .parse()
                    .map_err(|_| SessionError::syntax(format!("scale({arg}) invalid")))?;
                scale = (v, arg);
            }
        } else if abbrev(&lower, "noshow", 3) {
            saw_noshow = true;
        } else if abbrev(&lower, "show", 1) {
            saw_show = true;
        } else if abbrev(&lower, "time0", 4) {
            if arg.is_empty() {
                time0_var = None;
                continue;
            }
            let name = without_parentheses(&arg)?;
            if name.split_whitespace().count() > 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            time0_var = Some(require_numeric_var_wildcard(session, name)?);
        } else if lower == "if"
            || lower == "ever"
            || lower == "never"
            || lower == "after"
            || abbrev(&lower, "before", 5)
        {
            return Err(SessionError::not_implemented(format!(
                "stset option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if saw_show && saw_noshow {
        return Err(SessionError::syntax(
            "options show and noshow may not be combined",
        ));
    }
    // Black-box Stata 19.5: `stset timevar, id(idvar)` without `failure()` is `_rc = 198`.
    if id.is_some() && failure.is_none() {
        return Err(SessionError::syntax(
            "failure() is required when id() is specified",
        ));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), None)?;
    let n_obs = session.dataset().n_obs();
    let weight = match &weight {
        Some(weight) => weight_variable(session, &weight.expr)?.map(|name| (weight.kind, name)),
        None => None,
    };
    let id_column = id.as_ref().map(|id| column(session, id));
    let time = column(session, &timevar).values_or_nan(&mask);
    let usable = Rows::usable(&time, id_column);
    let weights = weight
        .as_ref()
        .map(|(_, name)| column(session, name).values_or_nan(&mask));
    if let (Some((kind, _)), Some(weights)) = (&weight, &weights) {
        check_weights(*kind, weights, id_column, &usable)?;
    }
    let sample: Vec<bool> = time.iter().map(|time| !time.is_nan()).collect();
    for spec in [&mut origin, &mut enter, &mut exit].into_iter().flatten() {
        if let StTimeSpec::EventOrTime { time_expr, .. } = spec
            && let Some((expr, _)) = time_expr
            && let StTimeExpr::Expr(ast) = expr
            && crate::runtime::expr::expr_counts_rows(ast)
        {
            let values = counted_times(session, ast, &timevar, id.as_deref(), &sample)?;
            *expr = StTimeExpr::Values(values);
        }
    }
    let id_column = id.as_ref().map(|id| column(session, id));
    let time0 = (time0_var.as_ref()).map(|name| column(session, name).values_or_nan(&usable));
    let failed = match &failure {
        None => vec![true; n_obs],
        Some((name, Some(values), _)) => rows_with(session, name, values, &usable),
        Some((name, None, _)) => {
            let values = column(session, name).values_or_nan(&usable);
            values.iter().map(|v| !v.is_nan() && *v != 0.0).collect()
        }
    };
    let options = [&origin, &enter, &exit].map(Option::as_ref);
    let [origins, enters, exits] = moments(session, options, &usable)?;
    // Global `origin(min)` value over all usable records: `min(time0)` when `time0()` is given,
    // otherwise `min(time) - 1`.
    let least_origin = matches!(origin, Some(StTimeSpec::Min)).then(|| {
        let least = |times: &[f64]| {
            let times = times
                .iter()
                .zip(&usable)
                .filter(|(v, on)| **on && !v.is_nan());
            times.map(|(v, _)| *v).min_by(f64::total_cmp)
        };
        match &time0 {
            Some(time0) => least(time0),
            None => least(&time).map(|least| least - 1.0),
        }
    });
    let complete = (weights.is_some() || time0.is_some()).then(|| {
        let known = |values: &Option<Vec<f64>>, row: usize| {
            values.as_ref().is_none_or(|values| !values[row].is_nan())
        };
        let weighs = |row: usize| weights.as_ref().is_none_or(|weights| weights[row] != 0.0);
        let rows = 0..n_obs;
        rows.map(|row| known(&weights, row) && weighs(row) && known(&time0, row))
            .collect()
    });
    let rows = Rows {
        usable,
        complete,
        time,
        time0,
        failed,
        origin: origins,
        enter: enters,
        exit: exits,
        least_origin,
        leaves_at_failure: exit.is_none() || matches!(exit, Some(StTimeSpec::Failure)),
        scale: Some(scale.0).filter(|&scale| scale != 0.0 && scale.is_finite()),
    };
    let spells = match (&id, id_column) {
        (Some(id), Some(id_column)) => {
            let data = session.dataset();
            let keys = [id, &timevar].map(|name| data.variable_index(name));
            let keys: Vec<usize> = keys.into_iter().flatten().collect();
            let sorted = data.group_all_rows_sorted_with_threads(&keys, session.processors());
            let subjects = Subjects::new(sorted, id_column);
            let spells = rows.spells(Some(&subjects));
            let sorted = subjects.rows.row_order();
            count_stset_sorts(session, &mask, &keys, sorted, &spells.used);
            spells
        }
        _ => rows.spells(None),
    };
    let is_used = |row: &usize| spells.used[*row];
    let used_rows = || (0..n_obs).filter(is_used);
    clear_st(session)?;
    let used = flag_column(spells.used.iter().map(|&used| Some(used)));
    let label = "1 if record is to be used; 0 otherwise";
    add_st_variable(session, "_st", used, label)?;
    let rows = spells.used.iter().zip(&spells.failed);
    let failed = flag_column(rows.map(|(&used, &failed)| used.then_some(failed)));
    add_st_variable(session, "_d", failed, "1 if failure; 0 if censored")?;
    // Black-box Stata 19.5: when `origin()` is specified, if all usable (`_st == 1`) rows share a
    // single finite origin value `v0`, `_dta[st_o]` records `v0` and no `_origin` variable is
    // created; otherwise `_origin` is created between `_d` and `_t` and `_dta[st_o] = "_origin"`.
    let mut const_origin: Option<f64> = None;
    if origin.is_some() {
        let first = used_rows().next().and_then(|row| spells.origins[row]);
        const_origin = first.filter(|first| {
            first.is_finite() && used_rows().all(|row| spells.origins[row] == Some(*first))
        });
        if const_origin.is_none() {
            let storage = compact_type(spells.origins.iter().flatten().copied());
            let or_nan = |origin: &Option<f64>| origin.unwrap_or(f64::NAN);
            let origins: Vec<f64> = spells.origins.iter().map(or_nan).collect();
            let label = "Evaluated value of origin()";
            let column = compact_column(storage, &origins);
            add_st_variable(session, "_origin", column, label)?;
        }
    }
    for (name, times, label) in [
        ("_t", &spells.end, "Analysis time when record ends"),
        ("_t0", &spells.start, "Analysis time when record begins"),
    ] {
        let storage = compact_type(times.iter().copied().filter(|time| !time.is_nan()));
        add_st_variable(session, name, compact_column(storage, times), label)?;
    }
    {
        let ds = session.dataset_mut();
        ds.set_characteristic("_dta", "_dta", "st");
        if let Some((var, _, list)) = &failure {
            ds.set_characteristic("_dta", "st_bd", var.clone());
            if !list.is_empty() {
                ds.set_characteristic("_dta", "st_ev", list.clone());
            }
        }
        ds.set_characteristic("_dta", "st_bs", scale.1.clone());
        ds.set_characteristic("_dta", "st_bt", timevar.clone());
        if let Some(tv0) = &time0_var {
            ds.set_characteristic("_dta", "st_bt0", tv0.clone());
        }
        ds.set_characteristic("_dta", "st_d", "_d");
        ds.set_characteristic("_dta", "st_s", scale.1.clone());
        ds.set_characteristic("_dta", "st_t", "_t");
        ds.set_characteristic("_dta", "st_t0", "_t0");
        ds.set_characteristic("_dta", "st_ver", "2");
        if saw_noshow {
            ds.set_characteristic("_dta", "st_show", "noshow");
        }
        match &origin {
            Some(spec) => {
                let st_o = match const_origin {
                    Some(v) => fmt_stata_origin(v),
                    None => "_origin".to_string(),
                };
                ds.set_characteristic("_dta", "st_o", st_o);
                let (full_c, exp_c, ev_pair) = spec.format_chars();
                if let Some((vn, nl)) = ev_pair {
                    ds.set_characteristic("_dta", "st_orvn", vn);
                    ds.set_characteristic("_dta", "st_ornl", nl);
                }
                if let Some(ec) = exp_c {
                    ds.set_characteristic("_dta", "st_orexp", ec);
                }
                if let Some(fc) = full_c {
                    ds.set_characteristic("_dta", "st_orig", fc);
                }
            }
            None => ds.set_characteristic("_dta", "st_o", "0"),
        }
        if let Some(spec) = &enter {
            let (full_c, exp_c, ev_pair) = spec.format_chars();
            if let Some((vn, nl)) = ev_pair {
                ds.set_characteristic("_dta", "st_envn", vn);
                ds.set_characteristic("_dta", "st_ennl", nl);
            }
            if let Some(ec) = exp_c {
                ds.set_characteristic("_dta", "st_enexp", ec);
            }
            if let Some(fc) = full_c {
                ds.set_characteristic("_dta", "st_enter", fc);
            }
        }
        if let Some(spec) = &exit {
            let (full_c, exp_c, ev_pair) = spec.format_chars();
            if let Some((vn, nl)) = ev_pair {
                ds.set_characteristic("_dta", "st_exvn", vn);
                ds.set_characteristic("_dta", "st_exnl", nl);
            }
            if let Some(ec) = exp_c {
                ds.set_characteristic("_dta", "st_exexp", ec);
            }
            if let Some(fc) = full_c {
                ds.set_characteristic("_dta", "st_exit", fc);
            }
        }
        if let Some(idv) = &id {
            ds.set_characteristic("_dta", "st_id", idv.clone());
        }
        if let Some(e) = &if_expr {
            ds.set_characteristic("_dta", "st_ifexp", e.trim().to_string());
        }
        if let Some((wkind, wv_text)) = &weight {
            let wt_name = wkind.stata_name();
            ds.set_characteristic("_dta", "st_wt", wt_name);
            ds.set_characteristic("_dta", "st_w", format!("[{wt_name}={wv_text}]"));
            ds.set_characteristic("_dta", "st_wv", wv_text.clone());
        }
    }
    // r() of `summarize _t if _st`: Stata omits `r(mean)`/`r(min)`/`r(max)` when `N == 0`.
    let ends = || used_rows().map(|row| spells.end[row]);
    let summary: Vec<f64> = ends().filter(|end| !end.is_nan()).collect();
    let r = session.r_returns_mut();
    r.clear();
    let nn = summary.len() as f64;
    let sum: f64 = summary.iter().sum();
    r.set_scalar("N", StataScalar::Float(nn));
    r.set_scalar("sum_w", StataScalar::Float(nn));
    r.set_scalar("sum", StataScalar::Float(sum));
    if !summary.is_empty() {
        r.set_scalar("mean", StataScalar::Float(sum / nn));
        r.set_scalar(
            "min",
            StataScalar::Float(summary.iter().copied().fold(f64::INFINITY, f64::min)),
        );
        r.set_scalar(
            "max",
            StataScalar::Float(summary.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        );
    }
    let failure = |row: usize| if spells.failed[row] { 1.0 } else { 0.0 };
    let n_fail: f64 = used_rows().map(failure).sum();
    session.write_output_line(&format!(
        "{} obs; {} remaining, representing {} failures",
        n_obs,
        summary.len(),
        n_fail
    ));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// stdescribe / stdes
// ---------------------------------------------------------------------------------------------

/// Execute `stdescribe` / `stdes [if] [in] [, weight noshow show]`.
pub fn exec_stdes(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    if session.dataset().n_vars() == 0 {
        return Err(SessionError::runtime(119, "data not st"));
    }
    require_st(session)?;
    let (main_raw, opts_raw) = split_options(rest);
    let mut use_weight = false;
    let mut saw_noshow = false;
    let mut saw_show = false;
    for opt in split_option_tokens(opts_raw) {
        let name = opt.name.as_str();
        if opt.arg.is_some() {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
        if abbrev(name, "weight", 1) {
            if use_weight {
                return Err(SessionError::runtime(
                    198,
                    "option weight specified more than once",
                ));
            }
            use_weight = true;
        } else if abbrev(name, "noshow", 4) {
            if saw_noshow {
                return Err(SessionError::runtime(
                    198,
                    "option noshow specified more than once",
                ));
            }
            saw_noshow = true;
        } else if abbrev(name, "show", 2) {
            if saw_show {
                return Err(SessionError::runtime(
                    198,
                    "option show specified more than once",
                ));
            }
            saw_show = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if saw_show && saw_noshow {
        return Err(SessionError::syntax(
            "options show and noshow may not be combined",
        ));
    }
    let (body_no_wt, explicit_weight) = extract_weight_clause(main_raw)?;
    if explicit_weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (head, if_expr, in_range) = extract_if_in(&body_no_wt)?;
    if !head.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    if n_obs == 0 {
        return Err(SessionError::runtime(111, "no observations"));
    }
    for req in ["_st", "_t", "_t0", "_d"] {
        if session.dataset().variable(req).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {req} not found"),
            ));
        }
    }

    let st_id = session
        .dataset()
        .characteristic("_dta", "st_id")
        .map(str::to_string)
        .filter(|s| !s.is_empty());
    if let Some(idv) = &st_id
        && session.dataset().variable(idv).is_none()
    {
        return Err(SessionError::runtime(
            111,
            format!("variable {idv} not found"),
        ));
    }
    let st_wt = session
        .dataset()
        .characteristic("_dta", "st_wt")
        .map(str::to_string)
        .filter(|s| !s.is_empty());
    let st_wv = session
        .dataset()
        .characteristic("_dta", "st_wv")
        .map(str::to_string)
        .filter(|s| !s.is_empty());

    let row_weights: Option<Vec<f64>> = match &st_wv {
        Some(text) if use_weight && st_wt.is_some() => {
            let text = text.trim();
            let weights = match require_numeric_var_strict(session, text) {
                Ok(name) => column(session, &name).values_or_nan(&vec![true; n_obs]),
                Err(_) => {
                    let expr = crate::runtime::expr::parse_expr(text)?;
                    let weight = |row| {
                        let value = crate::runtime::expr::eval_expr(&expr, session, Some(row))?;
                        Ok(match value {
                            StataValue::Numeric(value) => value.finite().unwrap_or(f64::NAN),
                            _ => f64::NAN,
                        })
                    };
                    (0..n_obs)
                        .map(weight)
                        .collect::<Result<_, SessionError>>()?
                }
            };
            let used = column(session, "_st").values_or_nan(&mask);
            let is_negative = |row: usize| mask[row] && used[row] != 0.0 && weights[row] < 0.0;
            if (0..n_obs).any(is_negative) {
                return Err(SessionError::runtime(402, "negative weights encountered"));
            }
            Some(weights)
        }
        _ => None,
    };
    let id_column = st_id.as_ref().map(|id| column(session, id));
    let weights = row_weights.as_deref();
    let records = described_records(session.dataset(), &mask, id_column, weights);
    let found = describe(&records, id_column);
    let (n_sub, n_total, n_fail) = (found.subjects, found.records, found.failures);
    let tr_total = found.at_risk;
    let (s_n, s_tr, s_f) = (
        found.record_spread,
        found.at_risk_spread,
        found.failure_spread,
    );

    let set_opt = |r: &mut crate::session::ReturnStore, name: &str, val: Option<f64>| {
        let sc = match val {
            Some(v) if v.is_finite() => StataScalar::Float(v),
            _ => StataScalar::Missing(StataMissing::Dot),
        };
        r.set_scalar(name, sc);
    };
    let set_quad = |r: &mut crate::session::ReturnStore, prefix: &str, s: Option<Spread>| {
        set_opt(r, &format!("{prefix}_min"), s.map(|x| x.0));
        set_opt(r, &format!("{prefix}_mean"), s.map(|x| x.1));
        set_opt(r, &format!("{prefix}_med"), s.map(|x| x.2));
        set_opt(r, &format!("{prefix}_max"), s.map(|x| x.3));
    };

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N_sub", StataScalar::Float(n_sub));
    r.set_scalar("N_total", StataScalar::Float(n_total));
    set_quad(r, "N", s_n);
    set_quad(r, "t0", found.start_spread);
    set_quad(r, "t1", found.end_spread);
    r.set_scalar("N_gap", StataScalar::Float(found.with_gap));
    r.set_scalar("gap", StataScalar::Float(found.gap));
    set_quad(r, "gap", found.gap_spread);
    r.set_scalar("tr", StataScalar::Float(tr_total));
    set_quad(r, "tr", s_tr);
    r.set_scalar("N_fail", StataScalar::Float(n_fail));
    set_quad(r, "f", s_f);

    if session.output_enabled() {
        let fmt_cell = |v: Option<f64>| match v {
            Some(x) if x.is_finite() => format!("{x:9.4}"),
            _ => "        .".to_string(),
        };
        session.write_output_line(
            "Category                   total        mean         min     median        max",
        );
        session.write_output_line(&format!("Number of subjects    {:10.4}", n_sub));
        session.write_output_line(&format!(
            "Number of records     {:10.4}   {}  {}  {}  {}",
            n_total,
            fmt_cell(s_n.map(|x| x.1)),
            fmt_cell(s_n.map(|x| x.0)),
            fmt_cell(s_n.map(|x| x.2)),
            fmt_cell(s_n.map(|x| x.3)),
        ));
        session.write_output_line(&format!(
            "Time at risk          {:10.4}   {}  {}  {}  {}",
            tr_total,
            fmt_cell(s_tr.map(|x| x.1)),
            fmt_cell(s_tr.map(|x| x.0)),
            fmt_cell(s_tr.map(|x| x.2)),
            fmt_cell(s_tr.map(|x| x.3)),
        ));
        session.write_output_line(&format!(
            "Failures              {:10.4}   {}  {}  {}  {}",
            n_fail,
            fmt_cell(s_f.map(|x| x.1)),
            fmt_cell(s_f.map(|x| x.0)),
            fmt_cell(s_f.map(|x| x.2)),
            fmt_cell(s_f.map(|x| x.3)),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// stcox
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ties {
    Breslow,
    Efron,
}

struct CoxProblem {
    x: Vec<f64>,
    p_main: usize,
    x_tvc: Vec<f64>,
    p_tvc: usize,
    tvc_g_by_time: HashMap<u64, f64>,
    t0: Vec<f64>,
    t: Vec<f64>,
    d: Vec<bool>,
    w: Vec<f64>,
    off: Vec<f64>,
    strata: Vec<usize>,
    ties: Ties,
    sweep: SweepState,
    threads: usize,
}

/// Samples of up to this many records are scanned at every failure time, which costs nothing.
const SMALL: usize = 30;

/// Largest range of the linear predictors in a fit whose risk sets are summed in one pass. A wider one
/// (hazard ratios of `e^30`) means that a coefficient runs off to infinity.
const MAX_SPREAD: f64 = 30.0;

/// How a [`CoxProblem`] sums over its risk sets.
#[derive(Default)]
struct SweepState {
    /// Failure times and risk sets per stratum, built on first use.
    plans: std::cell::OnceCell<Vec<(Vec<FailTime>, RiskPlan)>>,
    /// Scan all records at every failure time instead; see [`CoxProblem::is_delicate`].
    off: std::cell::Cell<bool>,
    /// The records in the order in which [`CoxProblem::evaluate_plain`] adds them; by default that of
    /// the data.
    order: Option<Vec<usize>>,
}

/// Running sums in doubles, with their rounding errors on the side if `exact`.
struct RiskTotals {
    total: Vec<f64>,
    lost: Vec<f64>,
    exact: bool,
}

impl RiskTotals {
    fn new(p: usize, exact: bool) -> Self {
        let zero = vec![0.0; 1 + p + p * (p + 1) / 2];
        Self {
            total: zero.clone(),
            lost: zero,
            exact,
        }
    }

    fn add(&mut self, k: usize, v: f64) {
        let total = self.total[k];
        let sum = total + v;
        if self.exact {
            let up = sum - total;
            self.lost[k] += (total - (sum - up)) + (v - up);
        }
        self.total[k] = sum;
    }

    /// Adds `v`, `v x_a` and `(v x_a) x_c` of a record with the non-zero covariates `x`.
    fn add_record(&mut self, x: &[(usize, f64)], p: usize, v: f64) {
        self.add(0, v);
        for (k, &(a, xa)) in x.iter().enumerate() {
            let va = v * xa;
            self.add(1 + a, va);
            for &(c, xc) in &x[..=k] {
                self.add(1 + p + a * (a + 1) / 2 + c, va * xc);
            }
        }
    }

    fn at(&self, k: usize) -> f64 {
        self.total[k] + self.lost[k]
    }
}

/// Distinct failure times of one stratum with their failing rows.
struct FailTime {
    time: f64,
    deaths: Vec<usize>,
}

/// The risk set of one failure time, its weights relative to `exp(top)`.
struct FailureStep<'a> {
    deaths: &'a [usize],
    others: &'a RiskSum,
    /// The records of `deaths` that are at risk.
    failing: &'a RiskSum,
    top: f64,
    f_others: f64,
    f_failing: f64,
    /// Per factor of the partial likelihood: the share of the failing records in it and its total
    /// weight.
    phi: Vec<(f64, f64)>,
}

impl CoxProblem {
    fn n(&self) -> usize {
        self.t.len()
    }

    fn p(&self) -> usize {
        self.p_main + self.p_tvc
    }

    fn strata_rows(&self) -> BTreeMap<usize, Vec<usize>> {
        let mut out: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..self.n() {
            out.entry(self.strata[i]).or_default().push(i);
        }
        out
    }

    fn fail_times(&self, rows: &[usize]) -> Vec<FailTime> {
        let mut deaths: Vec<usize> = rows.iter().copied().filter(|&i| self.d[i]).collect();
        deaths.sort_by(|&a, &b| self.t[a].total_cmp(&self.t[b]));
        let mut out: Vec<FailTime> = Vec::new();
        for i in deaths {
            match out.last_mut() {
                Some(ft) if ft.time == self.t[i] => ft.deaths.push(i),
                _ => out.push(FailTime {
                    time: self.t[i],
                    deaths: vec![i],
                }),
            }
        }
        out
    }

    fn eta_main(&self, i: usize, b: &[f64]) -> f64 {
        let pm = self.p_main;
        (0..pm).map(|a| self.x[i * pm + a] * b[a]).sum::<f64>() + self.off[i]
    }

    fn eta_tvc(&self, i: usize, b: &[f64]) -> f64 {
        let pm = self.p_main;
        let pt = self.p_tvc;
        (0..pt)
            .map(|a| self.x_tvc[i * pt + a] * b[pm + a])
            .sum::<f64>()
    }

    #[inline]
    fn z_val(&self, i: usize, a: usize, gk: f64) -> f64 {
        if a < self.p_main {
            self.x[i * self.p_main + a]
        } else {
            gk * self.x_tvc[i * self.p_tvc + (a - self.p_main)]
        }
    }

    fn fails_at(&self, i: usize, time: f64) -> bool {
        self.d[i] && self.t[i] == time
    }

    /// Whether the risk sets are summed in one pass. With `tvc()` every weight changes from one
    /// failure time to the next, so there is nothing to carry over; and a single failure takes one
    /// pass anyway.
    fn sweeps(&self) -> bool {
        let several_failures = || self.d.iter().filter(|&&d| d).nth(1).is_some();
        self.p_tvc == 0 && self.n() > SMALL && !self.sweep.off.get() && several_failures()
    }

    /// Whether the results of this fit hang on the last bits of the sums over the risk sets. It is then
    /// repeated with [`Self::evaluate_plain`]:
    /// - a coefficient ran off to infinity: the flat likelihood stops the iterations by rounding
    ///   error;
    /// - covariates so collinear, or so far from zero for their coefficient, that rounding in the
    ///   sums or in `x * b` shows up in `e(b)` or `e(V)`. The strongest case is a covariate that the
    ///   inverse of the information drops (`rank < p`).
    ///
    /// Within these limits sweep and scan agree to about ten digits on generated data.
    fn is_delicate(&self, b: &[f64], neg_h: &[f64]) -> bool {
        const MAX_TERM: f64 = 1e3;
        const MAX_INFLATION: f64 = 1e3;
        let p = self.p_main;
        let (v, rank) = sym_invsym_pivoted(neg_h, p);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..self.n() {
            let eta = self.eta_main(i, b);
            (lo, hi) = (lo.min(eta), hi.max(eta));
        }
        rank < p
            || hi - lo > MAX_SPREAD
            || (0..p).any(|a| v[a * p + a] * neg_h[a * p + a] > MAX_INFLATION)
            || (0..self.x.len()).any(|c| (self.x[c] * b[c % p]).abs() > MAX_TERM)
    }

    /// Distinct failure times and the records at risk at them, per stratum.
    fn risk_plans(&self) -> &[(Vec<FailTime>, RiskPlan)] {
        self.sweep.plans.get_or_init(|| {
            self.strata_rows()
                .values()
                .map(|rows| {
                    let fails = self.fail_times(rows);
                    let times: Vec<f64> = fails.iter().map(|ft| ft.time).collect();
                    let records = rows.iter().map(|&i| (i, self.t0[i], self.t[i], self.d[i]));
                    let plan = RiskPlan::new(&times, records);
                    (fails, plan)
                })
                .collect()
        })
    }

    /// Calls `visit` for each failure time with a non-empty risk set.
    fn for_each_failure_time(
        &self,
        records: RiskRecords,
        outer: &mut Option<OuterSums>,
        mut visit: impl FnMut(usize, usize, &FailureStep, &mut Option<OuterSums>),
    ) {
        let mut failing = RiskSum::new(records.p, FAILING);
        for (s, (fails, plan)) in self.risk_plans().iter().enumerate() {
            plan.sweep(records, outer, |k, others, outer| {
                let deaths = &fails[k].deaths;
                failing.clear();
                for &i in deaths {
                    if self.t0[i] < self.t[i] {
                        failing.add(&records, i, outer);
                    }
                }
                let top = others.top.max(failing.top);
                if top == f64::NEG_INFINITY {
                    return;
                }
                let (f_others, f_failing) = ((others.top - top).exp(), (failing.top - top).exp());
                let (s_others, s_failing) =
                    (others.s0.times(f_others), failing.s0.times(f_failing));
                let reps = if self.ties == Ties::Efron {
                    deaths.len()
                } else {
                    1
                };
                let phi = (0..reps)
                    .map(|r| {
                        let share = 1.0 - r as f64 / reps as f64;
                        (share, s_others.plus(s_failing.times(share)).value())
                    })
                    .collect();
                visit(
                    s,
                    k,
                    &FailureStep {
                        deaths,
                        others,
                        failing: &failing,
                        top,
                        f_others,
                        f_failing,
                        phi,
                    },
                    outer,
                );
            });
        }
    }

    /// [`Self::evaluate`] in the arithmetic of Stata 19.5 (black-box, to the last bit): sums over the
    /// records at risk that change as time goes on, and the information as a difference of uncentred
    /// moments. Stata's first pass (`exact` unset) loses the rounding errors of these sums, its second
    /// one keeps them. With `tvc()` the sums start again at every failure time.
    fn evaluate_plain(&self, b: &[f64], exact: bool) -> MlDerivs {
        let p = self.p();
        let (efron, moving) = (self.ties == Ties::Efron, self.p_tvc > 0);
        let eta = |i: usize, g: f64| {
            let xb: f64 = (0..p).map(|a| self.z_val(i, a, g) * b[a]).sum();
            xb + self.off[i]
        };
        let nonzero = |i: usize, g: f64, out: &mut Vec<(usize, f64)>| {
            out.clear();
            let row = (0..p).map(|a| (a, self.z_val(i, a, g)));
            out.extend(row.filter(|&(_, x)| x != 0.0));
        };
        let mut x = Vec::with_capacity(p);
        let mut strata: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for k in 0..self.n() {
            let i = self.sweep.order.as_ref().map_or(k, |order| order[k]);
            strata.entry(self.strata[i]).or_default().push(i);
        }
        let (mut ll, mut grad, mut neg_h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        for rows in strata.into_values() {
            // At one time the failures leave first, the last of them ahead (not with `tvc()`); then
            // others enter; then the censored records leave.
            let mut moves = Vec::with_capacity(2 * rows.len());
            for (k, &i) in rows.iter().enumerate() {
                if self.t0[i] < self.t[i] {
                    moves.push((self.t0[i], 1, k, i));
                    match self.d[i] {
                        // With Efron ties they leave in shares, below.
                        true if efron && !moving => {}
                        true if moving => moves.push((self.t[i], 0, k, i)),
                        true => moves.push((self.t[i], 0, rows.len() - k, i)),
                        false => moves.push((self.t[i], 2, k, i)),
                    }
                }
            }
            moves.sort_unstable_by(|a, b| {
                (a.0.total_cmp(&b.0)).then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
            });
            let mut at_risk = RiskTotals::new(p, exact);
            let mut next = 0;
            for ft in self.fail_times(&rows) {
                let g = if moving {
                    (at_risk, next) = (RiskTotals::new(p, exact), 0);
                    let g = self.tvc_g_by_time.get(&ft.time.to_bits());
                    g.copied().unwrap_or(0.0)
                } else {
                    1.0
                };
                while let Some(&(_, kind, _, i)) = moves.get(next).filter(|m| m.0 < ft.time) {
                    let v = self.w[i] * eta(i, g).exp();
                    nonzero(i, g, &mut x);
                    at_risk.add_record(&x, p, if kind == 1 { v } else { -v });
                    next += 1;
                }
                let steps = if efron { ft.deaths.len() } else { 1 };
                let mut failing = RiskTotals::new(p, exact);
                let (mut weight, mut change) = (0.0, 0.0);
                let mut pull = vec![0.0; p];
                for (k, &i) in ft.deaths.iter().enumerate() {
                    let (w, xb) = (self.w[i], eta(i, g));
                    weight += w;
                    if k == 0 || efron {
                        change += w * xb;
                        for (a, pull) in pull.iter_mut().enumerate() {
                            *pull += w * self.z_val(i, a, g);
                        }
                    } else {
                        // Of tied failures all but the first have the weight in the covariates.
                        let mut weighted = 0.0;
                        for (a, pull) in pull.iter_mut().enumerate() {
                            let x = match a.checked_sub(self.p_main) {
                                Some(a) => w * self.x_tvc[i * self.p_tvc + a] * g,
                                None => w * self.x[i * self.p_main + a],
                            };
                            *pull += x;
                            weighted += x * b[a];
                        }
                        change += weighted + w * self.off[i];
                    }
                    if efron {
                        nonzero(i, g, &mut x);
                        failing.add_record(&x, p, w * xb.exp() / steps as f64);
                    }
                }
                if efron {
                    weight = 1.0;
                }
                if steps > 1 {
                    ll += change;
                    change = 0.0;
                }
                for _ in 0..steps {
                    let s0 = at_risk.at(0);
                    ll += change - weight * s0.ln();
                    for a in 0..p {
                        let mean = at_risk.at(1 + a) / s0;
                        grad[a] += pull[a] / steps as f64 - weight * mean;
                        let first = 1 + p + a * (a + 1) / 2;
                        let (both, both_lost) = (&at_risk.total[first..], &at_risk.lost[first..]);
                        let (one, one_lost) = (&at_risk.total[1..], &at_risk.lost[1..]);
                        for (c, h) in neg_h[a * p..a * p + a].iter_mut().enumerate() {
                            let apart = both[c] - one[c] * mean;
                            let apart = apart + (both_lost[c] - one_lost[c] * mean);
                            *h += weight * apart / s0;
                        }
                        neg_h[a * p + a] += weight * (at_risk.at(first + a) / s0 - mean * mean);
                    }
                    if efron {
                        for k in 0..failing.total.len() {
                            at_risk.add(k, -failing.at(k));
                        }
                    }
                }
            }
        }
        for a in 0..p {
            for c in 0..a {
                neg_h[c * p + a] = neg_h[a * p + c];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }

    /// Whether [`Self::evaluate`], which does not lose digits, finds the likelihood and information
    /// that a fit with [`Self::evaluate_plain`] ended with at `seen`, and nothing left to gain there.
    /// Not so where the running sums keep only rounding: a covariate that orders the failure times, or
    /// one far from zero for its coefficient.
    fn confirms(&self, fit: &MlFit, seen: &[f64]) -> bool {
        let p = self.p();
        let there = self.evaluate(seen, true);
        let start = self.evaluate(&vec![0.0; p], true).neg_h;
        let size = |h: &[f64], a: usize, c: usize| (h[a * p + a] * h[c * p + c]).max(0.0).sqrt();
        let same_information = (0..p * p).all(|k| {
            let (a, c) = (k / p, k % p);
            let slack = 1e-6 * size(&there.neg_h, a, c) + 1e-9 * size(&start, a, c);
            (fit.derivs.neg_h[k] - there.neg_h[k]).abs() <= slack
        });
        let (inverse, _) = plain_inverse(&fit.derivs.neg_h, p);
        let step = mat_vec(&inverse, &there.grad, p);
        let gain: f64 = step.iter().zip(&there.grad).map(|(s, g)| s * g).sum();
        (fit.derivs.ll - there.ll).abs() <= 1e-9 * there.ll.abs() + 1e-9
            && same_information
            && (!fit.converged || gain < 1e-4)
    }

    /// [`Self::evaluate`] without `tvc()`: one pass over the records instead of one per failure time.
    fn evaluate_sweep(&self, b: &[f64], want_derivs: bool) -> MlDerivs {
        let p = self.p_main;
        let eta: Vec<f64> = (0..self.n()).map(|i| self.eta_main(i, b)).collect();
        let records = RiskRecords {
            x: if want_derivs { &self.x } else { &[] },
            p: if want_derivs { p } else { 0 },
            eta: &eta,
            w: &self.w,
        };
        let sums = || self.risk_plans().iter().map(|(_, plan)| plan.sums()).max();
        let mut outer = want_derivs.then(|| OuterSums::new(p, sums().unwrap_or(1), self.threads));
        let mut ll = Twofold::default();
        let mut grad = vec![0.0; p];
        let mut base = Twofolds::zero(p);
        let mut overflow = false;
        self.for_each_failure_time(records, &mut outer, |_, _, step, outer| {
            let mult = if self.ties == Ties::Efron {
                1.0
            } else {
                step.deaths.iter().map(|&i| self.w[i]).sum()
            };
            for &i in step.deaths {
                ll = ll.plus(Twofold::product(self.w[i], eta[i] - step.top));
            }
            for &(_, phi) in &step.phi {
                ll = ll.minus(Twofold::product(mult, phi.ln()));
            }
            let Some(outer) = outer else {
                return;
            };
            let others = step.others.s0.value() * step.f_others;
            let failing = step.failing.s0.value() * step.f_failing;
            let (mut h_others, mut h_failing, mut h_dev, mut pull) = (0.0, 0.0, 0.0, 0.0);
            for &(share, phi) in &step.phi {
                let f = mult / phi;
                pull += f * others;
                h_others += f;
                h_failing += f * share;
                h_dev += f * others * (share * failing / phi);
            }
            h_others *= step.f_others;
            h_failing *= step.f_failing;
            overflow |= !(h_others.is_finite() && h_failing.is_finite());
            let gap = outer.next_row();
            RiskSum::compare(step.others, step.failing, &mut base, gap);
            for &i in step.deaths {
                let (w, x) = (self.w[i], &self.x[i * p..(i + 1) * p]);
                for (a, (g, &x)) in grad.iter_mut().zip(x).enumerate() {
                    *g += w * base.at(a).gap(x);
                }
            }
            for (g, d) in grad.iter_mut().zip(gap) {
                *g += pull * *d;
            }
            let sums = [
                step.others.products().map(|sum| (sum, h_others)),
                step.failing.products().map(|sum| (sum, h_failing)),
            ];
            outer.change(Change::Collect { sums, f: h_dev });
        });
        let mut neg_h = outer.map_or_else(|| vec![0.0; p * p], OuterSums::finish);
        if overflow {
            // Zero products times an infinite factor.
            neg_h.fill(f64::NAN);
        }
        for a in 0..p {
            for cc in (a + 1)..p {
                neg_h[cc * p + a] = neg_h[a * p + cc];
            }
        }
        MlDerivs {
            ll: ll.value(),
            grad,
            neg_h,
        }
    }

    /// [`Self::score_residuals`] without `tvc()`. `None` when the linear predictors span more than
    /// one common scale can hold.
    fn score_residuals_sweep(&self, b: &[f64]) -> Option<Vec<f64>> {
        let (n, p) = (self.n(), self.p_main);
        let eta: Vec<f64> = (0..n).map(|i| self.eta_main(i, b)).collect();
        let scale = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !eta.iter().all(|&e| scale - e < 600.0) {
            return None;
        }
        let records = RiskRecords {
            x: &self.x,
            p,
            eta: &eta,
            w: &self.w,
        };
        let mut out = vec![0.0; n * p];
        // Per stratum, the baseline hazard steps `h` and `h * mean` of every failure time in the
        // leaves of a sum tree: the total over a record's own times adds O(log m) nodes.
        let mut trees: Vec<Vec<Twofold>> = self
            .risk_plans()
            .iter()
            .map(|(fails, _)| vec![Twofold::default(); 2 * fails.len() * (p + 1)])
            .collect();
        let (mut base, mut gaps) = (Twofolds::zero(p), vec![0.0; p]);
        self.for_each_failure_time(records, &mut None, |s, k, step, _| {
            let efron = self.ties == Ties::Efron;
            let mult = if efron {
                1.0
            } else {
                step.deaths.iter().map(|&i| self.w[i]).sum()
            };
            let others = step.others.s0.value() * step.f_others;
            let (mut h, mut h_dev, mut own, mut own_dev, mut pull) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &(share, phi) in &step.phi {
                let f = mult / phi;
                h += f;
                h_dev += f * (others / phi);
                own += f * share;
                own_dev += f * share * (others / phi);
                pull += others / phi / step.phi.len() as f64;
            }
            let up = (scale - step.top).exp();
            let tree = &mut trees[s];
            let leaf = tree.len() / 2 + k * (p + 1);
            tree[leaf + p] = Twofold::product(h, up);
            RiskSum::compare(step.others, step.failing, &mut base, &mut gaps);
            for a in 0..p {
                let (base, d) = (base.at(a), gaps[a]);
                tree[leaf + a] = base.times(h).minus(Twofold::product(h_dev, d)).times(up);
                for &i in step.deaths {
                    let gap = base.gap(self.x[i * p + a]);
                    out[i * p + a] += gap + pull * d;
                    if self.t0[i] < self.t[i] {
                        let e = (eta[i] - step.top).exp();
                        out[i * p + a] -= e * (gap * own + d * own_dev);
                    }
                }
            }
        });
        let mut total = vec![Twofold::default(); p + 1];
        for ((fails, plan), tree) in self.risk_plans().iter().zip(&mut trees) {
            let m = fails.len();
            for c in (p + 1..m * (p + 1)).rev() {
                let node = c / (p + 1);
                let child = 2 * node * (p + 1) + c % (p + 1);
                tree[c] = tree[child].plus(tree[child + p + 1]);
            }
            for (from, to, row) in plan.spans() {
                total.fill(Twofold::default());
                let (mut l, mut r) = (from + m, to + m);
                let mut take = |node: usize| {
                    for (t, v) in total.iter_mut().zip(&tree[node * (p + 1)..]) {
                        *t = t.plus(*v);
                    }
                };
                while l < r {
                    if l % 2 == 1 {
                        take(l);
                        l += 1;
                    }
                    if r % 2 == 1 {
                        r -= 1;
                        take(r);
                    }
                    l /= 2;
                    r /= 2;
                }
                let e = (eta[row] - scale).exp();
                for a in 0..p {
                    let xa = self.x[row * p + a];
                    out[row * p + a] -= e * total[p].times(xa).minus(total[a]).value();
                }
            }
        }
        Some(out)
    }

    /// Log partial likelihood, score and negative Hessian (stabilised per risk set against
    /// `exp(eta)` overflow/underflow, with centred PSD Hessian accumulation so `neg_h` never
    /// suffers catastrophic cancellation or negative diagonal roundoff).
    fn evaluate(&self, b: &[f64], want_derivs: bool) -> MlDerivs {
        if self.sweeps() {
            let d = self.evaluate_sweep(b, want_derivs);
            // A trial step can overflow: then the scan decides, as it always did.
            if d.ll.is_finite() && d.grad.iter().chain(&d.neg_h).all(|v| v.is_finite()) {
                return d;
            }
        }
        let p = self.p();
        let n = self.n();
        let has_tvc = self.p_tvc > 0;
        let etas_main: Vec<f64> = (0..n).map(|i| self.eta_main(i, b)).collect();
        let etas_tvc: Vec<f64> = if has_tvc {
            (0..n).map(|i| self.eta_tvc(i, b)).collect()
        } else {
            Vec::new()
        };
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        let mut outer = want_derivs.then(|| OuterSums::new(p, 1, self.threads));
        let mut dev = vec![0.0; p];
        for rows in self.strata_rows().values() {
            for ft in self.fail_times(rows) {
                let risk: Vec<usize> = rows
                    .iter()
                    .copied()
                    .filter(|&j| self.t0[j] < ft.time && ft.time <= self.t[j])
                    .collect();
                if risk.is_empty() {
                    continue;
                }
                let gk = if has_tvc {
                    self.tvc_g_by_time
                        .get(&ft.time.to_bits())
                        .copied()
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                let eta_at = |j: usize| -> f64 {
                    if has_tvc {
                        etas_main[j] + gk * etas_tvc[j]
                    } else {
                        etas_main[j]
                    }
                };
                let eta_max = risk
                    .iter()
                    .map(|&j| eta_at(j))
                    .fold(f64::NEG_INFINITY, f64::max);
                let e_risk: Vec<f64> = risk.iter().map(|&j| (eta_at(j) - eta_max).exp()).collect();
                let dcount = ft.deaths.len() as f64;
                let dweight: f64 = ft.deaths.iter().map(|&i| self.w[i]).sum();
                // Shift covariates inside the risk set by `x_ref = z[ft.deaths[0]]` so both
                // positive and negative monotone separation (where `xbar` approaches `x_death`)
                // retain full 53-bit precision in `x_death - xbar` and `neg_h`.
                let ref_row = ft.deaths[0];
                let x_ref: Vec<f64> = (0..p).map(|a| self.z_val(ref_row, a, gk)).collect();
                for &i in &ft.deaths {
                    let wi = self.w[i];
                    ll += wi * (eta_at(i) - eta_max);
                    if want_derivs {
                        for a in 0..p {
                            grad[a] += wi * (self.z_val(i, a, gk) - x_ref[a]);
                        }
                    }
                }
                let reps = if self.ties == Ties::Efron {
                    ft.deaths.len()
                } else {
                    1
                };
                for r in 0..reps {
                    let (c, mult) = if self.ties == Ties::Efron {
                        (r as f64 / dcount, 1.0)
                    } else {
                        (0.0, dweight)
                    };
                    let mut phi0 = 0.0;
                    let mut xbar = vec![0.0; p];
                    for (idx_r, &j) in risk.iter().enumerate() {
                        let wj = if self.ties == Ties::Efron && self.fails_at(j, ft.time) {
                            (1.0 - c) * self.w[j] * e_risk[idx_r]
                        } else {
                            self.w[j] * e_risk[idx_r]
                        };
                        phi0 += wj;
                        if want_derivs {
                            for a in 0..p {
                                xbar[a] += wj * (self.z_val(j, a, gk) - x_ref[a]);
                            }
                        }
                    }
                    ll -= mult * phi0.ln();
                    if let Some(outer) = &mut outer {
                        for a in 0..p {
                            xbar[a] /= phi0;
                            grad[a] -= mult * xbar[a];
                        }
                        for (idx_r, &j) in risk.iter().enumerate() {
                            let wj = if self.ties == Ties::Efron && self.fails_at(j, ft.time) {
                                (1.0 - c) * self.w[j] * e_risk[idx_r]
                            } else {
                                self.w[j] * e_risk[idx_r]
                            };
                            if wj == 0.0 {
                                continue;
                            }
                            let wf = mult * (wj / phi0);
                            for (a, d) in dev.iter_mut().enumerate() {
                                *d = (self.z_val(j, a, gk) - x_ref[a]) - xbar[a];
                            }
                            outer.add(wf, &dev);
                        }
                    }
                }
            }
        }
        let mut neg_h = outer.map_or_else(|| vec![0.0; p * p], OuterSums::finish);
        for a in 0..p {
            for cc in (a + 1)..p {
                neg_h[cc * p + a] = neg_h[a * p + cc];
            }
        }
        MlDerivs { ll, grad, neg_h }
    }

    /// Efficient score residuals (`n x p`), stabilised per risk set against `exp(eta)` overflow.
    fn score_residuals(&self, b: &[f64]) -> Vec<f64> {
        if self.sweeps()
            && let Some(scores) = self.score_residuals_sweep(b)
        {
            return scores;
        }
        let p = self.p();
        let n = self.n();
        let has_tvc = self.p_tvc > 0;
        let etas_main: Vec<f64> = (0..n).map(|i| self.eta_main(i, b)).collect();
        let etas_tvc: Vec<f64> = if has_tvc {
            (0..n).map(|i| self.eta_tvc(i, b)).collect()
        } else {
            Vec::new()
        };
        let mut out = vec![0.0; n * p];
        for rows in self.strata_rows().values() {
            for ft in self.fail_times(rows) {
                let risk: Vec<usize> = rows
                    .iter()
                    .copied()
                    .filter(|&j| self.t0[j] < ft.time && ft.time <= self.t[j])
                    .collect();
                if risk.is_empty() {
                    continue;
                }
                let gk = if has_tvc {
                    self.tvc_g_by_time
                        .get(&ft.time.to_bits())
                        .copied()
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                let eta_at = |j: usize| -> f64 {
                    if has_tvc {
                        etas_main[j] + gk * etas_tvc[j]
                    } else {
                        etas_main[j]
                    }
                };
                let eta_max = risk
                    .iter()
                    .map(|&j| eta_at(j))
                    .fold(f64::NEG_INFINITY, f64::max);
                let e_risk: Vec<f64> = risk.iter().map(|&j| (eta_at(j) - eta_max).exp()).collect();
                let dcount = ft.deaths.len();
                let df = dcount as f64;
                let dweight: f64 = ft.deaths.iter().map(|&i| self.w[i]).sum();
                let ref_row = ft.deaths[0];
                let x_ref: Vec<f64> = (0..p).map(|a| self.z_val(ref_row, a, gk)).collect();
                let reps = if self.ties == Ties::Efron { dcount } else { 1 };
                for r in 0..reps {
                    let (c, mult) = if self.ties == Ties::Efron {
                        (r as f64 / df, 1.0 / df)
                    } else {
                        (0.0, 1.0)
                    };
                    let mut phi0 = 0.0;
                    let mut xbar = vec![0.0; p];
                    for (idx_r, &j) in risk.iter().enumerate() {
                        let wj = if self.ties == Ties::Efron && self.fails_at(j, ft.time) {
                            (1.0 - c) * self.w[j] * e_risk[idx_r]
                        } else {
                            self.w[j] * e_risk[idx_r]
                        };
                        phi0 += wj;
                        for a in 0..p {
                            xbar[a] += wj * (self.z_val(j, a, gk) - x_ref[a]);
                        }
                    }
                    for slot in &mut xbar {
                        *slot /= phi0;
                    }
                    // Deaths: z_i - zbar (averaged over the Efron replicates).
                    for &i in &ft.deaths {
                        for a in 0..p {
                            out[i * p + a] += mult * ((self.z_val(i, a, gk) - x_ref[a]) - xbar[a]);
                        }
                    }
                    // At-risk compensator: dLambda = dweight / phi0 (Breslow) or 1 / phi0 (Efron).
                    let dlam = if self.ties == Ties::Efron {
                        1.0 / phi0
                    } else {
                        dweight / phi0
                    };
                    for (idx_r, &j) in risk.iter().enumerate() {
                        let wgt = if self.ties == Ties::Efron && self.fails_at(j, ft.time) {
                            1.0 - c
                        } else {
                            1.0
                        };
                        let f = wgt * e_risk[idx_r] * dlam;
                        for a in 0..p {
                            out[j * p + a] -= f * ((self.z_val(j, a, gk) - x_ref[a]) - xbar[a]);
                        }
                    }
                }
            }
        }
        out
    }
}

impl MlProblem for CoxProblem {
    fn dim(&self) -> usize {
        self.p()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.evaluate(b, false).ll
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.evaluate(b, true)
    }
}

/// `sum_i (f(i) x_i) x_i'` over the rows `x_i` of `p` values.
fn squares_of_rows(x: &[f64], p: usize, f: impl Fn(usize) -> f64, threads: usize) -> Vec<f64> {
    let mut sum = OuterSums::square(p, threads);
    for (i, row) in x.chunks_exact(p.max(1)).enumerate() {
        sum.add(f(i), row);
    }
    sum.finish()
}

/// Evaluate `stcox, texp()` on every observation in the estimation sample (including censored
/// observations) and verify Stata 19.5's data-dependent rule: every observation must produce a
/// finite numeric value (string -> `r(198)`, missing/non-finite -> `r(459)`) that is constant
/// within each distinct `_t` (`r(459)` otherwise). Returns a map from `_t.to_bits()` to `g(_t)`.
fn evaluate_texp_over_sample(
    texp_ast: &crate::runtime::expr::Expr,
    session: &StataSession,
    kept_rows: &[usize],
    t: &[f64],
) -> Result<HashMap<u64, f64>, SessionError> {
    let mut g_by_time: HashMap<u64, f64> = HashMap::new();
    for (i, &orig_row) in kept_rows.iter().enumerate() {
        let val = match crate::runtime::expr::eval_expr(texp_ast, session, Some(orig_row)) {
            Ok(StataValue::Numeric(StataNum::Finite(v))) if v.is_finite() => v,
            Ok(StataValue::Str(_)) => {
                return Err(SessionError::runtime(
                    198,
                    "texp() must evaluate to a numeric expression",
                ));
            }
            Ok(_) => {
                return Err(SessionError::runtime(
                    459,
                    "texp() evaluated to missing in estimation sample",
                ));
            }
            Err(e) => {
                return Err(if matches!(e.rc(), 100 | 198 | 459) {
                    e
                } else {
                    SessionError::runtime(198, format!("invalid texp(): {e}"))
                });
            }
        };
        let bits = t[i].to_bits();
        if let Some(&prev) = g_by_time.get(&bits) {
            if (val - prev).abs() > 1e-12 * prev.abs().max(1.0) {
                return Err(SessionError::runtime(
                    459,
                    "texp() is not a function of _t alone (varies within distinct _t)",
                ));
            }
        } else {
            g_by_time.insert(bits, val);
        }
    }
    Ok(g_by_time)
}

/// Screen covariates for within-stratum (and active risk-set) collinearity using within-stratum
/// demeaning followed by two-pass Modified Gram-Schmidt QR at [`COLLINEAR_TOL`].
///
/// Black-box Stata 19.5: covariates that are collinear with stratum baseline hazards (e.g.,
/// `x2 = grp * 10`, `i.grp`, `x1 + grp`, or covariates varying only outside every risk set / in
/// zero-failure strata) are excluded from the identified fit (`b = 0`, `V[j,j] = 0`, reduced
/// `e(rank)` / `e(df_m)`) WITHOUT adding an `o.` prefix to their column stripes (unlike globally
/// collinear covariates screened by `screen_collinear`).
fn screen_within_strata(
    expanded: &crate::estimation::factor::ExpandedDesignMatrix,
    cols: &[usize],
    strata_ids: &[usize],
    t0: &[f64],
    t: &[f64],
    d: &[bool],
) -> Vec<usize> {
    if cols.is_empty() {
        return Vec::new();
    }
    let n = strata_ids.len();
    let mut by_stratum: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &s) in strata_ids.iter().enumerate().take(n) {
        by_stratum.entry(s).or_default().push(i);
    }
    // Collect observations that actually appear in at least one risk set of a stratum with deaths,
    // grouped by stratum.
    let mut active_rows: Vec<usize> = Vec::new();
    let mut stratum_slices: Vec<(usize, usize)> = Vec::new();
    for rows in by_stratum.values() {
        let mut fail_times: Vec<f64> = rows
            .iter()
            .copied()
            .filter(|&i| d[i])
            .map(|i| t[i])
            .collect();
        if fail_times.is_empty() {
            continue;
        }
        fail_times.sort_by(f64::total_cmp);
        fail_times.dedup();
        let start = active_rows.len();
        for &i in rows {
            // Row i is at risk at some failure time tf iff there exists tf with t0[i] < tf <= t[i].
            let lo = fail_times.partition_point(|&tf| tf <= t0[i]);
            if lo < fail_times.len() && fail_times[lo] <= t[i] {
                active_rows.push(i);
            }
        }
        let end = active_rows.len();
        if end > start {
            stratum_slices.push((start, end));
        }
    }
    if active_rows.is_empty() {
        return Vec::new();
    }
    let columns: Vec<&[f64]> = cols
        .iter()
        .map(|&c| expanded.full_columns[c].as_slice())
        .collect();
    if let Some(kept) = screen_clear_cases(&columns, &active_rows, &stratum_slices) {
        return kept.into_iter().map(|a| cols[a]).collect();
    }
    let m = active_rows.len();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut kept: Vec<usize> = Vec::new();
    for &c in cols {
        let mut v: Vec<f64> = active_rows
            .iter()
            .map(|&i| expanded.full_columns[c][i])
            .collect();
        let orig: f64 = v.iter().map(|x| x * x).sum();
        if !(orig > 0.0 && orig.is_finite()) {
            continue;
        }
        // Demean within each stratum (exact projection orthogonal to stratum baseline hazards).
        for &(start, end) in &stratum_slices {
            let len = (end - start) as f64;
            let mean: f64 = v[start..end].iter().sum::<f64>() / len;
            for x in &mut v[start..end] {
                *x -= mean;
            }
        }
        // Two-pass Modified Gram-Schmidt orthogonalization against previously kept columns.
        for _ in 0..2 {
            for q in &basis {
                let proj: f64 = (0..m).map(|k| v[k] * q[k]).sum();
                for k in 0..m {
                    v[k] -= proj * q[k];
                }
            }
        }
        let norm2: f64 = v.iter().map(|x| x * x).sum();
        if norm2 > COLLINEAR_TOL * orig {
            let nrm = norm2.sqrt();
            basis.push(v.iter().map(|x| x / nrm).collect());
            kept.push(c);
        }
    }
    kept
}

/// The columns that [`screen_within_strata`] keeps, from their cross products, which take one pass
/// over the records where most entries are zeros of factor levels. `None` if a column comes near the
/// limit, if rounding could decide, and for designs where this saves nothing.
fn screen_clear_cases(
    columns: &[&[f64]],
    rows: &[usize],
    strata: &[(usize, usize)],
) -> Option<Vec<usize>> {
    /// Share of its sum of squares that a column must keep. [`COLLINEAR_TOL`] is far below.
    const CLEAR: f64 = 1e-6;
    let (m, p) = (rows.len(), columns.len());
    if p < FEW_COLUMNS {
        return None;
    }
    let x = NonzeroRows::gather(columns, rows, m * p / 4, 1)?;
    // Lower triangle of the cross products around the means of the strata.
    let mut cross = vec![0.0; p * p];
    let mut squares = vec![0.0; p];
    let (mut sums, mut seen) = (vec![0.0; p], vec![false; p]);
    for &(start, end) in strata {
        let mut here: Vec<usize> = Vec::new();
        for i in start..end {
            let (row_cols, values) = x.row(i);
            for (k, (&a, &xa)) in row_cols.iter().zip(values).enumerate() {
                let a = a as usize;
                if !std::mem::replace(&mut seen[a], true) {
                    here.push(a);
                }
                sums[a] += xa;
                squares[a] += xa * xa;
                for (&b, &xb) in row_cols[..=k].iter().zip(values) {
                    cross[a * p + b as usize] += xa * xb;
                }
            }
        }
        for &a in &here {
            for &b in here.iter().filter(|&&b| b <= a) {
                cross[a * p + b] -= sums[a] * sums[b] / (end - start) as f64;
            }
        }
        for a in here {
            (sums[a], seen[a]) = (0.0, false);
        }
    }
    // No column is so small or large that its products lose digits.
    if !squares
        .iter()
        .all(|&v| v == 0.0 || (1e-200..1e200).contains(&v))
    {
        return None;
    }
    let kept: Vec<usize> = (0..p).filter(|&a| squares[a] > 0.0).collect();
    // Cholesky factor `l` of the scaled cross products: a pivot is the share that a column keeps.
    let k = kept.len();
    let mut l = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..=a {
            let (ca, cb) = (kept[a], kept[b]);
            let done: f64 = (0..b).map(|j| l[a * k + j] * l[b * k + j]).sum();
            let rest = cross[ca * p + cb] / squares[ca].sqrt() / squares[cb].sqrt() - done;
            if a > b {
                l[a * k + b] = rest / l[b * k + b];
            } else if rest > CLEAR {
                l[a * k + a] = rest.sqrt();
            } else {
                return None;
            }
        }
    }
    // Rounding changes a cross product by up to `8 m eps`, and a pivot by at most that times the
    // inverse, whose size `inverse` bounds.
    let mut inverse = 0.0;
    let mut column = vec![0.0; k];
    for b in 0..k {
        for a in b..k {
            let done: f64 = (b..a).map(|j| l[a * k + j] * column[j]).sum();
            column[a] = (f64::from(u8::from(a == b)) - done) / l[a * k + a];
            inverse += column[a] * column[a];
        }
    }
    let rounding = 8.0 * (m + p) as f64 * p as f64 * f64::EPSILON;
    (rounding * inverse < 0.1).then_some(kept)
}

/// [`sym_invsym_pivoted`] in the arithmetic of Stata's `invsym()` (black-box, to the last bit):
/// symmetric sweeps of the lower triangle, the largest remaining diagonal element first.
fn plain_inverse(a: &[f64], p: usize) -> (Vec<f64>, usize) {
    let mut m = a.to_vec();
    let mut left: Vec<usize> = (0..p).collect();
    loop {
        let usable = |k: usize| m[k * p + k] > 1e-19_f64.max(1e-9 * a[k * p + k]);
        let best = (left.iter().copied())
            .filter(|&k| usable(k))
            .reduce(|k, i| if m[i * p + i] > m[k * p + k] { i } else { k });
        let Some(k) = best else { break };
        left.retain(|&i| i != k);
        let pivot = m[k * p + k];
        let column: Vec<f64> = (0..p).map(|i| m[i.max(k) * p + i.min(k)]).collect();
        for i in (0..p).filter(|&i| i != k) {
            for j in (0..=i).filter(|&j| j != k) {
                m[i * p + j] -= column[i] * (column[j] / pivot);
            }
            m[i.max(k) * p + i.min(k)] = column[i] / pivot;
        }
        m[k * p + k] = -1.0 / pivot;
    }
    let mut inverse = vec![0.0; p * p];
    for i in (0..p).filter(|i| !left.contains(i)) {
        for j in (0..=i).filter(|j| !left.contains(j)) {
            (inverse[i * p + j], inverse[j * p + i]) = (-m[i * p + j], -m[i * p + j]);
        }
    }
    (inverse, p - left.len())
}

/// Maximizer for fits of which [`CoxProblem::evaluate_plain`] leaves only rounding, such as those
/// with a covariate that orders the failure times: Newton steps with a generalized inverse
/// (`sym_invsym_pivoted`) so flat / semi-definite Hessians and monotone likelihoods
/// converge cleanly without spurious `_rc = 430` or negative diagonal variances.
fn maximize_cox(
    problem: &CoxProblem,
    b0: Vec<f64>,
    max_iter: usize,
    cancel: &CancelToken,
) -> Result<MlFit, SessionError> {
    let p = problem.dim();
    let mut b = b0;
    let mut cur = problem.derivs(&b);
    if !cur.ll.is_finite() {
        return Err(SessionError::runtime(1400, "initial values not feasible"));
    }
    if p == 0 {
        return Ok(MlFit {
            b,
            derivs: cur,
            converged: true,
            iterations: 0,
        });
    }
    let mut converged = false;
    let mut iterations = 0usize;
    let (_, mut prev_rank) = sym_invsym_pivoted(&cur.neg_h, p);
    let mut plateau_steps = 0usize;

    for it in 1..=max_iter {
        cancel.check()?;
        let (inv_h, h_rank) = sym_invsym_pivoted(&cur.neg_h, p);
        if h_rank == 0 {
            converged = true;
            break;
        }
        let raw_step = mat_vec(&inv_h, &cur.grad, p);
        let slope: f64 = raw_step.iter().zip(&cur.grad).map(|(a, c)| a * c).sum();
        let step = if slope >= 0.0 && raw_step.iter().all(|s| s.is_finite()) {
            raw_step
        } else {
            // Defensive fallback: scaled steepest ascent along positive diagonals only.
            (0..p)
                .map(|i| {
                    let h = cur.neg_h[i * p + i];
                    if h > 1e-19 && h.is_finite() {
                        cur.grad[i] / h
                    } else {
                        0.0
                    }
                })
                .collect()
        };

        let mut scale = 1.0;
        let mut b_new: Vec<f64>;
        let mut ll_new;
        let mut halvings = 0usize;
        loop {
            b_new = b.iter().zip(&step).map(|(x, s)| x + scale * s).collect();
            ll_new = problem.loglik(&b_new);
            if ll_new.is_finite() && ll_new >= cur.ll - 1e-12 * cur.ll.abs().max(1.0) {
                break;
            }
            halvings += 1;
            if halvings > 60 {
                break;
            }
            scale *= 0.5;
        }
        // Controlled forward step (matching Stata's `stcox` step doubling up to scale = 2.0 on
        // improving full steps without overshooting monotone likelihoods to overflow).
        if halvings == 0 && ll_new.is_finite() && ll_new > cur.ll {
            let trial: Vec<f64> = b.iter().zip(&step).map(|(x, s)| x + 2.0 * s).collect();
            let ll_trial = problem.loglik(&trial);
            if ll_trial.is_finite() && ll_trial > ll_new {
                b_new = trial;
                ll_new = ll_trial;
            }
        }
        if !ll_new.is_finite() {
            break;
        }
        let next = problem.derivs(&b_new);
        iterations = it;
        let tol = b_new
            .iter()
            .zip(&b)
            .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
            .fold(0.0, f64::max)
            < 1e-6;
        let ltol = (next.ll - cur.ll).abs() / (cur.ll.abs() + 1.0) <= 1e-16;
        let (inv_next, next_rank) = sym_invsym_pivoted(&next.neg_h, p);
        let nr_vec = mat_vec(&inv_next, &next.grad, p);
        let nr_stat: f64 = next.grad.iter().zip(&nr_vec).map(|(a, c)| a * c).sum();
        let nrtol = nr_stat.is_finite() && nr_stat.abs() < 1e-5;

        b = b_new;
        cur = next;

        if tol && nrtol {
            converged = true;
            break;
        }
        if ltol && nrtol {
            // Flat likelihood plateau while `b` is still moving (signature of monotone
            // likelihood): continue advancing until the flat Hessian direction drops below
            // Stata's `invsym` floor (`1e-19`), or cap plateau iterations cleanly.
            if next_rank == 0 {
                converged = true;
                break;
            }
            if next_rank < prev_rank {
                prev_rank = next_rank;
                plateau_steps = 0;
            } else {
                plateau_steps += 1;
                if plateau_steps >= 30 {
                    converged = true;
                    break;
                }
            }
        } else {
            prev_rank = next_rank;
            plateau_steps = 0;
        }
    }

    if converged {
        let (_, base_rank) = sym_invsym_pivoted(&cur.neg_h, p);
        // Polishing steps for finite MLEs (not counted in iterations).
        for _ in 0..4 {
            let (inv_h, rk) = sym_invsym_pivoted(&cur.neg_h, p);
            if rk == 0 {
                break;
            }
            let step = mat_vec(&inv_h, &cur.grad, p);
            if !step.iter().all(|s| s.is_finite()) {
                break;
            }
            let b_new: Vec<f64> = b.iter().zip(&step).map(|(x, s)| x + s).collect();
            let rel = b_new
                .iter()
                .zip(&b)
                .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
                .fold(0.0, f64::max);
            if rel > 1e-4 {
                break;
            }
            let next = problem.derivs(&b_new);
            let (_, next_rk) = sym_invsym_pivoted(&next.neg_h, p);
            if !(next.ll.is_finite()
                && next.ll >= cur.ll - 1e-12 * cur.ll.abs().max(1.0)
                && next_rk == base_rank)
            {
                break;
            }
            b = b_new;
            cur = next;
            if rel < 1e-15 {
                break;
            }
        }
    }

    Ok(MlFit {
        b,
        derivs: cur,
        converged,
        iterations,
    })
}

/// Maximizes the Cox partial likelihood the way Stata 19.5 does (black-box): two passes of Newton
/// steps, the second from where the first one ends, with at most `max_iter` steps each.
///
/// A step too small to matter is taken without another look, so the likelihood and the information
/// stay those before it. Otherwise a pass ends when the likelihood is zero or does not change in its
/// last bit: that is where a coefficient on its way to infinity (a level without failures) stops,
/// unless its information gets so small that the inverse drops it. Both hang on the last bits, so such
/// a fit has to be `plain`: see [`CoxProblem::evaluate_plain`].
///
/// Returns the fit and the coefficients of its likelihood and information. `None` if these are no
/// numbers or the steps find no end.
fn newton_cox(
    problem: &CoxProblem,
    max_iter: usize,
    plain: bool,
    cancel: &CancelToken,
) -> Result<Option<(MlFit, Vec<f64>)>, SessionError> {
    /// A smaller loss of the likelihood is rounding, and the step stands.
    const FALL: f64 = 1e-10;
    /// Far more steps than a pass takes: a coefficient on its way to infinity needs about 50.
    const NO_END: usize = 500;
    let p = problem.dim();
    let evaluate = |b: &[f64], pass: usize| match plain {
        true => problem.evaluate_plain(b, pass > 0),
        false => problem.derivs(b),
    };
    let mut b = vec![0.0; p];
    let mut derivs = evaluate(&b, 0);
    let mut seen = b.clone();
    let (mut converged, mut iterations) = (p == 0, 0);
    for pass in 0..2 {
        if pass > 0 {
            derivs = evaluate(&b, pass);
            seen.clone_from(&b);
        }
        converged = p == 0;
        for _ in 0..max_iter.min(NO_END) {
            cancel.check()?;
            if !is_finite(&derivs) {
                // The next pass starts from here with exact sums.
                converged = false;
                break;
            }
            let (inverse, rank) = match plain {
                true => plain_inverse(&derivs.neg_h, p),
                false => sym_invsym_pivoted(&derivs.neg_h, p),
            };
            if rank == 0 {
                converged = true;
                break;
            }
            let step = mat_vec(&inverse, &derivs.grad, p);
            iterations += 1;
            let mut next: Vec<f64> = b.iter().zip(&step).map(|(b, s)| b + s).collect();
            let gain: f64 = step.iter().zip(&derivs.grad).map(|(s, g)| s * g).sum();
            let small = |(s, b): (&f64, &f64)| s.abs() < 1e-4 * (b.abs() + 1e-3);
            if gain < 1e-5 && step.iter().zip(&b).all(small) {
                b = next;
                converged = true;
                break;
            }
            let mut there = evaluate(&next, pass);
            for _ in 0..60 {
                if there.ll >= derivs.ll - FALL * derivs.ll.abs() {
                    break;
                }
                for (next, b) in next.iter_mut().zip(&b) {
                    *next = b + (*next - b) / 2.0;
                }
                there = evaluate(&next, pass);
            }
            converged = there.ll == derivs.ll || there.ll == 0.0;
            seen.clone_from(&next);
            (b, derivs) = (next, there);
            if converged {
                break;
            }
        }
    }
    if !is_finite(&derivs) || !converged && max_iter > NO_END {
        return Ok(None);
    }
    let fit = MlFit {
        b,
        derivs,
        converged,
        iterations,
    };
    Ok(Some((fit, seen)))
}

fn is_finite(derivs: &MlDerivs) -> bool {
    let MlDerivs { ll, grad, neg_h } = derivs;
    ll.is_finite() && grad.iter().chain(neg_h).all(|v| v.is_finite())
}

fn require_st(session: &StataSession) -> Result<(), SessionError> {
    if session.dataset().characteristic("_dta", "_dta") != Some("st") {
        return Err(SessionError::runtime(
            119,
            "data not st; use stset to declare",
        ));
    }
    Ok(())
}

/// Execute `stcox [varlist] [if] [in] [, options]`.
pub fn exec_stcox(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    exec_stcox_sorted(session, rest, None)
}

/// [`exec_stcox`] as if the data were sorted by the numeric variable `sorted_by`.
fn exec_stcox_sorted(
    session: &mut StataSession,
    rest: &str,
    sorted_by: Option<&str>,
) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        let created_vars = crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            exec_stcox_inner(session, rest, sorted_by)
        })?;
        if created_vars {
            session.dataset_mut().mark_dirty();
        }
        Ok(())
    })
}

/// `stcox, estimate` fits a model without covariates.
fn has_estimate_option(options: &str) -> bool {
    let mut options = split_option_tokens(options).into_iter();
    options.any(|opt| opt.name.eq_ignore_ascii_case("estimate"))
}

/// `stcox [, nohr hr level() display_options]`: the table of the last `stcox` once more, also without
/// its data.
fn replay_stcox(session: &mut StataSession, options: &str) -> Result<(), SessionError> {
    use crate::estimation::result::{is_legend_option, is_level_option, is_table_option};
    let Some(est) = session.active_estimation().cloned() else {
        return Err(SessionError::runtime(301, "last estimates not found"));
    };
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let (mut nohr, mut hr, mut legend) = (false, false, false);
    for opt in split_option_tokens(options) {
        let lower = opt.name.to_ascii_lowercase();
        if is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if matches!(lower.as_str(), "nohr" | "hr") && opt.arg.is_none() {
            nohr |= lower == "nohr";
            hr |= lower == "hr";
        } else if is_table_option(&lower, opt.arg.is_some()) {
            legend |= is_legend_option(&lower);
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if nohr && hr {
        return Err(SessionError::option_not_allowed("hr"));
    }
    let display = crate::estimation::result::DisplayOptions {
        eform: !nohr && !legend,
        ..Default::default()
    };
    est.replay_display_as(session, "stcox", level, display)?;
    write_frailty(session, &est);
    Ok(())
}

/// The lines about `theta` below the table of `stcox, shared()`.
fn write_frailty(session: &mut StataSession, est: &EstimationResult) {
    let Some(name) = est.macros.get("shared") else {
        return;
    };
    let of_fit = |name| match est.scalars.get(name) {
        Some(StataScalar::Float(value)) => *value,
        _ => f64::NAN,
    };
    let [theta, se, chi2, p] = ["theta", "se_theta", "chi2_c", "p_c"].map(of_fit);
    session.write_output_line(&format!(
        "Gamma shared frailty by {name}: theta = {theta:.7}, std. err. = {se:.7}"
    ));
    session.write_output_line(&format!(
        "LR test of theta = 0: chibar2(01) = {chi2:.2}   Prob >= chibar2 = {p:.3}"
    ));
}

/// Parse `stcox`'s `schoenfeld(newvarlist|stub*)` / `scaledsch(newvarlist|stub*)` option
/// argument into exactly `k_total` target variable names. Black-box Stata 19.5:
/// - `stub*` expands to `stub1 .. stub<k_total>` (error `r(198)` if invalid name or >32 chars);
/// - explicit whitespace-separated names must match `k_total` exactly (wrong count -> `r(198)`,
///   no dash ranges `r1-r2` -> `r(198)`, no storage type prefix -> `r(198)`);
/// - duplicates (within or across options) and already-defined variables return `r(110)`.
fn parse_stcox_resid_names(
    session: &StataSession,
    spec: &str,
    k_total: usize,
    other_names: &[String],
    shared: bool,
) -> Result<Vec<String>, SessionError> {
    let tokens: Vec<&str> = spec.split_whitespace().collect();
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    if k_total == 0 {
        return Err(SessionError::runtime(
            198,
            "schoenfeld/scaledsch requires covariates in stcox",
        ));
    }
    let names: Vec<String> = if tokens.len() == 1
        && let Some(stem) = tokens[0].strip_suffix('*')
    {
        if stem.is_empty() || stem.contains(['*', '?', '~', '-']) {
            return Err(SessionError::runtime(
                198,
                format!("{} invalid name", tokens[0]),
            ));
        }
        (1..=k_total).map(|j| format!("{stem}{j}")).collect()
    } else {
        for &tok in &tokens {
            if other_names.iter().any(|other| other == tok) {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {tok} already defined"),
                ));
            }
        }
        if tokens.len() != k_total {
            // Black-box: with `shared()`, as for `predict`.
            let rc = match shared {
                true => 102 + i32::from(tokens.len() > k_total),
                false => 198,
            };
            return Err(SessionError::runtime(
                rc,
                format!(
                    "expected {k_total} variable name(s), found {}",
                    tokens.len()
                ),
            ));
        }
        for &tok in &tokens {
            if tok.contains(['*', '?', '~', '-']) || StataStorageType::parse(tok).is_some() {
                return Err(SessionError::runtime(198, format!("{tok} invalid name")));
            }
        }
        tokens.into_iter().map(str::to_string).collect()
    };
    for (i, name) in names.iter().enumerate() {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::runtime(198, format!("{name} invalid name")));
        }
        if session.dataset().variable_index(name).is_some()
            || names[..i].iter().any(|prev| prev == name)
            || other_names.iter().any(|other| other == name)
        {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    Ok(names)
}

/// Parse a single new variable name for `stcox, basehc(newvar)` / `basechazard(newvar)` /
/// `basesurv(newvar)`, checking syntax (`r(198)`) and pre-fit dataset / cross-option collisions
/// (`r(110)`) before `stcox` mutates `e()`.
fn parse_stcox_single_newvar(
    session: &StataSession,
    spec: &str,
    other_names: &[String],
) -> Result<String, SessionError> {
    let tokens: Vec<&str> = spec.split_whitespace().collect();
    if tokens.len() != 1 {
        return Err(SessionError::runtime(198, format!("invalid name: {spec}")));
    }
    let name = tokens[0];
    if !is_valid_stata_varname(name) {
        return Err(SessionError::runtime(198, format!("{name} invalid name")));
    }
    if session.dataset().variable_index(name).is_some()
        || other_names.iter().any(|other| other == name)
    {
        return Err(SessionError::runtime(
            110,
            format!("variable {name} already defined"),
        ));
    }
    Ok(name.to_string())
}

/// Add a double-precision variable created by `stcox, schoenfeld(...)` / `scaledsch(...)` /
/// `basehc(...)` / `basechazard(...)` / `basesurv(...)` without printing `predict`'s
/// `(# missing values generated)` message.
fn add_stcox_resid_variable(
    session: &mut StataSession,
    name: &str,
    values: &[Option<f64>],
    label: &str,
) -> Result<(), SessionError> {
    let n_obs = session.dataset().n_obs();
    let mut col = ColumnData::empty_of_type(StataStorageType::Double, n_obs);
    for row in 0..n_obs {
        match values.get(row).copied().flatten() {
            Some(v) if v.is_finite() => {
                col.set_value(row, StataValue::Numeric(StataNum::from_f64(v)))?;
            }
            _ => {
                col.set_value(
                    row,
                    StataValue::Numeric(StataNum::Missing(StataMissing::Dot)),
                )?;
            }
        }
    }
    let mut var = StataVariable::new(name, col);
    var.label = Some(label.to_string());
    session.dataset_mut().add_variable(var)?;
    Ok(())
}

/// The estimation-sample records of the commands after `stcox`, for one pass over the risk sets of a
/// stratum.
pub(super) struct SweptRecords<'a> {
    /// `weight * exp(xb)`
    w: Vec<f64>,
    x: &'a [f64],
    /// `w` already holds the relative hazard.
    eta: Vec<f64>,
}

impl<'a> SweptRecords<'a> {
    /// `x`: the covariates of all records, row by row, if their sums are needed.
    ///
    /// `None` when the caller has to sum record by record: in a small sample, when a relative hazard
    /// overflowed or nearly did, and when a single failure is fitted exactly, so that its residual is
    /// zero up to rounding and hangs on the order of the sums.
    pub(super) fn new(w: Vec<f64>, x: &'a [f64], failures: usize) -> Option<Self> {
        /// The exact products of [`RiskSum`] overflow 2^28 times earlier than plain ones.
        const ROOM: f64 = 1e295;
        let eta = vec![0.0; w.len()];
        let largest = x.iter().fold(1.0, |largest: f64, x| largest.max(x.abs()));
        let has_room = largest < ROOM && w.iter().sum::<f64>() * largest < ROOM;
        let sweeps = w.len() > SMALL && has_room && failures > 1;
        sweeps.then_some(Self { w, x, eta })
    }

    /// Calls `visit(time, failing records, sum of the others at risk)` for each failure time, last
    /// one first. `records`: `(index, t0, t, failed)` of one stratum.
    pub(super) fn sweep(
        &self,
        times: &[f64],
        records: impl Iterator<Item = (usize, f64, f64, bool)>,
        mut visit: impl FnMut(f64, &[usize], &RiskSum),
    ) {
        let records: Vec<_> = records.collect();
        let mut failing: Vec<Vec<usize>> = vec![Vec::new(); times.len()];
        for &(i, _, t, failed) in &records {
            if failed {
                failing[times.partition_point(|&tk| tk < t)].push(i);
            }
        }
        let all = RiskRecords {
            x: self.x,
            p: self.x.len() / self.w.len().max(1),
            eta: &self.eta,
            w: &self.w,
        };
        RiskPlan::new(times, records.into_iter()).sweep(all, &mut None, |k, others, _| {
            visit(times[k], &failing[k], others);
        });
    }
}

struct CoxSchoenfeldResult {
    sch: Vec<Vec<Option<f64>>>,
    scaled: Vec<Vec<Option<f64>>>,
}

/// Compute per-covariate Schoenfeld and/or scaled Schoenfeld residuals for a fitted `stcox` model.
///
/// Black-box Stata 19.5 semantics:
/// - Risk sets are formed over all estimation-sample records (`esample_mask`), grouped by
///   `e(strata)`, honoring fitted weights (`fweight`/`pweight`/`iweight`), `e(offset)`, and
///   Breslow/Efron tie handling.
/// - Only estimation-sample failure rows (`_d != 0`) matching `output_mask` receive non-missing
///   values; all other rows receive `.`.
/// - For each active covariate `j`, `s_ij = x_ij - xbar_j(t_i)` (unweighted even under `fw`/`pw`/`iw`).
/// - Scaled Schoenfeld residuals are `sc_i = n_unw_fail * (V * s_i) + e(b)`, where
///   `n_unw_fail` is the unweighted count of estimation-sample failure observations and `V` is
///   `e(V)` except on `predict, scaledsch` after `stcox` with `pweight` + `id()` + default VCE
///   (`e(vce) == "oim"`), where Stata 19.5 uses the unclustered observation-level robust variance.
/// - Base / omitted columns (`col.is_omitted`) produce exact `0.0` on failure rows.
#[allow(clippy::too_many_lines)]
fn compute_stcox_schoenfeld(
    session: &StataSession,
    est: &EstimationResult,
    esample_mask: &[bool],
    output_mask: &[bool],
    need_sch: bool,
    need_scaled: bool,
    use_unclustered_pw_v: bool,
) -> Result<CoxSchoenfeldResult, SessionError> {
    let k = est.stripes.len();
    let n_obs = session.dataset().n_obs();
    if k == 0 {
        return Ok(CoxSchoenfeldResult {
            sch: Vec::new(),
            scaled: Vec::new(),
        });
    }
    if need_scaled && est.v.len() != k.saturating_mul(k) {
        return Err(SessionError::runtime(
            321,
            "requested action not valid after most recent estimation command",
        ));
    }
    let ds = session.dataset();
    for req in ["_t", "_d"] {
        if ds.variable(req).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {req} not found"),
            ));
        }
    }
    let strata_vars: Vec<String> = est
        .macros
        .get("strata")
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    for sv in &strata_vars {
        if ds.variable(sv).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {sv} not found"),
            ));
        }
    }
    let offset_var = est.macros.get("offset").cloned();
    if let Some(ref ov) = offset_var
        && ds.variable(ov).is_none()
    {
        return Err(SessionError::runtime(
            111,
            format!("variable {ov} not found"),
        ));
    }
    let efron = est.macros.get("method").map(String::as_str) == Some("efron")
        || est.macros.get("ties").map(String::as_str) == Some("efron");
    let weight_ast = if est.macros.contains_key("wtype") {
        est.macros
            .get("wexp")
            .map(|raw| raw.trim().trim_start_matches('=').trim())
            .filter(|s| !s.is_empty())
            .map(crate::runtime::expr::parse_expr)
            .transpose()?
    } else {
        None
    };

    struct SchRecord {
        row: usize,
        t: f64,
        t0: f64,
        failed: bool,
        exp_xb: f64,
        off: f64,
        weight: f64,
        x: Vec<f64>,
        strata: Vec<Option<CellKey>>,
    }

    let frailty = frailty::of_rows(session, est, esample_mask)?;
    let mut design_rows = est.design.rows(ds);
    let mut recs: Vec<SchRecord> = Vec::new();
    let mut n_unw_fail: usize = 0;
    for (row, &in_s) in esample_mask.iter().enumerate().take(n_obs) {
        if !in_s {
            continue;
        }
        let (Some(t), Some(dv)) = (num_at(session, "_t", row), num_at(session, "_d", row)) else {
            continue;
        };
        let t0 = num_at(session, "_t0", row).unwrap_or(0.0);
        let Some(xrow) = design_rows.get(row)? else {
            continue;
        };
        let mut xrow = xrow.to_vec();
        for (c, xj) in est.design.columns.iter().zip(xrow.iter_mut()) {
            if c.is_omitted {
                *xj = 0.0;
            }
        }
        let off = if let Some(ref ov) = offset_var {
            let Some(v) = num_at(session, ov, row) else {
                continue;
            };
            v
        } else {
            0.0
        };
        let off = off + frailty.as_ref().map_or(0.0, |nu| nu[row]);
        let w = if let Some(ref ast) = weight_ast {
            match crate::runtime::expr::eval_expr(ast, session, Some(row))? {
                StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() && v > 0.0 => v,
                _ => continue,
            }
        } else {
            1.0
        };
        let failed = dv != 0.0;
        if failed {
            n_unw_fail += 1;
        }
        let exp_xb = (xrow.iter().zip(&est.b).map(|(a, b)| a * b).sum::<f64>() + off).exp();
        let strata_key: Vec<Option<CellKey>> = strata_vars
            .iter()
            .map(|v| cell_key(session, v, row))
            .collect();
        recs.push(SchRecord {
            row,
            t,
            t0,
            failed,
            exp_xb,
            off,
            weight: w,
            x: xrow,
            strata: strata_key,
        });
    }

    let mut sch_out = if need_sch {
        vec![vec![None; n_obs]; k]
    } else {
        Vec::new()
    };
    let mut scaled_out = if need_scaled {
        vec![vec![None; n_obs]; k]
    } else {
        Vec::new()
    };
    let omitted: Vec<bool> = est.design.columns.iter().map(|c| c.is_omitted).collect();

    // Black-box Stata 19.5: `predict ..., scaledsch` after `stcox` with `pweight`, `id()`, and
    // default VCE (`e(vce) == "oim"`, `e(clustvar)` set to `id`) uses the observation-level
    // unclustered robust variance matrix rather than the id-clustered `e(V)`.
    let needs_uncl_v = need_scaled
        && use_unclustered_pw_v
        && est.macros.get("wtype").map(String::as_str) == Some("pweight")
        && est.macros.get("vce").map(String::as_str) == Some("oim")
        && est.macros.contains_key("clustvar");
    let uncl_v_full: Option<Vec<f64>> = if needs_uncl_v && !recs.is_empty() {
        let v_mb = est.extra_matrices.get("V_modelbased");
        let active_cols: Vec<usize> = (0..k)
            .filter(|&j| {
                if omitted[j] {
                    return false;
                }
                match v_mb {
                    Some(m) if m.rows == k && m.cols == k => matches!(
                        m.values.get(j * k + j),
                        Some(crate::session::MatrixCell::Finite(v)) if *v != 0.0
                    ),
                    _ => true,
                }
            })
            .collect();
        let p = active_cols.len();
        if p == 0 {
            Some(vec![0.0; k * k])
        } else {
            let n_rec = recs.len();
            let mut strata_map: BTreeMap<Vec<Option<CellKey>>, usize> = BTreeMap::new();
            let mut strata_ids = Vec::with_capacity(n_rec);
            let mut x_flat = Vec::with_capacity(n_rec * p);
            let mut t0_vec = Vec::with_capacity(n_rec);
            let mut t_vec = Vec::with_capacity(n_rec);
            let mut d_vec = Vec::with_capacity(n_rec);
            let mut w_vec = Vec::with_capacity(n_rec);
            let mut off_vec = Vec::with_capacity(n_rec);
            for r in &recs {
                let next_id = strata_map.len();
                let sid = *strata_map.entry(r.strata.clone()).or_insert(next_id);
                strata_ids.push(sid);
                for &c in &active_cols {
                    x_flat.push(r.x[c]);
                }
                t0_vec.push(r.t0);
                t_vec.push(r.t);
                d_vec.push(r.failed);
                w_vec.push(r.weight);
                off_vec.push(r.off);
            }
            let b_act: Vec<f64> = active_cols.iter().map(|&c| est.b[c]).collect();
            let problem = CoxProblem {
                x: x_flat,
                p_main: p,
                x_tvc: Vec::new(),
                p_tvc: 0,
                tvc_g_by_time: HashMap::new(),
                t0: t0_vec,
                t: t_vec,
                d: d_vec,
                w: w_vec,
                off: off_vec,
                strata: strata_ids,
                ties: if efron { Ties::Efron } else { Ties::Breslow },
                sweep: SweepState::default(),
                threads: session.processors(),
            };
            let mut info = problem.evaluate(&b_act, true).neg_h;
            if problem.is_delicate(&b_act, &info) {
                problem.sweep.off.set(true);
                info = problem.evaluate(&b_act, true).neg_h;
            }
            let (v_oim, _) = sym_invsym_pivoted(&info, p);
            let scores = problem.score_residuals(&b_act);
            let mut meat = vec![0.0; p * p];
            for (i, r) in recs.iter().enumerate() {
                let ci = r.weight * r.weight;
                for a in 0..p {
                    let f = ci * scores[i * p + a];
                    for c in 0..p {
                        meat[a * p + c] += f * scores[i * p + c];
                    }
                }
            }
            let factor = if n_rec > 1 {
                n_rec as f64 / (n_rec as f64 - 1.0)
            } else {
                0.0
            };
            let mut v_act = matmul(&matmul(&v_oim, &meat, p, p, p), &v_oim, p, p, p);
            for val in &mut v_act {
                *val *= factor;
            }
            symmetrize(&mut v_act, p);
            let (_, v_emb) = embed(&b_act, &v_act, &active_cols, k);
            Some(v_emb)
        }
    } else {
        None
    };
    let scaled_v: &[f64] = uncl_v_full.as_deref().unwrap_or(&est.v);

    let mut groups: BTreeMap<Vec<Option<CellKey>>, Vec<usize>> = BTreeMap::new();
    for (i, r) in recs.iter().enumerate() {
        groups.entry(r.strata.clone()).or_default().push(i);
    }
    let scale = n_unw_fail as f64;
    let x: Vec<f64> = recs.iter().flat_map(|r| &r.x).copied().collect();
    let swept = SweptRecords::new(
        recs.iter().map(|r| r.weight * r.exp_xb).collect(),
        &x,
        n_unw_fail,
    );
    for members in groups.values() {
        let mut times: Vec<f64> = members
            .iter()
            .filter(|&&i| recs[i].failed)
            .map(|&i| recs[i].t)
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        // `rows`: the records to look at, with `s0` and `s1` already summed over all others.
        let mut at_failure_time = |tk: f64, rows: &[usize], mut s0: f64, mut s1: Vec<f64>| {
            let mut d0 = 0.0;
            let mut d1 = vec![0.0; k];
            let mut deaths: Vec<usize> = Vec::new();
            for &i in rows {
                let r = &recs[i];
                if r.t0 < tk && tk <= r.t {
                    let we = r.weight * r.exp_xb;
                    s0 += we;
                    for j in 0..k {
                        if !omitted[j] {
                            s1[j] += we * r.x[j];
                        }
                    }
                    if r.failed && r.t == tk {
                        deaths.push(i);
                        d0 += we;
                        for j in 0..k {
                            if !omitted[j] {
                                d1[j] += we * r.x[j];
                            }
                        }
                    }
                }
            }
            let dc = deaths.len();
            if dc == 0 || s0 <= 0.0 {
                return;
            }
            let mut xbar = vec![0.0; k];
            if efron && dc > 1 {
                let dcf = dc as f64;
                for rep in 0..dc {
                    let frac = (rep as f64) / dcf;
                    let denom = s0 - frac * d0;
                    if denom > 0.0 {
                        for j in 0..k {
                            if !omitted[j] {
                                xbar[j] += (s1[j] - frac * d1[j]) / denom;
                            }
                        }
                    }
                }
                for xbj in &mut xbar {
                    *xbj /= dcf;
                }
            } else {
                for j in 0..k {
                    if !omitted[j] {
                        xbar[j] = s1[j] / s0;
                    }
                }
            }
            let mut s_vec = vec![0.0; k];
            for &i in &deaths {
                let r = &recs[i];
                if !output_mask.get(r.row).copied().unwrap_or(false) {
                    continue;
                }
                for j in 0..k {
                    s_vec[j] = if omitted[j] { 0.0 } else { r.x[j] - xbar[j] };
                }
                if need_sch {
                    for j in 0..k {
                        sch_out[j][r.row] = Some(s_vec[j]);
                    }
                }
                if need_scaled {
                    for j in 0..k {
                        let val = if omitted[j] {
                            0.0
                        } else {
                            let row_off = j * k;
                            let vs: f64 = scaled_v[row_off..row_off + k]
                                .iter()
                                .zip(&s_vec)
                                .map(|(v, s)| v * s)
                                .sum();
                            scale * vs + est.b[j]
                        };
                        scaled_out[j][r.row] = Some(val);
                    }
                }
            }
        };
        if let Some(swept) = &swept {
            let record = |i: usize| (i, recs[i].t0, recs[i].t, recs[i].failed);
            swept.sweep(
                &times,
                members.iter().map(|&i| record(i)),
                |tk, dead, others| {
                    let (s0, s1) = others.totals();
                    at_failure_time(tk, dead, s0, s1);
                },
            );
        } else {
            for &tk in &times {
                at_failure_time(tk, members, 0.0, vec![0.0; k]);
            }
        }
    }
    Ok(CoxSchoenfeldResult {
        sch: sch_out,
        scaled: scaled_out,
    })
}

#[allow(clippy::too_many_lines)]
fn exec_stcox_inner(
    session: &mut StataSession,
    rest: &str,
    sorted_by: Option<&str>,
) -> Result<bool, SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let again = main_raw.trim().is_empty() && !has_estimate_option(opts_raw);
    if again && session.e_returns().get_macro("cmd2") == Some("stcox") {
        return replay_stcox(session, opts_raw).map(|()| false);
    }
    require_st(session)?;
    let mut ties = Ties::Breslow;
    let mut vce_builder = crate::estimation::VceOptionBuilder::<VceSpec, String>::default();
    let mut strata: Option<String> = None;
    let mut offset_raw: Option<String> = None;
    let mut sch_spec: Option<String> = None;
    let mut scaledsch_spec: Option<String> = None;
    let mut basehc_spec: Option<String> = None;
    let mut basech_spec: Option<String> = None;
    let mut basesurv_spec: Option<String> = None;
    let mut mgale_spec: Option<String> = None;
    let mut saw_basehc = false;
    let mut saw_basech = false;
    let mut saw_basesurv = false;
    let mut saw_mgale = false;
    let mut tvc_raw: Option<String> = None;
    let mut texp_raw: Option<String> = None;
    let mut shared: Option<String> = None;
    let mut effects: Option<String> = None;
    let mut force_shared = false;
    let mut max_iter = 16_000usize;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let mut nohr = false;
    let mut display = crate::estimation::result::DisplayOptions::default();
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if abbrev(&lower, "breslow", 3) && arg.is_none() {
            ties = Ties::Breslow;
        } else if abbrev(&lower, "efron", 3) && arg.is_none() {
            ties = Ties::Efron;
        } else if lower == "nohr" && arg.is_none() {
            nohr = true;
        } else if abbrev(&lower, "noshow", 4) && arg.is_none() {
        } else if abbrev(&lower, "noheader", 5) && arg.is_none() {
            display.noheader = true;
        } else if abbrev(&lower, "schoenfeld", 3) {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if sch_spec.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option schoenfeld() specified more than once",
                ));
            }
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                sch_spec = Some(trimmed.to_string());
            }
        } else if abbrev(&lower, "scaledsch", 3) {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if scaledsch_spec.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option scaledsch() specified more than once",
                ));
            }
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                scaledsch_spec = Some(trimmed.to_string());
            }
        } else if lower == "basehc" {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if saw_basehc {
                return Err(SessionError::runtime(
                    198,
                    "option basehc() specified more than once",
                ));
            }
            saw_basehc = true;
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                basehc_spec = Some(trimmed.to_string());
            }
        } else if abbrev(&lower, "basechazard", 5) {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if saw_basech {
                return Err(SessionError::runtime(
                    198,
                    "option basechazard() specified more than once",
                ));
            }
            saw_basech = true;
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                basech_spec = Some(trimmed.to_string());
            }
        } else if abbrev(&lower, "basesurv", 5) {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if saw_basesurv {
                return Err(SessionError::runtime(
                    198,
                    "option basesurv() specified more than once",
                ));
            }
            saw_basesurv = true;
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                basesurv_spec = Some(trimmed.to_string());
            }
        } else if abbrev(&lower, "mgale", 2) {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if saw_mgale {
                return Err(SessionError::runtime(
                    198,
                    "option mgale() specified more than once",
                ));
            }
            saw_mgale = true;
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                mgale_spec = Some(trimmed.to_string());
            }
        } else if abbrev(&lower, "offset", 3) && arg.is_some() {
            let trimmed = arg.unwrap_or("").trim();
            if trimmed.is_empty() || trimmed.split_whitespace().count() != 1 {
                return Err(SessionError::syntax("offset() requires one variable"));
            }
            offset_raw = Some(trimmed.to_string());
        } else if abbrev(&lower, "strata", 2) && arg.is_some() {
            let trimmed = arg.unwrap_or("").trim();
            if trimmed.is_empty() {
                strata = None;
            } else {
                strata = Some(trimmed.to_string());
            }
        } else if lower == "vce" {
            let a = arg.ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            if a.trim().is_empty() {
                continue;
            }
            let v = parse_vce(a)?;
            match v {
                VceSpec::Oim | VceSpec::Robust | VceSpec::Cluster(_) => vce_builder.set_vce(v)?,
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        format!("vce({}) not allowed", arg.unwrap_or("")),
                    ));
                }
            }
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(&lower, "cluster", 2) && arg.is_some() {
            let trimmed = arg.unwrap_or("").trim();
            if !trimmed.is_empty() {
                vce_builder.set_cluster(trimmed.to_string())?;
            }
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_iterate(arg)?;
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(arg)?;
        } else if opt.name == "tvc" {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if tvc_raw.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option tvc() specified more than once",
                ));
            }
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                tvc_raw = Some(trimmed.to_string());
            }
        } else if opt.name == "texp" {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if texp_raw.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option texp() specified more than once",
                ));
            }
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                texp_raw = Some(trimmed.to_string());
            }
        } else if is_ignorable_ml_option(&lower) && !abbrev(&lower, "technique", 4) {
        } else if abbrev(&lower, "shared", 2) || abbrev(&lower, "effects", 3) {
            let given = if lower.starts_with('e') {
                &mut effects
            } else {
                &mut shared
            };
            let arg = arg.map(str::trim).filter(|arg| !arg.is_empty());
            if given.is_some() || arg.is_none() {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
            *given = arg.map(str::to_string);
        } else if lower == "forceshared" && arg.is_none() {
            force_shared = true;
        } else if lower == "exactm"
            || lower == "exactp"
            || lower == "estimate"
            || abbrev(&lower, "constraints", 1)
            || lower == "from"
        {
            return Err(SessionError::not_implemented(format!(
                "stcox option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    MlTolerances::from_command(rest)?;
    if texp_raw.is_some() && tvc_raw.is_none() {
        return Err(SessionError::runtime(
            198,
            "option texp() requires option tvc()",
        ));
    }
    if tvc_raw.is_some()
        && (sch_spec.is_some()
            || scaledsch_spec.is_some()
            || basehc_spec.is_some()
            || basech_spec.is_some()
            || basesurv_spec.is_some()
            || mgale_spec.is_some())
    {
        return Err(SessionError::runtime(
            198,
            "options schoenfeld(), scaledsch(), basehc(), basechazard(), basesurv(), and mgale() not allowed with tvc()",
        ));
    }
    let vce = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    let (main_no_weight, explicit_weight) =
        crate::estimation::sample::extract_weight_clause(main_raw)?;
    if explicit_weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&main_no_weight)?;
    if varlist_raw.trim().is_empty() {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    let st_wt: Option<WeightKind> = match session.dataset().characteristic("_dta", "st_wt") {
        Some("fweight") => Some(WeightKind::Frequency),
        Some("pweight") => Some(WeightKind::Probability),
        Some("iweight") => Some(WeightKind::Importance),
        _ => None,
    };
    let st_wv: Option<String> = session
        .dataset()
        .characteristic("_dta", "st_wv")
        .map(str::to_string)
        .filter(|s| !s.is_empty());
    if st_wt.is_some() && ties == Ties::Efron {
        return Err(SessionError::runtime(101, "efron not allowed with weights"));
    }
    if st_wt == Some(WeightKind::Importance)
        && matches!(vce, Some(VceSpec::Robust | VceSpec::Cluster(_)))
    {
        return Err(SessionError::runtime(
            101,
            "vce(robust) not allowed with iweights",
        ));
    }
    if shared.is_none() && (effects.is_some() || force_shared) {
        return Err(SessionError::option_not_allowed("effects()"));
    }
    if shared.is_some() {
        // Black-box: there, Stata draws whole groups.
        if session.in_vce_bootstrap {
            return Err(SessionError::not_implemented(
                "stcox, shared() vce(bootstrap)",
            ));
        }
        let robust = matches!(vce, Some(VceSpec::Robust | VceSpec::Cluster(_)));
        let counts = matches!(st_wt, Some(WeightKind::Frequency | WeightKind::Probability));
        if robust || strata.is_some() || counts {
            return Err(SessionError::runtime(
                198,
                "shared() not allowed with strata(), vce(robust), vce(cluster) or these weights",
            ));
        }
        let more = [
            // Black-box: Stata saves numbers like -1e307 in them; those of `predict` are right.
            (
                "efron and basehc() or basesurv()",
                ties == Ties::Efron && (basehc_spec.is_some() || basesurv_spec.is_some()),
            ),
            ("tvc()", tvc_raw.is_some()),
            ("weights", st_wt.is_some()),
            ("iterate()", max_iter != 16_000),
        ];
        if let Some((name, _)) = more.iter().find(|(_, given)| *given) {
            let form = format!("stcox, shared() with {name}");
            return Err(SessionError::not_implemented(form));
        }
    }
    // Black-box Stata 19.5: with `stset ..., id()`, `vce(robust)` (or `pweight`) clusters on the
    // subject id (posting `e(N_clust)` / `e(clustvar)` while `e(vce)` stays `robust` / `oim`).
    let st_id = session
        .dataset()
        .characteristic("_dta", "st_id")
        .map(str::to_string);
    let cluster_var: Option<String> = match &vce {
        Some(VceSpec::Cluster(cv)) => Some(cv.clone()),
        Some(VceSpec::Robust) => st_id.clone(),
        _ if st_wt == Some(WeightKind::Probability) => st_id.clone(),
        _ => None,
    };
    let mut extra_any = Vec::new();
    if let Some(cv) = &cluster_var {
        extra_any.push(cv.clone());
    }
    let strata_vars: Vec<String> = match strata.as_deref() {
        Some(s) => crate::commands::resolve_varlist(session.dataset(), s, false)?,
        None => Vec::new(),
    };
    extra_any.extend(strata_vars.iter().cloned());
    if let Some(name) = shared.take() {
        let mut names = crate::commands::resolve_varlist(session.dataset(), &name, false)?;
        if names.len() > 1 {
            return Err(SessionError::runtime(103, "shared(): too many variables"));
        }
        shared = names.pop();
        extra_any.extend(shared.clone());
    }
    let mut extra_numeric = vec!["_t0".to_string(), "_d".to_string(), "_st".to_string()];
    let offset_var: Option<String> = match offset_raw.as_deref() {
        Some(raw) => Some(require_numeric_var_wildcard(session, raw)?),
        None => None,
    };
    if let Some(ov) = &offset_var {
        extra_numeric.push(ov.clone());
    }
    let tvc_parsed = if let Some(ref raw_tvc) = tvc_raw {
        let texp_str = texp_raw.as_deref().unwrap_or("_t");
        let texp_ast = crate::runtime::expr::parse_expr(texp_str)?;
        let tvc_exp_str = expand_plain_wildcards(session.dataset(), raw_tvc)?;
        let parsed = parse_factor_varlist(&tvc_exp_str)?;
        let ref_vars = parsed.referenced_variables();
        crate::dataset::ts_ops::materialize_ts_columns(session, &ref_vars)?;
        extra_numeric.extend(ref_vars.iter().cloned());
        let texp_canonical: String = texp_str.chars().filter(|c| !c.is_whitespace()).collect();
        Some((parsed, texp_ast, texp_canonical))
    } else {
        None
    };
    // Revalidate `stset` weights through `build_model_data` at estimation time so mutated
    // frequency weights (non-integer -> r(401), negative -> r(402), zero/missing -> excluded)
    // and probability/importance weights match Stata 19.5 instead of trusting stale `stset` state.
    let mut model_input = format!("_t {}", varlist_raw.trim());
    let allowed_weights: &[WeightKind] = if let (Some(wk), Some(wv)) = (st_wt, &st_wv) {
        model_input.push_str(&format!(" [{}={wv}]", wk.stata_name()));
        &[
            WeightKind::Frequency,
            WeightKind::Probability,
            WeightKind::Importance,
        ]
    } else {
        &[]
    };
    if let Some(ife) = &if_expr {
        model_input.push_str(&format!(" if {ife}"));
    }
    if let Some(inr) = &in_range {
        let fmt_bound = |b: crate::commands::InBound| match b {
            crate::commands::InBound::First => "f".to_string(),
            crate::commands::InBound::Last => "l".to_string(),
            crate::commands::InBound::Index(i) => i.to_string(),
        };
        model_input.push_str(&format!(
            " in {}/{}",
            fmt_bound(inr.start),
            fmt_bound(inr.end)
        ));
    }
    let mut md = build_model_data(
        session,
        &model_input,
        &ModelDataSpec {
            eq_is_depvar: false,
            include_constant: false,
            extra_numeric: &extra_numeric,
            extra_any: &extra_any,
            allowed_weights,
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    let n = md.sample.n_kept();
    let k_total_preview = md.expanded.spec.n_cols();
    let mut reserved_newvars: Vec<String> = Vec::new();
    let basehc_name = match &basehc_spec {
        Some(spec) => {
            let nm = parse_stcox_single_newvar(session, spec, &reserved_newvars)?;
            reserved_newvars.push(nm.clone());
            Some(nm)
        }
        None => None,
    };
    let basech_name = match &basech_spec {
        Some(spec) => {
            let nm = parse_stcox_single_newvar(session, spec, &reserved_newvars)?;
            reserved_newvars.push(nm.clone());
            Some(nm)
        }
        None => None,
    };
    let basesurv_name = match &basesurv_spec {
        Some(spec) => {
            let nm = parse_stcox_single_newvar(session, spec, &reserved_newvars)?;
            reserved_newvars.push(nm.clone());
            Some(nm)
        }
        None => None,
    };
    let mgale_name = match &mgale_spec {
        Some(spec) => {
            let nm = parse_stcox_single_newvar(session, spec, &reserved_newvars)?;
            reserved_newvars.push(nm.clone());
            Some(nm)
        }
        None => None,
    };
    if let Some(spec) = &effects {
        reserved_newvars.push(parse_stcox_single_newvar(session, spec, &reserved_newvars)?);
    }
    let resid_names = |spec: &str, others: &[String]| {
        parse_stcox_resid_names(session, spec, k_total_preview, others, shared.is_some())
    };
    let sch_names = match &sch_spec {
        Some(spec) => resid_names(spec, &reserved_newvars)?,
        None => Vec::new(),
    };
    reserved_newvars.extend(sch_names.iter().cloned());
    let scaledsch_names = match &scaledsch_spec {
        Some(spec) => resid_names(spec, &reserved_newvars)?,
        None => Vec::new(),
    };
    let rows: Vec<usize> = (0..n).collect();
    let st = kept_values(session, "_st", &md.sample)?;
    if st.iter().any(|&v| v != 1.0) {
        return Err(SessionError::runtime(459, "_st inconsistent with _t"));
    }
    let raw_w: Vec<f64> = match md.sample.weights() {
        Some(ws) => ws.to_vec(),
        None => vec![1.0; n],
    };
    let sum_raw_w: f64 = raw_w.iter().sum();
    // Black-box Stata 19.5: `stcox` scales `pweight`s to a mean of one, unless the model has a factor,
    // `#` or `o.` term. `fweight` and `iweight` stay as they are.
    let mut scaled = st_wt == Some(WeightKind::Probability) && sum_raw_w > 0.0;
    if scaled {
        let terms = expand_plain_wildcards(session.dataset(), &varlist_raw)?;
        scaled = !has_factor_terms(&parse_factor_varlist(&terms)?);
    }
    let cox_w: Vec<f64> = if scaled {
        let sum = (raw_w.iter()).fold(Twofold::default(), |sum, &w| {
            sum.plus(Twofold::product(w, 1.0))
        });
        let mean = sum.value() / n as f64;
        raw_w.iter().map(|&w| w / mean).collect()
    } else {
        raw_w.clone()
    };
    let off: Vec<f64> = match &offset_var {
        Some(ov) => kept_values(session, ov, &md.sample)?,
        None => vec![0.0; n],
    };
    let t0 = kept_values(session, "_t0", &md.sample)?;
    let d: Vec<bool> = kept_values(session, "_d", &md.sample)?
        .into_iter()
        .map(|v| v != 0.0)
        .collect();
    let t = md.y.clone();
    let strata_ids: Vec<usize> = if strata_vars.is_empty() {
        vec![0; n]
    } else {
        // Combined strata key over the exact stored cells (string or numeric; observations with
        // a missing stratum are already marked out of the sample).
        let mut map: BTreeMap<Vec<Option<CellKey>>, usize> = BTreeMap::new();
        let mut ids = Vec::with_capacity(n);
        let kept = md.sample.kept_rows();
        for &row in kept.iter().take(n) {
            let key: Vec<Option<CellKey>> = strata_vars
                .iter()
                .map(|v| cell_key(session, v, row))
                .collect();
            let next = map.len();
            ids.push(*map.entry(key).or_insert(next));
        }
        let mut sorted = vec![0; map.len()];
        for (place, &id) in map.values().enumerate() {
            sorted[id] = place;
        }
        ids.into_iter().map(|id| sorted[id]).collect()
    };
    let order = match sorted_by {
        Some(name) => {
            let by = kept_values(session, name, &md.sample)?;
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| by[i].total_cmp(&by[j]));
            Some(order)
        }
        None => None,
    };
    let n_strata = strata_ids.iter().copied().max().map_or(0, |m| m + 1);
    // Black-box Stata 19.5: the global pre-screen runs against an implicit constant (marking
    // globally collinear covariates with `o.`), and within-stratum / active-risk-set screening
    // excludes covariates collinear with stratum baseline hazards (or varying only outside all
    // risk sets) without adding `o.` prefixes to their stripes.
    let (cols, p, problem, texp_macro) =
        if let Some((ref parsed_tvc, ref texp_ast, ref texp_canonical)) = tvc_parsed {
            for col in &mut md.expanded.spec.columns {
                col.stripe.0 = "main".to_string();
            }
            let mut tvc_expanded =
                expand_design_matrix(session.dataset(), &md.sample, parsed_tvc, "tvc", false)?;
            let main_global = screen_collinear(&mut md.expanded, &rows, &cox_w, true);
            let main_cols =
                screen_within_strata(&md.expanded, &main_global, &strata_ids, &t0, &t, &d);
            let tvc_global = screen_collinear(&mut tvc_expanded, &rows, &cox_w, true);
            let tvc_cols =
                screen_within_strata(&tvc_expanded, &tvc_global, &strata_ids, &t0, &t, &d);
            let tvc_g_by_time =
                evaluate_texp_over_sample(texp_ast, session, &md.sample.kept_rows()[..n], &t)?;
            let k_main = md.expanded.spec.n_cols();
            let p_main = main_cols.len();
            let p_tvc = tvc_cols.len();
            let p_all = p_main + p_tvc;
            let mut all_cols = Vec::with_capacity(p_all);
            all_cols.extend_from_slice(&main_cols);
            all_cols.extend(tvc_cols.iter().map(|&c| k_main + c));
            let problem = CoxProblem {
                x: gather_x(&md.expanded, &rows, &main_cols),
                p_main,
                x_tvc: gather_x(&tvc_expanded, &rows, &tvc_cols),
                p_tvc,
                tvc_g_by_time,
                t0: t0.clone(),
                t: t.clone(),
                d: d.clone(),
                w: cox_w.clone(),
                off,
                strata: strata_ids,
                ties,
                sweep: SweepState {
                    order,
                    ..SweepState::default()
                },
                threads: session.processors(),
            };
            md.expanded.spec.equation = "main".to_string();
            for (fk, fv) in tvc_expanded.spec.factor_levels {
                md.expanded.spec.factor_levels.entry(fk).or_insert(fv);
            }
            md.expanded.spec.columns.extend(tvc_expanded.spec.columns);
            (all_cols, p_all, problem, Some(texp_canonical.clone()))
        } else {
            let global_cols = screen_collinear(&mut md.expanded, &rows, &cox_w, true);
            let cols = screen_within_strata(&md.expanded, &global_cols, &strata_ids, &t0, &t, &d);
            let p = cols.len();
            let problem = CoxProblem {
                x: gather_x(&md.expanded, &rows, &cols),
                p_main: p,
                x_tvc: Vec::new(),
                p_tvc: 0,
                tvc_g_by_time: HashMap::new(),
                t0: t0.clone(),
                t: t.clone(),
                d: d.clone(),
                w: cox_w.clone(),
                off,
                strata: strata_ids,
                ties,
                sweep: SweepState {
                    order,
                    ..SweepState::default()
                },
                threads: session.processors(),
            };
            (cols, p, problem, None)
        };
    let cancel = session.cancel_token().clone();
    let kept = &md.sample.kept_rows()[..n];
    let groups = |name: &String| shared_groups(session, name, kept, &problem, force_shared);
    let groups = shared.as_ref().map(groups).transpose()?;
    session.clear_estimation();
    let run = |plain: bool| newton_cox(&problem, max_iter, plain, &cancel);
    let settled = |(fit, _): &(MlFit, Vec<f64>)| {
        fit.converged && !problem.is_delicate(&fit.b, &fit.derivs.neg_h)
    };
    let mut plain = false;
    let first = match problem.p_tvc {
        0 => run(false)?.filter(settled),
        _ => None,
    };
    let fit = match first {
        Some((fit, _)) => fit,
        None => match run(true)?.filter(|(fit, seen)| problem.confirms(fit, seen)) {
            Some((fit, _)) => {
                plain = true;
                fit
            }
            None => {
                problem.sweep.off.set(true);
                maximize_cox(&problem, vec![0.0; p], max_iter, &cancel)?
            }
        },
    };
    let ll_0 = match plain {
        true => problem.evaluate_plain(&vec![0.0; p], true).ll,
        false => problem.loglik(&vec![0.0; p]),
    };
    let mut b = fit.b.clone();
    let mut ll = fit.derivs.ll;
    let mut v_oim = match plain {
        true => plain_inverse(&fit.derivs.neg_h, p).0,
        false => sym_invsym_pivoted(&fit.derivs.neg_h, p).0,
    };
    let (mut frailty, mut created_effects) = (None, None);
    let mut absorbed_fe = Vec::new();
    if let Some((name, (group, sizes))) = shared.as_ref().zip(groups) {
        let cox = frailty::Maximum {
            b,
            nu: vec![0.0; sizes.len()],
            ll,
            v: v_oim,
        };
        let fit = frailty::Shared::new(&problem, &group, sizes.len()).fit(cox, &cancel)?;
        let ll_c = ll;
        (b, ll, v_oim) = (fit.at.b, fit.at.ll, fit.at.v);
        let chi2_c = (2.0 * (ll - ll_c)).max(0.0);
        let p_c = match chi2_c > 0.0 {
            true => 0.5 * chi2_tail(1.0, chi2_c),
            false => 0.5,
        };
        frailty = Some((name, [fit.theta, fit.se, ll_c, chi2_c, p_c], sizes));
        if let Some(variable) = &effects {
            let mut values = vec![None; session.dataset().n_obs()];
            for (&row, &g) in kept.iter().zip(&group) {
                values[row] = Some(fit.at.nu[g]);
            }
            created_effects = Some((variable, values));
        }
        let mut first = vec![None; fit.at.nu.len()];
        for (&row, &g) in kept.iter().zip(&group) {
            first[g].get_or_insert(row);
        }
        let first: Vec<usize> = first.into_iter().flatten().collect();
        absorbed_fe.push(absorbed_group_effects(
            session.dataset(),
            name.clone(),
            &first,
            &fit.at.nu,
        )?);
    }
    let robust = matches!(vce, Some(VceSpec::Robust | VceSpec::Cluster(_)))
        || st_wt == Some(WeightKind::Probability);
    let mut n_clust = None;
    // Black-box Stata 19.5: the sum of the `iweight`s, rounded, unless that is not positive.
    let n_eff_cox = match st_wt {
        Some(WeightKind::Frequency) => sum_raw_w,
        Some(WeightKind::Importance) if sum_raw_w >= 0.5 => sum_raw_w.round(),
        _ => n as f64,
    };
    let v = if robust {
        let s = problem.score_residuals(&b);
        let meat;
        let factor = match &cluster_var {
            Some(cv) => {
                let (ids, g) = exact_groups(session, cv, &md.sample.kept_rows()[..n])?;
                let mut sums = vec![0.0; g * p];
                for i in 0..n {
                    let wi = cox_w[i];
                    for a in 0..p {
                        sums[ids[i] * p + a] += wi * s[i * p + a];
                    }
                }
                n_clust = Some(g);
                meat = squares_of_rows(&sums, p, |_| 1.0, problem.threads);
                if g > 1 {
                    g as f64 / (g as f64 - 1.0)
                } else {
                    0.0
                }
            }
            None => {
                let is_fw = st_wt == Some(WeightKind::Frequency);
                let weight = |i: usize| if is_fw { cox_w[i] } else { cox_w[i] * cox_w[i] };
                meat = squares_of_rows(&s, p, weight, problem.threads);
                if n_eff_cox > 1.0 {
                    n_eff_cox / (n_eff_cox - 1.0)
                } else {
                    0.0
                }
            }
        };
        let mut v = matmul(&matmul(&v_oim, &meat, p, p, p), &v_oim, p, p, p);
        for x in &mut v {
            *x *= factor;
        }
        symmetrize(&mut v, p);
        v
    } else {
        v_oim.clone()
    };
    // Black-box Stata 19.5: the degrees of freedom are the rank of `e(V)` itself, so a covariate with a
    // variance below 1e-19 has none. The Wald test leaves out an `x` that comes after `o.x`.
    let all: Vec<usize> = (0..p).collect();
    let v_rank = match robust {
        true => wald_invsym(&b, &v, p, &all).1,
        false => plain_inverse(&v, p).1,
    };
    let (chi2, df_m, chi2type) = if robust || shared.is_some() {
        let columns = &md.expanded.spec.columns;
        let tested = |&k: &usize| {
            let (eq, name) = &columns[cols[k]].stripe;
            let omits = |(e, n): &(String, String)| e == eq && n.strip_prefix("o.") == Some(name);
            !columns[..cols[k]]
                .iter()
                .any(|column| omits(&column.stripe))
        };
        let idx: Vec<usize> = all.into_iter().filter(tested).collect();
        let (c, r) = wald_invsym(&b, &v, p, &idx);
        (c, r as f64, "Wald")
    } else {
        (2.0 * (ll - ll_0), v_rank as f64, "LR")
    };
    let n_fail: f64 = (0..n).filter(|&i| d[i]).map(|i| raw_w[i]).sum();
    let risk: f64 = (0..n).map(|i| raw_w[i] * (t[i] - t0[i])).sum();
    // Subjects are the exact stored `stset, id()` cells (string bytes or numeric bits).
    let n_sub = match &st_id {
        Some(idv) => {
            let (ids, g) = exact_groups(session, idv, &md.sample.kept_rows()[..n])?;
            if st_wt.is_some() {
                let mut seen = vec![false; g];
                let mut total = 0.0;
                for (i, &gid) in ids.iter().enumerate() {
                    if !seen[gid] {
                        seen[gid] = true;
                        total += raw_w[i];
                    }
                }
                total
            } else {
                g as f64
            }
        }
        None => {
            if st_wt.is_some() {
                sum_raw_w
            } else {
                n as f64
            }
        }
    };
    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff_cox);
    put(&mut scalars, "ll", ll);
    put(&mut scalars, "chi2", chi2);
    if let Some((_, [theta, se, ll_c, chi2_c, p_c], sizes)) = &frailty {
        for (name, value) in [
            ("theta", *theta),
            ("se_theta", *se),
            ("ll_c", *ll_c),
            ("chi2_c", *chi2_c),
            ("p_c", *p_c),
            ("N_g", sizes.len() as f64),
            ("g_min", sizes.iter().min().map_or(0.0, |&g| g as f64)),
            ("g_max", sizes.iter().max().map_or(0.0, |&g| g as f64)),
            ("g_avg", n as f64 / sizes.len() as f64),
        ] {
            put(&mut scalars, name, value);
        }
    } else {
        put(&mut scalars, "ll_0", ll_0);
        let r2_p = 1.0 - ll / ll_0;
        if r2_p.is_finite() {
            put(&mut scalars, "r2_p", r2_p);
        }
    }
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rank", v_rank as f64);
    put(&mut scalars, "df_m", df_m);
    put(&mut scalars, "N_sub", n_sub);
    put(&mut scalars, "N_fail", n_fail);
    put(&mut scalars, "risk", risk);
    if !strata_vars.is_empty() {
        put(&mut scalars, "N_strata", n_strata as f64);
    }
    if let Some(g) = n_clust {
        put(&mut scalars, "N_clust", g as f64);
    }
    let method_name = if ties == Ties::Efron {
        "efron"
    } else {
        "breslow"
    };
    let has_ties = problem.strata_rows().values().any(|rows| {
        problem
            .fail_times(rows)
            .iter()
            .any(|ft| ft.deaths.len() > 1)
    });
    let ties_name = if has_ties { method_name } else { "none" };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", "cox"),
            ("cmd2", "stcox"),
            (
                "marginsnotok",
                "CSNell DEViance DFBeta ESR LDisplace LMax MGale SCAledsch SCHoenfeld SCores",
            ),
            ("marginsfootnote", "_multirecordcheck"),
            ("marginsprop", "addcons allcons"),
            ("k_eform", if texp_macro.is_some() { "2" } else { "1" }),
            ("footnote", "stcox_footnote"),
            ("predict", "stcox_p"),
            ("estat_cmd", "stcox_estat"),
            ("chi2type", chi2type),
            ("method", method_name),
            ("ties", ties_name),
            ("t0", "_t0"),
            ("depvar", "_t"),
            (
                "crittype",
                if robust {
                    "log pseudolikelihood"
                } else {
                    "log likelihood"
                },
            ),
            ("properties", "b V"),
        ],
    );
    if let Some((name, ..)) = &frailty {
        for name in ["marginsnotok", "k_eform", "footnote"] {
            macros.remove(name);
        }
        let own = [
            ("cmd", "stcox_fr"),
            ("marginsprop", "addcons"),
            ("fr_title", "Gamma shared frailty"),
            ("shared", name.as_str()),
        ];
        put_macros(&mut macros, &own);
    }
    match &vce {
        Some(VceSpec::Robust) => {
            put_macros(&mut macros, &[("vce", "robust"), ("vcetype", "Robust")]);
            if let Some(cv) = &cluster_var {
                macros.insert("clustvar".into(), cv.clone());
            }
        }
        Some(VceSpec::Cluster(cv)) => {
            put_macros(&mut macros, &[("vce", "cluster"), ("vcetype", "Robust")]);
            macros.insert("clustvar".into(), cv.clone());
        }
        _ => {
            put_macros(&mut macros, &[("vce", "oim")]);
            if st_wt == Some(WeightKind::Probability) {
                macros.insert("vcetype".into(), "Robust".into());
                if let Some(cv) = &cluster_var {
                    macros.insert("clustvar".into(), cv.clone());
                }
            }
        }
    }
    if let (Some(wt), Some(wv)) = (&st_wt, &st_wv) {
        macros.insert("wtype".into(), wt.stata_name().to_string());
        macros.insert("wexp".into(), format!("= {wv}"));
    }
    if let Some(ov) = &offset_var {
        macros.insert("offset".into(), ov.clone());
    }
    if !strata_vars.is_empty() {
        macros.insert("strata".into(), strata_vars.join(" "));
    }
    if let Some(ref texp_s) = texp_macro {
        macros.insert("texp".into(), texp_s.clone());
    }
    // Black-box Stata 19.5: first the variables that count as numbers, then those with levels, both
    // without the terms that are left out as collinear. The variables for clusters, the offset and the
    // strata follow, also those that are there already.
    let mut sig_vars = vec!["_t".to_string(), "_t0".to_string(), "_d".to_string()];
    let mut with_levels: Vec<String> = Vec::new();
    let columns = md.expanded.spec.columns.iter();
    for part in columns
        .filter(|column| !column.is_omitted)
        .flat_map(|column| &column.components)
    {
        let (list, name) = match part {
            FittedComponent::Continuous { var, .. } => (&mut sig_vars, var),
            FittedComponent::FactorLevel { var, .. } => (&mut with_levels, var),
            FittedComponent::Constant => continue,
        };
        if !list.contains(name) {
            list.push(name.clone());
        }
    }
    sig_vars.extend(with_levels);
    let others = cluster_var.iter().chain(&shared).chain(&offset_var);
    sig_vars.extend(others.chain(&strata_vars).cloned());
    if !sch_names.is_empty() {
        macros.insert("vl_sch".into(), sch_names.join(" "));
    }
    if !scaledsch_names.is_empty() {
        macros.insert("vl_ssc".into(), scaledsch_names.join(" "));
    }
    if let Some(ref nm) = basehc_name {
        macros.insert("basehc".into(), nm.clone());
    }
    if let Some(ref nm) = basech_name {
        macros.insert("basech".into(), nm.clone());
    }
    if let Some(ref nm) = basesurv_name {
        macros.insert("bases".into(), nm.clone());
    }
    if let Some(ref nm) = mgale_name {
        macros.insert("mgale".into(), nm.clone());
    }
    macros.insert("datasignaturevars".into(), sig_vars.join(" "));
    macros.insert("cmdline".into(), format!("stcox {}", rest.trim()));
    let k_total = md.expanded.spec.n_cols();
    let (b_full, v_full) = embed(&b, &v, &cols, k_total);
    let mut extra = BTreeMap::new();
    if robust {
        let (_, vmb) = embed(&b, &v_oim, &cols, k_total);
        let stripes = md.expanded.spec.stripes();
        extra.insert(
            "V_modelbased".to_string(),
            StataMatrix::new(
                k_total,
                k_total,
                stripes.clone(),
                stripes,
                vmb.iter()
                    .map(|&x| crate::session::MatrixCell::Finite(x))
                    .collect(),
            ),
        );
    }
    display.eform = !nohr;
    let mut result = EstimationResult {
        cmd: "stcox".to_string(),
        depvar: "_t".to_string(),
        title: "Cox regression".to_string(),
        stripes: md.expanded.spec.stripes(),
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: extra,
        esample: md.sample.kept_mask(),
        design: md.expanded.spec,
        absorbed_fe,
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.areg_sample_signature = frailty::signature(session, &result, &result.esample).ok();
    let created_sch = !sch_names.is_empty() || !scaledsch_names.is_empty();
    let created_base = basehc_name.is_some()
        || basech_name.is_some()
        || basesurv_name.is_some()
        || mgale_name.is_some();
    let created_vars = created_sch || created_base || created_effects.is_some();
    // Black-box: the order in which the new variables stand in the data.
    if created_base {
        let all_rows = vec![true; session.dataset().n_obs()];
        let CoxBaselineResult {
            basehc: bh_col,
            basechazard: bc_col,
            basesurv: bs_col,
            mgale: mg_col,
            ..
        } = compute_stcox_baseline(
            session,
            &result,
            &result.esample,
            &all_rows,
            basehc_name.is_some(),
            basech_name.is_some(),
            basesurv_name.is_some(),
            mgale_name.is_some(),
            true,
        )?;
        if let Some(ref name) = mgale_name {
            add_stcox_resid_variable(session, name, &mg_col, "martingale")?;
        }
        if let Some(ref name) = basesurv_name {
            add_stcox_resid_variable(session, name, &bs_col, "baseline survivor function")?;
        }
        if let Some(ref name) = basehc_name {
            add_stcox_resid_variable(session, name, &bh_col, "baseline hazard contribution")?;
        }
        if let Some(ref name) = basech_name {
            add_stcox_resid_variable(session, name, &bc_col, "cumulative baseline hazard")?;
        }
    }
    if created_sch {
        let all_rows = vec![true; session.dataset().n_obs()];
        let CoxSchoenfeldResult {
            sch: sch_cols,
            scaled: scaled_cols,
        } = compute_stcox_schoenfeld(
            session,
            &result,
            &result.esample,
            &all_rows,
            !sch_names.is_empty(),
            !scaledsch_names.is_empty(),
            false,
        )?;
        for (j, name) in sch_names.iter().enumerate() {
            let lbl: String = format!("Schoenfeld - {}", result.stripes[j].1)
                .chars()
                .take(80)
                .collect();
            add_stcox_resid_variable(session, name, &sch_cols[j], &lbl)?;
        }
        for (j, name) in scaledsch_names.iter().enumerate() {
            let lbl: String = format!("scaled Schoenfeld - {}", result.stripes[j].1)
                .chars()
                .take(80)
                .collect();
            add_stcox_resid_variable(session, name, &scaled_cols[j], &lbl)?;
        }
    }
    if let Some((name, values)) = &created_effects {
        add_stcox_resid_variable(session, name, values, "")?;
    }
    let fit = frailty.map(|_| result.clone());
    result.publish_with_display(session, level, display)?;
    if let Some(fit) = fit {
        write_frailty(session, &fit);
    }
    Ok(created_vars)
}

/// The group of `shared()` for each record, and how many records each group has.
fn shared_groups(
    session: &StataSession,
    name: &str,
    rows: &[usize],
    problem: &CoxProblem,
    force: bool,
) -> Result<(Vec<usize>, Vec<usize>), SessionError> {
    let (group, count) = exact_groups(session, name, rows)?;
    if count < 2 {
        return Err(SessionError::runtime(
            198,
            "shared() needs more than one group",
        ));
    }
    if count > 8_000 || !problem.d.contains(&true) {
        return Err(SessionError::not_implemented(
            "stcox, shared() with more than 8000 groups or without a failure",
        ));
    }
    // Every subject has to be there from the start on, without a gap.
    let subjects = match session.dataset().characteristic("_dta", "st_id") {
        Some(id) if !id.is_empty() => exact_groups(session, id, rows)?.0,
        _ => (0..rows.len()).collect(),
    };
    let mut records: Vec<usize> = (0..rows.len()).collect();
    records.sort_by(|&i, &j| {
        let by_time = problem.t0[i].total_cmp(&problem.t0[j]);
        subjects[i].cmp(&subjects[j]).then(by_time)
    });
    let mut before = None;
    let late = records.iter().any(|&i| {
        let goes_on = before.filter(|&j| subjects[j] == subjects[i]);
        before = Some(i);
        problem.t0[i] > goes_on.map_or(0.0, |j| problem.t[j])
    });
    if late && !force {
        return Err(SessionError::runtime(
            498,
            "shared() is not for subjects that enter after time 0 or are away for a while",
        ));
    }
    let mut sizes = vec![0; count];
    group.iter().for_each(|&g| sizes[g] += 1);
    Ok((group, sizes))
}

// ---------------------------------------------------------------------------------------------
// predict after stcox
// ---------------------------------------------------------------------------------------------

/// Log Kalbfleisch-Prentice baseline survivor factor `ln(alpha) <= 0` at one failure time:
/// solves `sum_{deaths} (w_i * e_i) / (1 - exp(-lambda * e_i)) = s0` for `lambda = -ln(alpha) > 0`
/// in log-space so extreme small `alpha` (e.g. `1e-120`) retains full IEEE-754 precision.
fn kp_ln_alpha(death_we: &[(f64, f64)], s0: f64) -> f64 {
    if death_we.is_empty() {
        return 0.0;
    }
    let dsum: f64 = death_we.iter().map(|&(w, e)| w * e).sum();
    if dsum >= s0 * (1.0 - 1e-12) {
        return f64::NEG_INFINITY;
    }
    if let &[(w, e)] = death_we {
        let ratio = (w * e) / s0;
        if ratio >= 1.0 {
            return f64::NEG_INFINITY;
        }
        return (-ratio).ln_1p() / e;
    }
    // `g(lambda) = sum (w*e) / (-expm1(-lambda*e)) - s0` is strictly decreasing in `lambda > 0`:
    // `g(0+) = +inf`, `g(+inf) = dsum - s0 < 0`.
    let g = |lambda: f64| -> f64 {
        death_we
            .iter()
            .map(|&(w, e)| {
                let denom = -(-lambda * e).exp_m1();
                if denom <= 0.0 {
                    f64::INFINITY
                } else {
                    (w * e) / denom
                }
            })
            .sum::<f64>()
            - s0
    };
    let mut lo = 0.0_f64;
    let mut hi = (dsum / (s0 - dsum)).ln_1p().max(1e-12);
    while g(hi) > 0.0 && hi < 1e12 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if g(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    -0.5 * (lo + hi)
}

fn kp_alpha(death_we: &[(f64, f64)], s0: f64) -> f64 {
    kp_ln_alpha(death_we, s0).exp()
}

/// Log baseline survivor factor at one failure time after `efron` (black-box Stata 19.5):
/// `sum_r ln(1 - e_r / (S0 - (r / d) * sum e)) / e_r`.
fn efron_ln_survivor_factor(death_e: &[f64], s0: f64) -> f64 {
    let d = death_e.len() as f64;
    let a0: f64 = death_e.iter().sum();
    let mut acc = 0.0;
    for (r, &e) in death_e.iter().enumerate() {
        let rs = s0 - (r as f64 / d) * a0;
        let ratio = e / rs;
        if ratio >= 1.0 {
            return f64::NEG_INFINITY;
        }
        acc += (-ratio).ln_1p() / e;
    }
    acc
}

fn efron_survivor_factor(death_e: &[f64], s0: f64) -> f64 {
    efron_ln_survivor_factor(death_e, s0).exp()
}

/// Baseline hazard contribution at one failure time after `efron` (black-box Stata 19.5):
/// `sum_r (1 - alpha_r)` where `alpha_r = (1 - e_r / (S0 - (r / d) * sum e))^(1 / e_r)`.
fn efron_basehc(death_e: &[f64], s0: f64) -> f64 {
    let d = death_e.len() as f64;
    let a0: f64 = death_e.iter().sum();
    let mut acc = 0.0;
    for (r, &e) in death_e.iter().enumerate() {
        let rs = s0 - (r as f64 / d) * a0;
        let ratio = e / rs;
        let alpha = if ratio >= 1.0 {
            0.0
        } else {
            ((-ratio).ln_1p() / e).exp()
        };
        acc += 1.0 - alpha;
    }
    acc
}

fn cox_deviance_residual(mg: f64, d_ind: f64) -> Option<f64> {
    let arg = d_ind - mg;
    if !mg.is_finite() || !arg.is_finite() || arg <= 0.0 {
        return None;
    }
    if mg == 0.0 {
        return Some(0.0);
    }
    let inner = -2.0 * (mg + d_ind * arg.ln());
    let val = mg.signum() * inner.max(0.0).sqrt();
    val.is_finite().then_some(val)
}

struct CoxBaselineResult {
    basehc: Vec<Option<f64>>,
    basechazard: Vec<Option<f64>>,
    basesurv: Vec<Option<f64>>,
    mgale: Vec<Option<f64>>,
    csnell: Vec<Option<f64>>,
    deviance: Vec<Option<f64>>,
}

/// Compute `stcox` baseline hazard contributions (`basehc`), cumulative baseline hazard
/// (`basechazard`), baseline survivor function (`basesurv`), and Cox–Snell / Martingale /
/// deviance residuals (`csnell`, `mgale`, `deviance`) over `esample` per stratum, honoring
/// fitted weights, offset, delayed entry, Breslow / Efron tie handling, and multi-record
/// subject aggregation (`partial = false` vs `partial = true`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn compute_stcox_baseline(
    session: &StataSession,
    est: &EstimationResult,
    esample: &[bool],
    mask: &[bool],
    need_hc: bool,
    need_ch: bool,
    need_surv: bool,
    need_resid: bool,
    partial_resid: bool,
) -> Result<CoxBaselineResult, SessionError> {
    let n_obs = session.dataset().n_obs();
    let mut basehc = vec![None; n_obs];
    let mut basechazard = vec![None; n_obs];
    let mut basesurv = vec![None; n_obs];
    let mut mgale = vec![None; n_obs];
    let mut csnell = vec![None; n_obs];
    let mut deviance = vec![None; n_obs];
    let rows: Vec<usize> = esample
        .iter()
        .take(n_obs)
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect();
    let strata = est.macros.get("strata").cloned();
    let offset_var = est.macros.get("offset").cloned();
    let st_id = session
        .dataset()
        .characteristic("_dta", "st_id")
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let efron = est.macros.get("method").map(String::as_str) == Some("efron")
        || est.macros.get("ties").map(String::as_str) == Some("efron");
    let weight_ast = if est.macros.contains_key("wtype") {
        est.macros
            .get("wexp")
            .map(|raw| raw.trim().trim_start_matches('=').trim())
            .filter(|s| !s.is_empty())
            .map(crate::runtime::expr::parse_expr)
            .transpose()?
    } else {
        None
    };
    let mut recs: Vec<CoxRecord> = Vec::with_capacity(rows.len());
    let times = ["_t", "_t0", "_d"].map(|name| data_of(session, name));
    let offset = offset_var.as_ref().map(|name| data_of(session, name));
    let frailty = frailty::of_rows(session, est, esample)?;
    let mut xb = XbRows::of_model(est, session.dataset());
    for &row in &rows {
        let [Some(t), Some(t0), Some(dv)] = times.map(|data| number_of(data, row)) else {
            continue;
        };
        let Some(xb) = xb.get(row)? else {
            continue;
        };
        let Some(off) = offset.map_or(Some(0.0), |data| number_of(data, row)) else {
            continue;
        };
        let w = if let Some(ref ast) = weight_ast {
            match crate::runtime::expr::eval_expr(ast, session, Some(row))? {
                StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() && v > 0.0 => v,
                _ => continue,
            }
        } else {
            1.0
        };
        let off = off + frailty.as_ref().map_or(0.0, |nu| nu[row]);
        let exp_xb = (xb + off).exp();
        let strata_key: Vec<Option<CellKey>> = match &strata {
            Some(s) => s
                .split_whitespace()
                .map(|v| cell_key(session, v, row))
                .collect(),
            None => Vec::new(),
        };
        recs.push(CoxRecord {
            row,
            t,
            t0,
            failed: dv != 0.0,
            exp_xb,
            weight: w,
            strata: strata_key,
        });
    }
    let mut groups: BTreeMap<Vec<Option<CellKey>>, Vec<usize>> = BTreeMap::new();
    for (i, r) in recs.iter().enumerate() {
        groups.entry(r.strata.clone()).or_default().push(i);
    }
    let need_cum_ch = need_ch || need_resid;
    // Per-record `(cs_partial, d_i)` keyed by `rec` index, used for subject-level aggregation.
    let mut rec_partial: Vec<Option<(f64, f64)>> = if need_resid {
        vec![None; recs.len()]
    } else {
        Vec::new()
    };
    let swept = SweptRecords::new(
        recs.iter().map(|r| r.weight * r.exp_xb).collect(),
        &[],
        recs.iter().filter(|r| r.failed).count(),
    );
    for members in groups.values() {
        let mut times: Vec<f64> = members
            .iter()
            .filter(|&&i| recs[i].failed)
            .map(|&i| recs[i].t)
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        // Per failure time, the weight of the others at risk and the failing records.
        let mut risk_sets: Vec<(f64, Vec<usize>)> = Vec::new();
        if let Some(swept) = &swept {
            let record = |i: usize| (i, recs[i].t0, recs[i].t, recs[i].failed);
            swept.sweep(
                &times,
                members.iter().map(|&i| record(i)),
                |_, dead, others| {
                    risk_sets.push((others.totals().0, dead.to_vec()));
                },
            );
            risk_sets.reverse();
        }
        let mut hc_at = Vec::with_capacity(if need_hc { times.len() } else { 0 });
        let mut cum_ch = Vec::with_capacity(if need_cum_ch { times.len() } else { 0 });
        let mut inc_fail = Vec::with_capacity(if need_resid { times.len() } else { 0 });
        // The same sum in twice the precision, for the small differences of late records.
        let mut exact_ch = Vec::with_capacity(if need_resid { times.len() } else { 0 });
        let mut exact = Twofold::default();
        let mut cum_surv = Vec::with_capacity(if need_surv { times.len() } else { 0 });
        let mut h = 0.0;
        let mut surv = 1.0;
        for (at, &tk) in times.iter().enumerate() {
            let (mut s0, look_at) = match risk_sets.get(at) {
                Some((others, dead)) => (*others, dead),
                None => (0.0, members),
            };
            let mut a0 = 0.0;
            let mut dcount = 0.0;
            let mut death_we: Vec<(f64, f64)> = Vec::new();
            for &i in look_at {
                let r = &recs[i];
                if r.t0 < tk && tk <= r.t {
                    s0 += r.weight * r.exp_xb;
                    if r.failed && r.t == tk {
                        a0 += r.weight * r.exp_xb;
                        dcount += r.weight;
                        death_we.push((r.weight, r.exp_xb));
                    }
                }
            }
            if need_hc {
                let hc = if efron {
                    let death_e: Vec<f64> = death_we.iter().map(|&(_, e)| e).collect();
                    efron_basehc(&death_e, s0)
                } else {
                    1.0 - kp_alpha(&death_we, s0)
                };
                hc_at.push(hc);
            }
            if need_surv {
                surv *= if efron {
                    let death_e: Vec<f64> = death_we.iter().map(|&(_, e)| e).collect();
                    efron_survivor_factor(&death_e, s0)
                } else {
                    kp_alpha(&death_we, s0)
                };
                cum_surv.push(surv);
            }
            if need_cum_ch {
                let inc = if efron {
                    (0..dcount as usize)
                        .map(|j| 1.0 / (s0 - (j as f64 / dcount) * a0))
                        .sum::<f64>()
                } else {
                    dcount / s0
                };
                h += inc;
                cum_ch.push(h);
                if need_resid {
                    let inc_f = if efron {
                        (0..dcount as usize)
                            .map(|j| (1.0 - (j as f64 / dcount)) / (s0 - (j as f64 / dcount) * a0))
                            .sum::<f64>()
                    } else {
                        inc
                    };
                    inc_fail.push(inc_f);
                    exact = exact.plus(Twofold::of(inc));
                    exact_ch.push(exact);
                }
            }
        }
        for &i in members {
            let r = &recs[i];
            let pos = times.partition_point(|&tk| tk <= r.t);
            if need_resid {
                let pos0 = times.partition_point(|&tk| tk <= r.t0);
                let before = |pos: usize| match pos {
                    0 => Twofold::default(),
                    _ => exact_ch[pos - 1],
                };
                let h_t = if r.failed && pos > 0 && times[pos - 1] == r.t {
                    before(pos - 1).plus(Twofold::of(inc_fail[pos - 1]))
                } else {
                    before(pos)
                };
                let cs_p = h_t.minus(before(pos0)).value() * r.exp_xb;
                let d_i = if r.failed { 1.0 } else { 0.0 };
                rec_partial[i] = Some((cs_p, d_i));
            }
            if !mask[r.row] {
                continue;
            }
            if need_hc && r.failed && pos > 0 && times[pos - 1] == r.t {
                basehc[r.row] = Some(hc_at[pos - 1]);
            }
            if need_ch {
                basechazard[r.row] = Some(if pos == 0 { 0.0 } else { cum_ch[pos - 1] });
            }
            if need_surv {
                basesurv[r.row] = Some(if pos == 0 { 1.0 } else { cum_surv[pos - 1] });
            }
        }
    }
    if need_resid {
        if partial_resid || st_id.is_none() {
            for (i, r) in recs.iter().enumerate() {
                if !mask[r.row] {
                    continue;
                }
                if let Some((cs_p, d_i)) = rec_partial[i] {
                    let mg_p = d_i - cs_p;
                    csnell[r.row] = Some(cs_p);
                    mgale[r.row] = Some(mg_p);
                    deviance[r.row] = cox_deviance_residual(mg_p, d_i);
                }
            }
        } else if let Some(ref idv) = st_id {
            // Multi-record subject-level aggregation: sum partial Cox–Snell and failure counts
            // over all in-sample records of each subject and post on the subject's last record.
            // Map key -> (sum_cs, sum_d, max_t, last_row, last_d_ind).
            let mut by_subj: BTreeMap<CellKey, (f64, f64, f64, usize, f64)> = BTreeMap::new();
            for (i, r) in recs.iter().enumerate() {
                let Some((cs_p, d_i)) = rec_partial[i] else {
                    continue;
                };
                let Some(key) = cell_key(session, idv, r.row) else {
                    continue;
                };
                by_subj
                    .entry(key)
                    .and_modify(|e| {
                        e.0 += cs_p;
                        e.1 += d_i;
                        if r.t > e.2 || (r.t == e.2 && r.row > e.3) {
                            e.2 = r.t;
                            e.3 = r.row;
                            e.4 = d_i;
                        }
                    })
                    .or_insert((cs_p, d_i, r.t, r.row, d_i));
            }
            for (_, (cs_s, d_s, _, last_row, last_d)) in by_subj {
                if !mask[last_row] {
                    continue;
                }
                let mg_s = d_s - cs_s;
                csnell[last_row] = Some(cs_s);
                mgale[last_row] = Some(mg_s);
                deviance[last_row] = cox_deviance_residual(mg_s, last_d);
            }
        }
    }
    Ok(CoxBaselineResult {
        basehc,
        basechazard,
        basesurv,
        mgale,
        csnell,
        deviance,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoxStat {
    Hr,
    Xb,
    Stdp,
    BaseHc,
    BaseChazard,
    BaseSurv,
    Mgale,
    Csnell,
    Deviance,
    Schoenfeld,
    ScaledSch,
    Effects,
}

/// The rows of `e(sample)`; none are left after `use` or without `_est_<name>` (black-box: r(111)).
fn live_cox_sample(session: &StataSession) -> Result<Vec<bool>, SessionError> {
    let sample = session.e_sample().filter(|rows| rows.contains(&true));
    sample.map(<[bool]>::to_vec).ok_or_else(|| lost_sample(111))
}

/// `predict [type] newvar|newvarlist|stub* [if] [in] [, hr xb stdp basehc basechazard basesurv
/// mgale csnell deviance partial schoenfeld scaledsch]` after `stcox`.
#[allow(clippy::too_many_lines)]
pub(crate) fn predict_stcox(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let has_tvc = est.macros.get("texp").is_some_and(|s| !s.trim().is_empty());
    let mut stat: Option<CoxStat> = None;
    let mut nooffset = false;
    let mut partial = false;
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        if abbrev(&lower, "nooffset", 5) {
            opt.no_arg()?;
            nooffset = true;
            continue;
        }
        if abbrev(&lower, "partial", 4) {
            opt.no_arg()?;
            partial = true;
            continue;
        }
        let s = if lower == "hr" && opt.arg.is_none() {
            CoxStat::Hr
        } else if lower == "xb" && opt.arg.is_none() {
            CoxStat::Xb
        } else if lower == "stdp" && opt.arg.is_none() {
            CoxStat::Stdp
        } else if lower == "basehc" && opt.arg.is_none() {
            CoxStat::BaseHc
        } else if abbrev(&lower, "basechazard", 5) && opt.arg.is_none() {
            CoxStat::BaseChazard
        } else if abbrev(&lower, "basesurv", 5) && opt.arg.is_none() {
            CoxStat::BaseSurv
        } else if abbrev(&lower, "mgale", 2) && opt.arg.is_none() {
            CoxStat::Mgale
        } else if abbrev(&lower, "csnell", 2) && opt.arg.is_none() {
            CoxStat::Csnell
        } else if abbrev(&lower, "deviance", 3) && opt.arg.is_none() {
            CoxStat::Deviance
        } else if abbrev(&lower, "schoenfeld", 3) && opt.arg.is_none() {
            CoxStat::Schoenfeld
        } else if abbrev(&lower, "scaledsch", 3) && opt.arg.is_none() {
            CoxStat::ScaledSch
        } else if abbrev(&lower, "effects", 3) && opt.arg.is_none() && !has_tvc {
            CoxStat::Effects
        } else if abbrev(&lower, "scores", 3)
            || abbrev(&lower, "esr", 3)
            || abbrev(&lower, "dfbeta", 3)
            || abbrev(&lower, "ldisplace", 2)
            || abbrev(&lower, "lmax", 2)
            || (has_tvc && lower == "effects")
        {
            if has_tvc {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed after stcox with tvc()", opt.name),
                ));
            }
            return Err(SessionError::not_implemented(format!(
                "predict, {} after stcox is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one statistic may be specified",
            ));
        }
        stat = Some(s);
    }
    let stat = stat.unwrap_or(CoxStat::Hr);
    if has_tvc && !matches!(stat, CoxStat::Hr | CoxStat::Xb | CoxStat::Stdp) {
        return Err(SessionError::runtime(
            198,
            "requested statistic not allowed after stcox with tvc()",
        ));
    }
    if partial && !matches!(stat, CoxStat::Mgale | CoxStat::Csnell | CoxStat::Deviance) {
        return Err(SessionError::runtime(198, "option partial not allowed"));
    }
    if nooffset
        && matches!(
            stat,
            CoxStat::BaseHc
                | CoxStat::BaseChazard
                | CoxStat::BaseSurv
                | CoxStat::Mgale
                | CoxStat::Csnell
                | CoxStat::Deviance
                | CoxStat::Schoenfeld
                | CoxStat::ScaledSch
                | CoxStat::Effects
        )
    {
        return Err(SessionError::runtime(198, "option nooffset not allowed"));
    }
    if stat == CoxStat::Effects && !est.macros.contains_key("shared") {
        return Err(SessionError::runtime(
            322,
            "option effects is only for stcox, shared()",
        ));
    }
    // Black-box Stata 19.5: after `stset, clear`, `hr`/`mgale`/`csnell`/`deviance` fail with
    // `r(119)` ("data not st"), `basehc`/`basechazard`/`basesurv`/`schoenfeld`/`scaledsch` fail
    // with `r(111)` (missing `_t`/`_t0`/`_d`), while `xb` and `stdp` still succeed (`rc = 0`).
    if matches!(
        stat,
        CoxStat::Hr | CoxStat::Mgale | CoxStat::Csnell | CoxStat::Deviance
    ) && (session.dataset().characteristic("_dta", "st_ver").is_none()
        || session.dataset().variable("_st").is_none())
    {
        return Err(SessionError::runtime(119, "data not st"));
    }
    if matches!(
        stat,
        CoxStat::BaseHc
            | CoxStat::BaseChazard
            | CoxStat::BaseSurv
            | CoxStat::Mgale
            | CoxStat::Csnell
            | CoxStat::Deviance
            | CoxStat::Schoenfeld
            | CoxStat::ScaledSch
    ) {
        for req in ["_t", "_t0", "_d"] {
            if session.dataset().variable(req).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {req} not found"),
                ));
            }
        }
    }
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let k = est.stripes.len();
    if matches!(stat, CoxStat::Schoenfeld | CoxStat::ScaledSch) {
        if k == 0 {
            return Err(SessionError::runtime(321, "no covariates in stcox model"));
        }
        let targets = parse_predict_targets(session, &head, k, session.default_numeric_type())?;
        if targets.vars.len() < k {
            return Err(SessionError::runtime(102, "too few variables specified"));
        }
        if targets.vars.len() > k {
            return Err(SessionError::runtime(103, "too many variables specified"));
        }
        est.design.validate_variables_present(session.dataset())?;
        session.materialize_deferred_esample();
        let esample_owned = live_cox_sample(session)?;
        let is_scaled = stat == CoxStat::ScaledSch;
        let CoxSchoenfeldResult {
            sch: sch_cols,
            scaled: scaled_cols,
        } = compute_stcox_schoenfeld(
            session,
            est,
            &esample_owned,
            &mask,
            !is_scaled,
            is_scaled,
            true,
        )?;
        let cols = if is_scaled { scaled_cols } else { sch_cols };
        for (j, (name, ty)) in targets.vars.iter().enumerate() {
            let full_lbl = if is_scaled {
                format!("Scaled Schoenfeld residual, {}", est.stripes[j].1)
            } else {
                format!("Schoenfeld residual, {}", est.stripes[j].1)
            };
            let lbl: String = full_lbl.chars().take(80).collect();
            add_prediction_variable(session, name, *ty, &cols[j], &lbl)?;
        }
        return Ok(());
    }
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    if targets.vars.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let (eval_design, eval_indices): (FittedDesignSpec, Vec<usize>) = if has_tvc {
        let mut d = est.design.clone();
        let mut idxs = Vec::new();
        let mut cols = Vec::new();
        for (i, c) in d.columns.into_iter().enumerate() {
            if c.stripe.0 != "tvc" {
                cols.push(c);
                idxs.push(i);
            }
        }
        d.columns = cols;
        (d, idxs)
    } else {
        (est.design.clone(), (0..k).collect())
    };
    eval_design.validate_variables_present(session.dataset())?;
    let offset_var = est.macros.get("offset").cloned();
    if let Some(ref ov) = offset_var
        && session.dataset().variable(ov).is_none()
    {
        return Err(SessionError::runtime(
            111,
            format!("variable {ov} not found"),
        ));
    }
    let n_obs = session.dataset().n_obs();
    let mut values: Vec<Option<f64>> = vec![None; n_obs];
    match stat {
        CoxStat::Hr | CoxStat::Xb | CoxStat::Stdp => {
            let takes_offset = !nooffset && matches!(stat, CoxStat::Hr | CoxStat::Xb);
            let offset = offset_var.as_deref().filter(|_| takes_offset);
            let offset = offset.map(|name| data_of(session, name));
            let beta: Vec<f64> = eval_indices.iter().map(|&j| est.b[j]).collect();
            let columns = 0..beta.len();
            let mut rows = XbRows::of_columns(&eval_design, session.dataset(), &beta, columns);
            let covariance = Covariance::new(&est.v, k);
            let mut x = Vec::new();
            for (row, &active) in mask.iter().enumerate() {
                if !active {
                    continue;
                }
                let Some(xb) = rows.get(row)? else {
                    continue;
                };
                let off = match offset {
                    Some(data) => match number_of(data, row) {
                        Some(v) => v,
                        None => continue,
                    },
                    None => 0.0,
                };
                let xb = xb + off;
                values[row] = Some(match stat {
                    CoxStat::Hr => xb.exp(),
                    CoxStat::Xb => xb,
                    _ => {
                        rows.nonzeros(row, &mut x)?;
                        for (column, _) in &mut x {
                            *column = eval_indices[*column];
                        }
                        covariance.quad_form(&x, &eval_indices).max(0.0).sqrt()
                    }
                });
            }
        }
        CoxStat::Effects => {
            session.materialize_deferred_esample();
            let sample = live_cox_sample(session)?;
            if let Some(nu) = frailty::of_rows(session, est, &sample)? {
                let rows = (0..n_obs).filter(|&row| mask[row] && sample[row]);
                rows.for_each(|row| values[row] = Some(nu[row]));
            }
        }
        CoxStat::BaseHc
        | CoxStat::BaseChazard
        | CoxStat::BaseSurv
        | CoxStat::Mgale
        | CoxStat::Csnell
        | CoxStat::Deviance => {
            session.materialize_deferred_esample();
            let esample_owned = live_cox_sample(session)?;
            let need_resid = matches!(stat, CoxStat::Mgale | CoxStat::Csnell | CoxStat::Deviance);
            let res = compute_stcox_baseline(
                session,
                est,
                &esample_owned,
                &mask,
                stat == CoxStat::BaseHc,
                stat == CoxStat::BaseChazard,
                stat == CoxStat::BaseSurv,
                need_resid,
                partial,
            )?;
            values = match stat {
                CoxStat::BaseHc => res.basehc,
                CoxStat::BaseChazard => res.basechazard,
                CoxStat::BaseSurv => res.basesurv,
                CoxStat::Mgale => res.mgale,
                CoxStat::Csnell => res.csnell,
                CoxStat::Deviance => res.deviance,
                _ => unreachable!(),
            };
        }
        CoxStat::Schoenfeld | CoxStat::ScaledSch => unreachable!("handled above"),
    }
    let label = match stat {
        CoxStat::Hr => "Predicted hazard ratio",
        CoxStat::Xb => "Linear prediction",
        CoxStat::Effects => "Shared log-frailty",
        CoxStat::Stdp => "S.E. of the prediction",
        CoxStat::BaseHc => "Baseline hazard contribution",
        CoxStat::BaseChazard => "Baseline cumulative hazard",
        CoxStat::BaseSurv => "Baseline survivor function",
        CoxStat::Mgale => "Martingale residual",
        CoxStat::Csnell => "Cox\u{2013}Snell residual",
        CoxStat::Deviance => "Deviance residual",
        CoxStat::Schoenfeld | CoxStat::ScaledSch => unreachable!("handled above"),
    };
    let (name, ty) = &targets.vars[0];
    add_prediction_variable(session, name, *ty, &values, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// sts (Kaplan-Meier / Nelson-Aalen) & stcurve
// ---------------------------------------------------------------------------------------------

pub(super) fn require_stset(session: &StataSession) -> Result<(), SessionError> {
    let ds = session.dataset();
    if ds.variable("_st").is_none()
        || ds.variable("_t").is_none()
        || ds.variable("_t0").is_none()
        || ds.variable("_d").is_none()
    {
        return Err(SessionError::runtime(119, "data not st"));
    }
    Ok(())
}

/// Execute `sts gen|list|graph|test ...` on `stset` survival data.
#[allow(clippy::too_many_lines)]
pub fn exec_sts(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    require_stset(session)?;
    let trimmed = rest.trim();
    let split = trimmed
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(trimmed.len());
    let (sub_raw, tail) = trimmed.split_at(split);
    let sub = sub_raw.to_ascii_lowercase();
    if !sub.is_empty() && "generate".starts_with(&sub) {
        exec_sts_gen(session, tail)
    } else if !sub.is_empty() && "list".starts_with(&sub) {
        exec_sts_list(session, tail)
    } else if !sub.is_empty() && "graph".starts_with(&sub) {
        exec_sts_graph(session, tail)
    } else if !sub.is_empty() && "test".starts_with(&sub) {
        let done = exec_sts_test(session, tail);
        if done.is_err() {
            session.r_returns_mut().clear();
        }
        done
    } else {
        Err(SessionError::not_implemented(format!("sts {sub_raw}")))
    }
}

/// A number that `sts generate` takes from a point of the curve and the normal quantile of its limits;
/// not a number is missing.
type OfPoint = fn(&KmPoint, f64) -> f64;

fn sts_function(name: &str) -> Result<OfPoint, SessionError> {
    fn if_failed(point: &KmPoint, value: f64) -> f64 {
        if point.has_fail { value } else { f64::NAN }
    }
    Ok(match name {
        "s" => |point, _| point.survivor,
        "f" => |point, _| 1.0 - point.survivor,
        "se(s)" | "se(f)" => |point, _| point.std_err(),
        "lb(s)" => |point, z| point.limit(z),
        "ub(s)" => |point, z| point.limit(-z),
        "h" => |point, _| point.hazard,
        "na" => |point, _| point.na_cumhaz,
        "se(na)" => |point, _| point.na_se(),
        "n" => |point, _| if_failed(point, point.at_risk),
        "d" => |point, _| if_failed(point, point.fail),
        _ => {
            let message = format!("sts generate function {name}");
            return Err(SessionError::not_implemented(message));
        }
    })
}

/// The records in the rows of `mask` that miss none of the variables `by`.
fn records_of_groups(
    session: &StataSession,
    mask: &[bool],
    by: &[String],
) -> Result<Records, SessionError> {
    let mut records = Records::read(session, mask)?;
    records.keep_complete(session.dataset(), by);
    Ok(records)
}

/// The risk sets of the `groups`, each by itself.
fn risk_sets<'a>(session: &StataSession, records: &'a Records, groups: &Groups) -> RiskSets<'a> {
    let threads = session.processors();
    let ends = ByTime::new(records.end.iter().copied().enumerate(), threads);
    RiskSets::new(records, ends, Some(groups), None, threads)
}

fn exec_sts_gen(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_vars: Vec<String> = Vec::new();
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    for opt in split_option_tokens(opts_raw) {
        let l = opt.name.to_ascii_lowercase();
        if l == "by" {
            by_vars.extend(crate::commands::resolve_varlist(
                session.dataset(),
                opt.arg.as_deref().unwrap_or("").trim(),
                false,
            )?);
        } else if crate::estimation::result::is_level_option(&l) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if l.len() >= 6 && "adjustfor".starts_with(&l) {
            return Err(SessionError::not_implemented("sts generate, adjustfor()"));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (assigns_raw, if_expr, in_range) = extract_if_in(main)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    // Parse one or more `newvar = func` pairs (e.g. `__S = s __N = n __D = d`).
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut cur = assigns_raw.trim();
    while !cur.is_empty() {
        let Some(eq_pos) = cur.find('=') else {
            return Err(SessionError::syntax("sts generate: expected newvar = func"));
        };
        let lhs = cur[..eq_pos].trim();
        let after_eq = cur[eq_pos + 1..].trim();
        let mut depth = 0usize;
        let mut end = after_eq.len();
        for (i, ch) in after_eq.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                c if c.is_whitespace() && depth == 0 => {
                    end = i;
                    break;
                }
                _ => {}
            }
        }
        let rhs = after_eq[..end].trim();
        if lhs.is_empty() || rhs.is_empty() {
            return Err(SessionError::syntax("sts generate: expected newvar = func"));
        }
        pairs.push((lhs.to_string(), rhs.to_ascii_lowercase()));
        cur = after_eq[end..].trim();
    }
    if pairs.is_empty() {
        return Err(SessionError::syntax("sts generate: expected newvar = func"));
    }

    let records = records_of_groups(session, &mask, &by_vars)?;
    let n_obs = session.dataset().n_obs();
    let mut out_vecs: Vec<Vec<Option<f64>>> = vec![vec![None; n_obs]; pairs.len()];
    if !records.is_empty() {
        let functions = pairs.iter().map(|(_, name)| sts_function(name));
        let functions = functions.collect::<Result<Vec<_>, _>>()?;
        let z = critical_value(level);
        let groups = Groups::sorted(session.dataset(), &by_vars, &records);
        let mut risk = risk_sets(session, &records, &groups);
        // The last points that are within `1e-12` of the time: the first one of them counts.
        let mut near: VecDeque<KmPoint> = VecDeque::new();
        for group in 0..groups.len() {
            near.clear();
            each_point(&mut risk, group, |point, ending| {
                let is_far = |other: &KmPoint| other.time - point.time < -1e-12;
                match near.back().is_some_and(is_far) {
                    true => near.clear(),
                    false => near.retain(|other| !is_far(other)),
                }
                near.push_back(point.clone());
                for (values, function) in out_vecs.iter_mut().zip(&functions) {
                    let value = function(&near[0], z);
                    let value = value.is_finite().then_some(value);
                    for &(_, record) in ending {
                        values[records.rows[record as usize]] = value;
                    }
                }
            });
        }
    }

    for ((vname, func), vals) in pairs.into_iter().zip(out_vecs) {
        add_prediction_variable(
            session,
            &vname,
            StataStorageType::Double,
            &vals,
            &format!("sts {func}"),
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StsListMode {
    Survivor,
    Failure,
    CumHaz,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HazardKernel {
    Epanechnikov,
    Epan2,
    Biweight,
    Cosine,
    Gaussian,
    Parzen,
    Rectangle,
    Triangle,
}

impl HazardKernel {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let l = raw.trim().to_ascii_lowercase();
        if l.len() >= 2 && "epanechnikov".starts_with(&l) {
            Ok(Self::Epanechnikov)
        } else if l == "epan2" {
            Ok(Self::Epan2)
        } else if l.len() >= 2 && "biweight".starts_with(&l) {
            Ok(Self::Biweight)
        } else if l.len() >= 3 && "cosine".starts_with(&l) {
            Ok(Self::Cosine)
        } else if l.len() >= 3 && "gaussian".starts_with(&l) {
            Ok(Self::Gaussian)
        } else if l.len() >= 3 && "parzen".starts_with(&l) {
            Ok(Self::Parzen)
        } else if l.len() >= 3 && "rectangle".starts_with(&l) {
            Ok(Self::Rectangle)
        } else if l.len() >= 3 && "triangle".starts_with(&l) {
            Ok(Self::Triangle)
        } else {
            Err(SessionError::runtime(198, format!("invalid kernel({raw})")))
        }
    }

    fn eval(self, u: f64) -> f64 {
        let a = u.abs();
        match self {
            Self::Epanechnikov => {
                let s5 = 5.0_f64.sqrt();
                if a < s5 {
                    0.75 * (1.0 - u * u / 5.0) / s5
                } else {
                    0.0
                }
            }
            Self::Epan2 => {
                if a < 1.0 {
                    0.75 * (1.0 - u * u)
                } else {
                    0.0
                }
            }
            Self::Biweight => {
                if a < 1.0 {
                    (15.0 / 16.0) * (1.0 - u * u).powi(2)
                } else {
                    0.0
                }
            }
            Self::Cosine => {
                if a < 0.5 {
                    1.0 + (2.0 * std::f64::consts::PI * u).cos()
                } else {
                    0.0
                }
            }
            Self::Gaussian => (-0.5 * u * u).exp() / (2.0 * std::f64::consts::PI).sqrt(),
            Self::Parzen => {
                if a <= 0.5 {
                    4.0 / 3.0 - 8.0 * a * a + 8.0 * a * a * a
                } else if a <= 1.0 {
                    (8.0 / 3.0) * (1.0 - a).powi(3)
                } else {
                    0.0
                }
            }
            Self::Rectangle => {
                if a < 1.0 {
                    0.5
                } else {
                    0.0
                }
            }
            Self::Triangle => {
                if a < 1.0 {
                    1.0 - a
                } else {
                    0.0
                }
            }
        }
    }
}

/// Stata Silverman default half-width over distinct sorted failure times:
/// `0.9 * min(sd, iqr/1.349) * n^(-0.2)`.
fn silverman_hazard_bandwidth(fail_times: &[f64]) -> f64 {
    let n = fail_times.len();
    if n < 2 {
        return 1.0;
    }
    let nf = n as f64;
    let mean = fail_times.iter().sum::<f64>() / nf;
    let sd = (fail_times.iter().map(|&t| (t - mean).powi(2)).sum::<f64>() / (nf - 1.0)).sqrt();
    let pairs: Vec<(f64, f64)> = fail_times.iter().map(|&t| (t, 1.0)).collect();
    let qs = crate::commands::data_glue::pctile_cuts(&pairs, &[25.0, 75.0], false);
    let iqr = (qs[1] - qs[0]).max(0.0);
    let spread = if iqr > 0.0 { sd.min(iqr / 1.349) } else { sd };
    (0.9 * spread * nf.powf(-0.2)).max(1e-6)
}

/// Evaluate Stata's kernel-smoothed hazard curve on a 101-point uniform grid over
/// `[lo, hi]`, restricted to `[fail_min + bw, fail_max - bw]` unless `noboundary`.
fn compute_smoothed_hazard_curve(
    fail_times: &[f64],
    dh: &[f64],
    range_opt: Option<(f64, f64)>,
    width_opt: Option<f64>,
    kernel: HazardKernel,
    noboundary: bool,
) -> Vec<(f64, f64)> {
    if fail_times.is_empty() {
        return Vec::new();
    }
    let fail_min = fail_times.first().copied().unwrap_or(0.0);
    let fail_max = fail_times.last().copied().unwrap_or(1.0);
    let (lo, hi) = range_opt.unwrap_or((fail_min, fail_max));
    let bw = width_opt.unwrap_or_else(|| silverman_hazard_bandwidth(fail_times));
    let raw_grid: Vec<f64> = if hi > lo {
        (0..=100)
            .map(|k| lo + (hi - lo) * (k as f64) / 100.0)
            .collect()
    } else {
        vec![lo]
    };
    let grid: Vec<f64> = if noboundary {
        raw_grid
    } else {
        let b_lo = fail_min + bw;
        let b_hi = fail_max - bw;
        let eps = 1e-12 * (fail_max - fail_min).abs().max(1.0);
        raw_grid
            .into_iter()
            .filter(|&t| t >= b_lo - eps && t <= b_hi + eps)
            .collect()
    };
    grid.into_iter()
        .map(|t| {
            let mut acc = 0.0;
            for (&tj, &jump) in fail_times.iter().zip(dh) {
                acc += kernel.eval((t - tj) / bw) * jump / bw;
            }
            (t, acc)
        })
        .collect()
}

/// Validate a cosmetic/twoway option shared by `sts graph` and `stcurve`.
/// Enforces Stata's single-use vs repeatable rules (passing `is_stcurve` because
/// `stcurve` passes line options through to `twoway` while `sts graph` parses them once).
fn validate_surv_plot_cosmetic_opt(
    opt: &crate::commands::ParsedOption,
    seen: &mut std::collections::HashSet<String>,
    is_stcurve: bool,
) -> Result<bool, SessionError> {
    let l = opt.name.to_ascii_lowercase();
    let is_indexed_opts = |prefix: &str| {
        l.strip_prefix(prefix)
            .and_then(|s| s.strip_suffix("opts"))
            .is_some_and(|mid| !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit()))
    };
    let flag_only = matches!(
        l.as_str(),
        "nodraw"
            | "ci"
            | "censor"
            | "lost"
            | "noshow"
            | "noorigin"
            | "origin"
            | "enter"
            | "atrisk"
            | "separate"
            | "alpha1"
            | "unconditional"
    );
    if flag_only {
        opt.no_arg()?;
        if !seen.insert(l) {
            return Err(SessionError::runtime(
                198,
                format!("option {} specified more than once", opt.name),
            ));
        }
        return Ok(true);
    }
    if l == "risktable" {
        return Ok(true);
    }
    let repeatable_specs: &[(&str, usize)] = &[
        ("title", 2),
        ("subtitle", 3),
        ("note", 4),
        ("caption", 3),
        ("xtitle", 2),
        ("ytitle", 2),
        ("xlabels", 2),
        ("ylabels", 2),
        ("xscale", 3),
        ("yscale", 3),
        ("xticks", 4),
        ("yticks", 4),
        ("xmticks", 3),
        ("ymticks", 3),
        ("xmlabels", 3),
        ("ymlabels", 3),
        ("xline", 3),
        ("yline", 3),
        ("text", 4),
        ("ttext", 5),
        ("ttitle", 2),
        ("legend", 3),
        ("graphregion", 6),
        ("plotregion", 5),
        ("byopts", 6),
        ("t1title", 2),
        ("t2title", 2),
        ("b1title", 2),
        ("b2title", 2),
        ("l1title", 2),
        ("l2title", 2),
        ("r1title", 2),
        ("r2title", 2),
        ("clpattern", 3),
        ("clcolor", 3),
        ("clwidth", 3),
        ("plotopts", 8),
    ];
    let line_specs: &[(&str, usize)] = &[
        ("lpattern", 2),
        ("lcolor", 2),
        ("lwidth", 2),
        ("connect", 1),
    ];
    let single_specs: &[(&str, usize)] = &[
        ("scheme", 3),
        ("xsize", 4),
        ("ysize", 4),
        ("fxsize", 5),
        ("fysize", 5),
        ("scale", 5),
        ("aspectratio", 6),
        ("ciopts", 6),
        ("play", 4),
        ("censored", 4),
        ("tmax", 4),
        ("tmin", 4),
        ("per", 3),
    ];
    let opt_is = |name: &str, full: &str, min: usize| name.len() >= min && full.starts_with(name);
    let repeatable_match = repeatable_specs
        .iter()
        .find(|&&(full, min)| opt_is(&l, full, min))
        .map(|&(full, _)| full)
        .or_else(|| {
            if is_stcurve {
                line_specs
                    .iter()
                    .find(|&&(full, min)| opt_is(&l, full, min))
                    .map(|&(full, _)| full)
            } else {
                None
            }
        })
        .or_else(|| {
            if is_indexed_opts("plot") || is_indexed_opts("ci") {
                Some("indexed_opts")
            } else {
                None
            }
        });
    let single_match = if repeatable_match.is_none() {
        single_specs
            .iter()
            .find(|&&(full, min)| opt_is(&l, full, min))
            .map(|&(full, _)| full)
            .or_else(|| {
                if !is_stcurve {
                    line_specs
                        .iter()
                        .find(|&&(full, min)| opt_is(&l, full, min))
                        .map(|&(full, _)| full)
                } else {
                    None
                }
            })
    } else {
        None
    };
    if let Some(canon) = repeatable_match.or(single_match) {
        let Some(arg_val) = opt.arg.as_deref() else {
            return Err(SessionError::runtime(
                198,
                format!("option {}() requires an argument", opt.name),
            ));
        };
        if canon == "xlabels" || canon == "ylabels" {
            crate::estimation::estat::validate_axis_label_arg(&opt.name, arg_val)?;
        } else if canon == "xscale" || canon == "yscale" {
            crate::estimation::estat::validate_axis_scale_arg(&opt.name, arg_val)?;
        }
        if single_match.is_some() && !seen.insert(canon.to_string()) {
            return Err(SessionError::runtime(
                198,
                format!("option {}() specified more than once", opt.name),
            ));
        }
        return Ok(true);
    }
    Ok(false)
}

/// Split a compound `addplot(...)` body into individual subplot specifications, handling both
/// parenthesized groups `(line z time) (scatter z time)` and `||`-separated plots.
fn split_addplot_subplots(raw: &str) -> Result<Vec<String>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut parts: Vec<String> = Vec::new();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut in_quote = false;
    let mut depth = 0usize;
    let mut start = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quote = !in_quote;
            i += 1;
            continue;
        }
        if !in_quote {
            if b == b'(' {
                if depth == 0 && trimmed[start..i].trim().is_empty() {
                    start = i;
                }
                depth += 1;
                i += 1;
                continue;
            }
            if b == b')' {
                if depth == 0 {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid addplot({raw})"),
                    ));
                }
                depth -= 1;
                i += 1;
                if depth == 0 && trimmed[start..].starts_with('(') {
                    let inner = trimmed[start + 1..i - 1].trim();
                    if !inner.is_empty() {
                        parts.push(inner.to_string());
                    }
                    start = i;
                }
                continue;
            }
            if depth == 0 && i + 1 < bytes.len() && b == b'|' && bytes[i + 1] == b'|' {
                let seg = trimmed[start..i].trim();
                if !seg.is_empty() {
                    parts.push(seg.to_string());
                }
                i += 2;
                start = i;
                continue;
            }
        }
        i += 1;
    }
    if depth != 0 || in_quote {
        return Err(SessionError::runtime(
            198,
            format!("invalid addplot({raw})"),
        ));
    }
    let tail = trimmed[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    Ok(parts)
}

/// Validate `addplot(...)` argument on `sts graph`.
/// Empty `addplot()` is a valid no-op in Stata; `twoway ...` inside `addplot()` is invalid;
/// compound `(line z time) (scatter z time)` plots validate each subplot and its varlist arity.
fn validate_surv_addplot(session: &StataSession, arg: &str) -> Result<(), SessionError> {
    for body in split_addplot_subplots(arg)? {
        crate::commands::graphics::validate_twoway_addplot_segment(session, &body)?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn exec_sts_list(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_vars: Vec<String> = Vec::new();
    let mut by_seen = false;
    let mut saving: Option<(String, bool)> = None;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let mut level_seen = false;
    let mut mode: Option<StsListMode> = None;
    let mut at_times: Option<Vec<f64>> = None;
    let mut enter_opt = false;
    let mut seen_flags: std::collections::HashSet<String> = std::collections::HashSet::new();
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let set_mode =
            |slot: &mut Option<StsListMode>, m: StsListMode| -> Result<(), SessionError> {
                opt.no_arg()?;
                if slot.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one function may be specified on sts list",
                    ));
                }
                *slot = Some(m);
                Ok(())
            };
        if l == "by" || l == "strata" {
            if by_seen {
                return Err(SessionError::runtime(
                    198,
                    format!("option {}() specified more than once", opt.name),
                ));
            }
            by_seen = true;
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    SessionError::runtime(198, format!("{}() requires varlist", opt.name))
                })?;
            by_vars.extend(crate::commands::resolve_varlist(
                session.dataset(),
                arg,
                false,
            )?);
        } else if l == "saving" {
            if saving.is_some() {
                return Err(SessionError::syntax(
                    "option saving() specified more than once",
                ));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            saving = Some(crate::commands::graphics::parse_saving_spec(
                arg, false, false,
            )?);
        } else if l == "at" {
            if at_times.is_some() {
                return Err(SessionError::syntax("option at() specified more than once"));
            }
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            if arg.is_empty() {
                return Err(SessionError::runtime(121, "invalid numlist"));
            }
            let expanded = crate::runtime::ado_loader::expand_numlist(arg)
                .map_err(|_| SessionError::runtime(121, format!("invalid numlist: {arg}")))?;
            if expanded.is_empty() {
                return Err(SessionError::runtime(121, "invalid numlist"));
            }
            at_times = Some(expanded);
        } else if crate::estimation::result::is_level_option(&l) {
            if level_seen {
                return Err(SessionError::runtime(
                    198,
                    "option level() specified more than once",
                ));
            }
            level_seen = true;
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if l.len() >= 6 && "adjustfor".starts_with(&l) {
            return Err(SessionError::not_implemented("sts list, adjustfor()"));
        } else if l == "failure" {
            set_mode(&mut mode, StsListMode::Failure)?;
        } else if l == "cumhaz" || l == "na" {
            set_mode(&mut mode, StsListMode::CumHaz)?;
        } else if l == "survival" || l == "survivor" {
            set_mode(&mut mode, StsListMode::Survivor)?;
        } else if matches!(l.as_str(), "compare" | "enter" | "noshow") {
            opt.no_arg()?;
            if !seen_flags.insert(l.clone()) {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} specified more than once", opt.name),
                ));
            }
            if l == "enter" {
                enter_opt = true;
            }
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let list_mode = mode.unwrap_or(StsListMode::Survivor);
    let (_, if_expr, in_range) = extract_if_in(main)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let records = records_of_groups(session, &mask, &by_vars)?;
    if records.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let (groups, texts) = Groups::by_text(session.dataset(), &by_vars, &records);
    let mut risk = risk_sets(session, &records, &groups);
    let entries = enter_opt.then(|| {
        let starts = records.start.iter().copied().enumerate();
        ByTime::new(starts, session.processors()).split(&groups)
    });
    // The sum of the weights of some records, in the order of the data.
    let weight_of = |records_of: &mut dyn Iterator<Item = &u32>| -> f64 {
        records_of
            .map(|&record| records.weight(record as usize))
            .sum()
    };

    let z = critical_value(level);
    let shown = session.output_enabled() || saving.is_some();
    let mut all_rows: Vec<(usize, KmPoint, f64)> = Vec::new();
    for (g, text) in texts.iter().enumerate().filter(|_| shown) {
        let mut full_curve: Vec<KmPoint> = Vec::new();
        each_point(&mut risk, g, |point, _| full_curve.push(point.clone()));
        let ends = risk.stratum(g);
        let max_obs_t = ends
            .last()
            .map_or(f64::NEG_INFINITY, |last| time_of(last.0));
        let curve: Vec<(KmPoint, f64)> = if let Some(ref req_times) = at_times {
            let mut prev_t = f64::NEG_INFINITY;
            req_times
                .iter()
                .map(|&t_req| {
                    // Nothing ends after a missing time, as in `at(1 . 5)`.
                    let is_after = |end: &TimedRecord| time_of(end.0) > prev_t;
                    let from = ends.partition_point(|end| !is_after(end));
                    let to = ends.partition_point(|end| time_of(end.0) <= t_req);
                    let ending = ends.get(from..to).unwrap_or(&[]);
                    let mut ending: Vec<u32> = ending.iter().map(|end| end.1).collect();
                    ending.sort_unstable();
                    let failed = |record: &&u32| records.failed[**record as usize];
                    let fail = weight_of(&mut ending.iter().filter(failed));
                    let lost = weight_of(&mut ending.iter().filter(|record| !failed(record)));
                    prev_t = t_req;
                    let pos = full_curve.partition_point(|pt| pt.time <= t_req);
                    let base = pos.checked_sub(1).map(|last| &full_curve[last]);
                    let mut pt = match base {
                        // Black-box Stata 19.5: `sts list, at(...)` leaves survival/failure/
                        // cumhaz, std_err, lb, ub missing beyond the last observed time.
                        _ if t_req > max_obs_t => KmPoint::bare(t_req, f64::NAN, f64::NAN),
                        Some(base) => base.clone(),
                        None => KmPoint::bare(t_req, 1.0, 0.0),
                    };
                    pt.at_risk = base.map_or(0.0, |base| base.at_risk);
                    (pt.time, pt.fail, pt.lost) = (t_req, fail, lost);
                    (pt, 0.0)
                })
                .collect()
        } else if enter_opt {
            let mut out = Vec::with_capacity(full_curve.len() + 1);
            let entries = entries.as_ref().map_or(&[][..], |entries| entries.group(g));
            let entering_at = |time: f64| -> f64 {
                let from = entries.partition_point(|entry| time_of(entry.0) < time);
                let same = |entry: &&TimedRecord| time_of(entry.0) == time;
                let entering = entries[from..].iter().take_while(same);
                weight_of(&mut entering.map(|entry| &entry.1))
            };
            let enter0 = entering_at(0.0);
            if enter0 > 0.0 && full_curve.first().is_none_or(|p| p.time > 0.0) {
                out.push((KmPoint::bare(0.0, 1.0, 0.0), enter0));
            }
            for pt in full_curve {
                let entering = entering_at(pt.time);
                out.push((pt, entering));
            }
            out
        } else {
            full_curve.into_iter().map(|pt| (pt, 0.0)).collect()
        };
        if session.output_enabled() {
            let key = text.join(" ");
            if !key.is_empty() {
                session.write_output_line(&format!("-> {} = {key}", by_vars.join(" ")));
            }
            let fn_hdr = match list_mode {
                StsListMode::Survivor => "Survivor",
                StsListMode::Failure => "Failure",
                StsListMode::CumHaz => "CumHaz",
            };
            session.write_output_line(&format!(
                "  Time    At risk   Fail   Lost   {fn_hdr:>8}   Std. err."
            ));
            let mut line = String::new();
            for (pt, _) in &curve {
                let (val, se) = match list_mode {
                    StsListMode::Survivor => (pt.survivor, pt.std_err()),
                    StsListMode::Failure => (1.0 - pt.survivor, pt.std_err()),
                    StsListMode::CumHaz => (pt.na_cumhaz, pt.na_se()),
                };
                line.clear();
                push_number(&mut line, pt.time, 6, 2);
                for (value, width, decimals) in [
                    (pt.at_risk, 10, 0),
                    (pt.fail, 6, 0),
                    (pt.lost, 6, 0),
                    (val, 10, 4),
                    (se, 10, 4),
                ] {
                    line.push(' ');
                    push_number(&mut line, value, width, decimals);
                }
                session.write_output_line(&line);
            }
        }
        if saving.is_some() {
            all_rows.extend(
                curve
                    .into_iter()
                    .map(|(point, entering)| (g, point, entering)),
            );
        }
    }

    if let Some((raw_path, replace)) = saving {
        use crate::dataset::{PackedCol, PackedDouble, StataDataset};
        let mut path = session.lexical_path(&raw_path);
        if path.extension().is_none() {
            path.set_extension("dta");
        }
        let resolved = session.authorize_path(&path, crate::session::PathAccess::Write)?;
        let mut ds = StataDataset::new();
        ds.set_obs(all_rows.len())?;
        let mk_dbl = |vals: Vec<f64>| {
            ColumnData::Double(PackedCol::from(
                vals.into_iter()
                    .map(|v| {
                        if v.is_finite() {
                            StataNum::Finite(v).to_packed_double()
                        } else {
                            PackedDouble::MISSING_DOT
                        }
                    })
                    .collect::<Vec<_>>(),
            ))
        };
        for bname in &by_vars {
            let cells = column(session, bname);
            let row_of = |group: usize| records.rows[groups.first[group]];
            let col_data = if cells.is_numeric() {
                let value = |group| cells.get_num(row_of(group)).and_then(StataNum::finite);
                let values = (0..groups.len()).map(|group| value(group).unwrap_or(f64::NAN));
                let values: Vec<f64> = values.collect();
                mk_dbl(all_rows.iter().map(|row| values[row.0]).collect())
            } else {
                let text = |group| cells.str_bytes_at(row_of(group)).unwrap_or_default();
                let texts: Vec<&[u8]> = (0..groups.len()).map(text).collect();
                let max_len = texts.iter().map(|text| text.len()).max();
                let max_len = max_len.unwrap_or(1).clamp(1, 2045);
                let mut col =
                    crate::dataset::FixedStrColumn::with_capacity(max_len as u16, all_rows.len());
                for row in &all_rows {
                    col.push_clipped_bytes(texts[row.0]);
                }
                ColumnData::Str(col)
            };
            ds.add_variable(StataVariable::new(bname.clone(), col_data))?;
        }
        let of = |value: &dyn Fn(&KmPoint) -> f64| -> Vec<f64> {
            all_rows.iter().map(|(_, point, _)| value(point)).collect()
        };
        // Not a number, which stands for a missing value, stays one here.
        let without = |value: f64| 1.0 - value;
        let cumhaz_limit = |point: &KmPoint, z: f64| {
            let (hazard, error) = (point.na_cumhaz, point.na_se());
            match hazard.is_finite() && hazard > 0.0 && error.is_finite() && error > 0.0 {
                true => hazard * (z * error / hazard).exp(),
                false => f64::NAN,
            }
        };
        let (fn_col_name, fn_col_lbl, fn_vals, se_vals, lb_vals, ub_vals) = match list_mode {
            StsListMode::Survivor => (
                "survivor",
                "Survivor function",
                of(&|point| point.survivor),
                of(&|point| point.std_err()),
                of(&|point| point.limit(z)),
                of(&|point| point.limit(-z)),
            ),
            StsListMode::Failure => (
                "failure",
                "Failure function",
                of(&|point| without(point.survivor)),
                of(&|point| point.std_err()),
                of(&|point| without(point.limit(-z))),
                of(&|point| without(point.limit(z))),
            ),
            StsListMode::CumHaz => (
                "cumhaz",
                "Nelson-Aalen cumulative hazard",
                of(&|point| point.na_cumhaz),
                of(&|point| point.na_se()),
                of(&|point| cumhaz_limit(point, -z)),
                of(&|point| cumhaz_limit(point, z)),
            ),
        };
        let mut cols: Vec<(&str, Vec<f64>, &str)> = vec![(
            "time",
            all_rows.iter().map(|(_, p, _)| p.time).collect(),
            "Time",
        )];
        if at_times.is_some() {
            cols.push((
                "begin",
                all_rows.iter().map(|(_, p, _)| p.at_risk).collect(),
                "Beg. total",
            ));
            cols.push((
                "fail",
                all_rows.iter().map(|(_, p, _)| p.fail).collect(),
                "Fail",
            ));
        } else {
            cols.push((
                "at_risk",
                all_rows.iter().map(|(_, p, _)| p.at_risk).collect(),
                "At risk",
            ));
            cols.push((
                "fail",
                all_rows.iter().map(|(_, p, _)| p.fail).collect(),
                "Fail",
            ));
            if enter_opt {
                cols.push((
                    "lost",
                    all_rows.iter().map(|(_, p, _)| p.lost).collect(),
                    "Lost",
                ));
                cols.push((
                    "enter",
                    all_rows.iter().map(|(_, _, e)| *e).collect(),
                    "Enter",
                ));
            } else if !by_vars.is_empty() {
                cols.push((
                    "net_lost",
                    all_rows.iter().map(|(_, p, _)| p.lost).collect(),
                    "Net lost",
                ));
            } else {
                cols.push((
                    "lost",
                    all_rows.iter().map(|(_, p, _)| p.lost).collect(),
                    "Lost",
                ));
            }
        }
        cols.push((fn_col_name, fn_vals, fn_col_lbl));
        cols.push(("std_err", se_vals, "Std. error"));
        cols.push(("lb", lb_vals, "Lower bound of conf. int."));
        cols.push(("ub", ub_vals, "Upper bound of conf. int."));
        for (name, vals, lbl) in cols {
            let mut v = StataVariable::new(name.to_string(), mk_dbl(vals));
            v.label = Some(lbl.to_string());
            ds.add_variable(v)?;
        }
        session.fs_write_dta(&ds, &resolved, replace)?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn exec_sts_graph(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_vars: Vec<String> = Vec::new();
    let mut name_opt: Option<(String, bool)> = None;
    let mut saving_opt: Option<(String, bool)> = None;
    let mut curve_mode: Option<&str> = None;
    let mut width_opt: Option<f64> = None;
    let mut width_seen = false;
    let mut kernel_opt: Option<HazardKernel> = None;
    let mut noboundary = false;
    let mut level_seen = false;
    let mut seen_cosmetic: std::collections::HashSet<String> = std::collections::HashSet::new();
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().unwrap_or("").trim();
        let set_mode = |slot: &mut Option<&str>, m: &'static str| -> Result<(), SessionError> {
            opt.no_arg()?;
            if slot.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one curve type may be specified on sts graph",
                ));
            }
            *slot = Some(m);
            Ok(())
        };
        if l == "by" || l == "strata" {
            if arg.is_empty() {
                return Err(SessionError::runtime(
                    198,
                    format!("{}() requires a varlist", opt.name),
                ));
            }
            // Black-box Stata 19.5: `sts graph` accepts repeated `by(g) by(g)` (last wins).
            by_vars = crate::commands::resolve_varlist(session.dataset(), arg, false)?;
        } else if l == "survival" || l == "survivor" {
            set_mode(&mut curve_mode, "survival")?;
        } else if l == "failure" {
            set_mode(&mut curve_mode, "failure")?;
        } else if l == "cumhaz" || l == "na" {
            set_mode(&mut curve_mode, "cumhaz")?;
        } else if l == "hazard" {
            set_mode(&mut curve_mode, "hazard")?;
        } else if l == "width" {
            if width_seen {
                return Err(SessionError::runtime(
                    198,
                    "option width() specified more than once",
                ));
            }
            let arg_trimmed = arg.trim();
            width_seen = true;
            if !arg_trimmed.is_empty() {
                for tok in arg_trimmed.split_whitespace() {
                    let w: f64 = tok.parse().map_err(|_| {
                        SessionError::runtime(7, format!("'{tok}' found where number expected"))
                    })?;
                    if !w.is_finite() || w < 0.0 {
                        return Err(SessionError::runtime(198, format!("invalid width({arg})")));
                    }
                    if w > 0.0 && width_opt.is_none() {
                        width_opt = Some(w);
                    }
                }
            }
        } else if l == "kernel" {
            if kernel_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option kernel() specified more than once",
                ));
            }
            kernel_opt = Some(HazardKernel::parse(arg)?);
        } else if l == "noboundary" {
            opt.no_arg()?;
            if noboundary {
                return Err(SessionError::runtime(
                    198,
                    "option noboundary specified more than once",
                ));
            }
            noboundary = true;
        } else if crate::estimation::result::is_level_option(&l) {
            if level_seen {
                return Err(SessionError::runtime(
                    198,
                    "option level() specified more than once",
                ));
            }
            level_seen = true;
            let _ = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if l == "name" {
            if name_opt.is_some() {
                return Err(SessionError::syntax(
                    "option name() specified more than once",
                ));
            }
            name_opt = Some(crate::commands::graphics::parse_name_spec(arg)?);
        } else if l == "saving" {
            if saving_opt.is_some() {
                return Err(SessionError::syntax(
                    "option saving() specified more than once",
                ));
            }
            saving_opt = Some(crate::commands::graphics::parse_saving_spec(
                arg, true, true,
            )?);
        } else if l == "addplot" {
            if !seen_cosmetic.insert("addplot".to_string()) {
                return Err(SessionError::runtime(
                    198,
                    "option addplot() specified more than once",
                ));
            }
            validate_surv_addplot(session, arg)?;
        } else if validate_surv_plot_cosmetic_opt(&opt, &mut seen_cosmetic, false)? {
            // Validated cosmetic option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let failure_curve = curve_mode == Some("failure");
    let cumhaz = curve_mode == Some("cumhaz");
    let hazard = curve_mode == Some("hazard");
    if !hazard && (noboundary || width_seen || kernel_opt.is_some()) {
        return Err(SessionError::runtime(
            198,
            "options noboundary, width(), and kernel() are only allowed with hazard",
        ));
    }
    let (_, if_expr, in_range) = extract_if_in(main)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let records = records_of_groups(session, &mask, &by_vars)?;
    let (groups, texts) = Groups::by_text(session.dataset(), &by_vars, &records);
    let mut risk = risk_sets(session, &records, &groups);
    let mut spec =
        crate::plot::PlotSpec::new(session.next_plot_id(), crate::plot::PlotKind::Twoway);
    spec.title = Some(
        if hazard {
            "Smoothed hazard estimate"
        } else if cumhaz {
            "Nelson-Aalen cumulative hazard"
        } else {
            "Kaplan-Meier survival estimates"
        }
        .to_string(),
    );
    spec.command = Some(format!("sts graph {}", rest.trim()));
    let kernel = kernel_opt.unwrap_or(HazardKernel::Epanechnikov);
    for (g, text) in texts.iter().enumerate() {
        let key = text.join(" ");
        let mut curve: Vec<KmPoint> = Vec::new();
        each_point(&mut risk, g, |point, _| curve.push(point.clone()));
        let points = if hazard {
            let mut ftimes = Vec::new();
            let mut dh = Vec::new();
            for pt in &curve {
                if pt.fail > 0.0 && pt.at_risk > 0.0 {
                    ftimes.push(pt.time);
                    dh.push(pt.fail / pt.at_risk);
                }
            }
            compute_smoothed_hazard_curve(&ftimes, &dh, None, width_opt, kernel, noboundary)
        } else {
            let mut pts = Vec::with_capacity(curve.len() + 1);
            pts.push((0.0, if cumhaz || failure_curve { 0.0 } else { 1.0 }));
            for pt in &curve {
                let yv = if cumhaz {
                    pt.na_cumhaz
                } else if failure_curve {
                    1.0 - pt.survivor
                } else {
                    pt.survivor
                };
                pts.push((pt.time, yv));
            }
            pts
        };
        spec.layers.push(crate::plot::PlotLayer::Line {
            label: (!key.is_empty()).then(|| key.clone()),
            points,
            panel: None,
            style: crate::plot::LayerStyle::default(),
            palette_slot: None,
        });
    }
    let nodraw = seen_cosmetic.contains("nodraw");
    crate::commands::graphics::record_custom_plot_with_nodraw(
        session, spec, name_opt, saving_opt, nodraw,
    )
}

#[derive(Clone, Copy, PartialEq)]
enum StsTestKind {
    LogRank,
    Wilcoxon,
    TaroneWare,
    Peto,
    FlemingHarrington(f64, f64),
    Cox,
}

#[allow(clippy::too_many_lines)]
fn exec_sts_test(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut test_kind: Option<StsTestKind> = None;
    let mut strata_vars: Vec<String> = Vec::new();
    let mut noshow = session.dataset().characteristic("_dta", "st_show") == Some("noshow");
    let mut detail = false;
    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let set_kind =
            |slot: &mut Option<StsTestKind>, k: StsTestKind| -> Result<(), SessionError> {
                if slot.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one test statistic may be specified on sts test",
                    ));
                }
                *slot = Some(k);
                Ok(())
            };
        if !l.is_empty() && "logrank".starts_with(&l) && opt.arg.is_none() {
            set_kind(&mut test_kind, StsTestKind::LogRank)?;
        } else if !l.is_empty() && "wilcoxon".starts_with(&l) && opt.arg.is_none() {
            set_kind(&mut test_kind, StsTestKind::Wilcoxon)?;
        } else if l.len() >= 2 && "tware".starts_with(&l) && opt.arg.is_none() {
            set_kind(&mut test_kind, StsTestKind::TaroneWare)?;
        } else if l.len() >= 2 && "peto".starts_with(&l) && opt.arg.is_none() {
            set_kind(&mut test_kind, StsTestKind::Peto)?;
        } else if l == "fh" {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            let nums: Vec<f64> = arg
                .split_whitespace()
                .map(|s| s.parse::<f64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| SessionError::syntax("fh() requires two nonnegative numbers"))?;
            let [p, q] = nums.as_slice() else {
                return Err(SessionError::syntax("fh() requires two numbers p and q"));
            };
            if *p < 0.0 || *q < 0.0 || !p.is_finite() || !q.is_finite() {
                return Err(SessionError::runtime(
                    198,
                    "fh() powers must be nonnegative",
                ));
            }
            set_kind(&mut test_kind, StsTestKind::FlemingHarrington(*p, *q))?;
        } else if l == "cox" && opt.arg.is_none() {
            set_kind(&mut test_kind, StsTestKind::Cox)?;
        } else if l.len() >= 3 && "strata".starts_with(&l) {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("strata() requires a varlist"))?;
            strata_vars.extend(crate::commands::resolve_varlist(
                session.dataset(),
                arg,
                false,
            )?);
        } else if l.len() >= 6 && "adjustfor".starts_with(&l) {
            return Err(SessionError::not_implemented("sts test, adjustfor()"));
        } else if l == "trend" || l == "mat" || l == "matsqrt" {
            return Err(SessionError::not_implemented(format!(
                "sts test, {}",
                opt.name
            )));
        } else if l == "noshow" && opt.arg.is_none() {
            noshow = true;
        } else if l == "detail" && opt.arg.is_none() {
            detail = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    // Black-box Stata 19.5: with `pweight`s there is only the Cox test.
    let weighted = session.dataset().characteristic("_dta", "st_wt") == Some("pweight");
    let kind = match test_kind {
        Some(kind) if weighted && kind != StsTestKind::Cox => {
            return Err(SessionError::runtime(
                198,
                "only the Cox test is allowed with pweights",
            ));
        }
        None if weighted => StsTestKind::Cox,
        kind => kind.unwrap_or(StsTestKind::LogRank),
    };
    if detail && kind == StsTestKind::Cox {
        return Err(SessionError::option_not_allowed("detail"));
    }
    let by_stratum = detail && !strata_vars.is_empty();
    let shown = StsTestShown {
        noshow,
        detail,
        strata: &strata_vars,
    };

    let (vars_raw, if_expr, in_range) = extract_if_in(main)?;
    let by_vars = crate::commands::resolve_varlist(session.dataset(), vars_raw.trim(), false)?;
    if by_vars.is_empty() {
        return Err(SessionError::syntax("sts test requires a group variable"));
    }
    if weighted && test_kind.is_none() {
        session
            .write_output_line("note: sampling weights detected; using Cox regression-based test.");
    }

    if kind == StsTestKind::Cox {
        use crate::dataset::{PackedCol, PackedDouble};
        let is_text = |name: &String| {
            let var = session.dataset().variable(name);
            var.is_some_and(|var| !var.storage_type().is_numeric())
        };
        if strata_vars.iter().any(is_text) {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        // Black-box Stata 19.5: `sts test grp, cox [strata(...)]` reports the LR model test from
        // `stcox i.grp [, strata(...)]` without overwriting the caller's active `e()`. The groups
        // may be text or any numbers, so the model gets their numbers.
        let all = vec![true; session.dataset().n_obs()];
        let groups = crate::commands::vars_egen::key_groups(session, &[], &by_vars, &all, false)?;
        let mut numbers = vec![PackedDouble::MISSING_DOT; all.len()];
        for (g, rows) in groups.iter().enumerate() {
            for &row in rows {
                numbers[row] = StataNum::Finite(g as f64 + 1.0).to_packed_double();
            }
        }
        let number = session.allocate_tempvar();
        let was_dirty = session.dataset().is_dirty();
        let column = ColumnData::Double(PackedCol::from(numbers));
        (session.dataset_mut()).add_variable(StataVariable::new(number.as_str(), column))?;
        let saved = session.estimation_snapshot();
        let saved_out = session.output_enabled();
        session.set_output_enabled(false);
        let mut cmd = format!("i.{number}");
        if let Some(cond) = if_expr.as_deref() {
            cmd.push_str(&format!(" if {cond}"));
        }
        if let Some(inr) = in_range.as_ref() {
            let fmt_b = |b: crate::commands::InBound| match b {
                crate::commands::InBound::First => "f".to_string(),
                crate::commands::InBound::Last => "l".to_string(),
                crate::commands::InBound::Index(i) => i.to_string(),
            };
            cmd.push_str(&format!(" in {}/{}", fmt_b(inr.start), fmt_b(inr.end)));
        }
        if !strata_vars.is_empty() {
            cmd.push_str(&format!(", strata({})", strata_vars.join(" ")));
        }
        // Black-box Stata 19.5: the last bits of the model are those of data sorted by the groups.
        let res = exec_stcox_sorted(session, &cmd, Some(&number));
        // The table counts the rows of the model. The `if` condition is not evaluated again: it
        // may draw random numbers or read `r()`.
        let sample = session.e_sample().map(<[bool]>::to_vec);
        let mut cox_chi2 = session
            .e_returns()
            .get_scalar("chi2")
            .and_then(|s| match s {
                StataScalar::Float(v) => Some(*v),
                _ => None,
            })
            .unwrap_or(f64::NAN);
        let cox_df = session
            .e_returns()
            .get_scalar("df_m")
            .and_then(|s| match s {
                StataScalar::Float(v) => Some(*v),
                _ => None,
            })
            .unwrap_or(f64::NAN);
        // The coefficient of each group, with a row of the group.
        let mut cox_b: Vec<(usize, f64)> = Vec::new();
        if let Some(b) = session.e_returns().get_matrix("b") {
            for (stripe, value) in b.col_stripes.iter().zip(&b.values) {
                let level = stripe.1.split(|c: char| !c.is_ascii_digit()).next();
                let g = level.and_then(|level| level.parse::<usize>().ok());
                if let Some(g) = g.filter(|g| (1..=groups.len()).contains(g)) {
                    cox_b.push((groups.first_row(g - 1), result_tables::cell_value(value)));
                }
            }
        }
        session.set_output_enabled(saved_out);
        session.restore_estimation_snapshot(saved);
        session.dataset_mut().remove_variable(&number)?;
        if !was_dirty {
            session.dataset_mut().mark_clean();
        }
        session.r_returns_mut().clear();
        res?;
        let sample = sample.unwrap_or_default();
        let sums = survivor_sums(session, &sample, &by_vars, &strata_vars, kind, by_stratum)?;
        // With pweights and a group without failures (its hazard is zero) the test depends on where
        // Stata's steps to a coefficient of minus infinity end. With groups that no stratum compares,
        // or a base group that is in no risk set, equal calls in Stata differ. Any other group that
        // is in no risk set changes nothing.
        let expected = &sums.total.expected;
        let compared = expected.iter().filter(|e| **e > 0.0).count();
        let lost = cox_df > 0.0 && (expected[0] == 0.0 || cox_df + 1.0 < compared as f64);
        if weighted && (lost || cox_b.iter().any(|(_, b)| b.abs() > 15.0)) {
            return Err(SessionError::not_implemented(
                "the Cox test with pweights and groups without failures or not compared in a stratum",
            ));
        }
        if sums.groups.len() == 1 {
            cox_chi2 = 0.0;
        }
        let r = session.r_returns_mut();
        r.set_scalar("chi2", StataScalar::from_f64(cox_chi2));
        r.set_scalar("df", StataScalar::from_f64(cox_df));
        r.set_macro("by", by_vars.join(" "));
        if session.output_enabled() {
            let text = sts_test_text(session, &sums, &by_vars, kind, Some(&cox_b), &shown);
            session.write_output_line(&text);
        }
        return Ok(());
    }

    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let sums = survivor_sums(session, &mask, &by_vars, &strata_vars, kind, by_stratum)?;
    let (chi2, df, _) = sums.total.chi2();
    let r = session.r_returns_mut();
    r.clear();
    // Black-box Stata 19.5: `detail` with `strata()` leaves nothing.
    if !by_stratum {
        r.set_scalar("chi2", StataScalar::from_f64(chi2));
        r.set_scalar("df", StataScalar::Float(df as f64));
        if kind == StsTestKind::Wilcoxon {
            r.set_macro("by", by_vars.join(" "));
        }
    }
    if session.output_enabled() {
        let text = sts_test_text(session, &sums, &by_vars, kind, None, &shown);
        session.write_output_line(&text);
    }
    Ok(())
}

/// The sums of a survivor test over the failure times of one stratum, or of all strata.
#[derive(Clone)]
struct RankSums {
    observed: Vec<f64>,
    expected: Vec<f64>,
    /// Weighted observed minus expected failures.
    oe: Vec<f64>,
    /// The variance: its diagonal, and the other cells with the opposite sign.
    var_diagonal: Vec<f64>,
    covariances: Vec<f64>,
}

impl RankSums {
    fn zero(g: usize) -> Self {
        Self {
            observed: vec![0.0; g],
            expected: vec![0.0; g],
            oe: vec![0.0; g],
            var_diagonal: vec![0.0; g],
            covariances: Vec::new(),
        }
    }

    /// The statistic, its degrees of freedom and its p-value.
    fn chi2(&self) -> (f64, usize, f64) {
        let g = self.oe.len();
        let df = g - 1;
        let mut v = vec![0.0_f64; g * g];
        for a in 0..g {
            for b in 0..g {
                // `0.0 -` because a sum of zeros is not -0.0.
                v[a * g + b] = if a == b {
                    self.var_diagonal[a]
                } else {
                    0.0 - self.covariances[a * g + b]
                };
            }
        }
        // Over all groups as in Stata: weights can make a variance negative, and strata can
        // leave groups without a comparison.
        let (v_inv, _) = sym_invsym_pivoted(&v, g);
        let mut chi2 = 0.0;
        for a in 0..g {
            for b in 0..g {
                chi2 += self.oe[a] * v_inv[a * g + b] * self.oe[b];
            }
        }
        let chi2 = f64::max(chi2, 0.0);
        let p = crate::estimation::ml_common::chi2_tail(df as f64, chi2);
        (chi2, df, p)
    }

    /// The sums of the groups `keep`, in that order.
    fn of_groups(&self, keep: &[usize]) -> Self {
        let g = self.oe.len();
        let pick = |values: &[f64]| keep.iter().map(|&i| values[i]).collect();
        let pairs = keep.iter().flat_map(|&a| keep.iter().map(move |&b| (a, b)));
        Self {
            observed: pick(&self.observed),
            expected: pick(&self.expected),
            oe: pick(&self.oe),
            var_diagonal: pick(&self.var_diagonal),
            covariances: pairs.map(|(a, b)| self.covariances[a * g + b]).collect(),
        }
    }
}

struct SurvivorSums {
    /// The values of the group variables.
    groups: Vec<Vec<StataValue>>,
    total: RankSums,
    /// Per stratum a row of the data in it and its own sums, if they are wanted.
    strata: Vec<(usize, RankSums)>,
    /// How many strata have no failures.
    without_failures: usize,
}

/// The sums of `sts test` over the groups of `by_vars` in the strata of `strata_vars`, and those
/// of every stratum with `by_stratum`.
#[allow(clippy::too_many_lines)]
fn survivor_sums(
    session: &StataSession,
    mask: &[bool],
    by_vars: &[String],
    strata_vars: &[String],
    kind: StsTestKind,
    by_stratum: bool,
) -> Result<SurvivorSums, SessionError> {
    // Only rows with a value of every variable count. Groups and strata are in Stata's sort order.
    let records = records_of_groups(session, mask, &[by_vars, strata_vars].concat())?;
    let groups = Groups::sorted(session.dataset(), by_vars, &records);
    let strata_of = Groups::sorted(session.dataset(), strata_vars, &records);
    let g = groups.len();
    if g == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let threads = session.processors();
    let ends = ByTime::new(records.end.iter().copied().enumerate(), threads);
    let mut risk = RiskSets::new(&records, ends, Some(&strata_of), Some(&groups), threads);

    let mut total = RankSums::zero(g);
    let mut covariances = OuterSums::square(g, session.processors());
    let mut strata: Vec<(usize, RankSums)> = Vec::new();
    let mut without_failures = 0;
    let mut d_j = vec![0.0_f64; g];
    // The part of each group in the weight at risk.
    let mut shares = vec![0.0_f64; g];
    for stratum in 0..strata_of.len() {
        let mut own = RankSums::zero(g);
        let mut own_covariances = by_stratum.then(|| OuterSums::square(g, session.processors()));
        let everybody = risk.stratum(stratum).to_vec();
        let entering = match kind {
            StsTestKind::FlemingHarrington(p, q) => risk.entering_weights(stratum, [p, q])?,
            _ => Vec::new(),
        };
        let entered = EnteredWeights::new(&records, &everybody);
        // The estimate up to a time, and before it. Black-box Stata 19.5: once all at risk have
        // failed, its last positive value stays.
        let (mut s_km, mut s_prev) = (1.0_f64, 1.0_f64);
        let mut s_peto = 1.0_f64;
        let mut zero_or_not = false;
        let mut times = 0..;
        let fails = |ending: &[TimedRecord]| ending.iter().any(|r| records.failed[r.1 as usize]);
        risk.each_time(stratum, fails, |t, n_j, count, ending| {
            let entering = times.next().and_then(|at: usize| entering.get(at));
            d_j.fill(0.0);
            for record in ending.iter().map(|r| r.1 as usize) {
                if records.failed[record] {
                    d_j[groups.of[record] as usize] += records.weight(record);
                }
            }
            let n_tot: f64 = n_j.iter().sum();
            let d_tot: f64 = d_j.iter().sum();
            if n_tot <= 0.0 || d_tot <= 0.0 {
                return Ok(());
            }
            for a in 0..g {
                shares[a] = d_tot * (n_j[a] / n_tot);
                own.observed[a] += d_j[a];
                own.expected[a] += shares[a];
            }
            s_km *= 1.0 - d_tot / n_tot;
            s_peto *= 1.0 - d_tot / (n_tot + 1.0);
            let w_j = match kind {
                StsTestKind::LogRank | StsTestKind::Cox => 1.0,
                StsTestKind::Wilcoxon => n_tot,
                StsTestKind::TaroneWare => n_tot.sqrt(),
                StsTestKind::Peto => s_peto,
                StsTestKind::FlemingHarrington(p, q) => {
                    (s_prev.powf(p) * (1.0 - s_prev).powf(q)).max(entering.copied().unwrap_or(0.0))
                }
            };
            if s_km > 0.0 {
                s_prev = s_km;
            }
            // Weights can make a risk set smaller than one, and the variance negative. Near one it
            // is only rounding, in Stata too, unless a single record is left or the weights add up
            // exactly. Stata keeps a running sum, so the records that have left count too. Exact are
            // any binary fractions, but only short ones at risk if all fail: then `n_tot - d_tot`
            // is rounding as well, and with it whether the estimate becomes zero, on which the
            // weights of `fh()` at later times depend.
            let all_fail = entered.hide(n_tot - d_tot, t);
            let near_one = kind != StsTestKind::Cox && (n_tot - 1.0).abs() < 1e-6 && count > 1;
            if near_one && !entered.are_exact(t, all_fail) || zero_or_not && !all_fail {
                let what = "sts test with weights whose rounding decides the result";
                return Err(SessionError::not_implemented(what));
            }
            zero_or_not |= all_fail
                && matches!(kind, StsTestKind::FlemingHarrington(p, q) if p + q > 0.0)
                && !entered.are_exact(t, all_fail);
            let fac = match n_tot == 1.0 {
                true => 0.0,
                false => (w_j * w_j) * d_tot * (n_tot - d_tot) / (n_tot * n_tot * (n_tot - 1.0)),
            };
            for a in 0..g {
                let part = w_j * (d_j[a] - shares[a]);
                let variance = fac * n_j[a] * (n_tot - n_j[a]);
                total.oe[a] += part;
                total.var_diagonal[a] += variance;
                own.oe[a] += part;
                own.var_diagonal[a] += variance;
            }
            covariances.add(fac, n_j);
            if let Some(own_covariances) = &mut own_covariances {
                own_covariances.add(fac, n_j);
            }
            Ok(())
        })?;
        for a in 0..g {
            total.observed[a] += own.observed[a];
            total.expected[a] += own.expected[a];
        }
        if own.observed.iter().all(|d| *d == 0.0) {
            without_failures += 1;
        }
        if let Some(own_covariances) = own_covariances {
            own.covariances = own_covariances.finish();
            // Without `strata()` it is not asked for.
            let row = if strata_vars.is_empty() {
                0
            } else {
                records.rows[strata_of.first[stratum]]
            };
            strata.push((row, own));
        }
    }
    if total.observed.iter().all(|d| *d == 0.0) {
        let message = "no test possible because there are no failures";
        return Err(SessionError::runtime(2000, message));
    }
    total.covariances = covariances.finish();
    let ds = session.dataset();
    let values = |&first: &usize| {
        let value = |name: &String| ds.variable(name)?.data().get(records.rows[first]);
        by_vars.iter().filter_map(value).collect()
    };
    Ok(SurvivorSums {
        groups: groups.first.iter().map(values).collect(),
        total,
        strata,
        without_failures,
    })
}

/// How `sts test` prints its results.
struct StsTestShown<'a> {
    noshow: bool,
    detail: bool,
    strata: &'a [String],
}

/// A value of a group variable as `sts test` shows it.
fn st_value_text(session: &StataSession, name: &str, value: &StataValue) -> String {
    let data = session.dataset();
    match value {
        StataValue::Numeric(x) => data
            .variable(name)
            .and_then(|var| lookup_value_label(data, var, *x))
            .map_or_else(
                || format_display_padded(*x, "%9.0g").map_or(String::new(), |t| t.trim().into()),
                str::to_string,
            ),
        StataValue::Str(text) => crate::byte_text::display_text(text).into_owned(),
        StataValue::StrBytes(bytes) => String::from_utf8_lossy(bytes).into_owned(),
        StataValue::StrL(text) => String::from_utf8_lossy(text.as_bytes()).into_owned(),
    }
}

/// The settings of `stset`, right-aligned at the colon.
fn st_settings(session: &StataSession) -> String {
    let setting = |name: &str| {
        let value = session.dataset().characteristic("_dta", name)?.trim();
        (!value.is_empty()).then(|| value.to_string())
    };
    let failure = match (setting("st_bd"), setting("st_ev")) {
        (Some(var), Some(events)) => format!("{var}=={events}"),
        (Some(var), None) => var,
        _ => "1 (meaning all fail)".to_string(),
    };
    // The usual origin is not worth a line.
    let origin = setting("st_orig").filter(|origin| origin != "time 0");
    let mut time = setting("st_bt").unwrap_or_default();
    if origin.is_some() {
        time = format!("({time}-origin)");
    }
    if let Some(scale) = setting("st_bs").filter(|scale| scale != "1") {
        time = format!("{time}/{scale}");
    }
    let lines = [
        ("Failure _d", Some(failure)),
        ("Analysis time _t", Some(time)),
        ("Origin", origin),
        ("Enter on or after", setting("st_enter")),
        ("Exit on or before", setting("st_exit")),
        ("ID variable", setting("st_id")),
        ("Weight", setting("st_w")),
    ];
    let lines = lines.map(|(name, value)| Some((name, value?)));
    let width = lines.iter().flatten().map(|line| line.0.len()).max();
    let width = 2 + width.unwrap_or(0);
    let mut out = String::new();
    for (name, value) in lines.iter().flatten() {
        out += &format!("\n{name:>width$}: {value}");
    }
    out + "\n"
}

/// What `sts test` prints. `cox` holds a row of each group and its coefficient after the Cox test.
fn sts_test_text(
    session: &StataSession,
    sums: &SurvivorSums,
    by_vars: &[String],
    kind: StsTestKind,
    cox: Option<&[(usize, f64)]>,
    shown: &StsTestShown,
) -> String {
    let text = |vars: &[String], values: &[StataValue]| {
        let parts: Vec<String> = (vars.iter().zip(values))
            .map(|(name, value)| st_value_text(session, name, value))
            .collect();
        parts.join(", ")
    };
    let groups = &sums.groups;
    let names: Vec<String> = groups.iter().map(|g| text(by_vars, g)).collect();
    let stratified = !shown.strata.is_empty();
    let head = match by_vars {
        [one] => abbreviated_name(one, 12),
        several => {
            let names: Vec<String> = several.iter().map(|v| abbreviated_name(v, 8)).collect();
            names.join(", ")
        }
    };
    // With probability weights there is no likelihood.
    let weights = session.dataset().characteristic("_dta", "st_wt");
    let model_test = match weights.map(str::trim) {
        Some("pweight") => "Wald",
        _ => "LR",
    };
    let table = |sums: &RankSums, names: &[String], aggregated: bool| {
        let (chi2, df, p) = match cox {
            Some(_) => {
                let get = |name| match session.r_returns().get_scalar(name) {
                    Some(StataScalar::Float(x)) => *x,
                    _ => f64::NAN,
                };
                let (chi2, df) = (get("chi2"), get("df"));
                (chi2, df, crate::estimation::ml_common::chi2_tail(df, chi2))
            }
            None => {
                let (chi2, df, p) = sums.chi2();
                (chi2, df as f64, p)
            }
        };
        survivor_test(&SurvivorTest {
            names,
            head: &head,
            observed: sums.observed.clone(),
            expected: sums.expected.clone(),
            third: match (kind, cox) {
                (StsTestKind::LogRank, _) => None,
                (_, Some(b)) => {
                    let value = |row: usize, name: &String| {
                        session.dataset().variable(name)?.data().get(row)
                    };
                    let is_in = |row: usize, group: &[StataValue]| {
                        (by_vars.iter().zip(group)).all(|(v, x)| value(row, v).as_ref() == Some(x))
                    };
                    let coefficient = |group: &Vec<StataValue>| {
                        let column = b.iter().find(|(row, _)| is_in(*row, group));
                        column.map_or(0.0, |(_, b)| *b)
                    };
                    let b: Vec<f64> = groups.iter().map(coefficient).collect();
                    let hazards = relative_hazards(&b, &sums.expected);
                    Some((["Relative", "hazard"], hazards, 1.0))
                }
                _ => {
                    // The sum is zero but for rounding.
                    let total: f64 = sums.oe.iter().sum();
                    let size = sums.oe.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
                    let total = if total.abs() <= 1e-9 * size {
                        0.0
                    } else {
                        total
                    };
                    Some((["Sum of", "ranks"], sums.oe.clone(), total))
                }
            },
            aggregated,
            chi2,
            df,
            p,
            model_test: cox.map(|_| model_test),
        })
    };
    let mut out = String::new();
    let omitted = sums.without_failures;
    if shown.detail && !stratified {
        out += "note: option detail relevant only in combination with option strata().\n";
    }
    if stratified && omitted > 0 {
        let what = if omitted == 1 { "stratum" } else { "strata" };
        out += &format!("note: {omitted} {what} omitted because of no failures.\n");
    }
    if !shown.noshow {
        out += &st_settings(session);
    }
    let (name, powers) = match kind {
        StsTestKind::LogRank if stratified => ("log-rank test", None),
        StsTestKind::LogRank => ("Log-rank test", None),
        StsTestKind::Wilcoxon => ("Wilcoxon\u{2013}Breslow\u{2013}Gehan test", None),
        StsTestKind::TaroneWare => ("Tarone\u{2013}Ware test", None),
        StsTestKind::Peto => ("Peto\u{2013}Peto\u{2013}Prentice test", None),
        StsTestKind::FlemingHarrington(p, q) => ("Fleming\u{2013}Harrington test", Some((p, q))),
        StsTestKind::Cox => ("Cox regression-based test", None),
    };
    let prefix = if stratified { "Stratified " } else { "" };
    out += &format!("\nEquality of survivor functions\n{prefix}{name}\n");
    if let Some((p, q)) = powers {
        let power = |x: f64| result_tables::show(x, "%9.0g").trim().to_string();
        out += &format!("Powers: p = {}, q = {}\n", power(p), power(q));
    }
    if stratified {
        out += &format!("Strata: {}\n", shown.strata.join(" "));
    }
    if stratified && shown.detail && cox.is_none() {
        let values = |row: usize| -> Vec<StataValue> {
            let cell = |name: &String| session.dataset().variable(name)?.data().get(row);
            shown.strata.iter().filter_map(cell).collect()
        };
        for (row, own) in &sums.strata {
            let there = |&i: &usize| own.expected[i] > 0.0;
            let there: Vec<usize> = (0..names.len()).filter(there).collect();
            let names: Vec<String> = there.iter().map(|&i| names[i].clone()).collect();
            let level: String = (shown.strata.iter().zip(values(*row)))
                .map(|(name, value)| match value {
                    // The level as it is, without a value label.
                    StataValue::Numeric(StataNum::Finite(x)) => {
                        format!(" {name} = {}", crate::session::format_macro_number(x))
                    }
                    value => format!(" {name} = {}", st_value_text(session, name, &value)),
                })
                .collect();
            out += &format!("\n->{level}\n");
            out += &match own.observed.iter().all(|d| *d == 0.0) {
                true => "\n(no test possible because there are no failures)".to_string(),
                false => table(&own.of_groups(&there), &names, false),
            };
            out.push('\n');
        }
        out += "\n-> Total\n";
    }
    out += &table(&sums.total, &names, stratified);
    if cox.is_some() {
        let on = match by_vars {
            [one] => one.clone(),
            [one, two] => format!("interaction of {one} and {two}"),
            [first @ .., last] => format!("interaction of {}, and {last}", first.join(", ")),
            [] => String::new(),
        };
        let model = if stratified { "stratified Cox" } else { "Cox" };
        let note =
            format!("Note: Reporting {model_test} model test from {model} regression on {on}.");
        // Not wider than the table and one column.
        let rulers = out.lines().filter(|line| line.contains("-+-"));
        let width = rulers.map(str::len).max().unwrap_or(0) + 1;
        out += "\n\n";
        let mut used = 0;
        for word in note.split(' ') {
            let word_width = crate::commands::inspect::screen_width(word);
            if used > 0 && used + 1 + word_width > width {
                out += "\n     ";
                used = 5;
            }
            if used > 0 {
                out.push(' ');
                used += 1;
            }
            out += word;
            used += word_width;
        }
    }
    out
}

/// The hazard of every group relative to the mean over the expected failures.
fn relative_hazards(b: &[f64], expected: &[f64]) -> Vec<f64> {
    let weighted: f64 = b.iter().zip(expected).map(|(b, e)| b * e).sum();
    let mean = weighted / expected.iter().sum::<f64>();
    b.iter().map(|b| (b - mean).exp()).collect()
}

/// Execute `stcurve, survival|hazard|cumhaz [at(...) at1(...) at2(...) ... range(a b) outfile(...)]`
/// after `stcox`.
#[allow(clippy::too_many_lines)]
pub fn exec_stcurve(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    require_stset(session)?;
    let (_, opts_raw) = split_options(rest);
    let e_cmd = session
        .e_returns()
        .get_macro("cmd2")
        .or_else(|| session.e_returns().get_macro("cmd"))
        .unwrap_or("")
        .to_string();
    if session.e_returns().get_macro("cmd2") == Some("streg") {
        return Err(SessionError::not_implemented(
            "stcurve after streg is not implemented",
        ));
    }
    if session.e_returns().get_macro("cmd") == Some("stcox_fr") {
        return Err(SessionError::not_implemented(
            "stcurve after stcox, shared()",
        ));
    }
    if e_cmd != "stcox" && e_cmd != "cox" {
        return Err(SessionError::runtime(
            301,
            "stcurve requires stcox estimates",
        ));
    }
    let model = session
        .active_estimation()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?
        .clone();
    if model
        .macros
        .get("strata")
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err(SessionError::runtime(
            198,
            "stcurve is not allowed after stratified stcox",
        ));
    }
    if model
        .macros
        .get("texp")
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err(SessionError::runtime(
            198,
            "stcurve is not allowed after stcox with tvc()",
        ));
    }

    fn comp_var_name(c: &crate::estimation::factor::FittedComponent) -> Option<&str> {
        match c {
            crate::estimation::factor::FittedComponent::Continuous { var, .. }
            | crate::estimation::factor::FittedComponent::FactorLevel { var, .. } => {
                Some(var.as_str())
            }
            crate::estimation::factor::FittedComponent::Constant => None,
        }
    }
    let mut model_covs: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut factor_levels: BTreeMap<String, std::collections::BTreeSet<i64>> = BTreeMap::new();
    for col in &model.design.columns {
        for comp in &col.components {
            if let Some(vn) = comp_var_name(comp) {
                model_covs.insert(vn.to_string());
            }
            if let crate::estimation::factor::FittedComponent::FactorLevel { var, level, .. } = comp
            {
                factor_levels.entry(var.clone()).or_default().insert(*level);
            }
        }
    }

    let mut mode: Option<&str> = None;
    let mut at_specs: Vec<Vec<(String, f64)>> = Vec::new();
    let mut has_plain_at = false;
    let mut seen_at_nums: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut range_opt: Option<(f64, f64)> = None;
    let mut width_opt: Option<f64> = None;
    let mut width_seen = false;
    let mut width_nonneg = false;
    let mut kernel_opt: Option<HazardKernel> = None;
    let mut noboundary = false;
    let mut name_opt: Option<(String, bool)> = None;
    let mut saving_opt: Option<(String, bool)> = None;
    let mut outfile_opt: Option<(String, bool)> = None;
    let mut seen_cosmetic: std::collections::HashSet<String> = std::collections::HashSet::new();

    for opt in crate::commands::parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().unwrap_or("").trim();
        let set_mode = |slot: &mut Option<&str>, m: &'static str| -> Result<(), SessionError> {
            opt.no_arg()?;
            if slot.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of survival, hazard, or cumhaz may be specified",
                ));
            }
            *slot = Some(m);
            Ok(())
        };
        if l.len() >= 4 && "survival".starts_with(&l) {
            set_mode(&mut mode, "survival")?;
        } else if l.len() >= 3 && "hazard".starts_with(&l) {
            set_mode(&mut mode, "hazard")?;
        } else if l.len() >= 3 && "cumhaz".starts_with(&l) {
            set_mode(&mut mode, "cumhaz")?;
        } else if l == "at" || (l.starts_with("at") && l[2..].chars().all(|c| c.is_ascii_digit())) {
            if opt.arg.is_none() {
                return Err(SessionError::runtime(
                    198,
                    format!("option {}() requires a specification", opt.name),
                ));
            }
            if l == "at" {
                if !seen_at_nums.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        "options at() and at#() may not be combined",
                    ));
                }
                has_plain_at = true;
            } else {
                let idx: usize = l[2..]
                    .parse()
                    .map_err(|_| SessionError::option_not_allowed(&opt.name))?;
                if idx == 0 {
                    return Err(SessionError::option_not_allowed(&opt.name));
                }
                if has_plain_at {
                    return Err(SessionError::runtime(
                        198,
                        "options at() and at#() may not be combined",
                    ));
                }
                if !seen_at_nums.insert(idx) {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {}() specified more than once", opt.name),
                    ));
                }
            }
            let mut assignments = Vec::new();
            let cleaned = arg.replace('=', " = ");
            let toks: Vec<&str> = cleaned.split_whitespace().collect();
            if toks.is_empty() {
                return Err(SessionError::runtime(198, "at() requires variable=value"));
            }
            let mut i = 0;
            while i < toks.len() {
                let lhs = toks[i];
                if !model_covs.contains(lhs) {
                    return Err(SessionError::runtime(
                        322,
                        format!("variable {lhs} not found in model"),
                    ));
                }
                if i + 1 < toks.len() && toks[i + 1] == "=" {
                    if i + 2 >= toks.len() {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid at() specification: {arg}"),
                        ));
                    }
                    let rhs = toks[i + 2];
                    let val: f64 = rhs.parse().map_err(|_| {
                        SessionError::runtime(7, format!("'{rhs}' found where number expected"))
                    })?;
                    if !val.is_finite() {
                        return Err(SessionError::runtime(
                            7,
                            format!("'{rhs}' found where number expected"),
                        ));
                    }
                    // Validate factor covariate levels strictly: reject fractional or unobserved levels.
                    if let Some(levels) = factor_levels.get(lhs)
                        && (val.fract() != 0.0 || !levels.contains(&(val as i64)))
                    {
                        return Err(SessionError::runtime(
                            198,
                            format!("invalid level {rhs} for factor variable {lhs}"),
                        ));
                    }
                    assignments.push((lhs.to_string(), val));
                    i += 3;
                } else {
                    // Bare `at(x)` means evaluate `x` at its sample mean (already the default).
                    i += 1;
                }
            }
            at_specs.push(assignments);
        } else if l == "range" {
            if range_opt.is_some() {
                return Err(SessionError::syntax(
                    "option range() specified more than once",
                ));
            }
            let toks: Vec<&str> = arg.split_whitespace().collect();
            let mut vals = Vec::with_capacity(toks.len());
            for tok in toks {
                let v: f64 = tok
                    .parse()
                    .map_err(|_| SessionError::runtime(121, format!("invalid range({arg})")))?;
                if !v.is_finite() {
                    return Err(SessionError::runtime(121, format!("invalid range({arg})")));
                }
                vals.push(v);
            }
            if vals.len() < 2 {
                return Err(SessionError::runtime(122, format!("invalid range({arg})")));
            }
            if vals.len() > 2 {
                return Err(SessionError::runtime(123, format!("invalid range({arg})")));
            }
            let (lo, hi) = (vals[0], vals[1]);
            if lo >= hi {
                return Err(SessionError::runtime(124, format!("invalid range({arg})")));
            }
            range_opt = Some((lo, hi));
        } else if l == "width" {
            if width_seen {
                return Err(SessionError::runtime(
                    198,
                    "option width() specified more than once",
                ));
            }
            let arg_trimmed = arg.trim();
            width_seen = true;
            let toks: Vec<&str> = arg_trimmed.split_whitespace().collect();
            if toks.len() != 1 {
                return Err(SessionError::runtime(198, format!("invalid width({arg})")));
            }
            // Black-box Stata 19.5: `stcurve, hazard width(abc)` is r(198), while negative or
            // zero `width()` falls back to the default Silverman bandwidth with rc 0.
            let w: f64 = toks[0]
                .parse()
                .map_err(|_| SessionError::runtime(198, format!("invalid width({arg})")))?;
            if !w.is_finite() {
                return Err(SessionError::runtime(198, format!("invalid width({arg})")));
            }
            if w >= 0.0 {
                width_nonneg = true;
            }
            if w > 0.0 {
                width_opt = Some(w);
            }
        } else if l == "addplot" {
            // Black-box Stata 19.5: `stcurve` accepts empty `addplot()` as a no-op and rejects
            // non-empty `addplot(...)` with r(198).
            if !arg.trim().is_empty() {
                return Err(SessionError::runtime(198, "option addplot() not allowed"));
            }
        } else if l == "kernel" {
            if kernel_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option kernel() specified more than once",
                ));
            }
            kernel_opt = Some(HazardKernel::parse(arg)?);
        } else if l == "noboundary" {
            opt.no_arg()?;
            if noboundary {
                return Err(SessionError::runtime(
                    198,
                    "option noboundary specified more than once",
                ));
            }
            noboundary = true;
        } else if l == "name" {
            if name_opt.is_some() {
                return Err(SessionError::syntax(
                    "option name() specified more than once",
                ));
            }
            name_opt = Some(crate::commands::graphics::parse_name_spec(arg)?);
        } else if l == "saving" {
            if saving_opt.is_some() {
                return Err(SessionError::syntax(
                    "option saving() specified more than once",
                ));
            }
            saving_opt = Some(crate::commands::graphics::parse_saving_spec(
                arg, true, true,
            )?);
        } else if l == "outfile" {
            if outfile_opt.is_some() {
                return Err(SessionError::syntax(
                    "option outfile() specified more than once",
                ));
            }
            outfile_opt = Some(crate::commands::graphics::parse_saving_spec(
                arg, false, true,
            )?);
        } else if validate_surv_plot_cosmetic_opt(&opt, &mut seen_cosmetic, true)? {
            // Validated cosmetic option.
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let Some(mode) = mode else {
        return Err(SessionError::runtime(
            198,
            "stcurve requires one of survival, hazard, or cumhaz",
        ));
    };
    if mode != "hazard" && (noboundary || width_nonneg || kernel_opt.is_some()) {
        return Err(SessionError::runtime(
            198,
            "options noboundary, width(), and kernel() are only allowed with hazard",
        ));
    }
    if at_specs.is_empty() {
        at_specs.push(Vec::new());
    }

    session.materialize_deferred_esample();
    let sample_rows: Vec<usize> = session
        .e_sample()
        .unwrap_or_default()
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| s.then_some(i))
        .collect();
    if sample_rows.is_empty() {
        return Err(lost_sample(111));
    }
    frailty::of_rows(session, &model, session.e_sample().unwrap_or_default())?;
    let efron = model.macros.get("method").map(String::as_str) == Some("efron")
        || model.macros.get("ties").map(String::as_str) == Some("efron");
    let offset_var = model.macros.get("offset").cloned();
    let weight_ast = if model.macros.contains_key("wtype") {
        model
            .macros
            .get("wexp")
            .map(|raw| raw.trim().trim_start_matches('=').trim())
            .filter(|s| !s.is_empty())
            .map(crate::runtime::expr::parse_expr)
            .transpose()?
    } else {
        None
    };

    // Collect weighted `e(sample)` records and compute weighted covariate means & factor-level
    // proportions for unspecified `at()` covariates.
    let mut cox_recs: Vec<(f64, f64, bool, f64, f64)> = Vec::new();
    let mut valid_rows: Vec<(usize, f64)> = Vec::new();
    let mut design_rows = model.design.rows(session.dataset());
    for &r in &sample_rows {
        let (Some(t), Some(t0), Some(dv)) = (
            num_at(session, "_t", r),
            num_at(session, "_t0", r),
            num_at(session, "_d", r),
        ) else {
            continue;
        };
        let Some(row_vals) = design_rows.get(r)? else {
            continue;
        };
        let off = if let Some(ref ov) = offset_var {
            let Some(v) = num_at(session, ov, r) else {
                continue;
            };
            v
        } else {
            0.0
        };
        let w = if let Some(ref ast) = weight_ast {
            match crate::runtime::expr::eval_expr(ast, session, Some(r))? {
                StataValue::Numeric(StataNum::Finite(v)) if v.is_finite() && v > 0.0 => v,
                _ => continue,
            }
        } else {
            1.0
        };
        let xb: f64 = row_vals
            .iter()
            .zip(&model.b)
            .map(|(xv, &bj)| xv * bj)
            .sum::<f64>()
            + off;
        cox_recs.push((t0, t, dv != 0.0, xb.exp(), w));
        valid_rows.push((r, w));
    }
    drop(design_rows);

    let ds = session.dataset();
    let mut mean_map: BTreeMap<String, f64> = BTreeMap::new();
    let mut factor_props: BTreeMap<(String, i64), f64> = BTreeMap::new();
    for vn in &model_covs {
        if let Some(v) = ds.variable(vn) {
            let mut sw = 0.0;
            let mut sx = 0.0;
            let mut level_w: BTreeMap<i64, f64> = BTreeMap::new();
            let is_factor = factor_levels.contains_key(vn);
            for &(r, w) in &valid_rows {
                if let Some(x) = v.data().get_num(r).and_then(|n| n.finite()) {
                    sw += w;
                    sx += w * x;
                    if is_factor {
                        *level_w.entry(x.round() as i64).or_insert(0.0) += w;
                    }
                }
            }
            mean_map.insert(vn.clone(), if sw > 0.0 { sx / sw } else { 0.0 });
            if is_factor && sw > 0.0 {
                for (lvl, lw) in level_w {
                    factor_props.insert((vn.clone(), lvl), lw / sw);
                }
            }
        }
    }

    // Compute exact log-space Kalbfleisch-Prentice / Efron baseline survivor `ln S0(t)`,
    // per-failure `ln(alpha_k)` (for exact `basehc` / hazard jumps `1 - alpha_k^hr`), and
    // Breslow/Efron cumulative hazard `H0(t)` over `e(sample)` honoring fitted weights.
    let mut fail_times: Vec<f64> = cox_recs.iter().filter(|r| r.2).map(|r| r.1).collect();
    fail_times.sort_by(f64::total_cmp);
    fail_times.dedup();
    // Per failure time, the weight of the others at risk and the failing records.
    let mut risk_sets: Vec<(f64, Vec<usize>)> = Vec::new();
    if let Some(swept) = SweptRecords::new(
        cox_recs.iter().map(|&(.., exp_xb, w)| w * exp_xb).collect(),
        &[],
        cox_recs.iter().filter(|r| r.2).count(),
    ) {
        let records = cox_recs.iter().enumerate();
        swept.sweep(
            &fail_times,
            records.map(|(i, &(t0, t, failed, ..))| (i, t0, t, failed)),
            |_, dead, others| risk_sets.push((others.totals().0, dead.to_vec())),
        );
        risk_sets.reverse();
    }
    let everyone: Vec<usize> = (0..cox_recs.len()).collect();
    let mut base_ln_s0 = Vec::with_capacity(fail_times.len());
    let mut base_ln_alpha = Vec::with_capacity(fail_times.len());
    let mut base_h0 = Vec::with_capacity(fail_times.len());
    let mut cum_ln_s = 0.0_f64;
    let mut cum_h = 0.0_f64;
    for (at, &tk) in fail_times.iter().enumerate() {
        let (mut s0, look_at) = match risk_sets.get(at) {
            Some((others, dead)) => (*others, dead),
            None => (0.0, &everyone),
        };
        let mut a0 = 0.0;
        let mut dcount = 0.0;
        let mut death_we: Vec<(f64, f64)> = Vec::new();
        for &i in look_at {
            let (t0, ti, d, exp_xb, w) = cox_recs[i];
            if t0 < tk && tk <= ti {
                s0 += w * exp_xb;
                if d && ti == tk {
                    a0 += w * exp_xb;
                    dcount += w;
                    death_we.push((w, exp_xb));
                }
            }
        }
        let ln_alpha = if efron {
            let death_e: Vec<f64> = death_we.iter().map(|&(_, e)| e).collect();
            efron_ln_survivor_factor(&death_e, s0)
        } else {
            kp_ln_alpha(&death_we, s0)
        };
        cum_ln_s += ln_alpha;
        let inc = if s0 > 0.0 {
            if efron {
                (0..dcount as usize)
                    .map(|j| 1.0 / (s0 - (j as f64 / dcount) * a0))
                    .sum::<f64>()
            } else {
                dcount / s0
            }
        } else {
            0.0
        };
        cum_h += inc;
        base_ln_alpha.push(ln_alpha);
        base_ln_s0.push(cum_ln_s);
        base_h0.push(cum_h);
    }

    // Evaluate linear predictor `xb` at each `at()` specification.
    // Black-box Stata 19.5: unspecified continuous covariates evaluate at their weighted sample
    // mean; unspecified factor indicator components evaluate at their weighted sample proportion.
    let eval_at_xb = |overrides: &[(String, f64)]| -> f64 {
        let mut xb = 0.0;
        for (j, col) in model.design.columns.iter().enumerate() {
            let mut prod = 1.0;
            for comp in &col.components {
                match comp {
                    crate::estimation::factor::FittedComponent::Continuous { var, .. } => {
                        let val = overrides
                            .iter()
                            .find(|(k, _)| k == var)
                            .map(|(_, v)| *v)
                            .or_else(|| mean_map.get(var).copied())
                            .unwrap_or(0.0);
                        prod *= val;
                    }
                    crate::estimation::factor::FittedComponent::FactorLevel {
                        var, level, ..
                    } => {
                        if let Some((_, val)) = overrides.iter().find(|(k, _)| k == var) {
                            if (val.round() as i64) != *level {
                                prod = 0.0;
                            }
                        } else {
                            let p = factor_props
                                .get(&(var.clone(), *level))
                                .copied()
                                .unwrap_or(0.0);
                            prod *= p;
                        }
                    }
                    crate::estimation::factor::FittedComponent::Constant => {}
                }
            }
            xb += prod * model.b[j];
        }
        xb
    };

    let mut all_obs_times: Vec<f64> = cox_recs.iter().map(|r| r.1).collect();
    all_obs_times.sort_by(f64::total_cmp);
    let (t_lo, t_hi) = range_opt.unwrap_or_else(|| {
        (
            all_obs_times.first().copied().unwrap_or(0.0),
            all_obs_times.last().copied().unwrap_or(1.0),
        )
    });
    let kernel = kernel_opt.unwrap_or(HazardKernel::Epanechnikov);

    let mut spec =
        crate::plot::PlotSpec::new(session.next_plot_id(), crate::plot::PlotKind::Twoway);
    spec.title = Some(format!("Cox proportional hazards {mode}"));
    spec.command = Some(format!("stcurve {}", rest.trim()));
    let mut grid: Vec<f64> = Vec::new();
    let mut curve_ys: Vec<Vec<f64>> = Vec::with_capacity(at_specs.len());
    for (idx, overrides) in at_specs.iter().enumerate() {
        let hr = eval_at_xb(overrides).exp();
        let (pts_t, ys): (Vec<f64>, Vec<f64>) = if mode == "hazard" {
            let dh: Vec<f64> = base_ln_alpha
                .iter()
                .map(|&lna| {
                    if lna.is_finite() {
                        -(hr * lna).exp_m1()
                    } else {
                        1.0
                    }
                })
                .collect();
            let pairs = compute_smoothed_hazard_curve(
                &fail_times,
                &dh,
                range_opt,
                width_opt,
                kernel,
                noboundary,
            );
            pairs.into_iter().unzip()
        } else if mode == "cumhaz" {
            let g: Vec<f64> = all_obs_times
                .iter()
                .copied()
                .filter(|&t| t >= t_lo && t <= t_hi)
                .collect();
            let y: Vec<f64> = g
                .iter()
                .map(|&t| {
                    let pos = fail_times.partition_point(|&tk| tk <= t);
                    let h0 = if pos == 0 { 0.0 } else { base_h0[pos - 1] };
                    hr * h0
                })
                .collect();
            (g, y)
        } else {
            let g: Vec<f64> = all_obs_times
                .iter()
                .copied()
                .filter(|&t| t >= t_lo && t <= t_hi)
                .collect();
            let y: Vec<f64> = g
                .iter()
                .map(|&t| {
                    let pos = fail_times.partition_point(|&tk| tk <= t);
                    let lns0 = if pos == 0 { 0.0 } else { base_ln_s0[pos - 1] };
                    (hr * lns0).exp()
                })
                .collect();
            (g, y)
        };
        if idx == 0 {
            grid = pts_t.clone();
        }
        let points: Vec<(f64, f64)> = pts_t.into_iter().zip(ys.iter().copied()).collect();
        spec.layers.push(crate::plot::PlotLayer::Line {
            label: Some(format!("at{}", idx + 1)),
            points,
            panel: None,
            style: crate::plot::LayerStyle::default(),
            palette_slot: None,
        });
        curve_ys.push(ys);
    }

    if let Some((raw_path, replace)) = outfile_opt {
        use crate::dataset::{PackedCol, StataDataset};
        let mut path = session.lexical_path(&raw_path);
        if path.extension().is_none() {
            path.set_extension("dta");
        }
        let resolved = session.authorize_path(&path, crate::session::PathAccess::Write)?;
        let mut out_ds = StataDataset::new();
        out_ds.set_obs(grid.len())?;
        let mk_col = |vals: &[f64]| {
            ColumnData::Double(PackedCol::from(
                vals.iter()
                    .map(|&v| StataNum::Finite(v).to_packed_double())
                    .collect::<Vec<_>>(),
            ))
        };
        let prefix = match mode {
            "survival" => "surv",
            "cumhaz" => "cumha",
            _ => "haz",
        };
        for (i, ys) in curve_ys.iter().enumerate() {
            let nm = format!("{prefix}{}", i + 1);
            out_ds.add_variable(StataVariable::new(nm, mk_col(ys)))?;
        }
        out_ds.add_variable(StataVariable::new("_t".to_string(), mk_col(&grid)))?;
        session.fs_write_dta(&out_ds, &resolved, replace)?;
    }

    let nodraw = seen_cosmetic.contains("nodraw");
    crate::commands::graphics::record_custom_plot_with_nodraw(
        session, spec, name_opt, saving_opt, nodraw,
    )
}

// ---------------------------------------------------------------------------------------------
// streg: Parametric survival regression (Exponential, Weibull, Lognormal, Loglogistic, Gompertz)
// ---------------------------------------------------------------------------------------------

const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StregDist {
    Exponential,
    Weibull,
    Lognormal,
    Loglogistic,
    Gompertz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StregMetric {
    Hazard,
    Time,
}

impl StregDist {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let mut s = raw.trim();
        if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
            s = s[1..s.len() - 1].trim();
        }
        if s.is_empty() {
            return Err(SessionError::runtime(
                198,
                "distribution() requires an argument",
            ));
        }
        // Black-box Stata 19.5: distribution names are case-sensitive (`d(Weibull)` -> r(198)).
        if abbrev(s, "exponential", 1) {
            Ok(Self::Exponential)
        } else if abbrev(s, "weibull", 1) {
            Ok(Self::Weibull)
        } else if abbrev(s, "lnormal", 2) || abbrev(s, "lognormal", 4) {
            Ok(Self::Lognormal)
        } else if abbrev(s, "llogistic", 2) || abbrev(s, "loglogistic", 4) {
            Ok(Self::Loglogistic)
        } else if abbrev(s, "gompertz", 3) {
            Ok(Self::Gompertz)
        } else if abbrev(s, "ggamma", 2) || s == "gamma" {
            Err(SessionError::not_implemented(
                "streg distribution(ggamma) is not implemented",
            ))
        } else {
            Err(SessionError::runtime(
                198,
                format!("unknown distribution {raw}"),
            ))
        }
    }

    pub(super) fn from_e_cmd(cmd: &str) -> Option<Self> {
        match cmd {
            "ereg" => Some(Self::Exponential),
            "weibull" => Some(Self::Weibull),
            "lnormal" => Some(Self::Lognormal),
            "llogistic" => Some(Self::Loglogistic),
            "gompertz" => Some(Self::Gompertz),
            _ => None,
        }
    }

    fn e_cmd(self) -> &'static str {
        match self {
            Self::Exponential => "ereg",
            Self::Weibull => "weibull",
            Self::Lognormal => "lnormal",
            Self::Loglogistic => "llogistic",
            Self::Gompertz => "gompertz",
        }
    }

    fn default_metric(self) -> StregMetric {
        match self {
            Self::Exponential | Self::Weibull | Self::Gompertz => StregMetric::Hazard,
            Self::Lognormal | Self::Loglogistic => StregMetric::Time,
        }
    }

    fn aux_stripe(self) -> Option<&'static str> {
        match self {
            Self::Exponential => None,
            Self::Weibull => Some("ln_p"),
            Self::Lognormal => Some("lnsigma"),
            Self::Loglogistic => Some("lngamma"),
            Self::Gompertz => Some("gamma"),
        }
    }

    fn title(self, metric: StregMetric) -> &'static str {
        match (self, metric) {
            (Self::Exponential, StregMetric::Hazard) => "Exponential PH regression",
            (Self::Exponential, StregMetric::Time) => "Exponential AFT regression",
            (Self::Weibull, StregMetric::Hazard) => "Weibull PH regression",
            (Self::Weibull, StregMetric::Time) => "Weibull AFT regression",
            (Self::Lognormal, _) => "Lognormal AFT regression",
            (Self::Loglogistic, _) => "Loglogistic AFT regression",
            (Self::Gompertz, _) => "Gompertz PH regression",
        }
    }
}

/// Stable `ln(1 + exp(u))` and `1 / (1 + exp(-u))`.
#[inline]
fn softplus(u: f64) -> f64 {
    if u > 0.0 {
        u + (-u).exp().ln_1p()
    } else {
        u.exp().ln_1p()
    }
}

#[inline]
fn invlogit_f64(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let eu = u.exp();
        eu / (1.0 + eu)
    }
}

/// Smooth Gompertz integral `J_0(t, g) = (exp(g*t) - 1)/g`, `J_1 = dJ_0/dg`, `J_2 = d^2J_0/dg^2`
/// with Taylor branches near `g*t = 0` so `gamma = 0` retains full 53-bit precision.
fn gompertz_j(t: f64, g: f64) -> Option<(f64, f64, f64)> {
    if t <= 0.0 {
        return Some((0.0, 0.0, 0.0));
    }
    let x = g * t;
    if !x.is_finite() || x > 650.0 {
        return None;
    }
    if x < -650.0 {
        // `exp(x)` underflows to 0.0 to full IEEE-754 precision (and `g < 0` since `t > 0`).
        let inv_g = 1.0 / g;
        let j0 = -inv_g;
        let j1 = inv_g * inv_g;
        let j2 = -2.0 * j1 * inv_g;
        return (j0.is_finite() && j1.is_finite() && j2.is_finite()).then_some((j0, j1, j2));
    }
    let ax = x.abs();
    let j0 = if ax < 1e-5 {
        t * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x / 24.0)))
    } else {
        x.exp_m1() / g
    };
    let j1 = if ax < 1e-4 {
        t * t * (0.5 + x * (1.0 / 3.0 + x * (0.125 + x * (1.0 / 30.0 + x / 144.0))))
    } else {
        (t * x.exp() - j0) / g
    };
    let j2 = if ax < 1e-3 {
        t * t
            * t
            * (1.0 / 3.0
                + x * (0.25 + x * (0.1 + x * (1.0 / 36.0 + x * (1.0 / 168.0 + x / 960.0)))))
    } else {
        (t * t * x.exp() - 2.0 * j1) / g
    };
    (j0.is_finite() && j1.is_finite() && j2.is_finite()).then_some((j0, j1, j2))
}

/// Per-observation `(ll_i, d_ll/d_eta, d_ll/d_theta, -d^2ll/d_eta^2, -d^2ll/d_eta_theta, -d^2ll/d_theta^2)`
/// in unscaled `(eta, theta)` coordinates (where for Gompertz, `theta = gamma` unscaled).
#[allow(clippy::too_many_arguments)]
pub(crate) fn streg_obs_derivs(
    dist: StregDist,
    metric: StregMetric,
    t0: f64,
    t: f64,
    d: bool,
    eta: f64,
    theta: f64,
    t_ref: f64,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    if !eta.is_finite() || !theta.is_finite() || t <= 0.0 || t0 < 0.0 || t <= t0 {
        return None;
    }
    let df = if d { 1.0 } else { 0.0 };
    match (dist, metric) {
        (StregDist::Exponential, StregMetric::Hazard) => {
            if eta.abs() > 650.0 {
                return None;
            }
            let lam = eta.exp();
            let dt = t - t0;
            let e_dt = lam * dt;
            if !e_dt.is_finite() {
                return None;
            }
            let ll = df * (eta + t.ln()) - e_dt;
            let g_eta = df - e_dt;
            Some((ll, g_eta, 0.0, e_dt, 0.0, 0.0))
        }
        (StregDist::Exponential, StregMetric::Time) => {
            if eta.abs() > 650.0 {
                return None;
            }
            let lam = (-eta).exp();
            let dt = t - t0;
            let e_dt = lam * dt;
            if !e_dt.is_finite() {
                return None;
            }
            let ll = df * (t.ln() - eta) - e_dt;
            let g_eta = -df + e_dt;
            Some((ll, g_eta, 0.0, e_dt, 0.0, 0.0))
        }
        (StregDist::Weibull, StregMetric::Hazard) => {
            if !(-700.0..=650.0).contains(&theta) || !eta.is_finite() {
                return None;
            }
            let p = theta.exp();
            let ln_t = if t_ref > 0.0 {
                let rel = (t - t_ref) / t_ref;
                if rel.abs() < 0.5 {
                    rel.ln_1p()
                } else {
                    (t / t_ref).ln()
                }
            } else {
                t.ln()
            };
            let pt1 = p * ln_t;
            let s1 = eta + pt1;
            if !pt1.is_finite() || !s1.is_finite() || s1 > 650.0 {
                return None;
            }
            // Compute `h1 - h0`, `b1 - b0`, and `c1 - c0` via `delta = p * ln(t / t0) > 0`
            // and `-(-delta).exp_m1()` so closely spaced `t0` and `t` never cancel to zero at
            // extreme `theta` or large `t0`.
            let (dh, db, dc) = if t0 > 0.0 {
                let delta = p * ((t - t0) / t0).ln_1p();
                if !delta.is_finite() || delta <= 0.0 {
                    return None;
                }
                if s1 < -650.0 {
                    (0.0, 0.0, 0.0)
                } else {
                    let h1 = s1.exp();
                    let dh = h1 * (-(-delta).exp_m1());
                    let h0 = if delta > 650.0 {
                        0.0
                    } else {
                        h1 * (-delta).exp()
                    };
                    let pt0 = pt1 - delta;
                    let db = pt1 * dh + delta * h0;
                    let dc = pt1 * (1.0 + pt1) * dh + delta * (1.0 + pt1 + pt0) * h0;
                    (dh, db, dc)
                }
            } else if s1 < -650.0 {
                (0.0, 0.0, 0.0)
            } else {
                let h1 = s1.exp();
                let b1 = pt1 * h1;
                (h1, b1, b1 * (1.0 + pt1))
            };
            let ll = if d { theta + s1 } else { 0.0 } - dh;
            let g_eta = df - dh;
            let g_th = if d { 1.0 + pt1 } else { 0.0 } - db;
            let nh_ee = dh;
            let nh_et = db;
            let nh_tt = dc - if d { pt1 } else { 0.0 };
            (ll.is_finite() && nh_ee.is_finite() && nh_et.is_finite() && nh_tt.is_finite())
                .then_some((ll, g_eta, g_th, nh_ee, nh_et, nh_tt))
        }
        (StregDist::Weibull, StregMetric::Time) => {
            if !(-700.0..=650.0).contains(&theta) || eta.abs() > 650.0 {
                return None;
            }
            let p = theta.exp();
            let ln_t = t.ln();
            let u1 = p * (ln_t - eta);
            if !u1.is_finite() || u1 > 650.0 {
                return None;
            }
            let (dh, du_h, d1u_h, du1u_h) = if t0 > 0.0 {
                let delta = p * ((t - t0) / t0).ln_1p();
                if !delta.is_finite() || delta <= 0.0 {
                    return None;
                }
                if u1 < -650.0 {
                    (0.0, 0.0, 0.0, 0.0)
                } else {
                    let h1 = u1.exp();
                    let dh = h1 * (-(-delta).exp_m1());
                    let h0 = if delta > 650.0 {
                        0.0
                    } else {
                        h1 * (-delta).exp()
                    };
                    let u0 = u1 - delta;
                    let du_h = u1 * dh + delta * h0;
                    let d1u_h = (1.0 + u1) * dh + delta * h0;
                    let du1u_h = u1 * (1.0 + u1) * dh + delta * (1.0 + u1 + u0) * h0;
                    (dh, du_h, d1u_h, du1u_h)
                }
            } else if u1 < -650.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let h1 = u1.exp();
                let u1h1 = u1 * h1;
                (h1, u1h1, (1.0 + u1) * h1, u1h1 * (1.0 + u1))
            };
            let ll = if d { theta + u1 } else { 0.0 } - dh;
            let g_eta = if dh == 0.0 && !d { 0.0 } else { p * (dh - df) };
            let g_th = if d { 1.0 + u1 } else { 0.0 } - du_h;
            let nh_ee = if dh == 0.0 { 0.0 } else { p * p * dh };
            let et_inner = df - d1u_h;
            let nh_et = if et_inner == 0.0 { 0.0 } else { p * et_inner };
            let nh_tt = du1u_h - if d { u1 } else { 0.0 };
            (ll.is_finite() && nh_ee.is_finite() && nh_et.is_finite() && nh_tt.is_finite())
                .then_some((ll, g_eta, g_th, nh_ee, nh_et, nh_tt))
        }
        (StregDist::Lognormal, _) => {
            if theta.abs() > 650.0 || eta.abs() > 650.0 {
                return None;
            }
            let inv_sig = (-theta).exp();
            let ln_t = t.ln();
            let z1 = (ln_t - eta) * inv_sig;
            if !z1.is_finite() {
                return None;
            }
            let half_ln2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
            let (ll1, z1_eff, g1, h1) = if d {
                if z1.abs() > 1e6 {
                    return None;
                }
                (-theta - half_ln2pi - 0.5 * z1 * z1, z1, -z1, 1.0)
            } else if z1 < -38.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else if z1 > 1e100 {
                return None;
            } else {
                let ln_s1 = crate::estimation::heavy_math::ln_norm_cdf(-z1);
                let lam1 = crate::estimation::heavy_math::inv_mills(-z1);
                let dlam1 = crate::estimation::heavy_math::inv_mills_deriv(-z1);
                (ln_s1, z1, -lam1, -dlam1)
            };
            let (ll0, z0, g0, h0) = if t0 > 0.0 {
                let z = (t0.ln() - eta) * inv_sig;
                if !z.is_finite() {
                    return None;
                }
                if z < -38.0 {
                    (0.0, 0.0, 0.0, 0.0)
                } else if z > 1e100 {
                    return None;
                } else {
                    let ln_s0 = crate::estimation::heavy_math::ln_norm_cdf(-z);
                    let lam0 = crate::estimation::heavy_math::inv_mills(-z);
                    let dlam0 = crate::estimation::heavy_math::inv_mills_deriv(-z);
                    (ln_s0, z, lam0, dlam0)
                }
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let ll = ll1 - ll0;
            let g_sum = g1 + g0;
            let h_sum = h1 + h0;
            let et_inner = (z1_eff * h1 - g1) + (z0 * h0 - g0);
            let g_eta = if g_sum == 0.0 { 0.0 } else { -inv_sig * g_sum };
            let g_th = -df - z1_eff * g1 - z0 * g0;
            let nh_ee = if h_sum == 0.0 {
                0.0
            } else {
                inv_sig * inv_sig * h_sum
            };
            let nh_et = if et_inner == 0.0 {
                0.0
            } else {
                inv_sig * et_inner
            };
            let nh_tt = (z1_eff * z1_eff * h1 - z1_eff * g1) + (z0 * z0 * h0 - z0 * g0);
            (ll.is_finite() && nh_ee.is_finite() && nh_et.is_finite() && nh_tt.is_finite())
                .then_some((ll, g_eta, g_th, nh_ee, nh_et, nh_tt))
        }
        (StregDist::Loglogistic, _) => {
            if theta.abs() > 650.0 || eta.abs() > 650.0 {
                return None;
            }
            let inv_gam = (-theta).exp();
            let ln_t = t.ln();
            let u1 = (ln_t - eta) * inv_gam;
            if !u1.is_finite() {
                return None;
            }
            let (ll1, u1_eff, g1, h1) = if !d && u1 < -50.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else if !d && u1 > 500.0 {
                if u1 > 1e100 {
                    return None;
                }
                (-u1, u1, -1.0, 0.0)
            } else if u1.abs() > 1e6 {
                return None;
            } else {
                let sp1 = softplus(u1);
                let q1 = invlogit_f64(u1);
                (
                    if d { -theta + u1 } else { 0.0 } - (1.0 + df) * sp1,
                    u1,
                    df - (1.0 + df) * q1,
                    (1.0 + df) * q1 * (1.0 - q1),
                )
            };
            let (ll0, u0, g0, h0) = if t0 > 0.0 {
                let u = (t0.ln() - eta) * inv_gam;
                if !u.is_finite() {
                    return None;
                }
                if u < -50.0 {
                    (0.0, 0.0, 0.0, 0.0)
                } else if u > 500.0 {
                    if u > 1e100 {
                        return None;
                    }
                    (-u, u, 1.0, 0.0)
                } else if u.abs() > 1e6 {
                    return None;
                } else {
                    let q0 = invlogit_f64(u);
                    (-softplus(u), u, q0, -q0 * (1.0 - q0))
                }
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let ll = ll1 - ll0;
            let g_sum = g1 + g0;
            let h_sum = h1 + h0;
            let et_inner = (u1_eff * h1 - g1) + (u0 * h0 - g0);
            let g_eta = if g_sum == 0.0 { 0.0 } else { -inv_gam * g_sum };
            let g_th = -df - u1_eff * g1 - u0 * g0;
            let nh_ee = if h_sum == 0.0 {
                0.0
            } else {
                inv_gam * inv_gam * h_sum
            };
            let nh_et = if et_inner == 0.0 {
                0.0
            } else {
                inv_gam * et_inner
            };
            let nh_tt = (u1_eff * u1_eff * h1 - u1_eff * g1) + (u0 * u0 * h0 - u0 * g0);
            (ll.is_finite() && nh_ee.is_finite() && nh_et.is_finite() && nh_tt.is_finite())
                .then_some((ll, g_eta, g_th, nh_ee, nh_et, nh_tt))
        }
        (StregDist::Gompertz, _) => {
            if !eta.is_finite() {
                return None;
            }
            let (e0, e1, e2) = if t0 > 0.0 {
                let dt = t - t0;
                let s0 = eta + theta * t0;
                let s1 = eta + theta * t;
                if !s0.is_finite() || !s1.is_finite() || s0 > 650.0 || s1 > 650.0 {
                    return None;
                }
                let gdt = theta * dt;
                if gdt > 650.0 {
                    let lam1 = s1.exp();
                    let inv_g = 1.0 / theta;
                    let inv_g2 = inv_g * inv_g;
                    let e0 = lam1 * inv_g;
                    let e1 = lam1 * (t * inv_g - inv_g2);
                    let e2 = lam1 * (t * t * inv_g - 2.0 * t * inv_g2 + 2.0 * inv_g2 * inv_g);
                    (e0, e1, e2)
                } else if s0 < -650.0 && s1 < -650.0 {
                    (0.0, 0.0, 0.0)
                } else {
                    let (j0, j1, j2) = gompertz_j(dt, theta)?;
                    let lam0 = if s0 < -650.0 { 0.0 } else { s0.exp() };
                    let e0 = lam0 * j0;
                    let e1 = lam0 * (t0 * j0 + j1);
                    let e2 = lam0 * (t0 * t0 * j0 + 2.0 * t0 * j1 + j2);
                    (e0, e1, e2)
                }
            } else {
                if eta.abs() > 650.0 {
                    return None;
                }
                let (j0, j1, j2) = gompertz_j(t, theta)?;
                let lam = eta.exp();
                (lam * j0, lam * j1, lam * j2)
            };
            if !e0.is_finite() || !e1.is_finite() || !e2.is_finite() {
                return None;
            }
            let ll = if d { eta + theta * t + t.ln() } else { 0.0 } - e0;
            let g_eta = df - e0;
            let g_th = if d { t } else { 0.0 } - e1;
            Some((ll, g_eta, g_th, e0, e1, e2))
        }
    }
}

struct StregProblem {
    dist: StregDist,
    metric: StregMetric,
    x: Vec<f64>,
    px: usize,
    /// Ancillary design matrix (`n x pz`, row-major): `pz = 0` for exponential, `pz = 1` with all
    /// `1.0` for scalar auxiliary parameter, or `pz = kept_anc.len()` when `ancillary()` is given.
    z: Vec<f64>,
    pz: usize,
    /// For Gompertz, `theta_opt = gamma * aux_scale`, so `gamma = theta_opt / aux_scale`.
    aux_scale: f64,
    /// Positive reference time `t_ref` for exact log-time centering (`ln(t / t_ref)` via `ln_1p`)
    /// in plain Weibull PH on tightly clustered/extreme-scale survival times (`0.0` = unshifted).
    t_ref: f64,
    t0: Vec<f64>,
    t: Vec<f64>,
    d: Vec<bool>,
    w: Vec<f64>,
    off: Vec<f64>,
    threads: usize,
    /// What stays the same for all coefficients.
    fixed: OnceLock<StregFixed>,
}

struct StregFixed {
    logs: Logs,
    /// Whether the auxiliary parameter is the same for all records.
    is_scalar: bool,
}

impl StregProblem {
    fn n(&self) -> usize {
        self.t.len()
    }

    fn p(&self) -> usize {
        self.px + self.pz
    }

    fn records(&self) -> streg_rows::Records<'_> {
        streg_rows::Records {
            dist: self.dist,
            metric: self.metric,
            t0: &self.t0,
            t: &self.t,
            d: &self.d,
            t_ref: self.t_ref,
        }
    }

    fn fixed(&self) -> &StregFixed {
        self.fixed.get_or_init(|| StregFixed {
            logs: Logs::new(&self.records()),
            is_scalar: self.pz == 1 && self.z.iter().all(|z| *z == 1.0),
        })
    }

    /// The regressors, and the threads for the numbers of the records.
    fn design(&self) -> DesignRows<'_> {
        let n = self.n();
        let threads = if n < 32_768 { 1 } else { self.threads };
        DesignRows::all(&self.x, n, self.px).with_threads(threads)
    }

    /// The log likelihood of the `rows` at `b`, and in a block of six columns the derivatives by
    /// `eta` and `theta` in the order of [`streg_obs_derivs`], all of them with the weights; and how
    /// many rows have one.
    fn rows<const K: usize>(
        &self,
        design: &DesignRows<'_>,
        b: &[f64],
        rows: Range<usize>,
        terms: &mut Block<K>,
    ) -> usize {
        let (n, (b, b_z)) = (rows.len(), b.split_at(self.px));
        let mut eta = [0.0; ROWS];
        eta[..n].copy_from_slice(&self.off[rows.clone()]);
        design.add_dots(rows.clone(), b, &mut eta[..n]);
        let inv_s = 1.0 / self.aux_scale;
        let mut theta = [0.0; ROWS];
        let fixed = self.fixed();
        if fixed.is_scalar {
            theta = [(0.0 + b_z[0]) * inv_s; ROWS];
        } else if self.pz > 0 {
            let z = &self.z[rows.start * self.pz..rows.end * self.pz];
            for (theta, z) in theta.iter_mut().zip(z.chunks_exact(self.pz)) {
                *theta = z.iter().zip(b_z).fold(0.0, |sum, (z, b)| sum + z * b) * inv_s;
            }
        }
        let good = (self.records()).rows(&fixed.logs, rows.clone(), &eta, &theta, terms);
        multiply_all(terms, &self.w[rows]);
        good
    }

    fn evaluate(&self, b: &[f64]) -> MlDerivs {
        let (n, p, px, pz) = (self.n(), self.p(), self.px, self.pz);
        let inv_s = 1.0 / self.aux_scale;
        let inv_s2 = inv_s * inv_s;
        let design = self.design();
        let compute = |rows: Range<usize>, terms: &mut Block<6>| {
            let good = self.rows(&design, b, rows.clone(), terms);
            let [_, _, g_theta, _, et, tt] = terms;
            for (columns, factor) in [(g_theta, inv_s), (et, inv_s), (tt, inv_s2)] {
                columns[..rows.len()].iter_mut().for_each(|v| *v *= factor);
            }
            good
        };
        if pz == 0 || self.fixed().is_scalar {
            let mut sums = IndexSums::new(&design, n, px, pz > 0);
            let all = in_row_order(n, design.threads(), compute, |rows, terms| {
                sums.add(rows, terms.each_ref().map(|v| &v[..]));
            });
            return if all { sums.finish() } else { no_derivs(p) };
        }
        let mut ll = 0.0;
        let mut grad = vec![0.0; p];
        // The blocks of the negative Hessian.
        let mut xx = OuterSums::new(px, 1, self.threads);
        let mut zz = OuterSums::new(pz, 1, self.threads);
        let mut zx = vec![0.0; pz * px];
        let all = in_row_order(n, design.threads(), compute, |rows, terms| {
            for (k, i) in rows.enumerate() {
                let xi = &self.x[i * px..(i + 1) * px];
                let zi = &self.z[i * pz..(i + 1) * pz];
                let [own_ll, g_eta, g_theta, ee, et, tt] = terms.each_ref().map(|v| v[k]);
                ll += own_ll;
                for (g, x) in grad.iter_mut().zip(xi) {
                    *g += g_eta * x;
                }
                xx.add(ee, xi);
                for (m, zim) in zi.iter().enumerate() {
                    grad[px + m] += g_theta * zim;
                    let f_et = et * zim;
                    for (cell, x) in zx[m * px..(m + 1) * px].iter_mut().zip(xi) {
                        *cell += f_et * x;
                    }
                }
                zz.add(tt, zi);
            }
        });
        if !all {
            return no_derivs(p);
        }
        let mut neg_h = vec![0.0; p * p];
        let (xx, zz) = (xx.finish(), zz.finish());
        for r in 0..p {
            for c in r..p {
                let v = if c < px {
                    xx[r * px + c]
                } else if r < px {
                    zx[(c - px) * px + r]
                } else {
                    zz[(r - px) * pz + (c - px)]
                };
                neg_h[r * p + c] = v;
                neg_h[c * p + r] = v;
            }
        }
        MlDerivs { ll, grad, neg_h }
    }

    /// Observed negative Hessian for `e(V)` and sandwich bread.
    ///
    /// Black-box Stata 19.5: for Weibull AFT with `ancillary()`, `e(V)` uses
    /// `-p^2 * d^2 ll / dp^2 = (u1^2 * h1 - u0^2 * h0) + d` (`nh_tt + g_th`) for the `ln_p`
    /// block rather than `-d^2 ll / d(ln p)^2`. At the MLE with scalar `ln_p`, `sum(g_th) = 0`
    /// so both coincide; with ancillary covariates they differ by `sum(w_i * g_th_i * Z_i Z_i')`.
    fn oim_neg_h(&self, b: &[f64]) -> Vec<f64> {
        let mut neg_h = self.evaluate(b).neg_h;
        if !(self.dist == StregDist::Weibull && self.metric == StregMetric::Time && self.pz > 1) {
            return neg_h;
        }
        let p = self.p();
        let px = self.px;
        let pz = self.pz;
        let n = self.n();
        let inv_s = 1.0 / self.aux_scale;
        let inv_s2 = inv_s * inv_s;
        for i in 0..n {
            let mut eta = self.off[i];
            for (j, &bj) in b.iter().enumerate().take(px) {
                eta += self.x[i * px + j] * bj;
            }
            let mut zlin = 0.0;
            for m in 0..pz {
                zlin += self.z[i * pz + m] * b[px + m];
            }
            let theta = zlin * inv_s;
            if let Some((_, _, g_th, _, _, _)) = streg_obs_derivs(
                self.dist,
                self.metric,
                self.t0[i],
                self.t[i],
                self.d[i],
                eta,
                theta,
                self.t_ref,
            ) {
                let adj = self.w[i] * g_th * inv_s2;
                for m in 0..pz {
                    let am = adj * self.z[i * pz + m];
                    for c in m..pz {
                        let v = am * self.z[i * pz + c];
                        neg_h[(px + m) * p + (px + c)] += v;
                        if c != m {
                            neg_h[(px + c) * p + (px + m)] += v;
                        }
                    }
                }
            }
        }
        neg_h
    }

    /// Unweighted per-observation score matrix (`n x p`, row-major) for `ml_common::sandwich`.
    fn obs_scores(&self, b: &[f64]) -> Vec<f64> {
        let p = self.p();
        let px = self.px;
        let pz = self.pz;
        let n = self.n();
        let inv_s = 1.0 / self.aux_scale;
        let mut out = vec![0.0; n * p];
        for i in 0..n {
            let mut eta = self.off[i];
            for (j, &bj) in b.iter().enumerate().take(px) {
                eta += self.x[i * px + j] * bj;
            }
            let theta = if pz > 0 {
                let mut zlin = 0.0;
                for m in 0..pz {
                    zlin += self.z[i * pz + m] * b[px + m];
                }
                zlin * inv_s
            } else {
                0.0
            };
            if let Some((_, g_eta, g_th, _, _, _)) = streg_obs_derivs(
                self.dist,
                self.metric,
                self.t0[i],
                self.t[i],
                self.d[i],
                eta,
                theta,
                self.t_ref,
            ) {
                for j in 0..px {
                    out[i * p + j] = g_eta * self.x[i * px + j];
                }
                if pz > 0 {
                    let g_ts = g_th * inv_s;
                    for m in 0..pz {
                        out[i * p + px + m] = g_ts * self.z[i * pz + m];
                    }
                }
            }
        }
        out
    }
}

impl MlProblem for StregProblem {
    fn dim(&self) -> usize {
        self.p()
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let design = self.design();
        let compute = |rows: Range<usize>, terms: &mut Block<1>| self.rows(&design, b, rows, terms);
        sum_in_order(self.n(), design.threads(), compute)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.evaluate(b)
    }
}

#[allow(clippy::too_many_arguments)]
fn streg_null_start(
    dist: StregDist,
    metric: StregMetric,
    t0: &[f64],
    t: &[f64],
    d: &[bool],
    w: &[f64],
    off: &[f64],
    has_const: bool,
    has_anc_const: bool,
) -> Vec<f64> {
    let n = t.len();
    let sum_wd: f64 = (0..n).filter(|&i| d[i]).map(|i| w[i]).sum();
    let sum_wr: f64 = (0..n).map(|i| w[i] * (t[i] - t0[i])).sum();
    let sw: f64 = w.iter().sum::<f64>().max(1e-30);
    let mean_off: f64 = (0..n).map(|i| w[i] * off[i]).sum::<f64>() / sw;
    let rate_ln = if sum_wd > 0.0 && sum_wr > 0.0 {
        (sum_wd / sum_wr).ln()
    } else {
        -1.0
    };
    let has_t0 = t0.iter().any(|&v| v > 0.0);
    // For AFT distributions (`Weibull Time`, `Lognormal`, `Loglogistic`), `eta` enters via
    // `ln(t) - (off + x*b)`, so dispersion of the null residual is `sd(ln(t) - off)`.
    // Without a main constant (`!has_const`), `eta = off`, so scale is `rms(ln(t) - off)`.
    let r_at = |i: usize| -> f64 {
        if metric == StregMetric::Time {
            t[i].ln() - off[i]
        } else {
            t[i].ln()
        }
    };
    let mean_r: f64 = (0..n).map(|i| w[i] * r_at(i)).sum::<f64>() / sw;
    let var_r: f64 = (0..n)
        .map(|i| {
            let diff = r_at(i) - mean_r;
            w[i] * diff * diff
        })
        .sum::<f64>()
        / sw;
    let raw_sd_r = var_r.sqrt();
    let rms_r = ((0..n)
        .map(|i| {
            let r = r_at(i);
            w[i] * r * r
        })
        .sum::<f64>()
        / sw)
        .sqrt();
    let sd_r = if raw_sd_r > 0.0 {
        raw_sd_r.clamp(1e-10, 5.0)
    } else {
        0.2
    };
    match (dist, metric) {
        (StregDist::Exponential, StregMetric::Hazard) => vec![rate_ln - mean_off],
        (StregDist::Exponential, StregMetric::Time) => vec![-rate_ln - mean_off],
        (StregDist::Weibull, StregMetric::Hazard) => {
            if has_const && has_anc_const && !has_t0 && raw_sd_r > 0.0 && raw_sd_r < 0.05 {
                // Tightly clustered times (`sd(ln t) << 1`, no delayed entry, free `ln_p` constant):
                // start on the Weibull PH Gumbel moment curve `eta = -p * mean(ln t)` so
                // `eta + p * ln(t) ~ O(1)`.
                let p0 = (std::f64::consts::PI / (6.0_f64.sqrt() * sd_r)).clamp(1.0, 1e9);
                vec![-p0 * mean_r - mean_off, p0.ln()]
            } else {
                vec![rate_ln - mean_off, 0.0]
            }
        }
        (StregDist::Weibull, StregMetric::Time) => {
            if has_const && (has_anc_const || raw_sd_r < 1e-4) && raw_sd_r > 0.0 && raw_sd_r < 0.05
            {
                let p0 = (std::f64::consts::PI / (6.0_f64.sqrt() * sd_r)).clamp(1.0, 1e9);
                vec![mean_r, p0.ln()]
            } else {
                vec![-rate_ln - mean_off, 0.0]
            }
        }
        (StregDist::Lognormal, _) => {
            if has_const {
                vec![mean_r, sd_r.ln()]
            } else {
                let sd_nc = rms_r.clamp(0.1, 5.0);
                vec![0.0, sd_nc.ln()]
            }
        }
        (StregDist::Loglogistic, _) => {
            if has_const {
                let g0 = (sd_r * 3.0_f64.sqrt() / std::f64::consts::PI).clamp(1e-10, 5.0);
                vec![mean_r, g0.ln()]
            } else {
                let g_nc = (raw_sd_r.clamp(0.2, 5.0) * 3.0_f64.sqrt() / std::f64::consts::PI)
                    .clamp(0.15, 5.0);
                vec![0.0, g_nc.ln()]
            }
        }
        (StregDist::Gompertz, _) => vec![rate_ln - mean_off, 0.0],
    }
}

/// Post Stata's 9-row `r(table)` (including `_diparm1` transformed auxiliary parameter columns
/// for Weibull / Lognormal / Loglogistic) and table metadata after `streg` fit or replay.
fn store_streg_r_table(
    est: &EstimationResult,
    dist: StregDist,
    session: &mut StataSession,
    level: f64,
    display: crate::estimation::result::DisplayOptions,
) {
    let shown = session.output_enabled();
    if display.notable {
        session.r_returns_mut().clear();
        return;
    }
    let mut table = est.coefficient_table_with_eform(level, display.eform);
    if let Some(aux_name) = dist.aux_stripe()
        && let Some(aux_idx) = est
            .stripes
            .iter()
            .position(|(eq, nm)| eq == "/" && nm == aux_name)
    {
        let extra_specs: &[(&str, f64)] = match dist {
            StregDist::Weibull => &[("p", 1.0), ("1/p", -1.0)],
            StregDist::Lognormal => &[("sigma", 1.0)],
            StregDist::Loglogistic => &[("gamma", 1.0)],
            StregDist::Exponential | StregDist::Gompertz => &[],
        };
        if !extra_specs.is_empty() {
            let old_k = table.cols;
            let new_k = old_k + extra_specs.len();
            let b_val = est.b.get(aux_idx).copied().unwrap_or(f64::NAN);
            let var_val = est
                .v
                .get(aux_idx * old_k + aux_idx)
                .copied()
                .unwrap_or(f64::NAN);
            let se_val = (var_val > 0.0 && var_val.is_finite()).then(|| var_val.sqrt());
            let crit_cell = table.values[7 * old_k + aux_idx];
            let crit_val = match crit_cell {
                crate::session::MatrixCell::Finite(c) => Some(c),
                _ => None,
            };
            let cell = |v: Option<f64>| match v {
                Some(x) if x.is_finite() => crate::session::MatrixCell::Finite(x),
                _ => crate::session::MatrixCell::Missing(crate::session::StataMissing::Dot),
            };
            let mut new_vals =
                vec![
                    crate::session::MatrixCell::Missing(crate::session::StataMissing::Dot);
                    9 * new_k
                ];
            for r in 0..9 {
                for c in 0..old_k {
                    new_vals[r * new_k + c] = table.values[r * old_k + c];
                }
            }
            for (ei, &(cname, sign)) in extra_specs.iter().enumerate() {
                let col = old_k + ei;
                let s_b = sign * b_val;
                let exp_b = s_b.exp();
                let exp_se = se_val.map(|s| exp_b * s);
                let (lo, hi) = match (se_val, crit_val) {
                    (Some(s), Some(c)) => (Some((s_b - c * s).exp()), Some((s_b + c * s).exp())),
                    _ => (None, None),
                };
                new_vals[col] = cell(Some(exp_b));
                new_vals[new_k + col] = cell(exp_se);
                new_vals[2 * new_k + col] =
                    crate::session::MatrixCell::Missing(crate::session::StataMissing::B);
                new_vals[3 * new_k + col] =
                    crate::session::MatrixCell::Missing(crate::session::StataMissing::B);
                new_vals[4 * new_k + col] = cell(lo);
                new_vals[5 * new_k + col] = cell(hi);
                new_vals[6 * new_k + col] =
                    crate::session::MatrixCell::Missing(crate::session::StataMissing::Dot);
                new_vals[7 * new_k + col] = crit_cell;
                new_vals[8 * new_k + col] = crate::session::MatrixCell::Finite(0.0);
                table
                    .col_stripes
                    .push(("_diparm1".to_string(), cname.to_string()));
            }
            table.cols = new_k;
            table.values = new_vals;
        }
    }
    let banner = est
        .macros
        .get("vcetype")
        .is_some_and(|v| !v.trim().is_empty());
    let r = session.r_returns_mut();
    r.clear();
    r.set_matrix("table", table);
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_scalar("k_eform", StataScalar::from_f64(1.0));
    if shown {
        r.set_scalar("PT_has_cnotes", StataScalar::from_f64(0.0));
        r.set_scalar("PT_has_legend", StataScalar::from_f64(0.0));
        r.set_scalar(
            "PT_k_ctitles",
            StataScalar::from_f64(if banner { 2.0 } else { 1.0 }),
        );
    }
}

/// [`store_streg_r_table`] with the table on screen.
pub(super) fn post_streg_r_table(
    est: &EstimationResult,
    dist: StregDist,
    session: &mut StataSession,
    level: f64,
    display: crate::estimation::result::DisplayOptions,
) {
    store_streg_r_table(est, dist, session, level, display);
    if !display.notable {
        super::coefficient_table::show_stored_table(session, level, Default::default());
    }
}

fn parse_streg_iterate(arg: Option<&str>) -> Result<usize, SessionError> {
    let raw = arg.unwrap_or("").trim();
    let v: f64 = raw
        .parse()
        .map_err(|_| SessionError::runtime(198, format!("iterate({raw}) invalid")))?;
    if !v.is_finite() || v.fract() != 0.0 {
        return Err(SessionError::runtime(
            198,
            format!("iterate({raw}) invalid"),
        ));
    }
    if v < 0.0 { Ok(16_000) } else { Ok(v as usize) }
}

/// Cholesky SPD solver for `streg, ancillary()`.
///
/// Always screens strictly-flat separated coordinates (`|neg_h[i,i]| <= 1e-18 && |grad[i]| <= 1e-10`)
/// so multi-boundary separated fits converge cleanly. When `precond` is `true` (extreme tight-time
/// dispersion `sd(ln t - off) < 1e-4`), applies Jacobi diagonal preconditioning `D^{-1/2} (-H) D^{-1/2}`
/// so `1/sigma^2 ~ 1e16` main-equation blocks never drown out `O(1)` ancillary blocks; on ordinary
/// time scales (`precond == false`), keeps unpreconditioned pivots so separated `lnsigma`/`ln_p`
/// asymptotes stop cleanly instead of marching into `1/sigma^2` explosion.
fn cholesky_solve_spd_streg(
    neg_h: &[f64],
    grad: &[f64],
    p: usize,
    rel_tol: f64,
    precond: bool,
) -> Option<Vec<f64>> {
    if p == 0 {
        return Some(Vec::new());
    }
    let mut act = Vec::with_capacity(p);
    for i in 0..p {
        let diag = neg_h[i * p + i];
        if !diag.is_finite() || !grad[i].is_finite() {
            return None;
        }
        if diag.abs() <= 1e-18 && grad[i].abs() <= 1e-10 {
            continue;
        }
        if diag <= 0.0 {
            return None;
        }
        act.push(i);
    }
    let m = act.len();
    if m == 0 {
        return Some(vec![0.0; p]);
    }
    let d: Vec<f64> = if precond {
        act.iter().map(|&i| neg_h[i * p + i].sqrt()).collect()
    } else {
        vec![1.0; m]
    };
    let min_piv = if precond {
        rel_tol
    } else {
        let diag_scale = act
            .iter()
            .map(|&i| neg_h[i * p + i].abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        rel_tol * diag_scale
    };
    let mut l = vec![0.0; m * m];
    for a in 0..m {
        let ia = act[a];
        let da = d[a];
        for b in 0..=a {
            let ib = act[b];
            let mut sum = neg_h[ia * p + ib] / (da * d[b]);
            for k in 0..b {
                sum -= l[a * m + k] * l[b * m + k];
            }
            if a == b {
                if !sum.is_finite() || sum <= min_piv {
                    return None;
                }
                l[a * m + b] = sum.sqrt();
            } else {
                l[a * m + b] = sum / l[b * m + b];
            }
        }
    }
    let mut y = vec![0.0; m];
    for a in 0..m {
        let mut s = grad[act[a]] / d[a];
        for k in 0..a {
            s -= l[a * m + k] * y[k];
        }
        y[a] = s / l[a * m + a];
    }
    let mut z = vec![0.0; m];
    for a in (0..m).rev() {
        let mut s = y[a];
        for k in (a + 1)..m {
            s -= l[k * m + a] * z[k];
        }
        z[a] = s / l[a * m + a];
    }
    let mut step = vec![0.0; p];
    for a in 0..m {
        let val = z[a] / d[a];
        if !val.is_finite() {
            return None;
        }
        step[act[a]] = val;
    }
    Some(step)
}

/// Modified Newton-Raphson maximizer tailored for `streg, ancillary()` likelihoods:
/// - Strict Cholesky SPD Newton steps with spectral Greenstadt fallback on indefinite Hessians
///   (diagonally preconditioned only when `precond == true` on extreme tight-time scales).
/// - Backtracking-only line search (never forward-steps `scale > 1.0`, avoiding overshoot into
///   separate basins or flat asymptotes) with Armijo peak-checking when `scale = 1.0` captures
///   less than `0.25 * g^T d`.
/// - Generalized-inverse `nrtol` check (`sym_invsym_pivoted`) so separated parameters on flat
///   asymptotes stop cleanly without marching until the Hessian explodes `1/sigma^2` or underflows
///   `e(rank)`.
fn maximize_streg_nr(
    problem: &dyn MlProblem,
    b0: Vec<f64>,
    max_iter: usize,
    precond: bool,
    cancel: &crate::session::CancelToken,
) -> Result<crate::estimation::ml_common::MlFit, SessionError> {
    let p = problem.dim();
    let mut b = b0;
    let mut cur = problem.derivs(&b);
    if !cur.ll.is_finite() {
        return Err(SessionError::runtime(1400, "initial values not feasible"));
    }
    if p == 0 || max_iter == 0 {
        return Ok(crate::estimation::ml_common::MlFit {
            b,
            derivs: cur,
            converged: p == 0,
            iterations: 0,
        });
    }
    let mut converged = false;
    let mut iterations = 0usize;
    let mut stall_iters = 0usize;
    let mut flat_ll_iters = 0usize;

    for it in 1..=max_iter {
        cancel.check()?;
        let gnorm: f64 = cur.grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        let mut step =
            if let Some(nr) = cholesky_solve_spd_streg(&cur.neg_h, &cur.grad, p, 1e-14, precond) {
                let slope: f64 = nr.iter().zip(&cur.grad).map(|(a, c)| a * c).sum();
                let snorm: f64 = nr.iter().map(|s| s * s).sum::<f64>().sqrt();
                let dir_tol = if precond { 1e-14 } else { 1e-12 };
                if slope > 0.0 && (gnorm == 0.0 || slope >= dir_tol * gnorm * snorm) {
                    nr
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
        if step.is_empty() {
            if precond {
                // Diagonally-preconditioned Greenstadt spectral step on extreme tight-time scales.
                let inv_d: Vec<f64> = (0..p)
                    .map(|i| 1.0 / cur.neg_h[i * p + i].abs().max(1e-12).sqrt())
                    .collect();
                let mut h_s = vec![0.0; p * p];
                let mut g_s = vec![0.0; p];
                for i in 0..p {
                    g_s[i] = inv_d[i] * cur.grad[i];
                    for j in 0..p {
                        h_s[i * p + j] = inv_d[i] * cur.neg_h[i * p + j] * inv_d[j];
                    }
                }
                let (evals, evecs) = crate::estimation::ml_common::sym_eigen(&h_s, p);
                let max_abs = evals
                    .iter()
                    .map(|e| e.abs())
                    .fold(0.0_f64, f64::max)
                    .max(1.0);
                let floor = 1e-6 * max_abs;
                let mut z = vec![0.0; p];
                for k in 0..p {
                    let lam = evals[k].abs().max(floor);
                    let proj: f64 = (0..p).map(|i| evecs[i * p + k] * g_s[i]).sum();
                    let coeff = proj / lam;
                    for i in 0..p {
                        z[i] += coeff * evecs[i * p + k];
                    }
                }
                step = (0..p).map(|i| inv_d[i] * z[i]).collect();
            } else {
                let (evals, evecs) = crate::estimation::ml_common::sym_eigen(&cur.neg_h, p);
                let max_abs = evals
                    .iter()
                    .map(|e| e.abs())
                    .fold(0.0_f64, f64::max)
                    .max(1.0);
                let floor = 1e-6 * max_abs;
                step = vec![0.0; p];
                for k in 0..p {
                    let lam = evals[k].abs().max(floor);
                    let proj: f64 = (0..p).map(|i| evecs[i * p + k] * cur.grad[i]).sum();
                    let coeff = proj / lam;
                    for i in 0..p {
                        step[i] += coeff * evecs[i * p + k];
                    }
                }
            }
            let max_step = step.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);
            if max_step > 5.0 {
                let s = 5.0 / max_step;
                for v in &mut step {
                    *v *= s;
                }
            }
        }
        let slope: f64 = step.iter().zip(&cur.grad).map(|(a, c)| a * c).sum();
        let mut scale = 1.0;
        let mut b_new: Vec<f64>;
        let mut ll_new;
        let mut halvings = 0usize;
        loop {
            b_new = b.iter().zip(&step).map(|(x, s)| x + scale * s).collect();
            ll_new = problem.loglik(&b_new);
            if ll_new.is_finite() && ll_new >= cur.ll - 1e-12 * cur.ll.abs().max(1.0) {
                break;
            }
            halvings += 1;
            if halvings > 60 {
                break;
            }
            scale *= 0.5;
        }
        if halvings == 0 && slope > 0.0 && ll_new.is_finite() && (ll_new - cur.ll) < 0.25 * slope {
            // Full step may have overshot a ridge: check halved steps and keep the peak.
            let mut hs = 0.5;
            for _ in 0..8 {
                let bh: Vec<f64> = b.iter().zip(&step).map(|(x, s)| x + hs * s).collect();
                let llh = problem.loglik(&bh);
                if llh.is_finite() && llh > ll_new {
                    b_new = bh;
                    ll_new = llh;
                    hs *= 0.5;
                } else {
                    break;
                }
            }
        }
        if halvings > 60 && gnorm > 1e-12 && gnorm.is_finite() {
            let inv_g = (1.0 / gnorm).min(1.0);
            let g_dir: Vec<f64> = cur.grad.iter().map(|&g| g * inv_g).collect();
            let mut g_scale = 1.0;
            for gh in 0..=45 {
                let trial: Vec<f64> = b.iter().zip(&g_dir).map(|(x, s)| x + g_scale * s).collect();
                let ll_t = problem.loglik(&trial);
                if ll_t.is_finite() && ll_t > cur.ll + 1e-13 * cur.ll.abs().max(1.0) {
                    b_new = trial;
                    ll_new = ll_t;
                    halvings = gh;
                    break;
                }
                g_scale *= 0.5;
            }
        }
        if !ll_new.is_finite() {
            break;
        }
        let next = problem.derivs(&b_new);
        iterations = it;
        let ltol = (next.ll - cur.ll).abs() / (cur.ll.abs() + 1.0) < 1e-7;
        let tol = b_new
            .iter()
            .zip(&b)
            .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
            .fold(0.0, f64::max)
            < 1e-6;
        let g_unscaled_inf = next.grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        let g_metric_inf = if precond {
            (0..p)
                .map(|i| next.grad[i].abs() / next.neg_h[i * p + i].abs().max(1.0).sqrt())
                .fold(0.0_f64, f64::max)
        } else {
            g_unscaled_inf
        };
        let nrtol_q = if let Some(sn) =
            cholesky_solve_spd_streg(&next.neg_h, &next.grad, p, 1e-14, precond)
        {
            let q: f64 = next.grad.iter().zip(&sn).map(|(a, c)| a * c).sum();
            q.is_finite().then_some(q.abs())
        } else if precond {
            let inv_d: Vec<f64> = (0..p)
                .map(|i| 1.0 / next.neg_h[i * p + i].abs().max(1e-18).sqrt())
                .collect();
            let mut h_s = vec![0.0; p * p];
            let mut g_s = vec![0.0; p];
            for i in 0..p {
                g_s[i] = inv_d[i] * next.grad[i];
                for j in 0..p {
                    h_s[i * p + j] = inv_d[i] * next.neg_h[i * p + j] * inv_d[j];
                }
            }
            let (evals, _) = crate::estimation::ml_common::sym_eigen(&h_s, p);
            let max_abs = evals
                .iter()
                .map(|e| e.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let psd = evals.iter().all(|&e| e >= -1e-7 * max_abs);
            if psd {
                let (inv_hs, rank) = sym_invsym_pivoted(&h_s, p);
                let dropped_g_ok = (0..p).all(|i| {
                    inv_hs[i * p + i] != 0.0
                        || (g_s[i].abs() < 1e-4
                            && next.grad[i].abs() < 1e-4
                            && next.neg_h[i * p + i].abs() < 1e-3)
                });
                if dropped_g_ok {
                    if rank > 0 {
                        let v = mat_vec(&inv_hs, &g_s, p);
                        let q: f64 = g_s.iter().zip(&v).map(|(a, c)| a * c).sum();
                        q.is_finite().then_some(q.abs())
                    } else {
                        Some(0.0)
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            let (evals, _) = crate::estimation::ml_common::sym_eigen(&next.neg_h, p);
            let max_abs = evals
                .iter()
                .map(|e| e.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let psd = evals.iter().all(|&e| e >= -1e-7 * max_abs);
            if psd && g_unscaled_inf < 1e-4 {
                let (inv_h, rank) = sym_invsym_pivoted(&next.neg_h, p);
                if rank > 0 {
                    let v = mat_vec(&inv_h, &next.grad, p);
                    let q: f64 = next.grad.iter().zip(&v).map(|(a, c)| a * c).sum();
                    q.is_finite().then_some(q.abs())
                } else {
                    Some(0.0)
                }
            } else {
                None
            }
        };
        let nrtol = match nrtol_q {
            Some(q) => q < 1e-5,
            None => g_unscaled_inf < 1e-6,
        };
        let gained = next.ll > cur.ll + 1e-11 * cur.ll.abs().max(1.0);
        b = b_new;
        cur = next;
        if (ltol || tol) && (nrtol || (nrtol_q.is_some() && g_metric_inf < 1e-9)) {
            converged = true;
            break;
        }
        if ltol && tol && !gained {
            stall_iters += 1;
        } else {
            stall_iters = 0;
        }
        if !gained && g_metric_inf < 1e-4 && (!precond || nrtol_q.is_some()) {
            flat_ll_iters += 1;
        } else {
            flat_ll_iters = 0;
        }
        if halvings > 60 || stall_iters >= 3 || flat_ll_iters >= 3 {
            if (nrtol_q.is_some_and(|q| q < 1e-5) && g_metric_inf < 1e-3) || g_unscaled_inf < 1e-6 {
                converged = true;
            }
            break;
        }
    }

    // At most two well-conditioned interior polish steps; never march along a flat asymptote.
    if converged {
        for _ in 0..2 {
            let min_diag = (0..p)
                .map(|i| cur.neg_h[i * p + i])
                .fold(f64::INFINITY, f64::min);
            if min_diag <= 1e-4 {
                break;
            }
            let g_cur = if precond {
                (0..p)
                    .map(|i| cur.grad[i].abs() / cur.neg_h[i * p + i].abs().max(1.0).sqrt())
                    .fold(0.0_f64, f64::max)
            } else {
                cur.grad.iter().map(|g| g * g).sum::<f64>().sqrt()
            };
            if g_cur < 1e-10 {
                break;
            }
            let Some(step) = cholesky_solve_spd_streg(&cur.neg_h, &cur.grad, p, 1e-10, precond)
            else {
                break;
            };
            if step.iter().map(|s| s.abs()).fold(0.0_f64, f64::max) > 0.5 {
                break;
            }
            let b_new: Vec<f64> = b.iter().zip(&step).map(|(x, s)| x + s).collect();
            let next = problem.derivs(&b_new);
            if !(next.ll.is_finite() && next.ll >= cur.ll - 1e-12 * cur.ll.abs().max(1.0)) {
                break;
            }
            let dll = (next.ll - cur.ll).abs() / cur.ll.abs().max(1.0);
            if g_cur < 1e-6 && dll < 1e-12 {
                break;
            }
            b = b_new;
            cur = next;
        }
    }

    Ok(crate::estimation::ml_common::MlFit {
        b,
        derivs: cur,
        converged,
        iterations,
    })
}

/// Execute `streg [indepvars] [if] [in], distribution(dist) [time tr hr nohr noconstant offset() vce() ...]`.
pub fn exec_streg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
            exec_streg_inner(session, rest)
        })
    })
}

#[allow(clippy::too_many_lines)]
fn exec_streg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let mut dist_opt: Option<StregDist> = None;
    let mut time_opt = false;
    let mut tr_opt = false;
    let mut hr_opt = false;
    let mut nohr_opt = false;
    let mut noconstant = false;
    let mut offset_raw: Option<String> = None;
    let mut anc_raw: Option<String> = None;
    let mut anc_count = 0usize;
    let mut anc_dup_empty = false;
    let mut seen_anc2_opt = false;
    let mut saw_anc2_nonempty = false;
    let mut vce_builder = crate::estimation::VceOptionBuilder::<VceSpec, String>::default();
    let mut technique = Technique::default();
    let mut has_est_only_opt = false;
    let mut seen_nolog = false;
    let mut seen_noshow = false;
    let mut seen_noheader = false;
    let mut seen_nocoef = false;
    let mut max_iter = 300usize;
    let mut explicit_iterate = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut display = crate::estimation::result::DisplayOptions::default();

    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if abbrev(&lower, "distribution", 1) {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if dist_opt.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "option distribution() specified more than once",
                ));
            }
            dist_opt = Some(StregDist::parse(raw)?);
        } else if abbrev(&lower, "time", 2) && arg.is_none() {
            if time_opt {
                return Err(SessionError::runtime(
                    198,
                    "option time specified more than once",
                ));
            }
            time_opt = true;
        } else if abbrev(&lower, "tratio", 2) && arg.is_none() {
            if tr_opt {
                return Err(SessionError::runtime(
                    198,
                    "option tratio specified more than once",
                ));
            }
            tr_opt = true;
        } else if lower == "hr" && arg.is_none() {
            if hr_opt {
                return Err(SessionError::runtime(
                    198,
                    "option hr specified more than once",
                ));
            }
            hr_opt = true;
        } else if lower == "nohr" && arg.is_none() {
            if nohr_opt {
                return Err(SessionError::runtime(
                    198,
                    "option nohr specified more than once",
                ));
            }
            nohr_opt = true;
        } else if abbrev(&lower, "noconstant", 5) && arg.is_none() {
            if noconstant {
                return Err(SessionError::runtime(
                    198,
                    "option noconstant specified more than once",
                ));
            }
            noconstant = true;
            has_est_only_opt = true;
        } else if abbrev(&lower, "noshow", 4) && arg.is_none() {
            if seen_noshow {
                return Err(SessionError::runtime(
                    198,
                    "option noshow specified more than once",
                ));
            }
            seen_noshow = true;
            has_est_only_opt = true;
        } else if lower == "show" && arg.is_none() {
            has_est_only_opt = true;
        } else if abbrev(&lower, "noheader", 5) && arg.is_none() {
            if seen_noheader {
                return Err(SessionError::runtime(
                    198,
                    "option noheader specified more than once",
                ));
            }
            seen_noheader = true;
            display.noheader = true;
        } else if abbrev(&lower, "nocoef", 5) && arg.is_none() {
            if seen_nocoef {
                return Err(SessionError::runtime(
                    198,
                    "option nocoef specified more than once",
                ));
            }
            seen_nocoef = true;
            display.notable = true;
        } else if matches!(lower.as_str(), "vsquish" | "nolstretch") && arg.is_none() {
            // Valid display options accepted on both fit and replay.
        } else if abbrev(&lower, "offset", 3) && arg.is_some() {
            let trimmed = arg.unwrap_or("").trim();
            if trimmed.is_empty() {
                return Err(SessionError::runtime(198, "offset() requires one variable"));
            }
            if trimmed.split_whitespace().count() > 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            offset_raw = Some(trimmed.to_string());
            has_est_only_opt = true;
        } else if lower == "vce" {
            let a = arg.ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            if a.trim().is_empty() {
                continue;
            }
            let v = parse_vce(a)?;
            match v {
                VceSpec::Oim | VceSpec::Opg | VceSpec::Robust | VceSpec::Cluster(_) => {
                    vce_builder.set_vce(v)?;
                }
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        format!("vce({}) not allowed", arg.unwrap_or("")),
                    ));
                }
            }
            has_est_only_opt = true;
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
            has_est_only_opt = true;
        } else if abbrev(&lower, "cluster", 2) && arg.is_some() {
            let trimmed = arg.unwrap_or("").trim();
            if trimmed.split_whitespace().count() > 1 {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            if !trimmed.is_empty() {
                vce_builder.set_cluster(trimmed.to_string())?;
            }
            has_est_only_opt = true;
        } else if abbrev(&lower, "iterate", 4) {
            max_iter = parse_streg_iterate(arg)?;
            explicit_iterate = true;
            has_est_only_opt = true;
        } else if abbrev(&lower, "technique", 4) {
            technique.set(arg)?;
            has_est_only_opt = true;
        } else if lower == "nolog" && arg.is_none() {
            if seen_nolog {
                return Err(SessionError::runtime(
                    198,
                    "option nolog specified more than once",
                ));
            }
            seen_nolog = true;
            has_est_only_opt = true;
        } else if lower == "nolrtest" {
            return Err(SessionError::runtime(198, "option nolrtest not allowed"));
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(arg)?;
        } else if matches!(
            lower.as_str(),
            "collinear" | "nonrtolerance" | "dots" | "log"
        ) && arg.is_none()
        {
            has_est_only_opt = true;
        } else if is_ignorable_ml_option(&lower) {
            // Replay allows only display-table formatting options (`cformat`/`pformat`/`sformat`,
            // `noomitted`, `baselevels`, `allbaselevels`, `nofvlabel`, `noemptycells`, `noci`,
            // `nopvalues`, `coeflegend`, `selegend`, `nocnsreport`, `fvwrap*`); optimization
            // options (`difficult`, `trace`, `gradient`, `hessian`, `tolerance`, etc.) are fit-only.
            if matches!(
                lower.as_str(),
                "nodots"
                    | "trace"
                    | "gradient"
                    | "showstep"
                    | "hessian"
                    | "showtolerance"
                    | "difficult"
            ) || abbrev(&lower, "ltolerance", 4)
                || abbrev(&lower, "tolerance", 3)
                || abbrev(&lower, "nrtolerance", 5)
            {
                has_est_only_opt = true;
            }
        } else if abbrev(&opt.name, "ancillary", 3) {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            // Black-box Stata 19.5: at most two `ancillary()` options are ever accepted:
            // `anc() anc(z)` is allowed; `anc() anc()` is allowed on Lognormal/Loglogistic/
            // Gompertz and r(198) on Weibull/Exponential; three or more `anc()` options,
            // `anc(z) anc()`, and `anc(z) anc(g)` are always r(198).
            anc_count += 1;
            if anc_count > 2 {
                return Err(SessionError::runtime(
                    198,
                    "option ancillary() specified more than once",
                ));
            }
            if let Some(prev) = &anc_raw {
                if prev.is_empty() && raw.is_empty() {
                    anc_dup_empty = true;
                } else if !prev.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        "option ancillary() specified more than once",
                    ));
                }
            }
            anc_raw = Some(raw.to_string());
            has_est_only_opt = true;
        } else if opt.name == "anc2" {
            let raw = arg.ok_or_else(|| {
                SessionError::runtime(198, format!("option {} requires ()", opt.name))
            })?;
            if seen_anc2_opt {
                return Err(SessionError::runtime(
                    198,
                    "option anc2() specified more than once",
                ));
            }
            seen_anc2_opt = true;
            if !raw.is_empty() {
                saw_anc2_nonempty = true;
            }
            has_est_only_opt = true;
        } else if abbrev(&lower, "frailty", 2)
            || abbrev(&lower, "shared", 2)
            || abbrev(&lower, "strata", 2)
            || abbrev(&lower, "constraints", 1)
            || lower == "from"
            || abbrev(&lower, "score", 2)
        {
            return Err(SessionError::not_implemented(format!(
                "streg option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    MlTolerances::from_command(rest)?;
    if hr_opt && nohr_opt {
        return Err(SessionError::runtime(
            198,
            "options hr and nohr may not be combined",
        ));
    }

    let vce = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    let (main_no_weight, explicit_weight) = extract_weight_clause(main_raw)?;
    if explicit_weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&main_no_weight)?;

    // Replay: `streg [, hr nohr tr level() noheader nocoef]` with no varlist, no if/in, and no d().
    if varlist_raw.trim().is_empty()
        && if_expr.is_none()
        && in_range.is_none()
        && dist_opt.is_none()
    {
        if has_est_only_opt || time_opt {
            return Err(SessionError::runtime(
                198,
                "estimation option not allowed on replay",
            ));
        }
        if session.e_returns().get_macro("cmd2") == Some("streg")
            && let Some(prev_dist) = session
                .e_returns()
                .get_macro("cmd")
                .and_then(StregDist::from_e_cmd)
            && let Some(est) = session.active_estimation().cloned()
        {
            let is_aft = session.e_returns().get_macro("frm2") == Some("time");
            if !is_aft && tr_opt {
                return Err(SessionError::runtime(
                    198,
                    "option tr not allowed on PH replay",
                ));
            }
            if is_aft && nohr_opt {
                return Err(SessionError::runtime(
                    198,
                    "option nohr not allowed on AFT replay",
                ));
            }
            let has_noeform = session.e_returns().get_macro("noeform").is_some();
            display.eform = if has_noeform {
                false
            } else if is_aft {
                tr_opt
            } else {
                !nohr_opt
            };
            est.replay_display_as(session, "streg", level, display)?;
            let mut r_display = display;
            r_display.notable = false;
            store_streg_r_table(&est, prev_dist, session, level, r_display);
            if !display.notable {
                super::coefficient_table::show_stored_table(session, level, Default::default());
            }
            return Ok(());
        }
        return Err(SessionError::runtime(301, "last estimates not found"));
    }

    require_st(session)?;
    let dist = match dist_opt {
        Some(d) => d,
        None => {
            if session.e_returns().get_macro("cmd2") == Some("streg")
                && let Some(prev) = session
                    .e_returns()
                    .get_macro("cmd")
                    .and_then(StregDist::from_e_cmd)
            {
                prev
            } else {
                return Err(SessionError::runtime(198, "option distribution() required"));
            }
        }
    };

    if saw_anc2_nonempty {
        return Err(SessionError::runtime(198, "option anc2() not allowed"));
    }
    if anc_dup_empty && matches!(dist, StregDist::Weibull | StregDist::Exponential) {
        return Err(SessionError::runtime(
            198,
            "option ancillary() specified more than once",
        ));
    }
    // Black-box Stata 19.5 distribution-specific `ancillary()` grammar:
    // - Whitespace-only `anc( )`: r(198) on Weibull/Exponential, rc 0 (empty) on Lognormal/
    //   Loglogistic/Gompertz.
    // - Options after comma inside `anc(...)` (`, noconstant`, `, constant`, trailing `,`):
    //   allowed ONLY on Weibull and Lognormal (empty varlist before comma -> r(100)); r(198) on
    //   Loglogistic, Gompertz, and Exponential.
    let allow_anc_opts = matches!(dist, StregDist::Weibull | StregDist::Lognormal);
    let mut anc_noconstant = false;
    let anc_trimmed: String = if let Some(raw) = anc_raw.as_deref() {
        if raw.is_empty() {
            String::new()
        } else if raw.trim().is_empty() {
            if matches!(dist, StregDist::Weibull | StregDist::Exponential) {
                return Err(SessionError::runtime(198, "ancillary() invalid"));
            }
            String::new()
        } else if raw.contains(',') {
            if !allow_anc_opts {
                return Err(SessionError::runtime(198, "ancillary() invalid"));
            }
            let (anc_varlist_raw, anc_opts_raw) = split_options(raw.trim());
            let mut saw_const_opt = false;
            for aopt in split_option_tokens(anc_opts_raw) {
                if aopt.arg.is_none() && abbrev(&aopt.name, "noconstant", 5) {
                    if anc_noconstant || saw_const_opt {
                        return Err(SessionError::runtime(198, "option noconstant not allowed"));
                    }
                    anc_noconstant = true;
                } else if aopt.arg.is_none() && abbrev(&aopt.name, "constant", 3) {
                    if saw_const_opt || anc_noconstant {
                        return Err(SessionError::runtime(198, "option constant not allowed"));
                    }
                    saw_const_opt = true;
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {} not allowed in ancillary()", aopt.name),
                    ));
                }
            }
            let trimmed_vl = anc_varlist_raw.trim();
            if trimmed_vl.is_empty() {
                return Err(SessionError::runtime(100, "varlist required"));
            }
            trimmed_vl.to_string()
        } else {
            raw.trim().to_string()
        }
    } else {
        String::new()
    };
    let anc_trimmed = anc_trimmed.as_str();
    let has_anc_vars = !anc_trimmed.is_empty();
    if has_anc_vars && dist == StregDist::Exponential {
        return Err(SessionError::runtime(
            198,
            "option ancillary() not allowed with distribution(exponential)",
        ));
    }

    // Validate parameterization combinations against Stata 19.5 contracts.
    match dist {
        StregDist::Lognormal | StregDist::Loglogistic => {
            if nohr_opt {
                return Err(SessionError::runtime(198, "option nohr not allowed"));
            }
        }
        StregDist::Gompertz => {
            if time_opt {
                return Err(SessionError::runtime(198, "option time not allowed"));
            }
            if tr_opt {
                return Err(SessionError::runtime(198, "option tr not allowed"));
            }
        }
        StregDist::Exponential | StregDist::Weibull => {}
    }
    let metric = match dist {
        StregDist::Exponential | StregDist::Weibull => {
            if time_opt || tr_opt {
                StregMetric::Time
            } else {
                StregMetric::Hazard
            }
        }
        _ => dist.default_metric(),
    };

    if varlist_raw.trim().is_empty() && noconstant {
        return Err(SessionError::runtime(100, "varlist required"));
    }

    let st_wt: Option<WeightKind> = match session.dataset().characteristic("_dta", "st_wt") {
        Some("fweight") => Some(WeightKind::Frequency),
        Some("pweight") => Some(WeightKind::Probability),
        Some("iweight") => Some(WeightKind::Importance),
        _ => None,
    };
    let st_wv: Option<String> = session
        .dataset()
        .characteristic("_dta", "st_wv")
        .map(str::to_string)
        .filter(|s| !s.is_empty());
    let st_id = session
        .dataset()
        .characteristic("_dta", "st_id")
        .map(str::to_string);
    if st_wt == Some(WeightKind::Probability) && matches!(vce, Some(VceSpec::Opg)) {
        return Err(SessionError::runtime(
            198,
            "vce(opg) not allowed with pweights",
        ));
    }
    if st_wt == Some(WeightKind::Probability)
        && st_id.is_some()
        && matches!(vce, Some(VceSpec::Oim))
    {
        return Err(SessionError::runtime(
            111,
            "vce(oim) not allowed with pweights and id()",
        ));
    }
    let use_opg = matches!(technique.vce(vce.clone(), st_wt), Some(VceSpec::Opg));
    let cluster_var: Option<String> = match &vce {
        Some(VceSpec::Cluster(cv)) => Some(cv.clone()),
        Some(VceSpec::Robust) => st_id.clone(),
        None if st_wt == Some(WeightKind::Probability) => st_id.clone(),
        _ => None,
    };
    let mut extra_any = Vec::new();
    if let Some(cv) = &cluster_var {
        extra_any.push(cv.clone());
    }
    let mut extra_numeric = vec!["_t0".to_string(), "_d".to_string(), "_st".to_string()];
    let offset_var: Option<String> = match offset_raw.as_deref() {
        Some(raw) => Some(require_numeric_var_wildcard(session, raw)?),
        None => None,
    };
    if let Some(ov) = &offset_var {
        extra_numeric.push(ov.clone());
    }

    let mut model_input = format!("_t {}", varlist_raw.trim());
    let allowed_weights: &[WeightKind] = if let (Some(wk), Some(wv)) = (st_wt, &st_wv) {
        model_input.push_str(&format!(" [{}={wv}]", wk.stata_name()));
        &[
            WeightKind::Frequency,
            WeightKind::Probability,
            WeightKind::Importance,
        ]
    } else {
        &[]
    };
    // Restrict strictly to usable survival records (`_st == 1`), matching Stata `streg`.
    let combined_if = match if_expr {
        Some(ife) => format!("(_st == 1) & ({ife})"),
        None => "_st == 1".to_string(),
    };
    model_input.push_str(&format!(" if {combined_if}"));
    if let Some(inr) = &in_range {
        let fmt_bound = |b: crate::commands::InBound| match b {
            crate::commands::InBound::First => "f".to_string(),
            crate::commands::InBound::Last => "l".to_string(),
            crate::commands::InBound::Index(i) => i.to_string(),
        };
        model_input.push_str(&format!(
            " in {}/{}",
            fmt_bound(inr.start),
            fmt_bound(inr.end)
        ));
    }

    let mut md = build_model_data(
        session,
        &model_input,
        &ModelDataSpec {
            eq_is_depvar: true,
            include_constant: !noconstant,
            extra_numeric: &extra_numeric,
            extra_any: &extra_any,
            allowed_weights,
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    let n = md.sample.n_kept();
    let rows: Vec<usize> = (0..n).collect();
    let raw_w: Vec<f64> = match md.sample.weights() {
        Some(ws) => ws.to_vec(),
        None => vec![1.0; n],
    };
    let sum_raw_w: f64 = raw_w.iter().sum();
    let off: Vec<f64> = match &offset_var {
        Some(ov) => kept_values(session, ov, &md.sample)?,
        None => vec![0.0; n],
    };
    let t0 = kept_values(session, "_t0", &md.sample)?;
    let d: Vec<bool> = kept_values(session, "_d", &md.sample)?
        .into_iter()
        .map(|v| v != 0.0)
        .collect();
    let t = md.y.clone();
    if t.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(SessionError::runtime(459, "_t must be strictly positive"));
    }

    let kept_main = screen_collinear(&mut md.expanded, &rows, &raw_w, false);
    let k_main = md.expanded.spec.n_cols();
    let px = kept_main.len();
    let has_aux = dist.aux_stripe().is_some();
    let aux_scale = if dist == StregDist::Gompertz {
        t.iter().copied().fold(1.0_f64, f64::max).max(1.0)
    } else {
        1.0
    };

    // Expand optional `ancillary(varlist)` equation (uses the same estimation sample; missing
    // ancillary values inside `e(sample)` fail closed with `r(491)` matching Stata 19.5).
    let (anc_expanded_opt, kept_anc, pz, has_anc_const_kept, z_scale, z_orig, z_std) =
        if has_anc_vars {
            let aux_name = dist
                .aux_stripe()
                .ok_or_else(|| SessionError::runtime(198, "option ancillary() not allowed"))?;
            let anc_tilde_pre: String = anc_trimmed
                .split_whitespace()
                .map(|tok| {
                    if tok.contains('~') && !tok.contains(['.', '#', '(', ')', '-']) {
                        require_numeric_var_wildcard(session, tok)
                    } else {
                        Ok(tok.to_string())
                    }
                })
                .collect::<Result<Vec<_>, _>>()?
                .join(" ");
            let anc_exp_str = expand_plain_wildcards(session.dataset(), &anc_tilde_pre)?;
            let parsed_anc = parse_factor_varlist(&anc_exp_str)?;
            let anc_ref_vars = parsed_anc.referenced_variables();
            for v in &anc_ref_vars {
                if v.contains('.') || crate::dataset::ts_ops::parse_ts_varname(v).is_some() {
                    return Err(SessionError::runtime(
                        101,
                        "time-series operators not allowed",
                    ));
                }
                let resolved = require_numeric_var_wildcard(session, v)?;
                for &row in &md.sample.kept_rows()[..n] {
                    if num_at(session, &resolved, row).is_none() {
                        return Err(SessionError::runtime(491, "could not find feasible values"));
                    }
                }
            }
            let mut anc_expanded = expand_design_matrix(
                session.dataset(),
                &md.sample,
                &parsed_anc,
                aux_name,
                !anc_noconstant,
            )?;
            let kept_a = screen_collinear(&mut anc_expanded, &rows, &raw_w, false);
            let pz_a = kept_a.len();
            let has_ac = !anc_noconstant
                && kept_a.last().copied().is_some_and(|c| {
                    anc_expanded
                        .spec
                        .columns
                        .get(c)
                        .is_some_and(|col| col.stripe.1 == "_cons")
                });
            let z_orig = gather_x(&anc_expanded, &rows, &kept_a);
            let (zs, zstd) =
                crate::estimation::heavy_math::DesignScale::fit(&z_orig, &raw_w, n, pz_a, has_ac);
            (Some(anc_expanded), kept_a, pz_a, has_ac, zs, z_orig, zstd)
        } else if has_aux {
            let z_orig = vec![1.0; n];
            let (zs, zstd) =
                crate::estimation::heavy_math::DesignScale::fit(&z_orig, &raw_w, n, 1, true);
            (None, vec![0usize], 1usize, true, zs, z_orig, zstd)
        } else {
            let (zs, zstd) =
                crate::estimation::heavy_math::DesignScale::fit(&[], &raw_w, n, 0, false);
            (None, Vec::new(), 0usize, false, zs, Vec::new(), zstd)
        };
    let p_act = px + pz;

    let has_const_kept = !noconstant
        && kept_main.last().copied().is_some_and(|c| {
            md.expanded
                .spec
                .columns
                .get(c)
                .is_some_and(|col| col.stripe.1 == "_cons")
        });
    let x_orig = gather_x(&md.expanded, &rows, &kept_main);
    let (x_scale, x_std) =
        crate::estimation::heavy_math::DesignScale::fit(&x_orig, &raw_w, n, px, has_const_kept);

    let n_fail: f64 = (0..n).filter(|&i| d[i]).map(|i| raw_w[i]).sum();
    if n_fail == 0.0 {
        match dist {
            StregDist::Exponential | StregDist::Weibull => {
                return Err(SessionError::runtime(498, "no failures"));
            }
            StregDist::Lognormal => {
                return Err(SessionError::runtime(430, "convergence not achieved"));
            }
            StregDist::Gompertz => {
                return Err(SessionError::runtime(7, "no failures"));
            }
            StregDist::Loglogistic => {}
        }
    }

    // Black-box Stata 19.5: under pweights, lognormal / loglogistic / gompertz — and Weibull AFT
    // with non-empty `ancillary()` — report `e(ll)` and `e(ll_0)` with the `sum(w_i * d_i * ln(t_i))`
    // Jacobian term weighted by normalized weights `(N / sum_w) * w_i` rather than raw `w_i`,
    // shifting both `ll` and `ll_0` by a parameter-free constant `-Sw * (1 - N / sum_w)`.
    let ll_pw_adj: f64 = if st_wt == Some(WeightKind::Probability)
        && (matches!(
            dist,
            StregDist::Lognormal | StregDist::Loglogistic | StregDist::Gompertz
        ) || (dist == StregDist::Weibull && metric == StregMetric::Time && has_anc_vars))
        && sum_raw_w > 0.0
    {
        let sw: f64 = (0..n).filter(|&i| d[i]).map(|i| raw_w[i] * t[i].ln()).sum();
        -sw * (1.0 - (n as f64) / sum_raw_w)
    } else {
        0.0
    };

    let cancel = session.cancel_token().clone();
    session.clear_estimation();

    // Compute survival log-time and AFT-residual dispersion to separate ordinary survival times
    // from extreme tightly-clustered times (`sd(ln t - off) < 1e-4`) where `-H` has `1/sigma^2`
    // scale mismatch (`>= 1e8`). Never trigger on `noconstant`, `Gompertz`, or `Exponential`.
    let (mean_lnt, sd_lnt, sd_res) = {
        let sw = sum_raw_w.max(1e-30);
        let ml: f64 = (0..n).map(|i| raw_w[i] * t[i].ln()).sum::<f64>() / sw;
        let vl: f64 = (0..n)
            .map(|i| {
                let diff = t[i].ln() - ml;
                raw_w[i] * diff * diff
            })
            .sum::<f64>()
            / sw;
        let mr: f64 = if metric == StregMetric::Time {
            (0..n).map(|i| raw_w[i] * (t[i].ln() - off[i])).sum::<f64>() / sw
        } else {
            ml
        };
        let vr: f64 = if metric == StregMetric::Time {
            (0..n)
                .map(|i| {
                    let diff = (t[i].ln() - off[i]) - mr;
                    raw_w[i] * diff * diff
                })
                .sum::<f64>()
                / sw
        } else {
            vl
        };
        (ml, vl.sqrt(), vr.sqrt())
    };
    let tight_weibull_shift = has_const_kept
        && mean_lnt.abs() > 1e-6
        && ((sd_lnt > 0.0 && sd_lnt < 0.05) || mean_lnt.abs() > 12.0);
    // Extreme tightly-clustered time dispersion (`sd_res < 1e-4`, e.g. `t = 3 + eps * 1e-4..1e-9`
    // or `%tc` millisecond clocks): requires moment-based tight starting values and Jacobi diagonal
    // preconditioning in `maximize_streg_nr`. Kept strictly off on ordinary/shifted calendar times
    // (`sd_res >= 1e-4`), `noconstant`, `Gompertz`, and `Exponential` so separated `anc()` fits
    // never over-march `lnsigma`/`ln_p` past the R4 unpreconditioned stopping boundary.
    let precond_tight = has_const_kept
        && ((matches!(
            dist,
            StregDist::Weibull | StregDist::Lognormal | StregDist::Loglogistic
        ) && ((sd_res > 0.0 && sd_res < 1e-4) || (mean_lnt.abs() > 12.0 && sd_res < 0.05))
            && (has_anc_const_kept || metric == StregMetric::Time))
            || (has_anc_const_kept
                && dist == StregDist::Weibull
                && metric == StregMetric::Hazard
                && tight_weibull_shift));
    // For plain Weibull PH on tightly clustered/extreme-scale times, `(beta_cons, ln_p)` are
    // collinear to `1 - O((sd_lnt / mean_lnt)^2)` (~`1 - 1e-14`) because `eta + p * ln(t)` has
    // `p ~ 1/sd_lnt`. Centering via `t_ref = mean(t)` (`ln(t / t_ref) = ln_1p((t - t_ref) / t_ref)`)
    // is an exact reparameterization (`beta_cons_c = beta_cons + p * ln(t_ref)`) with identical
    // log-likelihood, full 53-bit relative precision, and an `O(1)` Hessian.
    let mean_t_pos: f64 = {
        let sw = sum_raw_w.max(1e-30);
        let mt: f64 = (0..n).map(|i| raw_w[i] * t[i]).sum::<f64>() / sw;
        if mt.is_finite() && mt > 0.0 && mt.ln().is_finite() {
            mt
        } else {
            0.0
        }
    };
    let (weibull_ph_t_ref, weibull_ph_shift): (f64, f64) = if dist == StregDist::Weibull
        && metric == StregMetric::Hazard
        && !has_anc_vars
        && tight_weibull_shift
        && mean_t_pos > 0.0
    {
        (mean_t_pos, mean_t_pos.ln())
    } else {
        (0.0, 0.0)
    };

    // Fit intercept-only null model (including all `ancillary()` covariates, matching Stata 19.5)
    // for `e(ll_0)` and warm starting values. Omit `e(ll_0)` when `noconstant` or `anc(, noconstant)`.
    let mut null_base = streg_null_start(
        dist,
        metric,
        &t0,
        &t,
        &d,
        &raw_w,
        &off,
        has_const_kept,
        has_anc_const_kept,
    );
    if weibull_ph_shift != 0.0 && null_base.len() >= 2 {
        null_base[0] += null_base[1].exp() * weibull_ph_shift;
    }
    if dist == StregDist::Gompertz && null_base.len() >= 2 {
        null_base[1] *= aux_scale;
    }
    let use_streg_nr = has_anc_vars || precond_tight || weibull_ph_t_ref > 0.0;
    if !explicit_iterate
        && dist == StregDist::Weibull
        && metric == StregMetric::Hazard
        && tight_weibull_shift
        && has_anc_vars
    {
        // Uncentered shifted calendar-time Weibull PH with `anc()` traverses a steep curved
        // `(beta_cons, ln_p)` ridge (`p ~ 200..400`, `beta_cons ~ -2500`) that can require ~380
        // damped NR iterations even when Stata converges in ~260.
        max_iter = 600;
    }
    // Black-box Stata 19.5 initialization when `ancillary()` covariates are present:
    // - Null model (`streg, anc(...)`): Lognormal/Loglogistic starts at `[0; 1+pz]` on ordinary
    //   time scales (matching Stata `L1`/`L2`/`V1`/`V2`/`A1` trajectories) and at `null_base` on
    //   extreme tight times; Weibull at 2-param constant-only MLE (using exact `t_ref` centering
    //   on shifted PH times); Gompertz at `null_base`.
    // - Full model fallback / `iterate(0)`: `(const_c, const_a)` with all slopes `0`.
    let (const_c, const_a) = if has_anc_vars && has_aux && has_const_kept {
        match dist {
            StregDist::Weibull => {
                let c2p_t_ref =
                    if metric == StregMetric::Hazard && tight_weibull_shift && mean_t_pos > 0.0 {
                        mean_t_pos
                    } else {
                        0.0
                    };
                let c2p_shift = if c2p_t_ref > 0.0 { c2p_t_ref.ln() } else { 0.0 };
                let const_2p = StregProblem {
                    dist,
                    metric,
                    x: vec![1.0; n],
                    px: 1,
                    z: vec![1.0; n],
                    pz: 1,
                    aux_scale,
                    t_ref: c2p_t_ref,
                    t0: t0.clone(),
                    t: t.clone(),
                    d: d.clone(),
                    w: raw_w.clone(),
                    off: off.clone(),
                    threads: session.processors(),
                    fixed: OnceLock::new(),
                };
                let mut init_2p = vec![null_base[0], null_base.get(1).copied().unwrap_or(0.0)];
                if c2p_shift != 0.0 {
                    init_2p[0] += init_2p[1].exp() * c2p_shift;
                }
                if !const_2p.loglik(&init_2p).is_finite() {
                    init_2p = vec![0.0, 0.0];
                }
                match maximize_streg_nr(
                    &const_2p,
                    init_2p,
                    200,
                    precond_tight || c2p_t_ref > 0.0,
                    &cancel,
                ) {
                    Ok(f2) if f2.derivs.ll.is_finite() && f2.b.len() == 2 => {
                        let b0_unshifted = f2.b[0] - f2.b[1].exp() * c2p_shift;
                        // For Weibull PH without a free `ln_p` constant (`anc(..., noconstant)`),
                        // pairing a steep shifted-time intercept (`b0_unshifted << 0`, e.g. `-2600`)
                        // with `ln_p = 0` (`p = 1`) underflows `exp(eta)` to 0; fall back to the
                        // finite `p = 1` rate intercept (`null_base[0]`).
                        if !has_anc_const_kept
                            && metric == StregMetric::Hazard
                            && b0_unshifted < -50.0
                        {
                            (null_base[0], 0.0)
                        } else {
                            (b0_unshifted, f2.b[1])
                        }
                    }
                    _ => (null_base[0], null_base.get(1).copied().unwrap_or(0.0)),
                }
            }
            StregDist::Lognormal | StregDist::Loglogistic if !precond_tight => (1.0, 0.0),
            _ => (null_base[0], null_base.get(1).copied().unwrap_or(0.0)),
        }
    } else {
        (null_base[0], null_base.get(1).copied().unwrap_or(0.0))
    };
    let mut null_anc_init = vec![0.0; pz];
    if pz > 0 && has_anc_const_kept {
        null_anc_init[pz - 1] = const_a;
    }
    let has_null_model = !noconstant && !anc_noconstant;
    let (ll_0_opt, null_converged, null_cons_est, null_anc_est) = if has_null_model {
        let null_prob = StregProblem {
            dist,
            metric,
            x: vec![1.0; n],
            px: 1,
            z: z_std.clone(),
            pz,
            aux_scale,
            t_ref: weibull_ph_t_ref,
            t0: t0.clone(),
            t: t.clone(),
            d: d.clone(),
            w: raw_w.clone(),
            off: off.clone(),
            threads: session.processors(),
            fixed: OnceLock::new(),
        };
        let mut null_start = Vec::with_capacity(1 + pz);
        if has_anc_vars
            && !precond_tight
            && matches!(dist, StregDist::Lognormal | StregDist::Loglogistic)
        {
            let zeros = vec![0.0; 1 + pz];
            if null_prob.loglik(&zeros).is_finite() {
                null_start = zeros;
            }
        }
        if null_start.is_empty() {
            null_start.push(const_c);
            null_start.extend_from_slice(&null_anc_init);
            let ll_s = null_prob.loglik(&null_start);
            if !ll_s.is_finite() || ll_s < -1e10 {
                null_start[0] = null_base[0];
                if pz > 0 && has_anc_const_kept {
                    null_start[pz] = null_base.get(1).copied().unwrap_or(0.0);
                }
                let ll_s2 = null_prob.loglik(&null_start);
                if !ll_s2.is_finite() || ll_s2 < -1e10 {
                    null_start = vec![0.0; 1 + pz];
                }
            }
        }
        let null_fit = if use_streg_nr {
            maximize_streg_nr(&null_prob, null_start, max_iter, precond_tight, &cancel)?
        } else {
            crate::estimation::heavy_math::maximize_damped(
                &null_prob, null_start, max_iter, &cancel,
            )?
        };
        let c0 = null_fit.b[0];
        let a_vec = null_fit.b[1..1 + pz].to_vec();
        let ll0 = if explicit_iterate && has_anc_vars && !null_fit.converged {
            None
        } else {
            Some(null_fit.derivs.ll + ll_pw_adj)
        };
        (ll0, null_fit.converged, c0, a_vec)
    } else {
        (None, false, const_c, null_anc_init)
    };

    // Start `full_fit` from the constant-only null model (matching Stata's `streg` warm start),
    // or from `(const_c, const_a)` when `noconstant`/`anc(, noconstant)`, `iterate(0)`, or
    // non-converged null model.
    let prob_std = StregProblem {
        dist,
        metric,
        x: x_std,
        px,
        z: z_std,
        pz,
        aux_scale,
        t_ref: weibull_ph_t_ref,
        t0: t0.clone(),
        t: t.clone(),
        d: d.clone(),
        w: raw_w.clone(),
        off: off.clone(),
        threads: session.processors(),
        fixed: OnceLock::new(),
    };
    let make_const_start = || {
        let mut v = vec![0.0; p_act];
        if has_const_kept && px > 0 {
            v[px - 1] = const_c;
        }
        if has_anc_const_kept && pz > 0 {
            v[px + pz - 1] = const_a;
        }
        let ll_v = prob_std.loglik(&v);
        if !ll_v.is_finite() || ll_v < -1e10 {
            v.fill(0.0);
            if has_const_kept && px > 0 {
                v[px - 1] = null_base[0];
            }
            if has_anc_const_kept && pz > 0 {
                v[px + pz - 1] = null_base.get(1).copied().unwrap_or(0.0);
            }
            let ll_v2 = prob_std.loglik(&v);
            if !ll_v2.is_finite() || ll_v2 < -1e10 {
                v.fill(0.0);
            }
        }
        v
    };
    let b0_primary = if has_anc_vars
        && (max_iter == 0 || !has_null_model || (!explicit_iterate && !null_converged))
    {
        make_const_start()
    } else {
        let mut v = vec![0.0; p_act];
        if has_const_kept && px > 0 {
            v[px - 1] = null_cons_est;
        }
        for (m, &val) in null_anc_est.iter().enumerate() {
            v[px + m] = val;
        }
        let ll_v = prob_std.loglik(&v);
        if !ll_v.is_finite() || ll_v < -1e10 {
            make_const_start()
        } else {
            v
        }
    };
    let mut fit = if use_streg_nr {
        maximize_streg_nr(&prob_std, b0_primary, max_iter, precond_tight, &cancel)?
    } else {
        crate::estimation::heavy_math::maximize_damped(&prob_std, b0_primary, max_iter, &cancel)?
    };
    if !explicit_iterate {
        let below_null = ll_0_opt.is_some_and(|ll0| fit.derivs.ll + ll_pw_adj < ll0 - 1e-5);
        // If `null_fit` drove an ancillary slope onto a separated boundary (e.g. `anc(zc0)` with
        // `zc0` also in the main equation), also evaluate the clean constant-only start and keep
        // the strictly better converged fit (never replacing an interior `null_fit` basin).
        let anc_at_boundary = |anc_std: &[f64]| -> bool {
            pz > 0
                && z_scale
                    .beta_to_orig(anc_std)
                    .iter()
                    .take(if has_anc_const_kept { pz - 1 } else { pz })
                    .any(|&v| (v / aux_scale).abs() > 8.0)
        };
        let null_anc_at_boundary = has_anc_vars && null_converged && anc_at_boundary(&null_anc_est);
        let fit_anc_at_boundary =
            has_anc_vars && fit.b.len() == p_act && anc_at_boundary(&fit.b[px..px + pz]);
        if !fit.converged || below_null || null_anc_at_boundary || fit_anc_at_boundary {
            let b0_alt = if has_anc_vars {
                make_const_start()
            } else {
                let mut v = vec![0.0; p_act];
                if has_const_kept && px > 0 {
                    v[px - 1] = null_base[0];
                }
                if has_anc_const_kept && pz > 0 {
                    v[px + pz - 1] = null_base.get(1).copied().unwrap_or(0.0);
                }
                if !prob_std.loglik(&v).is_finite() {
                    v.fill(0.0);
                }
                v
            };
            let alt_res = if use_streg_nr {
                maximize_streg_nr(&prob_std, b0_alt, max_iter, precond_tight, &cancel)
            } else {
                crate::estimation::heavy_math::maximize_damped(&prob_std, b0_alt, max_iter, &cancel)
            };
            if let Ok(alt) = alt_res
                && alt.derivs.ll.is_finite()
                && ((alt.converged && !fit.converged)
                    || (alt.converged == fit.converged
                        && (!fit.derivs.ll.is_finite() || alt.derivs.ll > fit.derivs.ll + 1e-5)))
            {
                fit = alt;
            }
        }
    }
    let b_std = fit.b.clone();
    let ll = fit.derivs.ll + ll_pw_adj;

    // Unscale both X and ancillary Z coordinates (`DesignScale`) and Gompertz `aux_scale`.
    let mut b_act = x_scale.beta_to_orig(&b_std[..px]);
    if pz > 0 {
        let mut b_z = z_scale.beta_to_orig(&b_std[px..px + pz]);
        if aux_scale != 1.0 {
            for v in &mut b_z {
                *v /= aux_scale;
            }
        }
        b_act.extend(b_z);
    }

    // Evaluate OIM Hessian and observation scores in original (uncentered) coordinates so
    // `sym_invsym_pivoted` matches Stata's `invsym()` without `DesignScale` mean-centering
    // polluting the diagonal of sparse `0/1` indicators on separated/failure-free groups.
    let prob_orig = StregProblem {
        dist,
        metric,
        x: x_orig,
        px,
        z: z_orig,
        pz,
        aux_scale: 1.0,
        t_ref: weibull_ph_t_ref,
        t0: t0.clone(),
        t: t.clone(),
        d: d.clone(),
        w: raw_w.clone(),
        off: off.clone(),
        threads: session.processors(),
        fixed: OnceLock::new(),
    };
    let info_orig = prob_orig.oim_neg_h(&b_act);
    let (v_oim_act, oim_rank) = sym_invsym_pivoted(&info_orig, p_act);

    let robust = matches!(vce, Some(VceSpec::Robust | VceSpec::Cluster(_)))
        || (vce.is_none() && st_wt == Some(WeightKind::Probability));
    let n_eff = if st_wt == Some(WeightKind::Frequency) {
        sum_raw_w
    } else {
        n as f64
    };
    let mut n_clust: Option<usize> = None;
    let (mut v_act, opg_rank) = if robust {
        let scores = prob_orig.obs_scores(&b_act);
        let vs = match &cluster_var {
            Some(cv) => {
                let (ids, g) = exact_groups(session, cv, &md.sample.kept_rows()[..n])?;
                n_clust = Some(g);
                crate::estimation::ml_common::sandwich(
                    &v_oim_act,
                    p_act,
                    &scores,
                    &raw_w,
                    st_wt,
                    Some((&ids, g)),
                    n_eff,
                )
            }
            None => crate::estimation::ml_common::sandwich(
                &v_oim_act, p_act, &scores, &raw_w, st_wt, None, n_eff,
            ),
        };
        (vs, oim_rank)
    } else if use_opg {
        let scores = prob_orig.obs_scores(&b_act);
        let mut b_opg = vec![0.0; p_act * p_act];
        for i in 0..n {
            let w_mult = match st_wt {
                Some(WeightKind::Importance) => raw_w[i] * raw_w[i],
                _ => raw_w[i],
            };
            let row_s = &scores[i * p_act..(i + 1) * p_act];
            for r in 0..p_act {
                let wr = w_mult * row_s[r];
                for c in r..p_act {
                    b_opg[r * p_act + c] += wr * row_s[c];
                }
            }
        }
        for r in 0..p_act {
            for c in (r + 1)..p_act {
                b_opg[c * p_act + r] = b_opg[r * p_act + c];
            }
        }
        sym_invsym_pivoted(&b_opg, p_act)
    } else {
        (v_oim_act.clone(), oim_rank)
    };
    let mut v_act_pre_shift_rank: Option<usize> = None;
    if weibull_ph_shift != 0.0 {
        let const_idx = px - 1;
        let theta_idx = px;
        let shift = b_act[theta_idx].exp() * weibull_ph_shift;
        let (_, r_pre) = sym_invsym_pivoted(&v_act, p_act);
        v_act_pre_shift_rank = Some(r_pre);
        b_act[const_idx] -= shift;
        for c in 0..p_act {
            v_act[const_idx * p_act + c] -= shift * v_act[theta_idx * p_act + c];
        }
        for r in 0..p_act {
            v_act[r * p_act + const_idx] -= shift * v_act[r * p_act + theta_idx];
        }
        for r in 0..p_act {
            for c in (r + 1)..p_act {
                let avg = 0.5 * (v_act[r * p_act + c] + v_act[c * p_act + r]);
                v_act[r * p_act + c] = avg;
                v_act[c * p_act + r] = avg;
            }
        }
    }

    let mut design = md.expanded.spec;
    let mut act_cols = kept_main.clone();
    if let Some(anc_exp) = anc_expanded_opt {
        design.columns.extend(anc_exp.spec.columns);
        act_cols.extend(kept_anc.iter().map(|&c| k_main + c));
    } else if let Some(aux_name) = dist.aux_stripe() {
        design
            .columns
            .push(crate::estimation::heavy_math::aux_column_spec(
                "/", aux_name,
            ));
        act_cols.push(k_main);
    }
    let k_total = design.n_cols();
    let (b_full, v_full) = embed(&b_act, &v_act, &act_cols, k_total);
    let stripes = design.stripes();

    // Model test over active non-constant main covariates (all active main covariates if noconstant).
    let tested_act: Vec<usize> = (0..px)
        .filter(|&j| {
            if noconstant {
                true
            } else {
                design.columns[kept_main[j]].stripe.1 != "_cons"
            }
        })
        .collect();
    let is_const_only_wald = tested_act.is_empty()
        && !noconstant
        && (has_anc_vars
            || matches!(
                dist,
                StregDist::Lognormal | StregDist::Loglogistic | StregDist::Gompertz
            ));
    let n_nuisance = usize::from(has_const_kept) + pz;
    let (chi2_opt, df_m, v_rank, chi2type, post_ll_0) = if is_const_only_wald {
        let rank_all = v_act_pre_shift_rank.unwrap_or_else(|| sym_invsym_pivoted(&v_act, p_act).1);
        let r_eff = match n_clust {
            Some(g) => rank_all.min(g.saturating_sub(1)),
            None => {
                if use_opg {
                    opg_rank
                } else {
                    oim_rank
                }
            }
        };
        (None, 0.0, r_eff, "Wald", None)
    } else if !robust && let Some(ll_0) = ll_0_opt {
        let c = (2.0 * (ll - ll_0)).max(0.0);
        let full_rank = if use_opg { opg_rank } else { oim_rank };
        (
            Some(c),
            tested_act.len() as f64,
            full_rank,
            "LR",
            Some(ll_0),
        )
    } else {
        let rank_all = v_act_pre_shift_rank.unwrap_or_else(|| sym_invsym_pivoted(&v_act, p_act).1);
        let rank_eff = match n_clust {
            Some(g) => rank_all.min(g.saturating_sub(1)),
            None => rank_all,
        };
        if n_clust.is_some() && rank_eff < p_act {
            let df = rank_eff.saturating_sub(n_nuisance).min(tested_act.len()) as f64;
            (None, df, rank_eff, "Wald", ll_0_opt)
        } else {
            let (c, r_wald) = wald_invsym(&b_act, &v_act, p_act, &tested_act);
            (
                Some(c),
                r_wald as f64,
                rank_eff.max(r_wald),
                "Wald",
                ll_0_opt,
            )
        }
    };
    let p_val = match chi2_opt {
        Some(c) if df_m > 0.0 && c.is_finite() => crate::estimation::ml_common::chi2_tail(df_m, c),
        _ => f64::NAN,
    };

    let risk: f64 = (0..n).map(|i| raw_w[i] * (t[i] - t0[i])).sum();
    let n_sub = match &st_id {
        Some(idv) => {
            let (ids, g) = exact_groups(session, idv, &md.sample.kept_rows()[..n])?;
            if st_wt.is_some() {
                let mut seen = vec![false; g];
                let mut total = 0.0;
                for (i, &gid) in ids.iter().enumerate() {
                    if !seen[gid] {
                        seen[gid] = true;
                        total += raw_w[i];
                    }
                }
                total
            } else {
                g as f64
            }
        }
        None => {
            if st_wt.is_some() {
                sum_raw_w
            } else {
                n as f64
            }
        }
    };

    let mut scalars = BTreeMap::new();
    put(&mut scalars, "N", n_eff);
    put(&mut scalars, "N_sub", n_sub);
    put(&mut scalars, "N_fail", n_fail);
    put(&mut scalars, "risk", risk);
    put(&mut scalars, "ll", ll);
    if let Some(ll_0) = post_ll_0 {
        put(&mut scalars, "ll_0", ll_0);
    }
    if let Some(c) = chi2_opt {
        put(&mut scalars, "chi2", c);
    }
    put(&mut scalars, "df_m", df_m);
    if p_val.is_finite() {
        put(&mut scalars, "p", p_val);
    }
    put(&mut scalars, "rank", v_rank as f64);
    put(&mut scalars, "k", k_total as f64);
    put(&mut scalars, "k_eq", if has_aux { 2.0 } else { 1.0 });
    put(&mut scalars, "k_eq_model", 1.0);
    put(&mut scalars, "k_dv", 1.0);
    if has_aux && !has_anc_vars {
        put(&mut scalars, "k_aux", 1.0);
    }
    put(
        &mut scalars,
        "noconstant",
        if noconstant { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "ic", fit.iterations as f64);
    put(
        &mut scalars,
        "converged",
        if fit.converged { 1.0 } else { 0.0 },
    );
    put(&mut scalars, "rc", if fit.converged { 0.0 } else { 430.0 });
    if let Some(g) = n_clust {
        put(&mut scalars, "N_clust", g as f64);
    }
    if has_aux && !has_anc_vars {
        let th = b_act[px];
        match dist {
            StregDist::Weibull => put(&mut scalars, "aux_p", th.exp()),
            StregDist::Lognormal => put(&mut scalars, "sigma", th.exp()),
            StregDist::Loglogistic => put(&mut scalars, "gamma", th.exp()),
            StregDist::Gompertz => put(&mut scalars, "gamma", th),
            StregDist::Exponential => {}
        }
    }

    let frm2 = match metric {
        StregMetric::Hazard => "hazard",
        StregMetric::Time => "time",
    };
    let mut macros = BTreeMap::new();
    put_macros(
        &mut macros,
        &[
            ("cmd", dist.e_cmd()),
            ("cmd2", "streg"),
            ("frm2", frm2),
            ("title", dist.title(metric)),
            ("depvar", "_t"),
            ("t0", "_t0"),
            ("dead", "_d"),
            ("predict", "streg_p"),
            ("estat_cmd", "streg_estat"),
            ("stcurve", "stcurve"),
            ("chi2type", chi2type),
            ("opt", "moptimize"),
            (
                "crittype",
                if robust {
                    "log pseudolikelihood"
                } else {
                    "log likelihood"
                },
            ),
            ("properties", "b V"),
        ],
    );
    match &vce {
        Some(VceSpec::Cluster(cv)) => {
            put_macros(&mut macros, &[("vce", "cluster"), ("vcetype", "Robust")]);
            macros.insert("clustvar".into(), cv.clone());
        }
        Some(VceSpec::Robust) => {
            if let Some(cv) = &cluster_var {
                put_macros(&mut macros, &[("vce", "cluster"), ("vcetype", "Robust")]);
                macros.insert("clustvar".into(), cv.clone());
            } else {
                put_macros(&mut macros, &[("vce", "robust"), ("vcetype", "Robust")]);
            }
        }
        Some(VceSpec::Oim) => {
            macros.insert("vce".into(), "oim".into());
        }
        Some(VceSpec::Opg) => {
            put_macros(&mut macros, &[("vce", "opg"), ("vcetype", "OPG")]);
        }
        _ => {
            if st_wt == Some(WeightKind::Probability) {
                if let Some(cv) = &cluster_var {
                    put_macros(&mut macros, &[("vce", "cluster"), ("vcetype", "Robust")]);
                    macros.insert("clustvar".into(), cv.clone());
                } else {
                    put_macros(&mut macros, &[("vce", "robust"), ("vcetype", "Robust")]);
                }
            } else if use_opg {
                put_macros(&mut macros, &[("vce", "opg"), ("vcetype", "OPG")]);
            } else {
                macros.insert("vce".into(), "oim".into());
            }
        }
    }
    if let (Some(wt), Some(wv)) = (&st_wt, &st_wv) {
        macros.insert("wtype".into(), wt.stata_name().to_string());
        macros.insert("wexp".into(), format!("= {wv}"));
    }
    if let Some(ov) = &offset_var {
        macros.insert("offset1".into(), ov.clone());
    }
    if has_anc_vars {
        macros.insert("noeform".into(), "noeform".into());
    }
    macros.insert("cmdline".into(), format!("streg {}", rest.trim()));

    let mut extra = BTreeMap::new();
    if robust {
        let (_, vmb) = embed(&b_act, &v_oim_act, &act_cols, k_total);
        extra.insert(
            "V_modelbased".to_string(),
            StataMatrix::new(
                k_total,
                k_total,
                stripes.clone(),
                stripes.clone(),
                vmb.iter()
                    .map(|&x| crate::session::MatrixCell::Finite(x))
                    .collect(),
            ),
        );
    }

    display.eform = if has_anc_vars {
        false
    } else {
        match metric {
            StregMetric::Hazard => !nohr_opt,
            StregMetric::Time => tr_opt,
        }
    };

    let result = EstimationResult {
        cmd: "streg".to_string(),
        depvar: "_t".to_string(),
        title: dist.title(metric).to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: extra,
        esample: md.sample.kept_mask(),
        design,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    result.publish_with_display(session, level, display)?;
    post_streg_r_table(&result, dist, session, level, display);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// predict after streg
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StregPredStat {
    MedianTime,
    MeanTime,
    MedianLnTime,
    MeanLnTime,
    Xb,
    Stdp,
    Hr,
    Hazard,
    Surv,
    CSurv,
    CSnell,
    Mgale,
    Deviance,
    Scores,
}

fn streg_deviance_from_mgale(mg: f64, failed: bool) -> Option<f64> {
    let inner = if failed {
        let one_minus = 1.0 - mg;
        if one_minus <= 0.0 {
            return None;
        }
        -2.0 * (mg + one_minus.ln())
    } else {
        -2.0 * mg
    };
    if inner >= 0.0 && inner.is_finite() {
        let sgn = if mg > 0.0 {
            1.0
        } else if mg < 0.0 {
            -1.0
        } else {
            0.0
        };
        Some(sgn * inner.sqrt())
    } else {
        None
    }
}

/// Evaluate cumulative hazard `H(t)` and hazard `h(t)` for a single `(t, eta, theta)`.
fn streg_cumhaz_and_haz(
    dist: StregDist,
    metric: StregMetric,
    t: f64,
    eta: f64,
    theta: f64,
) -> Option<(f64, f64)> {
    if t < 0.0 || !eta.is_finite() || !theta.is_finite() {
        return None;
    }
    if t == 0.0 {
        let h0 = match (dist, metric) {
            (StregDist::Exponential, StregMetric::Hazard) => eta.exp(),
            (StregDist::Exponential, StregMetric::Time) => (-eta).exp(),
            (StregDist::Gompertz, _) => eta.exp(),
            _ => 0.0,
        };
        return h0.is_finite().then_some((0.0, h0));
    }
    match (dist, metric) {
        (StregDist::Exponential, StregMetric::Hazard) => {
            let lam = eta.exp();
            let ch = lam * t;
            (ch.is_finite() && lam.is_finite()).then_some((ch, lam))
        }
        (StregDist::Exponential, StregMetric::Time) => {
            let lam = (-eta).exp();
            let ch = lam * t;
            (ch.is_finite() && lam.is_finite()).then_some((ch, lam))
        }
        (StregDist::Weibull, StregMetric::Hazard) => {
            let p = theta.exp();
            let ch = (eta + p * t.ln()).exp();
            let h = p * ch / t;
            (ch.is_finite() && h.is_finite()).then_some((ch, h))
        }
        (StregDist::Weibull, StregMetric::Time) => {
            let p = theta.exp();
            let ch = (p * (t.ln() - eta)).exp();
            let h = p * ch / t;
            (ch.is_finite() && h.is_finite()).then_some((ch, h))
        }
        (StregDist::Lognormal, _) => {
            let sig = theta.exp();
            let z = (t.ln() - eta) / sig;
            let ch = -crate::estimation::heavy_math::ln_norm_cdf(-z);
            let h = crate::estimation::heavy_math::inv_mills(-z) / (sig * t);
            (ch.is_finite() && h.is_finite()).then_some((ch, h))
        }
        (StregDist::Loglogistic, _) => {
            let gam = theta.exp();
            let u = (t.ln() - eta) / gam;
            let ch = softplus(u);
            let h = invlogit_f64(u) / (gam * t);
            (ch.is_finite() && h.is_finite()).then_some((ch, h))
        }
        (StregDist::Gompertz, _) => {
            let (j0, _, _) = gompertz_j(t, theta)?;
            let ch = eta.exp() * j0;
            let h = (eta + theta * t).exp();
            (ch.is_finite() && h.is_finite()).then_some((ch, h))
        }
    }
}

/// `predict [type] newvar [if] [in] [, median|mean time|lntime xb stdp hazard surv csurv csnell mgale partial oos nooffset]`
/// after `streg`.
#[allow(clippy::too_many_lines)]
pub(crate) fn predict_streg(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let dist = est
        .macros
        .get("cmd")
        .and_then(|c| StregDist::from_e_cmd(c))
        .ok_or_else(|| SessionError::runtime(301, "last streg estimates not found"))?;
    require_st(session)?;
    let metric = match est.macros.get("frm2").map(String::as_str) {
        Some("time") => StregMetric::Time,
        _ => StregMetric::Hazard,
    };

    let (main_raw, opts_raw) = split_options(rest);
    let mut want_median = false;
    let mut want_mean = false;
    let mut want_time = false;
    let mut want_lntime = false;
    let mut direct_stat: Option<StregPredStat> = None;
    let mut partial = false;
    let mut oos = false;
    let mut nooffset = false;

    for opt in split_option_tokens(opts_raw) {
        let name = opt.name.as_str();
        opt.no_arg()?;
        if abbrev(name, "nooffset", 5) {
            if nooffset {
                return Err(SessionError::runtime(
                    198,
                    "option nooffset specified more than once",
                ));
            }
            nooffset = true;
        } else if abbrev(name, "partial", 4) {
            if partial {
                return Err(SessionError::runtime(
                    198,
                    "option partial specified more than once",
                ));
            }
            partial = true;
        } else if name == "oos" {
            if oos {
                return Err(SessionError::runtime(
                    198,
                    "option oos specified more than once",
                ));
            }
            oos = true;
        } else if abbrev(name, "median", 3) {
            if want_median {
                return Err(SessionError::runtime(
                    198,
                    "option median specified more than once",
                ));
            }
            want_median = true;
        } else if name == "mean" {
            if want_mean {
                return Err(SessionError::runtime(
                    198,
                    "option mean specified more than once",
                ));
            }
            want_mean = true;
        } else if name == "time" {
            if want_time {
                return Err(SessionError::runtime(
                    198,
                    "option time specified more than once",
                ));
            }
            want_time = true;
        } else if abbrev(name, "lntime", 3) {
            if want_lntime {
                return Err(SessionError::runtime(
                    198,
                    "option lntime specified more than once",
                ));
            }
            want_lntime = true;
        } else {
            let s = if name == "xb" || abbrev(name, "index", 3) {
                StregPredStat::Xb
            } else if name == "stdp" {
                StregPredStat::Stdp
            } else if name == "hr" {
                StregPredStat::Hr
            } else if abbrev(name, "hazard", 2) {
                StregPredStat::Hazard
            } else if abbrev(name, "surv", 1) {
                StregPredStat::Surv
            } else if abbrev(name, "csurv", 3) {
                StregPredStat::CSurv
            } else if abbrev(name, "csnell", 3) {
                StregPredStat::CSnell
            } else if abbrev(name, "mgale", 2) {
                StregPredStat::Mgale
            } else if abbrev(name, "deviance", 3) {
                StregPredStat::Deviance
            } else if abbrev(name, "scores", 2) {
                StregPredStat::Scores
            } else if abbrev(name, "ccsnell", 3)
                || abbrev(name, "cmgale", 3)
                || abbrev(name, "alpha1", 5)
                || abbrev(name, "unconditional", 5)
            {
                return Err(SessionError::not_implemented(format!(
                    "predict, {} after streg is not implemented",
                    opt.name
                )));
            } else {
                return Err(SessionError::option_not_allowed(&opt.name));
            };
            if direct_stat.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one statistic may be specified",
                ));
            }
            direct_stat = Some(s);
        }
    }

    let has_loc = want_median || want_mean || want_time || want_lntime;
    if (want_median && want_mean)
        || (want_time && want_lntime)
        || (has_loc && direct_stat.is_some())
    {
        return Err(SessionError::runtime(
            198,
            "only one statistic may be specified",
        ));
    }
    let stat = if let Some(s) = direct_stat {
        s
    } else if want_mean && want_lntime {
        StregPredStat::MeanLnTime
    } else if want_mean {
        StregPredStat::MeanTime
    } else if want_lntime {
        StregPredStat::MedianLnTime
    } else {
        StregPredStat::MedianTime
    };

    if partial
        && !matches!(
            stat,
            StregPredStat::CSnell | StregPredStat::Mgale | StregPredStat::Deviance
        )
    {
        return Err(SessionError::runtime(
            198,
            "option partial not allowed with requested statistic",
        ));
    }
    if oos && stat == StregPredStat::Scores {
        return Err(SessionError::runtime(
            198,
            "option oos not allowed with scores",
        ));
    }
    if stat == StregPredStat::Hr && matches!(dist, StregDist::Lognormal | StregDist::Loglogistic) {
        return Err(SessionError::runtime(
            498,
            "hazard ratios are not available for lognormal or loglogistic distributions",
        ));
    }
    if dist == StregDist::Gompertz
        && matches!(stat, StregPredStat::MeanTime | StregPredStat::MeanLnTime)
    {
        return Err(SessionError::runtime(
            198,
            "mean time not available for Gompertz distribution",
        ));
    }

    let has_aux = dist.aux_stripe().is_some();
    let k_eq = if has_aux { 2 } else { 1 };
    let expected_targets = if stat == StregPredStat::Scores {
        k_eq
    } else {
        1
    };
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(
        session,
        &head,
        expected_targets,
        session.default_numeric_type(),
    )?;
    if targets.vars.len() > expected_targets {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let (newvar, storage_type) = targets.vars[0].clone();

    let k = est.stripes.len();
    let mut main_design = est.design.clone();
    let mut main_indices = Vec::new();
    let mut main_cols = Vec::new();
    let mut anc_design = est.design.clone();
    let mut anc_indices = Vec::new();
    let mut anc_cols = Vec::new();
    for (i, c) in est.design.columns.iter().cloned().enumerate() {
        if c.stripe.0 == "_t" {
            main_cols.push(c);
            main_indices.push(i);
        } else {
            anc_cols.push(c);
            anc_indices.push(i);
        }
    }
    main_design.columns = main_cols;
    anc_design.columns = anc_cols;
    main_design.validate_variables_present(session.dataset())?;

    let is_scalar_aux = anc_indices.len() == 1
        && est
            .stripes
            .get(anc_indices[0])
            .is_some_and(|(eq, _)| eq == "/");
    let scalar_theta = if is_scalar_aux {
        est.b.get(anc_indices[0]).copied().unwrap_or(0.0)
    } else {
        0.0
    };
    let needs_theta = has_aux
        && match stat {
            StregPredStat::Xb | StregPredStat::Stdp => false,
            StregPredStat::Hr => matches!((dist, metric), (StregDist::Weibull, StregMetric::Time)),
            StregPredStat::MedianTime | StregPredStat::MedianLnTime | StregPredStat::MeanLnTime => {
                !matches!(dist, StregDist::Lognormal | StregDist::Loglogistic)
            }
            _ => true,
        };
    if !is_scalar_aux && !anc_design.columns.is_empty() {
        anc_design.validate_variables_present(session.dataset())?;
    }

    let offset_var = est
        .macros
        .get("offset1")
        .or_else(|| est.macros.get("offset"))
        .cloned();
    if !nooffset
        && stat != StregPredStat::Stdp
        && let Some(ref ov) = offset_var
        && session.dataset().variable(ov).is_none()
    {
        return Err(SessionError::runtime(
            111,
            format!("variable {ov} not found"),
        ));
    }

    session.materialize_deferred_esample();
    let n_obs = session.dataset().n_obs();
    let mut values: Vec<Option<f64>> = vec![None; n_obs];

    let coefficients = |columns: &[usize]| columns.iter().map(|&j| est.b[j]).collect::<Vec<f64>>();
    let anc_b = coefficients(&anc_indices);
    let anc_columns = 0..anc_b.len();
    let mut anc_rows = XbRows::of_columns(&anc_design, session.dataset(), &anc_b, anc_columns);
    let mut eval_theta = |row: usize| -> Result<Option<f64>, SessionError> {
        if !has_aux {
            return Ok(Some(0.0));
        }
        if is_scalar_aux {
            return Ok(scalar_theta.is_finite().then_some(scalar_theta));
        }
        Ok(anc_rows.get(row)?.filter(|theta| theta.is_finite()))
    };

    let main_b = coefficients(&main_indices);
    let main_columns = 0..main_b.len();
    let mut main_rows = XbRows::of_columns(&main_design, session.dataset(), &main_b, main_columns);
    let takes_offset = !nooffset && stat != StregPredStat::Stdp;
    let offset = offset_var.as_deref().filter(|_| takes_offset);
    let offset = offset.map(|name| data_of(session, name));
    let eval_eta = |rows: &mut XbRows<'_>, row: usize| -> Result<Option<f64>, SessionError> {
        let Some(xb) = rows.get(row)? else {
            return Ok(None);
        };
        let off = match offset {
            Some(data) => match number_of(data, row) {
                Some(v) => v,
                None => return Ok(None),
            },
            None => 0.0,
        };
        Ok(Some(xb + off).filter(|xb| xb.is_finite()))
    };
    let [st, t, t0, d] = ["_st", "_t", "_t0", "_d"].map(|name| data_of(session, name));

    let cons_b = main_indices
        .iter()
        .find(|&&j| est.stripes.get(j).is_some_and(|(_, nm)| nm == "_cons"))
        .and_then(|&j| est.b.get(j).copied())
        .unwrap_or(0.0);

    let st_id = session
        .dataset()
        .characteristic("_dta", "st_id")
        .map(str::to_string);

    match stat {
        StregPredStat::Scores => {
            let mut score_cols: Vec<Vec<Option<f64>>> = vec![vec![None; n_obs]; targets.vars.len()];
            for (row, &active) in mask.iter().enumerate() {
                if !active || number_of(st, row) == Some(0.0) {
                    continue;
                }
                let Some(t_v) = number_of(t, row) else {
                    continue;
                };
                let t0_v = number_of(t0, row).unwrap_or(0.0);
                let d_v = number_of(d, row).unwrap_or(0.0);
                let Some(eta) = eval_eta(&mut main_rows, row)? else {
                    continue;
                };
                let Some(theta) = eval_theta(row)? else {
                    continue;
                };
                let Some((_, g_eta, g_th, _, _, _)) =
                    streg_obs_derivs(dist, metric, t0_v, t_v, d_v != 0.0, eta, theta, 0.0)
                else {
                    continue;
                };
                if g_eta.is_finite() {
                    score_cols[0][row] = Some(g_eta);
                }
                if score_cols.len() >= 2 && g_th.is_finite() {
                    score_cols[1][row] = Some(g_th);
                }
            }
            drop((main_rows, anc_rows));
            for (idx, ((vname, vty), vals)) in
                targets.vars.iter().zip(score_cols.iter()).enumerate()
            {
                let lbl = if !has_aux {
                    String::new()
                } else if idx == 0 {
                    format!("equation-level score for [_t] from {}", dist.e_cmd())
                } else if is_scalar_aux {
                    format!(
                        "equation-level score for /{} from {}",
                        dist.aux_stripe().unwrap_or(""),
                        dist.e_cmd()
                    )
                } else {
                    format!(
                        "equation-level score for [{}] from {}",
                        dist.aux_stripe().unwrap_or(""),
                        dist.e_cmd()
                    )
                };
                add_prediction_variable(session, vname, *vty, vals, &lbl)?;
            }
            return Ok(());
        }
        StregPredStat::Xb
        | StregPredStat::Stdp
        | StregPredStat::Hr
        | StregPredStat::MedianTime
        | StregPredStat::MeanTime
        | StregPredStat::MedianLnTime
        | StregPredStat::MeanLnTime => {
            let covariance = Covariance::new(&est.v, k);
            let mut x = Vec::new();
            for (row, &active) in mask.iter().enumerate() {
                if !active || number_of(st, row) == Some(0.0) {
                    continue;
                }
                let Some(eta) = eval_eta(&mut main_rows, row)? else {
                    continue;
                };
                let theta = if needs_theta {
                    let Some(th) = eval_theta(row)? else {
                        continue;
                    };
                    th
                } else {
                    0.0
                };
                let val = match stat {
                    StregPredStat::Xb => Some(eta),
                    StregPredStat::Stdp => {
                        main_rows.nonzeros(row, &mut x)?;
                        for (column, _) in &mut x {
                            *column = main_indices[*column];
                        }
                        Some(covariance.quad_form(&x, &main_indices).max(0.0).sqrt())
                    }
                    StregPredStat::Hr => {
                        let eta_nc = eta - cons_b;
                        match (dist, metric) {
                            (StregDist::Exponential | StregDist::Weibull, StregMetric::Hazard)
                            | (StregDist::Gompertz, _) => Some(eta_nc.exp()),
                            (StregDist::Exponential, StregMetric::Time) => Some((-eta_nc).exp()),
                            (StregDist::Weibull, StregMetric::Time) => {
                                Some((-theta.exp() * eta_nc).exp())
                            }
                            (StregDist::Lognormal | StregDist::Loglogistic, _) => None,
                        }
                    }
                    StregPredStat::MedianTime => match (dist, metric) {
                        (StregDist::Exponential, StregMetric::Hazard) => {
                            Some((-eta).exp() * 2.0_f64.ln())
                        }
                        (StregDist::Exponential, StregMetric::Time) => {
                            Some(eta.exp() * 2.0_f64.ln())
                        }
                        (StregDist::Weibull, StregMetric::Hazard) => {
                            let p = theta.exp();
                            Some((-eta / p).exp() * 2.0_f64.ln().powf(1.0 / p))
                        }
                        (StregDist::Weibull, StregMetric::Time) => {
                            let p = theta.exp();
                            Some(eta.exp() * 2.0_f64.ln().powf(1.0 / p))
                        }
                        (StregDist::Lognormal | StregDist::Loglogistic, _) => Some(eta.exp()),
                        (StregDist::Gompertz, _) => {
                            let ln2 = 2.0_f64.ln();
                            if theta.abs() < 1e-10 {
                                Some((-eta).exp() * ln2)
                            } else {
                                let arg = 1.0 + theta * (-eta).exp() * ln2;
                                (arg > 0.0).then(|| arg.ln() / theta)
                            }
                        }
                    },
                    StregPredStat::MeanTime => match (dist, metric) {
                        (StregDist::Exponential, StregMetric::Hazard) => Some((-eta).exp()),
                        (StregDist::Exponential, StregMetric::Time) => Some(eta.exp()),
                        (StregDist::Weibull, StregMetric::Hazard) => {
                            let p = theta.exp();
                            Some(
                                (-eta / p + statrs::function::gamma::ln_gamma(1.0 + 1.0 / p)).exp(),
                            )
                        }
                        (StregDist::Weibull, StregMetric::Time) => {
                            let p = theta.exp();
                            Some((eta + statrs::function::gamma::ln_gamma(1.0 + 1.0 / p)).exp())
                        }
                        (StregDist::Lognormal, _) => {
                            let sig = theta.exp();
                            Some((eta + 0.5 * sig * sig).exp())
                        }
                        (StregDist::Loglogistic, _) => {
                            let gam = theta.exp();
                            let pg = std::f64::consts::PI * gam;
                            let spg = pg.sin();
                            (spg.abs() > 1e-15).then(|| eta.exp() * pg / spg)
                        }
                        (StregDist::Gompertz, _) => None,
                    },
                    StregPredStat::MedianLnTime => match (dist, metric) {
                        (StregDist::Exponential, StregMetric::Hazard) => {
                            Some(-eta + 2.0_f64.ln().ln())
                        }
                        (StregDist::Exponential, StregMetric::Time) => {
                            Some(eta + 2.0_f64.ln().ln())
                        }
                        (StregDist::Weibull, StregMetric::Hazard) => {
                            let p = theta.exp();
                            Some(-eta / p + 2.0_f64.ln().ln() / p)
                        }
                        (StregDist::Weibull, StregMetric::Time) => {
                            let p = theta.exp();
                            Some(eta + 2.0_f64.ln().ln() / p)
                        }
                        (StregDist::Lognormal | StregDist::Loglogistic, _) => Some(eta),
                        (StregDist::Gompertz, _) => {
                            let ln2 = 2.0_f64.ln();
                            let med = if theta.abs() < 1e-10 {
                                Some((-eta).exp() * ln2)
                            } else {
                                let arg = 1.0 + theta * (-eta).exp() * ln2;
                                (arg > 0.0).then(|| arg.ln() / theta)
                            };
                            med.and_then(|m| (m > 0.0).then(|| m.ln()))
                        }
                    },
                    StregPredStat::MeanLnTime => match (dist, metric) {
                        (StregDist::Exponential, StregMetric::Hazard) => Some(-eta - EULER_GAMMA),
                        (StregDist::Exponential, StregMetric::Time) => Some(eta - EULER_GAMMA),
                        (StregDist::Weibull, StregMetric::Hazard) => {
                            let p = theta.exp();
                            Some(-eta / p - EULER_GAMMA / p)
                        }
                        (StregDist::Weibull, StregMetric::Time) => {
                            let p = theta.exp();
                            Some(eta - EULER_GAMMA / p)
                        }
                        (StregDist::Lognormal | StregDist::Loglogistic, _) => Some(eta),
                        (StregDist::Gompertz, _) => None,
                    },
                    _ => unreachable!(),
                };
                values[row] = val.filter(|v| v.is_finite());
            }
        }
        StregPredStat::Hazard
        | StregPredStat::Surv
        | StregPredStat::CSurv
        | StregPredStat::CSnell
        | StregPredStat::Mgale
        | StregPredStat::Deviance => {
            // Without `e(sample)`, as after `use`, every row is outside it.
            let esample = session.e_sample().unwrap_or_default().to_vec();
            let restrict_esample = !oos
                && !partial
                && matches!(
                    stat,
                    StregPredStat::CSurv
                        | StregPredStat::CSnell
                        | StregPredStat::Mgale
                        | StregPredStat::Deviance
                );
            let mut per_row_info: Vec<Option<(f64, f64, f64, f64)>> = vec![None; n_obs];
            for (row, slot) in per_row_info.iter_mut().enumerate() {
                if restrict_esample && !esample.get(row).copied().unwrap_or(false) {
                    continue;
                }
                if oos && !mask[row] {
                    continue;
                }
                if number_of(st, row) == Some(0.0) {
                    continue;
                }
                let Some(t_v) = number_of(t, row) else {
                    continue;
                };
                let t0_v = number_of(t0, row).unwrap_or(0.0);
                let d_v = number_of(d, row).unwrap_or(0.0);
                let Some(eta) = eval_eta(&mut main_rows, row)? else {
                    continue;
                };
                let Some(theta) = eval_theta(row)? else {
                    continue;
                };
                let Some((ch1, h1)) = streg_cumhaz_and_haz(dist, metric, t_v, eta, theta) else {
                    continue;
                };
                let ch0 = if t0_v > 0.0 {
                    let Some((c0, _)) = streg_cumhaz_and_haz(dist, metric, t0_v, eta, theta) else {
                        continue;
                    };
                    c0
                } else {
                    0.0
                };
                let delta_h = (ch1 - ch0).max(0.0);
                if dist == StregDist::Gompertz
                    && matches!(
                        stat,
                        StregPredStat::CSnell | StregPredStat::Mgale | StregPredStat::Deviance
                    )
                    && (-delta_h).exp() == 0.0
                {
                    continue;
                }
                *slot = Some((h1, delta_h, d_v, t_v));
            }

            if let Some(ref idv) = st_id
                && matches!(
                    stat,
                    StregPredStat::CSurv
                        | StregPredStat::CSnell
                        | StregPredStat::Mgale
                        | StregPredStat::Deviance
                )
                && !partial
            {
                let mut by_subj: BTreeMap<Option<CellKey>, Vec<(f64, usize)>> = BTreeMap::new();
                for (row, &active) in mask.iter().enumerate().take(n_obs) {
                    if restrict_esample && !esample.get(row).copied().unwrap_or(false) {
                        continue;
                    }
                    if oos && !active {
                        continue;
                    }
                    if number_of(st, row) == Some(0.0) {
                        continue;
                    }
                    let Some(tv) = number_of(t, row) else {
                        continue;
                    };
                    let key = cell_key(session, idv, row);
                    by_subj.entry(key).or_default().push((tv, row));
                }
                for mut recs in by_subj.into_values() {
                    recs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let mut cum_cs = 0.0;
                    let mut cum_mg = 0.0;
                    let mut cum_d = 0.0;
                    let mut cum_surv: Option<f64> = Some(1.0);
                    let last_idx = recs.len().saturating_sub(1);
                    for (pos, &(_, row)) in recs.iter().enumerate() {
                        if let Some((_, dh, dv, _)) = per_row_info[row] {
                            let d_ind = if dv != 0.0 { 1.0 } else { 0.0 };
                            cum_cs += dh;
                            cum_mg += d_ind - dh;
                            cum_d += d_ind;
                            cum_surv = cum_surv.map(|s| s * (-dh).exp());
                        } else {
                            cum_surv = None;
                        }
                        if !mask[row] {
                            continue;
                        }
                        values[row] = match stat {
                            StregPredStat::CSurv => cum_surv,
                            StregPredStat::CSnell => (pos == last_idx).then_some(cum_cs),
                            StregPredStat::Mgale => (pos == last_idx).then_some(cum_mg),
                            StregPredStat::Deviance => {
                                if pos == last_idx {
                                    streg_deviance_from_mgale(cum_mg, cum_d > 0.0)
                                } else {
                                    None
                                }
                            }
                            _ => unreachable!(),
                        };
                    }
                }
            } else {
                for (row, &active) in mask.iter().enumerate() {
                    if !active {
                        continue;
                    }
                    if let Some((h1, dh, dv, _)) = per_row_info[row] {
                        let failed = dv != 0.0;
                        let mg = (if failed { 1.0 } else { 0.0 }) - dh;
                        let v_opt = match stat {
                            StregPredStat::Hazard => Some(h1),
                            StregPredStat::Surv | StregPredStat::CSurv => Some((-dh).exp()),
                            StregPredStat::CSnell => Some(dh),
                            StregPredStat::Mgale => Some(mg),
                            StregPredStat::Deviance => streg_deviance_from_mgale(mg, failed),
                            _ => unreachable!(),
                        };
                        values[row] = v_opt.filter(|v| v.is_finite());
                    }
                }
            }
        }
    }

    drop((main_rows, anc_rows));
    let label = match stat {
        StregPredStat::MedianTime => "Predicted median _t",
        StregPredStat::MeanTime => "Predicted mean _t",
        StregPredStat::MedianLnTime => "Predicted median log _t",
        StregPredStat::MeanLnTime => "Predicted mean log _t",
        StregPredStat::Xb => "Linear prediction",
        StregPredStat::Stdp => "S.E. of the prediction",
        StregPredStat::Hr => "Predicted hazard ratio",
        StregPredStat::Hazard => "Predicted hazard",
        StregPredStat::Surv => "S(_t|_t0)",
        StregPredStat::CSurv => {
            if st_id.is_some() {
                "S(_t|earliest _t0 for subj.)"
            } else {
                "S(_t|_t0)"
            }
        }
        StregPredStat::CSnell => {
            if partial {
                "Partial Cox–Snell residual"
            } else {
                "Cox–Snell residual"
            }
        }
        StregPredStat::Mgale => {
            if partial {
                "Partial martingale-like residual"
            } else {
                "Martingale-like residual"
            }
        }
        StregPredStat::Deviance => {
            if partial {
                "Partial deviance residual"
            } else {
                "Deviance residual"
            }
        }
        StregPredStat::Scores => unreachable!("handled above"),
    };
    add_prediction_variable(session, &newvar, storage_type, &values, label)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_type_picks_smallest_exact_storage() {
        let of = |values: &[f64]| compact_type(values.iter().copied());
        assert_eq!(of(&[0.0, 24.0]), StataStorageType::Byte);
        assert_eq!(of(&[1000.0]), StataStorageType::Int);
        assert_eq!(of(&[2.5]), StataStorageType::Double);
        assert_eq!(of(&[1e7]), StataStorageType::Long);
        assert_eq!(of(&[]), StataStorageType::Byte);
        assert_eq!(of(&[f64::NAN]), StataStorageType::Double);
        assert_eq!(of(&[f64::INFINITY]), StataStorageType::Double);
        assert_eq!(of(&[-127.0]), StataStorageType::Byte);
        assert_eq!(of(&[-128.0, 32_740.0]), StataStorageType::Int);
        assert_eq!(of(&[32_741.0]), StataStorageType::Long);
        assert_eq!(of(&[2_147_483_620.0]), StataStorageType::Long);
        assert_eq!(of(&[2_147_483_621.0]), StataStorageType::Double);
        assert_eq!(of(&[-2_147_483_648.0]), StataStorageType::Double);
        assert_eq!(of(&[1e300]), StataStorageType::Double);
        for largest in [100.0, 32_740.0, 2_147_483_620.0, 0.5, 8.9e307, 9.1e307] {
            let values = [largest, f64::NAN, 0.0, -7.0];
            let storage = of(&[largest, 0.0, -7.0]);
            let wanted = crate::estimation::rolling::f64_to_column(storage, &values);
            assert_eq!(compact_column(storage, &values), wanted);
        }
    }

    /// The one-pass sums against a scan of all records at every failure time, for ties, delayed entry,
    /// strata, weights, offsets, records that are never at risk and single failures.
    #[test]
    fn cox_sweep_agrees_with_the_scan() {
        let mut state = 7_u64;
        let mut draw = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as f64 / (1_u64 << 31) as f64
        };
        for case in 0..240 {
            let n = 101 + (draw() * 60.0) as usize;
            let p = 1 + case % 3;
            let weighted = case % 5 == 0;
            let t: Vec<f64> = (0..n)
                .map(|_| {
                    let t = 0.1 + 9.0 * draw();
                    if case % 2 == 0 { t.ceil() } else { t }
                })
                .collect();
            let problem = CoxProblem {
                x: (0..n * p).map(|_| 4.0 * draw() - 2.0).collect(),
                p_main: p,
                x_tvc: Vec::new(),
                p_tvc: 0,
                tvc_g_by_time: HashMap::new(),
                t0: t
                    .iter()
                    .map(|&t| match case % 4 {
                        0 | 1 => 0.0,
                        // One in fifty enters after it leaves.
                        _ if draw() < 0.02 => t,
                        _ => (t * draw()).floor(),
                    })
                    .collect(),
                t,
                d: (0..n)
                    .map(|i| if case % 7 == 0 { i == 5 } else { draw() < 0.6 })
                    .collect(),
                w: (0..n)
                    .map(|_| if weighted { 0.1 + draw() } else { 1.0 })
                    .collect(),
                off: (0..n)
                    .map(|_| if case % 3 == 0 { draw() } else { 0.0 })
                    .collect(),
                strata: (0..n).map(|i| i % (1 + case % 4)).collect(),
                ties: if weighted || case % 6 < 3 {
                    Ties::Breslow
                } else {
                    Ties::Efron
                },
                sweep: SweepState::default(),
                threads: 1,
            };
            let b: Vec<f64> = (0..p).map(|_| 3.0 * draw() - 1.5).collect();
            let near = |what: &str, a: &[f64], b: &[f64]| {
                let size = b.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                for (x, y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() <= 1e-11 * size,
                        "case {case}, {what}: {x} {y}"
                    );
                }
            };
            let sweep = problem.evaluate_sweep(&b, true);
            assert_eq!(
                sweep.ll.to_bits(),
                problem.evaluate_sweep(&b, false).ll.to_bits()
            );
            let scores = problem.score_residuals_sweep(&b).expect("narrow spread");
            assert_eq!(problem.sweeps(), case % 7 != 0);
            problem.sweep.off.set(true);
            let scan = problem.evaluate(&b, true);
            near("ll", &[sweep.ll], &[scan.ll]);
            near("gradient", &sweep.grad, &scan.grad);
            near("information", &sweep.neg_h, &scan.neg_h);
            near("scores", &scores, &problem.score_residuals(&b));
        }
    }

    /// Fits whose results hang on the last bits of the sums do not keep those of the sweep.
    #[test]
    fn cox_fits_that_hang_on_rounding_are_delicate() {
        let n = 200;
        let step = |i: usize, m: usize| ((i * m) % n) as f64 / n as f64;
        let problem = |columns: &[&dyn Fn(usize) -> f64], d: &dyn Fn(usize) -> bool| CoxProblem {
            x: (0..n)
                .flat_map(|i| columns.iter().map(move |c| c(i)))
                .collect(),
            p_main: columns.len(),
            x_tvc: Vec::new(),
            p_tvc: 0,
            tvc_g_by_time: HashMap::new(),
            t0: vec![0.0; n],
            t: (0..n).map(|i| 1.0 + step(i, 7)).collect(),
            d: (0..n).map(d).collect(),
            w: vec![1.0; n],
            off: vec![0.0; n],
            strata: vec![0; n],
            ties: Ties::Breslow,
            sweep: SweepState::default(),
            threads: 1,
        };
        let delicate_fit = |problem: &CoxProblem| {
            let fit = newton_cox(problem, 16_000, false, &CancelToken::new());
            let (fit, _) = fit.expect("no error").expect("fit");
            problem.is_delicate(&fit.b, &fit.derivs.neg_h)
        };

        let treated = |i: usize| f64::from(u8::from(i.is_multiple_of(3)));
        assert!(!delicate_fit(&problem(&[&treated], &|i| i % 5 > 0)));
        // No treated record fails: the coefficient runs off to infinity.
        assert!(delicate_fit(&problem(&[&treated], &|i| i % 3 > 0)));

        // A second covariate ever closer to the first one; the last one drops out of the inverse.
        let first = |i: usize| step(i, 11);
        for (gap, expected) in [(1.0, false), (0.1, false), (1e-3, true), (1e-6, true)] {
            let second = |i: usize| step(i, 11) + gap * step(i, 13);
            let near = problem(&[&first, &second], &|i| i % 5 > 0);
            assert_eq!(delicate_fit(&near), expected, "gap {gap}");
        }
        // Covariates around 1e6 with a coefficient of order one.
        let shifted = |i: usize| 1e6 + 3.0 * step(i, 13);
        assert!(delicate_fit(&problem(&[&shifted], &|i| i % 5 > 0)));
    }

    /// Factor levels far from collinear are told from their cross products, all others by the basis.
    #[test]
    fn clear_columns_are_screened_without_a_basis() {
        let (n, levels) = (600, 18);
        let level = |i: usize| i * 5 % levels;
        let mut columns: Vec<Vec<f64>> = (1..levels)
            .map(|g| (0..n).map(|i| f64::from(u8::from(level(i) == g))).collect())
            .collect();
        columns.push((0..n).map(|i| (i as f64).sin() * 1e3).collect());
        columns.push(vec![0.0; n]);
        let rows: Vec<usize> = (0..n).collect();
        let strata = [(0, n / 3), (n / 3, n)];
        let screen = |columns: &[Vec<f64>]| {
            let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            screen_clear_cases(&columns, &rows, &strata)
        };
        assert_eq!(screen(&columns), Some((0..levels).collect()));
        // The missing level, a stratum, a small step off another column, values without digits.
        let share = |i: usize| columns[levels - 1][i];
        let others: [&dyn Fn(usize) -> f64; 4] = [
            &|i| f64::from(u8::from(level(i) == 0)),
            &|i| if i < n / 3 { 2.0 } else { 0.0 },
            &|i| if i % 9 == 0 { share(i) + 0.1 } else { share(i) },
            &|i| if i % 7 == 0 { 1e-120 } else { 0.0 },
        ];
        for (k, other) in others.iter().enumerate() {
            let mut columns = columns.clone();
            columns.push((0..n).map(other).collect());
            assert_eq!(screen(&columns), None, "column {k}");
        }
    }

    #[test]
    fn breslow_partial_likelihood_at_zero_is_minus_log_risk_sets() {
        // Three subjects failing at t = 1, 2, 3: ll(0) = -(ln 3 + ln 2 + ln 1).
        let p = CoxProblem {
            x: vec![0.0, 1.0, 2.0],
            p_main: 1,
            x_tvc: Vec::new(),
            p_tvc: 0,
            tvc_g_by_time: HashMap::new(),
            t0: vec![0.0; 3],
            t: vec![1.0, 2.0, 3.0],
            d: vec![true; 3],
            w: vec![1.0; 3],
            off: vec![0.0; 3],
            strata: vec![0; 3],
            ties: Ties::Breslow,
            sweep: SweepState::default(),
            threads: 1,
        };
        let ll = p.loglik(&[0.0]);
        assert!((ll + (3.0f64.ln() + 2.0f64.ln())).abs() < 1e-12);
    }

    #[test]
    fn streg_unimplemented_extensions_fail_closed_with_rc_199() {
        let mut session = StataSession::new(std::env::temp_dir());
        let setup = r#"
            clear
            set obs 20
            gen double t = 1 + _n
            gen byte d = mod(_n, 2)
            gen double x1 = sin(_n)
            gen byte g = mod(_n, 3)
            stset t, failure(d)
        "#;
        crate::runtime::execute_source(&mut session, "streg_setup.do", setup, None).expect("setup");
        for cmd in [
            "streg x1, d(ggamma)",
            "streg x1, d(weibull) frailty(gamma)",
            "streg x1, d(weibull) shared(g)",
            "streg x1, d(weibull) strata(g)",
        ] {
            let err = crate::runtime::execute_source(&mut session, "streg_err.do", cmd, None)
                .expect_err(&format!("{cmd} should fail closed"));
            assert_eq!(err.rc(), 199, "{cmd} expected r(199), got {err}");
        }
        crate::runtime::execute_source(&mut session, "streg_fit.do", "streg x1, d(weibull)", None)
            .expect("streg fit");
        let err = crate::runtime::execute_source(
            &mut session,
            "streg_stcurve.do",
            "stcurve, survival",
            None,
        )
        .expect_err("stcurve after streg should fail closed");
        assert_eq!(err.rc(), 199);
    }
}
