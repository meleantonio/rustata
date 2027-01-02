//! Census-backed `[FN]` expression-function pack.
//!
//! `runtime::expr` forwards three hooks here:
//!
//! - [`rewrite_date_literals`] turns the date/time pseudo-functions `td()`, `tm()`, `tq()`,
//!   `th()`, `tw()` and `tc()` (whose arguments are literals such as `01jan2020` or `2020m1`, not
//!   expressions) into numeric literals before tokenizing.
//! - [`eval_before_args`] handles functions whose arguments are not expressions: `diag0cnt(M)`
//!   names a matrix, and `_caller()` takes no arguments.
//! - [`eval_fn_pack`] evaluates every other function of the pack, and the date functions shared
//!   with Mata, from already-evaluated arguments. It returns `None` for every other name.
//!
//! Every rule below was pinned by black-box differential execution against Stata/SE 19.5
//! (`crates/rustata-stata-test/tests/data_parity/data_glue_fn_parity.rs`):
//!
//! - Wrong argument counts are `r(198)`, a string where a number is expected (or vice versa) is
//!   `r(109)`, and an unknown matrix name in `diag0cnt()` is `r(111)`.
//! - Calendar conversions floor their argument and are missing outside `01jan0100`..`31dec9999`;
//!   `week()` is `floor(doy / 7) + 1` capped at 52.
//! - `clock()` masks are case-sensitive (`D M Y` dates, `h m s` times, `#` skips a field); hours
//!   above 23, minutes or seconds above 59, more than three fractional-second digits, and
//!   missing or extra components give missing. `am`/`pm` (also `a.m.`/`P.M.`) adjust hours
//!   `<= 12`.
//! - `strupper()`/`strlower()`/`proper()` map ASCII letters only; `proper()` capitalizes a letter
//!   whose preceding byte is not an ASCII letter.
//! - `runiformint(a, b)` draws `k = ceil(log2(n))` top bits of one raw `mt64` output, with
//!   `n = floor(b - a) + 1`, rejecting (and redrawing) values `>= n`; `n == 1` draws nothing.

mod clock;
mod date_fns;

// `rustata_kernel::expr` historically re-exported `runtime::expr`; keep those paths working.
pub use crate::runtime::expr::*;

use std::borrow::Cow;
use std::cell::RefCell;

use crate::commands::vars_egen::cmp_stata_num;
use crate::dataset::{StataNum, StataValue};
use crate::runtime::expr_ext::{
    MAX_STATA_DATE, MIN_STATA_DATE, civil_from_days, days_from_civil, parse_date_with_mask,
};
use crate::runtime::{regex_syntax, str_expr};
use crate::session::{SessionError, StataMissing, StataSession};
use rustata_mata::stdlib::random;

pub use clock::parse_clock;

/// Function names [`eval_fn_pack`] implements (lowercase).
pub const FN_PACK_NAMES: &[&str] = &[
    "clock",
    "mofd",
    "dofm",
    "dofq",
    "yofd",
    "quarter",
    "week",
    "strupper",
    "strlower",
    "proper",
    "strproper",
    "strrpos",
    "strmatch",
    "strtoname",
    "ustrregexra",
    "plural",
    "subinword",
    "runiformint",
    "logit",
    "invlogit",
    "nchi2",
    "nchi2tail",
    "invnchi2",
    "invnchi2tail",
    "lngamma",
    "log10",
    "sign",
    "clip",
    "reldif",
    "trunc",
    "irecode",
    "recode",
    "chop",
    "fileexists",
];

// ===========================================================================
// Hooks
// ===========================================================================

/// Functions evaluated before (and instead of) argument evaluation.
pub fn eval_before_args(
    session: &StataSession,
    lower: &str,
    args: &[Expr],
) -> Result<Option<StataValue>, SessionError> {
    match lower {
        "_caller" => {
            if !args.is_empty() {
                return Err(SessionError::syntax("_caller() takes no arguments"));
            }
            Ok(Some(num(session.caller_version())))
        }
        "rowsof" | "colsof" | "el" | "rownumb" | "colnumb" | "trace" | "det" | "issymmetric"
        | "matmissing" | "mreldif" | "diag0cnt" => {
            crate::runtime::expr_ext::eval_matrix_fn_before_args(session, lower, args)
        }
        _ => Ok(None),
    }
}

/// Evaluate a pack function from evaluated arguments (`None` when `name` is not in the pack).
/// `lower` is `name` in lowercase; the date functions tell `dofc()` from `dofC()`.
pub fn eval_fn_pack(
    session: &StataSession,
    name: &str,
    lower: &str,
    vals: &[StataValue],
) -> Option<Result<StataValue, SessionError>> {
    if name == "Clock" || !FN_PACK_NAMES.contains(&lower) {
        return random_variate(session, name, vals).or_else(|| date_fns::eval(session, name, vals));
    }
    Some(eval_pack(session, lower, vals))
}

fn eval_pack(
    session: &StataSession,
    lower: &str,
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    match lower {
        // ---- dates and times ----
        "clock" => {
            arity(lower, vals, 2, 3)?;
            let s = text(&vals[0])?;
            let mask = text(&vals[1])?;
            let topyear = match vals.get(2) {
                Some(v) => opt_num(v)?,
                None => None,
            };
            Ok(parse_clock(s, mask, topyear).map_or_else(sysmiss, |ms| num(ms as f64)))
        }
        "mofd" | "yofd" | "quarter" | "week" | "dofm" | "dofq" => {
            arity(lower, vals, 1, 1)?;
            let value = |x: f64| pack_date_value(lower)?(&[x], &[]);
            Ok(opt_num(&vals[0])?.and_then(value).map_or_else(sysmiss, num))
        }
        // ---- strings ----
        "strupper" | "strlower" => {
            arity(lower, vals, 1, 1)?;
            let bytes = text(&vals[0])?;
            let mapped: Vec<u8> = if lower == "strupper" {
                bytes.to_ascii_uppercase()
            } else {
                bytes.to_ascii_lowercase()
            };
            Ok(bytes_value(mapped))
        }
        "proper" | "strproper" => {
            arity(lower, vals, 1, 1)?;
            let bytes = text(&vals[0])?;
            let mut out = bytes.to_vec();
            str_expr::proper(&mut out);
            Ok(bytes_value(out))
        }
        "strrpos" => {
            arity(lower, vals, 2, 2)?;
            let hay = text(&vals[0])?;
            let needle = text(&vals[1])?;
            let pos = str_expr::strrpos(hay, needle);
            Ok(num(pos as f64))
        }
        "strmatch" => {
            arity(lower, vals, 2, 2)?;
            let (s, pattern) = (text(&vals[0])?, text(&vals[1])?);
            Ok(num(f64::from(u8::from(str_expr::strmatch(s, pattern)))))
        }
        "strtoname" | "plural" | "subinword" => str_expr::made(lower, vals),
        "ustrregexra" => {
            arity(lower, vals, 3, 4)?;
            let s = String::from_utf8_lossy(text(&vals[0])?).into_owned();
            let pattern = String::from_utf8_lossy(text(&vals[1])?).into_owned();
            let rep = String::from_utf8_lossy(text(&vals[2])?).into_owned();
            let nocase = match vals.get(3) {
                Some(v) => opt_num(v)?.is_none_or(|x| x != 0.0),
                None => false,
            };
            with_recent_regex(&pattern, nocase, |re| -> Result<_, SessionError> {
                let out = re.map(|re| regex_syntax::replace(re, &s, &rep, true));
                Ok(StataValue::Str(out.transpose()?.unwrap_or_default()))
            })?
        }
        // ---- math, distributions and random variates ----
        "runiformint" => {
            arity(lower, vals, 2, 2)?;
            let (Some(a), Some(b)) = (opt_num(&vals[0])?, opt_num(&vals[1])?) else {
                return Ok(sysmiss());
            };
            Ok(runiformint(a, b, || raw_draw(session))?.map_or_else(sysmiss, num))
        }
        "logit" => unary(lower, vals, |p| {
            (p > 0.0 && p < 1.0).then(|| (p / (1.0 - p)).ln())
        }),
        "invlogit" => unary(lower, vals, |x| {
            Some(if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = rustata_mata::stdlib::elementary::exp(x);
                e / (1.0 + e)
            })
        }),
        "nchi2" | "nchi2tail" | "invnchi2" | "invnchi2tail" => {
            arity(lower, vals, 3, 3)?;
            let (Some(df), Some(np), Some(x)) =
                (opt_num(&vals[0])?, opt_num(&vals[1])?, opt_num(&vals[2])?)
            else {
                return Ok(sysmiss());
            };
            let value = match rustata_mata::stdlib::numeric_function(lower, 3) {
                Some(rustata_mata::stdlib::Numeric::Three(f)) => Some(f(df, np, x)),
                _ => None,
            };
            Ok(value.filter(|v| v.is_finite()).map_or_else(sysmiss, num))
        }
        "lngamma" => unary(lower, vals, ln_abs_gamma),
        "log10" => unary(lower, vals, |x| {
            (x > 0.0).then(|| x.ln() / std::f64::consts::LN_10)
        }),
        "sign" => unary(lower, vals, |x| {
            Some(if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            })
        }),
        "trunc" => {
            arity(lower, vals, 1, 1)?;
            Ok(match vals[0].as_num()? {
                StataNum::Finite(x) => num(x.trunc()),
                missing @ StataNum::Missing(_) => StataValue::Numeric(missing),
            })
        }
        "clip" => {
            arity(lower, vals, 3, 3)?;
            let x_num = vals[0].as_num()?;
            let lo = opt_num(&vals[1])?;
            let hi = opt_num(&vals[2])?;
            let StataNum::Finite(x) = x_num else {
                return Ok(StataValue::Numeric(x_num));
            };
            if let (Some(lo), Some(hi)) = (lo, hi)
                && lo > hi
            {
                return Ok(sysmiss());
            }
            let mut v = x;
            if let Some(lo) = lo {
                v = v.max(lo);
            }
            if let Some(hi) = hi {
                v = v.min(hi);
            }
            Ok(num(v))
        }
        "reldif" => {
            arity(lower, vals, 2, 2)?;
            let numbers = [vals[0].as_num()?, vals[1].as_num()?];
            Ok(StataValue::Numeric(reldif(&numbers)))
        }
        "irecode" | "recode" => {
            let (least, value): (_, fn(&[StataNum]) -> StataNum) = match lower {
                "irecode" => (2, irecode),
                _ => (3, recode),
            };
            if vals.len() < least {
                let text = format!("{lower}() requires at least {least} arguments");
                return Err(SessionError::syntax(text));
            }
            let numbers = vals.iter().map(StataValue::as_num);
            let numbers = numbers.collect::<Result<Vec<_>, _>>()?;
            Ok(StataValue::Numeric(value(&numbers)))
        }
        "chop" => {
            arity(lower, vals, 2, 2)?;
            let numbers = [vals[0].as_num()?, vals[1].as_num()?];
            Ok(StataValue::Numeric(chop(&numbers)))
        }
        "fileexists" => {
            arity(lower, vals, 1, 1)?;
            let raw = String::from_utf8_lossy(text(&vals[0])?).into_owned();
            if raw.is_empty() {
                return Ok(num(0.0));
            }
            // As in Stata, a leading `~` is text here, unlike in `confirm file`.
            let exists = session
                .authorize_path(
                    &session.resolve_os_path(&raw),
                    crate::session::PathAccess::Read,
                )
                .is_ok_and(|path| session.fs_is_file(&path));
            Ok(num(if exists { 1.0 } else { 0.0 }))
        }
        other => Err(SessionError::not_implemented(format!(
            "function {other}() (crate::expr)"
        ))),
    }
}

// ===========================================================================
// Date literals
// ===========================================================================

const LITERAL_FNS: &[&str] = &[
    "d", "td", "w", "tw", "m", "tm", "q", "tq", "h", "th", "y", "tc", "tC",
];

/// UTC leap-second transition dates (`YYYY, M, D` of the 00:00:00 UTC instant immediately after
/// each inserted leap second, from 1972-06-30 through 2016-12-31).
const LEAP_SECOND_EPOCHS: &[(i64, u32, u32)] = &[
    (1972, 7, 1),
    (1973, 1, 1),
    (1974, 1, 1),
    (1975, 1, 1),
    (1976, 1, 1),
    (1977, 1, 1),
    (1978, 1, 1),
    (1979, 1, 1),
    (1980, 1, 1),
    (1981, 7, 1),
    (1982, 7, 1),
    (1983, 7, 1),
    (1985, 7, 1),
    (1988, 1, 1),
    (1990, 1, 1),
    (1991, 1, 1),
    (1992, 7, 1),
    (1993, 7, 1),
    (1994, 7, 1),
    (1996, 1, 1),
    (1997, 7, 1),
    (1999, 1, 1),
    (2006, 1, 1),
    (2009, 1, 1),
    (2012, 7, 1),
    (2015, 7, 1),
    (2017, 1, 1),
];

fn leap_seconds_at_tc(tc_ms: i64) -> i64 {
    LEAP_SECOND_EPOCHS
        .iter()
        .filter(|&&(y, m, d)| days_from_civil(y, m, d) * 86_400_000 <= tc_ms)
        .count() as i64
}

/// Replace Stata date/time literal pseudo-functions (`d(...)`, `td(...)`, `w(...)`, `tw(...)`,
/// `m(...)`, `tm(...)`, `q(...)`, `tq(...)`, `h(...)`, `th(...)`, `y(...)`, `tc(...)`, `tC(...)`)
/// outside string literals with the numeric value of their literal argument (`r(198)` for an
/// invalid literal).
pub fn rewrite_date_literals(source: &str) -> Result<Cow<'_, str>, SessionError> {
    if !source.contains('(') {
        return Ok(Cow::Borrowed(source));
    }
    let bytes = source.as_bytes();
    let mut out = String::new();
    let mut last = 0usize;
    let mut i = 0usize;
    let mut changed = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            i += 1;
            continue;
        }
        if b == b'`' && bytes.get(i + 1) == Some(&b'"') {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'`' && bytes.get(i + 1) == Some(&b'"') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'"' && bytes.get(i + 1) == Some(&b'\'') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        let ident_start = b.is_ascii_alphabetic() || b == b'_';
        let boundary = i == 0
            || !(bytes[i - 1].is_ascii_alphanumeric()
                || bytes[i - 1] == b'_'
                || bytes[i - 1] == b'.');
        if ident_start && boundary {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &source[start..i];
            if LITERAL_FNS.contains(&word) && bytes.get(i) == Some(&b'(') {
                let close = source[i..]
                    .find(')')
                    .map(|p| i + p)
                    .ok_or_else(|| SessionError::syntax(format!("unmatched `(` after {word}")))?;
                let inner = source[i + 1..close].trim();
                let value = date_literal_value(word, inner).ok_or_else(|| {
                    SessionError::syntax(format!("{word}({inner}): invalid date literal"))
                })?;
                out.push_str(&source[last..start]);
                out.push('(');
                out.push_str(&format!("{value}"));
                out.push(')');
                i = close + 1;
                last = i;
                changed = true;
            } else if bytes.get(i) == Some(&b'(')
                && ["tin", "twithin"]
                    .iter()
                    .any(|name| word.eq_ignore_ascii_case(name))
            {
                if !matches!(word, "tin" | "twithin") {
                    let message = format!("unknown function {word}()");
                    return Err(SessionError::runtime(133, message));
                }
                // `tin(d1, d2)` / `twithin(d1, d2)` take raw unquoted Stata time bounds (or empty
                // omitted bounds like `tin(, 2000q4)`). Pass them as string literals to
                // `fn_tin_twithin` so runtime parsing honors the declared `tvar` display format
                // (`%tC` vs `%tc` vs `%td`/`%tm`/`%tq`/`%th`/`%tw`/`%ty`/generic) and rejects
                // format mismatches or nested function calls with `r(198)`.
                let close = find_matching_rparen(source, i)
                    .ok_or_else(|| SessionError::syntax(format!("unmatched `(` after {word}")))?;
                let inner = &source[i + 1..close];
                let (left, right) = match find_top_level_comma(inner) {
                    Some(comma) => (inner[..comma].trim(), inner[comma + 1..].trim()),
                    // Black-box: `tin()` is `tin(, )`.
                    None if inner.trim().is_empty() => ("", ""),
                    None => {
                        return Err(SessionError::syntax(format!(
                            "{word}() requires two comma-separated bounds"
                        )));
                    }
                };
                if left.contains('"') || right.contains('"') {
                    return Err(SessionError::syntax(format!("invalid {word}() bound")));
                }
                out.push_str(&source[last..start]);
                out.push_str(word);
                out.push_str("(\"");
                out.push_str(left);
                out.push_str("\", \"");
                out.push_str(right);
                out.push_str("\")");
                i = close + 1;
                last = i;
                changed = true;
            }
            continue;
        }
        i += 1;
    }
    if !changed {
        return Ok(Cow::Borrowed(source));
    }
    out.push_str(&source[last..]);
    Ok(Cow::Owned(out))
}

/// Numeric value of a pseudo-function date literal (also used by `tin()`/`twithin()` to parse
/// bounds strictly according to the active time variable's `%t*` format).
pub(crate) fn date_literal_value(fun: &str, inner: &str) -> Option<i64> {
    let periodic = |sep: char, per_year: i64| -> Option<i64> {
        let lower = inner.to_ascii_lowercase();
        let (y, p) = lower.split_once(sep)?;
        let y: i64 = y.trim().parse().ok()?;
        let p: i64 = p.trim().parse().ok()?;
        if !(1..=per_year).contains(&p) || !(100..=9999).contains(&y) {
            return None;
        }
        Some((y - 1960) * per_year + p - 1)
    };
    match fun {
        "d" | "td" => parse_date_with_mask(inner.as_bytes(), b"DMY", None),
        "m" | "tm" => periodic('m', 12),
        "q" | "tq" => periodic('q', 4),
        "h" | "th" => periodic('h', 2),
        "w" | "tw" => periodic('w', 52),
        "y" => inner
            .trim()
            .parse::<i64>()
            .ok()
            .filter(|y| (100..=9999).contains(y)),
        "tc" => {
            let masks: [&[u8]; 2] = [b"DMYhms", b"DMYhm"];
            masks
                .iter()
                .find_map(|mask| parse_clock(inner.as_bytes(), mask, None))
        }
        "tC" => {
            let masks: [&[u8]; 2] = [b"DMYhms", b"DMYhm"];
            let tc_ms = masks
                .iter()
                .find_map(|mask| parse_clock(inner.as_bytes(), mask, None))?;
            Some(tc_ms + leap_seconds_at_tc(tc_ms) * 1000)
        }
        _ => None,
    }
}

fn find_matching_rparen(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut i = open_idx;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'(' if !in_quotes => depth += 1,
            b')' if !in_quotes => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_top_level_comma(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_quotes = false;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b'(' if !in_quotes => depth += 1,
            b')' if !in_quotes => depth = depth.saturating_sub(1),
            b',' if !in_quotes && depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

// ===========================================================================
// Helpers
// ===========================================================================

fn num(x: f64) -> StataValue {
    StataValue::Numeric(StataNum::from_f64(x))
}

fn sysmiss() -> StataValue {
    StataValue::Numeric(StataNum::Missing(StataMissing::Dot))
}

fn bytes_value(bytes: Vec<u8>) -> StataValue {
    match String::from_utf8(bytes) {
        Ok(s) => StataValue::Str(s),
        Err(err) => StataValue::StrBytes(err.into_bytes()),
    }
}

fn arity(name: &str, vals: &[StataValue], min: usize, max: usize) -> Result<(), SessionError> {
    if vals.len() < min || vals.len() > max {
        return Err(SessionError::syntax(format!(
            "{name}(): wrong number of arguments"
        )));
    }
    Ok(())
}

fn text(val: &StataValue) -> Result<&[u8], SessionError> {
    val.as_bytes_if_string()
        .ok_or_else(|| SessionError::type_mismatch("type mismatch"))
}

fn opt_num(val: &StataValue) -> Result<Option<f64>, SessionError> {
    Ok(match val.as_num()? {
        StataNum::Finite(v) => Some(v),
        StataNum::Missing(_) => None,
    })
}

fn unary(
    name: &str,
    vals: &[StataValue],
    f: impl Fn(f64) -> Option<f64>,
) -> Result<StataValue, SessionError> {
    arity(name, vals, 1, 1)?;
    Ok(match opt_num(&vals[0])? {
        Some(x) => f(x).filter(|v| v.is_finite()).map_or_else(sysmiss, num),
        None => sysmiss(),
    })
}

/// The value of a date function of this pack: missing outside the valid range of dates.
fn pack_date_value(lower: &str) -> Option<NumFn> {
    fn day(x: f64) -> Option<i64> {
        let d = x.floor();
        (MIN_STATA_DATE as f64..=MAX_STATA_DATE as f64)
            .contains(&d)
            .then_some(d as i64)
    }
    /// First day of period `x`, counted from 1960, when a year has `per_year` of them.
    fn first_day(x: f64, per_year: i64) -> Option<f64> {
        let period = (x.abs() < 1e12).then(|| x.floor() as i64)?;
        let year = 1960 + period.div_euclid(per_year);
        let month = period.rem_euclid(per_year) * (12 / per_year) + 1;
        let valid = (100..=9999).contains(&year);
        valid.then(|| days_from_civil(year, month as u32, 1) as f64)
    }
    Some(match lower {
        "mofd" => |x, _| {
            let (y, m, _) = civil_from_days(day(x[0])?);
            Some(((y - 1960) * 12 + i64::from(m) - 1) as f64)
        },
        "yofd" => |x, _| Some(civil_from_days(day(x[0])?).0 as f64),
        "quarter" => |x, _| Some(f64::from((civil_from_days(day(x[0])?).1 - 1) / 3 + 1)),
        "week" => |x, _| {
            let d = day(x[0])?;
            let doy = d - days_from_civil(civil_from_days(d).0, 1, 1);
            Some((doy / 7 + 1).min(52) as f64)
        },
        "dofm" => |x, _| first_day(x[0], 12),
        "dofq" => |x, _| first_day(x[0], 4),
        _ => return None,
    })
}

/// The date function called `name` (`lower` in lowercase) that takes nothing but numbers: how many,
/// and its value. The order is that of the row evaluator.
pub(crate) fn function_of_dates(name: &str, lower: &str) -> Option<(usize, NumFn)> {
    if let Some(found) = crate::runtime::expr_ext::function_of_dates(lower) {
        return Some(found);
    }
    if FN_PACK_NAMES.contains(&lower) {
        return pack_date_value(lower).map(|value| (1, value));
    }
    let f = rustata_mata::MataReal::date_function(name)?;
    (f.texts.0 == 0).then_some((f.numbers, f.value))
}

/// `reldif(x, y)`: 0 for two equal missing values.
pub(crate) fn reldif(x: &[StataNum]) -> StataNum {
    match (x[0], x[1]) {
        (StataNum::Finite(x), StataNum::Finite(y)) => {
            StataNum::from_f64((x - y).abs() / (y.abs() + 1.0))
        }
        (StataNum::Missing(a), StataNum::Missing(b)) if a == b => StataNum::Finite(0.0),
        _ => StataNum::Missing(StataMissing::Dot),
    }
}

/// Whether the cuts of `irecode()` and `recode()` rise. Equal cuts are fine (black-box), and a
/// missing value is above every number.
fn cuts_rise(cuts: &[StataNum]) -> bool {
    let rise = |pair: &[StataNum]| cmp_stata_num(pair[0], pair[1]).is_le();
    cuts.windows(2).all(rise)
}

/// `irecode(x, cut, ...)`: how many of the cuts are below `x`.
pub(crate) fn irecode(numbers: &[StataNum]) -> StataNum {
    match numbers {
        [StataNum::Finite(x), cuts @ ..] if cuts_rise(cuts) => {
            let below = cuts.iter().filter_map(|cut| cut.finite());
            StataNum::Finite(below.filter(|cut| x > cut).count() as f64)
        }
        _ => StataNum::Missing(StataMissing::Dot),
    }
}

/// `recode(x, cut, ...)`: the first cut that is not below `x`, or else the last one.
pub(crate) fn recode(numbers: &[StataNum]) -> StataNum {
    let [x, cuts @ .., last] = numbers else {
        return StataNum::Missing(StataMissing::Dot);
    };
    if x.is_missing() {
        return *x;
    }
    if !cuts_rise(&numbers[1..]) {
        return StataNum::Missing(StataMissing::Dot);
    }
    let first = cuts.iter().find(|&&cut| cmp_stata_num(*x, cut).is_le());
    *first.unwrap_or(last)
}

/// `chop(x, tolerance)`: the integer that is nearer to `x` than the tolerance, or else `x`.
pub(crate) fn chop(numbers: &[StataNum]) -> StataNum {
    match (numbers[0], numbers[1]) {
        (StataNum::Finite(x), StataNum::Finite(tolerance)) if tolerance >= 0.0 => {
            let integer = (x + 0.5).floor();
            let near = (x - integer).abs() < tolerance;
            StataNum::from_f64(if near { integer } else { x })
        }
        (missing @ StataNum::Missing(_), _) => missing,
        _ => StataNum::Missing(StataMissing::Dot),
    }
}

/// How many patterns `ustrregexra()` keeps compiled: enough for the calls nested in one expression.
const RECENT_REGEX_SLOTS: usize = 8;

/// The patterns `ustrregexra()` used last. Not the larger cache of `ustrregexm()`: a pattern that
/// differs in every row would fill that one, which costs more time and memory than compiling again.
struct RecentRegex {
    /// Case flag, pattern and compiled form (`None` if invalid), newest first.
    kept: Vec<(bool, String, Option<regex::Regex>)>,
    /// Patterns compiled since one came back.
    misses: usize,
}

thread_local! {
    static RECENT_REGEX: RefCell<RecentRegex> =
        const { RefCell::new(RecentRegex { kept: Vec::new(), misses: 0 }) };
}

/// Call `apply` with the compiled `pattern`, or with `None` if it is invalid. A pattern outside the
/// bounded engine is refused and not kept.
fn with_recent_regex<T>(
    pattern: &str,
    nocase: bool,
    apply: impl FnOnce(Option<&regex::Regex>) -> T,
) -> Result<T, SessionError> {
    RECENT_REGEX.with_borrow_mut(|recent| {
        let RecentRegex { kept, misses } = recent;
        if let Some(pos) = kept.iter().position(|e| e.0 == nocase && e.1 == pattern) {
            kept[..=pos].rotate_right(1);
            *misses = 0;
            return Ok(apply(kept[0].2.as_ref()));
        }
        let re = regex_syntax::compile_unicode(pattern, nocase)?;
        // While no pattern comes back, keeping them only costs time: the next one is built in cold
        // memory. Then keep 16 of every 256, enough to notice when patterns start to repeat.
        let keep = *misses % 256 < 2 * RECENT_REGEX_SLOTS;
        *misses += 1;
        kept.truncate(if keep { RECENT_REGEX_SLOTS - 1 } else { 0 });
        let out = apply(re.as_ref());
        if keep {
            kept.insert(0, (nocase, pattern.to_string(), re));
        }
        Ok(out)
    })
}

/// `ln|Gamma(x)|`; missing at the poles (`x = 0, -1, -2, ...`).
pub(crate) fn ln_abs_gamma(x: f64) -> Option<f64> {
    use statrs::function::gamma::ln_gamma;
    if x > 0.0 {
        return Some(ln_gamma(x));
    }
    if x == x.floor() {
        return None;
    }
    let s = (std::f64::consts::PI * x).sin().abs();
    Some(std::f64::consts::PI.ln() - s.ln() - ln_gamma(1.0 - x))
}

// ===========================================================================
// Random variates
// ===========================================================================

fn raw_draw(session: &StataSession) -> Result<u64, SessionError> {
    session
        .rng_raw_u64()
        .ok_or_else(|| SessionError::not_implemented(random::NO_DRAWS))
}

fn uniform(session: &StataSession) -> Result<f64, SessionError> {
    crate::runtime::expr::checked_draw(session.rng_uniform())
}

impl random::Source for &StataSession {
    type Error = SessionError;

    fn uniform(&mut self) -> Result<f64, SessionError> {
        uniform(self)
    }

    fn normal(&mut self) -> Result<f64, SessionError> {
        crate::runtime::expr::checked_draw(self.rng_normal())
    }
}

/// `rgamma(a, b)` and the like, or `None` when `name` is no such function.
fn random_variate(
    mut session: &StataSession,
    name: &str,
    vals: &[StataValue],
) -> Option<Result<StataValue, SessionError>> {
    let (least, most) = random::parameters(name)?;
    let mut draw = || {
        arity(name, vals, least, most)?;
        let mut parameters = [f64::NAN; 3];
        for (parameter, val) in parameters.iter_mut().zip(vals) {
            *parameter = opt_num(val)?.unwrap_or(f64::NAN);
        }
        let mut x = [f64::NAN];
        random::fill(name, &parameters[..vals.len()], &mut x, &mut session)?;
        Ok(if x[0].is_nan() { sysmiss() } else { num(x[0]) })
    };
    Some(draw())
}

/// Whether the function `name`, in any letter case, draws random numbers.
pub(crate) fn is_random_function(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    matches!(
        name.as_str(),
        "uniform" | "runiform" | "runiformint" | "rnormal"
    ) || random::parameters(&name).is_some()
}

/// `runiformint(a, b)` (`None` when the range is empty) from the 64-bit integers of `draw`.
pub(crate) fn runiformint<E>(
    a: f64,
    b: f64,
    mut draw: impl FnMut() -> Result<u64, E>,
) -> Result<Option<f64>, E> {
    let n = (b - a).floor() + 1.0;
    if !n.is_finite() || n < 1.0 {
        return Ok(None);
    }
    if n == 1.0 {
        return Ok(Some(a));
    }
    if n > 2f64.powi(53) {
        return Ok(None);
    }
    let mut k = 0u32;
    while 2f64.powi(k as i32) < n {
        k += 1;
    }
    loop {
        let r = (draw()? >> (64 - k)) as f64;
        if r < n {
            return Ok(Some(a + r));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ustrregexra_compiles_a_pattern_once_and_keeps_its_rules() {
        let session = StataSession::new(std::env::temp_dir());
        let all = |args: [&str; 3], nocase: Option<StataNum>| {
            let mut vals: Vec<StataValue> =
                args.iter().map(|a| StataValue::Str((*a).into())).collect();
            vals.extend(nocase.map(StataValue::Numeric));
            eval_fn_pack(&session, "ustrregexra", "ustrregexra", &vals)
                .expect("in the pack")
                .map(|v| match v {
                    StataValue::Str(s) => s,
                    other => panic!("{other:?}"),
                })
        };
        let kept = || -> Vec<String> {
            RECENT_REGEX.with_borrow(|recent| recent.kept.iter().map(|e| e.1.clone()).collect())
        };
        let on = Some(StataNum::Finite(1.0));
        let missing = Some(StataNum::Missing(StataMissing::Dot));

        // Letter case is part of the key, and a missing 4th argument counts as true.
        assert_eq!(all(["abAB", "[^b]", "-"], None).unwrap(), "-b--");
        assert_eq!(all(["abAB", "[^b]", "-"], on).unwrap(), "-b-B");
        assert_eq!(all(["abAB", "[^b]", "-"], missing).unwrap(), "-b-B");
        // An invalid pattern gives "", an unsupported one is refused, each time.
        for _ in 0..2 {
            assert_eq!(all(["ab", "a(", "-"], None).unwrap(), "");
            assert_eq!(all(["ab", "a(?=b)", "-"], None).unwrap_err().rc(), 199);
            assert_eq!(all(["ab", "a", "-"], None).unwrap(), "-b");
        }
        assert_eq!(kept(), ["a", "a(", "[^b]", "[^b]"]);

        // The second call for a pattern takes the kept one: put another in its place to see it.
        RECENT_REGEX.with_borrow_mut(|recent| recent.kept[0].2 = regex::Regex::new("b").ok());
        assert_eq!(all(["ab", "a", "-"], None).unwrap(), "a-");

        // Different patterns push the oldest out, and one in use stays.
        let row = |i: usize| {
            let (text, pattern) = (i.to_string(), format!("^{i}$"));
            assert_eq!(all([&text, &pattern, "x"], None).unwrap(), "x");
        };
        for i in 0..100 {
            row(i);
            assert_eq!(all(["ab", "a", "-"], None).unwrap(), "a-");
            assert!(kept().len() <= RECENT_REGEX_SLOTS);
        }
        assert_eq!(kept()[..3], ["a", "^99$", "^98$"]);
        // While no pattern comes back none is kept, but six in turn are found again.
        (100..200).for_each(row);
        assert!(kept().is_empty());
        (0..300).for_each(|i| row(i % 6));
        assert!((0..6).all(|i| kept().contains(&format!("^{i}$"))));
    }
}
