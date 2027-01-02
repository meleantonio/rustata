//! Extended expression functions (string, date, and bounded-regex functions) plus the Stata
//! numeric/date display-format renderer they share with `import excel` / `export excel`.
//!
//! `runtime::expr::eval_expr` forwards every function name it does not implement itself to
//! [`eval_ext_function`]. Implementations receive the parsed argument expressions, their
//! already-evaluated values, the active observation row, and the session — whose regex-capture
//! state ([`StataSession::last_regex_captures`] / [`StataSession::set_last_regex_captures`]) lets
//! `regexm()`-family matches record capture groups that a later `regexs(n)` reads.
//!
//! Regex support is deliberately bounded: lookaround (`(?=`, `(?!`, `(?<=`, `(?<!`) and
//! backreferences (`\1`..`\9`, `\k<name>`) outside character classes are rejected with an
//! explicit `_rc = 199`.
//!
//! Function names this module does not implement still return an explicit `_rc = 199`.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use rustata_mata::stdlib::DateMask;

use crate::dataset::{MAX_STATA_DOUBLE, StataNum, StataValue};
use crate::runtime::expr::{AnyNumFn, BinaryOp, BoundNumExpr, Density, Expr, NumFn, SharedFn};
use crate::runtime::str_expr::BoundStrExpr;
use crate::runtime::str_expr::matches::{Engine, Pass, Pattern, RowTexts};
use crate::runtime::{regex_syntax, str_expr};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

/// Module path embedded in this module's `_rc = 199` diagnostics.
pub const STUB_MODULE: &str = "runtime::expr_ext";

/// First valid Stata date (`01jan0100`) in days since `01jan1960`.
pub const MIN_STATA_DATE: i64 = -679_350;
/// Last valid Stata date (`31dec9999`) in days since `01jan1960`.
pub const MAX_STATA_DATE: i64 = 2_936_549;
/// Milliseconds per day (`%tc` unit).
pub const MS_PER_DAY: f64 = 86_400_000.0;

/// The present name of `norm()`, `normd()` and `normden()`, which black-box Stata 19.5 knows only
/// below version 10.
pub(super) fn old_function_name(session: &StataSession, name: &str) -> Option<&'static str> {
    let present = match name {
        "norm" => "normal",
        "normd" | "normden" => "normalden",
        _ => return None,
    };
    (session.version_num() < 10.0).then_some(present)
}

/// Whether the command `body` reads the dates in its `if` and its expressions by its own version.
/// All others follow the caller. Black-box Stata 19.5 under `version 9`, with every native command
/// that takes one of them and with the community commands. Stata has no `ivreghdfe` there, and
/// `ereplace` mixes both rules: they keep to the present one. `predict`, `frame` and two
/// subcommands of `mi` know it themselves, see [`StataSession::with_own_dates`].
pub(super) fn reads_own_dates(session: &StataSession, body: &str) -> bool {
    let (word, rest) = super::split_command_word(body);
    let own = match word {
        "export" | "levelsof" | "margins" | "misstable" | "putdocx" | "putexcel" | "putmata" => {
            true
        }
        "areg" | "bsqreg" | "fracreg" | "gmm" | "ivregress" | "lpoly" | "qreg" | "sem" => true,
        "melogit" | "menbreg" | "meologit" | "meoprobit" | "mepoisson" | "metobit" => true,
        "tnbreg" | "xtmelogit" | "xtologit" | "teffects" | "meta" => true,
        "esize" | "pwmean" | "sktest" | "xtunitroot" => true,
        "binscatter" | "cem" | "ereplace" | "ivreghdfe" | "unique" => true,
        "rdbwselect" | "rdplot" | "rdrobust" => true,
        "egen" | "gegen" => {
            let function = rest.split_once('=').map_or("", |(_, call)| call);
            let function = function.split('(').next().unwrap_or_default().trim();
            !follows_caller(function) && (word, function) != ("egen", "mode")
        }
        _ => crate::commands::gtools::is_gtools_command(word),
    };
    own && session.program(word).is_none()
}

/// Whether the function of `egen` reads the dates in `if` by the version of the caller.
fn follows_caller(function: &str) -> bool {
    matches!(
        function,
        "anyvalue"
            | "concat"
            | "cut"
            | "seq"
            | "rowfirst"
            | "rowlast"
            | "rowmax"
            | "rowmean"
            | "rowmin"
            | "rowmiss"
            | "rownonmiss"
            | "rowsd"
            | "rowtotal"
            | "rfirst"
            | "rlast"
            | "rmax"
            | "rmean"
            | "rmin"
            | "rmiss"
            | "robs"
            | "rsd"
            | "rsum"
    )
}

/// Takes a mask apart; `None` if no text fits it.
pub(super) type NewMask = fn(&[u8]) -> Option<DateMask>;

/// What reads the masks of `date()` and `daily()` under the present version.
pub(super) fn date_mask(session: &StataSession) -> NewMask {
    if session.has_old_dates() {
        DateMask::old
    } else {
        DateMask::new
    }
}

/// Whether `name()` of `count` arguments can mean something else in the next pass of a loop, though
/// the variables are the same: under another `version`, see [`old_function_name`], [`date_mask`]
/// and [`distribution`], or after another `tsset`, see [`compile_time_range`].
pub(super) fn depends_on_version(name: &str, count: usize) -> bool {
    match name.to_ascii_lowercase().as_str() {
        "norm" | "normd" | "normden" | "date" | "daily" | "tin" | "twithin" => true,
        "normalden" | "lnnormalden" => count == 2,
        _ => false,
    }
}

/// Evaluate an extended function call not handled by the core expression evaluator.
pub fn eval_ext_function(
    session: &StataSession,
    name: &str,
    args: &[Expr],
    vals: &[StataValue],
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    // Matrix scalar functions are case-sensitive in Stata (`ROWSOF(M)` is an unknown function).
    match name {
        "rowsof" => return fn_matrix_dim(session, name, args, vals, true),
        "colsof" => return fn_matrix_dim(session, name, args, vals, false),
        "el" => return fn_matrix_el(session, args, vals),
        "rownumb" => return fn_matrix_numb(session, name, args, vals, true),
        "colnumb" => return fn_matrix_numb(session, name, args, vals, false),
        "trace" => return fn_matrix_trace(session, args, vals),
        "det" => return fn_matrix_det(session, args, vals),
        "issymmetric" => return fn_matrix_issymmetric(session, args, vals),
        "matmissing" => return fn_matrix_matmissing(session, args, vals),
        "diag0cnt" => {
            check_arity(name, vals, 1, 1)?;
            let m = resolve_matrix_arg(session, &args[0], &vals[0], true, false)?;
            return Ok(fn_matrix_diag0cnt_from(m));
        }
        "mreldif" => return fn_matrix_mreldif(session, args, vals),
        // Names a matrix for `el()` and the like, see `resolve_matrix_arg()`.
        "__stata_r" => return Ok(sysmiss()),
        "autocode" => return fn_autocode(vals),
        "hypergeometricp" => return fn_hypergeometric(name, vals, false),
        "hypergeometric" => return fn_hypergeometric(name, vals, true),
        _ => {}
    }
    let name = old_function_name(session, name).unwrap_or(name);
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "norm" | "normd" | "normden" => {
            let message = format!("unknown function {name}()");
            Err(SessionError::runtime(133, message))
        }
        "real" => fn_real(vals),
        "string" | "strofreal" => fn_string(&lower, vals),
        "subinstr" => fn_subinstr(vals),
        "word" => fn_word(vals),
        "wordcount" => fn_wordcount(vals),
        "strltrim" | "ltrim" => fn_trim_side(&lower, vals, true),
        "strrtrim" | "rtrim" => fn_trim_side(&lower, vals, false),
        "stritrim" | "itrim" => fn_stritrim(&lower, vals),
        "usubstr" => fn_usubstr(vals),
        "ustrlen" => fn_ustrlen(vals),
        "fmtwidth" => fn_fmtwidth(vals),
        "date" | "daily" => fn_date(session, &lower, vals),
        "monthly" => fn_monthly(vals),
        "quarterly" => fn_quarterly(vals),
        "float" => fn_float(vals),
        "mdy" | "year" | "month" | "day" | "dow" | "qofd" | "yq" | "ym" => {
            fn_date_value(&lower, vals)
        }
        "regexm" => fn_regexm(session, &lower, vals, row, false),
        "ustrregexm" => fn_regexm(session, &lower, vals, row, true),
        "regexr" => fn_regexr(vals),
        "ustrregexrf" => fn_ustrregexrf(vals),
        "regexs" | "ustrregexs" => fn_regexs(session, &lower, vals, row),
        "sum" => fn_running_sum(session, args, vals, row),
        "replay" => {
            // 1 when the program was invoked without arguments other than options: its
            // `0` (the command line after the program name) is empty or starts with a comma.
            check_arity("replay", vals, 0, 0)?;
            let line = session.local_macro("0").unwrap_or("").trim_start();
            Ok(num_value(f64::from(u8::from(
                line.is_empty() || line.starts_with(','),
            ))))
        }
        "_result" => fn_legacy_result(session, vals),
        "char" | "uchar" | "abbrev" | "strreverse" | "ustrreverse" | "reverse" => {
            str_expr::made(&lower, vals)
        }
        "normal" | "normprob" | "invnormal" | "invnorm" | "normalden" | "lnnormalden"
        | "lnnormal" | "ttail" | "tprob" | "invttail" | "invt" | "t" | "f" | "fden" | "ftail"
        | "fprob" | "invf" | "invftail" | "chi2" | "chi2tail" | "chiprob" | "invchi2"
        | "invchi2tail" | "invchi" | "binormal" | "binorm" => {
            fn_distribution(&lower, vals, session.version_num())
        }
        "tin" | "twithin" => fn_tin_twithin(session, &lower, vals, row),
        "ustrunescape" => fn_ustrunescape(vals),
        "maxbyte" | "minbyte" | "maxint" | "minint" | "maxlong" | "minlong" | "maxfloat"
        | "minfloat" | "maxdouble" | "mindouble" | "epsdouble" | "epsfloat" | "smallestdouble" => {
            fn_limit(&lower, vals)
        }
        _ => (crate::expr::eval_fn_pack(session, name, &lower, vals))
            .or_else(|| fn_table(name, vals))
            .unwrap_or_else(|| {
                Err(SessionError::not_implemented(format!(
                    "function {name}() (not implemented in {STUB_MODULE}::eval_ext_function)"
                )))
            }),
    }
}

// ===========================================================================
// Argument helpers
// ===========================================================================

fn check_arity(
    name: &str,
    vals: &[StataValue],
    min: usize,
    max: usize,
) -> Result<(), SessionError> {
    if vals.len() < min || vals.len() > max {
        let expected = if min == max {
            format!("{min}")
        } else {
            format!("{min} to {max}")
        };
        return Err(SessionError::syntax(format!(
            "{name}() requires {expected} argument(s)"
        )));
    }
    Ok(())
}

fn str_arg(val: &StataValue) -> Result<&[u8], SessionError> {
    val.as_bytes_if_string()
        .ok_or_else(|| SessionError::type_mismatch("type mismatch"))
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn str_value(bytes: Vec<u8>) -> StataValue {
    match String::from_utf8(bytes) {
        Ok(s) => StataValue::Str(s),
        Err(err) => StataValue::StrBytes(err.into_bytes()),
    }
}

fn num_value(x: f64) -> StataValue {
    StataValue::Numeric(StataNum::from_f64(x))
}

fn sysmiss() -> StataValue {
    StataValue::Numeric(StataNum::Missing(StataMissing::Dot))
}

// ===========================================================================
// Matrix scalar functions
// ===========================================================================

fn check_arg_count(name: &str, len: usize, min: usize, max: usize) -> Result<(), SessionError> {
    if len < min || len > max {
        let expected = if min == max {
            format!("{min}")
        } else {
            format!("{min} to {max}")
        };
        return Err(SessionError::syntax(format!(
            "{name}() requires {expected} argument(s)"
        )));
    }
    Ok(())
}

/// Whether `expr` (a compound unary/binary expression) references a matrix name or returned
/// matrix (`M + M`, `-M`, `e(b) + e(b)`), which Stata rejects in scalar matrix functions with
/// `r(509)` rather than evaluating as variable arithmetic.
fn expr_references_matrix(session: &StataSession, expr: &Expr) -> bool {
    match expr {
        Expr::Ident(name) => {
            !matches!(name.as_str(), "_pi" | "_rc" | "_cons" | "_n" | "_N")
                && session.matrix(name).is_some()
        }
        Expr::Call { name, args } if matches!(name.as_str(), "e" | "r") && args.len() == 1 => {
            if let Expr::Ident(mat_name) = &args[0] {
                let store = if name == "e" {
                    session.e_returns()
                } else {
                    session.r_returns()
                };
                store.get_matrix(mat_name).is_some()
            } else {
                false
            }
        }
        Expr::Unary { expr, .. } => expr_references_matrix(session, expr),
        Expr::Binary { left, right, .. } => {
            expr_references_matrix(session, left) || expr_references_matrix(session, right)
        }
        _ => false,
    }
}

fn needs_lazy_matrix_arg(session: &StataSession, expr: &Expr) -> bool {
    match expr {
        Expr::Ident(name) => {
            !matches!(name.as_str(), "_pi" | "_rc" | "_cons" | "_n" | "_N")
                && session.matrix(name).is_some()
        }
        Expr::Unary { .. } | Expr::Binary { .. } => expr_references_matrix(session, expr),
        _ => false,
    }
}

/// Pre-argument hook called from [`crate::expr::eval_before_args`] so bare matrix identifiers
/// (including tempname matrices and matrices that share a name with a variable or scalar) and
/// matrix-operator expressions (`rowsof(M + M)`) are resolved before `runtime::expr` eagerly
/// evaluates arguments in non-rewritten contexts (`while`, nested calls like
/// `el(M, 1, colnumb(M, "b"))`, `_assert`, `.t.row`).
///
/// Returns `Ok(None)` when no matrix-position argument requires lazy handling so ordinary string
/// expressions, dataset variables (e.g. row-scoped `el(strvar, i, 1)`), and case-sensitive
/// unknown-function checks still pass through `eval_ext_function` with the active `row` and
/// original function-name casing.
pub(crate) fn eval_matrix_fn_before_args(
    session: &StataSession,
    lower: &str,
    args: &[Expr],
) -> Result<Option<StataValue>, SessionError> {
    let intercept = match lower {
        "rowsof" | "colsof" | "el" | "rownumb" | "colnumb" | "trace" | "det" | "issymmetric"
        | "matmissing" | "diag0cnt" => args
            .first()
            .is_some_and(|arg| needs_lazy_matrix_arg(session, arg)),
        "mreldif" => {
            args.first()
                .is_some_and(|arg| needs_lazy_matrix_arg(session, arg))
                || args
                    .get(1)
                    .is_some_and(|arg| needs_lazy_matrix_arg(session, arg))
        }
        _ => false,
    };
    if !intercept {
        return Ok(None);
    }

    let val = match lower {
        "rowsof" | "colsof" => {
            check_arg_count(lower, args.len(), 1, 1)?;
            let m = resolve_matrix_arg_lazy(session, &args[0], true, false)?;
            fn_matrix_dim_from(m, lower == "rowsof")
        }
        "el" => {
            check_arg_count("el", args.len(), 3, 3)?;
            let m = resolve_matrix_arg_lazy(session, &args[0], true, true)?;
            let r_val = super::expr::eval_expr(&args[1], session, None)?;
            let c_val = super::expr::eval_expr(&args[2], session, None)?;
            fn_matrix_el_from(m, &r_val, &c_val)?
        }
        "rownumb" | "colnumb" => {
            check_arg_count(lower, args.len(), 2, 2)?;
            let m = resolve_matrix_arg_lazy(session, &args[0], true, true)?;
            let q_val = super::expr::eval_expr(&args[1], session, None)?;
            fn_matrix_numb_from(m, &q_val, lower == "rownumb")?
        }
        "trace" => {
            check_arg_count("trace", args.len(), 1, 1)?;
            let m = resolve_matrix_arg_lazy(session, &args[0], true, false)?;
            fn_matrix_trace_from(m)
        }
        "det" => {
            check_arg_count("det", args.len(), 1, 1)?;
            let m = resolve_matrix_arg_lazy(session, &args[0], true, false)?;
            fn_matrix_det_from(m)
        }
        "issymmetric" => {
            check_arg_count("issymmetric", args.len(), 1, 1)?;
            let m = resolve_matrix_arg_lazy(session, &args[0], true, false)?;
            fn_matrix_issymmetric_from(m)
        }
        "matmissing" => {
            check_arg_count("matmissing", args.len(), 1, 1)?;
            let m = resolve_matrix_arg_lazy(session, &args[0], true, false)?;
            fn_matrix_matmissing_from(m)
        }
        "diag0cnt" => {
            check_arg_count(lower, args.len(), 1, 1)?;
            fn_matrix_diag0cnt_from(resolve_matrix_arg_lazy(session, &args[0], true, false)?)
        }
        "mreldif" => {
            check_arg_count("mreldif", args.len(), 2, 2)?;
            let a = resolve_matrix_arg_lazy(session, &args[0], false, false)?;
            let b = resolve_matrix_arg_lazy(session, &args[1], false, false)?;
            fn_matrix_mreldif_from(a, b)
        }
        _ => return Ok(None),
    };
    Ok(Some(val))
}

fn resolve_matrix_arg_lazy<'a>(
    session: &'a StataSession,
    expr: &Expr,
    allow_string: bool,
    allow_dataset_var: bool,
) -> Result<Option<&'a StataMatrix>, SessionError> {
    if matches!(expr, Expr::Unary { .. } | Expr::Binary { .. })
        && expr_references_matrix(session, expr)
    {
        return Err(SessionError::runtime(
            509,
            "matrix operators that return matrices not allowed in this context",
        ));
    }
    if let Expr::Ident(ident) = expr
        && !matches!(ident.as_str(), "_pi" | "_rc" | "_cons" | "_n" | "_N")
        && let Some(m) = session.matrix(ident)
    {
        return Ok(Some(m));
    }
    let val = super::expr::eval_expr(expr, session, None)?;
    resolve_matrix_arg(session, expr, &val, allow_string, allow_dataset_var)
}

/// Resolve a matrix argument for Stata's matrix scalar functions (`rowsof()`, `colsof()`, `el()`,
/// `rownumb()`, `colnumb()`, `trace()`, `det()`, `issymmetric()`, `matmissing()`, `mreldif()`).
///
/// Black-box verified against StataNow/SE 19.5:
/// - `e(name)` / `r(name)` / `return(name)` of a returned matrix resolves that matrix directly; if the
///   entry is a macro string (and `allow_string`), its exact text names a user matrix (missing
///   name -> `Ok(None)` -> `.`); if it is a scalar or nonexistent -> `r(109)` type mismatch.
/// - Bare identifier `M` checks built-in numeric symbols (`_pi`, `_rc`, `_n`, `_N`, `_cons` ->
///   `r(109)`), then `session.matrix(M)`, then `session.scalar(M)` (string scalar names a user
///   matrix when `allow_string`; numeric scalar -> `r(109)`). For `el`/`rownumb`/`colnumb`
///   (`allow_dataset_var = true`), dataset variables act as ordinary string expressions (string
///   var names a matrix; numeric var -> `r(109)`); for the remaining seven functions
///   (`allow_dataset_var = false`), dataset-only variables are rejected with `r(111)`.
/// - Any other expression rejects embedded dataset-variable references with `r(111)` when
///   `!allow_dataset_var`, resolves string values via exact (untrimmed) `session.matrix(s)` lookup
///   when `allow_string` (`Ok(None)` -> `.` if not found; `"e(b)"` / `"r(table)"` are not special
///   in string form), and rejects numeric values (or string values when `!allow_string`, i.e.
///   `mreldif()`) with `r(109)`.
fn resolve_matrix_arg<'a>(
    session: &'a StataSession,
    expr: &Expr,
    val: &StataValue,
    allow_string: bool,
    allow_dataset_var: bool,
) -> Result<Option<&'a StataMatrix>, SessionError> {
    let lookup_str_matrix = |bytes: &[u8]| -> Option<&'a StataMatrix> {
        std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| session.matrix(s))
    };

    // A matrix `r(name)` that was there when the command started, but that the command may have
    // replaced since (`by g: count if r(table)[1, k] < 3`): its elements are then missing.
    if let Expr::Call { name, args } = expr
        && name == "__stata_r"
        && let [Expr::Str(mat_name)] = args.as_slice()
    {
        return Ok(session.r_returns().get_matrix(mat_name));
    }

    let returned = match expr {
        Expr::Call { name, args } => match (name.as_str(), args.as_slice()) {
            ("e", [Expr::Ident(name)]) => Some((Some(session.e_returns()), name.as_str())),
            ("r", [Expr::Ident(name)]) => Some((Some(session.r_returns()), name.as_str())),
            ("return", args) => super::expr::pending_result_name(args)
                .map(|name| (session.pending_r_returns(), name)),
            _ => None,
        },
        _ => None,
    };
    if let Some((store, mat_name)) = returned {
        if let Some(m) = store.and_then(|store| store.get_matrix(mat_name)) {
            return Ok(Some(m));
        }
        if allow_string && let Some(bytes) = val.as_bytes_if_string() {
            return Ok(lookup_str_matrix(bytes));
        }
        return Err(SessionError::type_mismatch("type mismatch"));
    }

    if let Expr::Ident(ident) = expr {
        if matches!(ident.as_str(), "_pi" | "_rc" | "_cons" | "_n" | "_N") {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
        if let Some(m) = session.matrix(ident) {
            return Ok(Some(m));
        }
        if let Some(sca) = session.scalar(ident) {
            if allow_string && let StataScalar::String(txt) = sca {
                let decoded = crate::byte_text::text_to_value(txt.clone());
                let bytes = decoded.as_bytes_if_string().unwrap_or_default();
                return Ok(lookup_str_matrix(bytes));
            }
            return Err(SessionError::type_mismatch("type mismatch"));
        }
        if allow_dataset_var {
            if allow_string && let Some(bytes) = val.as_bytes_if_string() {
                return Ok(lookup_str_matrix(bytes));
            }
            return Err(SessionError::type_mismatch("type mismatch"));
        }
        return Err(SessionError::runtime(
            111,
            format!("matrix {ident} not found"),
        ));
    }

    if !allow_dataset_var && let Some(var_name) = find_dataset_var_ref(session, expr) {
        return Err(SessionError::runtime(111, format!("{var_name} not found")));
    }

    if allow_string && let Some(bytes) = val.as_bytes_if_string() {
        return Ok(lookup_str_matrix(bytes));
    }
    Err(SessionError::type_mismatch("type mismatch"))
}

fn find_dataset_var_ref(session: &StataSession, expr: &Expr) -> Option<String> {
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => None,
        Expr::TsVar { var, .. } => Some(var.clone()),
        Expr::Subscript { name, .. } => Some(name.clone()),
        Expr::Ident(name) => {
            if matches!(name.as_str(), "_pi" | "_rc" | "_cons" | "_n" | "_N")
                || session.scalar(name).is_some()
                || session.matrix(name).is_some()
            {
                return None;
            }
            let ds = session.dataset();
            if ds.variable(name).is_some()
                || (crate::commands::varabbrev_enabled()
                    && !name.is_empty()
                    && ds.variables().iter().any(|v| v.name.starts_with(name)))
            {
                Some(name.clone())
            } else {
                None
            }
        }
        Expr::Unary { expr, .. } => find_dataset_var_ref(session, expr),
        Expr::Binary { left, right, .. } => {
            find_dataset_var_ref(session, left).or_else(|| find_dataset_var_ref(session, right))
        }
        Expr::Call { name, args } => {
            if matches!(
                name.to_ascii_lowercase().as_str(),
                "r" | "e" | "s" | "c" | "scalar" | "has_eprop"
            ) {
                return None;
            }
            args.iter()
                .find_map(|arg| find_dataset_var_ref(session, arg))
        }
    }
}

fn fn_matrix_dim_from(m: Option<&StataMatrix>, is_rows: bool) -> StataValue {
    let Some(m) = m else {
        return sysmiss();
    };
    let dim = if is_rows { m.rows } else { m.cols };
    num_value(dim as f64)
}

fn fn_matrix_dim(
    session: &StataSession,
    name: &str,
    args: &[Expr],
    vals: &[StataValue],
    is_rows: bool,
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 1, 1)?;
    let m = resolve_matrix_arg(session, &args[0], &vals[0], true, false)?;
    Ok(fn_matrix_dim_from(m, is_rows))
}

/// The matrix that `el()` finds by its argument `expr`, if it is the same one in every row.
pub(super) fn constant_matrix_arg<'a>(
    session: &'a StataSession,
    expr: &Expr,
) -> Option<&'a StataMatrix> {
    let is_constant = match expr {
        Expr::Str(_) => true,
        Expr::Call { name, args } => {
            matches!(name.as_str(), "e" | "r" | "__stata_r") && args.len() == 1
        }
        _ => false,
    };
    let value = is_constant.then(|| super::expr::eval_expr(expr, session, None))?;
    resolve_matrix_arg(session, expr, &value.ok()?, true, true).ok()?
}

fn fn_matrix_el_from(
    m: Option<&StataMatrix>,
    r_val: &StataValue,
    c_val: &StataValue,
) -> Result<StataValue, SessionError> {
    let r_num = r_val.as_num()?;
    let c_num = c_val.as_num()?;
    let Some(m) = m else {
        return Ok(sysmiss());
    };
    let (StataNum::Finite(r), StataNum::Finite(c)) = (r_num, c_num) else {
        return Ok(sysmiss());
    };
    let (rt, ct) = (r.trunc(), c.trunc());
    if rt < 1.0 || ct < 1.0 || rt > m.rows as f64 || ct > m.cols as f64 {
        return Ok(sysmiss());
    }
    let idx = (rt as usize - 1) * m.cols + (ct as usize - 1);
    Ok(match m.values[idx] {
        MatrixCell::Finite(v) => num_value(v),
        MatrixCell::Missing(tag) => StataValue::Numeric(StataNum::Missing(tag)),
    })
}

fn fn_matrix_el(
    session: &StataSession,
    args: &[Expr],
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity("el", vals, 3, 3)?;
    let m = resolve_matrix_arg(session, &args[0], &vals[0], true, true)?;
    fn_matrix_el_from(m, &vals[1], &vals[2])
}

/// Resolve a `rownumb()`/`colnumb()` query against matrix stripes by delegating directly to the
/// shared canonical stripe matcher [`crate::estimation::postest::find_coef_in_stripes`].
fn lookup_matrix_stripe(stripes: &[(String, String)], query: &str) -> Option<usize> {
    let trimmed = query.trim_start();
    if trimmed.is_empty() {
        return (!stripes.is_empty()).then_some(0);
    }
    let opts = crate::estimation::postest::CoefLookupOpts {
        default_first_eq_only: false,
        allow_abbrev: true,
        strict_omit: true,
    };
    if let Some((eq, nm)) = trimmed.split_once(':') {
        let nm = nm.trim_start();
        if nm.is_empty() {
            if let Some(rest) = eq.strip_prefix('#') {
                let n: usize = rest.parse().ok()?;
                let mut eqs: Vec<&str> = Vec::new();
                for (se, _) in stripes {
                    if !eqs.contains(&se.as_str()) {
                        eqs.push(se);
                    }
                }
                let target = *eqs.get(n.checked_sub(1)?)?;
                return stripes.iter().position(|(se, _)| se == target);
            }
            let want_eq = if eq == "_" { "" } else { eq };
            return stripes.iter().position(|(se, _)| {
                let se_norm = if se == "_" { "" } else { se.as_str() };
                se_norm == want_eq
            });
        }
        if nm.ends_with(char::is_whitespace) {
            return None;
        }
        let eq_arg = if eq.is_empty() { "_" } else { eq };
        crate::estimation::postest::find_coef_in_stripes(stripes, Some(eq_arg), nm, opts)
    } else {
        if trimmed.ends_with(char::is_whitespace) {
            return None;
        }
        crate::estimation::postest::find_coef_in_stripes(stripes, None, trimmed, opts)
    }
}

fn fn_matrix_numb_from(
    m: Option<&StataMatrix>,
    query_val: &StataValue,
    is_row: bool,
) -> Result<StataValue, SessionError> {
    let query = lossy(str_arg(query_val)?);
    let Some(m) = m else {
        return Ok(sysmiss());
    };
    let stripes = if is_row {
        &m.row_stripes
    } else {
        &m.col_stripes
    };
    let found = lookup_matrix_stripe(stripes, &query);
    Ok(found.map_or_else(sysmiss, |idx| num_value((idx + 1) as f64)))
}

fn fn_matrix_numb(
    session: &StataSession,
    name: &str,
    args: &[Expr],
    vals: &[StataValue],
    is_row: bool,
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 2, 2)?;
    let _ = str_arg(&vals[1])?;
    let m = resolve_matrix_arg(session, &args[0], &vals[0], true, true)?;
    fn_matrix_numb_from(m, &vals[1], is_row)
}

fn fn_matrix_trace_from(m: Option<&StataMatrix>) -> StataValue {
    let Some(m) = m else {
        return sysmiss();
    };
    if m.rows != m.cols {
        return sysmiss();
    }
    let mut sum = 0.0;
    for i in 0..m.rows {
        match m.values[i * m.cols + i] {
            MatrixCell::Finite(v) if v.is_finite() => sum += v,
            _ => return sysmiss(),
        }
    }
    num_value(sum)
}

fn fn_matrix_trace(
    session: &StataSession,
    args: &[Expr],
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity("trace", vals, 1, 1)?;
    let m = resolve_matrix_arg(session, &args[0], &vals[0], true, false)?;
    Ok(fn_matrix_trace_from(m))
}

fn fn_matrix_det_from(m: Option<&StataMatrix>) -> StataValue {
    let Some(m) = m else {
        return sysmiss();
    };
    if m.rows != m.cols || m.rows == 0 {
        return sysmiss();
    }
    let n = m.rows;
    let mut a = Vec::with_capacity(n * n);
    for cell in &m.values {
        match cell {
            MatrixCell::Finite(v) if v.is_finite() => a.push(*v),
            _ => return sysmiss(),
        }
    }
    let mut det = 1.0;
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| {
                a[x * n + col]
                    .abs()
                    .partial_cmp(&a[y * n + col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        if a[pivot * n + col] == 0.0 {
            return num_value(0.0);
        }
        if pivot != col {
            for j in 0..n {
                a.swap(pivot * n + j, col * n + j);
            }
            det = -det;
        }
        let p = a[col * n + col];
        det *= p;
        for r in col + 1..n {
            let f = a[r * n + col] / p;
            for j in col..n {
                a[r * n + j] -= f * a[col * n + j];
            }
        }
    }
    if det == 0.0 {
        det = 0.0;
    }
    num_value(det)
}

fn fn_matrix_det(
    session: &StataSession,
    args: &[Expr],
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity("det", vals, 1, 1)?;
    let m = resolve_matrix_arg(session, &args[0], &vals[0], true, false)?;
    Ok(fn_matrix_det_from(m))
}

fn fn_matrix_issymmetric_from(m: Option<&StataMatrix>) -> StataValue {
    let Some(m) = m else {
        return sysmiss();
    };
    if m.rows != m.cols {
        return num_value(0.0);
    }
    let n = m.rows;
    let sym = (0..n).all(|i| {
        (i + 1..n).all(|j| match (m.values[i * n + j], m.values[j * n + i]) {
            (MatrixCell::Finite(a), MatrixCell::Finite(b)) => a == b,
            (MatrixCell::Missing(a), MatrixCell::Missing(b)) => a == b,
            _ => false,
        })
    });
    num_value(f64::from(u8::from(sym)))
}

fn fn_matrix_issymmetric(
    session: &StataSession,
    args: &[Expr],
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity("issymmetric", vals, 1, 1)?;
    let m = resolve_matrix_arg(session, &args[0], &vals[0], true, false)?;
    Ok(fn_matrix_issymmetric_from(m))
}

fn fn_matrix_matmissing_from(m: Option<&StataMatrix>) -> StataValue {
    let Some(m) = m else {
        return sysmiss();
    };
    let has_missing = m.values.iter().any(|c| match c {
        MatrixCell::Missing(_) => true,
        MatrixCell::Finite(v) => !v.is_finite(),
    });
    num_value(f64::from(u8::from(has_missing)))
}

fn fn_matrix_matmissing(
    session: &StataSession,
    args: &[Expr],
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity("matmissing", vals, 1, 1)?;
    let m = resolve_matrix_arg(session, &args[0], &vals[0], true, false)?;
    Ok(fn_matrix_matmissing_from(m))
}

fn fn_matrix_diag0cnt_from(m: Option<&StataMatrix>) -> StataValue {
    let Some(m) = m.filter(|m| m.rows == m.cols) else {
        return sysmiss();
    };
    let diagonal = m.values.iter().step_by(m.cols + 1);
    let zeros = diagonal.filter(|v| matches!(v, MatrixCell::Finite(v) if *v == 0.0));
    num_value(zeros.count() as f64)
}

fn fn_matrix_mreldif_from(a: Option<&StataMatrix>, b: Option<&StataMatrix>) -> StataValue {
    let (Some(a), Some(b)) = (a, b) else {
        return sysmiss();
    };
    if a.rows != b.rows || a.cols != b.cols {
        return sysmiss();
    }
    let mut max_diff = 0.0f64;
    for (ca, cb) in a.values.iter().zip(&b.values) {
        match (ca, cb) {
            (MatrixCell::Missing(ta), MatrixCell::Missing(tb)) if ta == tb => {}
            (MatrixCell::Finite(va), MatrixCell::Finite(vb))
                if va.is_finite() && vb.is_finite() =>
            {
                let d = (va - vb).abs() / (vb.abs() + 1.0);
                if d > max_diff {
                    max_diff = d;
                }
            }
            _ => return sysmiss(),
        }
    }
    num_value(max_diff)
}

fn fn_matrix_mreldif(
    session: &StataSession,
    args: &[Expr],
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity("mreldif", vals, 2, 2)?;
    let a = resolve_matrix_arg(session, &args[0], &vals[0], false, false)?;
    let b = resolve_matrix_arg(session, &args[1], &vals[1], false, false)?;
    Ok(fn_matrix_mreldif_from(a, b))
}

// ===========================================================================
// String and conversion functions
// ===========================================================================

fn fn_real(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("real", vals, 1, 1)?;
    let bytes = str_arg(&vals[0])?;
    Ok(StataValue::Numeric(parse_stata_real(bytes)))
}

/// Parse a Stata hexadecimal floating-point literal (`[+-]?[01].<1..=13 hex>[Xx][+-]<1..=3 hex>`).
///
/// Matches StataNow/SE 19.5 black-box rules:
/// - Leading `0.` is accepted ONLY for exact zero `0.<zeros>X-3ff` (1..=13 zero digits).
/// - Leading `1.` has 1..=13 hex fractional digits left-aligned in the 52-bit mantissa and a signed
///   1..=3 hex-digit exponent in `0x000..=0x3ff`:
///   - `-3ff` produces IEEE-754 subnormals (`biased = 0`, including `0.0` for `1.0X-3ff`).
///   - `+3ff` with positive sign produces Stata missing values (`.` for mantissa `0`, `.a`..`.z`
///     for `0x001..=0x01a` in the top 12 mantissa bits); with explicit negative sign (as in
///     `real("-1.0000000000000X+3ff")`), produces the finite negative IEEE-754 double.
pub(crate) fn parse_stata_hex_float(s: &str, allow_sign: bool) -> Option<StataNum> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut negative = false;
    if allow_sign && i < b.len() && matches!(b[i], b'+' | b'-') {
        negative = b[i] == b'-';
        i += 1;
    }
    let lead = *b.get(i)?;
    if !matches!(lead, b'0' | b'1') {
        return None;
    }
    i += 1;
    if b.get(i) != Some(&b'.') {
        return None;
    }
    i += 1;
    let frac_start = i;
    while i < b.len() && b[i].is_ascii_hexdigit() {
        i += 1;
    }
    let frac = &b[frac_start..i];
    if frac.is_empty() || frac.len() > 13 {
        return None;
    }
    if !matches!(b.get(i), Some(b'X' | b'x')) {
        return None;
    }
    i += 1;
    let exp_neg = match b.get(i)? {
        b'+' => false,
        b'-' => true,
        _ => return None,
    };
    i += 1;
    let exp_start = i;
    while i < b.len() && b[i].is_ascii_hexdigit() {
        i += 1;
    }
    let exp_digits = &b[exp_start..i];
    if i != b.len() || exp_digits.is_empty() || exp_digits.len() > 3 {
        return None;
    }
    let mut exp_val = 0u64;
    for &d in exp_digits {
        exp_val = (exp_val << 4) | hex_nibble(d);
    }
    if exp_val > 0x3ff {
        return None;
    }
    let mut mantissa = 0u64;
    for &d in frac {
        mantissa = (mantissa << 4) | hex_nibble(d);
    }
    mantissa <<= (13 - frac.len()) * 4;
    if lead == b'0' {
        if mantissa == 0 && exp_neg && exp_val == 0x3ff {
            return Some(StataNum::Finite(0.0));
        }
        return None;
    }
    let biased = if exp_neg {
        0x3ff - exp_val
    } else {
        0x3ff + exp_val
    };
    if !negative && biased == 0x7fe {
        let tag_idx = (mantissa >> 40) as usize;
        let tag = if tag_idx < StataMissing::ALL.len() && (mantissa & 0x00ff_ffff_ffff) == 0 {
            StataMissing::ALL[tag_idx]
        } else {
            StataMissing::Dot
        };
        return Some(StataNum::Missing(tag));
    }
    let sign_bit = u64::from(negative) << 63;
    let bits = sign_bit | (biased << 52) | mantissa;
    let val = f64::from_bits(bits);
    Some(StataNum::Finite(if val == 0.0 { 0.0 } else { val }))
}

fn hex_nibble(b: u8) -> u64 {
    u64::from(match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    })
}

/// Parse a string the way Stata's `real()` does: surrounding blanks are ignored, decimal,
/// `e`/`d` exponent notation, and Stata `%21x` hex floats are accepted, `.a`..`.z` map to extended
/// missing values, and anything else (including commas, C `0x` hex, and `inf`) yields system
/// missing `.`.
#[must_use]
pub fn parse_stata_real(bytes: &[u8]) -> StataNum {
    stata_number(bytes).unwrap_or(StataNum::Missing(StataMissing::Dot))
}

/// [`parse_stata_real`], but `None` for a text that is neither a number nor a missing value.
pub(crate) fn stata_number(bytes: &[u8]) -> Option<StataNum> {
    // Up to 15 digits are a whole number that a double holds exactly.
    if (1..=15).contains(&bytes.len()) && bytes.iter().all(u8::is_ascii_digit) {
        let digits = bytes.iter().map(|b| u64::from(b - b'0'));
        let number = digits.fold(0, |number, digit| number * 10 + digit);
        return Some(StataNum::Finite(number as f64));
    }
    let text = String::from_utf8_lossy(&bytes[str_expr::before_nul(bytes)]);
    let t = text.trim_matches(' ');
    if t.starts_with('.')
        && t.len() <= 2
        && let Some(tag) = StataMissing::parse_tag(t)
    {
        return Some(StataNum::Missing(tag));
    }
    if let Some(hex_val) = parse_stata_hex_float(t, true) {
        return Some(hex_val);
    }
    if !is_stata_real_literal(t) {
        return None;
    }
    let normalized = if t.contains(['d', 'D']) {
        Cow::Owned(t.replace(['d', 'D'], "e"))
    } else {
        Cow::Borrowed(t)
    };
    normalized.parse::<f64>().ok().map(StataNum::from_f64)
}

fn is_stata_real_literal(t: &str) -> bool {
    let b = t.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let int_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    let mut digits = i - int_start;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        digits += i - frac_start;
    }
    if digits == 0 {
        return false;
    }
    if i < b.len() && matches!(b[i], b'e' | b'E' | b'd' | b'D') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == b.len()
}

fn fn_string(name: &str, vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 1, 2)?;
    let x = vals[0].as_num()?;
    let fmt = if vals.len() == 2 {
        lossy(str_arg(&vals[1])?)
    } else {
        "%9.0g".to_string()
    };
    let fmt = crate::byte_text::text_before_nul(&fmt);
    let out = format_display(x, fmt).unwrap_or_default();
    Ok(StataValue::Str(out))
}

fn fn_subinstr(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("subinstr", vals, 4, 4)?;
    let s = str_arg(&vals[0])?;
    let from = str_arg(&vals[1])?;
    let to = str_arg(&vals[2])?;
    let limit = vals[3].as_num()?;
    Ok(str_value(str_expr::subinstr_bytes(s, from, to, limit)))
}

fn fn_word(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("word", vals, 2, 2)?;
    let s = str_arg(&vals[0])?;
    let word = str_expr::word(s, vals[1].as_num()?);
    Ok(str_value(s[word].to_vec()))
}

fn fn_wordcount(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("wordcount", vals, 1, 1)?;
    let s = str_arg(&vals[0])?;
    Ok(num_value(str_expr::word_count(s) as f64))
}

fn fn_trim_side(
    name: &str,
    vals: &[StataValue],
    leading: bool,
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 1, 1)?;
    let s = str_arg(&vals[0])?;
    let part = str_expr::trim(s, leading, !leading);
    Ok(str_value(s[part].to_vec()))
}

fn fn_stritrim(name: &str, vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 1, 1)?;
    let s = str_arg(&vals[0])?;
    let mut out = s.to_vec();
    let len = str_expr::squeeze_blanks(&mut out);
    out.truncate(len);
    Ok(str_value(out))
}

fn fn_usubstr(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("usubstr", vals, 3, 3)?;
    let s = lossy(str_arg(&vals[0])?);
    let part = str_expr::usubstr(&s, vals[1].as_num()?, vals[2].as_num()?);
    Ok(StataValue::Str(s[part].to_string()))
}

fn fn_ustrlen(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("ustrlen", vals, 1, 1)?;
    let s = lossy(str_arg(&vals[0])?);
    Ok(num_value(s.chars().count() as f64))
}

/// `fmtwidth(s)`: the columns a value under the format `s` takes, missing if `s` is no format.
fn fn_fmtwidth(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("fmtwidth", vals, 1, 1)?;
    let format = parse_display_format(&lossy(str_arg(&vals[0])?));
    Ok(format.map_or_else(sysmiss, |format| num_value(display_width(&format) as f64)))
}

// ===========================================================================
// Calendar helpers
// ===========================================================================

/// Days since `01jan1960` for a proleptic-Gregorian civil date (no range validation).
#[must_use]
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (i64::from(month) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468 + 3653
}

/// Civil `(year, month, day)` for days since `01jan1960`.
#[must_use]
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days - 3653 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

const fn is_leap(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Validated Stata date (years 100..=9999) for a civil date.
#[must_use]
pub fn stata_mdy(year: i64, month: i64, day: i64) -> Option<i64> {
    if !(100..=9999).contains(&year) || !(1..=12).contains(&month) || day < 1 {
        return None;
    }
    let month = month as u32;
    if day > i64::from(days_in_month(year, month)) {
        return None;
    }
    Some(days_from_civil(year, month, day as u32))
}

const MONTH_NAMES: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

const DAY_NAMES: [&str; 7] = [
    "sunday",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
];

// ===========================================================================
// Date functions
// ===========================================================================

/// The functions of dates that are evaluated in this module: how many numbers, and the value of
/// them. A missing number gives a missing value.
pub(crate) fn function_of_dates(lower: &str) -> Option<(usize, NumFn)> {
    fn civil(day: f64) -> Option<(i64, u32, u32)> {
        let day = day.floor();
        let valid = (MIN_STATA_DATE as f64..=MAX_STATA_DATE as f64).contains(&day);
        valid.then(|| civil_from_days(day as i64))
    }
    /// Period `x[1]` of year `x[0]` when a year has `per_year` of them.
    fn period(x: &[f64], per_year: f64) -> Option<f64> {
        let valid = (1000.0..10000.0).contains(&x[0]) && (1.0..=per_year).contains(&x[1]);
        valid.then(|| (x[0] - 1960.0) * per_year + x[1] - 1.0)
    }
    let of_one: NumFn = match lower {
        "mdy" => {
            return Some((3, |x, _| {
                let [m, d, y] = [x[0], x[1], x[2]].map(|v| v.trunc().clamp(-1e15, 1e15) as i64);
                stata_mdy(y, m, d).map(|days| days as f64)
            }));
        }
        "yq" => return Some((2, |x, _| period(x, 4.0))),
        "ym" => return Some((2, |x, _| period(x, 12.0))),
        "year" => |x, _| civil(x[0]).map(|(y, _, _)| y as f64),
        "month" => |x, _| civil(x[0]).map(|(_, m, _)| f64::from(m)),
        "day" => |x, _| civil(x[0]).map(|(_, _, d)| f64::from(d)),
        "qofd" => {
            |x, _| civil(x[0]).map(|(y, m, _)| ((y - 1960) * 4 + i64::from((m - 1) / 3)) as f64)
        }
        // Stata accepts one extra day past `31dec9999` here.
        "dow" => |x, _| {
            let day = x[0].floor();
            let valid = (MIN_STATA_DATE as f64..=(MAX_STATA_DATE + 1) as f64).contains(&day);
            valid.then(|| ((day as i64) + 5).rem_euclid(7) as f64)
        },
        _ => return None,
    };
    Some((1, of_one))
}

/// `name()` of `count` numbers, for the functions that need nothing else: no text, no random draw
/// and nothing of the session but its `version`. `None` leaves the call to the row evaluator, which
/// calls the same functions and reports the errors.
pub(crate) fn function_of_numbers(
    name: &str,
    lower: &str,
    count: usize,
    version: f64,
) -> Option<AnyNumFn> {
    // These are case-sensitive, see `eval_ext_function()`.
    match (name, count) {
        ("comb", 2) => return distribution(name, count, version),
        ("autocode", 4) => return Some(AnyNumFn::Any(autocode)),
        ("hypergeometric", 4) => return Some(AnyNumFn::Finite(|x, _| hypergeometric(x, true))),
        ("hypergeometricp", 4) => return Some(AnyNumFn::Finite(|x, _| hypergeometric(x, false))),
        _ => {}
    }
    match (lower, count) {
        ("float", 1) => Some(AnyNumFn::Any(float)),
        ("reldif", 2) => Some(AnyNumFn::Any(crate::expr::reldif)),
        ("irecode", 2..) => Some(AnyNumFn::Any(crate::expr::irecode)),
        ("recode", 3..) => Some(AnyNumFn::Any(crate::expr::recode)),
        ("chop", 2) => Some(AnyNumFn::Any(crate::expr::chop)),
        ("atan2", 2) => Some(AnyNumFn::Finite(|x, _| Some(x[0].atan2(x[1])))),
        // In any case of the letters, unlike the others of `fn_table`.
        ("nchi2" | "nchi2tail" | "invnchi2" | "invnchi2tail", 3) => {
            SharedFn::named(lower, count).map(AnyNumFn::Shared)
        }
        ("comb", _) => None,
        _ => distribution(lower, count, version)
            .or_else(|| {
                let (numbers, value) = crate::expr::function_of_dates(name, lower)?;
                (numbers == count).then_some(AnyNumFn::Finite(value))
            })
            .or_else(|| SharedFn::named(name, count).map(AnyNumFn::Shared)),
    }
}

/// Evaluate a function of [`function_of_dates`].
fn fn_date_value(name: &str, vals: &[StataValue]) -> Result<StataValue, SessionError> {
    let Some((count, value)) = function_of_dates(name) else {
        return Err(SessionError::syntax(format!("unknown function {name}()")));
    };
    check_arity(name, vals, count, count)?;
    let mut numbers = Vec::with_capacity(count);
    for val in vals {
        if let StataNum::Finite(v) = val.as_num()? {
            numbers.push(v);
        }
    }
    let value = (numbers.len() == count).then(|| value(&numbers, &[]));
    Ok(value.flatten().map_or_else(sysmiss, num_value))
}

fn fn_float(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("float", vals, 1, 1)?;
    Ok(StataValue::Numeric(float(&[vals[0].as_num()?])))
}

/// `float(x)`: `x` rounded to a `float`.
fn float(x: &[StataNum]) -> StataNum {
    let StataNum::Finite(v) = x[0] else {
        return x[0];
    };
    let f = v as f32;
    if !f.is_finite() || f.abs() > crate::dataset::MAX_STATA_FLOAT {
        return StataNum::Missing(StataMissing::Dot);
    }
    StataNum::from_f64(f64::from(f))
}

fn parse_ym_pair(
    s: &[u8],
    mask: &[u8],
    topyear: Option<i64>,
    is_quarterly: bool,
) -> Option<(i64, i64)> {
    let (s, mask) = (
        &s[str_expr::before_nul(s)],
        &mask[str_expr::before_nul(mask)],
    );
    let text = std::str::from_utf8(s).ok()?.trim();
    let mstr = std::str::from_utf8(mask).ok()?.trim().to_ascii_uppercase();
    if text.is_empty() || mstr.is_empty() {
        return None;
    }
    // Parse 2-field mask (`YM`/`MY` for monthly, `YQ`/`QY` for quarterly) with optional 2-digit century.
    let mut fields: Vec<(u8, Option<i64>)> = Vec::new();
    let mut century = String::new();
    let unit = if is_quarterly { b'Q' } else { b'M' };
    for b in mstr.bytes() {
        match b {
            b'Y' => {
                let c = if century.is_empty() {
                    None
                } else if century.len() == 2 {
                    Some(century.parse::<i64>().ok()?)
                } else {
                    return None;
                };
                century.clear();
                fields.push((b'Y', c));
            }
            c if c == unit && century.is_empty() => fields.push((unit, None)),
            b'0'..=b'9' => century.push(char::from(b)),
            b' ' | b'#' => {}
            _ => return None,
        }
    }
    if !century.is_empty() || fields.len() != 2 {
        return None;
    }
    let month_name = |w: &str| -> Option<i64> {
        let l = w.to_ascii_lowercase();
        let names = [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ];
        names
            .iter()
            .position(|&m| l.len() >= 3 && m.starts_with(&l))
            .map(|i| (i + 1) as i64)
    };
    // Tokenize letters/digits chunks separated by punctuation or transitions (`2020m1`, `2020-01`, `Jan 2020`, `2020q2`).
    let mut raw_parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_is_digit: Option<bool> = None;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            let d = ch.is_ascii_digit();
            if cur_is_digit.is_some_and(|prev| prev != d) && !cur.is_empty() {
                raw_parts.push(std::mem::take(&mut cur));
            }
            cur.push(ch);
            cur_is_digit = Some(d);
        } else if !cur.is_empty() {
            raw_parts.push(std::mem::take(&mut cur));
            cur_is_digit = None;
        }
    }
    if !cur.is_empty() {
        raw_parts.push(cur);
    }
    // Drop single separator letter `m`/`q` only when placed between two tokens (`2020m1`, `2020q2`),
    // never a leading `"Q"` in `"Q3 2020"` (which Stata returns as missing).
    let sep_char = if is_quarterly { "q" } else { "m" };
    let parts: Vec<String> = if raw_parts.len() == 3 && raw_parts[1].eq_ignore_ascii_case(sep_char)
    {
        vec![raw_parts[0].clone(), raw_parts[2].clone()]
    } else {
        raw_parts
    };
    if parts.len() != 2 {
        return None;
    }
    let mut year_val: Option<i64> = None;
    let mut sub_val: Option<i64> = None;
    for ((kind, cent), tok) in fields.into_iter().zip(parts.iter()) {
        if kind == b'Y' {
            let mut y: i64 = tok.parse().ok()?;
            if tok.len() <= 2 {
                if let Some(c) = cent {
                    y = c.checked_mul(100)?.checked_add(y)?;
                } else if let Some(top) = topyear {
                    let base = (top / 100).checked_mul(100)?;
                    let cand = base.checked_add(y)?;
                    y = if cand > top {
                        cand.checked_sub(100)?
                    } else {
                        cand
                    };
                } else {
                    return None;
                }
            }
            if !(100..=9999).contains(&y) {
                return None;
            }
            year_val = Some(y);
        } else if is_quarterly {
            let q: i64 = tok.parse().ok()?;
            if !(1..=4).contains(&q) {
                return None;
            }
            sub_val = Some(q);
        } else {
            let m = tok.parse::<i64>().ok().or_else(|| month_name(tok))?;
            if !(1..=12).contains(&m) {
                return None;
            }
            sub_val = Some(m);
        }
    }
    Some((year_val?, sub_val?))
}

fn fn_monthly(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("monthly", vals, 2, 3)?;
    let s = str_arg(&vals[0])?;
    let mask = str_arg(&vals[1])?;
    let topyear = if vals.len() == 3 {
        match vals[2].as_num()? {
            StataNum::Finite(v) if (-1e12..=1e12).contains(&v) => Some(v.trunc() as i64),
            _ => None,
        }
    } else {
        None
    };
    let Some((y, m)) = parse_ym_pair(s, mask, topyear, false) else {
        return Ok(sysmiss());
    };
    let res = y
        .checked_sub(1960)
        .and_then(|dy| dy.checked_mul(12))
        .and_then(|v| v.checked_add(m - 1));
    Ok(res.map_or_else(sysmiss, |v| num_value(v as f64)))
}

fn fn_quarterly(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("quarterly", vals, 2, 3)?;
    let s = str_arg(&vals[0])?;
    let mask = str_arg(&vals[1])?;
    let topyear = if vals.len() == 3 {
        match vals[2].as_num()? {
            StataNum::Finite(v) if (-1e12..=1e12).contains(&v) => Some(v.trunc() as i64),
            _ => None,
        }
    } else {
        None
    };
    let Some((y, q)) = parse_ym_pair(s, mask, topyear, true) else {
        return Ok(sysmiss());
    };
    let res = y
        .checked_sub(1960)
        .and_then(|dy| dy.checked_mul(4))
        .and_then(|v| v.checked_add(q - 1));
    Ok(res.map_or_else(sysmiss, |v| num_value(v as f64)))
}

fn fn_date(
    session: &StataSession,
    name: &str,
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 2, 3)?;
    let s = str_arg(&vals[0])?;
    let mask = str_arg(&vals[1])?;
    let topyear = if vals.len() == 3 {
        match vals[2].as_num()? {
            StataNum::Finite(v) => Some(v),
            StataNum::Missing(_) => None,
        }
    } else {
        None
    };
    let days = date_mask(session)(mask).and_then(|mask| mask.date(s, topyear));
    Ok(days.map_or_else(sysmiss, |days| num_value(days as f64)))
}

/// Parse a date string against a Stata `date()` mask (`"DMY"`, `"MDY"`, `"YMD"`, optionally
/// with a two-digit century prefix such as `"DM19Y"`) and optional `topyear`.
#[must_use]
pub fn parse_date_with_mask(s: &[u8], mask: &[u8], topyear: Option<f64>) -> Option<i64> {
    rustata_mata::MataReal::parse_date(s, mask, topyear)
}

// ===========================================================================
// Bounded regex functions
// ===========================================================================

enum CompiledRegex {
    Bytes {
        re: regex::bytes::Regex,
        locs: RefCell<regex::bytes::CaptureLocations>,
    },
    Unicode {
        re: regex::Regex,
        locs: RefCell<regex::CaptureLocations>,
    },
}

const REGEX_MRU_SLOTS: usize = 4;
const REGEX_CACHE_LIMIT: usize = 1024;
const MAX_DENSE_ROW_OFFSET: usize = 4_194_304;

/// How a pattern is compiled.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum RegexMode {
    Bytes,
    /// For a text with line ends, see [`regex_syntax::compile_bytes`].
    Lines,
    Unicode,
}

impl RegexMode {
    /// The mode of `regexm()` and `regexr()`. Line ends only matter to `.`, `^` and `$`.
    fn of(pattern: &str, subject: &[u8]) -> Self {
        if (subject.contains(&b'\n') || subject.contains(&b'\r'))
            && pattern.contains(['.', '^', '$'])
        {
            RegexMode::Lines
        } else {
            RegexMode::Bytes
        }
    }
}

struct MruRegexEntry {
    mode: RegexMode,
    nocase: bool,
    pattern: String,
    compiled: Option<Rc<CompiledRegex>>,
}

#[derive(Default)]
struct RegexCache {
    /// Small MRU cache avoids both `String` allocation and SipHash on hot column scans
    /// (including multi-pattern predicates like `regexm(s, a) | regexm(s, b)`).
    mru: Vec<MruRegexEntry>,
    /// Secondary cache holding `Rc<CompiledRegex>` so hits never clone `regex::Regex`
    /// (which would allocate a fresh internal DFA cache pool per row).
    map: HashMap<RegexCacheKey, Option<Rc<CompiledRegex>>>,
}

impl RegexCache {
    fn promote_mru(
        &mut self,
        mode: RegexMode,
        nocase: bool,
        pattern: &str,
        compiled: Option<Rc<CompiledRegex>>,
    ) {
        if self.mru.len() >= REGEX_MRU_SLOTS {
            self.mru.pop();
        }
        self.mru.insert(
            0,
            MruRegexEntry {
                mode,
                nocase,
                pattern: pattern.to_string(),
                compiled,
            },
        );
    }
}

#[derive(Clone, Copy)]
enum RowCapSlot {
    Unset,
    Empty,
    Matched {
        group_start: usize,
        group_len: usize,
        text_start: usize,
    },
}

#[derive(Clone, Default)]
struct RowCaptureState {
    incarnation: String,
    command: usize,
    last_row: Option<usize>,
    base_row: Option<usize>,
    dense: Vec<RowCapSlot>,
    sparse: HashMap<usize, RowCapSlot>,
    groups: Vec<Option<(usize, usize)>>,
    text_buf: String,
    /// The rows of a whole command, if nothing else is noted: see [`Self::settle`].
    pass: Option<Arc<Pass>>,
}

impl RowCaptureState {
    fn clear_rows(&mut self) {
        self.pass = None;
        self.last_row = None;
        self.base_row = None;
        self.dense.clear();
        self.sparse.clear();
        self.groups.clear();
        self.text_buf.clear();
        if self.dense.capacity() > 65_536 {
            self.dense.shrink_to(65_536);
        }
        if self.sparse.capacity() > 65_536 {
            self.sparse.shrink_to(65_536);
        }
        if self.groups.capacity() > 65_536 {
            self.groups.shrink_to(65_536);
        }
        if self.text_buf.capacity() > 1 << 20 {
            self.text_buf.shrink_to(65_536);
        }
    }

    fn sync_command(&mut self, session: &StataSession) {
        let inc = session.incarnation_id();
        let cmd = session.transcript().len();
        if self.incarnation.as_str() != inc || self.command != cmd {
            self.incarnation.clear();
            self.incarnation.push_str(inc);
            self.command = cmd;
            self.clear_rows();
        }
    }

    /// Whether something was noted in the command that runs now.
    fn is_of_command(&self, session: &StataSession) -> bool {
        self.incarnation == session.incarnation_id() && self.command == session.transcript().len()
    }

    /// Whether the notes of the rows from `first` on take the place of all that is noted.
    fn is_replaced_from(&self, first: usize) -> bool {
        // The rows come in ascending order, so the first one that was noted is the lowest.
        let lowest = self.pass.as_ref().map(|pass| pass.first_row());
        self.last_row.is_none_or(|last| first < last)
            || lowest
                .or(self.base_row)
                .is_none_or(|lowest| first <= lowest)
    }

    /// Notes the rows of a pass one by one, which most commands never need.
    fn settle(&mut self) {
        if let Some(pass) = self.pass.take() {
            pass.for_each(|row, groups| self.record(row, groups));
        }
    }

    /// Notes the groups of a row, which are none if it did not match.
    fn record(&mut self, row: usize, captures: &[Option<String>]) {
        if captures.is_empty() {
            self.store_slot(row, RowCapSlot::Empty);
            return;
        }
        let group_start = self.groups.len();
        let text_start = self.text_buf.len();
        for cap in captures {
            match cap {
                Some(s) => {
                    let lo = self.text_buf.len();
                    self.text_buf.push_str(s);
                    let hi = self.text_buf.len();
                    self.groups.push(Some((lo, hi)));
                }
                None => self.groups.push(None),
            }
        }
        self.store_slot(
            row,
            RowCapSlot::Matched {
                group_start,
                group_len: captures.len(),
                text_start,
            },
        );
    }

    /// Group `idx` of a row, or nothing if the row did not match. `None` for a row without a note.
    fn group_at(&self, row: usize, idx: usize) -> Option<&str> {
        match self.slot_at(row) {
            RowCapSlot::Unset => None,
            RowCapSlot::Empty => Some(""),
            RowCapSlot::Matched {
                group_start,
                group_len,
                ..
            } => {
                let place = (idx < group_len).then(|| self.groups[group_start + idx]);
                Some(
                    place
                        .flatten()
                        .map_or("", |(lo, hi)| &self.text_buf[lo..hi]),
                )
            }
        }
    }

    fn slot_at(&self, row: usize) -> RowCapSlot {
        match self.base_row {
            Some(base) if row >= base && row - base < MAX_DENSE_ROW_OFFSET => self
                .dense
                .get(row - base)
                .copied()
                .unwrap_or(RowCapSlot::Unset),
            _ => self.sparse.get(&row).copied().unwrap_or(RowCapSlot::Unset),
        }
    }

    /// Synchronize command identity and reclaim stale arena entries before recording `row`.
    ///
    /// Inside loops, brace blocks, `.ado` programs, and nested `do` scripts,
    /// `session.transcript().len()` does not increment between commands. Single-command row
    /// scans visit rows in non-decreasing order (`row >= last_row`), so:
    /// - `row < last_row` proves a new pass has started -> reset the arena and `base_row`.
    /// - Overwriting a tail record (`group_start + group_len == groups.len()`, e.g. chained
    ///   `if regexm(s, a) & regexm(s, b)` on the same row or repeated 1-row passes) truncates
    ///   the overwritten tail slice in place so `groups`/`text_buf` stay strictly `O(N)`.
    fn prepare_row_write(&mut self, session: &StataSession, row: Option<usize>) -> Option<usize> {
        self.sync_command(session);
        let Some(r) = row else {
            self.clear_rows();
            return None;
        };
        if self.last_row.is_some_and(|last| r < last) {
            self.clear_rows();
            return Some(r);
        }
        self.settle();
        if let RowCapSlot::Matched {
            group_start,
            group_len,
            text_start,
        } = self.slot_at(r)
            && group_start + group_len == self.groups.len()
        {
            self.groups.truncate(group_start);
            self.text_buf.truncate(text_start);
        }
        Some(r)
    }

    fn store_slot(&mut self, row: usize, slot: RowCapSlot) {
        let base = *self.base_row.get_or_insert(row);
        if row >= base && row - base < MAX_DENSE_ROW_OFFSET {
            let idx = row - base;
            if idx >= self.dense.len() {
                self.dense.resize(idx + 1, RowCapSlot::Unset);
            }
            self.dense[idx] = slot;
        } else {
            self.sparse.insert(row, slot);
        }
        self.last_row = Some(row);
    }

    /// Give each row `to` the captures that row `from` has now, for the `(from, to)` of `moves`.
    fn move_rows(&mut self, moves: impl Iterator<Item = (usize, usize)>) {
        let slots: Vec<(usize, RowCapSlot)> = moves
            .map(|(from, to)| (to, self.slot_at(from)))
            .filter(|(_, slot)| !matches!(slot, RowCapSlot::Unset))
            .collect();
        self.dense.clear();
        self.sparse.clear();
        self.base_row = Some(0);
        let mut end = 0;
        for (row, slot) in slots {
            self.store_slot(row, slot);
            end = end.max(row + 1);
        }
        // The order of the rows says nothing now about which of them came last: all are done.
        self.last_row = Some(end);
    }
}

type RegexCacheKey = (RegexMode, bool, String);

thread_local! {
    static REGEX_CACHE: RefCell<RegexCache> = RefCell::new(RegexCache::default());
    /// Copied only if it changes while an [`ExpressionState`] keeps it.
    static ROW_CAPTURES: RefCell<Rc<RowCaptureState>> = RefCell::default();
}

/// Look up or compile a regex, caching only patterns that are not refused. Hits return a shared `Rc<CompiledRegex>` without cloning the
/// underlying `regex::Regex` DFA cache pool.
fn lookup_or_compile_regex(
    pattern: &str,
    mode: RegexMode,
    nocase: bool,
) -> Result<Option<Rc<CompiledRegex>>, SessionError> {
    let fast_hit = REGEX_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(pos) = cache
            .mru
            .iter()
            .position(|e| e.mode == mode && e.nocase == nocase && e.pattern == pattern)
        {
            if pos > 0 {
                cache.mru.swap(0, pos);
            }
            return Some(cache.mru[0].compiled.clone());
        }
        None
    });
    if let Some(hit) = fast_hit {
        return Ok(hit);
    }

    let key = (mode, nocase, pattern.to_string());
    let map_hit = REGEX_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(entry) = cache.map.get(&key).cloned() {
            cache.promote_mru(mode, nocase, pattern, entry.clone());
            return Some(entry);
        }
        None
    });
    if let Some(hit) = map_hit {
        return Ok(hit);
    }

    let compiled = if mode == RegexMode::Unicode {
        regex_syntax::compile_unicode(pattern, nocase)?.map(|re| {
            let locs = RefCell::new(re.capture_locations());
            Rc::new(CompiledRegex::Unicode { re, locs })
        })
    } else {
        regex_syntax::compile_bytes(pattern, mode == RegexMode::Lines)?.map(|re| {
            let locs = RefCell::new(re.capture_locations());
            Rc::new(CompiledRegex::Bytes { re, locs })
        })
    };

    REGEX_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.map.len() >= REGEX_CACHE_LIMIT {
            cache.map.clear();
        }
        cache.map.insert(key, compiled.clone());
        cache.promote_mru(mode, nocase, pattern, compiled.clone());
    });
    Ok(compiled)
}

fn nocase_arg(vals: &[StataValue], idx: usize) -> Result<bool, SessionError> {
    Ok(match vals.get(idx) {
        Some(val) => match val.as_num()? {
            StataNum::Finite(v) => v != 0.0,
            StataNum::Missing(_) => true,
        },
        None => false,
    })
}

/// Record a non-matching row (or clear row state for scalar calls) with zero heap allocations.
fn record_row_empty_or_clear(session: &StataSession, row: Option<usize>) {
    ROW_CAPTURES.with(|cell| {
        let mut cell = cell.borrow_mut();
        let state = Rc::make_mut(&mut cell);
        if let Some(r) = state.prepare_row_write(session, row) {
            state.store_slot(r, RowCapSlot::Empty);
        }
    });
}

/// Record a single-group (`group 0`) match into the flat capture arena.
fn record_row_single_capture(session: &StataSession, row: Option<usize>, group0: &str) {
    ROW_CAPTURES.with(|cell| {
        let mut cell = cell.borrow_mut();
        let state = Rc::make_mut(&mut cell);
        let Some(r) = state.prepare_row_write(session, row) else {
            return;
        };
        let group_start = state.groups.len();
        let text_start = state.text_buf.len();
        state.text_buf.push_str(group0);
        let hi = state.text_buf.len();
        state.groups.push(Some((text_start, hi)));
        state.store_slot(
            r,
            RowCapSlot::Matched {
                group_start,
                group_len: 1,
                text_start,
            },
        );
    });
}

/// Record per-row captures so `generate newvar = regexs(n) if regexm(...)` (whose `if` mask is
/// evaluated for every row before the expression) still sees each row's own match.
fn record_row_captures(session: &StataSession, row: Option<usize>, captures: &[Option<String>]) {
    ROW_CAPTURES.with(|cell| {
        let mut cell = cell.borrow_mut();
        let state = Rc::make_mut(&mut cell);
        if let Some(row) = state.prepare_row_write(session, row) {
            state.record(row, captures);
        }
    });
}

/// Notes what the rows of a command have matched, as [`fn_regexm`] would do row by row.
pub(super) fn record_pass(session: &StataSession, pass: &Arc<Pass>) {
    ROW_CAPTURES.with(|cell| {
        let mut cell = cell.borrow_mut();
        let state = Rc::make_mut(&mut cell);
        state.sync_command(session);
        let first = pass.first_row();
        if state.is_replaced_from(first) {
            state.clear_rows();
            state.last_row = Some(pass.last_row());
            state.pass = Some(Arc::clone(pass));
        } else {
            // The notes of the rows before stay.
            pass.for_each(|row, captures| {
                if let Some(row) = state.prepare_row_write(session, Some(row)) {
                    state.record(row, captures);
                }
            });
        }
    });
    session.note_refused();
    session.set_last_regex_captures(pass.last_groups());
}

/// `regexs(idx)` for the rows from `first` to `last`, in an expression without a `regexm()`: what
/// each row has matched earlier in the same command, or else the last match of all. `None` if the
/// texts are too long all together.
pub(super) fn recorded_group(
    session: &StataSession,
    idx: usize,
    first: usize,
    last: usize,
) -> Option<BoundStrExpr> {
    let of_all = session.last_regex_capture(idx).unwrap_or_default();
    let of_all = of_all.into_bytes();
    ROW_CAPTURES.with(|cell| {
        let state = cell.borrow();
        let noted = state.last_row.filter(|_| state.is_of_command(session));
        let Some(noted) = noted.filter(|&noted| first < noted) else {
            return Some(BoundStrExpr::Const(of_all));
        };
        // The last row that was noted counts as the one that is evaluated now.
        let texts = if let Some(pass) = &state.pass {
            let mut texts = pass.group(idx, session.processors(), of_all)?;
            texts.forget(noted);
            texts
        } else {
            let mut texts = RowTexts::new(first, last, of_all);
            for row in first..noted.min(last + 1) {
                if let Some(text) = state.group_at(row, idx) {
                    texts.put(row, text.as_bytes())?;
                }
            }
            texts
        };
        Some(BoundStrExpr::Group(Arc::new(texts)))
    })
}

/// The pattern of a function, compiled for many rows. `None` if it is refused: the row evaluator
/// says why, or gives what Stata gives for it.
pub(super) fn pattern_of(pattern: &[u8], unicode: bool, nocase: bool) -> Option<Pattern> {
    let pattern = String::from_utf8_lossy(pattern);
    let engine = |mode| {
        let compiled = lookup_or_compile_regex(&pattern, mode, nocase).ok()??;
        Some(match compiled.as_ref() {
            CompiledRegex::Bytes { re, .. } => Engine::of_bytes(re),
            CompiledRegex::Unicode { re, .. } => Engine::of_text(re),
        })
    };
    if unicode {
        let plain = engine(RegexMode::Unicode)?;
        return Some(Pattern { plain, lines: None });
    }
    let plain = engine(RegexMode::Bytes)?;
    let lines = match RegexMode::of(&pattern, b"\n") {
        RegexMode::Lines => Some(engine(RegexMode::Lines)?),
        _ => None,
    };
    Some(Pattern { plain, lines })
}

/// Move the captures that the current command recorded with the rows of the data: `moves` gives the
/// old and the new place of each row.
pub(crate) fn move_row_captures(
    session: &StataSession,
    moves: impl Iterator<Item = (usize, usize)>,
) {
    ROW_CAPTURES.with(|cell| {
        let mut cell = cell.borrow_mut();
        let state = Rc::make_mut(&mut cell);
        state.sync_command(session);
        if state.last_row.is_some() {
            state.settle();
            state.move_rows(moves);
        }
    });
}

/// All that the expressions of a command can change, and the random numbers of its sorting: also what
/// `regexm()` has found in each row. A command that starts again gets it back.
pub(crate) struct ExpressionState {
    before: crate::session::BeforeRun,
    row_matches: Rc<RowCaptureState>,
}

impl ExpressionState {
    pub(crate) fn of(session: &StataSession) -> Self {
        Self {
            before: session.before_run(),
            row_matches: ROW_CAPTURES.with_borrow(Rc::clone),
        }
    }

    pub(crate) fn put_back(self, session: &StataSession) {
        session.start_again(self.before);
        ROW_CAPTURES.set(self.row_matches);
        reset_running_sums();
    }
}

/// Look up capture group `idx` for `row` if the current command already recorded a later row.
/// Returns `None` when no row-scoped record applies (caller falls back to session's last match),
/// and an empty text when the row was recorded as non-matching or `idx` was
/// unmatched/out-of-bounds.
fn row_capture_at(session: &StataSession, row: Option<usize>, idx: usize) -> Option<String> {
    let row = row?;
    ROW_CAPTURES.with(|cell| {
        let mut cell = cell.borrow_mut();
        if !cell.is_of_command(session) || cell.last_row? <= row {
            return None;
        }
        let state = Rc::make_mut(&mut cell);
        state.settle();
        state.group_at(row, idx).map(str::to_string)
    })
}

fn fn_regexm(
    session: &StataSession,
    name: &str,
    vals: &[StataValue],
    row: Option<usize>,
    unicode: bool,
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 2, if unicode { 3 } else { 2 })?;
    let subject = str_arg(&vals[0])?;
    let pattern = String::from_utf8_lossy(str_arg(&vals[1])?);
    let nocase = nocase_arg(vals, 2)?;
    let mode = if unicode {
        RegexMode::Unicode
    } else {
        RegexMode::of(&pattern, subject)
    };
    let Some(compiled) = lookup_or_compile_regex(&pattern, mode, nocase)? else {
        record_row_empty_or_clear(session, row);
        session.clear_last_regex_captures();
        return Ok(num_value(if unicode { -1.0 } else { 0.0 }));
    };

    match compiled.as_ref() {
        CompiledRegex::Bytes { re, locs } => {
            if re.captures_len() == 1 {
                // Fast DFA/prefilter path when no explicit capture groups exist: `find()` returns
                // the exact same leftmost-first span as `captures().get(0)`.
                if let Some(m) = re.find(subject) {
                    let m0 = lossy(m.as_bytes());
                    record_row_single_capture(session, row, &m0);
                    session.set_last_regex_captures(vec![Some(m0)]);
                    return Ok(num_value(1.0));
                }
            } else {
                let mut locs = locs.borrow_mut();
                if re.captures_read(&mut locs, subject).is_some() {
                    let n = re.captures_len();
                    let mut captures = Vec::with_capacity(n);
                    for i in 0..n {
                        captures.push(locs.get(i).map(|(s, e)| lossy(&subject[s..e])));
                    }
                    record_row_captures(session, row, &captures);
                    session.set_last_regex_captures(captures);
                    return Ok(num_value(1.0));
                }
            }
        }
        CompiledRegex::Unicode { re, locs } => {
            let text = String::from_utf8_lossy(subject);
            if re.captures_len() == 1 {
                if let Some(m) = re.find(&text) {
                    let m0 = m.as_str().to_string();
                    record_row_single_capture(session, row, &m0);
                    session.set_last_regex_captures(vec![Some(m0)]);
                    return Ok(num_value(1.0));
                }
            } else {
                let mut locs = locs.borrow_mut();
                if re.captures_read(&mut locs, &text).is_some() {
                    let n = re.captures_len();
                    let mut captures = Vec::with_capacity(n);
                    for i in 0..n {
                        captures.push(locs.get(i).map(|(s, e)| text[s..e].to_string()));
                    }
                    record_row_captures(session, row, &captures);
                    session.set_last_regex_captures(captures);
                    return Ok(num_value(1.0));
                }
            }
        }
    }

    record_row_empty_or_clear(session, row);
    session.clear_last_regex_captures();
    Ok(num_value(0.0))
}

fn fn_regexs(
    session: &StataSession,
    name: &str,
    vals: &[StataValue],
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 1, 1)?;
    let idx = match vals[0].as_num()? {
        StataNum::Finite(v) if (0.0..1e6).contains(&v) => v.trunc() as usize,
        _ => return Ok(StataValue::Str(String::new())),
    };
    let capture = row_capture_at(session, row, idx).or_else(|| session.last_regex_capture(idx));
    Ok(StataValue::Str(capture.unwrap_or_default()))
}

fn fn_regexr(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("regexr", vals, 3, 3)?;
    let subject = str_arg(&vals[0])?;
    let subject = &subject[str_expr::before_nul(subject)];
    let pattern = String::from_utf8_lossy(str_arg(&vals[1])?);
    let replacement = str_arg(&vals[2])?;
    let mode = RegexMode::of(&pattern, subject);
    let Some(compiled) = lookup_or_compile_regex(&pattern, mode, false)? else {
        return Ok(str_value(subject.to_vec()));
    };
    let CompiledRegex::Bytes { re, .. } = compiled.as_ref() else {
        return Ok(str_value(subject.to_vec()));
    };
    // A zero byte in the replacement ends the result, too.
    let out = re.replacen(subject, 1, regex::bytes::NoExpand(replacement));
    Ok(str_value(out[str_expr::before_nul(&out)].to_vec()))
}

fn fn_ustrregexrf(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("ustrregexrf", vals, 3, 4)?;
    let subject = String::from_utf8_lossy(str_arg(&vals[0])?);
    let pattern = String::from_utf8_lossy(str_arg(&vals[1])?);
    let replacement = String::from_utf8_lossy(str_arg(&vals[2])?);
    let nocase = nocase_arg(vals, 3)?;
    let Some(compiled) = lookup_or_compile_regex(&pattern, RegexMode::Unicode, nocase)? else {
        return Ok(StataValue::Str(String::new()));
    };
    let CompiledRegex::Unicode { re, .. } = compiled.as_ref() else {
        return Ok(StataValue::Str(subject.into_owned()));
    };
    let out = regex_syntax::replace(re, &subject, &replacement, false)?;
    Ok(StataValue::Str(out))
}

// ===========================================================================
// Legacy `_result(#)`
// ===========================================================================

/// The `r()` result behind each legacy `_result(#)` slot (black-box verified after
/// `summarize, detail`): 1 `N`, 2 `sum_w`, 3 `mean`, 4 `Var`, 5 `min`, 6 `max`, 7-13 the 5th to
/// 95th percentiles, 14 `skewness`, 15 `kurtosis`, 16 `p1`, 17 `p99`, 18 `sum`.
const LEGACY_RESULT_SLOTS: [&str; 18] = [
    "N", "sum_w", "mean", "Var", "min", "max", "p5", "p10", "p25", "p50", "p75", "p90", "p95",
    "skewness", "kurtosis", "p1", "p99", "sum",
];

/// `_result(#)`: the `r()` scalar of legacy slot `#` (system missing when unset or unknown).
fn fn_legacy_result(
    session: &StataSession,
    vals: &[StataValue],
) -> Result<StataValue, SessionError> {
    check_arity("_result", vals, 1, 1)?;
    let slot = match vals[0].as_num()? {
        StataNum::Finite(v) if (1.0..19.0).contains(&v) => v.trunc() as usize,
        _ => return Ok(sysmiss()),
    };
    Ok(
        match session
            .r_returns()
            .get_scalar(LEGACY_RESULT_SLOTS[slot - 1])
        {
            Some(StataScalar::Float(v)) => num_value(*v),
            Some(StataScalar::Missing(m)) => StataValue::Numeric(StataNum::Missing(*m)),
            _ => sysmiss(),
        },
    )
}

// ===========================================================================
// Storage-type limits
// ===========================================================================

/// `maxfloat()`, `epsdouble()`, `smallestdouble()`, ...: the zero-argument storage-type limit
/// functions.
fn fn_limit(name: &str, vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 0, 0)?;
    Ok(limit(name).map_or_else(sysmiss, num_value))
}

/// The value of `maxbyte()`, `epsdouble()` and the other limits of the storage types.
pub(super) fn limit(name: &str) -> Option<f64> {
    use crate::dataset::{
        MAX_STATA_BYTE, MAX_STATA_DOUBLE, MAX_STATA_FLOAT, MAX_STATA_INT, MAX_STATA_LONG,
        MIN_STATA_BYTE, MIN_STATA_DOUBLE, MIN_STATA_FLOAT, MIN_STATA_INT, MIN_STATA_LONG,
    };
    Some(match name {
        "maxbyte" => f64::from(MAX_STATA_BYTE),
        "minbyte" => f64::from(MIN_STATA_BYTE),
        "maxint" => f64::from(MAX_STATA_INT),
        "minint" => f64::from(MIN_STATA_INT),
        "maxlong" => f64::from(MAX_STATA_LONG),
        "minlong" => f64::from(MIN_STATA_LONG),
        "maxfloat" => f64::from(MAX_STATA_FLOAT),
        "minfloat" => f64::from(MIN_STATA_FLOAT),
        "maxdouble" => MAX_STATA_DOUBLE,
        "mindouble" => MIN_STATA_DOUBLE,
        "epsdouble" => f64::EPSILON,
        "epsfloat" => f64::from(f32::EPSILON),
        "smallestdouble" => f64::MIN_POSITIVE,
        _ => return None,
    })
}

// ===========================================================================
// Distribution functions
// ===========================================================================

/// `normal(z)`, `invnormal(p)`, `normalden(z)`, `t(df, t)`, `ttail(df, t)`, `invttail(df, p)`,
/// `Ftail(df1, df2, f)`, `chi2(df, x)`, `chi2tail(df, x)`. Every function is total: a missing
/// argument, a degrees of freedom `<= 0`, or a probability outside `(0, 1)` yields missing
/// without calling into `statrs` (whose CDFs panic outside their domain).
fn fn_distribution(name: &str, vals: &[StataValue], ver: f64) -> Result<StataValue, SessionError> {
    let (min_arity, max_arity) = match name {
        "normal" | "normprob" | "invnormal" | "invnorm" | "lnnormal" => (1, 1),
        "normalden" | "lnnormalden" => (1, 3),
        "f" | "fden" | "ftail" | "fprob" | "invf" | "invftail" | "binormal" | "binorm" => (3, 3),
        _ => (2, 2),
    };
    check_arity(name, vals, min_arity, max_arity)?;
    let mut args = [StataNum::Missing(StataMissing::Dot); 3];
    let sees_missing = name == "normalden" && vals.len() == 2;
    for (i, (slot, val)) in args.iter_mut().zip(vals).enumerate() {
        *slot = val.as_num()?;
        if matches!(slot, StataNum::Missing(_)) && !(sees_missing && i == 0) {
            return Ok(sysmiss());
        }
    }
    Ok(
        distribution(name, vals.len(), ver).map_or_else(sysmiss, |value| {
            StataValue::Numeric(value.of(&args[..vals.len()]))
        }),
    )
}

/// The functions of [`fn_distribution`] for `count` arguments. Below version 13 the density
/// `normalden(z, s)` was `normalden(z) / s`.
fn distribution(name: &str, count: usize, version: f64) -> Option<AnyNumFn> {
    use rustata_mata::stdlib::{Numeric, elementary, numeric_function};
    let shared = match name {
        "t" | "ttail" | "invt" | "invttail" | "chi2" | "chi2tail" | "chiprob" | "invchi2"
        | "invchi2tail" | "comb" => name,
        "invchi" => "invchi2tail",
        "f" => "F",
        "fden" => "Fden",
        "ftail" | "fprob" => "Ftail",
        "invf" => "invF",
        "invftail" => "invFtail",
        _ => "",
    };
    if let Some(value) = SharedFn::named(shared, count) {
        return Some(AnyNumFn::Shared(value));
    }
    let value: NumFn = match (name, count) {
        ("normal" | "normprob", 1) => |x, _| Some(elementary::normal(x[0])),
        ("invnormal" | "invnorm", 1) => |x, _| Some(elementary::inv_normal(x[0])),
        ("lnnormal", 1) => |x, _| Some(elementary::ln_normal(x[0])),
        ("normalden", 1) => |x, _| Some(elementary::normal_den(x[0])),
        ("normalden" | "lnnormalden", 2 | 3) => {
            return Some(AnyNumFn::Density(Density {
                log: name == "lnnormalden",
                args: count,
                undivided: count == 2 && version < 13.0,
            }));
        }
        ("lnnormalden", 1) => |x, _| Some(elementary::ln_normal_den(x[0])),
        // Not `bvn_cdf`: it takes a correlation within 1e-15 of 1 as 1, and the probability moves
        // by up to 7e-9 there.
        ("binormal" | "binorm", 3) => {
            |x, _| rustata_mata::MataReal::binormal(x[0], x[1], x[2]).value()
        }
        ("tprob", 2) => |x, _| match numeric_function("ttail", 2) {
            Some(Numeric::Two(tail)) => Some(2.0 * tail(x[0], x[1].abs())),
            _ => None,
        },
        _ => return None,
    };
    Some(AnyNumFn::Finite(value))
}

/// The functions of a fixed number of reals that Mata has too, such as `binomial()`.
fn fn_table(name: &str, vals: &[StataValue]) -> Option<Result<StataValue, SessionError>> {
    let Some(function) = SharedFn::named(name, vals.len()) else {
        let other_count = (1..5).any(|args| SharedFn::named(name, args).is_some());
        return other_count.then(|| {
            Err(SessionError::syntax(format!(
                "invalid number of arguments of {name}()"
            )))
        });
    };
    let mut args = [0.0; 4];
    for (slot, val) in args.iter_mut().zip(vals) {
        match val.as_num() {
            Ok(StataNum::Finite(value)) => *slot = value,
            Ok(StataNum::Missing(_)) => *slot = f64::NAN,
            Err(error) => return Some(Err(error)),
        }
    }
    Some(Ok(num_value(function.of(args))))
}

/// `autocode(x, n, x0, x1)`: partition `(x0, x1]` into `floor(n)` bins of width `(x1 - x0) / n`
/// (with the final bin capped at `x1`) and return the upper bound of the bin containing `x`.
/// Missing if any argument is missing, `n <= 0`, `n > 10_000`, or `x0 >= x1`.
fn fn_autocode(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("autocode", vals, 4, 4)?;
    let mut nums = [StataNum::Missing(StataMissing::Dot); 4];
    for (slot, val) in nums.iter_mut().zip(vals) {
        *slot = val.as_num()?;
    }
    Ok(StataValue::Numeric(autocode(&nums)))
}

fn autocode(nums: &[StataNum]) -> StataNum {
    let dot = StataNum::Missing(StataMissing::Dot);
    let (StataNum::Finite(n), StataNum::Finite(x0), StataNum::Finite(x1)) =
        (nums[1], nums[2], nums[3])
    else {
        return dot;
    };
    if !n.is_finite() || !x0.is_finite() || !x1.is_finite() || n <= 0.0 || n > 10_000.0 || x0 >= x1
    {
        return dot;
    }
    let x = match nums[0] {
        StataNum::Finite(v) if v.is_finite() => v,
        missing @ StataNum::Missing(_) => return missing,
        StataNum::Finite(_) => return dot,
    };
    let n_int = n.floor() as u64;
    if n_int <= 1 {
        return StataNum::from_f64(x1);
    }
    // Black-box StataNow/SE 19.5 exact sequential bin-accumulation rule (bit-identical):
    // `h = (x1 - x0) / n`, `b = x0 + h`, step `b += h` while `k < floor(n)` and `x > b`.
    let h = (x1 - x0) / n;
    let mut b = x0 + h;
    let mut k = 1u64;
    while k < n_int && x > b {
        b += h;
        k += 1;
    }
    StataNum::from_f64(if k >= n_int { x1 } else { b })
}

/// Loader (2000) cancellation-free binomial deviance `x * ln(x / np) + np - x`.
fn binomial_deviance(x: f64, np: f64) -> f64 {
    if (x - np).abs() < 0.1 * (x + np) {
        let v = (x - np) / (x + np);
        let vv = v * v;
        let mut s = (x - np) * v;
        let mut ej = 2.0 * x * v;
        for j in 1..1000 {
            ej *= vv;
            let s1 = s + ej / f64::from(2 * j + 1);
            if s1 == s {
                return s1;
            }
            s = s1;
        }
        return s;
    }
    x * (x / np).ln() + np - x
}

/// Stirling error `ln(n!) - ((n + 0.5)*ln(n) - n + 0.5*ln(2*pi))` for positive integer `n`.
fn stirling_fact_err(n: f64) -> f64 {
    if n < 16.0 {
        statrs::function::gamma::ln_gamma(n + 1.0)
            - ((n + 0.5) * n.ln() - n + 0.5 * std::f64::consts::TAU.ln())
    } else {
        stirling_rem(n)
    }
}

/// Loader (2000) exact `ln P(Binomial(n, p) = x)` with `q = 1 - p` passed separately to avoid
/// cancellation for extreme `n` (up to `1e15`).
pub(crate) fn ln_dbinom_loader(x: f64, n: f64, p: f64, q: f64) -> f64 {
    if x <= 0.0 {
        return if p < 0.5 {
            n * (-p).ln_1p()
        } else {
            n * q.ln()
        };
    }
    if x >= n {
        return if q < 0.5 {
            n * (-q).ln_1p()
        } else {
            n * p.ln()
        };
    }
    let lc = stirling_fact_err(n)
        - stirling_fact_err(x)
        - stirling_fact_err(n - x)
        - binomial_deviance(x, n * p)
        - binomial_deviance(n - x, n * q);
    lc - 0.5 * (std::f64::consts::TAU * x * (n - x) / n).ln()
}

/// `hypergeometricp(N, K, n, k)` (PMF) and `hypergeometric(N, K, n, k)` (CDF).
///
/// Black-box StataNow/SE 19.5 domain: all 4 args floored to integers; `N >= 2`, `1 <= K <= N - 1`,
/// `1 <= n <= N - 1`, `max(0, n + K - N) <= k <= min(K, n)`, plus `N <= 100_000` for the CDF.
fn fn_hypergeometric(
    name: &str,
    vals: &[StataValue],
    is_cdf: bool,
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 4, 4)?;
    let mut args = [0.0_f64; 4];
    for (slot, val) in args.iter_mut().zip(vals) {
        match val.as_num()? {
            StataNum::Finite(v) => *slot = v,
            StataNum::Missing(_) => return Ok(sysmiss()),
        }
    }
    Ok(hypergeometric(&args, is_cdf).map_or_else(sysmiss, num_value))
}

fn hypergeometric(args: &[f64], is_cdf: bool) -> Option<f64> {
    let [raw_n_pop, raw_k_pop, raw_n, raw_k] = [args[0], args[1], args[2], args[3]];
    if !raw_n_pop.is_finite() || !raw_k_pop.is_finite() || !raw_n.is_finite() || !raw_k.is_finite()
    {
        return None;
    }
    let (cap_n, cap_k, n, k) = (
        raw_n_pop.floor(),
        raw_k_pop.floor(),
        raw_n.floor(),
        raw_k.floor(),
    );
    if !(2.0..9_007_199_254_740_992.0).contains(&cap_n)
        || cap_k < 1.0
        || cap_k > cap_n - 1.0
        || n < 1.0
        || n > cap_n - 1.0
        || (is_cdf && cap_n > 100_000.0)
    {
        return None;
    }
    let lo = (n + cap_k - cap_n).max(0.0);
    let hi = cap_k.min(n);
    if k < lo || k > hi {
        return None;
    }
    // Loader's exact binomial-ratio identity:
    //   P(X = j) = dbinom(j, K, p) * dbinom(n - j, N - K, p) / dbinom(n, N, p)
    // with `p = n / N`, `q = (N - n) / N` — zero cancellation even at N = 1e8+.
    let p_ratio = n / cap_n;
    let q_ratio = (cap_n - n) / cap_n;
    let ln_denom = ln_dbinom_loader(n, cap_n, p_ratio, q_ratio);
    let pmf = |j: f64| -> f64 {
        (ln_dbinom_loader(j, cap_k, p_ratio, q_ratio)
            + ln_dbinom_loader(n - j, cap_n - cap_k, p_ratio, q_ratio)
            - ln_denom)
            .exp()
    };
    if !is_cdf {
        let p = pmf(k);
        return p.is_finite().then(|| p.clamp(0.0, 1.0));
    }
    if k == hi {
        return Some(1.0);
    }
    let lo_u = lo as u64;
    let hi_u = hi as u64;
    let k_u = k as u64;
    let mode_u = (((n + 1.0) * (cap_k + 1.0)) / (cap_n + 2.0)).floor() as u64;
    // Sum directly on the side of `k` relative to the mean `n * K / N` so neither lower nor upper
    // tail suffers `1.0 - (1 - eps)` cancellation, stepping away from `k` until negligible.
    let cdf = if k * cap_n <= n * cap_k {
        let mut sum = 0.0_f64;
        for j in (lo_u..=k_u).rev() {
            let p = pmf(j as f64);
            sum += p;
            if j <= mode_u && p <= sum * 1e-17 {
                break;
            }
        }
        sum.clamp(0.0, 1.0)
    } else {
        let mut tail = 0.0_f64;
        for j in (k_u + 1)..=hi_u {
            let p = pmf(j as f64);
            tail += p;
            if j >= mode_u && p <= tail * 1e-17 {
                break;
            }
        }
        (1.0 - tail).clamp(0.0, 1.0)
    };
    Some(cdf)
}

/// Stirling remainder `ln_gamma(z) - ((z - 0.5)*ln(z) - z + 0.5*ln(2*pi))` for large `z`.
fn stirling_rem(z: f64) -> f64 {
    let inv = 1.0 / z;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
}

/// `invttail(df, p)` for the commands, also where Stata's function has no value for a large `df`.
pub(crate) fn eval_inv_t_tail_pub(df: f64, p: f64) -> Option<f64> {
    shared_inverse("invttail", &[if df > 1e17 { 1e17 } else { df }, p])
}

/// `invFtail(d1, d2, p)` for the commands.
pub(crate) fn eval_inv_f_tail_pub(d1: f64, d2: f64, p: f64) -> Option<f64> {
    shared_inverse("invFtail", &[d1, d2, p])
}

fn shared_inverse(name: &str, x: &[f64]) -> Option<f64> {
    use rustata_mata::stdlib::{Numeric, numeric_function};
    let value = match (numeric_function(name, x.len())?, x) {
        (Numeric::Two(value), &[df, p]) if p < 1.0 => value(df, p),
        (Numeric::Three(value), &[d1, d2, p]) if p < 1.0 => value(d1, d2, p),
        _ => return None,
    };
    value.is_finite().then_some(value)
}

fn parse_tin_bound_for_format(
    name: &str,
    fmt: &str,
    raw: &str,
) -> Result<Option<f64>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let fmt = fmt.trim();
    // Case-sensitive `%tC` (leap-second UTC clock) vs `%tc` (non-leap clock).
    let fmt_fun: Option<&str> = if fmt.starts_with("%tC") || fmt.starts_with("%-tC") {
        Some("tC")
    } else {
        let low = fmt.to_ascii_lowercase();
        let after_pct = low.strip_prefix('%').unwrap_or("");
        let after_align = after_pct.strip_prefix('-').unwrap_or(after_pct);
        if after_align.starts_with("tc") {
            Some("tc")
        } else if after_align.starts_with("td") || after_align.starts_with('d') {
            Some("td")
        } else if after_align.starts_with("tw") {
            Some("tw")
        } else if after_align.starts_with("tm") {
            Some("tm")
        } else if after_align.starts_with("tq") {
            Some("tq")
        } else if after_align.starts_with("th") {
            Some("th")
        } else if after_align.starts_with("ty") {
            Some("y")
        } else {
            None
        }
    };
    if let Some(fun) = fmt_fun {
        crate::expr::date_literal_value(fun, trimmed)
            .map(|v| Some(v as f64))
            .ok_or_else(|| {
                SessionError::runtime(198, format!("invalid {name}() bound `{trimmed}`"))
            })
    } else {
        trimmed
            .parse::<f64>()
            .ok()
            .filter(|&v| v.is_finite() && v <= MAX_STATA_DOUBLE)
            .map(Some)
            .ok_or_else(|| {
                SessionError::runtime(198, format!("invalid {name}() bound `{trimmed}`"))
            })
    }
}

fn fn_tin_twithin(
    session: &StataSession,
    name: &str,
    vals: &[StataValue],
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    check_arity(name, vals, 2, 2)?;
    let Some(tvar_name) = session.dataset().ts_var() else {
        return Err(SessionError::runtime(101, "time variable not set"));
    };
    let tvar = session
        .dataset()
        .variable(tvar_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {tvar_name} not found")))?;
    if !tvar.storage_type().is_numeric() {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    let lo_raw = match &vals[0] {
        StataValue::Str(s) => s.as_str(),
        _ => {
            return Err(SessionError::runtime(
                198,
                format!("invalid {name}() lower bound"),
            ));
        }
    };
    let hi_raw = match &vals[1] {
        StataValue::Str(s) => s.as_str(),
        _ => {
            return Err(SessionError::runtime(
                198,
                format!("invalid {name}() upper bound"),
            ));
        }
    };
    let lo = parse_tin_bound_for_format(name, &tvar.display_format, lo_raw)?;
    let hi = parse_tin_bound_for_format(name, &tvar.display_format, hi_raw)?;
    // As for any variable: outside of rows the first one counts, and without rows it is missing.
    let row = row.or((session.dataset().n_obs() > 0).then_some(0));
    let time = row.and_then(|row| tvar.data().get_num(row)?.finite());
    // Black-box: a missing time is above every number, so a range without an end has it.
    let t = time.unwrap_or(f64::INFINITY);
    let strict = name == "twithin";
    let ok_lo = lo.is_none_or(|a| if strict { t > a } else { t >= a });
    let ok_hi = hi.is_none_or(|b| if strict { t < b } else { t <= b });
    Ok(num_value(if ok_lo && ok_hi { 1.0 } else { 0.0 }))
}

/// [`fn_tin_twithin`] as two comparisons with the time variable. Whatever is an error there is left
/// to it.
pub(super) fn compile_time_range(
    session: &StataSession,
    name: &str,
    args: &[Expr],
) -> Option<BoundNumExpr> {
    let [Expr::Str(from), Expr::Str(to)] = args else {
        return None;
    };
    let data = session.dataset();
    let time = data.variable_index(data.ts_var()?)?;
    let format = &data.variables()[time].display_format;
    let bound = |text| parse_tin_bound_for_format(name, format, text).ok();
    let (from, to) = (bound(from)?, bound(to)?);
    // A constant below every number would be a missing one.
    let is_number = |x: Option<f64>| x.is_none_or(|x| x >= -MAX_STATA_DOUBLE);
    if !data.variables()[time].storage_type().is_numeric() || !is_number(from) || !is_number(to) {
        return None;
    }
    // A missing time is above every number.
    let compare = |op, bound: Option<f64>| {
        let bound = BoundNumExpr::Const(StataNum::Finite(bound?));
        let time = BoundNumExpr::Col(time);
        Some(BoundNumExpr::Binary(op, Box::new(time), Box::new(bound)))
    };
    let (after, before) = match name {
        "twithin" => (BinaryOp::Gt, BinaryOp::Lt),
        _ => (BinaryOp::Ge, BinaryOp::Le),
    };
    Some(match (compare(after, from), compare(before, to)) {
        (Some(from), Some(to)) => BoundNumExpr::Binary(BinaryOp::And, Box::new(from), Box::new(to)),
        (Some(only), None) | (None, Some(only)) => only,
        (None, None) => BoundNumExpr::Const(StataNum::Finite(1.0)),
    })
}

fn fn_ustrunescape(vals: &[StataValue]) -> Result<StataValue, SessionError> {
    check_arity("ustrunescape", vals, 1, 1)?;
    let raw = vals[0]
        .as_bytes_if_string()
        .ok_or_else(|| SessionError::type_mismatch("type mismatch"))?;
    let s = String::from_utf8_lossy(raw);
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            match chars[i + 1] {
                'n' => {
                    out.push('\n');
                    i += 2;
                }
                'r' => {
                    out.push('\r');
                    i += 2;
                }
                't' => {
                    out.push('\t');
                    i += 2;
                }
                '\\' => {
                    out.push('\\');
                    i += 2;
                }
                '"' => {
                    out.push('"');
                    i += 2;
                }
                '\'' => {
                    out.push('\'');
                    i += 2;
                }
                'x' if i + 4 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 4].iter().collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16)
                        && let Some(ch) = char::from_u32(code)
                    {
                        out.push(ch);
                        i += 4;
                    } else {
                        out.push(chars[i]);
                        i += 1;
                    }
                }
                'u' if i + 6 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 6].iter().collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16)
                        && let Some(ch) = char::from_u32(code)
                    {
                        out.push(ch);
                        i += 6;
                    } else {
                        out.push(chars[i]);
                        i += 1;
                    }
                }
                'U' if i + 10 <= chars.len() => {
                    let hex: String = chars[i + 2..i + 10].iter().collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16)
                        && let Some(ch) = char::from_u32(code)
                    {
                        out.push(ch);
                        i += 10;
                    } else {
                        out.push(chars[i]);
                        i += 1;
                    }
                }
                other => {
                    out.push(other);
                    i += 2;
                }
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    Ok(StataValue::Str(out))
}

// ===========================================================================
// Running sum
// ===========================================================================

/// Accumulator of one `sum(exp)` call site during a sequential `generate` / `replace` pass.
#[derive(Debug, Clone, Copy)]
struct RunningSum {
    n_obs: usize,
    last_row: usize,
    group_start: usize,
    total: f64,
}

thread_local! {
    /// Keyed by AST call-site pointer so expressions with multiple `sum(...)` calls
    /// (e.g. `sum(w*x) / sum(w)`) maintain independent running accumulators across rows.
    static RUNNING_SUMS: RefCell<std::collections::HashMap<usize, RunningSum>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Clear all per-call-site running-sum accumulators before a new statement or evaluation pass so
/// recycled AST heap allocations can never inherit a prior statement's running total.
pub(crate) fn reset_running_sums() {
    RUNNING_SUMS.with(|cell| cell.borrow_mut().clear());
}

/// `sum(exp)`: the running sum of `exp` over the observations evaluated so far, missing
/// values counting as 0. Under a `by` prefix the sum restarts with each group. `generate` and
/// `replace` evaluate rows sequentially, so each call site continues its own accumulator when
/// evaluated at a later row of the same group, and restarts otherwise (a new pass begins at
/// a row no later than the previous one). Outside an observation context it is `exp` itself.
fn fn_running_sum(
    session: &StataSession,
    args: &[Expr],
    vals: &[StataValue],
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    check_arity("sum", vals, 1, 1)?;
    let x = match vals[0].as_num()? {
        StataNum::Finite(v) => v,
        StataNum::Missing(_) => 0.0,
    };
    let Some(row) = row else {
        return Ok(num_value(x));
    };
    let site = args.as_ptr() as usize;
    let n_obs = session.dataset().n_obs();
    let group_start =
        crate::runtime::expr::active_group_bounds(session, Some(row)).map_or(0, |(start, _)| start);
    let total = RUNNING_SUMS.with(|cell| {
        let mut map = cell.borrow_mut();
        // Bound map growth across long sessions whenever a new pass starts at row 0.
        if row == 0 && map.len() > 64 {
            map.clear();
        }
        let total = match map.get(&site).copied() {
            Some(prev)
                if prev.n_obs == n_obs
                    && row > prev.last_row
                    && prev.group_start == group_start =>
            {
                prev.total + x
            }
            _ => x,
        };
        map.insert(
            site,
            RunningSum {
                n_obs,
                last_row: row,
                group_start,
                total,
            },
        );
        total
    });
    Ok(num_value(total))
}

// ===========================================================================
// Display formats
// ===========================================================================

/// Numeric display-format family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericKind {
    General,
    Fixed,
    Exponential,
    /// Exact 21-character IEEE-754 hexadecimal floating-point format (`%21x`).
    HexFloat,
    /// 16-character big-endian IEEE-754 double hex (`%16H`).
    HexDoubleBe,
    /// 16-character little-endian IEEE-754 double hex (`%16L`).
    HexDoubleLe,
    /// 8-character big-endian IEEE-754 float hex (`%8H`).
    HexFloatBe,
    /// 8-character little-endian IEEE-754 float hex (`%8L`).
    HexFloatLe,
}

/// Time unit of a `%t` date/time display format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeUnit {
    Clock,
    /// `%tC`, which counts leap seconds.
    LeapClock,
    Day,
    Week,
    Month,
    Quarter,
    Half,
    Year,
}

/// Parsed Stata display format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayFormat {
    Numeric {
        kind: NumericKind,
        width: usize,
        decimals: usize,
        comma: bool,
        euro_comma: bool,
        left: bool,
        zero_pad: bool,
    },
    Time {
        unit: TimeUnit,
        codes: Option<TimeCodes>,
        left: bool,
    },
    Str {
        width: usize,
        left: bool,
        center: bool,
    },
}

impl DisplayFormat {
    /// The format as `outsheet` and `export delimited, datafmt` use it (black-box Stata 19.5):
    /// `1234.50` for `%9.2fc` and for `%9,2f`. A format with both, `%9,2fc`, loses only its decimal
    /// comma there: `1,234.50`.
    #[must_use]
    pub(crate) fn in_data_file(mut self) -> Self {
        if let Self::Numeric {
            comma, euro_comma, ..
        } = &mut self
        {
            *comma &= *euro_comma;
            *euro_comma = false;
        }
        self
    }
}

/// Parse a Stata display format such as `%9.0g`, `%-12.2fc`, `%10.3e`, `%21x`, `%16H`,
/// `%td`, `%tcHH:MM:SS`, `%dD_m_Y`, `%tg`, `%tbsimple`, `%~9s`.
#[must_use]
pub fn parse_display_format(fmt: &str) -> Option<DisplayFormat> {
    let rest = fmt.strip_prefix('%')?;
    // Centered string format `%~<width>s` (1..=4 digits, value 1..=2045).
    if let Some(centered) = rest.strip_prefix('~') {
        let digits = centered.strip_suffix('s')?;
        if digits.is_empty() || digits.len() > 4 || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let width: usize = digits.parse().ok()?;
        if width == 0 || width > 2045 {
            return None;
        }
        return Some(DisplayFormat::Str {
            width,
            left: false,
            center: true,
        });
    }
    let (left, rest) = match rest.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, rest),
    };
    if rest == "tg" {
        return Some(DisplayFormat::Numeric {
            kind: NumericKind::General,
            width: 9,
            decimals: 0,
            comma: false,
            euro_comma: false,
            left: false,
            zero_pad: false,
        });
    }
    if !left && let Some(tb) = rest.strip_prefix("tb") {
        let (cal, opt_codes) = match tb.split_once(':') {
            Some((c, d)) => (c, Some(d)),
            None => (tb, None),
        };
        if cal.is_empty()
            || cal.len() > 32
            || !(cal.as_bytes()[0].is_ascii_alphabetic() || cal.as_bytes()[0] == b'_')
            || !cal.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return None;
        }
        let width = match opt_codes.filter(|s| !s.is_empty()) {
            Some(codes) => parse_time_codes(codes)?.max_width(),
            None => 9,
        };
        // Without a loaded `.stbcal` business calendar, Stata displays the underlying number in
        // general format of the calendar's display width.
        return Some(DisplayFormat::Numeric {
            kind: NumericKind::General,
            width,
            decimals: 0,
            comma: false,
            euro_comma: false,
            left: false,
            zero_pad: false,
        });
    }
    if let Some(time) = rest.strip_prefix('t') {
        let mut chars = time.chars();
        let unit = match chars.next()? {
            'c' => TimeUnit::Clock,
            'C' => TimeUnit::LeapClock,
            'd' => TimeUnit::Day,
            'w' => TimeUnit::Week,
            'm' => TimeUnit::Month,
            'q' => TimeUnit::Quarter,
            'h' => TimeUnit::Half,
            'y' => TimeUnit::Year,
            _ => return None,
        };
        let codes = chars.as_str();
        let normalized = if codes.is_empty() {
            None
        } else {
            Some(parse_time_codes(codes)?)
        };
        return Some(DisplayFormat::Time {
            unit,
            codes: normalized,
            left,
        });
    }
    if let Some(d_codes) = rest.strip_prefix('d') {
        let codes = if d_codes.is_empty() {
            None
        } else {
            Some(parse_time_codes(d_codes)?)
        };
        return Some(DisplayFormat::Time {
            unit: TimeUnit::Day,
            codes,
            left,
        });
    }
    let bytes = rest.as_bytes();
    let mut i = 0;
    let zero_pad = bytes.len() > 1 && bytes[0] == b'0' && bytes[1].is_ascii_digit();
    if zero_pad {
        i += 1;
    }
    let width_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let total_width_digits = i;
    let width: usize = rest[width_start..i].parse().ok()?;
    if width == 0 || width > 2045 {
        return None;
    }
    let mut decimals = None;
    let mut euro_comma = false;
    if i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b',') {
        euro_comma = bytes[i] == b',';
        i += 1;
        let dec_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        decimals = Some(rest[dec_start..i].parse::<usize>().ok()?);
    }
    let kind_char = *bytes.get(i)?;
    i += 1;
    let comma = bytes.get(i) == Some(&b'c');
    if comma {
        i += 1;
    }
    if i != bytes.len() {
        return None;
    }
    if decimals.is_none() && !comma {
        match (width, kind_char) {
            (21, b'x') => {
                let (kind, dec) = if !left && !zero_pad {
                    (NumericKind::HexFloat, 0)
                } else {
                    (NumericKind::Exponential, 14)
                };
                return Some(DisplayFormat::Numeric {
                    kind,
                    width: 21,
                    decimals: dec,
                    comma: false,
                    euro_comma: false,
                    left,
                    zero_pad: false,
                });
            }
            (16, b'H' | b'L') => {
                let (kind, dec) = if !left && !zero_pad {
                    (
                        if kind_char == b'H' {
                            NumericKind::HexDoubleBe
                        } else {
                            NumericKind::HexDoubleLe
                        },
                        0,
                    )
                } else {
                    (NumericKind::Exponential, 9)
                };
                return Some(DisplayFormat::Numeric {
                    kind,
                    width: 16,
                    decimals: dec,
                    comma: false,
                    euro_comma: false,
                    left,
                    zero_pad: false,
                });
            }
            (8, b'H' | b'L') => {
                let (kind, dec) = if !left && !zero_pad {
                    (
                        if kind_char == b'H' {
                            NumericKind::HexFloatBe
                        } else {
                            NumericKind::HexFloatLe
                        },
                        0,
                    )
                } else {
                    (NumericKind::Exponential, 1)
                };
                return Some(DisplayFormat::Numeric {
                    kind,
                    width: 8,
                    decimals: dec,
                    comma: false,
                    euro_comma: false,
                    left,
                    zero_pad: false,
                });
            }
            (_, b's') if total_width_digits <= 4 => {
                return Some(DisplayFormat::Str {
                    width,
                    left,
                    center: false,
                });
            }
            _ => {}
        }
    }
    let kind = match kind_char {
        b'g' => NumericKind::General,
        b'f' => NumericKind::Fixed,
        b'e' => NumericKind::Exponential,
        _ => return None,
    };
    let decimals = decimals?;
    if decimals >= width || (comma && matches!(kind, NumericKind::Exponential)) {
        return None;
    }
    Some(DisplayFormat::Numeric {
        kind,
        width,
        decimals,
        comma,
        euro_comma,
        left,
        zero_pad,
    })
}

/// Render a numeric value with a Stata display format the way `string(x, fmt)` does: the result
/// is trimmed of leading padding (left-justified `%-` formats keep their trailing padding).
/// Returns `None` for an invalid or string format.
#[must_use]
pub fn format_display(value: StataNum, fmt: &str) -> Option<String> {
    format_parsed(value, &parse_display_format(fmt)?)
}

/// [`format_display`] with a parsed format.
pub(crate) fn format_parsed(value: StataNum, parsed: &DisplayFormat) -> Option<String> {
    let (text, width, left) = match parsed {
        DisplayFormat::Str { .. } => return None,
        DisplayFormat::Numeric { width, left, .. } => (render_with(parsed, value), *width, *left),
        DisplayFormat::Time { left, .. } => {
            (render_with(parsed, value), display_width(parsed), *left)
        }
    };
    Some(if left { pad_right(&text, width) } else { text })
}

/// Append what [`format_parsed`] gives to `out`, nothing for a format that no number can have.
pub(crate) fn write_parsed(out: &mut Vec<u8>, value: StataNum, parsed: &DisplayFormat) {
    if let (
        StataNum::Finite(x),
        DisplayFormat::Numeric {
            kind,
            width,
            decimals,
            comma,
            euro_comma: false,
            left: false,
            zero_pad: false,
        },
    ) = (value, parsed)
    {
        match kind {
            NumericKind::General if *decimals == 0 => {
                return write_render_g(out, x, *width, *comma);
            }
            NumericKind::Fixed if write_exact_f(out, x, *width, *decimals, *comma) => return,
            _ => {}
        }
    }
    if let Some(text) = format_parsed(value, parsed) {
        out.extend_from_slice(text.as_bytes());
    }
}

/// Render a numeric value with a Stata display format, right-justified to the format's display
/// width (as Stata shows it in a fixed-width column).
#[must_use]
pub fn format_display_padded(value: StataNum, fmt: &str) -> Option<String> {
    format_parsed_padded(value, &parse_display_format(fmt)?)
}

/// [`format_display_padded`] with a parsed format.
pub(crate) fn format_parsed_padded(value: StataNum, parsed: &DisplayFormat) -> Option<String> {
    if matches!(parsed, DisplayFormat::Str { .. }) {
        return None;
    }
    let text = render_with(parsed, value);
    Some(pad_left(&text, display_width(parsed)))
}

fn pad_left(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        text.to_string()
    } else {
        let mut out = String::with_capacity(text.len() + width - len);
        out.extend(std::iter::repeat_n(' ', width - len));
        out.push_str(text);
        out
    }
}

fn pad_right(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        text.to_string()
    } else {
        format!("{text}{}", " ".repeat(width - len))
    }
}

/// Display width of a parsed format (the maximum rendered width for `%t` formats).
#[must_use]
pub fn display_width(fmt: &DisplayFormat) -> usize {
    match fmt {
        DisplayFormat::Numeric { width, .. } | DisplayFormat::Str { width, .. } => *width,
        DisplayFormat::Time { unit, codes, .. } => match codes {
            Some(codes) => codes.max_width(),
            None => match unit {
                TimeUnit::Clock | TimeUnit::LeapClock => 18,
                TimeUnit::Day => 9,
                TimeUnit::Week | TimeUnit::Month => 7,
                TimeUnit::Quarter | TimeUnit::Half => 6,
                TimeUnit::Year => 4,
            },
        },
    }
}

/// Render a finite numeric value with a pre-parsed Stata display format directly into `out`,
/// trimming leading/trailing spaces (matching `format_display(Finite(x), fmt).trim()`).
/// Returns `false` when `fmt` is a string format (`DisplayFormat::Str`).
pub fn write_display_trimmed(out: &mut String, fmt: &DisplayFormat, x: f64) -> bool {
    match fmt {
        DisplayFormat::Str { .. } => false,
        DisplayFormat::Numeric {
            kind,
            width,
            decimals,
            comma,
            euro_comma,
            zero_pad,
            ..
        } => {
            if !*zero_pad && !*euro_comma {
                match kind {
                    NumericKind::General if *decimals == 0 => {
                        write_render_g(out, x, *width, *comma);
                        return true;
                    }
                    NumericKind::Fixed if write_exact_f(out, x, *width, *decimals, *comma) => {
                        return true;
                    }
                    NumericKind::Fixed if !*comma && *decimals <= 20 && x != 0.0 => {
                        use std::fmt::Write as _;
                        let mut buf = StackBuf::<64>::new();
                        if write!(&mut buf, "{x:.decimals$}").is_ok()
                            && buf.len <= (*width).clamp(8, FIXED_MAX)
                        {
                            out.push_str(buf.as_str());
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            let text = render_with(fmt, StataNum::Finite(x));
            out.push_str(text.trim());
            true
        }
        DisplayFormat::Time { .. } => {
            let text = render_with(fmt, StataNum::Finite(x));
            out.push_str(text.trim());
            true
        }
    }
}

fn stata_num_f64_bits(value: StataNum) -> u64 {
    match value {
        StataNum::Finite(x) => (if x == 0.0 { 0.0 } else { x }).to_bits(),
        StataNum::Missing(tag) => 0x7fe0_0000_0000_0000u64 | ((tag.index() as u64) << 40),
    }
}

fn stata_num_f32_bits(value: StataNum) -> u32 {
    match value {
        StataNum::Finite(x) => (if x == 0.0 { 0.0_f32 } else { x as f32 }).to_bits(),
        StataNum::Missing(_) => 0x7f80_0000u32,
    }
}

fn render_hex_float(value: StataNum) -> String {
    let bits = stata_num_f64_bits(value);
    let sign = if (bits >> 63) != 0 { '-' } else { '+' };
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    let lead = if raw_exp == 0 { '0' } else { '1' };
    let exp = raw_exp - 0x3ff;
    let (es, ea) = if exp < 0 { ('-', -exp) } else { ('+', exp) };
    format!("{sign}{lead}.{frac:013x}X{es}{ea:03x}")
}

fn render_hex_bytes(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn render_with(fmt: &DisplayFormat, value: StataNum) -> String {
    if let DisplayFormat::Numeric { kind, .. } = fmt {
        match kind {
            NumericKind::HexFloat => return render_hex_float(value),
            NumericKind::HexDoubleBe => {
                return render_hex_bytes(&stata_num_f64_bits(value).to_be_bytes());
            }
            NumericKind::HexDoubleLe => {
                return render_hex_bytes(&stata_num_f64_bits(value).to_le_bytes());
            }
            NumericKind::HexFloatBe => {
                return render_hex_bytes(&stata_num_f32_bits(value).to_be_bytes());
            }
            NumericKind::HexFloatLe => {
                return render_hex_bytes(&stata_num_f32_bits(value).to_le_bytes());
            }
            _ => {}
        }
    }
    let x = match value {
        StataNum::Finite(x) => x,
        StataNum::Missing(tag) => return tag.as_str().to_string(),
    };
    match fmt {
        DisplayFormat::Numeric {
            kind,
            width,
            decimals,
            comma,
            euro_comma,
            zero_pad,
            ..
        } => {
            let mut text = match kind {
                NumericKind::General if *decimals > 0 => {
                    render_g_digits(x, *width, *decimals, *comma)
                }
                NumericKind::General => render_g(x, *width, *comma),
                NumericKind::Fixed => render_f(x, *width, *decimals, *comma),
                NumericKind::Exponential => render_e(x, *width, *decimals),
                NumericKind::HexFloat
                | NumericKind::HexDoubleBe
                | NumericKind::HexDoubleLe
                | NumericKind::HexFloatBe
                | NumericKind::HexFloatLe => unreachable!("handled above"),
            };
            if *euro_comma {
                text = text
                    .chars()
                    .map(|c| match c {
                        '.' => ',',
                        ',' => '.',
                        other => other,
                    })
                    .collect();
            }
            if *zero_pad && text.len() < *width && !text.contains('e') {
                let (sign, digits) = match text.strip_prefix('-') {
                    Some(d) => ("-", d),
                    None => ("", text.as_str()),
                };
                format!("{sign}{}{digits}", "0".repeat(*width - text.len()))
            } else {
                text
            }
        }
        DisplayFormat::Time { unit, codes, .. } => render_time(x, *unit, codes.as_ref())
            .unwrap_or_else(|| render_g(x, display_width(fmt).min(12), false)),
        DisplayFormat::Str { .. } => String::new(),
    }
}

/// Where the text of a number is written to: ASCII characters.
trait Numerals {
    fn byte(&mut self, byte: u8);
    fn text(&mut self, text: &str);
}

impl Numerals for String {
    #[inline]
    fn byte(&mut self, byte: u8) {
        self.push(char::from(byte));
    }

    #[inline]
    fn text(&mut self, text: &str) {
        self.push_str(text);
    }
}

impl Numerals for Vec<u8> {
    #[inline]
    fn byte(&mut self, byte: u8) {
        self.push(byte);
    }

    #[inline]
    fn text(&mut self, text: &str) {
        self.extend_from_slice(text.as_bytes());
    }
}

struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackBuf<N> {
    fn new() -> Self {
        Self {
            buf: [0; N],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).expect("ASCII numeric buffer")
    }
}

impl<const N: usize> std::fmt::Write for StackBuf<N> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        if self.len + bytes.len() > N {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

/// The significant digits Stata keeps of a number before it rounds to a format (ties to even).
const SIG: usize = 19;

/// The most places `%w.df` fills without an exponent, however large `w` is.
const FIXED_MAX: usize = 26;

/// The powers of ten below 2^64.
const TEN: [u64; 20] = {
    let mut powers = [1; 20];
    let mut k = 1;
    while k < powers.len() {
        powers[k] = powers[k - 1] * 10;
        k += 1;
    }
    powers
};

/// The first `SIG` decimal digits of a positive finite double: value = d0.d1d2... × 10^exp.
/// Any requested digit beyond them is implicitly `0`.
struct Digits {
    /// The digits that are known, as one number.
    number: u64,
    known: usize,
    /// How many are asked for.
    len: usize,
    exp: i32,
}

impl Digits {
    fn new(a: f64) -> Self {
        use std::fmt::Write as _;
        let (number, exp) = crate::runtime::exact_digits::nineteen_digits(a).unwrap_or_else(|| {
            let mut buf = StackBuf::<32>::new();
            let _ = write!(&mut buf, "{a:.0$e}", SIG - 1);
            let (mantissa, exp) = buf.as_str().split_once('e').unwrap_or(("0", "0"));
            let numerals = mantissa.bytes().filter(u8::is_ascii_digit);
            let number = numerals.fold(0, |number, b| number * 10 + u64::from(b - b'0'));
            (number, exp.parse().unwrap_or(0))
        });
        Self {
            number,
            known: SIG,
            len: SIG,
            exp,
        }
    }

    #[inline]
    fn digit(&self, idx: usize) -> u8 {
        if idx >= self.known {
            return 0;
        }
        (self.number / TEN[self.known - 1 - idx] % 10) as u8
    }

    /// Round half-up to `n >= 1` significant digits.
    fn round_sig(&self, n: usize) -> Self {
        let mut rounded = Self { len: n, ..*self };
        if n < self.known {
            let cut = TEN[self.known - n];
            rounded.known = n;
            rounded.number = self.number / cut + u64::from(self.number % cut >= cut / 2);
            if rounded.number == TEN[n] {
                rounded.number = TEN[n - 1];
                rounded.exp += 1;
            }
        }
        rounded
    }

    /// Round half-up to `decimals` places after the decimal point; `None` when it rounds to 0.
    fn round_decimals(&self, decimals: i32) -> Option<Self> {
        let keep = self.exp + decimals + 1;
        if keep >= 1 {
            Some(self.round_sig(keep as usize))
        } else if keep == 0 && self.digit(0) >= 5 {
            Some(Self {
                number: 1,
                known: 1,
                len: 1,
                exp: -decimals,
            })
        } else {
            None
        }
    }

    /// The first `SIG` digits as characters.
    fn numerals(&self) -> [u8; SIG] {
        let mut numerals = [b'0'; SIG];
        let mut number = self.number;
        for numeral in numerals[..self.known].iter_mut().rev() {
            *numeral = b'0' + (number % 10) as u8;
            number /= 10;
        }
        numerals
    }

    /// The digits of the powers of ten in `powers`, from the first on, as characters.
    fn numerals_at(&self, powers: impl Iterator<Item = i32>) -> impl Iterator<Item = u8> {
        let (numerals, exp) = (self.numerals(), self.exp);
        powers.map(move |power| {
            let place = usize::try_from(exp - power).ok();
            let known = place.and_then(|place| numerals.get(place));
            known.copied().unwrap_or(b'0')
        })
    }

    /// `decimals` without the zeros at the end.
    fn trimmed_frac_len(&self, decimals: usize) -> usize {
        let (mut number, mut last) = (self.number, self.exp - self.known as i32 + 1);
        if number == 0 {
            return 0;
        }
        while number % 10 == 0 {
            number /= 10;
            last += 1;
        }
        decimals.min(usize::try_from(-last).unwrap_or(0))
    }

    /// Fixed-point rendering with exactly `decimals` fraction digits (`int.frac`).
    fn fixed(&self, decimals: usize) -> (String, String) {
        let int_part = self.numerals_at((0..=self.exp.max(0)).rev());
        let frac = self.numerals_at((1..=decimals as i32).map(|place| -place));
        (
            int_part.map(char::from).collect(),
            frac.map(char::from).collect(),
        )
    }
}

fn exp_digit_count(exp: i32) -> i32 {
    let a = exp.unsigned_abs();
    if a < 100 {
        2
    } else if a < 1000 {
        3
    } else {
        4
    }
}

fn exp_mantissa_decimals(width: usize, exp: i32) -> usize {
    let base = (width as i32 - 7).max(1);
    (base - (exp_digit_count(exp) - 2)).clamp(0, SIG as i32 - 1) as usize
}

fn write_render_exp_auto(
    out: &mut impl Numerals,
    exact: &Digits,
    width: usize,
    max_decimals: Option<usize>,
) {
    // The exponent before the rounding decides: `9.96e-100` is `1.0e-99` in `%9.2e`.
    let room = exp_mantissa_decimals(width, exact.exp);
    write_exp(
        out,
        &exact.round_sig(max_decimals.map_or(room, |m| room.min(m)) + 1),
    );
}

/// `d.ddde+XX` with all the digits that `rounded` was rounded to.
fn write_exp(out: &mut impl Numerals, rounded: &Digits) {
    let numerals = rounded.numerals();
    out.byte(numerals[0]);
    out.byte(b'.');
    for i in 1..rounded.len {
        out.byte(numerals.get(i).copied().unwrap_or(b'0'));
    }
    out.byte(b'e');
    out.byte(if rounded.exp < 0 { b'-' } else { b'+' });
    let exp = rounded.exp.unsigned_abs();
    if exp >= 100 {
        out.byte(b'0' + (exp / 100) as u8);
    }
    out.byte(b'0' + (exp / 10 % 10) as u8);
    out.byte(b'0' + (exp % 10) as u8);
}

/// Stata-style exponential rendering of `|x|` (half-up rounding) with the `%w.0g` mantissa rule,
/// optionally capping the mantissa decimals (the `%w.df` overflow fallback uses at most `d`).
fn render_exp_auto(exact: &Digits, width: usize, max_decimals: Option<usize>) -> String {
    let mut out = String::with_capacity(width.max(16));
    write_render_exp_auto(&mut out, exact, width, max_decimals);
    out
}

fn insert_commas(int_part: &str) -> String {
    let bytes = int_part.as_bytes();
    let mut out = String::with_capacity(bytes.len() + bytes.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(char::from(b));
    }
    out
}

/// The digits and decimals `%w.0g` shows without an exponent; `None` where it takes one.
fn general_fixed(exact: &Digits, width: usize) -> Option<(Digits, usize)> {
    let w = width as i32;
    let p = (w - 2).clamp(1, SIG as i32);
    let rounded = exact.round_sig(p as usize);
    if exact.exp >= 0 || rounded.exp >= 0 {
        let exp_sig = exp_mantissa_decimals(width, rounded.exp) as i32 + 1;
        let fits = rounded.exp < p && p >= exp_sig;
        let decimals = (p - 1 - rounded.exp).max(0) as usize;
        return fits.then_some((rounded, decimals));
    }
    let fixed_sig = w.min(25) - 1 + exact.exp;
    if fixed_sig < exp_mantissa_decimals(width, exact.exp) as i32 + 1 {
        return None;
    }
    let decimals = w - 2;
    Some((exact.round_decimals(decimals)?, decimals as usize))
}

/// Write `value` with up to `decimals` decimals, without trailing zeros and without a `0`
/// before the point.
fn write_fixed(out: &mut impl Numerals, value: &Digits, decimals: usize, comma: bool) {
    let decimals = value.trimmed_frac_len(decimals) as i32;
    let whole = value.exp.max(-1);
    let numerals = value.numerals_at((-decimals..=whole).rev());
    if whole < 0 && decimals > 0 {
        out.byte(b'.');
    }
    for (power, numeral) in (-decimals..=whole).rev().zip(numerals) {
        out.byte(numeral);
        if power == 0 && decimals > 0 {
            out.byte(b'.');
        } else if comma && power > 0 && power % 3 == 0 {
            out.byte(b',');
        }
    }
}

/// `%w.0g` of `x`. The commas of `%w.0gc` take their places from the digits; they are left out
/// where that would need an exponent, and from 16 integer digits.
fn write_render_g(out: &mut impl Numerals, x: f64, width: usize, comma: bool) {
    if x < 0.0 {
        out.byte(b'-');
    }
    let ax = x.abs();
    // Fast path for integers that need neither rounding nor an exponent.
    if ax.fract() == 0.0 && ax <= 9_007_199_254_740_992.0 {
        let mut n = ax as u64;
        let mut buf = [0u8; 24];
        let mut pos = buf.len();
        let mut len = 0;
        let comma = comma && ax < 1e15;
        loop {
            pos -= 1;
            buf[pos] = b'0' + (n % 10) as u8;
            n /= 10;
            len += 1;
            if n == 0 {
                break;
            }
            if comma && len % 3 == 0 {
                pos -= 1;
                buf[pos] = b',';
            }
        }
        let commas = buf.len() - pos - len;
        if width >= commas + len.max(2) + 2 {
            out.text(std::str::from_utf8(&buf[pos..]).expect("ASCII integer digits"));
            return;
        }
    }
    let exact = Digits::new(ax);
    if comma && exact.exp < 15 {
        let room = width.saturating_sub(exact.exp.max(0) as usize / 3);
        if let Some((value, decimals)) = general_fixed(&exact, room) {
            return write_fixed(out, &value, decimals, true);
        }
    }
    match general_fixed(&exact, width) {
        Some((value, decimals)) => write_fixed(out, &value, decimals, false),
        None => write_render_exp_auto(out, &exact, width, None),
    }
}

/// `%w.0g` rendering (unpadded).
fn render_g(x: f64, width: usize, comma: bool) -> String {
    let mut out = String::with_capacity(width.max(16));
    write_render_g(&mut out, x, width, comma);
    out
}

/// `.ddd` rendering of `0 < |x| < 1` rounded to `decimals` places, trailing zeros stripped.
fn fraction_text(exact: &Digits, decimals: i32) -> String {
    match exact.round_decimals(decimals) {
        Some(r) => {
            let (int_part, frac) = r.fixed(decimals as usize);
            let frac = frac.trim_end_matches('0');
            if int_part == "0" {
                format!(".{frac}")
            } else if frac.is_empty() {
                int_part
            } else {
                format!("{int_part}.{frac}")
            }
        }
        None => "0".to_string(),
    }
}

/// `d.ddde+XX` with exactly `decimals` mantissa decimals (half-up on the exact value).
fn exp_text(exact: &Digits, decimals: usize) -> String {
    let mut out = String::with_capacity(decimals + 8);
    write_exp(&mut out, &exact.round_sig(decimals + 1));
    out
}

/// `%w.dg` rendering (`d > 0`, unpadded), black-box verified against Stata 19.5 `string()`:
/// - `s = clamp(d, 2, w - 2)` significant digits, at most 19 (`d = 1` behaves like `d = 2`);
/// - `|x| >= 1` with `k <= s` integer digits: fixed with `s - k` decimals (trailing zeros
///   stripped);
/// - `k > s` integer digits: the value rounded to an integer when `k <= w - 2`;
/// - a rounding carry that adds an integer digit (`99999.5` at `%12.4g`) switches to
///   exponential with `max(1, k - 5)` mantissa decimals (`1.0e+05`, `1.00e+07`);
/// - 20 to 24 integer digits that fit in `w - 2` are exponential with `max(d, k) - 5` mantissa
///   decimals, at most 18;
/// - otherwise exponential with `max(1, min(s - 1, w - 7))` mantissa decimals for a two-digit
///   exponent and `max(0, min(s - 1, w - 8))` for a three-digit one (`3.e+200`);
/// - `c` inserts thousands separators when `d` and the integer digits are at most `w - 3` and
///   the result with its sign fits in `w`;
/// - `|x| < 1`: `s` significant digits in fixed form while they fit, else exponential.
///
/// The sign never takes a width position, and an exponential result may exceed `w`
/// (`string(1.234e10, "%5.1g")` is `1.2e+10`); `string()` returns `""` when `d >= w`.
fn render_g_digits(x: f64, width: usize, d: usize, comma: bool) -> String {
    if d >= width {
        return String::new();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let exact = Digits::new(x.abs());
    let w = width as i32;
    let asked = (d as i32).min(w - 2).max(2);
    let s = asked.min(SIG as i32);
    let join = |int_part: String, frac: &str| -> String {
        let tail = if frac.is_empty() { 0 } else { frac.len() + 1 };
        let commas = (int_part.len() - 1) / 3;
        let fits = sign.len() + int_part.len() + commas + tail <= width;
        let grouped = comma && fits && int_part.len().max(d) + 3 <= width;
        let int_part = if grouped {
            insert_commas(&int_part)
        } else {
            int_part
        };
        if frac.is_empty() {
            int_part
        } else {
            format!("{int_part}.{frac}")
        }
    };
    let exp_decimals = if exact.exp.unsigned_abs() >= 100 {
        (s - 1).min(w - 8).max(0) as usize
    } else {
        (s - 1).min(w - 7).max(1) as usize
    };
    // Exponential form after a rounding carry into a new leading digit, and of the integers that
    // have more digits than Stata keeps.
    let carry_exp = |k: i32| exp_text(&exact, (k.max(asked) - 5).clamp(1, SIG as i32 - 1) as usize);
    let body = if exact.exp >= 0 {
        let k = exact.exp + 1;
        let longest = (w - 2).min(24);
        if k <= s {
            let decimals = s - k;
            let r = exact
                .round_decimals(decimals)
                .unwrap_or_else(|| exact.round_sig(1));
            let (int_part, frac) = r.fixed(decimals as usize);
            if int_part.len() as i32 > s {
                carry_exp(k)
            } else {
                join(int_part, frac.trim_end_matches('0'))
            }
        } else if k > longest {
            exp_text(&exact, exp_decimals)
        } else if k > SIG as i32 {
            carry_exp(k)
        } else {
            let r = exact
                .round_decimals(0)
                .unwrap_or_else(|| exact.round_sig(1));
            let (int_part, _) = r.fixed(0);
            if int_part.len() as i32 > k {
                carry_exp(k)
            } else {
                join(int_part, "")
            }
        }
    } else {
        let fixed_sig = w.min(25) - 1 + exact.exp;
        let exp_sig = exp_mantissa_decimals(width, exact.exp) as i32 + 1;
        if fixed_sig >= exp_sig && fixed_sig >= 1 {
            let decimals = (w - 2).max(0).min(s - 1 - exact.exp);
            fraction_text(&exact, decimals)
        } else {
            exp_text(&exact, exp_decimals)
        }
    };
    format!("{sign}{body}")
}

/// [`render_f`] in whole numbers, which is quick. `false` without a character written for numbers
/// that take an exponent or have too many digits here.
///
/// Nothing is estimated: `x` times a power of ten is a whole number divided by a power of two.
fn write_exact_f(
    out: &mut impl Numerals,
    x: f64,
    width: usize,
    decimals: usize,
    comma: bool,
) -> bool {
    let a = x.abs();
    if decimals > 15 || a >= 1e18 {
        return false;
    }
    let bits = a.to_bits();
    let shift = (bits >> 52) as i32 - 1075;
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    let scaled = u128::from(mantissa) * u128::from(TEN[decimals]);
    let number = match shift {
        0.. => scaled << shift,
        -127..=-1 => {
            let half = 1_u128 << (-shift - 1);
            let (number, rest) = (scaled >> -shift, scaled & (2 * half - 1));
            number + u128::from(rest > half || (rest == half && number % 2 == 1))
        }
        // Zero, or far too small for a digit.
        _ => 0,
    };
    let Ok(number) = u64::try_from(number) else {
        return false;
    };
    let digits = |number: u64| number.checked_ilog10().map_or(1, |log| log as usize + 1);
    let (whole, part) = (number / TEN[decimals], number % TEN[decimals]);
    let sign = usize::from(x < 0.0);
    let tail = if decimals > 0 { decimals + 1 } else { 0 };
    let shown = sign + digits(whole) + (digits(whole) - 1) / 3 + tail;
    let comma = comma && shown <= width.min(FIXED_MAX);
    let below_one = a > 0.0 && a < 1.0;
    if !comma && !below_one && sign + digits(a as u64) + tail > width.clamp(8, FIXED_MAX) {
        return false;
    }
    let mut text = [0; 40];
    let mut start = text.len();
    let mut put = |b: u8| {
        start -= 1;
        text[start] = b;
    };
    let mut rest = part;
    for _ in 0..decimals {
        put(b'0' + (rest % 10) as u8);
        rest /= 10;
    }
    if decimals > 0 {
        put(b'.');
    }
    let (mut rest, mut place) = (whole, 0);
    loop {
        if comma && place > 0 && place % 3 == 0 {
            put(b',');
        }
        put(b'0' + (rest % 10) as u8);
        (rest, place) = (rest / 10, place + 1);
        if rest == 0 {
            break;
        }
    }
    if x < 0.0 {
        put(b'-');
    }
    out.text(std::str::from_utf8(&text[start..]).unwrap_or_default());
    true
}

/// `%w.df` rendering (unpadded): round-half-even fixed point. A number whose digits before the
/// rounding need more than `w` places (at least 8, at most 26) takes an exponent, one below 1
/// never does; commas are shown where the result has room for them.
fn render_f(x: f64, width: usize, decimals: usize, comma: bool) -> String {
    let mut out = String::new();
    if write_exact_f(&mut out, x, width, decimals, comma) {
        return out;
    }
    render_any_f(x, width, decimals, comma)
}

/// [`render_f`] of any number.
fn render_any_f(x: f64, width: usize, decimals: usize, comma: bool) -> String {
    use std::fmt::Write as _;
    let decimals = if decimals > FIXED_MAX { 0 } else { decimals };
    let x = if x == 0.0 { 0.0 } else { x };
    // With room for all of it: asking for more memory costs as much as the digits.
    let mut plain = String::with_capacity(width.clamp(8, 32));
    let _ = write!(plain, "{x:.decimals$}");
    let sign = if x < 0.0 { "-" } else { "" };
    if comma {
        let body = &plain[sign.len()..];
        let (int_part, frac) = body.split_at(body.find('.').unwrap_or(body.len()));
        let with_commas = format!("{sign}{}{frac}", insert_commas(int_part));
        if with_commas.len() <= width.min(FIXED_MAX) {
            return with_commas;
        }
    }
    let exact = Digits::new(x.abs());
    let tail = if decimals > 0 { decimals + 1 } else { 0 };
    let places = sign.len() + exact.exp.max(0) as usize + 1 + tail;
    if (x != 0.0 && exact.exp < 0) || places <= width.clamp(8, FIXED_MAX) {
        return plain;
    }
    // The overflow fallback keeps at most `d` mantissa decimals (all width-allowed ones for d=0).
    let cap = (decimals > 0).then_some(decimals);
    format!("{sign}{}", render_exp_auto(&exact, width, cap))
}

/// `%w.de` rendering (unpadded): at most the mantissa decimals `%w.0g` has room for, all of them
/// for `d = 0`.
fn render_e(x: f64, width: usize, decimals: usize) -> String {
    let cap = (decimals > 0).then_some(decimals);
    let sign = if x < 0.0 { "-" } else { "" };
    let text = render_exp_auto(&Digits::new(x.abs()), width, cap);
    format!("{sign}{text}")
}

// ===========================================================================
// %t date/time rendering
// ===========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum TimeToken {
    Literal(char),
    Code(&'static str),
}

/// The codes after `%t<unit>` or `%d`, taken apart once for all the values they show.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimeCodes(Vec<TimeToken>);

impl TimeCodes {
    fn max_width(&self) -> usize {
        self.0.iter().map(TimeToken::max_width).sum()
    }
}

const TIME_CODES: [&str; 44] = [
    "DAYNAME", "Dayname", "dayname", "Month", "month", ".sss", "a.m.", "A.M.", "Day", "day", "Mon",
    "mon", "JJJ", "jjj", ".ss", "CC", "cc", "YY", "yy", "NN", "nn", "DD", "dd", "Da", "da", "WW",
    "ww", "HH", "Hh", "hH", "hh", "MM", "mm", "SS", "ss", ".s", "am", "AM", "h", "q", "_", "+",
    "-", "/",
];

impl TimeToken {
    fn max_width(&self) -> usize {
        match self {
            Self::Literal(_) => 1,
            Self::Code(code) => match *code {
                "DAYNAME" | "Dayname" | "dayname" | "Month" | "month" => 9,
                ".sss" | "a.m." | "A.M." => 4,
                "Day" | "day" | "Mon" | "mon" | "JJJ" | "jjj" | ".ss" => 3,
                "h" | "q" => 1,
                _ => 2,
            },
        }
    }
}

/// Parse `%t<unit>` / `%d` detail codes: all modern `%t` codes, or (if modern fails) all legacy
/// single-letter codes; mixed modern + legacy strings are rejected (`None`).
fn parse_time_codes(codes: &str) -> Option<TimeCodes> {
    tokenize_time_codes(codes)
        .or_else(|| tokenize_time_codes(&translate_legacy_d_codes(codes)?))
        .map(TimeCodes)
}

fn translate_legacy_d_codes(codes: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = codes;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix('!') {
            let mut chars = after.chars();
            let c = chars.next()?;
            out.push('!');
            out.push(c);
            rest = chars.as_str();
            continue;
        }
        let mut chars = rest.chars();
        let c = chars.next()?;
        rest = chars.as_str();
        match c {
            'C' => out.push_str("CC"),
            'c' => out.push_str("cc"),
            'Y' => out.push_str("YY"),
            'y' => out.push_str("yy"),
            'M' => out.push_str("Month"),
            'L' => out.push_str("month"),
            'm' => out.push_str("Mon"),
            'l' => out.push_str("mon"),
            'N' => out.push_str("NN"),
            'n' => out.push_str("nn"),
            'D' => out.push_str("DD"),
            'd' => out.push_str("dd"),
            'J' => out.push_str("JJJ"),
            'j' => out.push_str("jjj"),
            'W' => out.push_str("WW"),
            'w' => out.push_str("ww"),
            'q' => out.push('q'),
            'h' => {
                if out.ends_with('h') {
                    out.push('+');
                }
                out.push('h');
            }
            '_' | '-' | '/' | '.' | ',' | ':' | '\'' => out.push(c),
            _ => return None,
        }
    }
    Some(out)
}

fn tokenize_time_codes(codes: &str) -> Option<Vec<TimeToken>> {
    let mut tokens = Vec::new();
    let mut rest = codes;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix('!') {
            let mut chars = after.chars();
            let c = chars.next()?;
            tokens.push(TimeToken::Literal(c));
            rest = chars.as_str();
            continue;
        }
        if let Some(code) = TIME_CODES.iter().find(|code| rest.starts_with(**code)) {
            rest = &rest[code.len()..];
            match *code {
                "_" => tokens.push(TimeToken::Literal(' ')),
                "+" => {}
                "-" => tokens.push(TimeToken::Literal('-')),
                "/" => tokens.push(TimeToken::Literal('/')),
                _ => tokens.push(TimeToken::Code(code)),
            }
            continue;
        }
        let mut chars = rest.chars();
        let c = chars.next()?;
        if matches!(c, '.' | ':' | ',' | '\'' | '\\') {
            tokens.push(TimeToken::Literal(c));
            rest = chars.as_str();
            continue;
        }
        return None;
    }
    Some(tokens)
}

fn push_capitalized(out: &mut String, name: &str) {
    let mut chars = name.chars();
    out.extend(chars.next().map(|first| first.to_ascii_uppercase()));
    out.push_str(chars.as_str());
}

/// `{n:02}`
fn push_two_digits(out: &mut String, n: i64) {
    if (0..100).contains(&n) {
        out.push(char::from(b'0' + (n / 10) as u8));
        out.push(char::from(b'0' + (n % 10) as u8));
    } else {
        use std::fmt::Write as _;
        let _ = write!(out, "{n:02}");
    }
}

struct TimeParts {
    year: i64,
    month: u32,
    day: u32,
    dow: usize,
    doy: i64,
    hour: i64,
    minute: i64,
    second: i64,
    millis: i64,
}

impl TimeParts {
    fn from_day_ms(days: i64, ms_in_day: i64) -> Self {
        let (year, month, day) = civil_from_days(days);
        // A leap second is second 60 of the last minute.
        let minutes = (ms_in_day / 60_000).min(24 * 60 - 1);
        let ms = ms_in_day - minutes * 60_000;
        Self {
            year,
            month,
            day,
            dow: (days + 5).rem_euclid(7) as usize,
            doy: days - days_from_civil(year, 1, 1) + 1,
            hour: minutes / 60,
            minute: minutes % 60,
            second: ms / 1000,
            millis: ms % 1000,
        }
    }

    fn write(&self, code: &str, out: &mut String) {
        use std::fmt::Write as _;
        let month_name = MONTH_NAMES[(self.month - 1) as usize];
        let day_name = DAY_NAMES[self.dow];
        let month = i64::from(self.month);
        let day = i64::from(self.day);
        let hour12 = if self.hour % 12 == 0 {
            12
        } else {
            self.hour % 12
        };
        let pm = self.hour >= 12;
        let week = ((self.doy - 1) / 7 + 1).min(52);
        let two = push_two_digits;
        let plain = |out: &mut String, n: i64| {
            let _ = write!(out, "{n}");
        };
        match code {
            "CC" => two(out, self.year / 100),
            "cc" => plain(out, self.year / 100),
            "YY" => two(out, self.year % 100),
            "yy" => plain(out, self.year % 100),
            "JJJ" => {
                let _ = write!(out, "{:03}", self.doy);
            }
            "jjj" => plain(out, self.doy),
            "Month" => push_capitalized(out, month_name),
            "month" => out.push_str(month_name),
            "Mon" => push_capitalized(out, &month_name[..3]),
            "mon" => out.push_str(&month_name[..3]),
            "NN" => two(out, month),
            "nn" => plain(out, month),
            "DD" => two(out, day),
            "dd" => plain(out, day),
            "DAYNAME" | "Dayname" => push_capitalized(out, day_name),
            "dayname" => out.push_str(day_name),
            "Day" => push_capitalized(out, &day_name[..3]),
            "day" => out.push_str(&day_name[..3]),
            "Da" => push_capitalized(out, &day_name[..2]),
            "da" => out.push_str(&day_name[..2]),
            "h" => plain(out, (month - 1) / 6 + 1),
            "q" => plain(out, (month - 1) / 3 + 1),
            "WW" => two(out, week),
            "ww" => plain(out, week),
            "HH" => two(out, self.hour),
            "Hh" => two(out, hour12),
            "hH" => plain(out, self.hour),
            "hh" => plain(out, hour12),
            "MM" => two(out, self.minute),
            "mm" => plain(out, self.minute),
            "SS" => two(out, self.second),
            "ss" => plain(out, self.second),
            ".s" => {
                out.push('.');
                plain(out, self.millis / 100);
            }
            ".ss" => {
                out.push('.');
                two(out, self.millis / 10);
            }
            ".sss" => {
                let _ = write!(out, ".{:03}", self.millis);
            }
            "am" | "pm" => out.push_str(if pm { "pm" } else { "am" }),
            "AM" | "PM" => out.push_str(if pm { "PM" } else { "AM" }),
            "a.m." | "p.m." => out.push_str(if pm { "p.m." } else { "a.m." }),
            _ => out.push_str(if pm { "P.M." } else { "A.M." }),
        }
    }
}

/// Convert a `%t` value of the given unit to `(days since 01jan1960, ms within day)`, where a leap
/// second is the 1000 ms after the end of its day; `None` outside Stata's representable calendar
/// range (years 100..=9999).
#[must_use]
pub fn time_value_to_day_ms(x: f64, unit: TimeUnit) -> Option<(i64, i64)> {
    let year_range = |y: i64| (100..=9999).contains(&y);
    match unit {
        TimeUnit::Clock => {
            let ms = x.floor();
            let days = (ms / MS_PER_DAY).floor();
            if days < MIN_STATA_DATE as f64 || days > MAX_STATA_DATE as f64 {
                return None;
            }
            let ms_in_day = (ms - days * MS_PER_DAY) as i64;
            Some((days as i64, ms_in_day))
        }
        TimeUnit::LeapClock => rustata_mata::MataReal::leap_clock(x),
        TimeUnit::Day => {
            let d = x.floor();
            (d >= MIN_STATA_DATE as f64 && d <= MAX_STATA_DATE as f64).then_some((d as i64, 0))
        }
        _ => {
            let v = x.floor();
            if v.abs() > 1e9 {
                return None;
            }
            let v = v as i64;
            let (year, month, day) = match unit {
                TimeUnit::Week => {
                    let year = 1960 + v.div_euclid(52);
                    let week = v.rem_euclid(52);
                    let start = stata_mdy(year, 1, 1)?;
                    let (y, m, d) = civil_from_days(start + 7 * week);
                    (y, i64::from(m), i64::from(d))
                }
                TimeUnit::Month => (1960 + v.div_euclid(12), v.rem_euclid(12) + 1, 1),
                TimeUnit::Quarter => (1960 + v.div_euclid(4), v.rem_euclid(4) * 3 + 1, 1),
                TimeUnit::Half => (1960 + v.div_euclid(2), v.rem_euclid(2) * 6 + 1, 1),
                _ => (v, 1, 1),
            };
            if !year_range(year) {
                return None;
            }
            Some((stata_mdy(year, month, day)?, 0))
        }
    }
}

fn render_time(x: f64, unit: TimeUnit, codes: Option<&TimeCodes>) -> Option<String> {
    use std::fmt::Write as _;
    let (days, ms_in_day) = time_value_to_day_ms(x, unit)?;
    let parts = TimeParts::from_day_ms(days, ms_in_day);
    let mut out = String::with_capacity(20);
    if let Some(TimeCodes(tokens)) = codes {
        for token in tokens {
            match token {
                TimeToken::Literal(c) => out.push(*c),
                TimeToken::Code(code) => parts.write(code, &mut out),
            }
        }
        return Some(out);
    }
    let v = x.floor() as i64;
    if matches!(unit, TimeUnit::Clock | TimeUnit::LeapClock | TimeUnit::Day) {
        parts.write("DD", &mut out);
        parts.write("mon", &mut out);
    }
    let _ = write!(out, "{:04}", parts.year);
    let _ = match unit {
        TimeUnit::Clock | TimeUnit::LeapClock => {
            for (before, code) in [(' ', "HH"), (':', "MM"), (':', "SS")] {
                out.push(before);
                parts.write(code, &mut out);
            }
            Ok(())
        }
        TimeUnit::Day | TimeUnit::Year => Ok(()),
        TimeUnit::Week => write!(out, "w{}", v.rem_euclid(52) + 1),
        TimeUnit::Month => write!(out, "m{}", parts.month),
        TimeUnit::Quarter => write!(out, "q{}", (parts.month - 1) / 3 + 1),
        TimeUnit::Half => write!(out, "h{}", (parts.month - 1) / 6 + 1),
    };
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(x: f64, fmt: &str) -> String {
        format_display(StataNum::Finite(x), fmt).expect("valid format")
    }

    /// Numbers of every size, with ties and neighbours of powers of ten.
    fn numbers() -> Vec<f64> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut numbers = vec![0.0, 5e-324, 1e-300, 0.5, 1.5, 2.5, 0.125, 0.375, 1e17, 1e18];
        for power in -20..=20 {
            let ten = 10_f64.powi(power);
            numbers.extend([ten.next_down(), ten, ten.next_up(), 0.5 * ten, 9.995 * ten]);
        }
        for _ in 0..3000 {
            let (whole, scale) = (
                random() % 1_000_000_007,
                10_f64.powi((random() % 14) as i32),
            );
            numbers.push(whole as f64 / scale);
            numbers.push((random() % 4096) as f64 / 64.0);
            numbers.push(f64::from_bits(random() % (0x7ff << 52)));
        }
        let negative: Vec<f64> = numbers.iter().map(|x| -x).collect();
        numbers.extend(negative);
        numbers
    }

    #[test]
    fn fixed_numbers_from_whole_numbers_are_those_of_the_library() {
        let mut quick = 0;
        for x in numbers() {
            for (width, decimals) in [(9, 0), (9, 2), (12, 4), (4, 1), (20, 15), (3, 2), (26, 8)] {
                for comma in [false, true] {
                    let mut text = String::new();
                    if write_exact_f(&mut text, x, width, decimals, comma) {
                        let wanted = render_any_f(x, width, decimals, comma);
                        assert_eq!(text, wanted, "{x:e} in %{width}.{decimals}f, {comma}");
                        quick += 1;
                    } else {
                        assert_eq!(text, "");
                    }
                }
            }
        }
        assert!(quick > 100_000, "{quick}");
    }

    /// Against digits that are taken from the text of the number and rounded one by one.
    #[test]
    fn rounded_digits_are_those_of_the_text() {
        for x in numbers().into_iter().filter(|x| *x > 0.0) {
            let text = format!("{x:.18e}");
            let (mantissa, exp) = text.split_once('e').unwrap();
            let digits: Vec<u8> = mantissa.bytes().filter(u8::is_ascii_digit).collect();
            let exact = Digits::new(x);
            assert_eq!(exact.numerals(), digits[..]);
            for n in 1..=22 {
                let mut wanted = digits.clone();
                wanted.resize(23, b'0');
                let mut wanted_exp: i32 = exp.parse().unwrap();
                let up = wanted[n] >= b'5';
                wanted.truncate(n);
                if up {
                    let nines = wanted
                        .iter()
                        .rev()
                        .take_while(|digit| **digit == b'9')
                        .count();
                    wanted.truncate(n - nines);
                    match wanted.last_mut() {
                        Some(last) => *last += 1,
                        None => {
                            wanted.push(b'1');
                            wanted_exp += 1;
                        }
                    }
                    wanted.resize(n, b'0');
                }
                let rounded = exact.round_sig(n);
                let is: Vec<u8> = (0..n).map(|k| b'0' + rounded.digit(k)).collect();
                assert_eq!(
                    (is, rounded.exp, rounded.len),
                    (wanted, wanted_exp, n),
                    "{x:e}"
                );
            }
        }
    }

    #[test]
    fn general_format_matches_stata() {
        assert_eq!(g(1.0 / 3.0, "%9.0g"), ".3333333");
        assert_eq!(g(123_456_789.0, "%9.0g"), "1.23e+08");
        assert_eq!(g(12_345_678.0, "%9.0g"), "1.23e+07");
        assert_eq!(g(12_345.678_9, "%9.0g"), "12345.68");
        assert_eq!(g(1.2345e-5, "%9.0g"), ".0000123");
        assert_eq!(g(1e-10, "%9.0g"), "1.00e-10");
        assert_eq!(g(1e300, "%9.0g"), "1.0e+300");
        assert_eq!(g(1_234_568.5, "%9.0g"), "1234569");
        assert_eq!(g(99_999.95, "%8.0g"), "99999.9");
        assert_eq!(g(99_999.95, "%7.0g"), "1.0e+05");
        assert_eq!(g(0.125, "%4.0g"), ".13");
        assert_eq!(g(0.0625, "%4.0g"), "6.3e-02");
        assert_eq!(g(0.0625, "%5.0g"), ".063");
        assert_eq!(g(2.5, "%3.0g"), "2.5e+00");
        assert_eq!(g(9.99999e-05, "%8.0g"), ".0001");
        assert_eq!(g(9.99999e-05, "%7.0g"), "1.0e-04");
        assert_eq!(g(1e-6, "%17.0g"), "1.0000000000e-06");
        assert_eq!(g(-1234.0, "%5.0g"), "-1.2e+03");
        assert_eq!(g(1.0 / 3.0, "%18.0g"), ".3333333333333333");
        assert_eq!(g(1e20, "%18.0g"), "1.00000000000e+20");
        assert_eq!(g(1e15, "%18.0g"), "1000000000000000");
        assert_eq!(g(0.0, "%9.0g"), "0");
        assert_eq!(g(0.0, "%3.0g"), "0.0e+00");
        // The commas take their places from the digits, in what the rounding made as well.
        assert_eq!(g(123_456.789, "%9.0gc"), "123,457");
        assert_eq!(g(1_234_567.0, "%9.0gc"), "1234567");
        assert_eq!(g(999.999_99, "%6.0gc"), "1,000");
        assert_eq!(g(-12_345_678.0, "%12.4gc"), "-12,345,678");
        // 19 significant digits, however wide the format is.
        assert_eq!(g(0.1, "%30.0g"), ".1000000000000000056");
        assert_eq!(g(123.456, "%40.30g"), "123.4560000000000031");
        // Small numbers have the places of a width of 25 at most.
        assert_eq!(g(1e-6, "%30.4g"), "1.000e-06");
        assert_eq!(g(0.000_02, "%30.4g"), ".00002");
        // Integers with more digits than that.
        assert_eq!(g(1.5e19, "%24.4g"), "1.500000000000000e+19");
        assert_eq!(g(1.5e20, "%22.4g"), "1.500e+20");
        assert_eq!(g(1.5e25, "%30.4g"), "1.500e+25");
    }

    #[test]
    fn fixed_and_exponential_formats_match_stata() {
        assert_eq!(g(1.0 / 3.0, "%9.2f"), "0.33");
        assert_eq!(g(2.5, "%9.0f"), "2");
        assert_eq!(g(-0.1, "%9.0f"), "-0");
        assert_eq!(g(123_456.0, "%6.1f"), "123456.0");
        assert_eq!(g(1_234_567.0, "%6.1f"), "1.2e+06");
        assert_eq!(g(123_456.0, "%4.2f"), "1.2e+05");
        assert_eq!(g(123_456_789.0, "%9.2f"), "1.23e+08");
        assert_eq!(g(1_234_567.5, "%12.2fc"), "1,234,567.50");
        assert_eq!(g(12_345_678.0, "%9.0fc"), "12345678");
        assert_eq!(g(1.0 / 3.0, "%10.3e"), "3.333e-01");
        assert_eq!(g(-12_345.0, "%9.2e"), "-1.23e+04");
        assert_eq!(g(4_345.0, "%9.2e"), "4.35e+03");
        // The digits before the rounding decide whether the number fits.
        assert_eq!(g(999_999.999_999, "%9.2f"), "1000000.00");
        assert_eq!(g(99_999.999_999_9, "%9.2fc"), "100000.00");
        assert_eq!(g(-0.000_042_8, "%9.7f"), "-0.0000428");
        assert_eq!(g(123_456.0, "%30.20f"), "1.234560000000000000e+05");
        // The exponent before the rounding decides how many decimals there is room for.
        assert_eq!(g(-9.96e-100, "%9.2e"), "-1.0e-99");
        assert_eq!(g(9.995e99, "%9.2e"), "1.00e+100");
        assert_eq!(g(9.96e-100, "%9.0g"), "1.0e-99");
    }

    #[test]
    fn date_formats_match_stata() {
        assert_eq!(g(21_929.0, "%td"), "15jan2020");
        assert_eq!(g(-1.0, "%td"), "31dec1959");
        assert_eq!(g(23_134.0, "%tdnn/dd/CCYY"), "5/4/2023");
        assert_eq!(g(23_134.0, "%tdDD/NN/CCYY"), "04/05/2023");
        assert_eq!(g(23_134.0, "%tdMon_dd,_CCYY"), "May 4, 2023");
        assert_eq!(g(23_134.0, "%tddd-Mon-YY"), "4-May-23");
        assert_eq!(g(1_234e9, "%tcHH:MM:SS"), "09:46:40");
        assert_eq!(g(1_234e9, "%tcnn/dd/ccYY_hh:MM"), "2/7/1999 9:46");
        assert_eq!(g(12_345e9, "%tchh:MM_AM"), "10:40 PM");
        assert_eq!(g(1_234e9, "%tc"), "07feb1999 09:46:40");
        assert_eq!(
            g(1500.0, "%tcDDmonCCYY_HH:MM:SS.sss"),
            "01jan1960 00:00:01.500"
        );
        assert_eq!(g(720.0, "%tm"), "2020m1");
        assert_eq!(g(150.0, "%ty"), "0150");
        assert_eq!(
            format_display_padded(StataNum::Finite(21_929.0), "%tdnn/dd/CCYY").as_deref(),
            Some(" 1/15/2020")
        );
    }

    #[test]
    fn date_parsing_matches_stata() {
        let p =
            |s: &str, m: &str, t: Option<f64>| parse_date_with_mask(s.as_bytes(), m.as_bytes(), t);
        assert_eq!(p("15jan2020", "DMY", None), Some(21_929));
        assert_eq!(p("2020-01-15", "YMD", None), Some(21_929));
        assert_eq!(p("20200115", "YMD", None), Some(21_929));
        assert_eq!(p("20200115", "YMD", Some(2050.0)), None);
        assert_eq!(p("15012020", "DMY", Some(2050.0)), Some(21_929));
        assert_eq!(p("15/01/99", "DM19Y", None), Some(14_259));
        assert_eq!(p("15/01/2020", "DM19Y", None), Some(21_929));
        assert_eq!(p("January 15, 2020", "MDY", None), Some(21_929));
        assert_eq!(p("15 ja 2020", "DMY", None), None);
        assert_eq!(p("2020-01-15 10:30", "YMD", None), None);
        assert_eq!(p("15/01/20", "DMY", None), None);
        assert_eq!(p("15/01/20", "DMY", Some(2030.0)), Some(21_929));
        assert_eq!(p("15/01/99", "DM20Y", Some(2030.0)), None);
    }

    #[test]
    fn real_parsing_matches_stata() {
        assert_eq!(parse_stata_real(b" 1e3 "), StataNum::Finite(1000.0));
        assert_eq!(parse_stata_real(b"1d3"), StataNum::Finite(1000.0));
        assert_eq!(parse_stata_real(b"5."), StataNum::Finite(5.0));
        assert_eq!(parse_stata_real(b"-.5"), StataNum::Finite(-0.5));
        assert_eq!(parse_stata_real(b".a"), StataNum::Missing(StataMissing::A));
        for bad in [
            "", ".", "abc", "1,000", "0x10", "inf", "12abc", "1 2", "1e400",
        ] {
            assert_eq!(
                parse_stata_real(bad.as_bytes()),
                StataNum::Missing(StataMissing::Dot),
                "{bad}"
            );
        }
    }

    #[test]
    fn row_capture_arena_bounds_memory_across_passes_and_overwrites() {
        let session = StataSession::new(std::env::temp_dir());
        // 1. Multi-pass loop with unchanged transcript length (simulating `foreach` / sub-do):
        //    arena must reset on `row < last_row` and stay O(N), not O(N * K).
        for _pass in 0..50 {
            for r in 0..20 {
                let caps = vec![Some(format!("full-{r}")), Some(format!("grp-{r}"))];
                record_row_captures(&session, Some(r), &caps);
            }
        }
        ROW_CAPTURES.with(|cell| {
            let state = cell.borrow();
            assert_eq!(state.base_row, Some(0));
            assert_eq!(state.dense.len(), 20);
            assert!(state.sparse.is_empty());
            assert_eq!(state.groups.len(), 40);
            assert!(state.text_buf.len() < 400);
        });
        assert_eq!(
            row_capture_at(&session, Some(5), 1),
            Some("grp-5".to_string())
        );

        // 2. High-offset pass followed by low-offset pass resets `base_row` instead of spilling
        //    low rows into `sparse`.
        record_row_single_capture(&session, Some(100_000), "high");
        record_row_single_capture(&session, Some(0), "low0");
        record_row_single_capture(&session, Some(1), "low1");
        ROW_CAPTURES.with(|cell| {
            let state = cell.borrow();
            assert_eq!(state.base_row, Some(0));
            assert_eq!(state.dense.len(), 2);
            assert!(state.sparse.is_empty());
            assert_eq!(state.groups.len(), 2);
        });
        assert_eq!(
            row_capture_at(&session, Some(0), 0),
            Some("low0".to_string())
        );

        // 3. Repeated 1-row overwrites (`N == 1`, `row == last_row`) and chained same-row
        //    `regexm` calls reclaim the tail record in place (`O(1)`).
        record_row_empty_or_clear(&session, None);
        for iter in 0..100 {
            let caps = vec![Some(format!("iter-{iter}"))];
            record_row_captures(&session, Some(0), &caps);
        }
        ROW_CAPTURES.with(|cell| {
            let state = cell.borrow();
            assert_eq!(state.groups.len(), 1);
            assert_eq!(state.text_buf, "iter-99");
        });

        // Tail overwrite followed by non-match reclaims tail bytes as well.
        record_row_empty_or_clear(&session, Some(0));
        ROW_CAPTURES.with(|cell| {
            let state = cell.borrow();
            assert!(state.groups.is_empty());
            assert!(state.text_buf.is_empty());
        });
    }

    #[test]
    fn write_display_trimmed_matches_format_display_across_formats() {
        let formats = [
            "%3.0g", "%4.0g", "%8.0g", "%9.0g", "%10.0g", "%10.0gc", "%12.0g", "%12.4g", "%-10.0g",
            "%08.0g", "%9.2f", "%12.2fc", "%9.2e", "%td",
        ];
        let values = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            42.0,
            -999.0,
            1000.0,
            999_999.0,
            1_000_000.0,
            99_999_999.0,
            100_000_000.0,
            0.123_456_789,
            -0.000_000_5,
            1.234_567_89e15,
            -1.234_567_89e-12,
            21_929.0,
        ];
        for fmt in formats {
            let parsed = parse_display_format(fmt).expect(fmt);
            for x in values {
                let expected = format_display(StataNum::Finite(x), fmt)
                    .expect(fmt)
                    .trim()
                    .to_string();
                let mut got = String::new();
                assert!(write_display_trimmed(&mut got, &parsed, x));
                assert_eq!(got, expected, "fmt={fmt} x={x}");
            }
        }
    }
}
