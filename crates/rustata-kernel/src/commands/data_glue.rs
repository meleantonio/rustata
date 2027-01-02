//! Census-backed `[D]`/`[P]` data glue: small data-management, file and session
//! commands plus nonparametric statistics.
//!
//! Every observable result was established by black-box differential execution against
//! StataNow/SE 19.5 (`crates/rustata-stata-test/tests/data_parity/data_glue_fn_parity.rs`):
//!
//! - `centile` (`r(c_#)`, `r(lb_#)`, `r(ub_#)`, `r(N)`, `r(n_cent)`, `r(centiles)`): the
//!   `(n+1)p` interpolated centile; the default CI interpolates between the order statistics
//!   bracketing the binomial `alpha/2` and `1-alpha/2` points (`cci` takes the outer order
//!   statistics), `normal` uses `sqrt(p(1-p)/n)/f` with `f` the fitted normal density at the
//!   centile, `meansd` the normal quantile `mean + z_p sd` with `sd sqrt(1/n + z_p^2/(2(n-1)))`;
//! - `signrank` (signed ranks of the differences; zeros are ranked but carry no sign;
//!   `r(Var_a)` is a quarter of the sum of squared nonzero ranks; exact tails by enumeration);
//! - `ksmirnov` (two-sample `by()` and one-sample `= exp`; `r(p_cor)` is
//!   `normal(invnormal(p) + 1.04/min + 2.09/max - 1.35/sqrt(m))`, the one-sample `max` term
//!   absent; `exact` replaces it by the exact permutation `r(p_exact)`);
//! - `pwcorr` (pairwise `r(C)`, `r(Nobs)`, `sig`'s `r(sig)`, `r(rho)`/`r(N)` of the first pair,
//!   `aweight`s and `fweight`s);
//! - `xtile` (byte categories from `_pctile` cut points, labelled `# quantiles of exp`) and
//!   `cumul` (float ECDF labelled `ECDF of var`);
//! - the file and session commands documented on their functions below.

use std::collections::HashMap;

use rustata_mata::pairwise::place_of_pair;
use statrs::distribution::{Binomial, Continuous, ContinuousCDF, DiscreteCDF, Normal, StudentsT};

use crate::commands::by_group::ByGroup;
use crate::commands::nonparam::midranks;
use crate::commands::result_tables::{self, CentileRow, CentileRows};
use crate::commands::stats::{UsedRows, resolve_varlist_as_listed};
use crate::commands::vars_egen::lookup_value_label;
use crate::commands::{
    RowSelection, eval_row_selection, extract_if_in, parse_options, resolve_varlist, split_options,
};
use crate::dataset::types::stata_f64_sort_key;
use crate::dataset::{
    ColumnData, FxBuildHasher, PackedByte, PackedCol, PackedDouble, PackedInt, PackedLong,
    PackedNum, StataNum, StataValue, StataVariable, sort_key_row_pairs_with_threads, sort_numbers,
};
use crate::estimation::pairwise::sums_of_pairs;
use crate::estimation::sample::{WeightKind, WeightSpec, extract_weight_clause};
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, FLAT_BLOCK_LEN, eval_expr, eval_numeric_bound, parse_expr,
};
use crate::session::column_summary::compensated_sum;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

mod files;
pub(crate) use files::{is_web_address, writes_to_the_web};
mod misc;
mod putdocx;
mod unzip;
pub mod windows;

pub(crate) use files::{PostHandle, exec_post, exec_type, post_expressions, post_row};
pub(crate) use misc::{c_setting, exec_set_option};

/// Session state of the data-glue commands ([`StataSession::data_glue_state`]).
#[derive(Debug, Clone, Default)]
pub struct GlueState {
    /// Open `postfile` handles by name.
    pub(crate) posts: std::collections::BTreeMap<String, PostHandle>,
    /// `pause on|off`.
    pub(crate) pause_on: bool,
    /// Values of the accepted-and-recorded `set` options (`maxvar`, `rmsg`, ...).
    pub(crate) settings: std::collections::BTreeMap<String, String>,
    /// Active in-memory `putdocx` document (`putdocx begin` .. `putdocx save|clear`).
    pub(crate) putdocx: Option<putdocx::PutDocxDocument>,
    /// Rich Stata-style `table` layouts keyed by collection name for `putdocx collect`.
    pub(crate) collect_layouts: std::collections::BTreeMap<String, putdocx::CollectDocxLayout>,
    /// What `browse`, `edit` and `doedit` asked the host to show.
    windows: windows::Windows,
}

impl GlueState {
    /// The options of `set`: all that a fit may read here. No `..` here: whoever adds a field has to
    /// say whether a fit may read it. If in doubt it may not: a fit that uses any other field, with
    /// [`StataSession::data_glue_state`], is not kept.
    pub(crate) const fn options(&self) -> &std::collections::BTreeMap<String, String> {
        let Self {
            settings,
            // Files, `putdocx`, windows, and the pause between commands.
            posts: _,
            pause_on: _,
            putdocx: _,
            collect_layouts: _,
            windows: _,
        } = self;
        settings
    }
}

fn opt_is(name: &str, full: &str, min: usize) -> bool {
    name.len() >= min && full.starts_with(name)
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

/// `erfc(x)` to near double precision: a positive-term series of `erf` below 1.5, the
/// continued fraction (modified Lentz) above.
fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x > 27.0 {
        return 0.0;
    }
    if x < 1.5 {
        // erf(x) = 2/sqrt(pi) exp(-x^2) sum 2^n x^(2n+1) / (1*3*...*(2n+1)).
        let mut term = x;
        let mut sum = x;
        let mut n = 0.0;
        loop {
            n += 1.0;
            term *= 2.0 * x * x / (2.0 * n + 1.0);
            sum += term;
            if term <= sum * 1e-17 || n > 500.0 {
                break;
            }
        }
        return 1.0 - 2.0 / std::f64::consts::PI.sqrt() * (-x * x).exp() * sum;
    }
    let tiny = 1e-300;
    let mut f = x;
    let mut c = x;
    let mut d = 0.0;
    for k in 1..20_000 {
        let a = f64::from(k) / 2.0;
        d = x + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        d = 1.0 / d;
        c = x + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (-x * x).exp() / std::f64::consts::PI.sqrt() / f
}

/// The standard normal CDF (Stata `normal()`), accurate to a few ulps.
pub(crate) fn norm_cdf(z: f64) -> f64 {
    0.5 * erfc(-z / std::f64::consts::SQRT_2)
}

/// The standard normal quantile (Stata `invnormal()`): Acklam's approximation polished by
/// Halley steps on [`norm_cdf`].
pub(crate) fn norm_inv(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    let mut x = std_normal().inverse_cdf(p);
    for _ in 0..3 {
        let e = norm_cdf(x) - p;
        let u = e * (2.0 * std::f64::consts::PI).sqrt() * (x * x / 2.0).exp();
        x -= u / (1.0 + x * u / 2.0);
    }
    x
}

fn scalar(value: f64) -> StataScalar {
    StataScalar::from_f64(value)
}

fn cell(value: f64) -> MatrixCell {
    if value.is_finite() {
        MatrixCell::Finite(value)
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

/// Evaluate a numeric expression at every observation.
pub(crate) fn eval_numeric(
    session: &StataSession,
    source: &str,
) -> Result<Vec<StataNum>, SessionError> {
    let expr = parse_expr(source)?;
    if let Some(values) = eval_numeric_bound(&expr, session) {
        return Ok(values);
    }
    (0..session.dataset().n_obs())
        .map(|row| eval_expr(&expr, session, Some(row))?.as_num())
        .collect()
}

/// The values of an expression in the rows of a sample.
pub(crate) struct SampleValues<'a> {
    sample: &'a RowSelection,
    /// The rows of the sample.
    count: usize,
    values: Vec<StataNum>,
    /// Whether `values` has one for each row of the sample, not of the data.
    of_sample: bool,
}

impl SampleValues<'_> {
    /// Calls `f` with each row of the sample, in ascending order, and its value.
    pub(crate) fn for_each(&self, mut f: impl FnMut(usize, StataNum)) {
        if self.of_sample {
            let mut place = 0;
            self.sample.for_each_row(|row| {
                f(row, self.values[place]);
                place += 1;
            });
        } else {
            self.sample.for_each_row(|row| f(row, self.values[row]));
        }
    }
}

/// The values of `bound`, which neither draws numbers nor adds them up, in some rows.
pub(crate) fn values_in_rows(
    bound: &BoundNumExpr,
    context: &BoundEvalCtx<'_>,
    mut rows: impl Iterator<Item = usize>,
) -> Vec<StataNum> {
    let columns = bound.prepare_cols(context);
    let mut values = Vec::with_capacity(rows.size_hint().0);
    let (mut block, mut cells) = ([0; FLAT_BLOCK_LEN], [0.0; FLAT_BLOCK_LEN]);
    loop {
        let mut n = 0;
        for (place, row) in block.iter_mut().zip(&mut rows) {
            *place = row;
            n += 1;
        }
        if n == 0 {
            return values;
        }
        bound.eval_rows_packed_prepared(&columns, context, &block[..n], &mut cells[..n]);
        let cells = cells[..n].iter().map(|&cell| PackedDouble::from_raw(cell));
        values.extend(cells.map(PackedDouble::to_stata_num));
    }
}

/// The values of a numeric expression in the rows of `sample`. The errors are those of
/// [`eval_numeric`], also from other rows.
pub(crate) fn eval_numeric_in<'a>(
    session: &StataSession,
    source: &str,
    sample: &'a RowSelection,
) -> Result<SampleValues<'a>, SessionError> {
    let count = sample.count();
    let expr = parse_expr(source)?;
    // An expression that draws numbers, adds up or can fail needs all rows.
    if count < session.dataset().n_obs() / 4
        && let Some(bound) = BoundNumExpr::compile(&expr, session, None, false)
        && !bound.has_running_sum()
    {
        let few = |values| SampleValues {
            sample,
            count,
            values,
            of_sample: true,
        };
        if let BoundNumExpr::Const(value) = bound {
            return Ok(few(vec![value; count]));
        }
        let context = BoundEvalCtx::from_session(session);
        return Ok(few(values_in_rows(&bound, &context, sample.rows())));
    }
    Ok(SampleValues {
        sample,
        count,
        values: eval_numeric(session, source)?,
        of_sample: false,
    })
}

/// The common `[varlist] [if] [in] [weight]` front of a command: `(varlist text, sample mask,
/// weight)`.
struct Front {
    varlist: String,
    mask: Vec<bool>,
    weight: Option<WeightSpec>,
}

fn parse_front(session: &StataSession, main: &str) -> Result<Front, SessionError> {
    let front = parse_front_rows(session, main)?;
    let mask = match front.sample {
        RowSelection::Mask(mask) => mask,
        sample => sample.to_mask(session.dataset().n_obs()),
    };
    Ok(Front {
        varlist: front.varlist,
        mask,
        weight: front.weight,
    })
}

/// [`Front`] with the rows of the sample instead of a mark for each row. A command that reads only
/// these takes no longer on large data than on small ones.
struct FrontRows {
    varlist: String,
    sample: RowSelection,
    weight: Option<WeightSpec>,
}

fn parse_front_rows(session: &StataSession, main: &str) -> Result<FrontRows, SessionError> {
    let (main, weight) = extract_weight_clause(main)?;
    let (varlist, if_expr, in_range) = extract_if_in(&main)?;
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    Ok(FrontRows {
        varlist,
        sample,
        weight,
    })
}

/// The sort of all rows by a computed variable that only some rows have. If these are the
/// `first_rows` of the data, `value` gives theirs, and none for the rows behind them.
fn count_sort_of_kept(
    session: &StataSession,
    first_rows: bool,
    value: impl Fn(usize) -> Option<f64>,
) {
    if !first_rows {
        // A missing value stands in front of a number.
        return session.skip_sort(session.dataset().n_obs());
    }
    let missing = StataNum::Missing(StataMissing::Dot);
    session.inner_sort_by_values(|row| value(row).map_or(missing, StataNum::Finite));
}

/// Per-observation weights (`None` where the weight is missing, which drops the observation);
/// `fweight`s must be nonnegative integers (`r(401)`) and every weight nonnegative (`r(402)`).
pub(crate) fn weight_values(
    session: &StataSession,
    weight: Option<&WeightSpec>,
    allowed: &[WeightKind],
) -> Result<Option<Vec<Option<f64>>>, SessionError> {
    let Some(spec) = weight else {
        return Ok(None);
    };
    if !allowed.contains(&spec.kind) {
        return Err(SessionError::runtime(
            101,
            format!("{}s not allowed", spec.kind.stata_name()),
        ));
    }
    let values = eval_numeric(session, &spec.expr)?;
    let mut out = Vec::with_capacity(values.len());
    for v in values {
        match v {
            StataNum::Finite(w) => {
                if w < 0.0 {
                    return Err(SessionError::runtime(402, "negative weights encountered"));
                }
                if spec.kind == WeightKind::Frequency && w.fract() != 0.0 {
                    return Err(SessionError::runtime(
                        401,
                        "may not use noninteger frequency weights",
                    ));
                }
                out.push(Some(w));
            }
            StataNum::Missing(_) => out.push(None),
        }
    }
    Ok(Some(out))
}

/// The cells of the variable `name`, which exists.
fn cells<'a>(session: &'a StataSession, name: &str) -> &'a ColumnData {
    let variable = session.dataset().variable(name);
    variable.expect("a variable of the data").data()
}

fn finite_cell(cells: &ColumnData, row: usize) -> Option<f64> {
    cells.get_num(row).and_then(StataNum::finite)
}

fn numeric_vars(session: &StataSession, raw: &str) -> Result<Vec<String>, SessionError> {
    let vars = resolve_varlist(session.dataset(), raw, true)?;
    for v in &vars {
        if session
            .dataset()
            .variable(v)
            .is_some_and(|var| var.storage_type().is_string())
        {
            return Err(SessionError::type_mismatch(format!(
                "{v}: string variable not allowed"
            )));
        }
    }
    Ok(vars)
}

/// The numeric variables of a list as often as it names them, and the string variables, which
/// some commands leave out.
pub(crate) fn numeric_as_listed(
    session: &StataSession,
    raw: &str,
) -> Result<(Vec<String>, Vec<String>), SessionError> {
    let listed = resolve_varlist_as_listed(session.dataset(), raw.trim(), true)?;
    let numeric = |v: &StataVariable| v.storage_type().is_numeric();
    let variable = |name: &String| session.dataset().variable(name).is_some_and(numeric);
    Ok(listed.into_iter().partition(variable))
}

fn level_option(session: &StataSession, arg: Option<&str>) -> Result<f64, SessionError> {
    let Some(arg) = arg else {
        return Ok(session_level(session));
    };
    let level: f64 = arg
        .trim()
        .parse()
        .map_err(|_| SessionError::syntax(format!("level({arg}) invalid")))?;
    if !(10.0..=99.99).contains(&level) {
        return Err(SessionError::runtime(
            198,
            "level() must be between 10 and 99.99 inclusive",
        ));
    }
    Ok(level)
}

fn session_level(session: &StataSession) -> f64 {
    match crate::runtime::expr::eval_scalar_expr(session, "c(level)") {
        Ok(StataScalar::Float(v)) => v,
        _ => 95.0,
    }
}

// =============================================================================================
// centile
// =============================================================================================

/// `x(i)` of the 1-based order statistics, clamped to `[x(1), x(n)]`.
fn order_stat(sorted: &[f64], i: i64) -> f64 {
    let n = sorted.len() as i64;
    sorted[(i.clamp(1, n) - 1) as usize]
}

/// The binomial confidence bound of the `p` centile at tail point `target`: the order
/// statistics `x(j+1)`/`x(j+2)` where `F(j) <= target < F(j+1)` (`F` the `Bin(n, p)` CDF),
/// interpolated (or, with `cci`, the outer one). Also whether the sample ends before it.
fn binomial_bound(sorted: &[f64], p: f64, target: f64, upper: bool, cci: bool) -> (f64, bool) {
    let n = sorted.len() as u64;
    let Ok(binom) = Binomial::new(p, n) else {
        return (f64::NAN, false);
    };
    let cdf = |k: i64| if k < 0 { 0.0 } else { binom.cdf(k as u64) };
    // j: the largest k in [-1, n] with F(k) <= target. F(j) is below the target, F(above) is not.
    let (mut j, mut above) = (-1, n as i64 + 1);
    while above - j > 1 {
        let middle = (j + above) / 2;
        if cdf(middle) <= target {
            j = middle;
        } else {
            above = middle;
        }
    }
    let (a, b) = (j + 1, j + 2);
    if cci {
        let i = if upper { b } else { a };
        return (order_stat(sorted, i), !(1..=n as i64).contains(&i));
    }
    if a < 1 {
        return (sorted[0], true);
    }
    if b > n as i64 {
        return (sorted[sorted.len() - 1], true);
    }
    let (fa, fb) = (cdf(j), cdf(j + 1));
    let frac = if fb > fa {
        (target - fa) / (fb - fa)
    } else {
        0.0
    };
    let (xa, xb) = (order_stat(sorted, a), order_stat(sorted, b));
    (xa + frac * (xb - xa), false)
}

/// The `(n+1)p` interpolated centile of `sorted`.
pub(super) fn interpolated_centile(sorted: &[f64], pct: f64) -> f64 {
    let n = sorted.len();
    let r = (n as f64 + 1.0) * pct / 100.0;
    if r < 1.0 {
        return sorted[0];
    }
    if r >= n as f64 {
        return sorted[n - 1];
    }
    let i = r.floor() as usize;
    let frac = r - i as f64;
    sorted[i - 1] + frac * (sorted[i] - sorted[i - 1])
}

/// `centile [varlist] [if] [in] [, centile(numlist) cci normal meansd level(#)]`.
fn exec_centile(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut centiles = vec![50.0];
    let (mut cci, mut normal, mut meansd) = (false, false, false);
    let mut level_arg: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.as_str();
        match opt.arg.as_deref() {
            Some(arg) if opt_is(name, "centile", 1) => {
                centiles = crate::commands::vars_egen::parse_numlist(arg)?;
            }
            Some(arg) if opt_is(name, "level", 1) => level_arg = Some(arg.to_string()),
            None if name == "cci" => cci = true,
            None if opt_is(name, "normal", 1) => normal = true,
            None if opt_is(name, "meansd", 1) => meansd = true,
            _ => return Err(SessionError::option_not_allowed(name)),
        }
    }
    if [cci, normal, meansd].iter().filter(|b| **b).count() > 1 {
        return Err(SessionError::syntax(
            "only one of cci, normal and meansd may be specified",
        ));
    }
    if centiles.iter().any(|c| !(0.0..=100.0).contains(c)) {
        return Err(SessionError::runtime(125, "centile() out of range"));
    }
    let front = parse_front_rows(session, main)?;
    if front.weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let level = level_option(session, level_arg.as_deref())?;
    let alpha = 1.0 - level / 100.0;
    let vars = numeric_as_listed(session, &front.varlist)?.0;
    let z = norm_inv(1.0 - alpha / 2.0);
    let mut results: Vec<(f64, f64, f64)> = Vec::new();
    let mut n_last = 0usize;
    let mut tables: Vec<CentileRows> = Vec::new();
    for var in &vars {
        let column = cells(session, var);
        let rows = || front.sample.rows();
        let mut xs: Vec<f64> = rows().filter_map(|row| finite_cell(column, row)).collect();
        if front.sample.is_empty() {
            session.inner_sort_by_names(std::slice::from_ref(var));
        } else {
            let n_obs = session.dataset().n_obs();
            session.inner_sort_of_rows(n_obs, rows(), std::slice::from_ref(var));
        }
        xs.sort_by(f64::total_cmp);
        n_last = xs.len();
        results.clear();
        let mut at_end: Vec<bool> = Vec::new();
        if xs.is_empty() {
            results.resize(centiles.len(), (f64::NAN, f64::NAN, f64::NAN));
            tables.push(CentileRows {
                name: var.clone(),
                format: String::new(),
                n: 0,
                rows: Vec::new(),
            });
            continue;
        }
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let sd = (xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)).sqrt();
        for &pct in &centiles {
            let p = pct / 100.0;
            let mut held = false;
            let row = if meansd {
                let zp = if p <= 0.0 || p >= 1.0 {
                    f64::NAN
                } else {
                    norm_inv(p)
                };
                let c = mean + zp * sd;
                let se = sd * (1.0 / n + zp * zp / (2.0 * (n - 1.0))).sqrt();
                (c, c - z * se, c + z * se)
            } else {
                let c = interpolated_centile(&xs, pct);
                if normal {
                    let dens = std_normal().pdf((c - mean) / sd) / sd;
                    let se = (p * (1.0 - p) / n).sqrt() / dens;
                    (c, c - z * se, c + z * se)
                } else {
                    let (lb, low) = binomial_bound(&xs, p, alpha / 2.0, false, cci);
                    let (ub, high) = binomial_bound(&xs, p, 1.0 - alpha / 2.0, true, cci);
                    held = low || high;
                    (c, lb, ub)
                }
            };
            at_end.push(held);
            results.push(row);
        }
        let rows = (centiles.iter().zip(&results).zip(&at_end))
            .map(|((&percent, &(c, lb, ub)), &held)| CentileRow {
                percent,
                values: [c, lb, ub],
                held,
            })
            .collect();
        let variable = session.dataset().variable(var);
        tables.push(CentileRows {
            name: var.clone(),
            format: variable.map_or_else(String::new, |v| v.display_format.clone()),
            n: xs.len(),
            rows,
        });
    }
    let method = match (cci, normal, meansd) {
        (true, ..) => (58, "Binomial exact"),
        (_, true, _) => (35, "-- Normal, based on observed centiles --"),
        (.., true) => (35, "-- Normal, based on mean and std. dev.--"),
        _ => (58, "Binom. interp."),
    };
    let r = session.r_returns_mut();
    r.clear();
    let names: Vec<String> = centiles
        .iter()
        .map(|c| crate::session::format_stata_number(*c))
        .collect();
    r.set_macro("centiles", names.join(" "));
    for (i, (c, lb, ub)) in results.iter().enumerate() {
        r.set_scalar(format!("c_{}", i + 1), scalar(*c));
        r.set_scalar(format!("lb_{}", i + 1), scalar(*lb));
        r.set_scalar(format!("ub_{}", i + 1), scalar(*ub));
    }
    r.set_scalar("N", scalar(n_last as f64));
    r.set_scalar("n_cent", scalar(centiles.len() as f64));
    session.write_output_line(&result_tables::centiles(method, level, &tables));
    Ok(())
}

// =============================================================================================
// signrank
// =============================================================================================

/// `signrank varname = exp [if] [in] [, exact noexact]`.
///
/// Black-box Stata 19.5: the exact p-value is printed without `exact` for up to 200
/// observations, with it for up to 2,000 (r(459) beyond), never with `noexact`.
fn exec_signrank(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut want_exact: Option<bool> = None;
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), &opt.arg) {
            ("exact" | "noexact", None) if want_exact.is_none() => {
                want_exact = Some(opt.name == "exact");
            }
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let (lhs, rhs) = main
        .split_once('=')
        .ok_or_else(|| SessionError::syntax("signrank requires varname = exp"))?;
    let front = parse_front_rows(session, &format!("{lhs} {}", if_in_tail(rhs)))?;
    if front.weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let vars = numeric_vars(session, &front.varlist)?;
    let [var] = vars.as_slice() else {
        return Err(SessionError::syntax("signrank requires one variable"));
    };
    let rhs_values = eval_numeric_in(session, expression_head(rhs), &front.sample)?;
    let values = cells(session, var);
    let mut diffs: Vec<f64> = Vec::with_capacity(rhs_values.count);
    let mut first_rows = true;
    rhs_values.for_each(|row, rhs| {
        if let (Some(a), Some(b)) = (finite_cell(values, row), rhs.finite()) {
            first_rows &= row == diffs.len();
            diffs.push(a - b);
        }
    });
    count_sort_of_kept(session, first_rows, |row| diffs.get(row).map(|d| d.abs()));
    let n = diffs.len();
    if n == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if want_exact == Some(true) && n > 2000 {
        let what = "number of observations must be <= 2,000 for exact option";
        return Err(SessionError::runtime(459, what));
    }
    let abs: Vec<f64> = diffs.iter().map(|d| d.abs()).collect();
    let (ranks, _) = midranks(&abs);
    let (mut n_pos, mut n_neg, mut n_tie) = (0usize, 0usize, 0usize);
    let (mut sum_pos, mut sum_neg, mut var_a) = (0.0, 0.0, 0.0);
    let mut nonzero_ranks: Vec<f64> = Vec::new();
    for (d, r) in diffs.iter().zip(&ranks) {
        if *d > 0.0 {
            n_pos += 1;
            sum_pos += r;
        } else if *d < 0.0 {
            n_neg += 1;
            sum_neg += r;
        } else {
            n_tie += 1;
            continue;
        }
        var_a += r * r / 4.0;
        nonzero_ranks.push(*r);
    }
    let expected = (sum_pos + sum_neg) / 2.0;
    let z = if var_a > 0.0 {
        (sum_pos - expected) / var_a.sqrt()
    } else {
        f64::NAN
    };
    let (p_l, p_u) = if z.is_finite() {
        (norm_cdf(z), norm_cdf(-z))
    } else {
        (f64::NAN, f64::NAN)
    };
    let p = if z.is_finite() {
        2.0 * norm_cdf(-z.abs())
    } else {
        f64::NAN
    };
    let exact = match want_exact {
        Some(false) => None,
        Some(true) => exact_signrank_tails(&nonzero_ranks, sum_pos, 2000),
        None => exact_signrank_tails(&nonzero_ranks, sum_pos, 400),
    };
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", scalar(n as f64));
    r.set_scalar("N_pos", scalar(n_pos as f64));
    r.set_scalar("N_neg", scalar(n_neg as f64));
    r.set_scalar("N_tie", scalar(n_tie as f64));
    r.set_scalar("sum_pos", scalar(sum_pos));
    r.set_scalar("sum_neg", scalar(sum_neg));
    r.set_scalar("Var_a", scalar(var_a));
    r.set_scalar("z", scalar(z));
    r.set_scalar("p", scalar(p));
    r.set_scalar("p_l", scalar(p_l));
    r.set_scalar("p_u", scalar(p_u));
    if let Some((lower, upper)) = exact {
        r.set_scalar("p_exact", scalar((2.0 * lower.min(upper)).min(1.0)));
        r.set_scalar("p_l_exact", scalar(lower));
        r.set_scalar("p_u_exact", scalar(upper));
    }
    let sum_of_squares = |n: f64| n * (n + 1.0) * (2.0 * n + 1.0) / 24.0;
    let shown = exact.filter(|_| want_exact == Some(true) || n <= 200);
    let table = result_tables::signed_ranks(
        r,
        sum_of_squares(n as f64),
        sum_of_squares(n_tie as f64),
        &format!("{var} = {}", expression_as_typed(rhs)),
        shown.map(|(lower, upper)| (2.0 * lower.min(upper)).min(1.0)),
        want_exact.is_none() && (201..=2000).contains(&n),
    );
    session.write_output_line(&table);
    Ok(())
}

/// The text of `rhs` up to an `if`/`in` qualifier (the expression of `varname = exp`).
fn expression_head(rhs: &str) -> &str {
    let lower = rhs.to_ascii_lowercase();
    let mut cut = rhs.len();
    for kw in [" if ", " in "] {
        if let Some(pos) = lower.find(kw) {
            cut = cut.min(pos);
        }
    }
    &rhs[..cut]
}

/// The expression of `varname = exp` for a title, with every blank before `if`/`in`.
fn expression_as_typed(rhs: &str) -> String {
    let head = expression_head(rhs);
    let blank = &rhs[head.len()..(head.len() + 1).min(rhs.len())];
    format!("{}{blank}", head.trim_start())
}

/// The `if`/`in` qualifier text following the expression of `varname = exp`.
fn if_in_tail(rhs: &str) -> &str {
    &rhs[expression_head(rhs).len()..]
}

/// Exact `(P(T+ <= t), P(T+ >= t))` of the signed-rank statistic under the symmetric null,
/// by enumerating the distribution of sums of (doubled, so integral) ranks.
/// `None` for more than `limit` ranks.
fn exact_signrank_tails(ranks: &[f64], observed: f64, limit: usize) -> Option<(f64, f64)> {
    if ranks.len() > limit {
        return None;
    }
    let doubled: Vec<usize> = ranks.iter().map(|r| (r * 2.0).round() as usize).collect();
    let total: usize = doubled.iter().sum();
    // The probability of each sum of the ranks so far. Both vectors are 0 beyond `reach`.
    let mut dist = vec![0.0_f64; total + 1];
    let mut next = dist.clone();
    dist[0] = 1.0;
    let mut reach = 0usize;
    for &r in &doubled {
        reach += r;
        for (to, without) in next[..r].iter_mut().zip(&dist) {
            *to = 0.5 * without;
        }
        let with = &dist[..=reach - r];
        let sums = dist[r..=reach].iter().zip(with);
        for (to, (without, with)) in next[r..=reach].iter_mut().zip(sums) {
            *to = 0.5 * without + 0.5 * with;
        }
        std::mem::swap(&mut dist, &mut next);
    }
    let t = (observed * 2.0).round() as usize;
    let lower: f64 = dist[..=t.min(total)].iter().sum();
    let upper: f64 = if t <= total {
        dist[t..].iter().sum()
    } else {
        0.0
    };
    Some((lower.min(1.0), upper.min(1.0)))
}

// =============================================================================================
// ksmirnov
// =============================================================================================

/// Kolmogorov's limiting two-sided tail `2 sum (-1)^(k-1) exp(-2 k^2 lambda^2)` as Stata 19.5
/// evaluates it: the first five terms, capped at 1 (black-box: `D = 0.2` with `10 + 10`
/// observations gives `0.98826218629`, the five-term value, not the limit `0.98826107764`).
fn kolmogorov_tail(lambda: f64) -> f64 {
    if lambda <= 0.0 {
        return 1.0;
    }
    let mut sum = 0.0;
    for k in 1..=5_i32 {
        let term = (-2.0 * f64::from(k * k) * lambda * lambda).exp();
        sum += if k % 2 == 1 { term } else { -term };
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

/// Stata's corrected p-value: `normal(invnormal(p) + 1.04/min + 2.09/max - 1.35/sqrt(m))`.
fn ks_corrected(p: f64, small: f64, large: Option<f64>, m: f64) -> f64 {
    if p >= 1.0 {
        return 1.0;
    }
    if p <= 0.0 {
        return 0.0;
    }
    let z = norm_inv(p) + 1.04 / small + large.map_or(0.0, |l| 2.09 / l) - 1.35 / m.sqrt();
    norm_cdf(z)
}

/// Exact two-sample `P(D >= d)` by counting monotone lattice paths that stay strictly inside
/// the band `|i/n1 - j/n2| < d`.
fn ks_exact_two_sample(n1: usize, n2: usize, d: f64) -> f64 {
    let (m, n) = if n1 <= n2 { (n1, n2) } else { (n2, n1) };
    let (mf, nf) = (m as f64, n as f64);
    let q = (0.5 + (d * mf * nf - 1e-7).floor()) / (mf * nf);
    let mut u: Vec<f64> = (0..=n)
        .map(|j| if j as f64 / nf > q { 0.0 } else { 1.0 })
        .collect();
    for i in 1..=m {
        let w = i as f64 / (i + n) as f64;
        u[0] = if i as f64 / mf > q { 0.0 } else { w * u[0] };
        for j in 1..=n {
            u[j] = if (i as f64 / mf - j as f64 / nf).abs() > q {
                0.0
            } else {
                w * u[j] + u[j - 1]
            };
        }
    }
    (1.0 - u[n]).clamp(0.0, 1.0)
}

/// Locate the top-level assignment `=` of `ksmirnov varname = exp [if] [in]`, ignoring any `==`,
/// `!=`, `~=`, `<=`, `>=` or `=` occurring inside an `if`/`in` qualifier.
fn find_ksmirnov_assign_eq(main: &str) -> Option<usize> {
    let bytes = main.as_bytes();
    let mut in_quotes = false;
    let mut paren = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'(' if !in_quotes => paren += 1,
            b')' if !in_quotes => paren = paren.saturating_sub(1),
            _ if !in_quotes && paren == 0 => {
                // Stop before a standalone `if` or `in` keyword (two-sample form with qualifier).
                if (i == 0 || bytes[i - 1].is_ascii_whitespace())
                    && (main[i..].starts_with("if") || main[i..].starts_with("in"))
                    && bytes
                        .get(i + 2)
                        .is_none_or(|b| b.is_ascii_whitespace() || *b == b'(')
                {
                    return None;
                }
                if bytes[i] == b'=' {
                    let prev = i.checked_sub(1).and_then(|p| bytes.get(p)).copied();
                    let next = bytes.get(i + 1).copied();
                    let relational = matches!(prev, Some(b'=' | b'!' | b'~' | b'<' | b'>'))
                        || next == Some(b'=');
                    if !relational {
                        return Some(i);
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// `ksmirnov varname [if] [in], by(groupvar) [exact]` and `ksmirnov varname = exp [if] [in]`.
fn exec_ksmirnov(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by: Option<String> = None;
    let mut exact = false;
    for opt in parse_options(opts_raw)? {
        match opt.arg.as_deref() {
            Some(arg) if opt.name == "by" => by = Some(arg.trim().to_string()),
            None if opt_is(&opt.name, "exact", 5) => exact = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let (head, theo) = if let Some(eq_idx) = find_ksmirnov_assign_eq(main) {
        let lhs = &main[..eq_idx];
        let rhs = &main[eq_idx + 1..];
        (
            format!("{lhs} {}", if_in_tail(rhs)),
            Some(expression_as_typed(rhs)),
        )
    } else {
        (main.to_string(), None)
    };
    let front = parse_front_rows(session, &head)?;
    if front.weight.is_some() {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let vars = numeric_vars(session, &front.varlist)?;
    let [var] = vars.as_slice() else {
        return Err(SessionError::syntax("ksmirnov requires one variable"));
    };
    let r_out: Vec<(&str, f64)>;
    let (group1, group2): (String, String);
    // The values in order, to count how many of them are different.
    let mut ordered: Vec<f64>;
    let mut shown: [String; 2];
    if let Some(theo) = &theo {
        if by.is_some() {
            return Err(SessionError::syntax("by() not allowed with = exp"));
        }
        let cdf = eval_numeric_in(session, theo, &front.sample)?;
        let values = cells(session, var);
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(cdf.count);
        cdf.for_each(|row, f| {
            if let (Some(x), Some(f)) = (finite_cell(values, row), f.finite()) {
                pairs.push((x, f));
            }
        });
        if pairs.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = pairs.len();
        let nf = n as f64;
        let (mut d1, mut d2) = (0.0_f64, 0.0_f64);
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j + 1 < n && pairs[j + 1].0 == pairs[i].0 {
                j += 1;
            }
            let f0 = pairs[i].1;
            d1 = d1.max((j + 1) as f64 / nf - f0);
            d2 = d2.min(i as f64 / nf - f0);
            i = j + 1;
        }
        let d = d1.max(-d2);
        // Black-box Stata 19.5: the theoretical distribution enters as a second sample of
        // 10^7 observations (`m = n 10^7 / (n + 10^7)` in every p-value, and the corrected
        // p-value's `2.09/max` term is `2.09/10^7`).
        let theoretical = 1e7;
        let n_eff = nf * theoretical / (nf + theoretical);
        let p = kolmogorov_tail(n_eff.sqrt() * d);
        r_out = vec![
            ("D_1", d1),
            ("p_1", (-2.0 * n_eff * d1 * d1).exp()),
            ("D_2", d2),
            ("p_2", (-2.0 * n_eff * d2 * d2).exp()),
            ("D", d),
            ("p", p),
            ("p_cor", ks_corrected(p, nf, Some(theoretical), n_eff)),
        ];
        group1 = var.clone();
        group2 = "Cumulative".to_string();
        shown = [group1.clone(), group2.clone()];
        ordered = pairs.iter().map(|pair| pair.0).collect();
    } else {
        let by = by.ok_or_else(|| SessionError::syntax("option by() required"))?;
        let by_vars = resolve_varlist(session.dataset(), &by, false)?;
        let [by_var] = by_vars.as_slice() else {
            return Err(SessionError::syntax("by() requires one variable"));
        };
        let data = session.dataset();
        let (values, group_of) = (cells(session, var), cells(session, by_var));
        let mut used = UsedRows::new(front.sample, data.n_obs());
        used.unselect_missing(values);
        // The empty text is a group.
        if !matches!(group_of, ColumnData::Str(_) | ColumnData::StrL(_)) {
            used.unselect_missing(group_of);
        }
        let by_index = data.variable_index(by_var).expect("resolved");
        let levels = used.levels(data, by_index, session.processors());
        let mut groups: Vec<(StataValue, u32)> = (levels.first_rows.iter())
            .filter_map(|&row| group_of.get(row))
            .zip(0..)
            .collect();
        groups.sort_by(|a, b| compare_values(&a.0, &b.0));
        let [(first, code), (second, _)] = groups.as_slice() else {
            return Err(SessionError::runtime(
                450,
                format!("{by_var} takes on {} values, not 2", groups.len()),
            ));
        };
        let of_group = levels.parted(&used.values_or_nan(values));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (part, own) in of_group.into_iter().zip(0..) {
            *(if own == *code { &mut a } else { &mut b }) = part;
        }
        sort_numbers(&mut a);
        sort_numbers(&mut b);
        let (n1, n2) = (a.len() as f64, b.len() as f64);
        ordered = Vec::with_capacity(a.len() + b.len());
        let (mut d1, mut d2) = (0.0_f64, 0.0_f64);
        // How many values of each group are not above the point.
        let (mut below_a, mut below_b) = (0, 0);
        while let Some(&point) = match (a.get(below_a), b.get(below_b)) {
            (Some(x), Some(y)) => Some(if x <= y { x } else { y }),
            (x, y) => x.or(y),
        } {
            for (values, below) in [(&a, &mut below_a), (&b, &mut below_b)] {
                while values.get(*below).is_some_and(|x| *x <= point) {
                    ordered.push(values[*below]);
                    *below += 1;
                }
            }
            let fa = below_a as f64 / n1;
            let fb = below_b as f64 / n2;
            d1 = d1.max(fa - fb);
            d2 = d2.min(fa - fb);
        }
        let d = d1.max(-d2);
        let m = n1 * n2 / (n1 + n2);
        let p = kolmogorov_tail(m.sqrt() * d);
        let mut out = vec![
            ("D_1", d1),
            ("p_1", (-2.0 * m * d1 * d1).exp()),
            ("D_2", d2),
            ("p_2", (-2.0 * m * d2 * d2).exp()),
            ("D", d),
            ("p", p),
        ];
        if exact {
            out.push(("p_exact", ks_exact_two_sample(a.len(), b.len(), d)));
        } else {
            out.push(("p_cor", ks_corrected(p, n1.min(n2), Some(n1.max(n2)), m)));
        }
        r_out = out;
        group1 = value_text(first);
        group2 = value_text(second);
        shown = [group1.clone(), group2.clone()];
        let by = session.dataset().variable(by_var).expect("resolved");
        for (name, group) in shown.iter_mut().zip([first, second]) {
            if let StataValue::Numeric(value) = group {
                *name = match (lookup_value_label(session.dataset(), by, *value), value) {
                    (Some(label), _) => label.to_string(),
                    (None, StataNum::Finite(x)) => crate::session::format_macro_number(*x),
                    (None, StataNum::Missing(_)) => continue,
                };
            }
        }
    }
    let n = ordered.len();
    ordered.dedup();
    let ties = (ordered.len() < n).then_some((ordered.len(), n));
    let r = session.r_returns_mut();
    r.clear();
    for (name, value) in r_out {
        r.set_scalar(name, scalar(value));
    }
    r.set_macro("group1", group1);
    r.set_macro("group2", group2);
    let names = [shown[0].as_str(), shown[1].as_str()];
    let table = result_tables::kolmogorov_smirnov(r, names, theo.as_deref(), ties);
    session.write_output_line(&table);
    Ok(())
}

fn compare_values(a: &StataValue, b: &StataValue) -> std::cmp::Ordering {
    match (a, b) {
        (StataValue::Numeric(StataNum::Finite(x)), StataValue::Numeric(StataNum::Finite(y))) => {
            x.total_cmp(y)
        }
        _ => value_text(a).cmp(&value_text(b)),
    }
}

fn value_text(v: &StataValue) -> String {
    match v {
        StataValue::Numeric(StataNum::Finite(x)) => crate::session::format_stata_number(*x),
        StataValue::Numeric(StataNum::Missing(_)) => ".".to_string(),
        StataValue::Str(s) => s.clone(),
        StataValue::StrBytes(b) => crate::byte_text::bytes_to_text(b).into_owned(),
        StataValue::StrL(s) => crate::byte_text::bytes_to_text(s.as_bytes()).into_owned(),
    }
}

// =============================================================================================
// pwcorr
// =============================================================================================

/// The level of `star()` and `print()` as a share: `5` and `.05` are the same. `-1` stands for no
/// level.
pub(crate) fn significance_level(text: &str) -> Option<f64> {
    let level: f64 = text.trim().parse().ok()?;
    match level {
        -1.0 => None,
        level if level >= 1.0 => Some(level / 100.0),
        level => Some(level),
    }
}

/// `pwcorr [varlist] [if] [in] [weight] [, obs sig star(#) bonferroni sidak print(#)
/// listwise casewise]`.
fn exec_pwcorr(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (mut sig, mut listwise, mut obs) = (false, false, false);
    let (mut bonferroni, mut sidak) = (false, false);
    let (mut star, mut print) = (None, None);
    for opt in parse_options(opts_raw)? {
        let name = opt.name.as_str();
        match opt.arg {
            None if opt_is(name, "sig", 2) => sig = true,
            None if opt_is(name, "listwise", 1) || opt_is(name, "casewise", 1) => {
                listwise = true;
            }
            None if opt_is(name, "obs", 1) => obs = true,
            None if opt_is(name, "bonferroni", 1) => bonferroni = true,
            None if opt_is(name, "sidak", 2) => sidak = true,
            Some(limit) if opt_is(name, "star", 2) => star = significance_level(&limit),
            Some(limit) if opt_is(name, "print", 1) => print = significance_level(&limit),
            _ => return Err(SessionError::option_not_allowed(name)),
        }
    }
    if bonferroni && sidak {
        return Err(SessionError::runtime(198, "invalid syntax"));
    }
    let front = parse_front_rows(session, main)?;
    let weights = weight_values(
        session,
        front.weight.as_ref(),
        &[WeightKind::Analytic, WeightKind::Frequency],
    )?;
    let is_fw = front
        .weight
        .as_ref()
        .is_some_and(|w| w.kind == WeightKind::Frequency);
    let (vars, strings) = numeric_as_listed(session, &front.varlist)?;
    for v in strings {
        session.write_output_line(&format!("({v} ignored because string variable)"));
    }
    let k = vars.len();
    if k < 2 {
        session.r_returns_mut().clear();
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let columns: Vec<&ColumnData> = vars
        .iter()
        .filter_map(|v| Some(session.dataset().variable(v)?.data()))
        .collect();
    let mut usable = UsedRows::new(front.sample, session.dataset().n_obs());
    if let Some(ws) = &weights {
        usable.keep_where(|row| ws[row].is_some_and(|w| w > 0.0));
    }
    if listwise {
        for column in &columns {
            usable.unselect_missing(column);
        }
    }
    let values = usable.values_of(session.processors(), &columns);
    let weights: Option<Vec<f64>> = weights.map(|w| usable.map(|row| w[row].unwrap_or(1.0)));
    let pairs = sums_of_pairs(session.processors(), &values, weights.as_deref());
    let mut corr = vec![MatrixCell::Missing(StataMissing::Dot); k * k];
    let mut nobs = vec![MatrixCell::Finite(0.0); k * k];
    let mut sigs = vec![MatrixCell::Missing(StataMissing::Dot); k * k];
    let tests = (k * (k - 1) / 2) as f64;
    for a in 0..k {
        for b in 0..=a {
            let both = &pairs[place_of_pair(a, b)];
            let r = both.correlation();
            // Stata counts nothing for a pair with a single row, whatever its frequency weight.
            let count = match both.rows {
                0 | 1 => 0.0,
                _ if is_fw => both.weight,
                rows => rows as f64,
            };
            // Rounding can put `r` at or beyond +-1, where the t statistic does not exist. Stata
            // reports 0 for r >= 1 and 1 for r <= -1, and 1 for two observations.
            let p = if a == b || !r.is_finite() {
                f64::NAN
            } else if r >= 1.0 {
                0.0
            } else if r <= -1.0 || count < 3.0 {
                1.0
            } else {
                let t = r.abs() * (count - 2.0).sqrt() / (1.0 - r * r).sqrt();
                StudentsT::new(0.0, 1.0, count - 2.0).map_or(f64::NAN, |d| 2.0 * d.sf(t))
            };
            let p = match (bonferroni, sidak) {
                _ if p.is_nan() => p,
                (true, _) => (tests * p).min(1.0),
                (_, true) => (1.0 - (1.0 - p).powf(tests)).min(1.0),
                _ => p,
            };
            for (i, j) in [(a, b), (b, a)] {
                corr[i * k + j] = cell(r);
                nobs[i * k + j] = MatrixCell::Finite(count);
                sigs[i * k + j] = cell(p);
            }
        }
    }
    let stripes: Vec<(String, String)> = vars.iter().map(|v| (String::new(), v.clone())).collect();
    let as_scalar = |c: &MatrixCell| match c {
        MatrixCell::Finite(v) => StataScalar::from_f64(*v),
        MatrixCell::Missing(m) => StataScalar::Missing(*m),
    };
    let rho = as_scalar(&corr[k]);
    let n_first = as_scalar(&nobs[k]);
    let table = result_tables::correlations(&result_tables::Correlations {
        names: &vars,
        corr: &corr,
        p: &sigs,
        counts: &nobs,
        show_p: sig,
        show_counts: obs,
        star,
        print,
    });
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", n_first);
    r.set_scalar("rho", rho);
    r.set_matrix(
        "C",
        StataMatrix::new(k, k, stripes.clone(), stripes.clone(), corr),
    );
    r.set_matrix(
        "Nobs",
        StataMatrix::new(k, k, stripes.clone(), stripes.clone(), nobs),
    );
    if sig {
        r.set_matrix(
            "sig",
            StataMatrix::new(k, k, stripes.clone(), stripes, sigs),
        );
    }
    session.write_output_line(&table);
    Ok(())
}

// =============================================================================================
// xtile / cumul
// =============================================================================================

/// Black-box Stata 19.5: the percentile rule of commands that got no weights. `sorted` ascends.
/// An `n p / 100` that rounding moved off a whole number still counts as whole.
pub(crate) fn detail_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    match detail_positions(sorted.len(), p) {
        (low, high) if low < high => 0.5 * (sorted[low] + sorted[high]),
        (only, _) => sorted[only],
    }
}

/// The position of percentile `p` among `n > 0` ordered values, or the two neighbours to average.
fn detail_positions(n: usize, p: f64) -> (usize, usize) {
    let target = n as f64 * p / 100.0;
    let whole = target.round();
    if (target - whole).abs() <= 4.0 * f64::EPSILON * target.max(1.0) {
        let k = whole.max(0.0) as usize;
        return match k {
            0 => (0, 0),
            k if k >= n => (n - 1, n - 1),
            k => (k - 1, k),
        };
    }
    let only = (target.max(0.0) as usize).min(n - 1);
    (only, only)
}

/// Moves the values that [`detail_percentile`] reads for `percentiles` to their places in the
/// order, and with `ends` the first and the last four, without a full sort.
pub(crate) fn place_percentiles(values: &mut [f64], percentiles: &[u32], ends: bool) {
    /// Part of the values from place `first` on, with the `places` to fill.
    fn place(values: &mut [f64], first: usize, places: &[usize]) {
        let Some(&middle) = places.get(places.len() / 2) else {
            return;
        };
        let (_, _, behind) = values.select_nth_unstable_by(middle - first, f64::total_cmp);
        place(behind, middle + 1, &places[places.len() / 2 + 1..]);
        place(
            &mut values[..middle - first],
            first,
            &places[..places.len() / 2],
        );
    }
    let n = values.len();
    if n <= 64 {
        values.sort_unstable_by(f64::total_cmp);
        return;
    }
    let mut places = Vec::with_capacity(2 * percentiles.len() + 8);
    for &p in percentiles {
        let (low, high) = detail_positions(n, f64::from(p));
        places.extend([low, high]);
    }
    if ends {
        places.extend((0..4).chain(n - 4..n));
    }
    places.sort_unstable();
    places.dedup();
    place(values, 0, &places);
}

/// [`detail_percentile`] of values in any order, without a full sort; `values` get another order.
pub(crate) fn select_percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let (low, high) = detail_positions(values.len(), p);
    let (below, &mut upper, _) = values.select_nth_unstable_by(high, f64::total_cmp);
    if low == high {
        return upper;
    }
    0.5 * (below.iter().copied().fold(f64::NEG_INFINITY, f64::max) + upper)
}

/// Black-box Stata 19.5: the percentile rule of `summarize`, `_pctile`, `tabstat`, `margins`,
/// `kdensity`, box plots and `ineqdeco` with weights. Averages two neighbours when the
/// cumulative weight misses the target by less than 1e-7 of the total on one side only.
/// `collapse` differs: see [`collapse_percentile`].
pub(crate) fn weighted_percentile(sorted: &[(f64, f64)], total: f64, p: f64) -> f64 {
    if sorted.is_empty() || total <= 0.0 {
        return f64::NAN;
    }
    if p <= 0.0 {
        return sorted[0].0;
    }
    if p >= 100.0 {
        return sorted[sorted.len() - 1].0;
    }
    let target = total * p / 100.0;
    let average_at = |i: usize| match sorted.get(i + 1) {
        Some(next) => 0.5 * (sorted[i].0 + next.0),
        None => sorted[i].0,
    };
    let near = |cum: f64| (cum - target).abs() < 1e-7 * total;
    let mut below = 0.0;
    for (i, &(x, w)) in sorted.iter().enumerate() {
        let cum = below + w;
        if cum == target {
            return average_at(i);
        }
        if cum > target {
            return match (near(below), near(cum)) {
                (true, false) if i > 0 => average_at(i - 1),
                (false, true) => average_at(i),
                _ => x,
            };
        }
        below = cum;
    }
    sorted.last().map_or(f64::NAN, |&(x, _)| x)
}

/// Black-box Stata 19.5: `collapse` and `graph bar` average only when the weight below the
/// chosen value is within 1e-6 of the target. That 1e-6 does not scale with the weights.
pub(crate) fn collapse_percentile(sorted: &[(f64, f64)], total: f64, p: f64) -> f64 {
    let target = total * p / 100.0;
    let mut below = 0.0;
    for (i, &(x, w)) in sorted.iter().enumerate() {
        let cum = below + w;
        if cum > target {
            let hit = i > 0 && target - below < 1e-6;
            return if hit { 0.5 * (sorted[i - 1].0 + x) } else { x };
        }
        below = cum;
    }
    sorted.last().map_or(f64::NAN, |&(x, _)| x)
}

/// Black-box Stata 19.5: the rule of `table` (`tolerance` 0) and of gtools (1e-6) with weights.
/// The weights are divided by their mean and added in order. The value whose running weight first
/// passes the target by more than `tolerance`, or else the last one, is averaged with the one
/// before it when the weight below it is within `tolerance` of the target. `None` when the weights
/// have no finite mean or add up to zero.
pub(crate) fn mean_one_percentile(sorted: &[(f64, f64)], p: f64, tolerance: f64) -> Option<f64> {
    let (first, last) = (sorted.first()?.0, sorted.last()?.0);
    if p <= 0.0 {
        return Some(first);
    }
    if p >= 100.0 {
        return Some(last);
    }
    let n = sorted.len() as f64;
    let mean = compensated_sum(sorted.iter().map(|&(_, w)| w)) / n;
    if mean == 0.0 || !mean.is_finite() {
        return None;
    }
    // `p / 100` first: the other order misses ties that `table` sees.
    let target = n * (p / 100.0);
    let mut below = 0.0;
    for (i, &(x, w)) in sorted.iter().enumerate() {
        let cum = below + w / mean;
        if cum - target > tolerance || i + 1 == sorted.len() {
            let tie = i > 0 && (below - target).abs() <= tolerance;
            return Some(if tie { 0.5 * (sorted[i - 1].0 + x) } else { x });
        }
        below = cum;
    }
    None
}

/// Stata `_pctile` cut points of `sorted` (ascending, with weights) at `pcts`. `weighted` tells
/// whether the user gave a weight: all weights equal to 1 still take the weighted rule.
pub(crate) fn pctile_cuts(sorted: &[(f64, f64)], pcts: &[f64], weighted: bool) -> Vec<f64> {
    if sorted.is_empty() {
        return vec![f64::NAN; pcts.len()];
    }
    if weighted {
        let total = sorted.iter().map(|p| p.1).sum();
        return pcts
            .iter()
            .map(|&p| weighted_percentile(sorted, total, p))
            .collect();
    }
    let xs: Vec<f64> = sorted.iter().map(|p| p.0).collect();
    pcts.iter().map(|&p| detail_percentile(&xs, p)).collect()
}

/// The cut points of the option `altdef`: for each of `ks` the value at rank `k (n + 1) / of` of
/// `sorted` (ascending, not empty), or between two values.
pub(crate) fn altdef_cuts(
    sorted: &[(f64, f64)],
    ks: impl Iterator<Item = f64>,
    of: f64,
) -> Vec<f64> {
    let n = sorted.len();
    debug_assert!(n > 0, "a percentile of no values");
    ks.map(|k| {
        // Not by way of a percentage: rounded, it can miss the observation that the rank is.
        let rank = k * (n as f64 + 1.0) / of;
        let part = rank - rank.floor();
        match rank as usize {
            0 => sorted[0].0,
            i if i >= n => sorted[n - 1].0,
            i => (1.0 - part) * sorted[i - 1].0 + part * sorted[i].0,
        }
    })
    .collect()
}

/// A variable with the number of the group of some rows (row and group), in the smallest type that
/// holds the largest one; missing in the other rows.
fn group_column(rows: usize, groups: &[(usize, usize)]) -> ColumnData {
    fn filled<P: PackedNum>(
        rows: usize,
        groups: &[(usize, usize)],
        cell: impl Fn(usize) -> P,
    ) -> PackedCol<P> {
        let mut column = PackedCol::filled_missing(rows);
        for &(row, group) in groups {
            column.set(row, cell(group));
        }
        column
    }
    match groups.iter().map(|&(_, group)| group).max().unwrap_or(0) {
        ..=100 => ColumnData::Byte(filled(rows, groups, |k| PackedByte::finite(k as i8))),
        101..=32740 => ColumnData::Int(filled(rows, groups, |k| PackedInt::finite(k as i16))),
        _ => ColumnData::Long(filled(rows, groups, |k| PackedLong::finite(k as i32))),
    }
}

fn new_var_name(session: &StataSession, name: &str) -> Result<String, SessionError> {
    let name = name.trim();
    if !crate::commands::is_valid_stata_varname(name) {
        return Err(SessionError::syntax(format!("{name} invalid name")));
    }
    if session.dataset().variable(name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {name} already defined"),
        ));
    }
    Ok(name.to_string())
}

/// `xtile newvar = exp [if] [in] [weight] [, nquantiles(#) cutpoints(varname) altdef]`.
fn exec_xtile(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.clear_displayed_etable();
    let (main, opts_raw) = split_options(rest);
    let mut nq: Option<usize> = None;
    let mut cut_var: Option<String> = None;
    let mut altdef = false;
    for opt in parse_options(opts_raw)? {
        match opt.arg.as_deref() {
            Some(arg) if opt_is(&opt.name, "nquantiles", 1) => {
                nq = Some(
                    arg.trim()
                        .parse()
                        .map_err(|_| SessionError::syntax(format!("nquantiles({arg}) invalid")))?,
                );
            }
            Some(arg) if opt_is(&opt.name, "cutpoints", 1) => {
                cut_var = Some(arg.trim().to_string())
            }
            None if opt.name == "altdef" => altdef = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    if nq.is_some() && cut_var.is_some() {
        return Err(SessionError::syntax(
            "options nquantiles() and cutpoints() may not be combined",
        ));
    }
    let nq_explicit = nq.is_some();
    let nq = nq.unwrap_or(2);
    if cut_var.is_none() && nq < 2 {
        return Err(SessionError::runtime(
            198,
            "nquantiles() must be greater than or equal to 2",
        ));
    }
    let (lhs, rhs) = main
        .split_once('=')
        .ok_or_else(|| SessionError::syntax("xtile requires newvar = exp"))?;
    let newvar = new_var_name(session, lhs)?;
    // The label quotes the expression as typed (up to its qualifiers, trailing blank kept).
    let exp_text = {
        let lower = rhs.to_ascii_lowercase();
        let mut cut = rhs.len();
        for kw in [" if ", " in ", "["] {
            if let Some(pos) = lower.find(kw) {
                cut = cut.min(if kw == "[" { pos } else { pos + 1 });
            }
        }
        rhs[..cut].trim_start().to_string()
    };
    let (rhs_main, weight) = extract_weight_clause(rhs)?;
    let sample = parse_front_rows(session, if_in_tail(&rhs_main))?.sample;
    let weights = weight_values(
        session,
        weight.as_ref(),
        &[
            WeightKind::Analytic,
            WeightKind::Frequency,
            WeightKind::Probability,
        ],
    )?;
    if altdef && weights.is_some() {
        return Err(SessionError::syntax(
            "altdef may not be combined with weights",
        ));
    }
    let cut_var_resolved = if let Some(cv) = &cut_var {
        let cv = resolve_varlist(session.dataset(), cv, false)?
            .pop()
            .ok_or_else(|| SessionError::syntax("cutpoints() requires a variable"))?;
        if session
            .dataset()
            .variable(&cv)
            .is_some_and(|v| v.storage_type().is_string())
        {
            return Err(SessionError::type_mismatch(format!(
                "{cv}: string variable not allowed"
            )));
        }
        Some(cv)
    } else {
        None
    };
    let values = eval_numeric_in(session, expression_head(&rhs_main), &sample)?;
    let n_obs = session.dataset().n_obs();
    let weight_ok = |row: usize| -> Option<f64> {
        match &weights {
            Some(ws) => ws[row].filter(|&w| w > 0.0),
            None => Some(1.0),
        }
    };
    if nq_explicit {
        // Black-box Stata 19.5: when `nquantiles()` is explicitly specified, `xtile` checks
        // `nquantiles() <= N_marked + 1` before `r(2000)`, where `N_marked` counts observations
        // passing `if`/`in` with positive non-missing weight (including rows where `exp` is
        // missing, and counting rows rather than summed `fw`). When `nquantiles()` is omitted
        // (default 2), empty samples return `r(2000)` instead of `r(198)`.
        let n_marked = match &weights {
            Some(_) => sample.rows().filter_map(weight_ok).count(),
            None => values.count,
        };
        if nq > n_marked + 1 {
            return Err(SessionError::runtime(
                198,
                "nquantiles() must be less than or equal to number of observations plus one",
            ));
        }
    }
    // Value and weight.
    let mut members: Vec<(f64, f64)> = Vec::with_capacity(values.count);
    let mut first_rows = true;
    values.for_each(|row, x| {
        if let (Some(x), Some(w)) = (x.finite(), weight_ok(row)) {
            first_rows &= row == members.len();
            members.push((x, w));
        }
    });
    if members.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    count_sort_of_kept(session, first_rows, |row| members.get(row).map(|m| m.0));
    let mut cuts: Vec<f64> = if let Some(cv) = &cut_var_resolved {
        drop(members);
        // Then by the cutpoints, and back.
        session.skip_sort(2 * n_obs);
        let cuts = cells(session, cv);
        let mut c: Vec<f64> = (0..n_obs)
            .filter_map(|row| finite_cell(cuts, row))
            .collect();
        c.sort_by(f64::total_cmp);
        c
    } else {
        let mut sorted = members;
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        if altdef {
            altdef_cuts(&sorted, (1..nq).map(|k| k as f64), nq as f64)
        } else {
            let pcts: Vec<f64> = (1..nq).map(|k| 100.0 * k as f64 / nq as f64).collect();
            pctile_cuts(&sorted, &pcts, weights.is_some())
        }
    };
    // The group of `x` follows the last cut point below it. Between equal values an `altdef` cut
    // point can lie one bit below its predecessor, so each takes the lowest of those behind it.
    for i in (1..cuts.len()).rev() {
        cuts[i - 1] = cuts[i - 1].min(cuts[i]);
    }
    let mut groups: Vec<(usize, usize)> = Vec::with_capacity(values.count);
    values.for_each(|row, x| {
        if let (Some(x), Some(_)) = (x.finite(), weight_ok(row)) {
            groups.push((row, 1 + cuts.partition_point(|&c| x > c)));
        }
    });
    let mut var = StataVariable::new(newvar, group_column(n_obs, &groups));
    var.label = Some(match &cut_var {
        Some(cv) => format!("{} categorized by {}", exp_text.trim_end(), cv.trim()),
        None => format!("{nq} quantiles of {exp_text}"),
    });
    session.dataset_mut().add_variable_unchecked_valid(var)
}

/// `cumul varname [if] [in] [weight], generate(newvar) [freq equal by(varlist)]`.
fn exec_cumul(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut gen_name: Option<String> = None;
    let (mut freq, mut equal) = (false, false);
    let mut by: Vec<String> = Vec::new();
    for opt in parse_options(opts_raw)? {
        match opt.arg.as_deref() {
            Some(arg) if opt_is(&opt.name, "generate", 1) => {
                gen_name = Some(arg.trim().to_string())
            }
            Some(arg) if opt.name == "by" => by = resolve_varlist(session.dataset(), arg, false)?,
            None if opt_is(&opt.name, "freq", 1) => freq = true,
            None if opt_is(&opt.name, "equal", 1) => equal = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let gen_name = gen_name.ok_or_else(|| SessionError::syntax("option generate() required"))?;
    let newvar = new_var_name(session, &gen_name)?;
    let front = parse_front(session, main)?;
    let weights = weight_values(
        session,
        front.weight.as_ref(),
        &[WeightKind::Analytic, WeightKind::Frequency],
    )?;
    let vars = numeric_vars(session, &front.varlist)?;
    let [var] = vars.as_slice() else {
        return Err(SessionError::syntax("cumul requires one variable"));
    };
    let n_obs = front.mask.len();
    let data = session.dataset();
    let values = cells(session, var);
    let mut used = UsedRows::new(RowSelection::Mask(front.mask), n_obs);
    used.unselect_missing(values);
    if let Some(weights) = &weights {
        used.keep_where(|row| weights[row].is_some());
    }
    // The number of the group at each place. Values with the same text are the same group.
    let mut group_at: Vec<u32> = used.map(|_| 0);
    let mut n_groups = 1;
    for column in by.iter().filter_map(|name| data.variable_index(name)) {
        let levels = used.levels(data, column, session.processors());
        let cells = data.variables()[column].data();
        let mut texts: HashMap<String, u32> = HashMap::new();
        let text_of = |&row: &usize| {
            let text = cells.get(row).map_or_else(String::new, |v| value_text(&v));
            let number = texts.len() as u32;
            *texts.entry(text).or_insert(number)
        };
        let text_of_level: Vec<u32> = levels.first_rows.iter().map(text_of).collect();
        let mut numbers: HashMap<(u32, u32), u32, FxBuildHasher> = HashMap::default();
        for (place, _) in used.places() {
            let text = text_of_level[levels.codes[place] as usize];
            let number = numbers.len() as u32;
            let pair = numbers.entry((group_at[place], text));
            group_at[place] = *pair.or_insert(number);
        }
        n_groups = numbers.len();
    }
    // The value of each row as a key that sorts like it, and the row.
    let numbers = used.values_or_nan(values);
    let members = used.places().map(|(place, row)| {
        let member = (stata_f64_sort_key(numbers[place]), row as u32);
        (group_at[place] as usize, member)
    });
    let mut groups: ByGroup<(u64, u32)> = ByGroup::new(n_groups, members);
    groups.for_each_group(session.processors(), |members| {
        sort_key_row_pairs_with_threads(members, false, 1);
    });
    let mut keys = by.clone();
    keys.push(var.clone());
    session.inner_sort_by_names(&keys);
    let mut out = PackedCol::filled_missing(n_obs);
    let weight = |row: u32| {
        let weights = weights.as_ref();
        weights.map_or(1.0, |weights| weights[row as usize].unwrap_or(0.0))
    };
    for members in groups.iter() {
        let total: f64 = members.iter().map(|m| weight(m.1)).sum();
        let mut cum = 0.0;
        // With `equal`, rows with the same value all get the sum behind the last of them.
        for step in members.chunk_by(|a, b| equal && a.0 == b.0) {
            for (_, row) in step {
                cum += weight(*row);
            }
            let value = if freq { cum } else { cum / total };
            for (_, row) in step {
                out.set(*row as usize, StataNum::from_f64(value).to_packed_float());
            }
        }
    }
    let mut var_out = StataVariable::new(newvar, ColumnData::Float(out));
    var_out.label = Some(format!("ECDF of {var}"));
    session.dataset_mut().add_variable(var_out)?;
    Ok(())
}

// =============================================================================================
// dispatch
// =============================================================================================

/// Whether `cmd_lower` is implemented by [`exec_data_glue_command`].
#[must_use]
pub fn is_data_glue_command(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "centile" | "signrank" | "ksmirnov" | "pwcorr" | "xtile" | "cumul" | "putdocx"
    ) || files::is_file_command(cmd_lower)
        || misc::is_misc_command(cmd_lower)
}

/// Run one of the commands of [`is_data_glue_command`].
pub fn exec_data_glue_command(
    session: &mut StataSession,
    cmd_lower: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match cmd_lower {
        "centile" => exec_centile(session, rest),
        "signrank" => exec_signrank(session, rest),
        "ksmirnov" => exec_ksmirnov(session, rest),
        "pwcorr" => exec_pwcorr(session, rest),
        "xtile" => exec_xtile(session, rest),
        "cumul" => exec_cumul(session, rest),
        "putdocx" => putdocx::exec_putdocx(session, rest),
        other if files::is_file_command(other) => files::exec_file_command(session, other, rest),
        other if misc::is_misc_command(other) => misc::exec_misc_command(session, other, rest),
        other => Err(SessionError::not_implemented(other.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session_with(script: &str) -> StataSession {
        let mut session = StataSession::new(".");
        session.set_output_enabled(false);
        session.run_script(script).unwrap();
        session
    }

    const DATA: &str = "set obs 1000
generate g = 1 + mod(_n * 7, 20)
generate double x = mod(_n * 37, 101) - 50
replace x = .b if mod(_n, 13) == 0
generate double y = cond(mod(_n, 3), x / 7, 1e300)
generate str4 s = \"n\" + string(g)
";

    /// Bits of a value, or the code of a missing one.
    fn key(value: &StataNum) -> (u64, String) {
        let bits = value.finite().map_or(0, f64::to_bits);
        (bits, format!("{value:?}"))
    }

    /// Against a full sort, for many sizes and with many equal values.
    #[test]
    fn placed_percentiles_are_those_of_sorted_values() {
        let mut state = 5_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state >> 33
        };
        let all = [1, 5, 10, 25, 50, 75, 90, 95, 99];
        for n in [0, 1, 2, 7, 8, 9, 64, 65, 66, 100, 101, 200, 999, 1000] {
            for distinct in [1, 3, 50, 1 << 30] {
                let unsorted: Vec<f64> = (0..n).map(|_| (draw() % distinct) as f64 - 1.0).collect();
                let mut sorted = unsorted.clone();
                sorted.sort_by(f64::total_cmp);
                for (percentiles, ends) in [(&all[..], true), (&all[..], false), (&[50], false)] {
                    let mut placed = unsorted.clone();
                    place_percentiles(&mut placed, percentiles, ends);
                    for &p in percentiles {
                        let (is, wanted) = (&placed, &sorted);
                        let of = |values: &[f64]| detail_percentile(values, f64::from(p)).to_bits();
                        assert_eq!(of(is), of(wanted), "p{p} of {n} with {distinct}");
                    }
                    if ends {
                        let four = n.min(4);
                        assert_eq!(placed[..four], sorted[..four]);
                        assert_eq!(placed[n - four..], sorted[n - four..]);
                    }
                    placed.sort_by(f64::total_cmp);
                    assert_eq!(placed, sorted);
                }
            }
        }
    }

    /// Every way to give the ranks a sign, counted one by one. The shares are exact binary fractions.
    #[test]
    fn exact_signrank_tails_count_all_signs() {
        for ranks in [
            vec![1.0],
            vec![1.5, 1.5, 3.0],
            vec![7.0, 2.0, 1.0, 4.5, 4.5, 3.0, 6.0, 8.0, 10.0, 10.0, 10.0],
        ] {
            let ways = 1_usize << ranks.len();
            let sum = |way: usize| -> f64 {
                let chosen = ranks.iter().enumerate().filter(|(i, _)| way >> i & 1 == 1);
                chosen.map(|(_, rank)| rank).sum()
            };
            let sums: Vec<f64> = (0..ways).map(sum).collect();
            for observed in [0.0, 1.0, 3.0, sums[ways / 3], sums[ways - 1]] {
                let share = |kept: &dyn Fn(f64) -> bool| {
                    sums.iter().filter(|sum| kept(**sum)).count() as f64 / ways as f64
                };
                let expected = (share(&|sum| sum <= observed), share(&|sum| sum >= observed));
                let found = exact_signrank_tails(&ranks, observed, 20);
                assert_eq!(found, Some(expected), "{ranks:?} {observed}");
            }
        }
    }

    #[test]
    fn values_of_a_sample_are_those_of_all_rows() {
        let session = session_with(DATA);
        let samples = [
            "g == 3",
            "g == 3 & x > 0",
            "g == 99",
            "g > 2",
            "x[_n - 1] > 49",
        ];
        for sample in samples {
            let sample = eval_row_selection(&session, Some(sample), None).unwrap();
            for source in [
                "x",
                "3",
                ".a",
                "x[_n - 1]",
                "x[2]",
                "normal(x)",
                "_n",
                "_N",
                "sum(x)",
                "y * 1e300",
                "-x",
                "cond(x > 0, x, .c)",
                "ln(x)",
                "length(s)",
                "real(substr(s, 2, .))",
                "x / (g - 3)",
            ] {
                let all = eval_numeric(&session, source).unwrap();
                let picked: Vec<_> = sample.rows().map(|row| (row, key(&all[row]))).collect();
                let values = eval_numeric_in(&session, source, &sample).unwrap();
                assert_eq!(values.count, picked.len(), "{source}");
                let mut seen = Vec::new();
                values.for_each(|row, value| seen.push((row, key(&value))));
                assert_eq!(seen, picked, "{source}");
            }
            for source in ["nosuch", "s", "x +"] {
                let all = eval_numeric(&session, source).unwrap_err().rc();
                let few = eval_numeric_in(&session, source, &sample).err();
                assert_eq!(few.map(|error| error.rc()), Some(all), "{source}");
            }
        }
    }

    #[test]
    fn values_of_a_sample_draw_the_random_numbers_of_all_rows() {
        let next = |few: bool| {
            let session = session_with(DATA);
            let sample = eval_row_selection(&session, Some("g == 3"), None).unwrap();
            let mut values = Vec::new();
            if few {
                let drawn = eval_numeric_in(&session, "runiform()", &sample).unwrap();
                drawn.for_each(|_, value| values.push(key(&value)));
            } else {
                let all = eval_numeric(&session, "runiform()").unwrap();
                values.extend(sample.rows().map(|row| key(&all[row])));
            }
            let after = eval_numeric(&session, "runiform()").unwrap();
            values.extend(after.iter().map(key));
            values
        };
        assert_eq!(next(true), next(false));
    }

    /// The count is that of a `sort` by a new variable with these values.
    #[test]
    fn a_sort_by_kept_values_counts_like_the_sort() {
        for (sample, value) in [
            ("_n < 5", "_n"),
            ("_n < 5", "1"),
            ("_n < 5", "-_n"),
            ("_n > 1 & _n < 5", "_n"),
            ("_n < 1", "_n"),
            ("_n <= _N", "_n"),
            ("_n == 1", "_n"),
            ("_n < 9 & _n != 4", "_n"),
        ] {
            let mut session = session_with("set obs 50\n");
            let kept = eval_row_selection(&session, Some(sample), None).unwrap();
            let values = eval_numeric(&session, value).unwrap();
            let before = session.sort_stream();
            let first_rows = kept.rows().eq(0..kept.count());
            count_sort_of_kept(&session, first_rows, |row| {
                (row < kept.count()).then(|| values[row].finite().unwrap())
            });
            let counted = format!("{:?}", session.sort_stream());
            session.set_sort_stream(before);
            let sort = format!("generate double v = {value} if {sample}\nsort v\n");
            session.run_script(&sort).unwrap();
            assert_eq!(
                counted,
                format!("{:?}", session.sort_stream()),
                "{sample} {value}"
            );
        }
    }

    #[test]
    fn binomial_bounds_are_those_of_a_step_by_step_search() {
        for n in [1_u32, 2, 5, 40, 333] {
            // The value is its own place, so that a bound tells which values it lies between.
            let sorted: Vec<f64> = (1..=n).map(f64::from).collect();
            for p in [0.0, 1e-9, 0.05, 0.5, 0.93, 1.0] {
                let binom = Binomial::new(p, n.into()).unwrap();
                for target in [0.0001, 0.025, 0.3, 0.7, 0.975, 0.9999] {
                    let below = (0..=n).take_while(|&k| binom.cdf(k.into()) <= target);
                    let steps = below.count() as i64;
                    for upper in [false, true] {
                        let place = steps + i64::from(upper);
                        let outer = binomial_bound(&sorted, p, target, upper, true);
                        let held = place.clamp(1, n.into());
                        assert_eq!(outer, (held as f64, held != place), "{n} {p} {target}");
                    }
                }
            }
        }
    }

    #[test]
    fn group_numbers_have_the_smallest_type() {
        for (largest, kind) in [
            (4, "byte"),
            (100, "byte"),
            (101, "int"),
            (32_740, "int"),
            (32_741, "long"),
        ] {
            let column = group_column(9, &[(2, 1), (7, largest)]);
            let variable = StataVariable::new("q", column);
            assert_eq!(variable.storage_type().to_string(), kind, "{largest}");
            let cells: Vec<_> = (0..9)
                .map(|row| finite_cell(variable.data(), row))
                .collect();
            let mut expected = vec![None; 9];
            (expected[2], expected[7]) = (Some(1.0), Some(largest as f64));
            assert_eq!(cells, expected);
        }
    }
}
