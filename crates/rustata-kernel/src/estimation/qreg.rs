//! Pure-Rust `qreg` and `bsqreg` (quantile regression, the latter with bootstrap standard
//! errors).
//!
//! Model (black-box verified against StataNow/SE 19.5):
//! - The coefficients minimise `sum rho_q(y - x'b)` with `rho_q(r) = r (q - 1{r < 0})`. The
//!   linear program is solved by a simplex over observation bases that follows Stata's floating
//!   point operation for operation, so `e(b)` agrees to the last bit, also where several
//!   vertices are optimal. The constant is the last column.
//!   1. `qreg` starts from OLS and `wlsiter()` (default 1) weighted steps: `y + (2 q - 1) |r|`
//!      on `X` with importance weights `1 / |r|` (none for an observation on the previous
//!      fit). The observations are then sorted by `rho_q(r)` (ties: lower observation first),
//!      and every later scan runs in that order, first in the fits at `q - h` and `q + h`, then
//!      in the one at `q`. `_qreg` keeps the order of the data. Weights multiply those of the
//!      start fits, but the order ignores them; in the simplex below, weights multiply the
//!      regressors but not the residuals (`[aw]` is first divided by its mean).
//!   2. The first `p` linearly independent observations form the basis, factored by columns
//!      with row pivoting. The pivot order carries over to the next basis, of which only the
//!      positions from the replaced one on are eliminated again.
//!   3. Each iteration takes the steepest (unnormalised) descent edge, i.e. the basis position
//!      `k` and side that minimise `u_k + q` or `-u_k + 1 - q` (ties: the last one), and
//!      crosses breakpoints while the slope stays negative. An observation on the fit is a
//!      breakpoint at distance 0; an improving edge without a breakpoint at a positive distance
//!      ends the fit as not converged (`e(convcode) = 430`, `r(430)`).
//!   4. Rows with equal values share a breakpoint, up to the rounding of their residuals. Which
//!      of them enters depends on the order of the scan and on how `Lp::simplex` prunes its
//!      list of breakpoints. Residuals of basis observations are not reset to zero: they keep
//!      the rounding of the steps, which decides later ties.
//!
//!   Rounding also decides ties between start residuals, so the start fits follow the operations
//!   of Stata's `regress`, also in what they leave out as collinear (`COLLINEAR_IN_REGRESS`; the
//!   linear program has more, see `collinear`) and in what counts as on the previous fit
//!   (`WLS_ON_FIT`). (Black-box: `qreg, iterate(k)` leaves the coefficients after `k` steps, which
//!   shows the whole path; `e(basis)` names the observations of the last one.)
//! - `e(V) = q (1 - q) s^2 (X'X)^{-1}` with the sparsity `s = xbar'(b(q + h) - b(q - h)) / (2h)`
//!   (`denmethod(fitted)`) and the Hall–Sheather bandwidth
//!   `h = n^{-1/3} z_{.975}^{2/3} (1.5 phi(Phi^{-1}(q))^2 / (2 Phi^{-1}(q)^2 + 1))^{1/3}`.
//! - `vce(robust)` is Hendricks and Koenker's sandwich, with a density of 0 where the fitted
//!   quantiles are at most `sqrt(epsilon)` apart. `e(rank)` is the rank of `e(V)`, and
//!   `e(df_r) = N - e(rank)`.
//! - `e(q_v)` is an order statistic (`Lp::order_statistic`), `e(sum_rdev)` the objective at `q_v`,
//!   and `e(r2_p) = 1 - e(sum_adev) / e(sum_rdev)`.
//!
//! Up to `version 12` (`c(version)`), `qreg` takes `[aw]` and `[fw]` but no `vce()`, and has the
//! variance of [`old_vce`] and the standardized coefficients `e(beta)`.
//!
//! The programmer's command `_qreg` runs the same fit but posts only `e(b)` and
//! `e(sample)` (no `e(V)`, `e(cmd)` or other `e()` results) and leaves `r(N)`, `r(sum_w)`,
//! `r(df_m)`, `r(sum_adev)`, `r(q)`, `r(q_v)`, `r(sum_rdev)`, `r(convcode) = 1`,
//! `r(tolerance)` and `r(basis)`. It accepts only `quantile()`, `level()` and `nolog`
//! (`wlsiter()` / `vce()` are `r(198)`), takes `quantile()` literally (no percentage form; a
//! value outside `(0, 1)` is `_rc = 199`), and accepts an exact fit. Its internal counters
//! `r(ic)`, `r(f_r)`, `r(j1_r)` and `r(j2_r)` are not posted.
//!
//! `bsqreg` posts the same coefficients with `e(V)` = the covariance (divisor `reps - 1`) of the
//! coefficients of `reps()` fits, each to one `bsample` of the estimation sample. Black-box Stata
//! 19.5 keeps of every fit, also of the one to the sample, the least-squares coefficients of its
//! fitted values on `X` (summed in the order of the simplex). It replaces a resample by the next
//! draw from the same random-number stream when its fit does not converge, or when other
//! coefficients than in the fit to the sample are exactly zero, be it that `regress` omits the
//! regressor. A zero median with a dummy regressor therefore survives only where rounding leaves it
//! at `1e-17`, and a regressor that only the linear program finds collinear does no harm. When the
//! fit to the sample itself does not converge, those of an old `qreg` stay behind with `r(430)` and
//! nothing is drawn. (Where `drop_dependent_columns` would find a regressor that is not omitted,
//! such as `year` next to `year^3`, Stata never accepts a resample and draws forever.)

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use crate::commands::{extract_if_in, parse_options, split_options};
use crate::dataset::ts_ops::{is_ts_column_name, materialize_ts_columns, with_ts_columns};
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedComponent, expand_design_matrix, parse_factor_varlist,
};
use crate::estimation::fixreg_bridge::extract_numeric_vec;
use crate::estimation::ml_common::{put_weight_macros, screen_class, sym_invsym_pivoted};
use crate::estimation::ols_direct::split_first_var_token;
use crate::estimation::result::{EstimationResult, PredictionLink};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, WeightSpec, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::session::{SessionError, StataMissing, StataScalar, StataSession, format_macro_number};

/// Share of its own outcome up to which a residual of a start fit counts as zero.
const WLS_ON_FIT: f64 = 1e-10;

/// Share of its sum of squares about the mean below which `regress` leaves a regressor out: in
/// factor-variable notation, and without.
const COLLINEAR_IN_REGRESS: [f64; 2] = [1e-8, 1e-9];
/// Directional derivatives at or above `-DESCENT_TOL` are not improving.
const DESCENT_TOL: f64 = 1e-10;
/// Tableau entries and basis pivots up to this size count as zero.
const PIVOT_TOL: f64 = 1e-10;
/// Value reported in `e(tolerance)`.
const REPORTED_TOLERANCE: f64 = 1e-10;

/// Options without effect on the results: `(name, minimum abbreviation, takes an argument,
/// family)`. Two options of one family are `r(198)`. `qreg` has all but the dots.
const DISPLAY_OPTIONS: [(&str, usize, bool, &str); 29] = [
    ("dots", 2, false, "dots"),
    ("nodots", 4, false, "dots"),
    ("vsquish", 7, false, "vsquish"),
    ("noci", 4, false, "ci"),
    ("nopvalues", 4, false, "ci"),
    ("cnsreport", 4, false, "cnsreport"),
    ("nocnsreport", 6, false, "cnsreport"),
    ("fullcnsreport", 8, false, "fullcnsreport"),
    ("nofullcnsreport", 10, false, "nofullcnsreport"),
    ("omitted", 4, false, "omitted"),
    ("noomitted", 6, false, "omitted"),
    ("emptycells", 5, false, "emptycells"),
    ("noemptycells", 7, false, "emptycells"),
    ("baselevels", 4, false, "baselevels"),
    ("allbaselevels", 7, false, "allbaselevels"),
    ("fvlabel", 5, false, "fvlabel"),
    ("nofvlabel", 7, false, "fvlabel"),
    ("fvwrap", 6, true, "fvwrap"),
    ("fvwrapon", 8, true, "fvwrapon"),
    ("cformat", 7, true, "cformat"),
    ("pformat", 7, true, "pformat"),
    ("sformat", 7, true, "sformat"),
    ("lstretch", 8, false, "lstretch"),
    ("nolstretch", 10, false, "lstretch"),
    ("coeflegend", 5, false, "legend"),
    ("selegend", 8, false, "legend"),
    ("citype", 6, true, "citype"),
    ("markdown", 8, false, "markdown"),
    ("level", 1, true, "level"),
];

/// What the options of the coefficient table ask for.
#[derive(Default)]
struct TableOptions {
    /// Each `level()`; `None` for an empty one, which is `c(level)`.
    levels: Vec<Option<f64>>,
    /// Families given so far.
    seen: Vec<&'static str>,
    /// `citype()` names no type, which is refused after the results are posted.
    unknown_citype: bool,
}

/// `level()`: at most two decimals; `None` when it is empty.
fn parse_level(arg: &str) -> Result<Option<f64>, SessionError> {
    if arg.split_once('.').is_some_and(|(_, d)| d.len() > 2) || arg.contains(['e', 'E']) {
        return Err(SessionError::runtime(198, format!("level({arg}) invalid")));
    }
    if arg.is_empty() {
        return Ok(None);
    }
    crate::estimation::result::parse_level_option(Some(arg)).map(Some)
}

impl TableOptions {
    /// Record `opt`; `false` when it is not an option of the coefficient table. Names are
    /// case-sensitive.
    fn take(&mut self, opt: &crate::commands::ParsedOption) -> Result<bool, SessionError> {
        let name = opt.raw_name.as_str();
        let Some(&(full, _, _, family)) = DISPLAY_OPTIONS.iter().find(|(full, min, arg, _)| {
            name.len() >= *min && full.starts_with(name) && *arg == opt.arg.is_some()
        }) else {
            return Ok(false);
        };
        let arg = opt.arg.as_deref().unwrap_or("").trim();
        // `nocnsreport` also excludes `fullcnsreport`.
        let families = match full {
            "nocnsreport" => [family, "fullcnsreport"],
            _ => [family; 2],
        };
        let repeated = families.iter().any(|f| self.seen.contains(f));
        self.seen.extend(families);
        if family == "level" {
            self.levels.push(parse_level(arg)?);
            return Ok(true);
        }
        if repeated {
            return Err(SessionError::option_not_allowed(name));
        }
        let ok = match full {
            "cformat" | "pformat" | "sformat" => {
                let fmt = arg.trim_matches('"').replace(',', ".");
                let known = fmt.is_empty()
                    || fmt.starts_with("%t")
                    || matches!(fmt.as_str(), "%21x" | "%16H" | "%16L" | "%8H" | "%8L")
                    || crate::runtime::ado_spine::is_numeric_display_format(&fmt);
                if !known {
                    return Err(SessionError::runtime(7, format!("invalid format {arg}")));
                }
                true
            }
            "fvwrap" => arg.is_empty() || integer_argument(full, arg)? >= 0.0,
            "fvwrapon" => {
                arg.is_empty()
                    || (arg.len() >= 2 && ("word".starts_with(arg) || "width".starts_with(arg)))
            }
            "citype" => {
                // Only the first word counts.
                let kind = arg.split_whitespace().next().unwrap_or("");
                if kind == "logit" {
                    return Err(SessionError::not_implemented(
                        "citype(logit) of quantile regressions",
                    ));
                }
                let normal = kind.len() >= 4 && "normal".starts_with(kind);
                self.unknown_citype = !(kind.is_empty() || kind == "wald" || normal);
                true
            }
            _ => true,
        };
        if ok {
            Ok(true)
        } else {
            Err(option_invalid(full))
        }
    }

    /// The first `level()`, else `c(level)`.
    fn level(&self, session: &StataSession) -> f64 {
        let first = self.levels.first().copied().flatten();
        first.unwrap_or_else(|| crate::runtime::ado_spine::confidence_level(session))
    }

    /// Black-box Stata 19.5: after the first `most` options `level()` there can be one more, if it
    /// is `c(level)`. Anything else is an error in the options.
    fn check_levels(&self, session: &StataSession, most: usize) -> Result<(), SessionError> {
        let usual = crate::runtime::ado_spine::confidence_level(session);
        match self.levels.get(most..).unwrap_or_default() {
            [] => Ok(()),
            [last] if last.is_none_or(|level| level == usual) => Ok(()),
            _ => Err(SessionError::option_not_allowed("level")),
        }
    }

    /// The level of the table, and whether another `level()` is refused. Black-box Stata 19.5: one
    /// that is `c(level)` goes unnoticed after the first, and for a new `qreg` as the first, too.
    fn shown_level(&self, session: &StataSession, new_qreg: bool) -> (f64, bool) {
        let usual = crate::runtime::ado_spine::confidence_level(session);
        let mut levels: Vec<f64> = self.levels.iter().map(|l| l.unwrap_or(usual)).collect();
        if new_qreg && levels.first() == Some(&usual) {
            levels.remove(0);
        }
        let refused = levels.iter().skip(1).any(|l| *l != usual);
        (levels.first().copied().unwrap_or(usual), refused)
    }

    /// What displaying `result` leaves in `r()`, or the error it ends with.
    fn finish(
        &self,
        session: &mut StataSession,
        result: &EstimationResult,
        (level, refused): (f64, bool),
    ) -> Result<(), SessionError> {
        let etable = session.displayed_etable().cloned();
        let shown = session.output_enabled();
        let r = session.r_returns_mut();
        r.clear();
        // `bsqreg` does not notice a second `level()` when nothing is shown.
        if refused && (shown || result.cmd == "qreg") {
            // Black-box Stata 19.5: a new `qreg` leaves what its variance step returned.
            if let Some(method) = result.macros.get("bwmethod") {
                for name in ["N", "bwidth", "sparsity"] {
                    if let Some(value) = result.scalars.get(name) {
                        r.set_scalar(name, value.clone());
                    }
                }
                r.set_macro("bwmeth", method.clone());
                r.set_matrix("V", result.v_matrix());
            }
            return Err(option_invalid("level"));
        }
        if self.unknown_citype {
            return Err(option_invalid("citype"));
        }
        r.set_matrix("table", result.coefficient_table(level));
        r.set_scalar("level", StataScalar::from_f64(level));
        r.set_scalar("k_eform", StataScalar::from_f64(1.0));
        if shown {
            let two_lines = result.macros.contains_key("vcetype");
            r.set_scalar("PT_has_cnotes", StataScalar::from_f64(0.0));
            r.set_scalar("PT_has_legend", StataScalar::from_f64(0.0));
            r.set_scalar(
                "PT_k_ctitles",
                StataScalar::from_f64(if two_lines { 2.0 } else { 1.0 }),
            );
        }
        r.set_macro("citype", "normal".to_string());
        r.set_macro("_r_z_abs__CL", "|t|".to_string());
        r.set_macro("_r_z__CL", "t".to_string());
        session.set_displayed_etable(etable);
        Ok(())
    }
}

fn option_invalid(name: &str) -> SessionError {
    SessionError::runtime(198, format!("option {name}() incorrectly specified"))
}

struct QregOptions {
    quantile: f64,
    wlsiter: usize,
    table: TableOptions,
    /// Argument of `vce()`.
    vce: Option<String>,
    /// `log` and `nolog` together.
    log_conflict: bool,
}

/// Name, minimum abbreviation, takes an argument.
type OptionNames = [(&'static str, usize, bool); 7];

/// Options of `qreg` besides those of the coefficient table.
const QREG_OPTIONS: OptionNames = [
    ("quantile", 1, true),
    ("wlsiter", 3, true),
    ("vce", 3, true),
    ("iterate", 4, true),
    ("trace", 5, false),
    ("log", 2, false),
    ("nolog", 4, false),
];

/// Options of `_qreg`.
const UNDERSCORE_QREG_OPTIONS: OptionNames = [
    ("quantile", 2, true),
    ("level", 1, true),
    ("iterate", 4, true),
    ("trace", 2, false),
    ("log", 2, false),
    ("nolog", 4, false),
    ("noconstant", 3, false),
];

/// Options within `vce()`.
const VCE_OPTIONS: OptionNames = [
    ("fitted", 3, false),
    ("residual", 3, false),
    ("kernel", 1, false),
    ("kernel", 1, true),
    ("hsheather", 2, false),
    ("bofinger", 2, false),
    ("chamberlain", 2, false),
];

/// Black-box Stata 19.5: option names are case-sensitive.
fn option_named(known: &OptionNames, opt: &crate::commands::ParsedOption) -> Option<&'static str> {
    let name = opt.raw_name.as_str();
    let is = |(full, min, arg): &&(&str, usize, bool)| {
        name.len() >= *min && full.starts_with(name) && *arg == opt.arg.is_some()
    };
    known.iter().find(is).map(|&(full, ..)| full)
}

/// A number, whose exponent can also start with `d`.
fn parse_number(arg: &str) -> Option<f64> {
    let number = arg.replace(['d', 'D'], "e").parse::<f64>().ok();
    number.filter(|v| v.is_finite())
}

/// The argument of `wlsiter()`, `reps()` or `fvwrap()`.
fn integer_argument(name: &str, arg: &str) -> Result<f64, SessionError> {
    let range = f64::from(i32::MIN)..=f64::from(i32::MAX);
    parse_number(arg)
        .filter(|v| range.contains(v) && v.fract() == 0.0)
        .ok_or_else(|| option_invalid(name))
}

fn parse_quantile_number(arg: &str) -> Result<f64, SessionError> {
    parse_number(arg).ok_or_else(|| SessionError::syntax("option quantile() incorrectly specified"))
}

/// Black-box Stata 19.5: the quantile and one less the level pass through a macro.
fn through_macro(v: f64) -> f64 {
    format_macro_number(v).parse().unwrap_or(v)
}

/// `quantile()` as a fraction: a value of at least 1 is a percentage.
fn quantile_fraction(v: f64) -> Result<f64, SessionError> {
    let q = through_macro(if v >= 1.0 { v / 100.0 } else { v });
    if q > 0.0 && q < 1.0 {
        Ok(q)
    } else {
        Err(SessionError::runtime(
            198,
            "quantiles must be between 0 and 1",
        ))
    }
}

fn parse_qreg_options(opts_raw: &str, programmer: bool) -> Result<QregOptions, SessionError> {
    let mut out = QregOptions {
        quantile: 0.5,
        wlsiter: 1,
        table: TableOptions::default(),
        vce: None,
        log_conflict: false,
    };
    let known = if programmer {
        &UNDERSCORE_QREG_OPTIONS
    } else {
        &QREG_OPTIONS
    };
    let mut seen: Vec<&'static str> = Vec::new();
    for opt in parse_options(opts_raw)? {
        let refused = || SessionError::option_not_allowed(&opt.raw_name);
        let Some(full) = option_named(known, &opt) else {
            if programmer || !out.table.take(&opt)? || out.table.seen.contains(&"dots") {
                return Err(refused());
            }
            continue;
        };
        // `qreg` takes `log` or `nolog` twice.
        if seen.contains(&full) && (programmer || opt.arg.is_some()) {
            return Err(refused());
        }
        seen.push(full);
        let arg = opt.arg.as_deref().unwrap_or("").trim();
        match full {
            "quantile" => {
                let v = parse_quantile_number(arg)?;
                // Values of at least 1 are percentages (`qreg` only; black-box Stata 19.5 `_qreg`
                // uses the number as given and returns degenerate results outside `(0, 1)`).
                if programmer && !(v > 0.0 && v < 1.0) {
                    return Err(SessionError::not_implemented(format!(
                        "_qreg, quantile({arg}) outside (0, 1) is not implemented"
                    )));
                }
                out.quantile = if programmer { v } else { quantile_fraction(v)? };
            }
            "wlsiter" => {
                let v = integer_argument(full, arg)?;
                if v < 1.0 {
                    return Err(SessionError::runtime(198, "wlsiter() must be at least 1"));
                }
                out.wlsiter = v as usize;
            }
            "vce" => out.vce = Some(arg.to_string()),
            "level" => {
                parse_level(arg)?;
            }
            "log" | "nolog" => {}
            "iterate" if arg.is_empty() && !programmer => {}
            _ => {
                if full == "iterate" && integer_argument(full, arg)? < 1.0 && !programmer {
                    return Err(option_invalid(full));
                }
                return Err(SessionError::not_implemented(format!(
                    "option {full} of quantile regressions is not implemented"
                )));
            }
        }
    }
    out.log_conflict = seen.contains(&"log") && seen.contains(&"nolog");
    if programmer && out.log_conflict {
        return Err(SessionError::option_not_allowed("nolog"));
    }
    Ok(out)
}

/// Black-box Stata 19.5: `_qreg` checks its `level()` before the sample and the other options.
fn check_level_of_underscore_qreg(opts_raw: &str) -> Result<(), SessionError> {
    for opt in parse_options(opts_raw).unwrap_or_default() {
        if option_named(&UNDERSCORE_QREG_OPTIONS, &opt) == Some("level") {
            parse_level(opt.arg.as_deref().unwrap_or("").trim())?;
        }
    }
    Ok(())
}

/// Whether `vce()` names the robust variance or `iid`, if it names one.
fn parse_vce(arg: &str) -> Result<Option<bool>, SessionError> {
    let invalid = || SessionError::runtime(198, format!("vce({arg}) invalid"));
    let (kind, options) = arg.split_once(',').unwrap_or((arg, ""));
    let robust = match kind.trim() {
        "" => None,
        "iid" => Some(false),
        kind if "robust".starts_with(kind) => Some(true),
        _ => return Err(invalid()),
    };
    let (mut density, mut bandwidth) = (None, None);
    for opt in parse_options(options.trim_end().trim_end_matches(','))? {
        let full = option_named(&VCE_OPTIONS, &opt).ok_or_else(invalid)?;
        let method = match full {
            "fitted" | "residual" | "kernel" => &mut density,
            _ => &mut bandwidth,
        };
        if method.replace(full).is_some() {
            return Err(invalid());
        }
    }
    if robust == Some(true) && density == Some("residual") {
        return Err(SessionError::runtime(
            184,
            "vce(robust) and residual may not be combined",
        ));
    }
    if density.is_some_and(|m| m != "fitted") || bandwidth.is_some_and(|m| m != "hsheather") {
        return Err(SessionError::not_implemented(format!(
            "qreg, vce({arg}) is not implemented"
        )));
    }
    Ok(robust)
}

/// Compensated (Neumaier) sum.
#[derive(Clone, Copy, Default)]
struct Sum {
    hi: f64,
    lo: f64,
}

impl Sum {
    #[inline]
    fn add(&mut self, x: f64) {
        let t = self.hi + x;
        if self.hi.abs() >= x.abs() {
            self.lo += (self.hi - t) + x;
        } else {
            self.lo += (x - t) + self.hi;
        }
        self.hi = t;
    }

    #[inline]
    fn total(self) -> f64 {
        if self.lo != 0.0 && self.lo.is_finite() {
            self.hi + self.lo
        } else {
            self.hi
        }
    }
}

fn csum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = Sum::default();
    for x in values {
        sum.add(x);
    }
    sum.total()
}

/// A column of the design. Of one that is zero almost everywhere, such as the dummy of a factor
/// level, only the other values are kept. Sums may skip the zeros: with finite factors their
/// products are `0`, which changes no bit of a sum (but the sign of a zero, on which nothing
/// depends).
#[derive(Clone)]
enum Column {
    All(Vec<f64>),
    /// `(observation, value)`, in the order of the observations.
    Few(Vec<(u32, f64)>),
}

impl Column {
    fn new(values: Vec<f64>) -> Self {
        let few = values.iter().filter(|v| v.to_bits() != 0).count();
        if few > values.len() / 4 || u32::try_from(values.len()).is_err() {
            return Self::All(values);
        }
        let mut kept = Vec::with_capacity(few);
        let entries = values.iter().zip(0..).filter(|(v, _)| v.to_bits() != 0);
        kept.extend(entries.map(|(&v, i)| (i, v)));
        Self::Few(kept)
    }

    /// The values of all `n` observations.
    fn values(&self, n: usize) -> Cow<'_, [f64]> {
        match self {
            Self::All(x) => Cow::Borrowed(x),
            Self::Few(x) => {
                let mut all = vec![0.0; n];
                for &(i, x) in x {
                    all[i as usize] = x;
                }
                Cow::Owned(all)
            }
        }
    }

    /// Sum of `term(observation, value)`, which is `0` for the value `0`, from left to right.
    #[inline]
    fn sum(&self, term: impl Fn(usize, f64) -> f64) -> f64 {
        match self {
            Self::All(x) => x.iter().enumerate().map(|(i, x)| term(i, *x)).sum(),
            Self::Few(x) => x.iter().map(|&(i, x)| term(i as usize, x)).sum(),
        }
    }

    /// Compensated `sum(w x)`.
    #[inline]
    fn weighted(&self, w: impl Fn(usize) -> f64) -> f64 {
        match self {
            Self::All(x) => csum(x.iter().enumerate().map(|(i, x)| w(i) * x)),
            Self::Few(x) => csum(x.iter().map(|&(i, x)| w(i as usize) * x)),
        }
    }

    /// `add` the products with `b` to `out`.
    #[inline]
    fn times<T>(&self, b: f64, out: &mut [T], add: impl Fn(&mut T, f64)) {
        match self {
            Self::Few(x) if b.is_finite() => {
                for &(i, x) in x {
                    add(&mut out[i as usize], x * b);
                }
            }
            _ => {
                let x = self.values(out.len());
                for (o, x) in out.iter_mut().zip(x.iter()) {
                    add(o, x * b);
                }
            }
        }
    }
}

/// The columns of a design of which all values are kept, with their positions.
fn dense_columns(columns: &[Column]) -> Vec<(usize, &[f64])> {
    let mut full = Vec::new();
    for (j, x) in columns.iter().enumerate() {
        if let Column::All(x) = x {
            full.push((j, x.as_slice()));
        }
    }
    full
}

/// The values of the [`Column::Few`] of a design by observation.
#[derive(Default)]
struct Rows {
    /// Where an observation starts in `values`; empty without such columns.
    start: Vec<usize>,
    /// `(column, value)`
    values: Vec<(u32, f64)>,
}

impl Rows {
    fn new(n: usize, columns: &[Column]) -> Self {
        let mut few = Vec::new();
        for (j, x) in (0..).zip(columns) {
            if let Column::Few(x) = x {
                few.push((j, x));
            }
        }
        if few.is_empty() {
            return Self::default();
        }
        // `start[i + 1]` is where the next value of observation `i` goes.
        let mut start = vec![0; n + 2];
        for (i, _) in few.iter().flat_map(|(_, x)| x.iter()) {
            start[*i as usize + 2] += 1;
        }
        for i in 0..n {
            start[i + 2] += start[i + 1];
        }
        let mut values = vec![(0, 0.0); start[n + 1]];
        for (j, x) in few {
            for &(i, x) in x {
                let next = &mut start[i as usize + 1];
                values[*next] = (j, x);
                *next += 1;
            }
        }
        start.pop();
        Self { start, values }
    }

    #[inline]
    fn of(&self, i: usize) -> &[(u32, f64)] {
        match self.start.get(i..i + 2) {
            Some(at) => &self.values[at[0]..at[1]],
            None => &[],
        }
    }

    /// Pass the values of the observations in `order` that are not zero, as `(column, value)` in
    /// the order of the columns, to `f`. The rows are those of `columns`.
    fn each(
        &self,
        columns: &[Column],
        order: impl Iterator<Item = usize>,
        mut f: impl FnMut(usize, &[(usize, f64)]),
    ) {
        let all = dense_columns(columns);
        let mut row: Vec<(usize, f64)> = Vec::with_capacity(columns.len());
        for i in order {
            row.clear();
            let values = all.iter().map(|&(j, x)| (j, x[i]));
            let values = values.chain(self.of(i).iter().map(|&(j, x)| (j as usize, x)));
            row.extend(values.filter(|(_, x)| *x != 0.0));
            if !self.start.is_empty() {
                row.sort_unstable_by_key(|(j, _)| *j);
            }
            f(i, &row);
        }
    }
}

/// Triangular factors of the basis system `x_(basis[c])'b = y_(basis[c])`, one row per basis
/// position. The operation order is part of the contract (see the module docs). Operations with a
/// zero are left out: with many dummies they are most of them.
struct BasisLu {
    /// Pivot order of the coefficients; carried over from basis to basis.
    ix: Vec<usize>,
    /// Where a coefficient stands in `ix`.
    at: Vec<usize>,
    /// The basis positions in place.
    placed: Vec<BasisRow>,
    /// `(position, value)` before the pivots, row by row, each in ascending order.
    before: Vec<(usize, f64)>,
    /// The values after the pivots, row by row.
    after: Vec<AfterPivot>,
    /// Of every coefficient, the last of its values in `after`, or `NONE`.
    last: Vec<usize>,
    /// The row in work by coefficient, and a bit for each position of `ix` where it has a value.
    /// Zero between calls.
    row: Vec<f64>,
    filled: Vec<u64>,
}

struct BasisRow {
    pivot: f64,
    /// Where its values start in `before` and `after`.
    before: usize,
    after: usize,
}

struct AfterPivot {
    coefficient: usize,
    value: f64,
    /// Basis position of the row.
    position: usize,
    /// The previous value of the coefficient in `after`, or `NONE`.
    previous: usize,
}

const NONE: usize = usize::MAX;

impl BasisLu {
    fn new(p: usize) -> Self {
        Self {
            ix: (0..p).collect(),
            at: (0..p).collect(),
            placed: Vec::with_capacity(p),
            before: Vec::with_capacity(4 * p),
            after: Vec::with_capacity(4 * p),
            last: vec![NONE; p],
            row: vec![0.0; p],
            filled: vec![0; p.div_ceil(64)],
        }
    }

    fn before(&self, c: usize) -> &[(usize, f64)] {
        let end = self.placed.get(c + 1).map(|row| row.before);
        &self.before[self.placed[c].before..end.unwrap_or(self.before.len())]
    }

    fn after(&self, c: usize) -> &[AfterPivot] {
        let end = self.placed.get(c + 1).map(|row| row.after);
        &self.after[self.placed[c].after..end.unwrap_or(self.after.len())]
    }

    /// Take the basis positions from `from` on out again.
    fn remove(&mut self, from: usize) {
        let first = &self.placed[from];
        self.before.truncate(first.before);
        for value in self.after.drain(first.after..).rev() {
            self.last[value.coefficient] = value.previous;
        }
        self.placed.truncate(from);
    }

    /// Eliminate the design row of the next basis position, which has the `(column, value)` of
    /// `row` and is zero elsewhere. `false`: the row depends on the earlier ones, its pivots are
    /// not above `least`.
    fn place(&mut self, row: impl Iterator<Item = (usize, f64)>, least: f64) -> bool {
        let next = self.placed.len();
        row.for_each(|(j, x)| {
            self.row[j] = x;
            self.filled[self.at[j] / 64] |= 1 << (self.at[j] % 64);
        });
        let (before, after) = (self.before.len(), self.after.len());
        // The position of the pivot, and where its value is in `after`.
        let mut pivot = None;
        let mut largest = least;
        for word in 0..self.filled.len() {
            let mut filled = std::mem::take(&mut self.filled[word]);
            while filled != 0 {
                let c = word * 64 + filled.trailing_zeros() as usize;
                filled &= filled - 1;
                let j = self.ix[c];
                let value = std::mem::take(&mut self.row[j]);
                if value == 0.0 {
                    continue;
                }
                if c >= next {
                    if value.abs() > largest {
                        largest = value.abs();
                        pivot = Some((c, self.after.len()));
                    }
                    self.after.push(AfterPivot {
                        coefficient: j,
                        value,
                        position: next,
                        previous: NONE,
                    });
                    continue;
                }
                self.before.push((c, value));
                let end = self.placed.get(c + 1).map_or(after, |row| row.after);
                for factor in &self.after[self.placed[c].after..end] {
                    self.row[factor.coefficient] -= value * factor.value;
                    // This is a later position.
                    let at = self.at[factor.coefficient];
                    if at / 64 == word {
                        filled |= 1 << (at % 64);
                    } else {
                        self.filled[at / 64] |= 1 << (at % 64);
                    }
                }
            }
        }
        let Some((pivot, at)) = pivot else {
            self.before.truncate(before);
            self.after.truncate(after);
            return false;
        };
        let divisor = self.after.swap_remove(at).value;
        for (at, factor) in (after..).zip(&mut self.after[after..]) {
            factor.value /= divisor;
            factor.previous = std::mem::replace(&mut self.last[factor.coefficient], at);
        }
        self.placed.push(BasisRow {
            pivot: divisor,
            before,
            after,
        });
        self.ix.swap(next, pivot);
        self.at[self.ix[next]] = next;
        self.at[self.ix[pivot]] = pivot;
        true
    }

    /// Solve `B'u = g`: the multipliers of the basis positions.
    fn multipliers(&self, g: &[f64], u: &mut [f64]) {
        for (v, &j) in u.iter_mut().zip(&self.ix) {
            *v = g[j];
        }
        for c in 0..u.len() {
            let done = u[c];
            for factor in self.after(c) {
                u[self.at[factor.coefficient]] -= factor.value * done;
            }
        }
        for c in (0..u.len()).rev() {
            u[c] /= self.placed[c].pivot;
            let done = u[c];
            for &(i, factor) in self.before(c) {
                u[i] -= factor * done;
            }
        }
    }

    /// Solve `B b = rhs` (`rhs` by basis position; overwritten). A zero in `b` can have another
    /// sign than in `solution`.
    fn coefficients(&self, rhs: &mut [f64], b: &mut [f64]) {
        for c in 0..rhs.len() {
            for &(i, factor) in self.before(c) {
                rhs[c] -= factor * rhs[i];
            }
            rhs[c] /= self.placed[c].pivot;
        }
        for (i, &j) in self.ix.iter().enumerate().rev() {
            b[j] = rhs[i];
            let mut next = self.last[j];
            while next != NONE {
                let factor = &self.after[next];
                rhs[factor.position] -= factor.value * rhs[i];
                next = factor.previous;
            }
        }
    }

    /// `coefficients` with the operations that only give a zero its sign.
    fn solution(&self, mut rhs: Vec<f64>) -> Vec<f64> {
        let p = rhs.len();
        let mut row = vec![0.0; p];
        for c in 0..p {
            row[..c].fill(0.0);
            self.before(c).iter().for_each(|&(i, v)| row[i] = v);
            for i in 0..c {
                rhs[c] -= row[i] * rhs[i];
            }
            rhs[c] /= self.placed[c].pivot;
        }
        for c in (0..p).rev() {
            row[c + 1..].fill(0.0 / self.placed[c].pivot);
            for factor in self.after(c) {
                row[self.at[factor.coefficient]] = factor.value;
            }
            for i in (c + 1..p).rev() {
                rhs[c] -= row[i] * rhs[i];
            }
        }
        self.at.iter().map(|&at| rhs[at]).collect()
    }
}

/// A breakpoint a step of `Lp::simplex` crosses: `(distance, slope change, observation)`.
type Breakpoint = (f64, f64, usize);

/// Finds the farthest breakpoint of a step after the last farthest one was taken off its list: the
/// one a pass over the list finds, at equal distances the lowest position. Away from the median a
/// step takes off about as many breakpoints as there are observations, and a pass for each of them
/// would be quadratic.
#[derive(Default)]
struct Farthest {
    /// `(rank of the distance, position)`. Empty until the list is long, afterwards it has an entry
    /// for every position; entries of breakpoints that have moved go when they come to the top.
    heap: BinaryHeap<(i64, Reverse<usize>)>,
}

impl Farthest {
    /// Up to this length a pass over the list is as fast as the heap.
    const SHORT: usize = 64;

    /// Integers in the order of the distances (`-0` equals `0`); `None` for NaN, which a comparison
    /// never finds greater.
    fn rank(distance: f64) -> Option<i64> {
        let bits = (distance + 0.0).to_bits() as i64;
        (!distance.is_nan()).then_some(bits ^ (((bits >> 63) as u64) >> 1) as i64)
    }

    /// Another breakpoint now stands at position `at`, if the list still reaches it.
    fn moved(&mut self, kept: &[Breakpoint], at: usize) {
        if !self.heap.is_empty()
            && let Some(rank) = kept.get(at).and_then(|c| Self::rank(c.0))
        {
            self.heap.push((rank, Reverse(at)));
        }
    }

    fn position(&mut self, kept: &[Breakpoint]) -> usize {
        let Some(first) = kept.first() else {
            return 0;
        };
        if self.heap.is_empty() && kept.len() <= Self::SHORT {
            let mut last = (0, first.0);
            for (at, c) in kept.iter().enumerate() {
                if c.0 > last.1 {
                    last = (at, c.0);
                }
            }
            return last.0;
        }
        // Nothing is greater than a NaN a pass starts from.
        if first.0.is_nan() {
            return 0;
        }
        if self.heap.is_empty() {
            let ranks = kept.iter().map(|c| Self::rank(c.0)).enumerate();
            self.heap
                .extend(ranks.filter_map(|(at, rank)| Some((rank?, Reverse(at)))));
        }
        while let Some(&(rank, Reverse(at))) = self.heap.peek() {
            if kept.get(at).and_then(|c| Self::rank(c.0)) == Some(rank) {
                return at;
            }
            self.heap.pop();
        }
        0
    }
}

/// How a regressor is written, which decides how Stata sums its products in `regress`.
#[derive(Clone, Copy, PartialEq)]
enum ColumnKind {
    /// A variable or a product of variables.
    Continuous,
    /// Levels of factor variables.
    Factor,
    /// Levels of factor variables times variables.
    Mixed,
}

/// Quantile-regression linear program over a fixed design.
struct Lp {
    n: usize,
    p: usize,
    /// Of every column but the constant.
    kinds: Vec<ColumnKind>,
    /// Without factor-variable notation.
    plain: bool,
    /// The `p` columns of the design, constant last.
    x: Vec<Column>,
    rows: Rows,
    y: Vec<f64>,
    /// Weight of every observation.
    w: Vec<f64>,
}

struct LpFit {
    b: Vec<f64>,
    basis: Vec<usize>,
    /// `false`: the simplex stopped at a degenerate vertex (`_rc = 430`, see the module docs).
    converged: bool,
    /// Every residual is exactly zero.
    exact: bool,
    /// Residuals with the rounding of the steps.
    residuals: Vec<f64>,
}

impl Lp {
    /// `x` has the regressors, to which the constant is added.
    fn new(
        mut x: Vec<Column>,
        kinds: Vec<ColumnKind>,
        plain: bool,
        y: Vec<f64>,
        w: Vec<f64>,
    ) -> Self {
        let n = y.len();
        x.push(Column::All(vec![1.0; n]));
        Self {
            n,
            p: x.len(),
            kinds,
            plain,
            rows: Rows::new(n, &x),
            x,
            y,
            w,
        }
    }

    /// The regressors of the observations in `order`, one of which can come several times.
    fn regressors(&self, order: &[usize]) -> Vec<Column> {
        let empty = |x: &Column| match x {
            Column::All(x) => Column::All(order.iter().map(|&i| x[i]).collect()),
            Column::Few(x) => Column::Few(Vec::with_capacity(x.len())),
        };
        let mut columns: Vec<Column> = self.x[..self.p - 1].iter().map(empty).collect();
        if !self.rows.start.is_empty() {
            for (at, &i) in (0..).zip(order) {
                for &(j, v) in self.rows.of(i) {
                    if let Column::Few(x) = &mut columns[j as usize] {
                        x.push((at, v));
                    }
                }
            }
        }
        columns
    }

    fn objective(&self, b: &[f64], q: f64) -> f64 {
        let mut fit = vec![Sum::default(); self.n];
        for (x, b) in self.x.iter().zip(b) {
            x.times(*b, &mut fit, Sum::add);
        }
        csum((0..self.n).map(|i| {
            let r = self.y[i] - fit[i].total();
            self.w[i] * r * if r > 0.0 { q } else { q - 1.0 }
        }))
    }

    /// Coefficients of `regress target` with `[iweight = w]` on the columns, over the
    /// observations in `order`. The floating-point operations are
    /// those of Stata's `regress` (black-box: every bit of `_b[]` on variables, factor variables
    /// and their products; weighted fits on a factor times a variable agree to rounding),
    /// because `bsqreg` tests the result for exact zeros and `qreg` breaks ties between residuals
    /// by it. A column without variation of its own has coefficient 0.
    fn regress(&self, order: &[usize], w: &[f64], target: &[f64]) -> Vec<f64> {
        use ColumnKind::{Continuous, Factor, Mixed};
        let (n, k) = (self.n, self.p - 1);
        let weights: Vec<f64> = order.iter().map(|&i| w[i]).collect();
        let sum_w = csum(weights.iter().copied());
        // The regressors, then the target.
        let kind = |j: usize| self.kinds.get(j).copied().unwrap_or(Continuous);
        let mut columns = self.regressors(order);
        columns.push(Column::All(order.iter().map(|&i| target[i]).collect()));
        let means: Vec<f64> = (columns.iter())
            .map(|x| x.weighted(|i| weights[i]) / sum_w)
            .collect();
        if k == 0 {
            return means;
        }
        if !self.rows.start.is_empty() {
            // Zeros can be skipped as long as no product overflows.
            let largest = |x: &[f64]| x.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
            let most = (self.x.iter()).fold(largest(target), |most, x| match x {
                Column::All(x) => most.max(largest(x)),
                Column::Few(x) => x.iter().fold(most, |most, (_, x)| most.max(x.abs())),
            });
            let finite = means.iter().all(|mean| mean.is_finite());
            if !finite || !(4.0 * most * largest(&weights)).is_finite() {
                for x in &mut columns {
                    *x = Column::All(x.values(n).into_owned());
                }
            }
        }
        let deviations: Vec<Vec<f64>> = (columns.iter().zip(&means).enumerate())
            .map(|(j, (x, mean))| match (kind(j), x) {
                (Continuous, x) => x.values(n).iter().map(|x| x - mean).collect(),
                _ => Vec::new(),
            })
            .collect();
        // Cross products of deviations, summed from left to right, with the later column in the
        // row; the last row has those with the target. A column with factor levels is mostly
        // zeros, and only its other observations enter.
        let mut products = vec![0.0; (k + 1) * k];
        for a in 0..k {
            let x = columns[a].values(n);
            let deviation = |i: usize| x[i] - means[a];
            for b in 0..=k {
                products[a.max(b) * k + a.min(b)] = match (kind(a), kind(b)) {
                    (Factor, Factor) if a <= b => {
                        columns[b].sum(|i, v| weights[i] * v * x[i]) - sum_w * means[b] * means[a]
                    }
                    (Continuous, Factor) | (Factor, Mixed) => {
                        columns[b].sum(|i, v| weights[i] * deviation(i) * v)
                    }
                    (Mixed, Mixed) if a <= b => {
                        columns[b].sum(|i, v| weights[i] * deviation(i) * v)
                    }
                    (Factor, Continuous) if b == k => {
                        columns[a].sum(|i, v| weights[i] * deviations[b][i] * v)
                    }
                    (Mixed, Continuous) => {
                        let terms = deviations[b].iter().zip(&weights).enumerate();
                        terms.map(|(i, (b, w))| w * b * deviation(i)).sum()
                    }
                    (Continuous, Continuous) if b <= a || b == k => {
                        let terms = deviations[a].iter().zip(&deviations[b]).zip(&weights);
                        terms.map(|((a, b), w)| w * a * b).sum()
                    }
                    _ => continue,
                };
            }
        }
        let scale: Vec<f64> = (0..k)
            .map(|j| {
                let s = products[j * k + j];
                let rounding = if kind(j) == Factor { 1e-12 } else { 1e-20 };
                let varies = s > rounding * sum_w * means[j] * means[j];
                if varies { s.sqrt() } else { 0.0 }
            })
            .collect();
        // Correlations; the last row has the products with the target.
        let correlation: Vec<Vec<f64>> = (0..=k)
            .map(|i| {
                let of = |j: usize| match (scale[j], i < k) {
                    (0.0, _) => 0.0,
                    (_, true) if scale[i] == 0.0 => 0.0,
                    (of_j, true) => products[i * k + j] / (scale[i] * of_j),
                    (of_j, false) => products[k * k + j] / of_j,
                };
                (0..=i.min(k - 1)).map(of).collect()
            })
            .collect();
        // Their Cholesky factor, and whether it left out a regressor that is not in `out`; the last
        // row is the forward solution. A regressor left out has coefficient 0.
        let limit = COLLINEAR_IN_REGRESS[usize::from(self.plain)];
        let factor = |out: &[bool]| {
            let mut l = vec![vec![0.0; k + 1]; k + 1];
            let mut collinear = false;
            for i in 0..=k {
                for j in 0..=i.min(k - 1) {
                    if scale[j] == 0.0 || out[j] || i < k && (scale[i] == 0.0 || out[i]) {
                        continue;
                    }
                    let known = (0..j).map(|c| -(l[i][c] * l[j][c]));
                    let rest = csum(std::iter::once(correlation[i][j]).chain(known));
                    l[i][j] = if i == j {
                        collinear |= rest <= limit;
                        if rest > limit { rest.sqrt() } else { 0.0 }
                    } else if l[j][j] > 0.0 {
                        rest / l[j][j]
                    } else {
                        0.0
                    };
                }
            }
            (l, collinear)
        };
        let (mut l, collinear) = factor(&vec![false; k]);
        if collinear && self.plain {
            l = factor(&left_out_by_size(&correlation[..k], &scale, limit)).0;
        }
        let mut b = l[k][..k].to_vec();
        for j in (0..k).rev() {
            if l[j][j] > 0.0 {
                let known = (j + 1..k).map(|i| -(l[i][j] * b[i]));
                b[j] = csum(std::iter::once(b[j]).chain(known)) / l[j][j];
            }
        }
        for (b, d) in b.iter_mut().zip(&scale) {
            *b = if *d > 0.0 { *b / d } else { 0.0 };
        }
        b.push(means[k] - csum(b.iter().zip(&means).map(|(b, m)| b * m)));
        b
    }

    /// `X b`.
    fn fitted(&self, b: &[f64]) -> Vec<f64> {
        let mut fit = vec![0.0; self.n];
        for (x, b) in self.x.iter().zip(b) {
            x.times(*b, &mut fit, |f, v| *f += v);
        }
        fit
    }

    /// `X'WX` with the sums over the observations in `order`. The rounding is Stata's (black-box
    /// Stata 19.5): without factor-variable notation or omitted variables all sums are plain ones,
    /// as those of Mata's `cross()`; otherwise they are those of `matrix accum`, which sums the
    /// products with the constant exactly. It decides which of several tied coefficients a singular
    /// matrix keeps.
    fn cross_products(&self, w: &[f64], order: &[usize]) -> Vec<f64> {
        let p = self.p;
        let mixed: Vec<bool> = (0..p)
            .map(|j| self.kinds.get(j) == Some(&ColumnKind::Mixed))
            .collect();
        let mut products = vec![0.0; p * p];
        let mut totals = vec![Sum::default(); p];
        // Zeros add nothing, and with dummies most values are zero.
        let order = order.iter().copied();
        self.rows.each(&self.x, order, |i, row| {
            for (at, &(a, xa)) in row.iter().enumerate() {
                let wxa = w[i] * xa;
                if !self.plain {
                    totals[a].add(wxa);
                }
                for &(b, xb) in &row[..=at] {
                    // The product of a factor and a variable comes second.
                    products[a * p + b] += if mixed[a] && !mixed[b] {
                        w[i] * xb * xa
                    } else {
                        wxa * xb
                    };
                }
            }
        });
        for a in 0..p {
            for b in 0..=a {
                if !self.plain && a == p - 1 {
                    products[a * p + b] = totals[b].total();
                }
                products[b * p + a] = products[a * p + b];
            }
        }
        products
    }

    /// Observations in the order in which the simplex of `qreg` sees them. `first` are the weights
    /// of the first least-squares fit.
    fn start_order(
        &self,
        first: &[f64],
        q: f64,
        wlsiter: usize,
        cancel: &crate::session::CancelToken,
    ) -> Result<Vec<usize>, SessionError> {
        let mut order: Vec<usize> = (0..self.n).collect();
        let residuals = |w: &[f64], target: &[f64]| -> Vec<f64> {
            let fit = self.fitted(&self.regress(&order, w, target));
            self.y.iter().zip(fit).map(|(y, f)| y - f).collect()
        };
        let mut r = residuals(first, &self.y);
        for _ in 0..wlsiter {
            cancel.check()?;
            let w: Vec<f64> = (r.iter().zip(&self.y).zip(&self.w))
                .map(|((r, y), w)| {
                    let weight = w / r.abs();
                    let counts = r.abs() > WLS_ON_FIT * y.abs() && weight.is_finite();
                    if counts { weight } else { 0.0 }
                })
                .collect();
            if w.iter().all(|w| *w == 0.0) {
                break;
            }
            let target: Vec<f64> = (self.y.iter().zip(&r))
                .map(|(y, r)| y + (2.0 * q - 1.0) * r.abs())
                .collect();
            let next = residuals(&w, &target);
            let settled = next == r;
            r = next;
            if settled {
                break;
            }
        }
        let loss: Vec<f64> = r
            .iter()
            .map(|r| r * if *r > 0.0 { q } else { q - 1.0 })
            .collect();
        order.sort_by(|&a, &b| loss[a].total_cmp(&loss[b]));
        Ok(order)
    }

    /// The simplex over the observations in `order` (rules in the module docs).
    fn simplex(
        &self,
        q: f64,
        order: &[usize],
        cancel: &crate::session::CancelToken,
    ) -> Result<LpFit, SessionError> {
        let (n, p) = (self.n, self.p);
        let mut x = self.regressors(order);
        x.push(Column::All(vec![1.0; n]));
        let y: Vec<f64> = order.iter().map(|&i| self.y[i]).collect();
        let w: Vec<f64> = order.iter().map(|&i| self.w[i]).collect();
        let all = dense_columns(&x);
        // The weighted regressors of an observation that are not zero.
        let row = |i: usize| {
            let few = self.rows.of(order[i]).iter();
            let few = few.map(|&(j, x)| (j as usize, x));
            let values = all.iter().map(move |(j, x)| (*j, x[i])).chain(few);
            let w = w[i];
            values.map(move |(j, x)| (j, w * x))
        };
        // `out[i] = sum_j x[i][j] b[j]`, terms added in the order of `columns`.
        let multiply = |b: &[f64], columns: &mut dyn Iterator<Item = usize>, out: &mut [f64]| {
            out.fill(0.0);
            for j in columns {
                if b[j] != 0.0 {
                    x[j].times(b[j], out, |o, v| *o += v);
                }
            }
        };

        let mut lu = BasisLu::new(p);
        let mut basis: Vec<usize> = Vec::with_capacity(p);
        for i in 0..n {
            if basis.len() == p {
                break;
            }
            if lu.place(row(i), PIVOT_TOL) {
                basis.push(i);
            }
        }
        if basis.len() < p {
            return Err(singular());
        }

        let mut b = vec![0.0; p];
        let mut rhs: Vec<f64> = basis.iter().map(|&i| w[i] * y[i]).collect();
        lu.coefficients(&mut rhs, &mut b);
        let mut xd = vec![0.0; n];
        multiply(&b, &mut lu.ix.iter().copied(), &mut xd);
        let mut r: Vec<f64> = y.iter().zip(&xd).map(|(y, f)| y - f).collect();
        // Side of the fit an observation counts on: `1`, `-1`, or `0` in the basis.
        let mut side: Vec<f64> = r
            .iter()
            .map(|r| if *r < 0.0 { -1.0 } else { 1.0 })
            .collect();
        // The rounding in a basis residual stays: it counts again once the observation leaves.
        for &i in &basis {
            side[i] = 0.0;
        }
        let slope = |side: f64| if side > 0.0 { q } else { q - 1.0 };
        let share = |i: usize, x: f64| match side[i] {
            0.0 => 0.0,
            side => slope(side) * (w[i] * x),
        };
        let mut g: Vec<f64> = x.iter().map(|x| 0.0 + x.sum(share)).collect();

        let mut u = vec![0.0; p];
        let mut delta = vec![0.0; p];
        let mut change = vec![(0.0, 0.0); p];
        // Breakpoints crossed by the step.
        let mut kept: Vec<Breakpoint> = Vec::new();
        let mut farthest = Farthest::default();
        let max_iter = 1000usize.max(50 * (n + p));
        for _ in 0..max_iter {
            cancel.check()?;
            lu.multipliers(&g, &mut u);
            let mut edge: Option<(f64, usize, f64)> = None;
            for (k, &uk) in u.iter().enumerate() {
                for (d, sign) in [(uk + q, 1.0), (-uk + (1.0 - q), -1.0)] {
                    if d < -DESCENT_TOL && edge.is_none_or(|(least, _, _)| d <= least) {
                        edge = Some((d, k, sign));
                    }
                }
            }
            let done = |converged: bool| {
                let b = lu.solution(basis.iter().map(|&i| w[i] * y[i]).collect());
                let mut residuals = vec![0.0; n];
                for (&i, r) in order.iter().zip(&r) {
                    residuals[i] = *r;
                }
                Ok(LpFit {
                    b,
                    residuals,
                    basis: basis.iter().map(|&i| order[i]).collect(),
                    converged,
                    exact: r
                        .iter()
                        .zip(&side)
                        .all(|(r, side)| *r == 0.0 || *side == 0.0),
                })
            };
            let Some((d, k, sign)) = edge else {
                return done(true);
            };
            rhs.fill(0.0);
            rhs[k] = -sign;
            lu.coefficients(&mut rhs, &mut delta);
            multiply(&delta, &mut (0..p), &mut xd);
            for (d, w) in xd.iter_mut().zip(&w) {
                *d *= w;
            }
            // Along the edge the basis stays exactly where it is, but for the leaving observation.
            for (c, &i) in basis.iter().enumerate() {
                xd[i] = if c == k { -sign } else { 0.0 };
            }

            let target = -d;
            let (mut total, mut last, mut full, mut moves) = (0.0, 0usize, false, false);
            kept.clear();
            farthest.heap.clear();
            for i in 0..n {
                if side[i] * xd[i] <= PIVOT_TOL {
                    continue;
                }
                let (t, w) = (r[i] / xd[i] * w[i], xd[i].abs());
                moves |= t > 0.0;
                if full && t >= kept[last].0 {
                    continue;
                }
                total += w;
                if total >= target {
                    while !kept.is_empty() && kept[last].0 > t && total - kept[last].1 >= target {
                        total -= kept[last].1;
                        kept.swap_remove(last);
                        farthest.moved(&kept, last);
                        last = farthest.position(&kept);
                    }
                }
                kept.push((t, w, i));
                let newest = kept.len() - 1;
                // At equal distances the earlier one stays last until the slope is covered.
                if newest == 0 || t > kept[last].0 || (t == kept[last].0 && total >= target) {
                    last = newest;
                }
                if total >= target {
                    full = true;
                    kept.swap(last, newest);
                    farthest.moved(&kept, last);
                    farthest.moved(&kept, newest);
                    last = newest;
                }
            }
            if !full {
                return Err(SessionError::runtime(498, "qreg: unbounded linear program"));
            }
            if !moves {
                return done(false);
            }

            let (step, _, enter) = kept.swap_remove(last);
            for &(_, _, i) in &kept {
                row(i).for_each(|(j, x)| g[j] -= side[i] * x);
                side[i] = -side[i];
            }
            let leave = basis[k];
            change.fill((0.0, 0.0));
            row(leave).for_each(|(j, x)| change[j].0 = x);
            row(enter).for_each(|(j, x)| change[j].1 = x);
            for (g, (out, into)) in g.iter_mut().zip(&change) {
                *g += slope(sign) * out - slope(side[enter]) * into;
            }
            for ((r, d), w) in r.iter_mut().zip(&xd).zip(&w) {
                *r -= step * d / w;
            }
            side[leave] = sign;
            side[enter] = 0.0;
            basis[k] = enter;
            lu.remove(k);
            for &i in &basis[k..] {
                // Black-box Stata 19.5: only the first basis has a limit for its pivots.
                if !lu.place(row(i), 0.0) {
                    return Err(singular());
                }
            }
        }
        Err(not_converged())
    }

    /// The order statistic of the outcome at `q` and the objective there. Black-box Stata 19.5:
    /// without weights (`by_rank`) it is `y_(floor((n + 1) q))`, with weights the first value whose
    /// cumulated share of them, of which `total` is the sum, reaches `q`.
    fn order_statistic(&self, q: f64, total: f64, by_rank: bool) -> (f64, f64) {
        let mut sorted: Vec<(f64, f64)> = self.y.iter().copied().zip(self.w.clone()).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let last = self.n - 1;
        let at = if by_rank {
            (((self.n as f64 + 1.0) * q + 1e-9).floor() as usize).max(1) - 1
        } else {
            let mut cum = 0.0;
            let reached = sorted.iter().position(|(_, w)| {
                cum += w;
                cum / total >= q
            });
            reached.unwrap_or(last)
        };
        let value = sorted[at.min(last)].0;
        let objective = csum(self.y.iter().zip(&self.w).map(|(y, w)| {
            let r = y - value;
            w * r * if r > 0.0 { q } else { q - 1.0 }
        }));
        (value, objective)
    }
}

/// Black-box Stata 19.5: a regressor too small for the pivots of the simplex is `r(2001)`.
fn singular() -> SessionError {
    SessionError::runtime(2001, "insufficient observations")
}

fn not_converged() -> SessionError {
    SessionError::runtime(430, "convergence not achieved")
}

/// Black-box Stata 19.5: whether a regressor is collinear, by the sum of squares it has left given
/// the constant and other regressors, and its own (about zero).
fn collinear(left: f64, raw: f64, _centered: f64) -> bool {
    !left.is_finite() || left < 1e-19 || left < 1e-9 * raw
}

/// The old `qreg` and `bsqreg` take their coefficients from a `regress` of the fitted values. In
/// factor-variable notation its limit is wider, so that a regressor can be in the linear program
/// and have no coefficient.
fn collinear_in_regress(left: f64, _raw: f64, centered: f64) -> bool {
    left < COLLINEAR_IN_REGRESS[0] * centered
}

/// In-order modified Gram–Schmidt over the centered columns, with weights if there are any: the
/// columns to keep, and those that `drops` finds collinear with the constant and the columns kept
/// before them. It gets their sums of squares: what is left, about zero, and about the mean.
fn ordered_collinearity_sweep(
    candidates: &[usize],
    cols: &[Column],
    n: usize,
    weights: Option<&[f64]>,
    drops: impl Fn(f64, f64, f64) -> bool,
) -> (Vec<usize>, Vec<usize>) {
    if let Some(found) = sweep_by_products(candidates, cols, n, weights, &drops) {
        return found;
    }
    let mut kept = Vec::new();
    let mut dropped = Vec::new();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for &c in candidates {
        let col = &cols[c];
        let (total, sum) = match weights {
            Some(w) => (csum(w.iter().copied()), col.weighted(|i| w[i])),
            None => (n as f64, col.weighted(|_| 1.0)),
        };
        let mean = sum / total;
        let mut v: Vec<f64> = col.values(n).iter().map(|x| x - mean).collect();
        if let Some(w) = weights {
            v.iter_mut().zip(w).for_each(|(v, w)| *v *= w.sqrt());
        }
        let centered = csum(v.iter().map(|x| x * x));
        let raw = centered + total * mean * mean;
        for qv in &basis {
            let d = csum(v.iter().zip(qv).map(|(a, b)| a * b));
            for (a, b) in v.iter_mut().zip(qv) {
                *a -= d * b;
            }
        }
        let left = csum(v.iter().map(|x| x * x));
        if drops(left, raw, centered) {
            dropped.push(c);
        } else {
            basis.push(v.iter().map(|x| x / left.sqrt()).collect());
            kept.push(c);
        }
    }
    (kept, dropped)
}

/// What [`ordered_collinearity_sweep`] finds, from the cross products of the columns: with many
/// dummies they take a small part of its time. `None` with few dummies, and where a sum of squares
/// is so close to a limit that the rounding of either way could decide.
fn sweep_by_products(
    candidates: &[usize],
    cols: &[Column],
    n: usize,
    weights: Option<&[f64]>,
    drops: impl Fn(f64, f64, f64) -> bool,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let k = candidates.len();
    let few = |c: &usize| matches!(cols[*c], Column::Few(_));
    if candidates.iter().filter(|c| few(c)).count() < 8 {
        return None;
    }
    let w = |i: usize| weights.map_or(1.0, |w| w[i]);
    let total = csum((0..n).map(w));
    let means: Vec<f64> = (candidates.iter())
        .map(|&c| cols[c].weighted(w) / total)
        .collect();
    let columns: Vec<Column> = (candidates.iter().zip(&means))
        .map(|(&c, mean)| match &cols[c] {
            Column::All(x) => Column::All(x.iter().map(|x| x - mean).collect()),
            few => few.clone(),
        })
        .collect();
    let mut products = vec![Sum::default(); k * k];
    Rows::new(n, &columns).each(&columns, 0..n, |i, row| {
        for (at, &(a, xa)) in row.iter().enumerate() {
            for &(b, xb) in &row[..=at] {
                products[a * k + b].add(w(i) * xa * xb);
            }
        }
    });
    // Products of the deviations from the means.
    let product = |a: usize, b: usize| {
        let sum = products[a * k + b].total();
        if few(&candidates[a]) && few(&candidates[b]) {
            sum - total * means[a] * means[b]
        } else {
            sum
        }
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let (mut kept, mut dropped) = (Vec::new(), Vec::new());
    // Cholesky factor of the products of the columns kept, by rows, and their norms.
    let mut factor: Vec<Vec<f64>> = Vec::new();
    let mut norms: Vec<f64> = Vec::new();
    for j in 0..k {
        let mut row = Vec::with_capacity(kept.len() + 1);
        for (known, &i) in factor.iter().zip(&kept) {
            let left = product(j, i) - dot(&row, known);
            row.push(left / known[row.len()]);
        }
        let centered = product(j, j);
        let raw = centered + total * means[j] * means[j];
        let left = centered - dot(&row, &row);
        // Rounding moves each column by a tiny share of its norm, and what is left of this one by
        // as much times the coefficients of its regression on those kept.
        let mut b = row.clone();
        let mut reach = raw.sqrt();
        for (at, known) in factor.iter().enumerate().rev() {
            b[at] /= known[at];
            reach += b[at].abs() * norms[at];
            let of_this = b[at];
            for (b, l) in b.iter_mut().zip(&known[..at]) {
                *b -= l * of_this;
            }
        }
        let rounding = 16.0 * (k + 16) as f64 * f64::EPSILON * reach;
        let doubt = rounding * reach;
        if !(left + doubt).is_finite() {
            return None;
        }
        if !drops(left - doubt, raw, centered) {
            row.push(left.sqrt());
            factor.push(row);
            norms.push(raw.sqrt());
            kept.push(j);
            continue;
        }
        if !drops(left + doubt, raw, centered) {
            // Nothing is left but rounding, or the column is close to the limit: the residuals of
            // that regression bound what is left more sharply.
            let mut rest = vec![0.0; n];
            let mut constant = 0.0;
            for (&i, b) in kept.iter().zip(&b).chain([(&j, &-1.0)]) {
                columns[i].times(*b, &mut rest, |rest, x| *rest += x);
                if few(&candidates[i]) {
                    constant += b * means[i];
                }
            }
            let squares = rest
                .iter()
                .enumerate()
                .map(|(i, rest)| w(i) * (rest - constant).powi(2));
            let most = csum(squares).sqrt() + rounding;
            if !drops(most * most, raw, centered) {
                return None;
            }
        }
        dropped.push(j);
    }
    let named = |found: Vec<usize>| found.into_iter().map(|j| candidates[j]).collect();
    Some((named(kept), named(dropped)))
}

/// `scale * bread * meat * bread` of row-major symmetric `p x p` matrices, from left to right.
fn sandwich(scale: f64, bread: &[f64], meat: &[f64], p: usize) -> Vec<f64> {
    let product = |a: &[f64], b: &[f64]| -> Vec<f64> {
        (0..p * p)
            .map(|at| (0..p).map(|m| a[at / p * p + m] * b[m * p + at % p]).sum())
            .collect()
    };
    let scaled: Vec<f64> = bread.iter().map(|v| scale * v).collect();
    product(&product(&scaled, meat), bread)
}

/// Black-box Stata 19.5: `regress` without factor-variable notation keeps the regressor with the
/// largest sum of squares left first, and leaves out those below `limit`. `correlation` has the
/// lower triangle, `scale` the roots of the sums of squares.
fn left_out_by_size(correlation: &[Vec<f64>], scale: &[f64], limit: f64) -> Vec<bool> {
    let k = scale.len();
    let mut left = correlation.to_vec();
    let mut out = vec![true; k];
    let size = |left: &[Vec<f64>], j: usize| left[j][j] * scale[j] * scale[j];
    while let Some(j) = (0..k)
        .filter(|&j| out[j] && left[j][j] > limit)
        .max_by(|&a, &b| size(&left, a).total_cmp(&size(&left, b)).then(b.cmp(&a)))
    {
        out[j] = false;
        let pivot: Vec<f64> = (0..k).map(|i| left[i.max(j)][i.min(j)]).collect();
        for (a, row) in left.iter_mut().enumerate() {
            for (b, left) in row.iter_mut().enumerate() {
                *left -= pivot[a] * pivot[b] / pivot[j];
            }
        }
    }
    out
}

/// `(X'WX)^-1` by way of the products about the means, so that powers of a variable far from zero
/// lose no pivot. The constant is the last column.
fn inverse_about_means(gram: &[f64], p: usize) -> Vec<f64> {
    let k = p - 1;
    let total = gram[p * p - 1];
    let mean = |j: usize| gram[j * p + k] / total;
    let products: Vec<f64> = (0..k * k)
        .map(|at| gram[at / k * p + at % k] - total * mean(at / k) * mean(at % k))
        .collect();
    let slopes = sym_invsym_pivoted(&products, k).0;
    let cross: Vec<f64> = (0..k)
        .map(|a| -(0..k).map(|b| slopes[a * k + b] * mean(b)).sum::<f64>())
        .collect();
    (0..p * p)
        .map(|at| match (at / p, at % p) {
            (a, b) if a < k && b < k => slopes[a * k + b],
            (a, b) if a.min(b) < k => cross[a.min(b)],
            _ => 1.0 / total - (0..k).map(|j| cross[j] * mean(j)).sum::<f64>(),
        })
        .collect()
}

/// What the variance of the old `qreg` takes from the linear program.
struct Vertex<'a> {
    /// The residuals of the simplex, with their rounding.
    residuals: &'a [f64],
    /// `X b`.
    fitted: &'a [f64],
    /// Number of coefficients.
    p: usize,
}

/// Density of the residuals at zero and variance of `qreg` up to `version 12` (black-box Stata
/// 19.5). `N` is the sum of the weights, `total`; `lp` has the regressors with a coefficient. For
/// the density, the rounding of the simplex decides which residuals count as exactly zero.
///
/// - The density is Siddiqui's difference quotient over the ranks `N q - sqrt(N) + 1` to
///   `N q + sqrt(N)`, cut to `1..N`: the width of that window less the number of slopes, over `N`
///   times the difference of the sorted residuals around it. The lower end moves down to the next
///   residual below zero and the upper end up to the next one above zero, if there is one. Without
///   width or without a difference the density and the variance are 0.
/// - The variance is Koenker and Bassett's `(X'WX)^-1 (X'MX) (X'WX)^-1 / density^2`, where `M` has
///   `q^2` above the fit, `(1 - q)^2` below it and 0 on it (up to `1e-9` times the mean distance
///   from it), times the weight (`fweight`) or its square (`aweight`). In factor-variable notation
///   the inverse is the one of `regress`. (Where every observation of the base category is on the
///   fit, the variance of the constant is nothing but rounding, and so is whether it counts in
///   Stata's `e(rank)`, which is not reproduced.)
fn old_vce(
    lp: &Lp,
    weights: &[f64],
    vertex: &Vertex<'_>,
    fweight: bool,
    q: f64,
    total: f64,
) -> (f64, Vec<f64>) {
    let p = lp.p;
    let distances = lp.y.iter().zip(vertex.fitted).map(|(y, f)| (y - f).abs());
    let on_fit = 1e-9 * csum(distances) / lp.n as f64;
    let mut ranked: Vec<(f64, f64)> = vertex.residuals.iter().copied().zip(lp.w.clone()).collect();
    let meat_weights: Vec<f64> = (weights.iter().zip(&lp.y).zip(vertex.fitted))
        .map(|((w, y), fitted)| {
            let r = y - fitted;
            let side = if r.abs() <= on_fit {
                0.0
            } else if r > 0.0 {
                q
            } else {
                1.0 - q
            };
            side * side * if fweight { *w } else { w * w }
        })
        .collect();
    let order: Vec<usize> = (0..lp.n).collect();
    let gram = lp.cross_products(weights, &order);
    let meat = lp.cross_products(&meat_weights, &order);
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Ranks count from the quantile on: rounding decides where an edge of the window is a rank
    // (sums of decimal analytic weights that meet an edge can still fall on its other side).
    let (half, quantile) = (total.sqrt(), total * q);
    let (mut low, mut high) = (None, None);
    let mut rank = 0.0;
    for (at, (_, wi)) in ranked.iter().enumerate() {
        rank += wi;
        if rank - quantile > -half {
            low.get_or_insert(at);
        }
        if rank - quantile >= half {
            high.get_or_insert(at);
        }
    }
    let last = ranked.len() - 1;
    let (mut low, mut high) = (low.unwrap_or(last), high.unwrap_or(last));
    while low > 0 && ranked[low].0 >= 0.0 {
        low -= 1;
    }
    while high < last && ranked[high].0 <= 0.0 {
        high += 1;
    }
    let gap = ranked[high].0 - ranked[low].0;
    let (from, to) = (
        (1.0 - quantile).max(1.0 - half),
        (total - quantile).min(half),
    );
    let width = to - from - (vertex.p - 1) as f64;
    let density = width / (total * gap);
    if !density.is_normal() {
        return (0.0, vec![0.0; p * p]);
    }
    let bread = if lp.plain {
        sym_invsym_pivoted(&gram, p).0
    } else {
        inverse_about_means(&gram, p)
    };
    let mut v = sandwich(1.0, &bread, &meat, p);
    v.iter_mut().for_each(|v| *v /= density * density);
    (density, v)
}

/// Quantile of the standard normal distribution by Wichura's algorithm AS 241 (Applied Statistics
/// 37, 1988), which has the bits of Stata's `invnormal()`. (`fixreg_core`'s version, used in the far
/// tails, has a constant that is one unit off in the last place.)
fn inverse_normal(p: f64) -> f64 {
    let ratio = |factor: f64, r: f64, above: [f64; 8], below: [f64; 8]| {
        let polynomial = |c: [f64; 8]| c.into_iter().fold(0.0, |v, c| v * r + c);
        factor * polynomial(above) / polynomial(below)
    };
    let from_median = p - 0.5;
    if from_median.abs() <= 0.425 {
        return ratio(
            from_median,
            0.180_625 - from_median * from_median,
            [
                2.509_080_928_730_122_7e3,
                3.343_057_558_358_813e4,
                6.726_577_092_700_87e4,
                4.592_195_393_154_987e4,
                1.373_169_376_550_946e4,
                1.971_590_950_306_551_3e3,
                1.331_416_678_917_843_8e2,
                3.387_132_872_796_366_5,
            ],
            [
                5.226_495_278_852_854e3,
                2.872_908_573_572_194_3e4,
                3.930_789_580_009_271e4,
                2.121_379_430_158_659_7e4,
                5.394_196_021_424_751e3,
                6.871_870_074_920_579e2,
                4.231_333_070_160_091e1,
                1.0,
            ],
        );
    }
    let r = (-p.min(1.0 - p).ln()).sqrt();
    if r > 5.0 {
        return fixreg_core::fit::dist::qnorm(p);
    }
    ratio(
        1.0,
        r - 1.6,
        [
            7.745_450_142_783_414e-4,
            2.272_384_498_926_918_4e-2,
            2.417_807_251_774_506e-1,
            1.270_458_252_452_368_4,
            3.647_848_324_763_204_5,
            5.769_497_221_460_691,
            4.630_337_846_156_546,
            1.423_437_110_749_683_5,
        ],
        [
            1.050_750_071_644_416_9e-9,
            5.475_938_084_995_345e-4,
            1.519_866_656_361_645_7e-2,
            1.481_039_764_274_800_8e-1,
            6.897_673_349_851e-1,
            1.676_384_830_183_803_8,
            2.053_191_626_637_759,
            1.0,
        ],
    )
    .copysign(from_median)
}

/// Hall–Sheather bandwidth at quantile `q` for `n` observations, with `alpha = 1 - level/100`
/// (black-box Stata 19.5: `level(90)` changes the bandwidth and so the standard errors). It has the
/// bits of Stata's `e(bwidth)`: where outcomes are tied, they decide which coefficients the
/// singular Hessian of `vce(robust)` keeps.
fn hall_sheather(n: f64, q: f64, level: f64) -> f64 {
    // Stata's `x^y` and `normalden(0)`.
    let power = |x: f64, y: f64| (y * x.ln()).exp();
    let peak = 0.398_942_280_401_432_65;
    let z = inverse_normal(1.0 - through_macro(1.0 - level / 100.0) / 2.0);
    let x0 = inverse_normal(q);
    let phi = peak * (-0.5 * x0 * x0).exp();
    let shape = 1.5 * (phi * phi / (2.0 * (x0 * x0) + 1.0));
    power(n, -1.0 / 3.0) * power(z, 2.0 / 3.0) * power(shape, 1.0 / 3.0)
}

/// Which quantile regression runs.
#[derive(Clone, Copy, PartialEq)]
enum Caller {
    /// `qreg`.
    User,
    /// `_qreg`.
    Programmer,
    /// The fit of `bsqreg` to the sample: a `qreg` of `version 12` that knows which regressors are
    /// omitted.
    Bsqreg,
}

/// Execute `qreg depvar [indepvars] [if] [in] [, quantile(#) wlsiter(#) vce(iid) level(#)
/// nolog]`.
pub fn exec_qreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            exec_qreg_inner(session, rest, Caller::User)
        })
    })
}

/// Execute the programmer's command `_qreg depvar [indepvars] [if] [in] [, quantile(#)
/// level(#) nolog]` (see the module docs for its `e()` / `r()` contract).
pub fn exec_underscore_qreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            // Black-box Stata 19.5: whatever is wrong, `r()` is empty afterwards.
            exec_qreg_inner(session, rest, Caller::Programmer)
                .inspect_err(|_| session.r_returns_mut().clear())
        })
    })
}

/// A `1 x k` matrix.
fn row_matrix(row: &str, stripes: &[(String, String)], v: &[f64]) -> crate::session::StataMatrix {
    use crate::session::{MatrixCell, StataMatrix};
    let rows = vec![(String::new(), row.to_string())];
    let cell = |v: &f64| {
        if v.is_finite() {
            MatrixCell::Finite(v + 0.0)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        }
    };
    let cells = v.iter().map(cell).collect();
    StataMatrix::new(1, v.len(), rows, stripes.to_vec(), cells)
}

/// The regressors, also those that the design leaves at zero because they are omitted.
fn regressor_values(
    session: &StataSession,
    sample: &SampleIndexMap,
    design: &ExpandedDesignMatrix,
    columns: &[Column],
) -> Result<Vec<Vec<f64>>, SessionError> {
    let values = |var: &str| extract_numeric_vec(session.dataset(), var, sample.kept_rows());
    let mut columns: Vec<Vec<f64>> = (columns[..columns.len() - 1].iter())
        .map(|x| x.values(design.n_rows).into_owned())
        .collect();
    for (column, spec) in columns.iter_mut().zip(&design.spec.columns) {
        if column.iter().any(|v| *v != 0.0) {
            continue;
        }
        column.fill(1.0);
        for part in &spec.components {
            let factor = match part {
                FittedComponent::Continuous { var, .. } => values(var)?,
                FittedComponent::FactorLevel { var, level, .. } => {
                    let is_level = |v: f64| f64::from(u8::from(v == *level as f64));
                    values(var)?.into_iter().map(is_level).collect()
                }
                FittedComponent::Constant => continue,
            };
            column.iter_mut().zip(factor).for_each(|(v, f)| *v *= f);
        }
    }
    Ok(columns)
}

/// `e(beta)` of `qreg` up to `version 12`: the coefficients times the standard deviations of their
/// regressors over that of the fitted values, all missing where that is zero. So is that of a
/// regressor without variation (an empty cell of an interaction).
fn standardized(regressors: &[Vec<f64>], w: &[f64], b: &[f64], fitted: &[f64]) -> Vec<f64> {
    let total = csum(w.iter().copied());
    let deviation = |x: &[f64]| {
        // From the first value on, so that the mean of a constant is exact.
        let mean = x[0] + csum(x.iter().zip(w).map(|(v, w)| w * (v - x[0]))) / total;
        csum(x.iter().zip(w).map(|(v, w)| w * (v - mean).powi(2))).sqrt()
    };
    let of_fit = deviation(fitted);
    regressors
        .iter()
        .zip(b)
        .map(|(x, b)| match deviation(x) {
            0.0 => f64::NAN,
            of_x => b * of_x / of_fit,
        })
        .collect()
}

/// Replace the estimation results by `e(b)` and `e(sample)` alone.
fn post_b_only(
    session: &mut StataSession,
    stripes: Vec<(String, String)>,
    b_full: &[f64],
    esample: Vec<bool>,
) -> Result<(), SessionError> {
    let b = row_matrix("y1", &stripes, b_full);
    session.clear_estimation();
    let e = session.e_returns_mut();
    e.clear();
    e.set_matrix("b", b);
    session.set_active_estimation(None);
    session.set_e_sample(Some(esample))
}

fn scalar_or_missing(v: f64) -> StataScalar {
    if v.is_finite() {
        StataScalar::from_f64(v)
    } else {
        StataScalar::Missing(StataMissing::Dot)
    }
}

/// Post the `_qreg` results: `e(b)` / `e(sample)` only, plus the `r()` block.
fn post_underscore_qreg(
    session: &mut StataSession,
    stripes: Vec<(String, String)>,
    b_full: &[f64],
    esample: Vec<bool>,
    scalars: &[(&str, f64)],
    basis: String,
) -> Result<(), SessionError> {
    post_b_only(session, stripes, b_full, esample)?;
    let r = session.r_returns_mut();
    r.clear();
    for (name, v) in scalars {
        r.set_scalar(*name, scalar_or_missing(*v));
    }
    r.set_macro("basis", basis);
    Ok(())
}

/// Whether the model has a factor, `#` or `o.` term.
fn has_factor_terms(design: &ExpandedDesignMatrix) -> bool {
    use FittedComponent::{Continuous, FactorLevel};
    let notation = |p: &FittedComponent| match p {
        Continuous { omitted_tag, .. } => *omitted_tag,
        part => matches!(part, FactorLevel { .. }),
    };
    let term = |c: &[FittedComponent]| c.len() > 1 || c.iter().any(notation);
    // A regressor listed twice has the tag of an omitted one, too.
    let mut columns = design.spec.columns.iter().filter(|c| !c.is_duplicate);
    columns.any(|c| term(&c.components))
}

/// Remove the collinear regressors. Black-box Stata 19.5: up to `version 12`, `qreg` without factor
/// or `#` terms leaves them out of `e(b)`. It keeps the regressor with the largest sum of squares
/// left first, whatever the order of the variable list. Between equal ones (`x` and `z` next to a
/// larger `x + z`) Stata's own rounding decides, which is not reproduced here.
fn drop_dependent_columns(design: &mut ExpandedDesignMatrix, weights: Option<&[f64]>) {
    let k = design.full_columns.len() - 1;
    let w = |i: usize| weights.map_or(1.0, |w| w[i]);
    let total = csum((0..design.n_rows).map(w));
    let regressors = &design.full_columns[..k];
    let deviations: Vec<Vec<f64>> = regressors
        .iter()
        .map(|x| {
            let mean = csum(x.iter().enumerate().map(|(i, v)| w(i) * v)) / total;
            x.iter().map(|v| v - mean).collect()
        })
        .collect();
    let product =
        |a: &[f64], b: &[f64]| csum(a.iter().zip(b).enumerate().map(|(i, (a, b))| w(i) * a * b));
    let raw: Vec<f64> = regressors.iter().map(|x| product(x, x)).collect();
    // Products of what the regressors have left given those kept so far.
    let mut left: Vec<f64> = (0..k * k)
        .map(|at| product(&deviations[at / k], &deviations[at % k]))
        .collect();
    let mut kept = vec![false; k];
    while let Some(j) = (0..k)
        .filter(|&j| !kept[j] && !collinear(left[j * k + j], raw[j], raw[j]))
        .max_by(|&a, &b| (left[a * k + a].total_cmp(&left[b * k + b])).then(b.cmp(&a)))
    {
        kept[j] = true;
        let pivot = left[j * k..(j + 1) * k].to_vec();
        for (at, left) in left.iter_mut().enumerate() {
            *left -= pivot[at / k] * pivot[at % k] / pivot[j];
        }
    }
    kept.push(true);
    let mut keep = kept.iter();
    design.spec.columns.retain(|_| keep.next() == Some(&true));
    let mut keep = kept.iter();
    design.full_columns.retain(|_| keep.next() == Some(&true));
}

/// Estimation sample, design and outcome of one quantile regression.
struct QregDesign {
    depvar: String,
    sample: SampleIndexMap,
    expanded: ExpandedDesignMatrix,
    /// The columns of the design, which `expanded` has no longer.
    columns: Vec<Column>,
    y: Vec<f64>,
    /// The weights, analytic ones scaled to sum to N.
    scaled: Vec<f64>,
    /// Position of `_cons` in the full design.
    cons_idx: usize,
    /// Regressors in the linear program, as columns of the full design.
    lp_cols: Vec<usize>,
    /// Those of them that have a coefficient.
    slope_cols: Vec<usize>,
    /// The regressors are typed in factor-variable notation.
    has_terms: bool,
    /// They are not, and none is omitted or listed twice.
    plain: bool,
}

fn column_kinds(design: &ExpandedDesignMatrix, cols: &[usize]) -> Vec<ColumnKind> {
    let levels = |p: &FittedComponent| matches!(p, FittedComponent::FactorLevel { .. });
    cols.iter()
        .map(|&c| {
            let parts = &design.spec.columns[c].components;
            if parts.iter().all(levels) {
                ColumnKind::Factor
            } else if parts.iter().any(levels) {
                ColumnKind::Mixed
            } else {
                ColumnKind::Continuous
            }
        })
        .collect()
}

/// Black-box Stata 19.5: what is wrong with the variables, `if` or `in` is reported before
/// anything about weights and options; what the values of the weights and the estimation sample
/// give rise to comes last (also what is not implemented here), and then `r()` is empty.
fn precedes_options(e: &SessionError) -> bool {
    !matches!(e.rc(), 199 | 401 | 402 | 452 | 2000)
}

/// Error of a sample of `n` observations, which are all that is in `r()` then.
fn too_few(session: &mut StataSession, n: usize) -> SessionError {
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(n as f64));
    if n == 0 {
        SessionError::runtime(2000, "no observations")
    } else {
        SessionError::runtime(2001, "insufficient observations")
    }
}

/// Parse `depvar [indepvars] [if] [in]`, build the estimation sample and omit collinear terms.
/// `refits`: the coefficients come from a `regress` of the fitted values.
fn load_design(
    session: &mut StataSession,
    body: &str,
    weight: Option<&WeightSpec>,
    old: bool,
    refits: bool,
) -> Result<QregDesign, SessionError> {
    let (varlist_raw, if_expr, in_range) = extract_if_in(body)?;
    if varlist_raw.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (depvar, indep_raw) = split_first_var_token(varlist_raw.trim())?;
    let depvar =
        crate::estimation::factor::strip_depvar_continuous_ops(session.dataset(), &depvar)?;
    let indep_expanded =
        crate::estimation::factor::expand_plain_wildcards(session.dataset(), indep_raw)?;
    let parsed_rhs = parse_factor_varlist(&indep_expanded)?;
    let mut ts_terms = vec![depvar.clone()];
    ts_terms.extend(parsed_rhs.referenced_variables());
    // Black-box Stata 19.5: qreg rejects time-series operators with r(101).
    if ts_terms.iter().any(|t| is_ts_column_name(t)) {
        return Err(SessionError::runtime(
            101,
            "time-series operators not allowed",
        ));
    }
    materialize_ts_columns(session, &ts_terms)?;

    let mut required_numeric_vars = vec![depvar.clone()];
    required_numeric_vars.extend(parsed_rhs.referenced_variables());
    let unknown = |name: &&String| session.dataset().variable_index(name).is_none();
    if let Some(name) = required_numeric_vars.iter().find(unknown) {
        return Err(SessionError::runtime(
            111,
            format!("variable {name} not found"),
        ));
    }
    let sample = build_estimation_sample(
        session,
        &SampleRoleSpec {
            if_expr,
            in_range,
            required_numeric_vars,
            required_any_type_vars: Vec::new(),
            weight: weight.cloned(),
        },
    )?;
    let n = sample.n_kept();
    if n == 0 {
        // Black-box Stata 19.5: an empty sample keeps the previous estimates.
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let mut expanded = expand_design_matrix(session.dataset(), &sample, &parsed_rhs, "", true)?;
    let y = extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?;
    // `regress` scales analytic weights to sum to N.
    let scaled = sample.weights().map(|w| {
        if sample.weight_kind() == Some(WeightKind::Analytic) {
            let mean = csum(w.iter().copied()) / n as f64;
            w.iter().map(|w| w / mean).collect()
        } else {
            w.to_vec()
        }
    });
    let has_terms = has_factor_terms(&expanded);
    let drops = old && !has_terms;
    if drops {
        drop_dependent_columns(&mut expanded, scaled.as_deref());
    }
    let cons_idx = expanded.spec.n_cols() - 1;

    // The zeros of a column count next to a product that is not finite. The weights come squared
    // and divided by a density.
    let huge = |w: &[f64]| w.iter().any(|w| !(w * w * 1e9).is_finite());
    let all = sample.weights().is_some_and(huge) || scaled.as_deref().is_some_and(huge);
    let column = if all { Column::All } else { Column::new };
    let columns = std::mem::take(&mut expanded.full_columns);
    let columns: Vec<Column> = columns.into_iter().map(column).collect();

    let mut candidates: Vec<usize> = expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&c| c != cons_idx)
        .collect();
    let class = |&c: &usize| screen_class(&expanded.spec.columns[c]);
    candidates.sort_by_key(class);
    let sweep = |cols: &[usize], drops: fn(f64, f64, f64) -> bool| {
        ordered_collinearity_sweep(cols, &columns, n, scaled.as_deref(), drops)
    };
    let (mut lp_cols, mut omitted) = if drops {
        (candidates, Vec::new())
    } else {
        sweep(&candidates, collinear)
    };
    // Black-box Stata 19.5: a regressor listed twice counts as an omitted one.
    let listed_twice = expanded.spec.columns.iter().any(|c| c.is_duplicate);
    let plain = !has_terms && !listed_twice && omitted.is_empty();
    let (mut slope_cols, in_regress) = if refits && !plain {
        sweep(&lp_cols, collinear_in_regress)
    } else {
        (lp_cols.clone(), Vec::new())
    };
    lp_cols.sort_unstable();
    slope_cols.sort_unstable();
    omitted.extend(in_regress);
    for c in omitted {
        expanded.spec.mark_collinear_omitted(c);
    }
    Ok(QregDesign {
        depvar,
        sample,
        expanded,
        columns,
        y,
        scaled: scaled.unwrap_or_else(|| vec![1.0; n]),
        cons_idx,
        lp_cols,
        slope_cols,
        has_terms,
        plain,
    })
}

#[allow(clippy::too_many_lines)]
fn exec_qreg_inner(
    session: &mut StataSession,
    rest: &str,
    caller: Caller,
) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let programmer = caller == Caller::Programmer;
    let drops = caller == Caller::User && session.version_num() <= 12.0;
    let old = drops || caller == Caller::Bsqreg;
    if !programmer && main_raw.trim().is_empty() {
        return replay_table(session, "qreg", opts_raw);
    }
    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    let weight_kind = weight.as_ref().map(|w| w.kind);
    let design = match load_design(session, &body, weight.as_ref(), drops, old) {
        Err(e) if precedes_options(&e) => return Err(e),
        design => design,
    };
    match weight_kind {
        Some(WeightKind::Probability) if programmer => {
            return Err(SessionError::runtime(101, "pweight not allowed"));
        }
        Some(WeightKind::Analytic) if !programmer && !old => {
            return Err(SessionError::runtime(101, "aweight not allowed"));
        }
        Some(kind @ (WeightKind::Probability | WeightKind::Importance)) if old => {
            let name = if kind == WeightKind::Probability {
                "pweight"
            } else {
                "iweight"
            };
            return Err(SessionError::runtime(101, format!("{name} not allowed")));
        }
        _ => {}
    }
    // `_qreg` looks at its sample before its options, and an error in them drops the previous
    // estimates.
    if programmer {
        check_level_of_underscore_qreg(opts_raw)?;
        match &design {
            Err(e) if matches!(e.rc(), 401 | 452 | 2000) => return Err(e.clone()),
            Ok(design) if design.y.len() < 2 => return Err(too_few(session, 1)),
            _ => {}
        }
    }
    let opts = parse_qreg_options(opts_raw, programmer).inspect_err(|e| {
        if programmer && e.rc() != 199 {
            session.clear_estimation();
        }
    })?;
    opts.table.check_levels(session, 2)?;
    if old && opts.vce.is_some() {
        return Err(SessionError::option_not_allowed("vce"));
    }
    session.r_returns_mut().clear();
    let robust = parse_vce(opts.vce.as_deref().unwrap_or(""))?;
    if weight_kind == Some(WeightKind::Probability) && robust == Some(false) {
        return Err(SessionError::runtime(
            404,
            "vce(iid) not allowed with pweights",
        ));
    }
    let QregDesign {
        depvar,
        sample,
        expanded,
        columns,
        y,
        scaled,
        cons_idx,
        lp_cols,
        slope_cols,
        has_terms,
        plain,
    } = design.map_err(|e| match e.rc() {
        2000 => too_few(session, 0),
        _ => e,
    })?;
    let n = sample.n_kept();
    let weights: Vec<f64> = sample
        .weights()
        .map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    let sum_w = csum(weights.iter().copied());
    let is_fweight = sample.weight_kind() == Some(WeightKind::Frequency);
    let is_pweight = sample.weight_kind() == Some(WeightKind::Probability);
    let is_iweight = sample.weight_kind() == Some(WeightKind::Importance);
    let use_robust = robust.unwrap_or(is_pweight);
    let n_eff = if is_fweight { sum_w } else { n as f64 };
    let has_terms = has_terms || (old && !plain);

    let k = slope_cols.len();
    let p = k + 1;
    if n < 3 && !programmer {
        return Err(too_few(session, n));
    }
    if opts.log_conflict {
        return Err(SessionError::option_not_allowed("nolog"));
    }
    session.clear_estimation();
    let program = |cols: &[usize]| {
        let regressors = cols.iter().map(|&c| columns[c].clone()).collect();
        let kinds = column_kinds(&expanded, cols);
        // Black-box Stata 19.5: analytic weights are not scaled in factor-variable notation.
        let w = if has_terms { &weights } else { &scaled }.clone();
        Lp::new(regressors, kinds, plain, y.clone(), w)
    };
    let mut lp = program(&lp_cols);
    let q = opts.quantile;
    if programmer {
        let cancel = session.cancel_token().clone();
        // `_qreg` starts from the data order.
        let fit = lp.simplex(q, &(0..n).collect::<Vec<_>>(), &cancel)?;
        let sum_adev = lp.objective(&fit.b, q);
        let (q_v, sum_rdev) = lp.order_statistic(q, lp.w.iter().sum(), weight_kind.is_none());
        let uqreg_n = if is_iweight { sum_w.round() } else { n_eff };
        let mut kept_full: Vec<usize> = slope_cols.clone();
        kept_full.push(cons_idx);
        let mut b_full = vec![0.0; expanded.spec.n_cols()];
        for (a, &fa) in kept_full.iter().enumerate() {
            b_full[fa] = fit.b[a];
        }
        let basis_obs: Vec<String> = fit
            .basis
            .iter()
            .map(|&i| (sample.kept_rows()[i] + 1).to_string())
            .collect();
        return post_underscore_qreg(
            session,
            expanded.spec.stripes(),
            &b_full,
            sample.kept_mask(),
            &[
                ("N", uqreg_n),
                ("sum_w", sum_w),
                ("df_m", k as f64),
                ("sum_adev", sum_adev),
                ("q", q),
                ("q_v", q_v),
                ("sum_rdev", sum_rdev),
                ("convcode", f64::from(u8::from(fit.converged))),
                ("tolerance", REPORTED_TOLERANCE),
            ],
            basis_obs.join(" "),
        );
    }
    let h = hall_sheather(n_eff, q, opts.table.level(session));
    let cancel = session.cancel_token().clone();
    // The full stripe layout: slopes in stripe order, then `_cons`.
    let mut kept_full: Vec<usize> = slope_cols.clone();
    kept_full.push(cons_idx);
    let k_total = expanded.spec.n_cols();
    let embed = |b: &[f64]| -> Vec<f64> {
        let mut full = vec![0.0; k_total];
        for (&at, &v) in kept_full.iter().zip(b) {
            full[at] = v;
        }
        full
    };
    // All fits start from the same order of the observations. Black-box Stata 19.5: the
    // neighbouring ones of the sparsity estimate come first, and `r(498)` leaves only the
    // coefficients of the last fit behind.
    let start = lp.start_order(&scaled, q, opts.wlsiter, &cancel)?;
    let fits_quantiles = q - h > 0.0 && q + h < 1.0;
    let mut neighbours = Vec::new();
    let mut failed = |b: &[f64], message: &str| -> SessionError {
        let posted = post_b_only(
            session,
            expanded.spec.stripes(),
            &embed(b),
            sample.kept_mask(),
        );
        posted.map_or_else(|e| e, |()| SessionError::runtime(498, message))
    };
    if !old && fits_quantiles {
        for q in [q - h, q + h] {
            let fit = lp.simplex(q, &start, &cancel)?;
            if !fit.converged {
                return Err(failed(&fit.b, "VCE computation failed"));
            }
            neighbours.push(fit.b);
        }
    }
    let mut fit = lp.simplex(q, &start, &cancel)?;
    let sum_adev = lp.objective(&fit.b, q);
    // Summed in the order of the simplex: where the weights tie with a quantile, rounding decides.
    let total: f64 = start.iter().map(|&i| lp.w[i]).sum();
    let fitted = lp.fitted(&fit.b);
    if old {
        // Like `bsqreg`, it keeps the least-squares coefficients of the fitted values.
        lp = program(&slope_cols);
        fit.b = lp.regress(&start, &lp.w, &fitted);
    }
    if !old && !fits_quantiles {
        return Err(failed(
            &fit.b,
            "bandwidth too large for the requested quantile",
        ));
    }
    // Black-box Stata 19.5: a fit that reproduces every observation exactly is `r(498)` at
    // every quantile, level and `wlsiter()` (`y = x`, a constant `y`, `y = 2*x + 3` on
    // `x = _n` at N = 20). Stata's own rounding sometimes leaves residuals of order 1e-15
    // there instead (e.g. that line at N = 30), which it then accepts with a rounding-level
    // sparsity; an exact fit is judged here in exact arithmetic, so those cases are `r(498)`
    // too.
    if !old && fit.exact {
        return Err(failed(
            &fit.b,
            "qreg: the fit reproduces every observation exactly",
        ));
    }
    // Sparsity, density, and variance of the coefficients in the fit.
    type Vce = (Option<f64>, f64, Vec<f64>);
    let vce = || -> Result<Vce, SessionError> {
        if old {
            let vertex = Vertex {
                residuals: &fit.residuals,
                fitted: &fitted,
                p: lp_cols.len() + 1,
            };
            let (density, mut v) = old_vce(&lp, &weights, &vertex, is_fweight, q, total);
            // Black-box Stata 19.5: what a density of zero does depends on notation and weights.
            if density == 0.0 && has_terms {
                return Err(SessionError::runtime(2000, "no observations"));
            } else if density == 0.0 && is_fweight {
                v.fill(f64::NAN);
            }
            return Ok((None, density, v));
        }
        let (lo, hi) = (&neighbours[0], &neighbours[1]);
        if use_robust {
            // Hendricks–Koenker (1992) fitted-quantile sandwich (black-box Stata 19.5):
            //   d_i = x_i' b(q + h) - x_i' b(q - h),  eps = f64::EPSILON.sqrt()
            //   f_i = 2h / d_i  if d_i > eps  else 0
            //   H   = sum_i w_i f_i x_i x_i'
            //   M   = sum_i m_i x_i x_i'  (m_i = w_i for unweighted/[fw], w_i^2 for [iw]/[pw])
            //   V   = q (1 - q) H^{-1} M H^{-1}.
            let eps = f64::EPSILON.sqrt();
            let density_weights: Vec<f64> = (weights.iter().zip(lp.fitted(hi)).zip(lp.fitted(lo)))
                .map(|((w, hi), lo)| {
                    let d = hi - lo;
                    w * if d > eps { (2.0 * h) / d } else { 0.0 }
                })
                .collect();
            let meat_weights: Vec<f64> = (weights.iter())
                .map(|w| if is_fweight { *w } else { w * w })
                .collect();
            let h_mat = lp.cross_products(&density_weights, &start);
            let meat = lp.cross_products(&meat_weights, &start);
            // Coefficients that only observations with `f_i = 0` identify get a zero variance.
            // Rounding decides between tied ones, hence the order of the sums.
            let bread = sym_invsym_pivoted(&h_mat, p).0;
            let v = sandwich(q * (1.0 - q), &bread, &meat, p);
            return Ok((None, f64::NAN, v));
        }
        // Black-box Stata 19.5:
        // - `xbar` is the weighted mean `sum(w_i x_i) / sum(w_i)`.
        // - Gram matrix is `X' diag(g_i) X` with `g_i = w_i` for unweighted/[fw] and
        //   `g_i = w_i^2` for `[iw]` (`(X_tilde' X_tilde)^{-1}`).
        let xbar: Vec<f64> = (0..p)
            .map(|j| lp.x[j].weighted(|i| weights[i]) / sum_w)
            .collect();
        let quantile_at_mean = |b: &[f64]| csum(xbar.iter().zip(b).map(|(x, b)| x * b));
        let diff = quantile_at_mean(hi) - quantile_at_mean(lo);
        // Stata 19.5 posts the sparsity as computed, including rounding-level values of either
        // sign (only an exact fit is an error); identical neighbouring fits give `0`, a zero
        // `e(V)` and a missing `e(f_r)`.
        let sparsity = diff / (2.0 * h);
        if !sparsity.is_finite() {
            return Err(SessionError::runtime(
                504,
                "sparsity estimate is not finite",
            ));
        }
        let gram_weights: Vec<f64> = (weights.iter())
            .map(|w| if is_iweight { w * w } else { *w })
            .collect();
        let gram = lp.cross_products(&gram_weights, &start);
        // Powers of a variable far from zero (`year`, `year^3`) can lose a pivot here.
        let mut v = sym_invsym_pivoted(&gram, p).0;
        let scale = q * (1.0 - q) * sparsity * sparsity;
        v.iter_mut().for_each(|v| *v *= scale);
        Ok((Some(sparsity), 1.0 / sparsity, v))
    };

    let (sparsity_opt, f_r, v_core) = vce()?;
    let rank = sym_invsym_pivoted(&v_core, p).1;
    let b_full = embed(&fit.b);
    let mut v_full = vec![0.0; k_total * k_total];
    for (a, &fa) in kept_full.iter().enumerate() {
        for (bb, &fb) in kept_full.iter().enumerate() {
            // `+ 0.0` turns the `-0.0` of a zero-sparsity (perfect) fit into `0`.
            v_full[fa * k_total + fb] = 0.5 * (v_core[a * p + bb] + v_core[bb * p + a]) + 0.0;
        }
    }

    let (q_v, sum_rdev) = lp.order_statistic(q, total, weight_kind.is_none());
    let r2_p = 1.0 - sum_adev / sum_rdev;

    let mut scalars = BTreeMap::new();
    let mut put = |key: &str, v: f64| {
        scalars.insert(key.to_string(), scalar_or_missing(v));
    };
    // Black-box Stata 19.5: up to version 12 only a model in factor-variable notation has it.
    if !old || has_terms {
        put("rank", rank as f64);
    }
    if !old {
        put("sparsity", sparsity_opt.unwrap_or(f64::NAN));
        put("bwidth", h);
    }
    put("df_m", k as f64);
    put(
        "df_r",
        n_eff - if old && !has_terms { p } else { rank } as f64,
    );
    put("f_r", f_r);
    put("N", n_eff);
    put("sum_w", sum_w);
    put("q_v", q_v);
    put("q", q);
    put("sum_rdev", sum_rdev);
    put("sum_adev", sum_adev);
    put("convcode", if fit.converged { 0.0 } else { 430.0 });
    put("tolerance", REPORTED_TOLERANCE);
    put("r2_p", r2_p);

    let basis_obs: Vec<String> = fit
        .basis
        .iter()
        .map(|&i| (sample.kept_rows()[i] + 1).to_string())
        .collect();
    let mut macros = BTreeMap::new();
    for (key, val) in [
        ("_r_z_abs__CL", "|t|"),
        ("_r_z__CL", "t"),
        ("cmd", "qreg"),
        ("predict", "qreg_p"),
        ("properties", "b V"),
        ("marginsnotok", "stdp stddp residuals"),
    ] {
        macros.insert(key.to_string(), val.to_string());
    }
    if !old {
        for (key, val) in [
            ("vce", if use_robust { "robust" } else { "iid" }),
            ("denmethod", "fitted"),
            ("bwmethod", "hsheather"),
        ] {
            macros.insert(key.to_string(), val.to_string());
        }
    }
    if use_robust {
        macros.insert("vcetype".to_string(), "Robust".to_string());
    }
    if old && has_terms {
        macros.insert("marginsprop".to_string(), "minus".to_string());
    }
    put_weight_macros(&mut macros, weight.as_ref());
    macros.insert("cmdline".to_string(), format!("qreg {}", rest.trim()));
    macros.insert("basis".to_string(), basis_obs.join(" "));
    macros.insert("depvar".to_string(), depvar.clone());

    let title = if (q - 0.5).abs() < f64::EPSILON {
        "Median regression".to_string()
    } else {
        "Quantile regression".to_string()
    };
    let stripes = expanded.spec.stripes();
    let mut extra_matrices = BTreeMap::new();
    if old && cons_idx > 0 {
        let regressors = regressor_values(session, &sample, &expanded, &columns)?;
        let beta = standardized(&regressors, &weights, &b_full, &fitted);
        extra_matrices.insert(
            "beta".to_string(),
            row_matrix("r1", &stripes[..cons_idx], &beta),
        );
    }
    let result = EstimationResult {
        cmd: "qreg".to_string(),
        depvar,
        title,
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: sample.kept_mask(),
        design: expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let level = opts.table.shown_level(session, true);
    result.publish_to_session_at_level(session, level.0)?;
    opts.table.finish(session, &result, level)?;
    // Black-box Stata 19.5: the results are posted (with `e(convcode) = 430`) before `r(430)`.
    if fit.converged {
        Ok(())
    } else {
        Err(not_converged())
    }
}

// =============================================================================================
// bsqreg
// =============================================================================================

/// Resamples drawn and fitted together (fewer when the sample is large).
const RESAMPLE_BATCH: usize = 256;
/// `bsqreg` gives up after this many unusable resamples in a row (Stata keeps drawing).
const MAX_REJECTED_RESAMPLES: usize = 100_000;

struct BsqregOptions {
    quantile: f64,
    reps: usize,
    /// As typed: a value below 1 is only rejected by the base fit.
    wlsiter: f64,
    table: TableOptions,
    /// First option that is not one of the coefficient table (`r(198)` on replay).
    fit_option: Option<String>,
}

fn parse_bsqreg_options(opts_raw: &str) -> Result<BsqregOptions, SessionError> {
    let mut out = BsqregOptions {
        quantile: 0.5,
        reps: 20,
        wlsiter: 1.0,
        table: TableOptions::default(),
        fit_option: None,
    };
    let mut seen: Vec<&'static str> = Vec::new();
    for opt in parse_options(opts_raw)? {
        // Option names are case-sensitive.
        let name = opt.raw_name.as_str();
        let is = |full: &str, min: usize| name.len() >= min && full.starts_with(name);
        let fit = [("quantile", 1), ("reps", 1), ("wlsiter", 3)]
            .into_iter()
            .find(|(full, min)| is(full, *min))
            .map(|(full, _)| full);
        if let Some(full) = fit {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .ok_or_else(|| option_invalid(full))?;
            if seen.contains(&full) {
                return Err(SessionError::option_not_allowed(name));
            }
            seen.push(full);
            out.fit_option.get_or_insert_with(|| full.to_string());
            match full {
                "quantile" => out.quantile = quantile_fraction(parse_quantile_number(arg)?)?,
                "wlsiter" => out.wlsiter = integer_argument(full, arg)?,
                _ => {
                    let reps = integer_argument(full, arg)?;
                    if reps < 2.0 {
                        return Err(SessionError::runtime(198, "reps() must be at least 2"));
                    }
                    out.reps = reps as usize;
                }
            }
            continue;
        }
        if !out.table.take(&opt)? {
            return Err(SessionError::option_not_allowed(name));
        }
        if out.table.seen.contains(&"dots") {
            out.fit_option.get_or_insert_with(|| name.to_string());
        }
    }
    Ok(out)
}

/// Fit over some rows of the sample: coefficients in the units of the data, constant last.
struct RowsFit {
    /// Coefficients of the vertex, as `qreg` posts them.
    b: Vec<f64>,
    /// The same coefficients as `bsqreg` takes them from the fitted values.
    refit: Vec<f64>,
    sum_adev: f64,
    converged: bool,
    residuals: Vec<f64>,
}

/// `all` has the regressors of the least-squares fits before and after the simplex; `lp` can have
/// fewer.
fn fit_rows(
    lp: &Lp,
    all: &Lp,
    q: f64,
    wlsiter: usize,
    cancel: &crate::session::CancelToken,
) -> Result<RowsFit, SessionError> {
    let order = all.start_order(&all.w, q, wlsiter, cancel)?;
    let fit = lp.simplex(q, &order, cancel)?;
    let sum_adev = lp.objective(&fit.b, q);
    let refit = all.regress(&order, &all.w, &lp.fitted(&fit.b));
    Ok(RowsFit {
        b: fit.b,
        refit,
        sum_adev,
        converged: fit.converged,
        residuals: fit.residuals,
    })
}

/// One `bsample` of `0..n`: the drawn rows in the order Stata lays the resample out. Every
/// resample uses `2 n` uniforms: the index of each draw and the sort key within an index. The
/// observation standing last in an index group enters as often as the group has draws; first
/// copies come first (in index order), further copies follow.
fn draw_resample(session: &StataSession, n: usize) -> Result<Vec<usize>, SessionError> {
    let uniforms = || {
        (0..n)
            .map(|_| Some(session.rng_uniform()).filter(|u| u.is_finite()))
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| SessionError::not_implemented(rustata_mata::stdlib::random::NO_DRAWS))
    };
    let index = uniforms()?;
    let key = uniforms()?;
    let mut order: Vec<(usize, f64, usize)> = (0..n)
        .map(|i| ((n as f64 * index[i]) as usize, key[i], i))
        .collect();
    order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut rows = Vec::with_capacity(n);
    let mut further = Vec::new();
    for group in order.chunk_by(|a, b| a.0 == b.0) {
        let unit = group[group.len() - 1].2;
        rows.push(unit);
        further.extend(std::iter::repeat_n(unit, group.len() - 1));
    }
    rows.extend(further);
    Ok(rows)
}

/// Coefficients of `reps` usable resamples (rules in the module docs): those at `named`, and no
/// others, have a coefficient, as in the fit to the sample.
fn bootstrap_coefficients(
    session: &StataSession,
    lp: &Lp,
    named: &[usize],
    q: f64,
    wlsiter: usize,
    reps: usize,
) -> Result<Vec<Vec<f64>>, SessionError> {
    let n = lp.n;
    let cancel = session.cancel_token().clone();
    let fit_one = |rows: &Vec<usize>| -> Result<Option<Vec<f64>>, SessionError> {
        cancel.check()?;
        let y: Vec<f64> = rows.iter().map(|&i| lp.y[i]).collect();
        let program = |x, kinds| Lp::new(x, kinds, lp.plain, y.clone(), vec![1.0; n]);
        let all = program(lp.regressors(rows), lp.kinds.clone());
        let candidates: Vec<usize> = (0..lp.p - 1).collect();
        let (kept, omitted) = ordered_collinearity_sweep(&candidates, &all.x, n, None, collinear);
        let fewer = (!omitted.is_empty()).then(|| {
            let columns = kept.iter().map(|&j| all.x[j].clone()).collect();
            program(columns, kept.iter().map(|&j| lp.kinds[j]).collect())
        });
        match fit_rows(fewer.as_ref().unwrap_or(&all), &all, q, wlsiter, &cancel) {
            Ok(fit) if fit.converged => {
                let mut coefficients = fit.refit.iter().enumerate();
                let as_named = coefficients.all(|(j, b)| (*b != 0.0) == named.contains(&j));
                Ok(as_named.then_some(fit.refit))
            }
            Ok(_) => Ok(None),
            Err(e) if e.is_interrupted() => Err(e),
            Err(_) => Ok(None),
        }
    };
    let max_batch = (4_000_000 / n).clamp(1, RESAMPLE_BATCH);
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(reps.min(100_000));
    let mut rejected = 0usize;
    while out.len() < reps {
        // Never more draws than replications still missing, so the generator stops where a
        // one-by-one loop would.
        let draws = (0..(reps - out.len()).min(max_batch))
            .map(|_| draw_resample(session, n))
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(target_arch = "wasm32"))]
        let parallel: Option<Vec<_>> = if draws.len() > 1 && n * draws.len() >= 20_000 {
            use rayon::prelude::*;
            crate::parallel::try_run_in_pool(session.processors(), || {
                draws.par_iter().map(fit_one).collect()
            })
        } else {
            None
        };
        #[cfg(target_arch = "wasm32")]
        let parallel: Option<Vec<_>> = None;
        for fit in parallel.unwrap_or_else(|| draws.iter().map(fit_one).collect()) {
            if let Some(b) = fit? {
                out.push(b);
                rejected = 0;
            } else {
                rejected += 1;
            }
        }
        if rejected > MAX_REJECTED_RESAMPLES {
            return Err(not_converged());
        }
    }
    Ok(out)
}

/// Execute `bsqreg depvar [indepvars] [if] [in] [, quantile(#) reps(#) level(#) wlsiter(#)
/// nodots display_options]`, or replay the last `bsqreg` results.
pub fn exec_bsqreg(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| exec_bsqreg_inner(session, rest))
    })
}

/// `qreg` / `bsqreg` without a varlist: show the results of that command again. Black-box Stata
/// 19.5: only display options are allowed, and the level is `c(level)`, not the one of the fit.
fn replay_table(session: &mut StataSession, cmd: &str, opts_raw: &str) -> Result<(), SessionError> {
    // Black-box Stata 19.5: `bsqreg` looks for its results before it refuses `by`.
    let last = session.active_estimation().filter(|est| est.cmd == cmd);
    if session.row_restriction().is_some() && (cmd == "qreg" || last.is_some()) {
        return Err(SessionError::runtime(
            190,
            "replay may not be combined with by",
        ));
    }
    let last = last
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let opts = parse_bsqreg_options(opts_raw)?;
    if let Some(name) = &opts.fit_option {
        return Err(SessionError::option_not_allowed(name));
    }
    let most = if cmd == "qreg" { 1 } else { 2 };
    opts.table.check_levels(session, most)?;
    let level = opts.table.shown_level(session, false);
    last.replay_display_as(session, cmd, level.0, Default::default())?;
    opts.table.finish(session, &last, level)?;
    // The table of a fit that did not converge ends with the error of the fit.
    if cmd == "qreg" && last.scalars.get("convcode") == Some(&StataScalar::from_f64(430.0)) {
        return Err(not_converged());
    }
    Ok(())
}

fn exec_bsqreg_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    if main_raw.trim().is_empty() {
        return replay_table(session, "bsqreg", opts_raw);
    }
    let no_weights = || SessionError::runtime(101, "weights not allowed");
    let (body, weight) = extract_weight_clause_with_default(main_raw, WeightKind::Frequency)
        .map_err(|_| no_weights())?;
    let design = match load_design(session, &body, None, false, true) {
        Err(e) if precedes_options(&e) => return Err(e),
        design => design,
    };
    if weight.is_some() {
        return Err(no_weights());
    }
    let opts = parse_bsqreg_options(opts_raw)?;
    opts.table.check_levels(session, 2)?;
    session.r_returns_mut().clear();
    let QregDesign {
        depvar,
        sample,
        expanded,
        columns,
        y,
        cons_idx,
        lp_cols,
        slope_cols,
        plain,
        ..
    } = design.inspect_err(|e| {
        // Unlike `qreg`, an empty sample or a bad factor level drops the previous estimates.
        if matches!(e.rc(), 452 | 2000) {
            session.clear_estimation();
        }
    })?;
    let n = y.len();
    session.clear_estimation();
    // Black-box: with a regressor, one observation is refused before `wlsiter()`.
    if n == 1 && (opts.wlsiter >= 1.0 || columns.len() > 1) {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    if opts.wlsiter < 1.0 {
        return Err(SessionError::runtime(198, "wlsiter() must be at least 1"));
    }
    if n == 2 {
        return Err(too_few(session, n));
    }
    let (q, wlsiter) = (opts.quantile, opts.wlsiter as usize);
    let program = |cols: &[usize]| {
        let regressors = cols.iter().map(|&c| columns[c].clone()).collect();
        let kinds = column_kinds(&expanded, cols);
        Lp::new(regressors, kinds, plain, y.clone(), vec![1.0; n])
    };
    let p = slope_cols.len() + 1;
    let cancel = session.cancel_token().clone();
    let lp = program(&lp_cols);
    let base = fit_rows(&lp, &lp, q, wlsiter, &cancel)?;
    if !base.converged {
        // Black-box Stata 19.5: the fit to the sample is a `qreg`, whose results stay behind.
        let q = crate::session::format_macro_number(q);
        let line = format!("{}, quantile({q}) wls({wlsiter})", body.trim());
        exec_qreg_inner(session, &line, Caller::Bsqreg)?;
        return Err(not_converged());
    }

    let (q_v, sum_rdev) = lp.order_statistic(q, n as f64, true);
    // Black-box Stata 19.5: in factor-variable notation the fit to the sample is one of the old
    // `qreg`. A density of zero ends it, and `e(df_r)` goes with the rank of its variance.
    let used = if plain {
        p
    } else {
        let kept = program(&slope_cols);
        let vertex = Vertex {
            residuals: &base.residuals,
            fitted: &lp.fitted(&base.b),
            p: lp.p,
        };
        let (density, v) = old_vce(&kept, &kept.w, &vertex, false, q, n as f64);
        if density == 0.0 {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        sym_invsym_pivoted(&v, p).1
    };
    // Positions of the fitted coefficients in the full stripe layout.
    let mut kept = lp_cols.clone();
    kept.push(cons_idx);
    let k_total = expanded.spec.n_cols();
    let mut v_full = vec![0.0; k_total * k_total];
    let model = if (q - 0.5).abs() < f64::EPSILON {
        "Median regression".to_string()
    } else {
        format!(
            "{} Quantile regression",
            q.to_string().trim_start_matches('0')
        )
    };
    let seed = session.rng_state().state_code();
    if session.output_enabled() {
        session.write_output_line("(fitting base model)");
        session.write_output_line(&format!("Bootstrap replications ({})", opts.reps));
    }
    let named: Vec<usize> = (0..kept.len())
        .filter(|&j| kept[j] == cons_idx || slope_cols.contains(&kept[j]))
        .collect();
    let coefs = bootstrap_coefficients(session, &lp, &named, q, wlsiter, opts.reps)?;
    // Three sorts of the sample for each replication, one of them of pairs.
    session.skip_sort(session.dataset().n_obs() + lp.n + 2 - lp.n % 2);
    session.skip_sort(coefs.len() * (2 * lp.n + lp.n / 2 * 2));
    let reps = coefs.len() as f64;
    let mean: Vec<f64> = (0..kept.len())
        .map(|j| csum(coefs.iter().map(|b| b[j])) / reps)
        .collect();
    for a in 0..kept.len() {
        for c in 0..=a {
            let cov =
                csum(coefs.iter().map(|b| (b[a] - mean[a]) * (b[c] - mean[c]))) / (reps - 1.0);
            v_full[kept[a] * k_total + kept[c]] = cov;
            v_full[kept[c] * k_total + kept[a]] = cov;
        }
    }
    let rank = sym_invsym_pivoted(&v_full, k_total).1;
    let scalars = [
        ("N", n as f64),
        ("df_r", (n - used) as f64),
        ("q_v", q_v),
        ("sum_rdev", sum_rdev),
        ("q", q),
        ("sum_adev", base.sum_adev),
        ("convcode", 0.0),
        ("r2_p", 1.0 - base.sum_adev / sum_rdev),
        ("reps", reps),
        ("rank", rank as f64),
    ];
    let macros = [
        ("_r_z_abs__CL", "|t|".to_string()),
        ("_r_z__CL", "t".to_string()),
        ("cmd", "bsqreg".to_string()),
        ("cmdline", format!("bsqreg {}", rest.trim())),
        ("predict", "qreg_p".to_string()),
        ("properties", "b V".to_string()),
        ("marginsnotok", "stdp stddp Residuals".to_string()),
        ("seed", seed),
        ("depvar", depvar.clone()),
    ];
    let mut b_full = vec![0.0; k_total];
    for (&at, &v) in kept.iter().zip(&base.refit) {
        b_full[at] = v + 0.0;
    }
    let result = EstimationResult {
        cmd: "bsqreg".to_string(),
        depvar,
        title: format!("{model}, bootstrap({}) SEs", opts.reps),
        stripes: expanded.spec.stripes(),
        b: b_full,
        v: v_full,
        scalars: scalars
            .into_iter()
            .map(|(name, v)| (name.to_string(), scalar_or_missing(v)))
            .collect(),
        macros: macros
            .into_iter()
            .map(|(name, text)| (name.to_string(), text))
            .collect(),
        extra_matrices: BTreeMap::new(),
        esample: sample.kept_mask(),
        design: expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: PredictionLink::Linear,
        use_t_dist: true,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    let level = opts.table.shown_level(session, false);
    result.publish_to_session_at_level(session, level.0)?;
    opts.table.finish(session, &result, level)
}

#[cfg(test)]
mod tests {
    use super::{
        BasisLu, Breakpoint, Column, ColumnKind, Farthest, Lp, collinear, collinear_in_regress,
        ordered_collinearity_sweep, sweep_by_products,
    };
    use crate::session::CancelToken;

    fn farthest_by_a_pass(kept: &[Breakpoint]) -> usize {
        let mut last = 0;
        for (at, c) in kept.iter().enumerate() {
            if c.0 > kept[last].0 {
                last = at;
            }
        }
        last
    }

    /// The list goes through the moves of `Lp::simplex`; few different distances make most of them
    /// ties, and rounding can leave them negative.
    #[test]
    fn farthest_breakpoint_is_the_one_a_pass_finds() {
        let special = [
            0.0,
            -0.0,
            -1e-17,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % below
        };
        let mut heaps = 0;
        for round in 0..300 {
            let different = [1, 3, 20, 1_000_000][round % 4];
            let distance = |draw: &mut dyn FnMut(usize) -> usize| match draw(200) {
                // NaN only in some lists: there it can take the first position.
                at if at < special.len() - usize::from(round % 3 != 0) => special[at],
                _ => draw(different) as f64 / 7.0,
            };
            let mut kept: Vec<Breakpoint> = (0..draw(400))
                .map(|i| (distance(&mut draw), 1.0, i))
                .collect();
            let mut farthest = Farthest::default();
            let mut last = farthest_by_a_pass(&kept);
            for step in 0..600 {
                for _ in 0..draw(4) {
                    if kept.is_empty() {
                        break;
                    }
                    kept.swap_remove(last);
                    farthest.moved(&kept, last);
                    last = farthest.position(&kept);
                    assert_eq!(last, farthest_by_a_pass(&kept), "round {round} step {step}");
                }
                if draw(3) > 0 {
                    kept.push((distance(&mut draw), 1.0, step));
                    let newest = kept.len() - 1;
                    kept.swap(last, newest);
                    farthest.moved(&kept, last);
                    farthest.moved(&kept, newest);
                    last = newest;
                }
                heaps += usize::from(!farthest.heap.is_empty());
            }
        }
        assert!(
            heaps > 10_000,
            "the lists were too short for the heap: {heaps}"
        );
    }

    /// The first step takes off half a million breakpoints from a list of half a million. With a
    /// pass over the list for each of them this test runs for minutes.
    #[test]
    fn a_step_that_takes_off_most_breakpoints_is_not_quadratic() {
        let n = 1_000_001;
        let y = (0..n).map(|i| i as f64).collect();
        let lp = Lp::new(Vec::new(), Vec::new(), true, y, vec![1.0; n]);
        let farthest_first: Vec<usize> = std::iter::once(0).chain((1..n).rev()).collect();
        let fit = lp
            .simplex(0.5, &farthest_first, &CancelToken::new())
            .expect("the median of an outcome without ties");
        assert!(fit.converged);
        assert_eq!(fit.b, [500_000.0]);
        assert_eq!(fit.basis, [500_000]);
    }

    /// Numbers in `[0, 1)`.
    fn random(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Dummies of two factors, one of which can be nested in the other, products of dummies with a
    /// variable, and variables, some of them nearly or exactly collinear with the dummies.
    fn design(n: usize, random: &mut impl FnMut() -> f64) -> (Vec<Vec<f64>>, Vec<ColumnKind>) {
        use ColumnKind::{Continuous, Factor, Mixed};
        let levels = 5 + (random() * 40.0) as usize;
        let uneven = if random() < 0.5 { 1.0 } else { 3.0 };
        let g: Vec<usize> = (0..n)
            .map(|_| (random().powf(uneven) * levels as f64) as usize)
            .collect();
        let nested = random() < 0.3;
        let h: Vec<usize> = (g.iter())
            .map(|g| {
                if nested {
                    g / 3
                } else {
                    (random() * 6.0) as usize
                }
            })
            .collect();
        let x: Vec<f64> = (0..n).map(|_| random() * 4.0 - 2.0).collect();
        let dummy = |of: &[usize], level| -> Vec<f64> {
            let is_level = |g: &usize| f64::from(u8::from(*g == level));
            of.iter().map(is_level).collect()
        };
        let mut columns: Vec<(Vec<f64>, ColumnKind)> = vec![(x.clone(), Continuous)];
        columns.extend((1..levels).map(|level| (dummy(&g, level), Factor)));
        if random() < 0.5 {
            columns.extend((1..6).map(|level| (dummy(&h, level), Factor)));
        }
        if random() < 0.4 {
            let of_level = |level| {
                let dummy = dummy(&g, level);
                dummy.iter().zip(&x).map(|(d, x)| d * x).collect()
            };
            columns.extend((1..levels).map(|level| (of_level(level), Mixed)));
        }
        for _ in 0..(random() * 4.0) as usize {
            let noise = match (random() * 4.0) as usize {
                0 => 0.0,
                1 => 1.0,
                _ => 10f64.powf(-2.5 - 4.0 * random()),
            };
            let level = |g: usize| (g * g % 7) as f64;
            let mut value = |i: usize| level(g[i]) + noise * (random() - 0.5);
            let close = ((0..n).map(&mut value).collect(), Continuous);
            columns.insert((random() * columns.len() as f64) as usize, close);
        }
        columns.into_iter().unzip()
    }

    /// With and without the zeros every step of a fit has the same bits.
    #[test]
    fn a_fit_that_leaves_out_zeros_has_the_same_bits() {
        let cancel = CancelToken::new();
        let (mut fits, mut dropped, mut quick) = (0, 0, 0);
        for seed in 1..=120 {
            let mut random = random(seed);
            let n = [30, 80, 200, 500][seed as usize % 4];
            let (columns, kinds) = design(n, &mut random);
            let w: Vec<f64> = match seed % 3 {
                0 => (0..n).map(|_| random() * 3.0).collect(),
                _ => vec![1.0; n],
            };
            let round = seed % 2 == 0;
            let y: Vec<f64> = (columns[0].iter().zip(&columns[1]))
                .map(|(a, b)| a - b + 2.0 * random())
                .map(|y| if round { y.round() } else { y })
                .collect();
            let candidates: Vec<usize> = (0..columns.len()).collect();
            let found = [true, false].map(|skip| {
                let columns: Vec<Column> = (columns.iter())
                    .map(|x| if skip { Column::new } else { Column::All }(x.clone()))
                    .collect();
                let weights = (seed % 3 == 0).then_some(&w[..]);
                let by_products = sweep_by_products(&candidates, &columns, n, weights, collinear);
                let sweep = |drops: fn(f64, f64, f64) -> bool| {
                    ordered_collinearity_sweep(&candidates, &columns, n, weights, drops)
                };
                let (kept, omitted) = sweep(collinear);
                let sweeps = [(kept.clone(), omitted), sweep(collinear_in_regress)];
                let used = kept.iter().map(|&j| columns[j].clone()).collect();
                let kinds = kept.iter().map(|&j| kinds[j]).collect();
                let lp = Lp::new(used, kinds, seed % 5 == 0, y.clone(), w.clone());
                let q = [0.5, 0.2, 0.9][seed as usize % 3];
                let order = lp.start_order(&w, q, 2, &cancel).unwrap();
                let refit = lp.regress(&order, &w, &y);
                let gram = lp.cross_products(&w, &order);
                let fit = lp.simplex(q, &order, &cancel).map(|fit| {
                    let results = [
                        bits(&fit.b),
                        bits(&fit.residuals),
                        bits(&lp.fitted(&fit.b)),
                        bits(&[lp.objective(&fit.b, q)]),
                    ];
                    (results, fit.basis, fit.converged, fit.exact)
                });
                let results = (sweeps, order, bits(&refit), bits(&gram), fit.ok());
                (by_products.is_some(), results)
            });
            assert!(found[0].1 == found[1].1, "design {seed}");
            assert!(!found[1].0);
            quick += usize::from(found[0].0);
            fits += usize::from(found[0].1.4.is_some());
            dropped += found[0].1.0[0].1.len();
        }
        assert!(
            fits > 100 && dropped > 100 && quick > 60,
            "{fits} {dropped} {quick}"
        );
    }

    /// The factors of [`BasisLu`] with all operations, also those with a zero: `m[c * p + j]` for
    /// the basis position `c` and the coefficient `j`.
    struct FullLu {
        p: usize,
        m: Vec<f64>,
        ix: Vec<usize>,
    }

    impl FullLu {
        fn place(&mut self, at: usize, row: &[f64], least: f64) -> bool {
            let p = self.p;
            let (done, rest) = self.m.split_at_mut(at * p);
            let col = &mut rest[..p];
            col.copy_from_slice(row);
            for (c, factor) in done.chunks_exact(p).enumerate() {
                let s = col[self.ix[c]];
                for &j in &self.ix[c + 1..] {
                    col[j] -= s * factor[j];
                }
            }
            let mut pivot = None;
            let mut largest = least;
            for (i, &j) in self.ix.iter().enumerate().skip(at) {
                if col[j].abs() > largest {
                    largest = col[j].abs();
                    pivot = Some(i);
                }
            }
            let Some(pivot) = pivot else {
                return false;
            };
            self.ix.swap(at, pivot);
            for &j in &self.ix[at + 1..] {
                col[j] /= col[self.ix[at]];
            }
            true
        }

        fn multipliers(&self, g: &[f64]) -> Vec<f64> {
            let value = |c: usize, i: usize| self.m[c * self.p + self.ix[i]];
            let mut u: Vec<f64> = self.ix.iter().map(|&j| g[j]).collect();
            for c in 0..self.p {
                for i in c + 1..self.p {
                    u[i] -= value(c, i) * u[c];
                }
            }
            for c in (0..self.p).rev() {
                u[c] /= value(c, c);
                for i in 0..c {
                    u[i] -= value(c, i) * u[c];
                }
            }
            u
        }

        fn coefficients(&self, mut rhs: Vec<f64>) -> Vec<f64> {
            let value = |c: usize, i: usize| self.m[c * self.p + self.ix[i]];
            for c in 0..self.p {
                for i in 0..c {
                    rhs[c] -= value(c, i) * rhs[i];
                }
                rhs[c] /= value(c, c);
            }
            for c in (0..self.p).rev() {
                for i in (c + 1..self.p).rev() {
                    rhs[c] -= value(c, i) * rhs[i];
                }
            }
            let mut b = vec![0.0; self.p];
            self.ix.iter().zip(rhs).for_each(|(&j, v)| b[j] = v);
            b
        }
    }

    /// Bases go through exchanges like those of the simplex. All results but the sign of a zero
    /// have the bits of the full operations, and `solution` has that, too.
    #[test]
    fn the_factors_of_a_basis_have_the_bits_of_all_operations() {
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| a == b);
        let mut exchanges = 0;
        for seed in 1..=60 {
            let mut random = random(seed);
            let n = 400;
            let (columns, _) = design(n, &mut random);
            let p = columns.len() + 1;
            let row = |i: usize| -> Vec<f64> {
                let values = columns.iter().map(|x| x[i]);
                values.chain([1.0]).map(|x| x * 1.5).collect()
            };
            let values = |i: usize| row(i).into_iter().enumerate().filter(|(_, x)| *x != 0.0);
            let mut full = FullLu {
                p,
                m: vec![0.0; p * p],
                ix: (0..p).collect(),
            };
            let mut lu = BasisLu::new(p);
            let mut basis = Vec::new();
            for i in 0..n {
                if basis.len() < p {
                    let placed = lu.place(values(i), 1e-10);
                    assert_eq!(placed, full.place(basis.len(), &row(i), 1e-10));
                    if placed {
                        basis.push(i);
                    }
                }
            }
            if basis.len() < p {
                continue;
            }
            for _ in 0..40 {
                assert_eq!(lu.ix, full.ix);
                let g: Vec<f64> = (0..p).map(|_| random() - 0.5).collect();
                let mut u = vec![0.0; p];
                lu.multipliers(&g, &mut u);
                assert!(same(&u, &full.multipliers(&g)));
                let k = (random() * p as f64) as usize;
                let mut edge = vec![0.0; p];
                edge[k] = -1.0;
                let mut b = vec![0.0; p];
                lu.coefficients(&mut edge.clone(), &mut b);
                let expected = full.coefficients(edge.clone());
                assert!(same(&b, &expected));
                assert_eq!(bits(&lu.solution(edge)), bits(&expected));
                // An observation enters that the others of the basis do not determine.
                let mut enter = (0..n).cycle().skip((random() * n as f64) as usize).take(n);
                let enters = |i: &usize| {
                    let on_edge: f64 = row(*i).iter().zip(&b).map(|(x, b)| x * b).sum();
                    on_edge.abs() > 1e-6
                };
                basis[k] = enter.find(enters).expect("the one that leaves");
                lu.remove(k);
                for (c, &i) in basis.iter().enumerate().skip(k) {
                    let placed = lu.place(values(i), 0.0);
                    assert_eq!(placed, full.place(c, &row(i), 0.0));
                    assert!(placed);
                }
                exchanges += 1;
            }
        }
        assert!(exchanges > 1000, "{exchanges}");
    }

    /// A fit with 800 dummies: a second of work, and half a minute when every sum went over all
    /// observations and columns. The factors of its basis stay as sparse as the design.
    #[test]
    fn many_dummies_do_not_make_every_sum_longer() {
        let (n, levels) = (12_000, 800);
        let mut random = random(7);
        let g: Vec<usize> = (0..n).map(|i| i * 7 % levels).collect();
        let x: Vec<f64> = (0..n).map(|_| random()).collect();
        let y: Vec<f64> = (g.iter().zip(&x))
            .map(|(g, x)| x + (g % 5) as f64 + random())
            .collect();
        let mut columns = vec![Column::new(x.clone())];
        let mut kinds = vec![ColumnKind::Continuous];
        for level in 1..levels {
            let dummy: Vec<f64> = (g.iter())
                .map(|g| f64::from(u8::from(*g == level)))
                .collect();
            columns.push(Column::new(dummy));
            kinds.push(ColumnKind::Factor);
        }
        let candidates: Vec<usize> = (0..levels).collect();
        let (kept, omitted) = ordered_collinearity_sweep(&candidates, &columns, n, None, collinear);
        assert_eq!((kept.len(), omitted.len()), (levels, 0));
        let lp = Lp::new(columns, kinds, false, y, vec![1.0; n]);
        let cancel = CancelToken::new();
        let order = lp.start_order(&lp.w, 0.5, 1, &cancel).unwrap();
        let fit = lp.simplex(0.5, &order, &cancel).unwrap();
        assert!(fit.converged);
        assert!((fit.b[0] - 1.0).abs() < 0.05, "{}", fit.b[0]);
        assert_eq!(fit.basis.len(), levels + 1);
        let mut lu = BasisLu::new(levels + 1);
        for &i in &fit.basis {
            let dummy = (g[i] > 0).then_some((g[i], 1.0));
            let row = [(0, x[i]), (levels, 1.0)].into_iter().chain(dummy);
            assert!(lu.place(row, 0.0));
        }
        let factors = lu.before.len() + lu.after.len();
        assert!(factors < 10 * levels, "{factors}");
    }
}
