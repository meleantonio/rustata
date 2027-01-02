//! Pure-Rust `poisson` and `glm`, black-box verified against StataNow/SE 19.5.
//!
//! - `poisson`: Poisson MLE (`ln L = sum w [y (xb + offset) - exp(xb + offset) - lnGamma(y+1)]`)
//!   with `exposure()` (posted as `e(offset) = "ln(var)"`) / `offset()`, `noconstant`, `irr`
//!   (display only), `[fw|pw|iw]`, `vce(oim|robust|cluster var|opg)`; `e(ll_0)` is the
//!   constant-only model with the same offset. `predict`: `n` (default), `ir`, `xb`, `stdp`,
//!   `pr(#)` / `pr(#a,#b)`, `nooffset`.
//! - `glm`: maximum likelihood (Newton–Raphson on the observed information) and `irls` (iteratively
//!   reweighted least squares / Fisher scoring), with
//!   `family(gaussian|binomial [#|varname]|poisson|gamma|igaussian|nbinomial [ml|#])` and
//!   `link(identity|log|logit|probit|cloglog|loglog|power #|reciprocal)`; `exposure()` / `offset()`,
//!   `noconstant`, `[fw|aw|pw|iw]`, `vce(oim|eim|robust|cluster var|opg)`, `scale(x2|dev|#)`
//!   (default `x2` for the continuous families, `1` otherwise; `scale(dev)` requires `irls`),
//!   `ltolerance(#)`, `iterate(#)`, `eform`, and replay. Posts the deviance / Pearson families
//!   (`e(deviance)`, `e(deviance_p)`, `e(dispers)`, `e(dispers_p)`, the `_s` scaled versions,
//!   `e(phi)`, `e(disp)` under `irls`, `e(nbml)` and `e(a)` for `nbinomial`), `e(aic)` (ML only),
//!   `e(bic) = D - (N - k) ln N`, the Wald `e(chi2)` (ML only) and the `glim_*` variance / link
//!   descriptors. Supports `mu(varname)` / `init(varname)` initial means. `predict`: `mu`
//!   (default), `xb` / `eta`, `stdp`, `response`, `pearson`, `deviance`, `anscombe`, `likelihood`,
//!   `score`, `hat`, `working`, `nooffset`.
//!
//! `ml` of the continuous families divides by a dispersion that lags one step behind, as in Stata
//! ([`MlEvaluator`]), so `e(V)` can carry another one than `e(phi)`.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use rustata_mata::opt_core::{
    EvalOutput, OptConfig, OptEvaluator, OptResult, OptTechnique, SingularHMethod,
    TechniqueSchedule, optimize_derivative,
};
use rustata_mata::vmath;
use statrs::distribution::{Continuous, ContinuousCDF, Normal};
use statrs::function::gamma::{digamma, ln_gamma};

use crate::commands::split_options;
use crate::dataset::ts_ops::with_ts_columns;
use crate::dataset::{ColumnData, StataNum, StataVariable};
use crate::estimation::count_rows::{Counts, ln_factorials};
use crate::estimation::design_rows::{DesignRows, likelihood_threads};
use crate::estimation::factor::{FittedColumnSpec, FittedComponent, UnseenLevelPolicy};
use crate::estimation::ml::free_beside_others;
use crate::estimation::ml_common::{
    Bread, MlDerivs, MlFit, MlProblem, ModelData, ModelDataSpec, Technique, VceSpec, abbrev,
    build_model_data, chi2_tail, cluster_groups, effective_n, embed, gather_x, invert_sym,
    is_ignorable_ml_option, kept_values, maximize, maximize_as_ml, opg_variance, parse_iterate,
    parse_vce, put, put_macros, put_weight_macros, rank_of_pivots, sandwich_rows,
    screen_collinear_with_threads, sweep_many_by_rows, sym_invsym_pivoted, wald,
};
use crate::estimation::ml_constraints::{Restricted, is_constraints};
use crate::estimation::predict::{
    add_prediction_variable, parse_predict_targets, predict_head_and_mask,
};
use crate::estimation::probit::{build_omitted_screen_cols, screen_column_float32};
use crate::estimation::product_factor::{Decisions, SparseInverse, all_cells, settle};
use crate::estimation::result::{DisplayOptions, EstimationResult, PredictionLink};
use crate::estimation::row_blocks::{Ahead, LookAhead, ROWS};
use crate::estimation::sample::{SampleIndexMap, WeightKind};
use crate::estimation::selection_multi::MlTolerances;
use crate::estimation::xb_rows::{Covariance, XbRows};
use crate::runtime::ado_loader::{
    VarlistRules, expand_varlist, resolve_var_abbrev, split_option_tokens,
};
use crate::runtime::expr::{Expr, eval_expr, parse_expr};
use crate::session::{SessionError, StataSession, format_macro_number};

mod dispersion;
mod rows;

use self::dispersion::NbMlDispProblem;
use self::rows::GlmDerivs;

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

// ---------------------------------------------------------------------------------------------
// Families and links
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Denom {
    Const(f64),
    Var(String),
}

#[derive(Debug, Clone, PartialEq)]
enum Family {
    Gaussian,
    Binomial(Denom),
    Poisson,
    Gamma,
    IGaussian,
    /// NB2 negative binomial with variance `mu + alpha * mu^2`.
    Nbinomial {
        alpha: f64,
        ml: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Link {
    Identity,
    Log,
    Logit,
    Probit,
    Cloglog,
    /// `-ln(-ln(mu / m))`
    Loglog,
    /// `power a` (`a != 0, 1`); `power -1` is the reciprocal link.
    Power(f64),
}

impl Family {
    /// Default link when `link()` is omitted (`nbinomial` defaults to `log`, NOT its canonical link).
    fn default_link(&self) -> Link {
        match self {
            Self::Gaussian => Link::Identity,
            Self::Binomial(_) => Link::Logit,
            Self::Poisson | Self::Nbinomial { .. } => Link::Log,
            Self::Gamma => Link::Power(-1.0),
            Self::IGaussian => Link::Power(-2.0),
        }
    }

    /// True iff `link` is the canonical link for this family.
    /// For `nbinomial`, the canonical link is `link(nbinomial)`, not `link(log)`.
    fn is_canonical_link(&self, link: Link) -> bool {
        match self {
            Self::Nbinomial { .. } => false,
            _ => link == self.default_link(),
        }
    }

    fn has_dispersion(&self) -> bool {
        matches!(self, Self::Gaussian | Self::Gamma | Self::IGaussian)
    }

    /// Variance function `V(mu)` and its derivative (binomial with `m` trials).
    fn variance(&self, mu: f64, m: f64) -> (f64, f64) {
        match self {
            Self::Gaussian => (1.0, 0.0),
            Self::Binomial(_) => (mu * (1.0 - mu / m), 1.0 - 2.0 * mu / m),
            Self::Poisson => (mu, 1.0),
            Self::Gamma => (mu * mu, 2.0 * mu),
            Self::IGaussian => (mu * mu * mu, 3.0 * mu * mu),
            Self::Nbinomial { alpha, .. } => (mu + alpha * mu * mu, 1.0 + 2.0 * alpha * mu),
        }
    }

    fn mu_valid(&self, mu: f64, m: f64) -> bool {
        match self {
            Self::Gaussian => mu.is_finite(),
            Self::Binomial(_) => mu > 0.0 && mu < m,
            Self::Poisson | Self::Gamma | Self::IGaussian | Self::Nbinomial { .. } => {
                mu > 0.0 && mu.is_finite()
            }
        }
    }

    /// Admissible fitted mean for outcome `y`. Black-box Stata 19.5: a Poisson observation with
    /// `y = 0` contributes `-mu` to the likelihood and accepts any nonzero mean (identity /
    /// power links can fit negative means there).
    fn mu_valid_for(&self, y: f64, mu: f64, m: f64) -> bool {
        match self {
            Self::Poisson if y == 0.0 => mu.is_finite() && mu != 0.0,
            _ => self.mu_valid(mu, m),
        }
    }

    /// Unit deviance `d(y, mu)`.
    fn deviance(&self, y: f64, mu: f64, m: f64) -> f64 {
        let xlogx = |a: f64, b: f64| if a > 0.0 { a * (a / b).ln() } else { 0.0 };
        match self {
            Self::Gaussian => (y - mu) * (y - mu),
            Self::Binomial(_) => {
                let t1 = if y == 0.0 { 0.0 } else { y * (y / mu).ln() };
                let t2 = if y >= 0.0 && y < m {
                    (m - y) * ((m - y) / (m - mu)).ln()
                } else {
                    0.0
                };
                2.0 * (t1 + t2)
            }
            Self::Poisson => {
                if y < 0.0 {
                    f64::NAN
                } else {
                    2.0 * (xlogx(y, mu) - (y - mu))
                }
            }
            Self::Gamma => 2.0 * (-(y / mu).ln() + (y - mu) / mu),
            Self::IGaussian => (y - mu) * (y - mu) / (mu * mu * y),
            Self::Nbinomial { alpha, .. } => {
                if y < 0.0 {
                    return f64::NAN;
                }
                let a = *alpha;
                let t1 = xlogx(y, mu);
                let u = a * (y - mu) / (1.0 + a * mu);
                let t2 = if u.abs() < 1e-8 {
                    let ratio = (y - mu) / (1.0 + a * mu);
                    let series = 1.0 - u * (0.5 - u * (1.0 / 3.0 - 0.25 * u));
                    y * u.ln_1p() + ratio * series
                } else {
                    (y + 1.0 / a) * u.ln_1p()
                };
                2.0 * (t1 - t2)
            }
        }
    }

    /// Quasi log likelihood with unit scale (the objective maximised for `b`).
    fn quasi_ll(&self, y: f64, mu: f64, m: f64) -> f64 {
        match self {
            Self::Gaussian => -0.5 * (y - mu) * (y - mu),
            Self::Binomial(_) => {
                let p = mu / m;
                let a = if y > 0.0 { y * p.ln() } else { 0.0 };
                let b = if m - y > 0.0 {
                    (m - y) * (1.0 - p).ln()
                } else {
                    0.0
                };
                a + b
            }
            Self::Poisson => {
                if y > 0.0 {
                    y * mu.ln() - mu
                } else {
                    -mu
                }
            }
            Self::Gamma => -y / mu - mu.ln(),
            Self::IGaussian => -(y - mu) * (y - mu) / (2.0 * y * mu * mu),
            Self::Nbinomial { alpha, .. } => {
                let a = *alpha;
                let am = a * mu;
                let t1 = if y > 0.0 { y * mu.ln() } else { 0.0 };
                let t2 = if am < 1e-8 {
                    let series = 1.0 - am * (0.5 - am * (1.0 / 3.0 - 0.25 * am));
                    y * am.ln_1p() + mu * series
                } else {
                    (y + 1.0 / a) * am.ln_1p()
                };
                t1 - t2
            }
        }
    }
}

/// Stata `^` power semantics: for `base < 0`, returns a finite value iff `exp` is an exact
/// integer (matching `power -1`, `power .5`, `power -.5`, `power .25`, etc.); otherwise `NaN`.
#[inline]
fn pow_stata(base: f64, exp: f64) -> f64 {
    if !base.is_finite() || !exp.is_finite() {
        return f64::NAN;
    }
    if base > 0.0 {
        base.powf(exp)
    } else if base == 0.0 {
        if exp > 0.0 {
            0.0
        } else if exp == 0.0 {
            1.0
        } else {
            f64::NAN
        }
    } else if exp.fract() == 0.0 && exp.abs() <= i32::MAX as f64 {
        base.powi(exp as i32)
    } else {
        f64::NAN
    }
}

impl Link {
    /// Black-box Stata 19.5: `exp()` ends at 709, so a mean that needs more does not exist.
    fn mu(self, eta: f64, m: f64) -> f64 {
        match self {
            Self::Logit | Self::Loglog if eta < -709.0 => f64::NAN,
            Self::Cloglog if eta > 709.0 => f64::NAN,
            Self::Identity => m * eta,
            Self::Log => m * eta.exp(),
            Self::Logit => {
                if eta >= 0.0 {
                    m / (1.0 + (-eta).exp())
                } else {
                    let e = eta.exp();
                    m * e / (1.0 + e)
                }
            }
            Self::Probit => m * std_normal().cdf(eta),
            Self::Cloglog => m * (-(-eta.exp()).exp_m1()),
            Self::Loglog => m * (-(-eta).exp()).exp(),
            Self::Power(a) => m * pow_stata(eta, 1.0 / a),
        }
    }

    fn eta(self, mu: f64, m: f64) -> f64 {
        if !mu.is_finite() || !m.is_finite() || m <= 0.0 {
            return f64::NAN;
        }
        let p = mu / m;
        match self {
            Self::Identity => p,
            Self::Log => {
                if p > 0.0 {
                    p.ln()
                } else {
                    f64::NAN
                }
            }
            Self::Logit => {
                if p > 0.0 && p < 1.0 {
                    (p / (1.0 - p)).ln()
                } else {
                    f64::NAN
                }
            }
            Self::Probit => {
                if p > 0.0 && p < 1.0 {
                    std_normal().inverse_cdf(p)
                } else {
                    f64::NAN
                }
            }
            Self::Cloglog => {
                if p > 0.0 && p < 1.0 {
                    (-(-p).ln_1p()).ln()
                } else {
                    f64::NAN
                }
            }
            Self::Loglog => {
                if p > 0.0 && p < 1.0 {
                    -(-p.ln()).ln()
                } else {
                    f64::NAN
                }
            }
            Self::Power(a) => pow_stata(p, a),
        }
    }

    /// Whether the link is one for shares, with means between 0 and `m` only.
    fn is_share(self) -> bool {
        matches!(
            self,
            Self::Logit | Self::Probit | Self::Cloglog | Self::Loglog
        )
    }

    /// Whether the slope `dmu/deta` of a link for shares exists at the mean `mu`, computed from `mu` as
    /// Stata does. At the ends of the range it can be 0 (`mu (1 - mu)` of the logit) or missing
    /// (`invnormal(1)` of the probit).
    fn has_slope(self, mu: f64, m: f64) -> bool {
        match self {
            Self::Probit => mu > 0.0 && mu < m,
            Self::Cloglog => mu < m,
            Self::Loglog => mu > 0.0,
            _ => mu.is_finite(),
        }
    }

    /// `g'(mu)` computed from the mean alone, as in Stata's residuals.
    fn slope_at(self, mu: f64, m: f64) -> f64 {
        self.derivs(mu, self.eta(mu, m), m).0
    }

    /// `g'(mu)` and `g''(mu)` where `eta = g(mu / m)`.
    fn derivs(self, mu: f64, eta: f64, m: f64) -> (f64, f64) {
        match self {
            Self::Identity => (1.0 / m, 0.0),
            Self::Log => (1.0 / mu, -1.0 / (mu * mu)),
            Self::Logit => (
                1.0 / mu + 1.0 / (m - mu),
                -1.0 / (mu * mu) + 1.0 / ((m - mu) * (m - mu)),
            ),
            Self::Probit => {
                let phi = std_normal().pdf(eta);
                (1.0 / (m * phi), eta / (m * m * phi * phi))
            }
            Self::Cloglog => {
                // `m - mu` keeps the digits that `1 - mu / m` loses next to the upper limit.
                let u = -(-mu / m).ln_1p();
                let g1 = 1.0 / ((m - mu) * u);
                (g1, (u - 1.0) * g1 * g1)
            }
            Self::Loglog => {
                let u = -(mu / m).ln();
                let g1 = 1.0 / (mu * u);
                (g1, (1.0 - u) * g1 * g1)
            }
            Self::Power(a) => {
                let p = mu / m;
                (
                    a * pow_stata(p, a - 1.0) / m,
                    a * (a - 1.0) * pow_stata(p, a - 2.0) / (m * m),
                )
            }
        }
    }

    /// `g'(mu)` and `g''(mu)` matching Stata 19.5's observed information (`e(V)` under ML OIM,
    /// `vce(robust)`, `vce(cluster)`, and `irls vce(oim)`). For `glim_l11` (`Power(a)` with
    /// `a != -1, -2`) and binomial denominator `m != 1`, Stata scales `g''(mu)` by `m^(-a)` while
    /// keeping `g'(mu)`, EIM, IRLS, and OPG exact.
    fn derivs_oim(self, mu: f64, eta: f64, m: f64) -> (f64, f64) {
        let (g1, g2) = self.derivs(mu, eta, m);
        let g2_oim = match self {
            Self::Power(a) if a != -1.0 && a != -2.0 && m != 1.0 => g2 * m.powf(-a),
            _ => g2,
        };
        (g1, g2_oim)
    }
}

/// `glim_*` descriptor macros: `(link code, title, formula with denominator text)`.
fn link_descriptor(link: Link, m_text: &str) -> (String, String, String, f64, bool) {
    // (code, linkt, linkf, power, power-posted)
    match link {
        Link::Identity => (
            "glim_l01".into(),
            "Identity".into(),
            if m_text == "1" {
                "u".into()
            } else {
                format!("u/{m_text}")
            },
            1.0,
            true,
        ),
        Link::Logit => (
            "glim_l02".into(),
            "Logit".into(),
            format!("ln(u/({m_text}-u))"),
            0.0,
            true,
        ),
        Link::Log => (
            "glim_l03".into(),
            "Log".into(),
            if m_text == "1" {
                "ln(u)".into()
            } else {
                format!("ln(u/{m_text})")
            },
            0.0,
            true,
        ),
        Link::Cloglog => (
            "glim_l07".into(),
            "Complementary log\u{2013}log".into(),
            if m_text == "1" {
                "ln(-ln(1-u))".into()
            } else {
                format!("ln(-ln(1-u/{m_text}))")
            },
            f64::NAN,
            false,
        ),
        Link::Loglog => (
            "glim_l06".into(),
            "Log-log".into(),
            if m_text == "1" {
                "-ln(-ln(u))".into()
            } else {
                format!("-ln(-ln(u/{m_text}))")
            },
            f64::NAN,
            false,
        ),
        Link::Probit => (
            "glim_l08".into(),
            "Probit".into(),
            if m_text == "1" {
                "invnorm(u)".into()
            } else {
                format!("invnorm(u/{m_text})")
            },
            f64::NAN,
            false,
        ),
        Link::Power(-1.0) => (
            "glim_l09".into(),
            "Reciprocal".into(),
            if m_text == "1" {
                "1/u".into()
            } else {
                format!("{m_text}/u")
            },
            -1.0,
            true,
        ),
        Link::Power(-2.0) => (
            "glim_l10".into(),
            "Power(-2)".into(),
            "1/(u^2)".into(),
            -2.0,
            true,
        ),
        Link::Power(a) => (
            "glim_l11".into(),
            "Power".into(),
            if m_text == "1" {
                format!("u^({})", crate::estimation::ml_common::fmt_value(a))
            } else {
                format!(
                    "(u/{m_text})^({})",
                    crate::estimation::ml_common::fmt_value(a)
                )
            },
            a,
            true,
        ),
    }
}

/// The link behind the code in `e(link)`, with `e(power)`.
fn posted_link(code: Option<&str>, power: Option<f64>) -> Link {
    match code {
        Some("glim_l01") => Link::Identity,
        Some("glim_l02") => Link::Logit,
        Some("glim_l03") => Link::Log,
        Some("glim_l06") => Link::Loglog,
        Some("glim_l07") => Link::Cloglog,
        Some("glim_l08") => Link::Probit,
        Some("glim_l09") => Link::Power(-1.0),
        Some("glim_l10") => Link::Power(-2.0),
        _ => Link::Power(power.unwrap_or(1.0)),
    }
}

// ---------------------------------------------------------------------------------------------
// GLM likelihood problem
// ---------------------------------------------------------------------------------------------

struct GlmProblem<'a> {
    family: Family,
    link: Link,
    x: DesignRows<'a>,
    p: usize,
    y: Vec<f64>,
    w: Vec<f64>,
    off: Vec<f64>,
    m: Vec<f64>,
    /// Whether the means are held inside the limits of [`limited_mean`], as in `glm`.
    limits: bool,
    /// Threads for the passes over the rows; the sums take the rows in their order.
    threads: usize,
    /// The last row without a likelihood.
    refused: AtomicUsize,
    /// The observed information that was computed last.
    known: Mutex<Option<Known>>,
}

/// The observed information at the coefficients `b`.
struct Known {
    b: Vec<f64>,
    information: Vec<f64>,
}

impl GlmProblem<'_> {
    fn n(&self) -> usize {
        self.y.len()
    }

    /// Linear predictor at `b` as a function of the row.
    fn eta<'s>(&'s self, b: &'s [f64]) -> impl Fn(usize) -> f64 + 's {
        let xb = self.x.dots(b);
        move |i| xb(i) + self.off[i]
    }

    /// [`limited_mean`] of row `i`.
    #[inline]
    fn limited_mean(&self, i: usize, eta: f64) -> (f64, f64) {
        match self.limits {
            true => limited_mean(&self.family, self.link, eta, self.m[i]),
            false => (self.link.mu(eta, self.m[i]), eta),
        }
    }

    /// A binomial model with its canonical link. The general formulas for the weights cancel to the
    /// variance here, and next to a limit of the mean they would lose all digits.
    fn is_logit(&self) -> bool {
        self.link == Link::Logit && matches!(self.family, Family::Binomial(_))
    }

    /// Black-box Stata 19.5: a mean that rounds to 0 is no obstacle to this model.
    fn is_gaussian_log(&self) -> bool {
        self.link == Link::Log && matches!(self.family, Family::Gaussian)
    }

    /// Whether row `i` has a likelihood at the mean `mu`.
    #[inline]
    fn has_likelihood(&self, i: usize, mu: f64) -> bool {
        mu.is_finite() && (self.limits || self.family.mu_valid(mu, self.m[i]))
    }

    /// Black-box Stata 19.5: outside the binomial family no limit keeps the mean of a link for shares
    /// away from 1. Such a row has its likelihood but no weight if the slope of the mean is 0 there.
    #[inline]
    fn is_free_share(&self) -> bool {
        self.limits && self.link.is_share() && !matches!(self.family, Family::Binomial(_))
    }

    /// Whether a row has no slope at `b`, which ends `glm` with r(459).
    fn leaves_the_link(&self, b: &[f64]) -> bool {
        let eta = self.eta(b);
        self.is_free_share()
            && (0..self.n()).any(|i| {
                let (mu, _) = self.limited_mean(i, eta(i));
                !self.link.has_slope(mu, self.m[i])
            })
    }

    /// Score `dl/deta`, observed and expected weight of row `i` at its mean.
    #[inline]
    fn row_weights(
        &self,
        i: usize,
        mu: f64,
        (v, dv): (f64, f64),
        (g1, g2): (f64, f64),
    ) -> Option<(f64, f64, f64)> {
        let r = self.y[i] - mu;
        if self.is_logit() {
            return Some((r, v, v));
        }
        if self.is_gaussian_log() {
            return Some((r * mu, mu * (mu - r), mu * mu));
        }
        let score = r / (v * g1);
        let w_eim = 1.0 / (v * g1 * g1);
        let w_oim = w_eim + r * (dv * g1 + v * g2) / (v * v * g1 * g1 * g1);
        let finite = score.is_finite() && w_eim.is_finite() && w_oim.is_finite();
        finite.then_some((score, w_oim, w_eim))
    }

    /// Per-observation score `dl/deta`, observed / expected weights and mean.
    /// `stata_oim`: when `true`, uses `Link::derivs_oim` (matching Stata 19.5's posted OIM VCE);
    /// when `false`, uses exact analytical `g''(mu)` for Newton–Raphson optimization steps.
    fn obs_terms_inner(&self, i: usize, eta: f64, stata_oim: bool) -> Option<(f64, f64, f64, f64)> {
        if !eta.is_finite() {
            return None;
        }
        let (mu, eta) = self.limited_mean(i, eta);
        let m = self.m[i];
        if !self.has_likelihood(i, mu) {
            return None;
        }
        let free = self.is_free_share();
        if free && !self.link.has_slope(mu, m) {
            return None;
        }
        let (v, dv) = self.family.variance(mu, m);
        let (g1, g2) = if stata_oim {
            self.link.derivs_oim(mu, eta, m)
        } else {
            self.link.derivs(mu, eta, m)
        };
        let usable = v.is_finite() && v != 0.0 && g1.is_finite() && g1 != 0.0 && g2.is_finite();
        if !usable && !self.is_gaussian_log() {
            return free.then_some((0.0, 0.0, 0.0, mu));
        }
        match self.row_weights(i, mu, (v, dv), (g1, g2)) {
            Some((score, w_oim, w_eim)) => Some((score, w_oim, w_eim, mu)),
            None => free.then_some((0.0, 0.0, 0.0, mu)),
        }
    }

    fn obs_terms(&self, i: usize, eta: f64) -> Option<(f64, f64, f64, f64)> {
        self.obs_terms_inner(i, eta, false)
    }

    /// What row `i` adds to the log likelihood, or `None` where it has none.
    #[inline(always)]
    fn loglik_term(&self, i: usize, eta: f64) -> Option<f64> {
        if !eta.is_finite() {
            return None;
        }
        let (mu, eta) = self.limited_mean(i, eta);
        if !self.has_likelihood(i, mu) {
            return None;
        }
        let usable = self.is_free_share() || {
            let (v, _) = self.family.variance(mu, self.m[i]);
            let (g1, _) = self.link.derivs(mu, eta, self.m[i]);
            v.is_finite() && v != 0.0 && g1.is_finite() && g1 != 0.0
        };
        if !usable && !self.is_gaussian_log() {
            return None;
        }
        Some(self.w[i] * self.family.quasi_ll(self.y[i], mu, self.m[i]))
    }

    /// What row `i` adds to the log likelihood, and its weights in the gradient, divided by `phi` if
    /// there is one, and in the Hessian.
    #[inline(always)]
    fn derivs_terms(&self, i: usize, eta: f64, phi: Option<f64>) -> Option<[f64; 3]> {
        let (mut s, w_oim, _, mu) = self.obs_terms(i, eta)?;
        if let Some(phi) = phi {
            // Black-box Stata 19.5: this order of the operations gives the bits of `e(gradient)`.
            let (v, _) = self.family.variance(mu, self.m[i]);
            let slope = match self.link {
                Link::Log => mu,
                link => 1.0 / link.derivs(mu, eta, self.m[i]).0,
            };
            s = (self.y[i] - mu) / (phi * v) * slope;
        }
        let w = self.w[i];
        let term = w * self.family.quasi_ll(self.y[i], mu, self.m[i]);
        s.is_finite().then_some([term, w * s, w * w_oim])
    }

    fn scores(&self, b: &[f64]) -> DesignRows<'static> {
        self.x.scaled(&self.row_scores(b), 1)
    }

    fn information(&self, b: &[f64], expected: bool) -> Vec<f64> {
        if expected {
            self.expected_information(b)
        } else {
            self.observed_information(b)
        }
    }

    /// Per-observation score `dl/deta` and observed / expected weights at an explicit `(eta, mu)`
    /// pair (used by `glm, irls` where out-of-domain means are clamped to the boundary).
    fn obs_terms_at(&self, i: usize, eta: f64, mu: f64) -> Option<(f64, f64, f64)> {
        let m = self.m[i];
        let eta = match self.link {
            Link::Probit => self.link.eta(mu, m),
            _ => eta,
        };
        let (v, dv) = self.family.variance(mu, m);
        let (g1, g2) = self.link.derivs_oim(mu, eta, m);
        if !v.is_finite() || v == 0.0 || !g1.is_finite() || g1 == 0.0 {
            return None;
        }
        self.row_weights(i, mu, (v, dv), (g1, g2))
    }

    /// [`Self::scores`] at given means. A NaN is a row without a mean.
    fn scores_with_mu(&self, b: &[f64], mu: &[f64]) -> DesignRows<'static> {
        self.x.scaled(&self.irls_scores(b, mu), 1)
    }

    /// Weighted least-squares step of IRLS from explicit `(eta, mu)` vectors, skipping
    /// observations where `mu[i]` or `eta[i]` is NaN or derivatives/variance are
    /// invalid. Returns `b`, `(X' W X)^{-1}`, and the mean of `W` over the observations. Black-box:
    /// a step without any usable observation is `r(459)`.
    fn irls_wls_step(
        &self,
        eta: &[f64],
        mu: &[f64],
        cons_pos: Option<usize>,
        allow_rank_drop: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, f64), SessionError> {
        let p = self.p;
        let singular = || SessionError::runtime(430, "convergence not achieved");
        let (xtwx, xtwz, [sum_wt, sum_w]) = self.working_sums(eta, mu);
        if sum_w == 0.0 {
            let text = "no observation has a mean inside the range of the link";
            return Err(SessionError::runtime(459, text));
        }
        let mean_wt = sum_wt / sum_w;
        if let Some(blocks) = SparseInverse::of(&xtwx, p) {
            return Ok((blocks.times(&xtwz), blocks.cells(), mean_wt));
        }
        if let Some(inv) = invert_sym_scaled(&xtwx, p) {
            let b = crate::estimation::ml_common::mat_vec(&inv, &xtwz, p);
            return Ok((b, inv, mean_wt));
        }
        if !allow_rank_drop {
            return Err(singular());
        }
        let mut order: Vec<usize> = Vec::with_capacity(p);
        if let Some(cp) = cons_pos {
            order.push(cp);
        }
        for j in 0..p {
            if Some(j) != cons_pos {
                order.push(j);
            }
        }
        let mut kept: Vec<usize> = Vec::new();
        for j in order {
            if xtwx[j * p + j].abs() <= 1e-15 {
                continue;
            }
            kept.push(j);
            let k = kept.len();
            let mut sub = vec![0.0; k * k];
            for (r, &jr) in kept.iter().enumerate() {
                for (c, &jc) in kept.iter().enumerate() {
                    sub[r * k + c] = xtwx[jr * p + jc];
                }
            }
            if invert_sym_scaled(&sub, k).is_none() {
                kept.pop();
            }
        }
        if kept.is_empty() {
            return Ok((vec![0.0; p], vec![0.0; p * p], mean_wt));
        }
        let k = kept.len();
        let mut sub_a = vec![0.0; k * k];
        let mut sub_rhs = vec![0.0; k];
        for (r, &jr) in kept.iter().enumerate() {
            sub_rhs[r] = xtwz[jr];
            for (c, &jc) in kept.iter().enumerate() {
                sub_a[r * k + c] = xtwx[jr * p + jc];
            }
        }
        let inv = invert_sym_scaled(&sub_a, k).ok_or_else(singular)?;
        let sub_b = crate::estimation::ml_common::mat_vec(&inv, &sub_rhs, k);
        let mut full_b = vec![0.0; p];
        let mut full_inv = vec![0.0; p * p];
        for (r, &jr) in kept.iter().enumerate() {
            full_b[jr] = sub_b[r];
            for (c, &jc) in kept.iter().enumerate() {
                full_inv[jr * p + jc] = inv[r * k + c];
            }
        }
        Ok((full_b, full_inv, mean_wt))
    }

    /// The size of the outcome, for the links whose predictor grows with it. It is 1 for the others and
    /// for small outcomes.
    fn outcome_unit(&self) -> f64 {
        let grows = match self.link {
            Link::Identity => true,
            Link::Power(a) => a > 0.0,
            _ => false,
        };
        if !(grows && self.family.has_dispersion()) {
            return 1.0;
        }
        let squares = self.w.iter().zip(&self.y).map(|(w, y)| w * y * y);
        let size = (squares.sum::<f64>() / self.w.iter().sum::<f64>()).sqrt();
        // With a power of 2 the outcome over its unit has the same digits
        let unit = size.log2().floor().exp2();
        if unit > 1.0 && self.link.eta(unit, 1.0).powi(2).is_finite() {
            unit
        } else {
            1.0
        }
    }

    /// The dispersion of this family for an outcome of `unit`, as a multiple of that for one of 1.
    fn dispersion_unit(&self, unit: f64) -> f64 {
        unit * unit / self.family.variance(unit, 1.0).0
    }

    /// The inverse of the information at `b` over the dispersion `phi`, without the terms that the rest
    /// does not identify, and whether the unit of the outcome decided about them.
    ///
    /// Black-box: the limits for that hold for this matrix. GitHub #69: they have a fixed size, so Stata
    /// also drops terms because the outcome is counted in small units. Terms that are identified with
    /// the outcome in units of its own size stay, if `in_units`.
    fn swept_information(&self, b: &[f64], phi: f64, in_units: bool) -> (Bread, bool) {
        let scaled =
            |cells: &[f64], by: f64| -> Vec<f64> { cells.iter().map(|x| x * by).collect() };
        let information = scaled(&self.information(b, false), 1.0 / phi);
        // The rest identifies all terms then.
        if let Some(blocks) = SparseInverse::of(&information, self.p) {
            return (blocks.into(), false);
        }
        let (inverse, rank) = sym_invsym_pivoted(&information, self.p);
        let unit = if in_units && rank < self.p {
            self.link.eta(self.outcome_unit(), 1.0).powi(2)
        } else {
            1.0
        };
        if unit > 1.0 {
            let (wider, wider_rank) = sym_invsym_pivoted(&scaled(&information, unit), self.p);
            if wider_rank > rank {
                return (scaled(&wider, unit).into(), true);
            }
        }
        (inverse.into(), false)
    }

    /// The first weighted least-squares step, from means of the rows, and its numerical rank. Black-box:
    /// that is the rank of the inverse matrix behind it, for weights with a mean of 1. Rows where the
    /// link has no value are skipped, among them those without a mean, and with nothing else the
    /// result is `None`. Terms that the rest does not identify are left out, `_cons` (`cons_pos`) last.
    fn first_step(&self, means: &[f64], cons_pos: Option<usize>) -> Option<(Vec<f64>, usize)> {
        let (b, mut inverse, mean) = {
            let (eta, mu) = self.working_rows(means);
            self.irls_wls_step(&eta, &mu, cons_pos, true).ok()?
        };
        inverse.iter_mut().for_each(|x| *x *= mean);
        Some((b, sym_invsym_pivoted(&inverse, self.p).1))
    }

    /// The predictors that belong to the means `mu`, and these. Both are NaN where the link has no
    /// value.
    fn working_rows(&self, mu: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut eta = self.predictors(mu);
        let mut mu = mu.to_vec();
        for (eta, mu) in eta.iter_mut().zip(&mut mu) {
            if !eta.is_finite() {
                (*eta, *mu) = (f64::NAN, f64::NAN);
            }
        }
        (eta, mu)
    }

    /// Where `poisson` starts.
    ///
    /// Black-box Stata 19.5 (`iterate(0)`): least squares of `y/mean(y) - offset`, the constant moved
    /// so that the fitted total is right, then one Newton step unless that loses likelihood.
    fn poisson_start(&self, cons_pos: Option<usize>) -> Vec<f64> {
        let n = self.n();
        let total: f64 = self.w.iter().zip(&self.y).map(|(w, y)| w * y).sum();
        let step = |eta: &[f64], mu: &[f64]| {
            let step = self.irls_wls_step(eta, mu, cons_pos, true).ok()?;
            Some(step.0)
        };
        // Moves the constant of `b` to the right total.
        let level = |b: &mut [f64]| {
            if let Some(cons) = cons_pos {
                let [_, mu] = self.exponentials(b);
                let fitted: f64 = self.w.iter().zip(mu).map(|(w, mu)| w * mu).sum();
                b[cons] += (total / fitted).ln();
            }
        };

        let mean = total / self.w.iter().sum::<f64>();
        let least_squares = step(&vec![1.0; n], &vec![mean; n]).and_then(|mut b| {
            level(&mut b);
            let ll = self.loglik(&b);
            ll.is_finite().then_some((b, ll))
        });
        let Some((b, ll)) = least_squares else {
            let mut b = vec![0.0; self.p];
            if total > 0.0 {
                level(&mut b);
            }
            return b;
        };
        let [eta, mu] = self.exponentials(&b);
        let decisions = Decisions::default();
        let is_better = |next: &Vec<f64>| decisions.is_large_gain(self.loglik(next), ll, 0.0);
        let next = step(&eta, &mu).filter(is_better);
        next.unwrap_or(b)
    }

    /// The dispersion that this step leaves: squares around the means at `b`, each over the variance at
    /// its earlier mean. Black-box: the means at `b` do not count the offset. A row counts where that
    /// variance exists, also if the earlier mean is outside the range of the link; the gaussian one is 1
    /// even without a mean. `None` if nothing is left.
    fn first_dispersion(&self, means: &[f64], b: &[f64], df: f64) -> Option<f64> {
        let phi = self.squares_without_offset(b, means) / df;
        Some(phi).filter(|phi| phi.is_finite() && *phi != 0.0)
    }
}

/// Jacobi-preconditioned symmetric Cholesky inverse; returns `Some(inv)` iff `a` is strictly
/// positive definite (scale-invariant across `x ~ 1e-12..1e+12`, rejects indefinite/singular `a`).
fn cholesky_invert_scaled(a: &[f64], p: usize) -> Option<Vec<f64>> {
    if p == 0 {
        return Some(Vec::new());
    }
    if let Some(inverse) = SparseInverse::of(a, p) {
        return Some(inverse.cells());
    }
    let mut d = vec![0.0; p];
    for j in 0..p {
        let diag = a[j * p + j];
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        d[j] = diag.sqrt();
    }
    let mut c_mat = vec![0.0; p * p];
    for r in 0..p {
        for c in 0..p {
            let v = 0.5 * (a[r * p + c] + a[c * p + r]) / (d[r] * d[c]);
            if !v.is_finite() {
                return None;
            }
            c_mat[r * p + c] = v;
        }
    }
    let mut l = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut sum = c_mat[i * p + j];
            for k in 0..j {
                sum -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-13 {
                    return None;
                }
                l[i * p + j] = sum.sqrt();
            } else {
                l[i * p + j] = sum / l[j * p + j];
            }
        }
    }
    let mut linv = vec![0.0; p * p];
    for i in 0..p {
        linv[i * p + i] = 1.0 / l[i * p + i];
        for j in (0..i).rev() {
            let mut s = 0.0;
            for k in j..i {
                s += l[i * p + k] * linv[k * p + j];
            }
            linv[i * p + j] = -s / l[i * p + i];
        }
    }
    let mut inv = vec![0.0; p * p];
    for r in 0..p {
        for c in r..p {
            let mut s = 0.0;
            for k in c..p {
                s += linv[k * p + r] * linv[k * p + c];
            }
            let val = s / (d[r] * d[c]);
            if !val.is_finite() {
                return None;
            }
            inv[r * p + c] = val;
            inv[c * p + r] = val;
        }
    }
    Some(inv)
}

/// Invert a symmetric information matrix for GLM VCE:
/// - Strictly positive definite matrices use scale-invariant Cholesky.
/// - Non-PD / indefinite matrices fail closed (`None`, mapped to `r(507)`) when `strict_pd` is set
///   (`glm, irls vce(oim)`), or apply Stata's pivoted PSD `invsym` (`sym_invsym_pivoted`, zeroing
///   non-PD pivots so `e(V)` never has negative diagonal entries) under ML.
fn invert_info_pd_or_invsym(a: &[f64], p: usize, strict_pd: bool) -> Option<Bread> {
    if p == 0 {
        return Some(Vec::new().into());
    }
    if let Some(inverse) = SparseInverse::of(a, p) {
        return Some(inverse.into());
    }
    cholesky_invert_scaled(a, p)
        .or_else(|| (!strict_pd).then(|| sym_invsym_pivoted(a, p).0))
        .map(Bread::from)
}

/// Jacobi-preconditioned symmetric inverse for scale-invariant GLM solves (`x ~ 1e-8..1e+8`).
fn invert_sym_scaled(a: &[f64], p: usize) -> Option<Vec<f64>> {
    if p == 0 {
        return Some(Vec::new());
    }
    let mut d = vec![1.0; p];
    for j in 0..p {
        let diag = a[j * p + j].abs();
        if !diag.is_finite() {
            return None;
        }
        if diag > 0.0 {
            d[j] = diag.sqrt();
        }
    }
    let mut scaled = vec![0.0; p * p];
    for r in 0..p {
        for c in 0..p {
            scaled[r * p + c] = a[r * p + c] / (d[r] * d[c]);
        }
    }
    let inv_s = invert_sym(&scaled, p)?;
    let mut inv = vec![0.0; p * p];
    for r in 0..p {
        for c in 0..p {
            inv[r * p + c] = inv_s[r * p + c] / (d[r] * d[c]);
        }
    }
    Some(inv)
}

/// Trigamma function `psi'(x)` for `x > 0`, accurate to full IEEE 754 `f64` precision.
fn trigamma(mut x: f64) -> f64 {
    let mut sum = 0.0;
    while x < 12.0 {
        sum += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    sum + inv
        + 0.5 * inv2
        + inv * inv2 * (1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 / 30.0)))
}

/// Stirling remainder `R(x) = lnGamma(x) - ((x - 0.5) ln(x) - x + 0.5 ln(2*pi))` for `x >= 12`.
#[inline]
fn stirling_remainder(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
}

/// Numerically stable `lnGamma(y + m) - lnGamma(m) - y * ln(m)` for `y >= 0, m > 0`.
fn nb_ln_gamma_diff_scaled(y: f64, m: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    if y.fract() == 0.0 && y <= 500.0 {
        let yi = y as usize;
        let mut s = 0.0;
        for j in 0..yi {
            s += (j as f64 / m).ln_1p();
        }
        return s;
    }
    if m >= 12.0 {
        // Exact Stirling identity with zero catastrophic cancellation for all y > 0, m >= 12:
        // (m + y - 0.5) * ln(1 + y/m) - y + R(m + y) - R(m)
        let u = y / m;
        let main = if u < 1e-4 {
            let u2 = u * u;
            let f = u2 * (0.5 - u * (1.0 / 6.0 - u * (1.0 / 12.0 - u * (1.0 / 20.0 - u / 30.0))));
            m * f - 0.5 * u.ln_1p()
        } else {
            (m + y - 0.5) * u.ln_1p() - y
        };
        return main + (stirling_remainder(m + y) - stirling_remainder(m));
    }
    ln_gamma(y + m) - ln_gamma(m) - y * m.ln()
}

/// Numerically stable `psi(y + m) - psi(m)` for `y >= 0, m > 0`.
fn nb_digamma_diff(y: f64, m: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    if y.fract() == 0.0 && y <= 500.0 {
        let yi = y as usize;
        let mut s = 0.0;
        for j in 0..yi {
            s += 1.0 / (m + j as f64);
        }
        return s;
    }
    if m > 1e6 * y.max(1.0) {
        let y1 = y * (y - 1.0);
        let im = 1.0 / m;
        let im2 = im * im;
        return y * im - 0.5 * y1 * im2 + y1 * (2.0 * y - 1.0) * (im2 * im) / 6.0
            - 0.25 * (y1 * y1) * (im2 * im2);
    }
    digamma(y + m) - digamma(m)
}

/// Numerically stable `psi'(y + m) - psi'(m)` for `y >= 0, m > 0`.
fn nb_trigamma_diff(y: f64, m: f64) -> f64 {
    if y == 0.0 {
        return 0.0;
    }
    if y.fract() == 0.0 && y <= 500.0 {
        let yi = y as usize;
        let mut s = 0.0;
        for j in 0..yi {
            let d = m + j as f64;
            s -= 1.0 / (d * d);
        }
        return s;
    }
    if m > 1e6 * y.max(1.0) {
        let y1 = y * (y - 1.0);
        let im = 1.0 / m;
        let im2 = im * im;
        return -y * im2 + y1 * (im2 * im) - 0.5 * y1 * (2.0 * y - 1.0) * (im2 * im2)
            + (y1 * y1) * (im2 * im2 * im);
    }
    trigamma(y + m) - trigamma(m)
}

/// Estimate the NB2 ML dispersion parameter `alpha` (`e(a)`) for `glm, family(nbinomial ml)`,
/// matching Stata 19.5's `nbreg` ML pre-pass on the exact same `y`, `X`, `w`, and `offset`.
#[allow(clippy::too_many_arguments)]
fn estimate_nb_ml_alpha(
    x: &[f64],
    p: usize,
    y: &[f64],
    w: &[f64],
    off: &[f64],
    cons_pos: Option<usize>,
    max_iter: usize,
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<f64, SessionError> {
    // Fits are compared with each other here.
    let _cells = all_cells();
    let n = y.len();
    // Column-scale X for complete scale invariance (e.g. x ~ 1e-8 or x ~ 1e+8).
    let mut scales = vec![1.0; p];
    let sw: f64 = w.iter().sum();
    for j in 0..p {
        if Some(j) == cons_pos {
            continue;
        }
        let s2: f64 = (0..n).map(|i| w[i] * x[i * p + j].powi(2)).sum::<f64>() / sw.max(1e-30);
        let rms = s2.sqrt();
        if rms.is_finite() && rms > 1e-30 {
            scales[j] = rms;
        }
    }
    let mut x_scaled = vec![0.0; n * p];
    for i in 0..n {
        for j in 0..p {
            x_scaled[i * p + j] = x[i * p + j] / scales[j];
        }
    }

    let counts = Counts::new(y, threads);

    // Step 1: Poisson MLE on (y, x_scaled, w, off) for rock-solid starting values and
    // boundary comparison when the data are underdispersed (alpha -> 0).
    let pois_problem = GlmProblem {
        family: Family::Poisson,
        link: Link::Log,
        x: DesignRows::of(&x_scaled[..], n, p, threads),
        p,
        y: y.to_vec(),
        w: w.to_vec(),
        off: off.to_vec(),
        m: vec![1.0; n],
        limits: false,
        threads,
        refused: AtomicUsize::default(),
        known: Mutex::default(),
    };
    let mut pois_b0 = vec![0.0; p];
    if let Some(cp) = cons_pos {
        let num: f64 = (0..n).map(|i| w[i] * y[i]).sum();
        let den: f64 = (0..n).map(|i| w[i] * off[i].exp()).sum();
        if num > 0.0 && den > 0.0 {
            pois_b0[cp] = (num / den).ln();
        }
    }
    let pois_b = maximize(
        &LookAhead::new(&pois_problem),
        pois_b0,
        max_iter.max(200),
        cancel,
    )
    .map(|f| f.b)
    .unwrap_or_else(|_| vec![0.0; p]);

    // Cameron-Trivedi score test + MoM starting alpha.
    let mut score_num = 0.0;
    let mut mom_den = 0.0;
    let mut pois_ll = 0.0;
    let eta_at = pois_problem.eta(&pois_b);
    for start in (0..n).step_by(ROWS) {
        let rows = start..n.min(start + ROWS);
        let ln_factorial = counts.look_up(counts.ln_factorials(), &rows);
        let mut eta = [0.0; ROWS];
        (eta.iter_mut().zip(rows.clone())).for_each(|(eta, i)| *eta = eta_at(i));
        let mut mu = eta;
        vmath::exp(&mut mu[..rows.len()]);
        for (k, i) in rows.enumerate() {
            let (y, w, eta, mu) = (y[i], w[i], eta[k], mu[k]);
            score_num += w * ((y - mu).powi(2) - y);
            mom_den += w * mu * mu;
            pois_ll += w * ((if y > 0.0 { y * eta } else { 0.0 }) - mu - ln_factorial[k]);
        }
    }
    let alpha_mom = if mom_den > 0.0 && score_num > 0.0 {
        (score_num / mom_den).clamp(1e-4, 50.0)
    } else {
        0.1
    };

    let nb_prob = NbMlDispProblem {
        x_scaled: DesignRows::of(&x_scaled[..], n, p, threads),
        counts,
        w,
        off,
        px: p,
    };

    let mut init = pois_b.clone();
    init.push(alpha_mom.ln());
    let fit = maximize(&LookAhead::new(&nb_prob), init, max_iter.max(200), cancel);

    // If underdispersed or boundary-seeking, also probe a tiny-alpha start to verify whether
    // alpha -> 0 maximizes the likelihood.
    let mut best_theta: Option<(f64, f64)> = match fit {
        Ok(ref f) if f.derivs.ll.is_finite() => Some((f.derivs.ll, f.b[p])),
        _ => None,
    };
    if best_theta.is_none() || score_num <= 0.0 {
        for &probe_theta in &[-6.0_f64, -14.0, -23.0] {
            let mut probe = pois_b.clone();
            probe.push(probe_theta);
            let ll_p = nb_prob.loglik(&probe);
            if ll_p.is_finite() && best_theta.is_none_or(|(b_ll, _)| ll_p > b_ll) {
                best_theta = Some((ll_p, probe_theta));
            }
            if let Ok(f) = maximize(&LookAhead::new(&nb_prob), probe, max_iter.max(200), cancel)
                && f.derivs.ll.is_finite()
                && best_theta.is_none_or(|(b_ll, _)| f.derivs.ll > b_ll)
            {
                best_theta = Some((f.derivs.ll, f.b[p]));
            }
        }
    }

    let (best_ll, theta_hat) = best_theta
        .ok_or_else(|| SessionError::runtime(430, "nbinomial ML dispersion failed to converge"))?;
    // When the Poisson boundary strictly beats or ties the interior solution, clamp cleanly
    // at a small positive alpha (~1e-10, matching Stata's ~8.8e-11 boundary value).
    if best_ll <= pois_ll + 1e-12 && theta_hat < -15.0 {
        return Ok(1e-10);
    }
    let alpha = theta_hat.clamp(-23.0, 20.0).exp();
    Ok(alpha)
}

/// Format NB2 dispersion parameter `alpha` for `e(varfuncf) = "u+(...)u^2"` matching Stata 19.5:
/// rounded to 4 decimal places with Stata's `%g` leading-zero suppression (e.g. `0.5 -> ".5"`).
fn fmt_nb_varfuncf(alpha: f64) -> String {
    let rounded = (alpha * 10_000.0).round() / 10_000.0;
    if rounded == 0.0 {
        return "0".to_string();
    }
    let raw = format!("{rounded:.4}");
    let trimmed = raw.trim_end_matches('0').trim_end_matches('.');
    if let Some(rest) = trimmed.strip_prefix("0.") {
        format!(".{rest}")
    } else {
        trimmed.to_string()
    }
}

/// Exact per-observation score and Hessian weight (`w_oim` or `w_eim`) for `margins, vce(unconditional)`
/// after `glm`, supporting every GLM family (including `nbinomial`) and both ML (OIM) and IRLS (EIM/OIM).
pub(crate) fn glm_obs_score_and_info(
    e: &crate::session::ReturnStore,
    y: f64,
    eta: f64,
    m: f64,
) -> Option<(f64, f64)> {
    let m_text = e.get_macro("m").unwrap_or("1");
    let denom = match m_text.parse::<f64>() {
        Ok(v) => Denom::Const(v),
        Err(_) => Denom::Var(m_text.to_string()),
    };
    let family = match e.get_macro("varfunc") {
        Some("glim_v2") => Family::Binomial(denom),
        Some("glim_v3") => Family::Poisson,
        Some("glim_v4") => Family::Gamma,
        Some("glim_v5") => Family::IGaussian,
        Some("glim_v6") => {
            let alpha = e
                .get_macro("a")
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.0);
            let ml = matches!(
                e.get_scalar("nbml"),
                Some(crate::session::StataScalar::Float(v)) if *v != 0.0
            );
            Family::Nbinomial { alpha, ml }
        }
        _ => Family::Gaussian,
    };
    let power = match e.get_scalar("power") {
        Some(crate::session::StataScalar::Float(v)) => Some(*v),
        _ => None,
    };
    let link = posted_link(e.get_macro("link"), power);
    // Black-box Stata 19.5: after `irls` the variance leaves out the rows whose mean rounds to 0 or
    // 1. That is refused here.
    let is_irls = e.get_macro("opt") == Some("irls");
    // Its aweights also count the rows that perfect predictors took out, and Stata carries that scale
    // into this variance. `e(hac_lag)` still counts those rows, less 2.
    if is_irls && e.get_macro("wtype") == Some("aweight") {
        let rows: usize = e.get_macro("hac_lag")?.parse().ok()?;
        let kept = match e.get_scalar("N") {
            Some(crate::session::StataScalar::Float(v)) => *v,
            _ => return None,
        };
        if rows as f64 + 2.0 > kept.max(2.0) {
            return None;
        }
    }
    let (mu, eta) = if is_irls {
        (link.mu(eta, m), eta)
    } else {
        limited_mean(&family, link, eta, m)
    };
    if !family.mu_valid_for(y, mu, m) {
        return None;
    }
    let (v, dv) = family.variance(mu, m);
    let (g1, g2) = link.derivs_oim(mu, eta, m);
    let r = y - mu;
    let score = r / (v * g1);
    let w_eim = 1.0 / (v * g1 * g1);
    let has_oim = e.get_macro("oim") == Some("oim");
    let info_w = if is_irls && !has_oim {
        w_eim
    } else {
        w_eim + r * (dv * g1 + v * g2) / (v * v * g1 * g1 * g1)
    };
    if score.is_finite() && info_w.is_finite() {
        Some((score, info_w))
    } else {
        None
    }
}

/// The likelihood of `poisson` with the factorials of the outcome.
///
/// They are the same at every step, but `ltolerance()` is relative to the whole.
struct WholePoisson<'a, 'd> {
    problem: &'a GlmProblem<'d>,
    factorials: f64,
}

impl MlProblem for WholePoisson<'_, '_> {
    fn dim(&self) -> usize {
        self.problem.p
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.problem.loglik(b) - self.factorials
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let mut derivs = self.problem.derivs(b);
        derivs.ll -= self.factorials;
        derivs
    }
}

impl MlProblem for GlmProblem<'_> {
    fn dim(&self) -> usize {
        self.p
    }

    fn has_probabilities(&self) -> bool {
        matches!(self.family, Family::Binomial(_))
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.scaled_loglik(b, None)
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        self.scaled_derivs(b, None, None, false).ml
    }
}

/// The default starting mean of each row.
fn irls_init_mu(problem: &GlmProblem<'_>) -> impl Fn(usize) -> f64 {
    let is_outcome = matches!(
        (&problem.family, problem.link),
        (Family::Gaussian, Link::Identity)
    );
    let ybar = if is_outcome || matches!(problem.family, Family::Binomial(_)) {
        f64::NAN
    } else {
        let sw: f64 = problem.w.iter().sum();
        let products = problem.y.iter().zip(&problem.w).map(|(y, w)| y * w);
        products.sum::<f64>() / sw
    };
    move |i| {
        let y = problem.y[i];
        let m = problem.m[i];
        match problem.family {
            Family::Binomial(_) => m * (y + 0.5) / (m + 1.0),
            _ if is_outcome => y,
            _ => (y + ybar) / 2.0,
        }
    }
}

/// True iff at least one observation's default starting mean `mu0 = irls_init_mu(problem)` lies
/// inside the link and variance domain with finite, nonzero `V(mu0)` and `g'(mu0)`.
fn has_valid_default_start(problem: &GlmProblem<'_>) -> bool {
    let mu0 = irls_init_mu(problem);
    for (i, &m) in problem.m.iter().enumerate() {
        let v = mu0(i);
        let e = problem.link.eta(v, m);
        if !e.is_finite() {
            continue;
        }
        let (var, _) = problem.family.variance(v, m);
        let (g1, _) = problem.link.derivs(v, e, m);
        if var.is_finite() && var != 0.0 && g1.is_finite() && g1 != 0.0 {
            return true;
        }
    }
    false
}

/// The `technique()` list. Black-box Stata 19.5 takes a count of 0 for the default of 5.
fn technique_schedule(list: &str) -> TechniqueSchedule {
    let mut entries: Vec<(OptTechnique, usize)> = Vec::new();
    for token in list.split_whitespace() {
        let method = match token {
            "nr" => OptTechnique::Nr,
            "bfgs" => OptTechnique::Bfgs,
            "dfp" => OptTechnique::Dfp,
            "bhhh" => OptTechnique::Bhhh,
            count => {
                let count = parse_stata_float(count).filter(|&count| count >= 1.0);
                if let (Some(last), Some(count)) = (entries.last_mut(), count) {
                    last.1 = count as usize;
                }
                continue;
            }
        };
        entries.push((method, 5));
    }
    let text = list.to_owned();
    TechniqueSchedule { entries, text }
}

/// What Stata's `glm` hands to `ml`, black-box 19.5. The continuous families divide by a dispersion:
/// that of the first step ([`GlmProblem::first_dispersion`]; 1 after `from()`), and an evaluation with
/// the Hessian leaves its own for the next one. So `e(V)` and the gaussian likelihood lag one step
/// behind `e(phi)`.
struct MlEvaluator<'a, 'b> {
    problem: &'a GlmProblem<'b>,
    cancel: &'a crate::session::CancelToken,
    weight_kind: Option<WeightKind>,
    bhhh: bool,
    /// The degrees of freedom of the dispersion; `None` keeps `phi`.
    refresh: Option<f64>,
    phi: f64,
    /// The dispersions of the last evaluations with the Hessian, and with the gradient alone.
    used: f64,
    scored: f64,
    /// Of the gaussian family: observations, and what is left of them to the dispersion.
    gaussian: Option<(f64, f64)>,
    /// What the likelihood of the other families has in addition to that of `problem`.
    constant: f64,
    /// Whether [`GlmProblem::leaves_the_link`] at some point of the search.
    outside: bool,
    /// The derivatives at the end of a step, which `ml` asks for right after the likelihood there.
    /// `phi` changes only after them.
    ahead: Ahead<GlmDerivs>,
}

impl MlEvaluator<'_, '_> {
    /// The variance in the gaussian likelihood, which divides by the observations.
    fn variance(&self, phi: f64) -> f64 {
        match (self.gaussian, self.refresh) {
            (Some((n, left)), Some(_)) => phi * left / n,
            _ => phi,
        }
    }
}

impl OptEvaluator<SessionError> for MlEvaluator<'_, '_> {
    fn dim(&self) -> usize {
        self.problem.p
    }

    fn eval(&mut self, b: &[f64], todo: u8) -> Result<EvalOutput, SessionError> {
        let problem = self.problem;
        let phi = problem.family.has_dispersion().then_some(self.phi);
        let s2 = self.gaussian.map(|_| self.variance(self.phi));
        let with_pearson = self.refresh.is_some();
        let derivs = || {
            let derivs = problem.scaled_derivs(b, phi, s2, with_pearson);
            (derivs.ml.ll, derivs)
        };
        let (ll, derivs) = if todo > 0 {
            let (ll, derivs) = self.ahead.derivs(b, derivs);
            (ll, Some(derivs))
        } else {
            let alone = || problem.scaled_loglik(b, s2);
            (self.ahead.loglik(b, derivs, alone), None)
        };
        let value = ll + if s2.is_some() { 0.0 } else { self.constant };
        let mut out = EvalOutput {
            value: Some(value).filter(|value| value.is_finite() && self.phi.is_finite()),
            grad: None,
            hess: None,
            scores: None,
            opg: None,
        };
        // Black-box: a trial step without a likelihood is only a step too long. The slopes matter where
        // `ml` asks for the derivatives.
        if out.value.is_none() && todo > 0 {
            self.outside |= problem.leaves_the_link(b);
        }
        let Some(GlmDerivs { ml, pearson }) = derivs.filter(|_| out.value.is_some()) else {
            return Ok(out);
        };
        let over = |cells: Vec<f64>, by: f64| Some(cells.into_iter().map(|x| x / by).collect());
        out.grad = Some(ml.grad);
        if todo == 2 {
            out.hess = over(ml.neg_h, -self.phi);
            self.used = self.phi;
            if let Some(df) = self.refresh {
                // Black-box Stata 19.5: it passes through a macro. A huge one keeps 12 digits, which
                // decides whether a longer step still gains.
                let phi = pearson / df;
                self.phi = format_macro_number(phi).parse().unwrap_or(phi);
            }
            return Ok(out);
        }
        self.scored = self.phi;
        if self.bhhh {
            let square = self.weight_kind != Some(WeightKind::Frequency);
            let weights = self.problem.w.iter();
            let weights: Vec<f64> = weights.map(|w| if square { w * w } else { *w }).collect();
            let products = self.problem.scores(b).weighted_xtx(&weights);
            out.opg = over(products, self.phi * self.phi);
        }
        Ok(out)
    }

    fn has_grad(&self) -> bool {
        true
    }

    fn has_hess(&self) -> bool {
        true
    }

    fn has_scores(&self) -> bool {
        self.bhhh
    }

    fn check_cancel(&self) -> Result<(), SessionError> {
        self.cancel.check()
    }
}

/// The smallest mean of [`clamp_irls_mu`], and the least distance to all trials.
const LIMIT: f64 = 1e-8;

/// Clamp an IRLS predicted mean `mu_raw = g^{-1}(eta)` to the family's open domain matching
/// Stata 19.5 (`1e-8` boundary for positive/binomial families). A binomial mean that does not exist
/// goes to the upper limit. In other families it stays `None` and is skipped in that iteration's
/// deviance, Pearson and WLS sums.
#[inline]
fn clamp_irls_mu(family: &Family, mu_raw: f64, m: f64) -> Option<f64> {
    let mu_raw = match family {
        _ if mu_raw.is_finite() => mu_raw,
        Family::Binomial(_) => m,
        _ => return None,
    };
    match family {
        Family::Gaussian => Some(mu_raw),
        Family::Binomial(_) => {
            let hi = (m - LIMIT).max(LIMIT);
            Some(mu_raw.clamp(LIMIT, hi))
        }
        Family::Poisson | Family::Gamma | Family::IGaussian | Family::Nbinomial { .. } => {
            Some(mu_raw.max(LIMIT))
        }
    }
}

/// Mean of a row with `m` trials at the linear predictor `eta`, and the predictor that belongs to it.
///
/// Black-box Stata 19.5: `ml` holds the mean inside the limits of [`clamp_irls_mu`], whatever the link,
/// and takes the likelihood and its derivatives there. Rows without a mean have no likelihood.
#[inline]
fn limited_mean(family: &Family, link: Link, eta: f64, m: f64) -> (f64, f64) {
    let mu = link.mu(eta, m);
    match clamp_irls_mu(family, mu, m) {
        Some(limited) if limited != mu => (limited, link.eta(limited, m)),
        _ => (mu, eta),
    }
}

struct IrlsFit {
    b: Vec<f64>,
    ic: usize,
    hinv_last: Vec<f64>,
    dev: f64,
    pearson: f64,
    /// NaN for a row without a mean.
    mu_final: Vec<f64>,
}

/// Fit a GLM by Iteratively Reweighted Least Squares (Fisher scoring), matching Stata 19.5's
/// `glm, irls` algorithm:
/// - No step-halving; finite out-of-domain means are clamped at `1e-8` (while non-finite means
///   such as `eta <= 0` under `link(power -2)` are marked missing and skipped for that iteration).
/// - Working response `z_i = eta_i - off_i + (y_i - mu_i) g'(mu_i)` uses the unclamped `eta_i`
///   and clamped `mu_i`.
/// - `e(ic)` counts WLS solves; Gaussian + Identity converges on iteration 1 (even at `iterate(0)`),
///   all other models test `|D_k - D_{k-1}| <= ltol` starting at iteration 2.
/// - `e(V)` under `vce(eim)` uses the final WLS solve's `(X' W(mu_{k-1}) X)^{-1}`, and
///   `e(deviance_p)` uses `sum w_i (y_i - mu_k)^2 / V(mu_{k-1})`.
fn fit_irls(
    problem: &GlmProblem<'_>,
    cons_pos: Option<usize>,
    mu_init_opt: Option<&[f64]>,
    max_iter: usize,
    ltol: f64,
    cancel: &crate::session::CancelToken,
) -> Result<IrlsFit, SessionError> {
    let is_gaussian_identity =
        matches!(problem.family, Family::Gaussian) && matches!(problem.link, Link::Identity);
    if max_iter == 0 && !is_gaussian_identity {
        return Err(SessionError::runtime(430, "convergence not achieved"));
    }
    let (mut eta_prev, mut mu_prev) = match mu_init_opt {
        Some(means) => problem.working_rows(means),
        None => {
            let means: Vec<f64> = (0..problem.n()).map(irls_init_mu(problem)).collect();
            problem.working_rows(&means)
        }
    };

    let limit = if is_gaussian_identity { 1 } else { max_iter };
    let mut dev_prev = 0.0_f64;
    for ic in 1..=limit {
        cancel.check()?;
        let allow_rank_drop = ic == 1 && mu_init_opt.is_some();
        let (b_k, hinv_k, _) =
            problem.irls_wls_step(&eta_prev, &mu_prev, cons_pos, allow_rank_drop)?;
        let (eta_cur, mu_cur, dev_k, pearson_k) = problem.irls_pass(&b_k, &mu_prev);
        if !dev_k.is_finite() {
            return Err(SessionError::runtime(430, "convergence not achieved"));
        }
        if is_gaussian_identity || (ic > 1 && (dev_k - dev_prev).abs() <= ltol) {
            return Ok(IrlsFit {
                b: b_k,
                ic,
                hinv_last: hinv_k,
                dev: dev_k,
                pearson: pearson_k,
                mu_final: mu_cur,
            });
        }
        dev_prev = dev_k;
        eta_prev = eta_cur;
        mu_prev = mu_cur;
    }
    Err(SessionError::runtime(430, "convergence not achieved"))
}

// ---------------------------------------------------------------------------------------------
// Option parsing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Scale {
    Default,
    X2,
    Dev,
    Fixed(f64),
}

struct GlmOpts {
    family: Family,
    link: Option<Link>,
    offset: Option<String>,
    exposure: Option<String>,
    noconstant: bool,
    asis: bool,
    vce: Option<VceSpec>,
    technique: Technique,
    scale: Scale,
    irls: bool,
    ml_explicit: bool,
    ltol: f64,
    /// Tolerances and the method for singular Hessians of `ml`.
    ml: OptConfig,
    /// `link(power 1)`: fitted as `identity`, but not as a linear model that needs no step.
    power_link: bool,
    max_iter: usize,
    max_iter_explicit: bool,
    level: f64,
    from_spec: Option<String>,
    mu_var: Option<String>,
    init_var: Option<String>,
    constraints: Option<String>,
    eform: bool,
    noheader: bool,
    notable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ParsedFloat {
    Finite(f64),
    Overflow,
    Invalid,
}

/// Parse a Stata numeric literal, accepting Fortran-style `d`/`D` exponents (e.g. `1d-3`) and
/// distinguishing numeric overflow (e.g. `1d500` → `r(127)`) from invalid syntax (`r(198)`).
fn parse_stata_float_checked(raw: &str) -> ParsedFloat {
    let s = raw.trim();
    if s.is_empty() {
        return ParsedFloat::Invalid;
    }
    let has_digit = s.bytes().any(|b| b.is_ascii_digit());
    let classify = |v: f64| {
        if v.is_finite() {
            ParsedFloat::Finite(v)
        } else if v.is_infinite() && has_digit {
            ParsedFloat::Overflow
        } else {
            ParsedFloat::Invalid
        }
    };
    if let Ok(v) = s.parse::<f64>() {
        return classify(v);
    }
    if s.contains(['d', 'D']) {
        let replaced = s.replace(['d', 'D'], "e");
        if let Ok(v) = replaced.parse::<f64>() {
            return classify(v);
        }
    }
    ParsedFloat::Invalid
}

/// Parse a finite Stata numeric literal, accepting Fortran-style `d`/`D` exponents (e.g. `1d-3`).
pub(crate) fn parse_stata_float(raw: &str) -> Option<f64> {
    match parse_stata_float_checked(raw) {
        ParsedFloat::Finite(v) => Some(v),
        ParsedFloat::Overflow | ParsedFloat::Invalid => None,
    }
}

fn parse_family(arg: &str) -> Result<Family, SessionError> {
    let toks: Vec<&str> = arg.split_whitespace().collect();
    let Some(first) = toks.first() else {
        return Err(SessionError::syntax("family() requires a distribution"));
    };
    let lower = first.to_ascii_lowercase();
    if abbrev(&lower, "nbinomial", 2) {
        return match toks.as_slice() {
            [_] => Ok(Family::Nbinomial {
                alpha: 1.0,
                ml: false,
            }),
            [_, second] if *second == "ml" => Ok(Family::Nbinomial {
                alpha: 1.0,
                ml: true,
            }),
            [_, second] => {
                let k: f64 = parse_stata_float(second).ok_or_else(|| {
                    SessionError::runtime(7, format!("'{second}' found where number expected"))
                })?;
                if !k.is_finite() || k <= 0.0 {
                    return Err(SessionError::runtime(198, format!("family({arg}) invalid")));
                }
                Ok(Family::Nbinomial {
                    alpha: k,
                    ml: false,
                })
            }
            _ => Err(SessionError::runtime(198, format!("family({arg}) invalid"))),
        };
    }
    let fam = if abbrev(&lower, "gaussian", 2) || abbrev(&lower, "normal", 1) {
        Family::Gaussian
    } else if abbrev(&lower, "binomial", 1) || abbrev(&lower, "bernoulli", 2) {
        let denom = match toks.get(1) {
            None => Denom::Const(1.0),
            Some(t) => match parse_stata_float(t) {
                Some(v) if v < 1.0 => {
                    return Err(SessionError::runtime(198, format!("family({arg}) invalid")));
                }
                Some(v) => Denom::Const(v),
                None => Denom::Var((*t).to_string()),
            },
        };
        return Ok(Family::Binomial(denom));
    } else if abbrev(&lower, "poisson", 1) {
        Family::Poisson
    } else if abbrev(&lower, "gamma", 2) {
        Family::Gamma
    } else if abbrev(&lower, "igaussian", 2) || abbrev(&lower, "inormal", 3) {
        Family::IGaussian
    } else {
        return Err(SessionError::syntax(format!("unknown family() {first}")));
    };
    if toks.len() > 1 {
        return Err(SessionError::syntax(format!("family({arg}) invalid")));
    }
    Ok(fam)
}

fn parse_link(arg: &str) -> Result<Link, SessionError> {
    let toks: Vec<&str> = arg.split_whitespace().collect();
    let Some(first) = toks.first() else {
        return Err(SessionError::syntax("link() requires a link function"));
    };
    let lower = first.to_ascii_lowercase();
    let link = if abbrev(&lower, "identity", 1) {
        Link::Identity
    } else if lower == "log" {
        Link::Log
    } else if abbrev(&lower, "logit", 4) {
        Link::Logit
    } else if abbrev(&lower, "probit", 1) {
        Link::Probit
    } else if abbrev(&lower, "cloglog", 1) {
        Link::Cloglog
    } else if abbrev(&lower, "loglog", 4) {
        Link::Loglog
    } else if abbrev(&lower, "reciprocal", 3) {
        Link::Power(-1.0)
    } else if abbrev(&lower, "power", 3) {
        let raw = toks.get(1).copied().unwrap_or("1");
        let a: f64 = parse_stata_float(raw)
            .ok_or_else(|| SessionError::syntax(format!("link(power {raw}) invalid")))?;
        return Ok(if a == 1.0 {
            Link::Identity
        } else if a == 0.0 {
            Link::Log
        } else {
            Link::Power(a)
        });
    } else if lower == "logc" || abbrev(&lower, "opower", 2) || abbrev(&lower, "nbinomial", 2) {
        return Err(SessionError::not_implemented(format!(
            "glm, link({arg}) is not implemented"
        )));
    } else {
        return Err(SessionError::syntax(format!("unknown link() {first}")));
    };
    if toks.len() > 1 {
        return Err(SessionError::syntax(format!("link({arg}) invalid")));
    }
    Ok(link)
}

fn normalize_glm_stripe_name(name: &str) -> String {
    name.split('#')
        .map(|part| {
            let Some((op, var)) = part.split_once('.') else {
                return part.to_string();
            };
            let op_low = op.to_ascii_lowercase();
            if op_low == "o" {
                return var.to_string();
            }
            if op_low == "co" {
                return format!("c.{var}");
            }
            // Strip `b`, `bn`, `o` base/omitted markers from factor level prefixes (e.g. `1b.g`, `2o.g`).
            let digits_end = op_low
                .bytes()
                .take_while(|b| b.is_ascii_digit() || *b == b'-')
                .count();
            if digits_end > 0 {
                let suffix = &op_low[digits_end..];
                if suffix.bytes().all(|b| matches!(b, b'b' | b'n' | b'o')) {
                    return format!("{}.{var}", &op[..digits_end]);
                }
            }
            part.to_string()
        })
        .collect::<Vec<_>>()
        .join("#")
}

fn parse_glm_from(
    session: &StataSession,
    raw: &str,
    all_cols: &[FittedColumnSpec],
    kept_cols: &[usize],
    mut start: Vec<f64>,
) -> Result<Vec<f64>, SessionError> {
    let (main, subopts) = split_options(raw);
    let mut copy = false;
    let mut skip = false;
    for tok in subopts.split_whitespace() {
        let lower = tok.to_ascii_lowercase();
        if lower == "copy" {
            copy = true;
        } else if lower == "skip" {
            skip = true;
        } else {
            return Err(SessionError::syntax(format!(
                "from(): invalid suboption `{tok}`"
            )));
        }
    }
    let main = main.trim();
    if main.is_empty() {
        return Err(SessionError::syntax("from() requires initial values"));
    }
    let active_names: Vec<(&str, &str, String)> = kept_cols
        .iter()
        .map(|&idx| {
            let (eq, name) = &all_cols[idx].stripe;
            (eq.as_str(), name.as_str(), normalize_glm_stripe_name(name))
        })
        .collect();
    let all_names: Vec<(&str, &str, String)> = all_cols
        .iter()
        .map(|col| {
            let (eq, name) = &col.stripe;
            (eq.as_str(), name.as_str(), normalize_glm_stripe_name(name))
        })
        .collect();
    let matches_stripe =
        |eq: &str, nm: &str, want_eq: Option<&str>, want_nm: &str, want_norm: &str, norm: &str| {
            (nm == want_nm || norm == want_norm)
                && want_eq.is_none_or(|weq| weq.is_empty() || eq == weq)
        };

    // Case 1: `name=value` (possibly `eq:name=value`) pairs.
    if main.contains('=') {
        let mut rest = main;
        let mut assigned_any = false;
        // Start from zeros when explicit `name=val` entries are given so unspecified
        // parameters don't keep an unrelated IRLS start.
        start.fill(0.0);
        while !rest.is_empty() {
            let eq_pos = rest
                .find('=')
                .ok_or_else(|| SessionError::syntax(format!("from(): invalid spec `{main}`")))?;
            let lhs = rest[..eq_pos].trim();
            let after_eq = rest[eq_pos + 1..].trim_start();
            // Value runs until whitespace (or comma).
            let val_end = after_eq
                .find(|c: char| c.is_whitespace() || c == ',')
                .unwrap_or(after_eq.len());
            let val_tok = &after_eq[..val_end];
            let val: f64 = val_tok
                .parse()
                .map_err(|_| SessionError::syntax(format!("from(): invalid number `{val_tok}`")))?;
            let (want_eq, want_name) = match lhs.split_once(':') {
                Some((eq, nm)) => (Some(eq.trim()), nm.trim()),
                None => (None, lhs),
            };
            let want_norm = normalize_glm_stripe_name(want_name);
            let pos = active_names.iter().position(|(eq, nm, norm)| {
                matches_stripe(eq, nm, want_eq, want_name, &want_norm, norm)
            });
            match pos {
                Some(idx) => {
                    start[idx] = val;
                    assigned_any = true;
                }
                None if all_names.iter().any(|(eq, nm, norm)| {
                    matches_stripe(eq, nm, want_eq, want_name, &want_norm, norm)
                }) =>
                {
                    assigned_any = true;
                }
                None if skip => {}
                None => {
                    return Err(SessionError::runtime(
                        111,
                        format!("from(): parameter `{lhs}` not found"),
                    ));
                }
            }
            rest = after_eq[val_end..].trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        }
        if !assigned_any && !skip {
            return Err(SessionError::syntax("from(): no initial values parsed"));
        }
        return Ok(start);
    }

    // Case 2: single matrix name.
    let toks: Vec<&str> = main.split_whitespace().collect();
    if toks.len() == 1
        && let Some(mat) = session.matrix(toks[0])
    {
        if copy {
            let flat: Vec<f64> = mat
                .values
                .iter()
                .map(|c| match c {
                    crate::session::MatrixCell::Finite(v) => *v,
                    crate::session::MatrixCell::Missing(_) => 0.0,
                })
                .collect();
            if flat.len() != all_cols.len() {
                return Err(SessionError::runtime(
                    503,
                    "from(): matrix dimension mismatch",
                ));
            }
            return Ok(kept_cols.iter().map(|&idx| flat[idx]).collect());
        }
        if !(mat.rows == 1 || mat.cols == 1) {
            return Err(SessionError::runtime(
                503,
                "from(): initial value matrix must be a vector",
            ));
        }
        start.fill(0.0);
        let is_row = mat.rows == 1;
        let stripes = if is_row {
            &mat.col_stripes
        } else {
            &mat.row_stripes
        };
        let len = if is_row { mat.cols } else { mat.rows };
        for i in 0..len {
            let val = match mat.values[i] {
                crate::session::MatrixCell::Finite(v) => v,
                crate::session::MatrixCell::Missing(_) => continue,
            };
            let (eq, nm) = stripes
                .get(i)
                .map(|(e, n)| (e.as_str(), n.as_str()))
                .unwrap_or(("", ""));
            let want_eq = if eq.is_empty() { None } else { Some(eq) };
            let want_norm = normalize_glm_stripe_name(nm);
            if let Some(idx) = active_names.iter().position(|(aeq, anm, anorm)| {
                matches_stripe(aeq, anm, want_eq, nm, &want_norm, anorm)
            }) {
                start[idx] = val;
            } else if all_names
                .iter()
                .any(|(aeq, anm, anorm)| matches_stripe(aeq, anm, want_eq, nm, &want_norm, anorm))
            {
                // Base or omitted model stripe (e.g. `1b.g`, `o.x3`, `1b.g#co.x`) — valid warm-start entry.
            } else if !skip && !nm.is_empty() {
                return Err(SessionError::runtime(
                    111,
                    format!("from(): parameter {nm} not found"),
                ));
            }
        }
        return Ok(start);
    }

    // Case 3: positional numeric list (`from(0.1 -10, copy)`).
    if copy {
        let vals: Result<Vec<f64>, _> = toks.iter().map(|t| t.parse::<f64>()).collect();
        let vals = vals.map_err(|_| {
            SessionError::syntax(format!("from(): invalid initial value list `{main}`"))
        })?;
        if vals.len() != all_cols.len() {
            return Err(SessionError::runtime(
                503,
                "from(): wrong number of initial values",
            ));
        }
        return Ok(kept_cols.iter().map(|&idx| vals[idx]).collect());
    }
    Err(SessionError::syntax(format!(
        "from(): unrecognized initial value specification `{raw}`"
    )))
}

/// Display flags accepted on both `glm` estimation and `glm` replay, with Stata 19.5 minimum
/// abbreviations (case-sensitive).
fn is_glm_display_flag(name: &str) -> bool {
    abbrev(name, "nocnsreport", 6)
        || abbrev(name, "noomitted", 6)
        || abbrev(name, "noemptycells", 7)
        || abbrev(name, "baselevels", 4)
        || abbrev(name, "allbaselevels", 7)
        || abbrev(name, "nofvlabel", 7)
        || abbrev(name, "nopvalues", 4)
        || abbrev(name, "coeflegend", 5)
        || matches!(name, "noci" | "selegend" | "vsquish")
}

fn parse_glm_opts(cmd: &str, opts_raw: &str, default_level: f64) -> Result<GlmOpts, SessionError> {
    let is_glm = cmd == "glm";
    let mut out = GlmOpts {
        family: if is_glm {
            Family::Gaussian
        } else {
            Family::Poisson
        },
        link: if is_glm { None } else { Some(Link::Log) },
        offset: None,
        exposure: None,
        noconstant: false,
        asis: false,
        vce: None,
        technique: Technique::default(),
        scale: Scale::Default,
        irls: false,
        ml_explicit: false,
        ltol: 1e-6,
        ml: OptConfig {
            sweeps: sweep_many_by_rows,
            ..OptConfig::default()
        },
        power_link: false,
        max_iter: 16_000,
        max_iter_explicit: false,
        level: default_level,
        from_spec: None,
        mu_var: None,
        init_var: None,
        constraints: None,
        eform: false,
        noheader: false,
        notable: false,
    };
    let mut vce_builder = crate::estimation::VceOptionBuilder::<VceSpec, String>::default();
    let mut seen_family = false;
    let mut seen_link = false;
    let mut seen_scale = false;
    let mut ltol_count = 0usize;
    let mut iter_count = 0usize;
    let mut seen_tol = false;
    let mut seen_nrtol = false;
    let mut seen_gtol = false;
    let mut seen_qtol = false;
    let mut seen_mu = false;
    let mut seen_init = false;
    let mut ml_only_opt: Option<String> = None;
    let mut neg_ml_tol: Option<String> = None;
    let mut nbml_disallowed_opt: Option<String> = None;
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let name = if is_glm {
            opt.name.as_str()
        } else {
            lower.as_str()
        };
        let arg = opt.arg.as_deref();
        if is_glm && abbrev(name, "family", 1) && arg.is_some() {
            if seen_family {
                return Err(SessionError::runtime(
                    198,
                    "option family() may not be specified more than once",
                ));
            }
            seen_family = true;
            out.family = parse_family(arg.unwrap_or(""))?;
        } else if is_glm && abbrev(name, "link", 1) && arg.is_some() {
            if seen_link {
                return Err(SessionError::runtime(
                    198,
                    "option link() may not be specified more than once",
                ));
            }
            seen_link = true;
            let raw = arg.unwrap_or("");
            out.link = Some(parse_link(raw)?);
            out.power_link = raw.trim().to_ascii_lowercase().starts_with("pow");
        } else if (abbrev(name, "exposure", 1) || (is_glm && abbrev(name, "lnoffset", 5)))
            && arg.is_some()
        {
            let trimmed = arg.unwrap_or("").trim();
            if !trimmed.is_empty() {
                if out.exposure.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "only one of exposure() or lnoffset() can be specified",
                    ));
                }
                out.exposure = Some(trimmed.to_string());
            }
        } else if abbrev(name, "offset", 3) && arg.is_some() {
            let trimmed = arg.unwrap_or("").trim();
            if !trimmed.is_empty() {
                out.offset = Some(trimmed.to_string());
            }
        } else if abbrev(name, "noconstant", 5) && arg.is_none() {
            out.noconstant = true;
        } else if is_glm && name == "asis" && arg.is_none() {
            out.asis = true;
        } else if name == "vce" {
            let a = arg.ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            let a_trim = a.trim();
            if a_trim.is_empty() {
                continue;
            }
            if is_glm && abbrev(&a_trim.to_ascii_lowercase(), "unbiased", 3) {
                return Err(SessionError::not_implemented(
                    "glm, vce(unbiased) is not implemented",
                ));
            }
            let v = parse_vce(a)?;
            match v {
                VceSpec::Oim | VceSpec::Robust | VceSpec::Cluster(_) | VceSpec::Opg => {
                    vce_builder.set_vce(v)?;
                }
                VceSpec::Eim if is_glm => vce_builder.set_vce(v)?,
                VceSpec::Hac { .. } if is_glm => {
                    return Err(SessionError::not_implemented(
                        "glm, vce(hac ...) is not implemented",
                    ));
                }
                _ => {
                    return Err(SessionError::runtime(
                        198,
                        format!("vce({}) not allowed", arg.unwrap_or("")),
                    ));
                }
            }
        } else if abbrev(name, "robust", 1) && arg.is_none() {
            vce_builder.set_robust()?;
        } else if abbrev(name, "cluster", 2) && arg.is_some() {
            let trimmed = arg.unwrap_or("").trim();
            if !trimmed.is_empty() {
                vce_builder.set_cluster(trimmed.to_string())?;
            }
        } else if is_glm && name == "irls" && arg.is_none() {
            if out.irls {
                return Err(SessionError::runtime(
                    198,
                    "option irls may not be specified more than once",
                ));
            }
            out.irls = true;
        } else if is_glm && name == "ml" && arg.is_none() {
            if out.ml_explicit {
                return Err(SessionError::runtime(
                    198,
                    "option ml may not be specified more than once",
                ));
            }
            out.ml_explicit = true;
        } else if is_glm && abbrev(name, "scale", 2) && arg.is_some() {
            if seen_scale {
                return Err(SessionError::runtime(
                    198,
                    "option scale() may not be specified more than once",
                ));
            }
            seen_scale = true;
            let a = arg.unwrap_or("").trim().to_ascii_lowercase();
            if a.is_empty() {
                continue;
            }
            out.scale = if a == "x2" {
                Scale::X2
            } else if a == "dev" {
                Scale::Dev
            } else {
                let v: f64 = parse_stata_float(&a)
                    .ok_or_else(|| SessionError::syntax(format!("scale({a}) invalid")))?;
                if v <= 0.0 {
                    return Err(SessionError::syntax(format!("scale({a}) invalid")));
                }
                Scale::Fixed(v)
            };
        } else if is_glm && abbrev(name, "ltolerance", 4) {
            ltol_count += 1;
            let raw = arg
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "ltolerance() requires a number"))?;
            let v = parse_stata_float(raw)
                .ok_or_else(|| SessionError::runtime(198, format!("ltolerance({raw}) invalid")))?;
            if v >= 1.0 || (v < 0.0 && v != -1.0) {
                return Err(SessionError::runtime(
                    198,
                    format!("ltolerance({raw}) invalid"),
                ));
            }
            if v != -1.0 {
                (out.ltol, out.ml.vtol) = (v, v);
            }
        } else if abbrev(name, "iterate", 4) {
            iter_count += 1;
            out.max_iter = parse_iterate(arg)?;
            out.max_iter_explicit = true;
        } else if crate::estimation::result::is_level_option(name) {
            if is_glm && arg.is_some_and(|a| a.trim().is_empty()) {
                continue;
            }
            out.level = crate::estimation::result::parse_level_option(arg)?;
        } else if is_glm && abbrev(name, "eform", 2) {
            if arg.is_some_and(|a| !a.trim().is_empty()) {
                return Err(SessionError::runtime(198, "option eform() not allowed"));
            }
            out.eform = true;
        } else if (is_glm && abbrev(name, "noheader", 6) && arg.is_none())
            || (!is_glm && abbrev(name, "noheader", 5))
        {
            out.noheader = true;
        } else if name == "nocoef"
            || (is_glm && (name == "notable" || name == "nodisplay") && arg.is_none())
            || (!is_glm && abbrev(name, "notable", 5))
        {
            out.notable = true;
        } else if is_glm
            && (abbrev(name, "nonrtolerance", 7)
                || abbrev(name, "showtolerance", 7)
                || abbrev(name, "shownrtolerance", 6)
                || abbrev(name, "difficult", 3)
                || abbrev(name, "gradient", 4)
                || abbrev(name, "hessian", 4)
                || name == "showstep"
                || name == "tr")
        {
            if arg.is_some() {
                return Err(SessionError::runtime(
                    198,
                    format!("option {}() not allowed", opt.name),
                ));
            }
            if abbrev(name, "showtolerance", 7) {
                nbml_disallowed_opt = Some(opt.name.clone());
            } else if abbrev(name, "nonrtolerance", 7) {
                out.ml.ignore_nrtol = true;
            } else if abbrev(name, "difficult", 3) {
                out.ml.singular_h = SingularHMethod::Hybrid;
            }
            ml_only_opt = Some(opt.name.clone());
        } else if is_glm
            && (abbrev(name, "tolerance", 3)
                || abbrev(name, "nrtolerance", 5)
                || abbrev(name, "gtolerance", 4)
                || abbrev(name, "qtolerance", 4))
        {
            let is_qtol = abbrev(name, "qtolerance", 4);
            let seen = if abbrev(name, "tolerance", 3) {
                &mut seen_tol
            } else if abbrev(name, "nrtolerance", 5) {
                &mut seen_nrtol
            } else if abbrev(name, "gtolerance", 4) {
                &mut seen_gtol
            } else {
                &mut seen_qtol
            };
            if *seen {
                return Err(SessionError::runtime(
                    198,
                    format!("option {}() may not be specified more than once", opt.name),
                ));
            }
            *seen = true;
            let raw = arg
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    SessionError::runtime(198, format!("{}() requires a number", opt.name))
                })?;
            let v = match parse_stata_float_checked(raw) {
                ParsedFloat::Finite(v) => v,
                ParsedFloat::Overflow => {
                    return Err(SessionError::runtime(
                        127,
                        format!("{}({raw}) out of range", opt.name),
                    ));
                }
                ParsedFloat::Invalid => {
                    return Err(SessionError::runtime(
                        198,
                        format!("{}({raw}) invalid", opt.name),
                    ));
                }
            };
            // Black-box Stata 19.5: `-1` is the default sentinel for all ML tolerance options
            // (accepted under both ML and IRLS, and for `qtol(-1)` under `nbinomial ml`).
            if v != -1.0 {
                if abbrev(name, "tolerance", 3) {
                    out.ml.ptol = v;
                } else if abbrev(name, "nrtolerance", 5) {
                    out.ml.nrtol = v;
                }
                ml_only_opt = Some(opt.name.clone());
                if v < 0.0 {
                    neg_ml_tol = Some(opt.name.clone());
                } else if is_qtol {
                    nbml_disallowed_opt = Some(opt.name.clone());
                }
            }
        } else if abbrev(name, "technique", 4) {
            out.technique.set(arg)?;
            if arg.is_some_and(|a| a.trim().is_empty()) {
                continue;
            }
            ml_only_opt = Some(opt.name.clone());
        } else if (is_glm
            && ((abbrev(name, "trace", 3)
                || abbrev(name, "nolog", 4)
                || abbrev(name, "log", 2)
                || is_glm_display_flag(name)
                || matches!(name, "nolrtest" | "nodots"))
                && arg.is_none()
                || matches!(
                    name,
                    "cformat" | "pformat" | "sformat" | "fvwrap" | "fvwrapon"
                ) && arg.is_some()))
            || (!is_glm && ((cmd == "poisson" && name == "irr") || is_ignorable_ml_option(name)))
        {
            out.eform |= !is_glm && name == "irr" && arg.is_none();
        } else if name == "from" {
            let trimmed = arg.map(str::trim).unwrap_or("");
            if is_glm && arg.is_some() && trimmed.is_empty() {
                continue;
            }
            if trimmed.is_empty() {
                return Err(SessionError::syntax("from() requires an argument"));
            }
            out.from_spec = Some(trimmed.to_string());
        } else if is_glm && name == "mu" && arg.is_some() {
            if seen_mu {
                return Err(SessionError::runtime(
                    198,
                    "option mu() may not be specified more than once",
                ));
            }
            seen_mu = true;
            let trimmed = arg.unwrap_or("").trim();
            if !trimmed.is_empty() {
                out.mu_var = Some(trimmed.to_string());
            }
        } else if is_glm && abbrev(name, "init", 3) && arg.is_some() {
            if seen_init {
                return Err(SessionError::runtime(
                    198,
                    "option init() may not be specified more than once",
                ));
            }
            seen_init = true;
            let trimmed = arg.unwrap_or("").trim();
            if !trimmed.is_empty() {
                out.init_var = Some(trimmed.to_string());
            }
        } else if !is_glm && is_constraints(name, arg, &mut out.constraints)? {
        } else if is_glm && abbrev(name, "constraints", 1)
            || abbrev(name, "collinear", 3)
            || (!is_glm && (name == "init" || name == "mu"))
            || (!is_glm && abbrev(name, "lnoffset", 3))
            || abbrev(name, "disp", 4)
            || (!is_glm && name == "asis")
            || name == "fisher"
            || name == "search"
        {
            return Err(SessionError::not_implemented(format!(
                "{cmd} option {} is not implemented",
                opt.name
            )));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    out.vce = vce_builder.finish(|| VceSpec::Robust, VceSpec::Cluster);
    if out.irls && out.ml_explicit {
        return Err(SessionError::runtime(
            198,
            "options ml and irls may not be combined",
        ));
    }
    if out.irls
        && let Some(bad) = ml_only_opt
    {
        return Err(SessionError::option_not_allowed(&bad));
    }
    let nbml = matches!(out.family, Family::Nbinomial { ml: true, .. });
    if (out.irls || nbml) && ltol_count > 1 {
        return Err(SessionError::runtime(
            198,
            "option ltolerance() may not be specified more than once",
        ));
    }
    if out.irls && iter_count > 1 {
        return Err(SessionError::runtime(
            198,
            "option iterate() may not be specified more than once",
        ));
    }
    if nbml && let Some(bad) = nbml_disallowed_opt.or_else(|| neg_ml_tol.clone()) {
        return Err(SessionError::option_not_allowed(&bad));
    }
    if let Some(bad) = neg_ml_tol {
        return Err(SessionError::runtime(
            125,
            format!("{bad}() must be nonnegative"),
        ));
    }
    if matches!(out.scale, Scale::Dev) && !out.irls {
        return Err(SessionError::runtime(
            198,
            "scale(dev) requires the irls option",
        ));
    }
    if out.irls && out.from_spec.is_some() {
        return Err(SessionError::runtime(
            198,
            "option from() not allowed with irls",
        ));
    }
    if out.offset.is_some() && out.exposure.is_some() {
        return Err(SessionError::syntax(
            "only one of offset() or exposure() can be specified",
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Estimation
// ---------------------------------------------------------------------------------------------

/// Execute `poisson depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_poisson(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    settle(session, |session| run_poisson(session, rest))
}

fn run_poisson(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            exec_glm_inner(session, rest, "poisson")
        })
    })
}

/// Execute `glm depvar [indepvars] [if] [in] [weight] [, options]`.
pub fn exec_glm(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    settle(session, |session| run_glm(session, rest))
}

fn run_glm(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
        with_ts_columns(session, true, |session| {
            exec_glm_inner(session, rest, "glm")
        })
    })
}

fn resolve_single_glm_var(session: &StataSession, raw_spec: &str) -> Result<String, SessionError> {
    let toks: Vec<&str> = raw_spec.split_whitespace().collect();
    for tok in &toks {
        if tok.parse::<f64>().is_ok()
            || matches!(*tok, "byte" | "int" | "long" | "float" | "double" | "strL")
            || (tok.starts_with("str")
                && tok.len() > 3
                && tok[3..].chars().all(|c| c.is_ascii_digit()))
        {
            return Err(SessionError::runtime(
                101,
                format!("{raw_spec} invalid varname"),
            ));
        }
    }
    let mut expanded: Vec<String> = Vec::new();
    for tok in toks {
        if tok.contains(['*', '?', '~', '-']) {
            expanded.extend(expand_varlist(
                session,
                tok,
                VarlistRules {
                    ts: false,
                    fv: false,
                },
            )?);
        } else {
            expanded.push(resolve_var_abbrev(session, tok)?);
        }
    }
    if expanded.is_empty() {
        return Err(SessionError::runtime(
            111,
            format!("variable {raw_spec} not found"),
        ));
    }
    if expanded.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    Ok(expanded.into_iter().next().unwrap())
}

/// Whether `test` holds for `variable` in all the data, also outside the sample. A missing value fails.
fn in_all_rows(session: &StataSession, variable: &str, test: impl Fn(f64) -> bool) -> bool {
    let data = session.dataset();
    data.variable(variable).is_some_and(|variable| {
        (0..data.n_obs()).all(|row| {
            matches!(variable.data().get_num(row), Some(StataNum::Finite(value)) if test(value))
        })
    })
}

/// The rows that perfect predictors take out of the sample of `glm`: outcome, weight, offset and
/// the columns of the design.
#[derive(Default)]
struct DroppedRows {
    y: Vec<f64>,
    w: Vec<f64>,
    offset: Vec<f64>,
    columns: Vec<Vec<f64>>,
}

impl DroppedRows {
    /// What these rows add to the deviance and to the Pearson statistic.
    ///
    /// Black-box Stata 19.5: `glm` still counts them in both, with the fitted mean inside the limits of
    /// [`clamp_irls_mu`], or with the upper limit where the mean is missing, as always under `irls`.
    fn fit_statistics(
        &self,
        family: &Family,
        link: Link,
        b: Option<(&[f64], &[usize])>,
    ) -> [f64; 2] {
        let mut sums = [0.0; 2];
        for (row, &y) in self.y.iter().enumerate() {
            let mu = b.and_then(|(b, cols)| {
                let terms = b.iter().zip(cols).map(|(b, &c)| b * self.columns[c][row]);
                let eta = self.offset[row] + terms.sum::<f64>();
                clamp_irls_mu(family, link.mu(eta, 1.0), 1.0)
            });
            let mu = mu.unwrap_or(1.0 - 1e-8);
            let variance = family.variance(mu, 1.0).0;
            sums[0] += self.w[row] * family.deviance(y, mu, 1.0);
            sums[1] += self.w[row] * (y - mu) * (y - mu) / variance;
        }
        sums
    }
}

/// Take the perfect predictors out of a model with one trial per row, together with the rows that
/// they explain, as `logit` does.
///
/// Black-box Stata 19.5: `glm` leaves the same rows and terms out as `logit` for every link, but
/// `predict` later fills those rows too. So the terms are marked like collinear ones.
fn drop_perfect_predictors(
    session: &StataSession,
    md: &mut ModelData,
    offset: &mut Vec<f64>,
) -> Result<DroppedRows, SessionError> {
    let success: Vec<bool> = md.y.iter().map(|&y| y != 0.0).collect();
    if success.iter().all(|&s| s == success[0]) {
        return Err(SessionError::runtime(2000, "outcome does not vary"));
    }
    let design = &mut md.expanded;
    let terms = design.spec.n_cols() - usize::from(design.spec.include_constant);
    let mut waiting: Vec<usize> = (0..terms)
        .filter(|&c| !design.spec.columns[c].is_empty && !design.spec.columns[c].is_duplicate)
        .collect();
    // Base levels and terms with `o.` are screened as well, and their fitted columns are all zero.
    let unfitted = build_omitted_screen_cols(session, &md.sample, design, &waiting);
    let mut alive = vec![true; success.len()];
    loop {
        let before = waiting.len();
        let mut passed = Vec::with_capacity(before);
        for c in waiting {
            let column = unfitted.get(&c).unwrap_or(&design.full_columns[c]);
            let Some((mixed, _)) = screen_column_float32(column, &success, &alive)? else {
                passed.push(c);
                continue;
            };
            for (row, &x) in alive.iter_mut().zip(column) {
                *row &= f64::from(x as f32) == mixed;
            }
            design.spec.mark_collinear_omitted(c);
        }
        waiting = passed;
        if waiting.len() == before {
            break;
        }
    }
    if alive.iter().all(|&row| row) {
        return Ok(DroppedRows::default());
    }
    // Keep the rows that are left in `values`, and return the others.
    let split = |values: &mut Vec<f64>| {
        let mut rows = alive.iter();
        let mut dropped = Vec::new();
        values.retain(|&value| {
            let stays = rows.next() == Some(&true);
            if !stays {
                dropped.push(value);
            }
            stays
        });
        dropped
    };
    let dropped = DroppedRows {
        y: split(&mut md.y),
        w: split(&mut md.w),
        offset: split(offset),
        columns: design.full_columns.iter_mut().map(split).collect(),
    };
    design.n_rows = md.y.len();
    let kept = md.sample.kept_rows().iter().zip(&alive);
    let kept = kept.filter(|(_, row)| **row).map(|(&i, _)| i).collect();
    md.sample = SampleIndexMap::from_kept_rows(md.sample.original_n_obs(), kept);
    Ok(dropped)
}

#[allow(clippy::too_many_lines)]
fn exec_glm_inner(session: &mut StataSession, rest: &str, cmd: &str) -> Result<(), SessionError> {
    let is_glm = cmd == "glm";
    let (main_raw, opts_raw) = split_options(rest);
    if is_glm && main_raw.trim().is_empty() {
        let Some(est) = session.active_estimation().cloned() else {
            return Err(SessionError::runtime(301, "last estimates not found"));
        };
        if est.cmd != "glm" {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        let mut level = crate::runtime::ado_spine::confidence_level(session);
        let mut display = DisplayOptions::default();
        for opt in split_option_tokens(opts_raw) {
            let name = opt.name.as_str();
            let arg = opt.arg.as_deref();
            if name == "eform" {
                if arg.is_some_and(|a| !a.trim().is_empty()) {
                    return Err(SessionError::runtime(198, "option eform() not allowed"));
                }
                display.eform = true;
            } else if crate::estimation::result::is_level_option(name) {
                level = crate::estimation::result::parse_level_option(arg)?;
            } else if abbrev(name, "noheader", 6) && arg.is_none() {
                display.noheader = true;
            } else if name == "notable" && arg.is_none() {
                display.notable = true;
            } else if (is_glm_display_flag(name) && arg.is_none())
                || (matches!(
                    name,
                    "cformat" | "pformat" | "sformat" | "fvwrap" | "fvwrapon"
                ) && arg.is_some())
            {
            } else {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
        return est.replay_display_as(session, "glm", level, display);
    }
    let default_level = if is_glm {
        crate::runtime::ado_spine::confidence_level(session)
    } else {
        crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL
    };
    let mut opts = parse_glm_opts(cmd, opts_raw, default_level)?;
    // `glm` reads its own.
    let tolerances = if is_glm {
        MlTolerances::DEFAULT
    } else {
        MlTolerances::from_options(opts_raw)?
    };
    // Black-box Stata 19.5: without `iterate()` the limit is `c(maxiter)`. There `ml` stops with return
    // code 0 (a row that contradicts the model can keep it going for ever), and `irls` with r(430).
    if is_glm && !opts.max_iter_explicit {
        let limit = session.set_options().get("maxiter");
        let limit = limit.and_then(|s| s.trim().parse().ok());
        opts.max_iter = limit.unwrap_or(300);
    }
    if let Some(o) = opts.offset.as_deref() {
        opts.offset = Some(resolve_single_glm_var(session, o)?);
    }
    if let Some(e) = opts.exposure.as_deref() {
        opts.exposure = Some(resolve_single_glm_var(session, e)?);
    }
    let mut family = opts.family.clone();
    if let Family::Binomial(Denom::Var(ref v)) = family {
        family = Family::Binomial(Denom::Var(resolve_single_glm_var(session, v)?));
    }
    let link = opts.link.unwrap_or_else(|| family.default_link());
    let mut extra_numeric = Vec::new();
    if let Some(o) = &opts.offset {
        extra_numeric.push(o.clone());
    }
    if let Some(e) = &opts.exposure {
        extra_numeric.push(e.clone());
    }
    if let Family::Binomial(Denom::Var(v)) = &family {
        extra_numeric.push(v.clone());
    }
    let mut extra_any = Vec::new();
    if let Some(VceSpec::Cluster(cv)) = &opts.vce {
        extra_any.push(cv.clone());
    }
    let nb_ml_mode = matches!(family, Family::Nbinomial { ml: true, .. });
    let allowed: &[WeightKind] = if is_glm && !nb_ml_mode {
        &[
            WeightKind::Frequency,
            WeightKind::Analytic,
            WeightKind::Probability,
            WeightKind::Importance,
        ]
    } else {
        &[
            WeightKind::Frequency,
            WeightKind::Probability,
            WeightKind::Importance,
        ]
    };
    let mut md = build_model_data(
        session,
        main_raw,
        &ModelDataSpec {
            eq_is_depvar: !opts.irls,
            include_constant: !opts.noconstant,
            extra_numeric: &extra_numeric,
            extra_any: &extra_any,
            allowed_weights: allowed,
            deferred_weights: &[],
            has_depvar: true,
        },
    )?;
    if md.expanded.spec.n_cols() == 0 {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let weight_kind = md.sample.weight_kind();
    // Under `technique(bhhh)` the variance of the optimizer is OPG, and `glm` reads `vce(oim)` as it.
    let optimizer_vce = opts.technique.vce(None, weight_kind);
    if is_glm && optimizer_vce.is_some() && opts.vce == Some(VceSpec::Oim) {
        opts.vce = None;
    }
    let explicit_vce = opts.vce.is_some();
    let is_pw = weight_kind == Some(WeightKind::Probability);
    if is_glm
        && matches!(opts.vce, Some(VceSpec::Opg))
        && matches!(
            weight_kind,
            Some(WeightKind::Probability | WeightKind::Analytic | WeightKind::Importance)
        )
    {
        return Err(SessionError::runtime(
            198,
            "vce(opg) not allowed with weights",
        ));
    }
    if !is_glm && is_pw && matches!(opts.vce, Some(VceSpec::Oim | VceSpec::Eim | VceSpec::Opg)) {
        return Err(SessionError::runtime(
            198,
            "pweight not allowed with this vce()",
        ));
    }
    let vce = match (is_pw, opts.vce.clone().or(optimizer_vce.clone()), opts.irls) {
        (true, None, _) => VceSpec::Robust,
        (_, Some(v), _) => v,
        (false, None, true) => VceSpec::Eim,
        (false, None, false) => VceSpec::Oim,
    };
    // Black-box Stata 19.5: explicit vce(robust|cluster|opg) may not be combined with scale().
    // (Implicit robust from [pw] allows scale(): ignored under irls, scales V under ML.)
    if !matches!(opts.scale, Scale::Default)
        && explicit_vce
        && matches!(vce, VceSpec::Robust | VceSpec::Cluster(_) | VceSpec::Opg)
    {
        return Err(SessionError::runtime(
            198,
            "scale() may not be combined with vce(robust|cluster|opg)",
        ));
    }
    // Black-box Stata 19.5: only a linear model is solved by its starting values, and takes no step.
    let starts_at_solution = is_glm
        && matches!((&family, link), (Family::Gaussian, Link::Identity))
        && !opts.power_link
        && opts.from_spec.is_none()
        && extra_numeric.is_empty();
    let n = md.sample.n_kept();
    let mut off_vals: Vec<f64> = match (&opts.offset, &opts.exposure) {
        (Some(o), _) => kept_values(session, o, &md.sample)?,
        (None, Some(e)) => {
            let v = kept_values(session, e, &md.sample)?;
            if v.iter().any(|&x| x <= 0.0) {
                return Err(SessionError::runtime(
                    459,
                    format!("{e} has nonpositive values"),
                ));
            }
            v.iter().map(|x| x.ln()).collect()
        }
        (None, None) => vec![0.0; n],
    };
    let mut m_vals: Vec<f64> = match &family {
        Family::Binomial(Denom::Const(c)) => vec![*c; n],
        Family::Binomial(Denom::Var(v)) => kept_values(session, v, &md.sample)?,
        _ => vec![1.0; n],
    };
    // Outcome domain checks. Black-box Stata 19.5: `family(gamma)` takes every outcome, and
    // `family(igaussian)` zeros too, for which `ml` then finds no likelihood (r(1400)).
    for (&y, &m_i) in md.y.iter().zip(&m_vals).take(n) {
        match &family {
            Family::Poisson if y < 0.0 && !is_glm => {
                return Err(SessionError::runtime(
                    459,
                    format!("{} must be greater than or equal to zero", md.depvar),
                ));
            }
            Family::Nbinomial { ml: true, .. } if y < 0.0 => {
                return Err(SessionError::runtime(
                    459,
                    format!("{} must be greater than or equal to zero", md.depvar),
                ));
            }
            Family::Poisson | Family::IGaussian | Family::Nbinomial { ml: false, .. }
                if y < 0.0 =>
            {
                return Err(SessionError::runtime(
                    499,
                    format!("{} has values outside the family's domain", md.depvar),
                ));
            }
            Family::Binomial(_) if y < 0.0 || y > m_i || m_i <= 0.0 => {
                return Err(SessionError::runtime(
                    459,
                    format!("{} has values outside the family's domain", md.depvar),
                ));
            }
            _ => {}
        }
    }
    if matches!(family, Family::Nbinomial { .. }) {
        if md.y.iter().take(n).all(|&y| y == 0.0) {
            let rc = if nb_ml_mode {
                498
            } else {
                session.clear_estimation();
                459
            };
            return Err(SessionError::runtime(
                rc,
                format!("{} is always zero", md.depvar),
            ));
        }
        if matches!(link, Link::Logit | Link::Probit | Link::Cloglog)
            && md.y.iter().take(n).any(|&y| y > 1.0)
        {
            return Err(SessionError::runtime(
                459,
                format!("{} has values outside the link's domain", md.depvar),
            ));
        }
    }
    let zeros = matches!(family, Family::IGaussian) && md.y.contains(&0.0);
    if zeros && link.is_share() && !opts.irls {
        return Err(outside_the_link(&md.depvar));
    }
    // Black-box Stata 19.5: a variable counts as one trial only if it is 1 in all the data.
    let one_trial = match &family {
        Family::Binomial(Denom::Const(trials)) => *trials == 1.0,
        Family::Binomial(Denom::Var(trials)) => in_all_rows(session, trials, |m| m == 1.0),
        _ => false,
    };
    if opts.asis && !one_trial {
        return Err(SessionError::option_not_allowed("asis"));
    }
    let mut dropped = DroppedRows::default();
    let screens = one_trial && (opts.asis || session.version_num() >= 11.0);
    if screens && md.y.iter().all(|&y| y == 0.0 || y == 1.0) {
        let screened = drop_perfect_predictors(session, &mut md, &mut off_vals);
        // The coefficient would be infinite, and the number depends on the last step of Stata.
        if opts.asis && !screened.as_ref().is_ok_and(|rows| rows.y.is_empty()) {
            let form = "glm, asis with a term that predicts the outcome perfectly";
            return Err(SessionError::not_implemented(form));
        }
        dropped = screened.inspect_err(|_| session.clear_estimation())?;
        m_vals.truncate(md.y.len());
    }
    if !opts.irls && !dropped.y.is_empty() && vce == VceSpec::Eim {
        session.clear_estimation();
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    let n = md.sample.n_kept();
    // `[aw]` are normalised to sum to the number of observations. Black-box Stata 19.5: `irls` and
    // the deviance still count the rows that perfect predictors took out.
    let mut recount = 1.0;
    if weight_kind == Some(WeightKind::Analytic) {
        let kept: f64 = md.w.iter().sum();
        let all = (n + dropped.w.len()) as f64 / (kept + dropped.w.iter().sum::<f64>());
        let f = if opts.irls { all } else { n as f64 / kept };
        recount = all / f;
        for w in md.w.iter_mut().chain(&mut dropped.w) {
            *w *= f;
        }
    }
    let rows: Vec<usize> = (0..n).collect();
    let cols =
        screen_collinear_with_threads(&mut md.expanded, &rows, &md.w, false, session.processors());
    let p = cols.len();
    let cons_pos = md
        .expanded
        .spec
        .include_constant
        .then(|| {
            cols.iter()
                .position(|&c| c == md.expanded.spec.n_cols() - 1)
        })
        .flatten();
    let cancel = session.cancel_token().clone();
    if nb_ml_mode {
        let alpha_hat = estimate_nb_ml_alpha(
            &gather_x(&md.expanded, &rows, &cols),
            p,
            &md.y,
            &md.w,
            &off_vals,
            cons_pos,
            opts.max_iter,
            likelihood_threads(n, session),
            &cancel,
        )?;
        family = Family::Nbinomial {
            alpha: alpha_hat,
            ml: true,
        };
    }
    let threads = likelihood_threads(n, session);
    let problem = GlmProblem {
        family: family.clone(),
        link,
        x: DesignRows::gather_with_threads(&md.expanded, &rows, &cols, threads),
        p,
        y: md.y.clone(),
        w: md.w.clone(),
        off: off_vals.clone(),
        m: m_vals.clone(),
        limits: is_glm,
        threads,
        refused: AtomicUsize::default(),
        known: Mutex::default(),
    };
    let stripes = md.expanded.spec.stripes();
    let constraints = opts.constraints.as_deref();
    let restricted = Restricted::read(session, cmd, constraints, &stripes, &cols)?;
    // The steps of `glm` have no `Decisions`: they have to find the last digits as they always were.
    let cells = is_glm.then(all_cells);
    // Optional `mu(varname)` / `init(varname)` starting mean estimates. Matches Stata 19.5:
    // - resolves single numeric variable (abbreviations/wildcards allowed; numeric/type token ->
    //   r(101); >1 var -> r(103); string var -> r(109); missing var -> r(111)),
    // - validates weighted mean of non-missing in-sample values against link domain (all-missing
    //   or out-of-domain mean -> r(459)),
    // - runs one initial WLS step over the in-sample rows that are finite and valid in the link
    //   and variance domain (0 valid rows -> r(459)), keeping all `N` rows for subsequent IRLS/ML.
    let resolved_mu_var: Option<String> = match (opts.mu_var.as_deref(), opts.init_var.as_deref()) {
        (Some(m), Some(i)) => {
            let vm = resolve_single_glm_var(session, m)?;
            let vi = resolve_single_glm_var(session, i)?;
            if vm != vi {
                return Err(SessionError::runtime(
                    198,
                    "options mu() and init() may not be combined",
                ));
            }
            Some(vm)
        }
        (Some(m), None) => Some(resolve_single_glm_var(session, m)?),
        (None, Some(i)) => Some(resolve_single_glm_var(session, i)?),
        (None, None) => None,
    };
    type FirstStep = (Vec<f64>, usize);
    // A NaN is a row without a value
    let (mu_init_opt, mu_init_b0): (Option<Vec<f64>>, Option<FirstStep>) =
        if let Some(vname) = resolved_mu_var.as_deref() {
            let var = session
                .dataset()
                .variable(vname)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
            if var.storage_type().is_string() {
                return Err(SessionError::runtime(109, "type mismatch"));
            }
            let mut mu_opt = vec![f64::NAN; n];
            // The weights of the first step: of all rows, and of those with a value of the link
            let (mut all, mut kept) = (0.0, 0.0);
            for (i, &ds_row) in md.sample.kept_rows().iter().enumerate() {
                if let Some(StataNum::Finite(v)) = var.data().get_num(ds_row) {
                    mu_opt[i] = v;
                    let (variance, _) = family.variance(v, m_vals[i]);
                    let eta = link.eta(v, m_vals[i]);
                    let (slope, _) = link.derivs(v, eta, m_vals[i]);
                    let weight = md.w[i] / (variance * slope * slope);
                    if weight.is_finite() {
                        all += weight;
                        kept += if eta.is_finite() { weight } else { 0.0 };
                    }
                }
            }
            // Black-box: means outside the range of the family, whose weights can be negative, are fine
            // unless the rows without a value of the link turn the sum around.
            if all <= 0.0 && kept > 0.0 {
                let text = format!("{vname} has too many values outside the range of the link");
                return Err(SessionError::runtime(459, text));
            }
            let b0 = problem.first_step(&mu_opt, cons_pos).ok_or_else(|| {
                SessionError::runtime(459, format!("{vname} has no valid starting values"))
            })?;
            (Some(mu_opt), Some(b0))
        } else {
            (None, None)
        };
    if is_glm
        && mu_init_opt.is_none()
        && opts.from_spec.is_none()
        && !has_valid_default_start(&problem)
    {
        session.clear_estimation();
        return Err(SessionError::runtime(
            459,
            format!("{} has values outside the link's domain", md.depvar),
        ));
    }
    // The degrees of freedom of the dispersion that the starting values leave to `ml`: those left by the
    // numerical rank of the first step.
    let mut start_rank = p;
    // After `ml` the dispersion in `e(V)`, the variance in the gaussian likelihood, and `e(phi)` where
    // it is not the final one.
    let mut ml_dispersion = None;
    let mut failed = None;
    // Whether the steps lost terms to the units of the outcome and found no maximum
    let mut stopped = false;
    let (b, ic_iters, converged, irls_fit) = if opts.irls {
        session.clear_estimation();
        let fit = fit_irls(
            &problem,
            cons_pos,
            mu_init_opt.as_deref(),
            opts.max_iter,
            opts.ltol,
            &cancel,
        )?;
        let b_irls = fit.b.clone();
        let ic = fit.ic;
        (b_irls, ic, true, Some(fit))
    } else {
        let init_mu = || -> Vec<f64> { (0..n).map(irls_init_mu(&problem)).collect() };
        let default_b0 = if cmd == "poisson" {
            problem.poisson_start(cons_pos)
        } else {
            if let Some((b0, rank)) = mu_init_b0 {
                start_rank = rank;
                // Respect user-supplied `mu()` / `init()` starting values directly (if infeasible,
                // let `maximize` report `r(1400)` rather than overriding with an invented start).
                b0
            } else {
                // Black-box Stata 19.5: `ml` starts after one step, also if that throws rows out of the
                // domain of the link. More of them can leave an outlying row at the limit of its
                // mean, where the likelihood is flat.
                // One step meets an outcome that never varies to the last digit.
                let level = cons_pos.filter(|_| {
                    let same = md.y.iter().all(|&y| y == md.y[0]);
                    same && family.has_dispersion() && off_vals.iter().all(|&off| off == 0.0)
                });
                match problem.first_step(&init_mu(), cons_pos) {
                    Some((mut b, rank)) => {
                        start_rank = rank;
                        if let Some(cp) = level {
                            b.fill(0.0);
                            b[cp] = link.eta(md.y[0], 1.0);
                        }
                        b
                    }
                    None => vec![0.0; p],
                }
            }
        };
        let b0 = if let Some(from_raw) = opts.from_spec.as_deref() {
            parse_glm_from(
                session,
                from_raw,
                &md.expanded.spec.columns,
                &cols,
                default_b0,
            )?
        } else {
            default_b0
        };
        // Black-box Stata 19.5: when the likelihood of `glm` fails, the results from before stay.
        if !is_glm {
            session.clear_estimation();
        }
        let n_eff = effective_n(&md.w, &rows, weight_kind);
        let first_phi = || {
            let means = mu_init_opt.clone().unwrap_or_else(init_mu);
            problem.first_dispersion(&means, &b0, n_eff - start_rank as f64)
        };
        if p == 0 && family.has_dispersion() {
            // Black-box: without a parameter the dispersion of the start stays, also if it is 0, and the
            // gaussian likelihood counts one degree of freedom less.
            let (phi, s2) = match opts.scale {
                Scale::Fixed(v) => (v, v),
                _ => {
                    let phi = first_phi().unwrap_or(0.0);
                    (phi, phi * (n_eff - 1.0) / n_eff)
                }
            };
            ml_dispersion = Some((phi, s2, Some(phi)));
        }
        let factorials = |y: &[f64]| -> f64 {
            let products = md.w.iter().zip(ln_factorials(y));
            products.map(|(w, ln_factorial)| w * ln_factorial).sum()
        };
        let poisson = WholePoisson {
            problem: &problem,
            factorials: if is_glm { 0.0 } else { factorials(&md.y) },
        };
        let whole: &dyn MlProblem = if is_glm { &problem } else { &poisson };
        let whole = LookAhead::new(whole);
        let fit = match &restricted {
            Some(r) => r.maximize(&whole, &b0, true, opts.max_iter, &cancel)?,
            None if !is_glm || p == 0 => {
                maximize_as_ml(&whole, b0.clone(), opts.max_iter, &tolerances, &cancel)?
            }
            None => {
                let left = n_eff - p as f64;
                let gaussian = matches!(family, Family::Gaussian);
                let schedule = technique_schedule(opts.technique.name());
                let refresh = (family.has_dispersion() && !matches!(opts.scale, Scale::Fixed(_)))
                    .then_some(left);
                let mut config = opts.ml.clone();
                (config.schedule, config.max_iter) = (schedule, opts.max_iter);
                if starts_at_solution {
                    config.max_iter = 0;
                }
                // The fit from `b0` and the dispersion `phi`, and what the evaluator then knows
                let search =
                    |problem: &GlmProblem<'_>, b0: &[f64], phi: f64, config: &OptConfig| {
                        // The constant of the likelihood is the same at every mean. At those of a far start
                        // both sums would be huge, and their difference noise.
                        let near = |(&y, &m): (&f64, &f64)| match family {
                            Family::Binomial(_) => m / 2.0,
                            _ if y > 0.0 => y,
                            _ => 1.0,
                        };
                        let mus: Vec<f64> = problem.y.iter().zip(&m_vals).map(near).collect();
                        let mut evaluator = MlEvaluator {
                            problem,
                            cancel: &cancel,
                            weight_kind,
                            bhhh: config.schedule.uses_bhhh(),
                            refresh,
                            phi,
                            used: 1.0,
                            scored: 1.0,
                            gaussian: gaussian.then_some((n_eff, left)),
                            constant: problem.family_loglik(&mus, 1.0) - problem.total_at(&mus),
                            outside: false,
                            ahead: Ahead::default(),
                        };
                        let fit = optimize_derivative(&mut evaluator, b0, config);
                        (fit, [evaluator.used, evaluator.scored], evaluator.outside)
                    };
                let phi = match opts.scale {
                    Scale::Fixed(v) if family.has_dispersion() => v,
                    _ if refresh.is_some() && opts.from_spec.is_none() => {
                        let infeasible =
                            || SessionError::runtime(1400, "initial values not feasible");
                        first_phi().ok_or_else(infeasible)?
                    }
                    _ => 1.0,
                };
                let mut found = search(&problem, &b0, phi, &config);
                // GitHub #69: the steps meet the limits of `swept_information` too, and stop anywhere.
                // Newton steps that converged with all terms are right.
                let sound =
                    |fit: &OptResult| fit.error_code == 0 && fit.converged && !config.ignore_nrtol;
                stopped = found.0.as_ref().is_ok_and(|fit| {
                    !starts_at_solution
                        && (problem.swept_information(&fit.params, found.1[0], true).1
                            || !sound(fit) && problem.swept_information(&b0, phi, true).1)
                });
                if stopped {
                    // The same model for the outcome in units of its own size
                    let unit = problem.outcome_unit();
                    let of_b = link.eta(unit, 1.0);
                    let over = |cells: &[f64], by: f64| cells.iter().map(|x| x / by).collect();
                    let natural = GlmProblem {
                        family: family.clone(),
                        link,
                        x: DesignRows::gather_with_threads(&md.expanded, &rows, &cols, threads),
                        p,
                        y: over(&md.y, unit),
                        w: md.w.clone(),
                        off: over(&off_vals, of_b),
                        m: m_vals.clone(),
                        limits: is_glm,
                        threads,
                        refused: AtomicUsize::default(),
                        known: Mutex::default(),
                    };
                    let b0: Vec<f64> = over(&b0, of_b);
                    let from_1 = refresh.is_some() && opts.from_spec.is_some();
                    let of_phi = problem.dispersion_unit(unit);
                    let start = if from_1 { 1.0 } else { phi / of_phi };
                    // Only a maximum may count, so `nonrtolerance` does not hold here
                    let strict = OptConfig {
                        ignore_nrtol: false,
                        ..config.clone()
                    };
                    let (fit, phis, outside) = search(&natural, &b0, start, &strict);
                    cancel.check()?;
                    if let Ok(mut fit) = fit {
                        // The limits of the means have a fixed size as well
                        let within = |(a, b): (&f64, &f64)| (a * unit - b).abs() <= 1e-6 * b.abs();
                        let (_, small) = natural.fit_statistics(&fit.params);
                        fit.params.iter_mut().for_each(|x| *x *= of_b);
                        let ([_, pearson], large) = problem.fit_statistics(&fit.params);
                        let same = small.iter().zip(&large).all(within);
                        // The dispersion of Newton steps lags as in smaller units. That of the others
                        // depends on the steps, and the 1 of `from()` has no unit.
                        let newton = |(step, _): &(OptTechnique, usize)| *step == OptTechnique::Nr;
                        let lags = config.schedule.entries.iter().all(newton)
                            && !(from_1 && phis[0] == 1.0);
                        let phis = match refresh {
                            Some(left) if !lags => [pearson / left; 2],
                            _ => phis.map(|phi| phi * of_phi),
                        };
                        // An exact fit has none, and nor has one without degrees of freedom
                        let known = phis.iter().all(|&phi| phi.is_finite() && phi > 0.0);
                        if same && known && fit.error_code == 0 && fit.converged {
                            (found, stopped) = ((Ok(fit), phis, outside), false);
                        }
                    }
                }
                let (fit, [used, scored], outside) = found;
                if outside {
                    return Err(outside_the_link(&md.depvar));
                }
                let fit = fit?;
                failed = (fit.error_code != 0)
                    .then(|| SessionError::runtime(fit.return_code, fit.error_text));
                // Only `bhhh` stops without a look at the Hessian, unless `vce()` needs one. Then the scores
                // tell the variance, and the dispersion is that of the last look, if there was one.
                let sandwich = is_pw || matches!(vce, VceSpec::Robust | VceSpec::Cluster(_));
                let outer = optimizer_vce.is_some() && !sandwich;
                let phi = if outer { scored } else { used };
                let kept = (outer && !fit.converged).then_some(used);
                let variance = match refresh {
                    Some(left) if gaussian => phi * left / n_eff,
                    _ => phi,
                };
                ml_dispersion = Some((phi, variance, kept));
                MlFit {
                    derivs: MlDerivs {
                        ll: fit.value,
                        grad: fit.grad,
                        neg_h: Vec::new(),
                    },
                    b: fit.params,
                    converged: fit.converged || starts_at_solution,
                    iterations: fit.iterations,
                }
            }
        };
        if problem.leaves_the_link(&fit.b) {
            return Err(outside_the_link(&md.depvar));
        }
        if let Some(error) = failed {
            return Err(error);
        }
        // What fails from here on, such as `vce(eim)` with r(504), leaves no results.
        session.clear_estimation();
        (fit.b, fit.iterations, fit.converged || p == 0, None)
    };
    drop(cells);

    // Fit statistics.
    let (dev, pearson, mus) = if let Some(ref fit) = irls_fit {
        (fit.dev, fit.pearson, Vec::new())
    } else {
        let ([dev, pearson], mus) = problem.fit_statistics(&b);
        (dev, pearson, mus)
    };
    let n_eff = match weight_kind {
        Some(WeightKind::Frequency) => md.w.iter().sum(),
        _ => n as f64,
    };
    let df = n_eff - p as f64;
    let fitted = irls_fit.is_none().then_some((&b[..], &cols[..]));
    let [dropped_dev, dropped_pearson] = dropped.fit_statistics(&family, link, fitted);
    let counted = (
        (dev + dropped_dev) * recount,
        (pearson + dropped_pearson) * recount,
    );
    // Only `irls` also counts the rows that were taken out in the scale of `e(V)`.
    let (scale_dev, scale_pearson) = if opts.irls { counted } else { (dev, pearson) };
    let ml_dispersion = ml_dispersion.filter(|_| family.has_dispersion());
    let scale_v = match (&opts.scale, ml_dispersion) {
        (Scale::Fixed(v), _) => *v,
        (_, Some((_, _, Some(kept)))) => kept,
        (Scale::Dev, _) => scale_dev / df,
        (Scale::Default, _) if !family.has_dispersion() => 1.0,
        (Scale::X2 | Scale::Default, _) => scale_pearson / df,
    };
    let (dev, pearson) = counted;
    // The inverse observed information after `ml`.
    let ml_inverse = (irls_fit.is_none() && restricted.is_none()).then(|| {
        let phi = ml_dispersion.map_or(1.0, |(phi, _, _)| phi);
        let (inverse, _) = problem.swept_information(&b, phi, !stopped);
        if phi == 1.0 {
            return inverse;
        }
        let over_phi = inverse.iter().map(|x| x * (1.0 / phi));
        Bread::from(over_phi.collect::<Vec<_>>())
    });
    let (ml_scale, gaussian_s2) =
        ml_dispersion.map_or((scale_v, f64::NAN), |(phi, s2, _)| (phi, s2));

    // Black-box: `ml` without a parameter counts the step that it did not take.
    let ic = if p == 0 && !opts.irls {
        -1.0
    } else {
        ic_iters as f64
    };

    // Log likelihood of the fitted model (ML only; IRLS omits e(ll)).
    let ll = if !opts.irls {
        problem.family_loglik(&mus, gaussian_s2)
    } else {
        f64::NAN
    };

    let is_oim_irls = opts.irls && matches!(opts.vce, Some(VceSpec::Oim));
    let is_ml_pw_oim = is_glm && !opts.irls && is_pw && matches!(opts.vce, Some(VceSpec::Oim));
    let info_kind_expected = if opts.irls {
        !is_oim_irls
    } else {
        matches!(vce, VceSpec::Eim)
    };
    // Under `glm, irls` with default/explicit `vce(eim)` (non-robust, non-cluster, non-pw),
    // Stata posts the inverse information from the final WLS solve (weights at `mu_{k-1}`).
    // Under `oim`/`robust`/`cluster`/`opg`/`[pw]`, it evaluates at the clamped final `mu_k`.
    let own_bread: Option<Bread> = if let Some(ref fit) = irls_fit {
        if !is_pw && matches!(vce, VceSpec::Eim) {
            Some(fit.hinv_last.clone().into())
        } else {
            let inverse = invert_info_pd_or_invsym(
                &problem.irls_information(&b, &fit.mu_final, info_kind_expected),
                p,
                true,
            );
            Some(inverse.ok_or_else(|| SessionError::runtime(507, "matrix has missing values"))?)
        }
    } else if let Some(r) = &restricted {
        Some(r.inverse(&problem.information(&b, false))?.into())
    } else if info_kind_expected {
        // Black-box Stata 19.5: `vce(eim)` needs information about every term, also about the base
        // levels and the omitted ones.
        let singular = || SessionError::runtime(504, "matrix has missing values");
        // Before version 11 variables that were dropped leave the matrix, but factor terms do not.
        let stays = |column: &FittedColumnSpec| {
            let factor = |c: &FittedComponent| matches!(c, FittedComponent::FactorLevel { .. });
            session.version_num() >= 11.0 || column.components.iter().any(factor)
        };
        let columns = &md.expanded.spec.columns;
        if columns
            .iter()
            .any(|column| column.is_omitted && stays(column))
        {
            return Err(singular());
        }
        let inverse = invert_info_pd_or_invsym(&problem.information(&b, true), p, true);
        Some(inverse.ok_or_else(singular)?)
    } else {
        None
    };
    let bread = own_bread.as_ref().or(ml_inverse.as_ref());
    let bread =
        bread.ok_or_else(|| SessionError::runtime(430, "Hessian is not negative semidefinite"))?;
    let eval_scores = || {
        if let Some(ref fit) = irls_fit {
            problem.scores_with_mu(&b, &fit.mu_final)
        } else {
            problem.scores(&b)
        }
    };
    // Under ML with `[pw]` + explicit `scale()`, Stata multiplies the robust sandwich `e(V)` by
    // `scale_v` ONLY for discrete families (Poisson, Binomial, Nbinomial); for continuous families
    // (Gaussian, Gamma, IGaussian) the `[pw]` robust sandwich is left unscaled.
    let scale_pw_sandwich = is_glm
        && !opts.irls
        && is_pw
        && !family.has_dispersion()
        && !matches!(opts.scale, Scale::Default);
    // Under `glm, irls`, robust/OPG finite-sample adjustments (`n/(n-1)` / `(n-1)/n`) count only
    // observations with a score: with a final `mu`, and with a slope there if the link is for shares.
    let n_eff_vce = if let Some(ref fit) = irls_fit {
        let valid_rows: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&i| {
                let mu = fit.mu_final[i];
                !mu.is_nan() && (!link.is_share() || link.has_slope(mu, m_vals[i]))
            })
            .collect();
        effective_n(&md.w, &valid_rows, weight_kind)
    } else {
        effective_n(&md.w, &rows, weight_kind)
    };
    let (v, n_clust) = if opts.irls && is_pw && !matches!(vce, VceSpec::Cluster(_)) {
        let s = eval_scores();
        (
            sandwich_rows(bread, p, &s, &md.w, weight_kind, None, n_eff_vce),
            None,
        )
    } else if is_ml_pw_oim {
        let s = eval_scores();
        let mut raw = sandwich_rows(bread, p, &s, &md.w, weight_kind, None, n_eff_vce);
        if scale_pw_sandwich {
            for val in &mut raw {
                *val *= scale_v;
            }
        }
        (raw, None)
    } else {
        match &vce {
            VceSpec::Oim | VceSpec::Eim => {
                let scale = match vce {
                    _ if !is_glm => 1.0,
                    VceSpec::Oim => ml_scale,
                    _ => scale_v,
                };
                (bread.iter().map(|x| x * scale).collect::<Vec<_>>(), None)
            }
            VceSpec::Opg => {
                let s = eval_scores();
                let mut v = match &restricted {
                    Some(r) => r.opg_variance(&s, &md.w, weight_kind)?,
                    None => opg_variance(p, &s, &md.w, weight_kind)
                        .ok_or_else(|| SessionError::runtime(430, "OPG variance is singular"))?,
                };
                if is_glm {
                    let factor = match (explicit_vce, family.has_dispersion()) {
                        (true, true) => (n_eff_vce - 1.0) / n_eff_vce * ml_scale * ml_scale,
                        (true, false) => (n_eff_vce - 1.0) / n_eff_vce,
                        (false, true) => ml_scale * ml_scale,
                        (false, false) => ml_scale,
                    };
                    for val in &mut v {
                        *val *= factor;
                    }
                }
                (v, None)
            }
            VceSpec::Robust => {
                let s = eval_scores();
                let mut v = sandwich_rows(bread, p, &s, &md.w, weight_kind, None, n_eff_vce);
                if scale_pw_sandwich && !explicit_vce {
                    for val in &mut v {
                        *val *= scale_v;
                    }
                }
                (v, None)
            }
            VceSpec::Cluster(cv) => {
                let s = eval_scores();
                let (ids, g) = cluster_groups(session, cv, &md.sample, &rows)?;
                (
                    sandwich_rows(bread, p, &s, &md.w, weight_kind, Some((&ids, g)), n_eff_vce),
                    Some(g),
                )
            }
            _ => unreachable!("vce restricted at parse"),
        }
    };

    let k_total = md.expanded.spec.n_cols();
    let (b_full, v_full) = embed(&b, &v, &cols, k_total);
    let slope_idx: Vec<usize> = (0..p).filter(|&a| Some(a) != cons_pos).collect();
    // Terms that were left out also count for `e(consonly)`.
    let named_terms = md.expanded.spec.n_cols() - usize::from(!opts.noconstant);
    let robust = matches!(vce, VceSpec::Robust | VceSpec::Cluster(_));
    // Black-box Stata 19.5: the rank is that of `e(V)`, with a fixed limit for the smallest variance.
    // `ml` with `vce(eim)` takes it before the dispersion of the family is multiplied in.
    let v_rank = if matches!(vce, VceSpec::Eim) && !opts.irls && family.has_dispersion() {
        rank_of_pivots(bread, p)
    } else {
        rank_of_pivots(&v, p)
    };

    let mut scalars = BTreeMap::new();
    let mut macros = BTreeMap::new();
    let offset_macro = match (&opts.offset, &opts.exposure) {
        (Some(o), _) => Some(o.clone()),
        (None, Some(e)) => Some(format!("ln({e})")),
        _ => None,
    };
    if cmd == "poisson" {
        // Constant-only model with the same offset.
        let ll_0 = if cons_pos.is_some() {
            let num: f64 = (0..n).map(|i| md.w[i] * md.y[i]).sum();
            let den: f64 = (0..n).map(|i| md.w[i] * off_vals[i].exp()).sum();
            let c = if num > 0.0 {
                (num / den).ln()
            } else {
                f64::NEG_INFINITY
            };
            (0..n)
                .map(|i| {
                    let y = md.y[i];
                    let mu = (c + off_vals[i]).exp();
                    md.w[i] * (if y > 0.0 { y * mu.ln() } else { 0.0 } - mu - ln_gamma(y + 1.0))
                })
                .sum::<f64>()
        } else {
            f64::NAN
        };
        // Black-box Stata 19.5: the rank counts for the model degrees of freedom of both tests, and
        // only the Wald test goes missing with it.
        let df_m = if v_rank < p {
            v_rank as f64 - f64::from(u8::from(cons_pos.is_some()))
        } else {
            slope_idx.len() as f64
        };
        let (chi2, chi2type) =
            if robust || cons_pos.is_none() || weight_kind == Some(WeightKind::Probability) {
                let full_rank = v_rank == p;
                let wald_test = full_rank.then(|| wald(&b, &v, p, &slope_idx).0);
                (wald_test.unwrap_or(f64::NAN), "Wald")
            } else {
                (2.0 * (ll - ll_0), "LR")
            };
        put(&mut scalars, "rank", v_rank as f64);
        put(&mut scalars, "N", n_eff);
        put(&mut scalars, "ic", ic);
        put(&mut scalars, "k", k_total as f64);
        put(&mut scalars, "k_eq", 1.0);
        put(
            &mut scalars,
            "noconstant",
            if opts.noconstant { 1.0 } else { 0.0 },
        );
        put(
            &mut scalars,
            "consonly",
            if named_terms == 0 { 1.0 } else { 0.0 },
        );
        put(&mut scalars, "k_dv", 1.0);
        put(&mut scalars, "converged", if converged { 1.0 } else { 0.0 });
        put(&mut scalars, "rc", 0.0);
        put(&mut scalars, "k_autoCns", (k_total - p) as f64);
        put(&mut scalars, "ll", ll);
        put(&mut scalars, "k_eq_model", 1.0);
        // Black-box Stata 19.5: with [pw] the constant-only fit is skipped (no e(ll_0),
        // missing e(r2_p)).
        let pw = weight_kind == Some(WeightKind::Probability);
        if cons_pos.is_some() && !pw {
            put(&mut scalars, "ll_0", ll_0);
            put(&mut scalars, "r2_p", 1.0 - ll / ll_0);
        } else if pw {
            put(&mut scalars, "r2_p", f64::NAN);
        }
        put(&mut scalars, "df_m", df_m);
        put(&mut scalars, "chi2", chi2);
        put(&mut scalars, "p", chi2_tail(df_m, chi2));
        if let Some(g) = n_clust {
            put(&mut scalars, "N_clust", g as f64);
        }
        put_macros(
            &mut macros,
            &[
                ("cmd", "poisson"),
                ("predict", "poisso_p"),
                ("estat_cmd", "poisson_estat"),
                ("title", "Poisson regression"),
                ("chi2type", chi2type),
                ("opt", "moptimize"),
                ("ml_method", "e2"),
                ("technique", opts.technique.name()),
                ("which", "max"),
                ("user", "poiss_lf"),
                ("gof", "poiss_g"),
                ("marginsderiv", "default"),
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
            VceSpec::Robust => {
                put_macros(&mut macros, &[("vce", "robust"), ("vcetype", "Robust")]);
            }
            VceSpec::Cluster(cv) => {
                put_macros(&mut macros, &[("vce", "cluster"), ("vcetype", "Robust")]);
                macros.insert("clustvar".into(), cv.clone());
            }
            VceSpec::Opg => put_macros(&mut macros, &[("vce", "opg"), ("vcetype", "OPG")]),
            _ => put_macros(&mut macros, &[("vce", "oim")]),
        }
    } else {
        // Black-box Stata 19.5: a rank-deficient clustered V lowers the model rank used for
        // e(df_m), e(df), the dispersions, e(aic) and e(bic) (e(phi) keeps the full-rank df).
        let (df_m, k, df) = if v_rank < p {
            let k = v_rank as f64;
            (
                v_rank as f64 - f64::from(u8::from(cons_pos.is_some())),
                k,
                n_eff - k,
            )
        } else {
            (slope_idx.len() as f64, p as f64, df)
        };
        let canonical = family.is_canonical_link(link);
        let m_text = match &family {
            Family::Binomial(Denom::Var(v)) => v.clone(),
            Family::Binomial(Denom::Const(c)) => crate::estimation::ml_common::fmt_value(*c),
            _ => "1".to_string(),
        };
        let (a_text, nbml_val) = match &family {
            Family::Nbinomial { alpha, ml } => (
                crate::estimation::ml_common::fmt_value(*alpha),
                if *ml { 1.0 } else { 0.0 },
            ),
            _ => ("1".to_string(), 0.0),
        };
        let (lcode, linkt, linkf, power, power_posted) = link_descriptor(link, &m_text);

        let phi = if opts.irls || !family.has_dispersion() {
            1.0
        } else {
            scale_v
        };
        put(&mut scalars, "N", n_eff);
        put(&mut scalars, "rc", 0.0);
        put(&mut scalars, "k", k_total as f64);
        put(&mut scalars, "ic", ic);
        put(
            &mut scalars,
            "noconstant",
            if opts.noconstant { 1.0 } else { 0.0 },
        );
        put(
            &mut scalars,
            "consonly",
            if named_terms == 0 { 1.0 } else { 0.0 },
        );
        put(&mut scalars, "rank", v_rank as f64);
        put(&mut scalars, "canonical", if canonical { 1.0 } else { 0.0 });
        if power_posted {
            put(&mut scalars, "power", power);
        } else {
            macros.insert("power".into(), ".".into());
        }
        put(&mut scalars, "df_m", df_m);
        put(&mut scalars, "df", df);
        put(&mut scalars, "vf", 1.0);
        put(&mut scalars, "phi", phi);
        put(&mut scalars, "deviance", dev);
        put(&mut scalars, "dispers", dev / df);
        put(&mut scalars, "deviance_s", dev / phi);
        put(&mut scalars, "dispers_s", dev / df / phi);
        put(&mut scalars, "deviance_p", pearson);
        put(&mut scalars, "dispers_p", pearson / df);
        put(&mut scalars, "deviance_ps", pearson / phi);
        put(&mut scalars, "dispers_ps", pearson / df / phi);
        put(&mut scalars, "nbml", nbml_val);
        put(&mut scalars, "k_eq_model", 0.0);
        put(&mut scalars, "bic", dev - df * n_eff.ln());
        if opts.irls {
            // Black-box Stata 19.5: `glm, irls` omits e(ll), e(aic), e(chi2), e(p),
            // e(converged), e(k_eq), e(k_dv), e(k_autoCns) and posts e(disp)=1, e(phi)=1.
            put(&mut scalars, "disp", 1.0);
        } else {
            // Black-box Stata 19.5:
            // - For discrete families without a dispersion parameter, `scale()` rescales `e(V)`
            //   only; `e(phi)` stays 1 and the Wald test uses the unit-scale variance.
            // - Under ML with `[pw]` + `vce(eim)`, `e(V)` is EIM, but `e(chi2)`/`e(p)` stay the
            //   unscaled `[pw]` robust OIM sandwich Wald test and `e(crittype)` stays
            //   `"log pseudolikelihood"`.
            // - Under unweighted/`[fw|aw|iw]` ML with `vce(eim)` or `vce(opg)`, `e(chi2)` is the
            //   moptimize Wald test (OIM, or OPG under `technique(bhhh)`).
            let unit_scale_family = !family.has_dispersion();
            let chi2_factor = if unit_scale_family
                && (matches!(vce, VceSpec::Oim)
                    || (is_pw && !explicit_vce && !matches!(opts.scale, Scale::Default)))
            {
                ml_scale
            } else {
                1.0
            };
            let scaled = |factor: f64| {
                let inverse = ml_inverse.as_ref()?;
                Some(inverse.iter().map(|x| x * factor).collect::<Vec<_>>())
            };
            let optimizer_v = if is_pw && matches!(vce, VceSpec::Eim) {
                let sandwich = |inverse: Vec<f64>| {
                    let s = problem.scores(&b);
                    let n_eff = effective_n(&md.w, &rows, weight_kind);
                    sandwich_rows(&inverse, p, &s, &md.w, weight_kind, None, n_eff)
                };
                scaled(1.0).map(sandwich)
            } else if matches!(vce, VceSpec::Eim | VceSpec::Opg) {
                let phi = if unit_scale_family { 1.0 } else { ml_scale };
                if optimizer_vce.is_some() {
                    opg_variance(p, &problem.scores(&b), &md.w, weight_kind)
                        .map(|m| m.into_iter().map(|x| x * phi * phi).collect::<Vec<_>>())
                } else {
                    scaled(phi)
                }
            } else {
                Some(v.clone())
            };
            // Black-box: every slope has to vary beside the other terms, but the constant term need not.
            let identified = |v: &[f64]| {
                let unscaled: Vec<f64> = v.iter().map(|x| x / chi2_factor).collect();
                free_beside_others(&unscaled, p, &slope_idx).len() == slope_idx.len()
            };
            let chi2 = match optimizer_v {
                Some(v) if !slope_idx.is_empty() && identified(&v) => {
                    wald(&b, &v, p, &slope_idx).0 * chi2_factor
                }
                _ => f64::NAN,
            };
            put(&mut scalars, "k_eq", 1.0);
            put(&mut scalars, "k_dv", 1.0);
            put(&mut scalars, "converged", if converged { 1.0 } else { 0.0 });
            put(&mut scalars, "k_autoCns", (k_total - p) as f64);
            put(&mut scalars, "ll", ll);
            put(&mut scalars, "chi2", chi2);
            put(&mut scalars, "p", chi2_tail(slope_idx.len() as f64, chi2));
            put(&mut scalars, "aic", (-2.0 * ll + 2.0 * k) / n_eff);
        }
        if let Some(g) = n_clust {
            put(&mut scalars, "N_clust", g as f64);
        }
        let bernoulli = matches!(&family, Family::Binomial(Denom::Const(c)) if *c == 1.0)
            && in_all_rows(session, &md.depvar, |y| y == 0.0 || y == 1.0);
        let (vcode, vtitle, vformula) = match &family {
            Family::Gaussian => ("glim_v1", "Gaussian".to_string(), "1".to_string()),
            Family::Binomial(_) if bernoulli => {
                ("glim_v2", "Bernoulli".to_string(), "u*(1-u)".to_string())
            }
            Family::Binomial(_) => (
                "glim_v2",
                "Binomial".to_string(),
                format!("u*(1-u/{m_text})"),
            ),
            Family::Poisson => ("glim_v3", "Poisson".to_string(), "u".to_string()),
            Family::Gamma => ("glim_v4", "Gamma".to_string(), "u^2".to_string()),
            Family::IGaussian => ("glim_v5", "Inverse Gaussian".to_string(), "u^3".to_string()),
            Family::Nbinomial { alpha, .. } => (
                "glim_v6",
                "Neg. Binomial".to_string(),
                format!("u+({})u^2", fmt_nb_varfuncf(*alpha)),
            ),
        };
        let linkf = if bernoulli && link == Link::Logit {
            "ln(u/(1-u))".to_string()
        } else {
            linkf
        };
        if opts.irls {
            put_macros(
                &mut macros,
                &[
                    ("cmd", "glm"),
                    ("predict", "glim_p"),
                    ("title", "Generalized linear models"),
                    ("opt", "irls"),
                    (
                        "opt1",
                        if is_oim_irls {
                            "MQL Newton\u{2013}Raphson"
                        } else {
                            "MQL Fisher scoring"
                        },
                    ),
                    (
                        "opt2",
                        if is_oim_irls {
                            "(IRLS OIM)"
                        } else {
                            "(IRLS EIM)"
                        },
                    ),
                    ("crittype", "deviance"),
                    ("properties", "b V"),
                    ("marginsok", "default MU XB ETA"),
                    (
                        "marginsnotok",
                        "stdp Anscombe Cooksd Deviance Hat Likelihood Pearson Response Score Working ADJusted STAndardized STUdentized MODified",
                    ),
                ],
            );
            if is_oim_irls {
                macros.insert("oim".into(), "oim".into());
            }
        } else {
            put_macros(
                &mut macros,
                &[
                    ("cmd", "glm"),
                    ("predict", "glim_p"),
                    ("title", "Generalized linear models"),
                    ("chi2type", "Wald"),
                    ("opt", "moptimize"),
                    ("opt1", "ML"),
                    ("ml_method", "e2"),
                    ("technique", opts.technique.name()),
                    ("which", "max"),
                    ("user", "glim_lf"),
                    (
                        "crittype",
                        if robust || is_pw {
                            "log pseudolikelihood"
                        } else {
                            "log likelihood"
                        },
                    ),
                    ("properties", "b V"),
                    ("marginsok", "default MU XB ETA"),
                    (
                        "marginsnotok",
                        "stdp Anscombe Cooksd Deviance Hat Likelihood Pearson Response Score Working ADJusted STAndardized STUdentized MODified",
                    ),
                ],
            );
            if !matches!(vce, VceSpec::Eim | VceSpec::Opg) {
                macros.insert("oim".into(), "oim".into());
            }
        }
        macros.insert("a".into(), a_text);
        macros.insert(
            "hac_lag".into(),
            format!("{}", (n + dropped.y.len()).saturating_sub(2)),
        );
        macros.insert("varfunc".into(), vcode.into());
        macros.insert("varfunct".into(), vtitle);
        macros.insert("varfuncf".into(), vformula);
        macros.insert("link".into(), lcode);
        macros.insert("linkt".into(), linkt);
        macros.insert("linkf".into(), linkf);
        macros.insert("m".into(), m_text);
        if opts.irls {
            let rob_label = if canonical || is_oim_irls {
                "Robust"
            } else {
                "Semirobust"
            };
            if is_pw && !matches!(vce, VceSpec::Cluster(_)) {
                put_macros(&mut macros, &[("vce", "robust"), ("vcetype", rob_label)]);
            } else {
                match &vce {
                    VceSpec::Oim => put_macros(&mut macros, &[("vce", "oim"), ("vcetype", "OIM")]),
                    VceSpec::Eim => put_macros(&mut macros, &[("vce", "eim"), ("vcetype", "EIM")]),
                    VceSpec::Opg => put_macros(&mut macros, &[("vce", "opg"), ("vcetype", "OPG")]),
                    VceSpec::Robust => {
                        put_macros(&mut macros, &[("vce", "robust"), ("vcetype", rob_label)]);
                    }
                    VceSpec::Cluster(cv) => {
                        put_macros(&mut macros, &[("vce", "cluster"), ("vcetype", rob_label)]);
                        macros.insert("clustvar".into(), cv.clone());
                    }
                    _ => {}
                }
            }
        } else {
            match &vce {
                VceSpec::Oim => put_macros(&mut macros, &[("vce", "oim"), ("vcetype", "OIM")]),
                VceSpec::Eim => put_macros(&mut macros, &[("vce", "eim"), ("vcetype", "EIM")]),
                VceSpec::Opg => put_macros(&mut macros, &[("vce", "opg"), ("vcetype", "OPG")]),
                // Black-box Stata 19.5: the implied robust VCE of [pw] posts no e(vce).
                VceSpec::Robust if opts.vce.is_none() => {
                    put_macros(&mut macros, &[("vcetype", "Robust")]);
                }
                VceSpec::Robust => {
                    put_macros(&mut macros, &[("vce", "robust"), ("vcetype", "Robust")]);
                }
                VceSpec::Cluster(cv) => {
                    put_macros(&mut macros, &[("vce", "cluster"), ("vcetype", "Robust")]);
                    macros.insert("clustvar".into(), cv.clone());
                }
                _ => {}
            }
        }
    }
    macros.insert("depvar".into(), md.depvar.clone());
    macros.insert("cmdline".into(), format!("{cmd} {}", rest.trim()));
    if let Some(o) = offset_macro {
        macros.insert("offset".into(), o);
    }
    put_weight_macros(&mut macros, md.weight.as_ref());
    let title = if is_glm {
        "Generalized linear models"
    } else {
        "Poisson regression"
    };
    let prediction_link = if !is_glm {
        PredictionLink::PoissonExp
    } else if matches!(&family, Family::Binomial(Denom::Var(_)))
        || matches!(&family, Family::Binomial(Denom::Const(c)) if (*c - 1.0).abs() > 1e-12)
    {
        PredictionLink::Unsupported
    } else {
        match link {
            Link::Identity => PredictionLink::Linear,
            Link::Log => PredictionLink::PoissonExp,
            Link::Logit => PredictionLink::Logistic,
            Link::Probit => PredictionLink::Probit,
            Link::Cloglog | Link::Loglog | Link::Power(_) => PredictionLink::Unsupported,
        }
    };
    let mut result = EstimationResult {
        cmd: cmd.to_string(),
        depvar: md.depvar.clone(),
        title: title.to_string(),
        stripes,
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices: BTreeMap::new(),
        esample: md.sample.kept_mask(),
        design: md.expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link,
        use_t_dist: false,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    if let Some(restricted) = restricted {
        restricted.post(session, &mut result, (&b, &v), &slope_idx);
    }
    let display = DisplayOptions {
        noheader: opts.noheader,
        notable: opts.notable,
        eform: opts.eform,
    };
    result.publish_owned_with_display(session, opts.level, display)
}

// ---------------------------------------------------------------------------------------------
// predict
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum CountStat {
    N,
    Ir,
    Xb,
    Stdp,
    Pr(f64, Option<f64>),
    Mu,
    Response,
    Pearson,
    Deviance,
    Anscombe,
    Likelihood,
    Score,
    Hat,
    Working,
}

/// 16-point Gauss–Legendre quadrature on `[a, b]` (8 symmetric pairs).
fn gl16_integrate(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    const X: [f64; 8] = [
        0.095_012_509_837_637_44,
        0.281_603_550_779_258_9,
        0.458_016_777_657_227_37,
        0.617_876_244_402_643_8,
        0.755_404_408_355_003,
        0.865_631_202_387_831_8,
        0.944_575_023_073_232_6,
        0.989_400_934_991_649_9,
    ];
    const W: [f64; 8] = [
        0.189_450_610_455_068_5,
        0.182_603_415_044_923_59,
        0.169_156_519_395_002_54,
        0.149_595_988_816_576_74,
        0.124_628_971_255_533_88,
        0.095_158_511_682_492_79,
        0.062_253_523_938_647_894,
        0.027_152_459_411_754_096,
    ];
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for i in 0..8 {
        sum += W[i] * (f(mid + half * X[i]) + f(mid - half * X[i]));
    }
    half * sum
}

/// Incomplete beta integral `B(p; 2/3, 2/3) = int_0^p t^(-1/3) (1 - t)^(-1/3) dt` for `p in [0, 1]`.
fn beta_inc_two_thirds(p: f64) -> f64 {
    // B(2/3, 2/3) = Gamma(2/3)^2 / Gamma(4/3)
    const B_FULL: f64 = 2.053_390_226_127_038;
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return B_FULL;
    }
    if p > 0.5 {
        return B_FULL - beta_inc_two_thirds(1.0 - p);
    }
    p.powf(2.0 / 3.0)
        * gl16_integrate(
            |u| 3.0 * u * (1.0 - p * u * u * u).powf(-1.0 / 3.0),
            0.0,
            1.0,
        )
}

/// Gauss hypergeometric `2F1(2/3, 1/3; 5/3; -x)` for `x >= 0` (NB2 Anscombe residual transform).
fn hyp2f1_nb_ansc(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x <= 4.0 {
        return gl16_integrate(
            |u| 2.0 * u * (1.0 + x * u * u * u).powf(-1.0 / 3.0),
            0.0,
            1.0,
        );
    }
    let c = x.powf(-1.0 / 3.0);
    let p1 = gl16_integrate(|u| 2.0 * u * (1.0 + x * u * u * u).powf(-1.0 / 3.0), 0.0, c);
    let p2 = gl16_integrate(
        |v| 2.0 * (2.0 * v).exp() * (1.0 + x * (3.0 * v).exp()).powf(-1.0 / 3.0),
        c.ln(),
        0.0,
    );
    p1 + p2
}

/// Anscombe residual for all 6 GLM families matching Stata 19.5 `predict, anscombe`.
fn anscombe_residual(family: &Family, y: f64, mu: f64, m: f64) -> Option<f64> {
    let val = match family {
        Family::Gaussian => y - mu,
        Family::Binomial(_) => {
            if !(y >= 0.0 && y <= m && mu > 0.0 && mu < m && m > 0.0) {
                return None;
            }
            let py = y / m;
            let pm = mu / m;
            m.sqrt() * (beta_inc_two_thirds(py) - beta_inc_two_thirds(pm))
                / (pm * (1.0 - pm)).powf(1.0 / 6.0)
        }
        Family::Poisson => {
            if !(y >= 0.0 && mu > 0.0) {
                return None;
            }
            1.5 * (y.powf(2.0 / 3.0) - mu.powf(2.0 / 3.0)) / mu.powf(1.0 / 6.0)
        }
        Family::Gamma => {
            if !(y >= 0.0 && mu > 0.0) {
                return None;
            }
            3.0 * (y.powf(1.0 / 3.0) - mu.powf(1.0 / 3.0)) / mu.powf(1.0 / 3.0)
        }
        Family::IGaussian => {
            if !(y > 0.0 && mu > 0.0) {
                return None;
            }
            (y.ln() - mu.ln()) / mu.sqrt()
        }
        Family::Nbinomial { alpha, .. } => {
            if !(y >= 0.0 && mu > 0.0) {
                return None;
            }
            let a = *alpha;
            let num = (hyp2f1_nb_ansc(a * y) - hyp2f1_nb_ansc(a * mu))
                + 1.5 * (y.powf(2.0 / 3.0) - mu.powf(2.0 / 3.0));
            num / (mu + a * mu * mu).powf(1.0 / 6.0)
        }
    };
    val.is_finite().then_some(val)
}

/// Family / link / denominator of a fitted `glm` (or `poisson`) from its `e()` macros.
fn fitted_family(est: &EstimationResult) -> (Family, Link, Denom) {
    if est.cmd == "poisson" {
        return (Family::Poisson, Link::Log, Denom::Const(1.0));
    }
    let m_text = est.macros.get("m").cloned().unwrap_or_else(|| "1".into());
    let denom = match m_text.parse::<f64>() {
        Ok(v) => Denom::Const(v),
        Err(_) => Denom::Var(m_text),
    };
    let family = match est.macros.get("varfunc").map(String::as_str) {
        Some("glim_v2") => Family::Binomial(denom.clone()),
        Some("glim_v3") => Family::Poisson,
        Some("glim_v4") => Family::Gamma,
        Some("glim_v5") => Family::IGaussian,
        Some("glim_v6") => {
            let alpha = est
                .macros
                .get("a")
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.0);
            let ml = matches!(
                est.scalars.get("nbml"),
                Some(crate::session::StataScalar::Float(v)) if *v != 0.0
            );
            Family::Nbinomial { alpha, ml }
        }
        _ => Family::Gaussian,
    };
    let power = match est.scalars.get("power") {
        Some(crate::session::StataScalar::Float(v)) => Some(*v),
        _ => None,
    };
    let link = posted_link(est.macros.get("link").map(String::as_str), power);
    (family, link, denom)
}

fn parse_pr_arg(arg: &str) -> Result<(f64, Option<f64>), SessionError> {
    let parts: Vec<&str> = arg.split(',').map(str::trim).collect();
    let num = |s: &str| -> Result<f64, SessionError> {
        if s == "." {
            return Ok(f64::INFINITY);
        }
        s.parse::<f64>()
            .map_err(|_| SessionError::syntax(format!("pr({arg}) invalid")))
    };
    match parts.as_slice() {
        [a] => Ok((num(a)?, None)),
        [a, b] => Ok((num(a)?, Some(num(b)?))),
        _ => Err(SessionError::syntax(format!("pr({arg}) invalid"))),
    }
}

fn outside_the_link(depvar: &str) -> SessionError {
    SessionError::runtime(
        459,
        format!("{depvar} has values outside the link's domain"),
    )
}

/// The expression of the weights of the fit.
fn fitted_weight(est: &EstimationResult) -> Result<Option<Expr>, SessionError> {
    let text = est.macros.get("wexp");
    text.map(|text| parse_expr(text.trim().trim_start_matches('=').trim()))
        .transpose()
}

/// The diagonal of the hat matrix after `glm`, by the rows of the data. Black-box Stata 19.5: it is
/// computed again from the present data and `e(b)`, over the estimation sample, whatever `vce()` was,
/// as `W x' (X' w W X)^-1 x` with the expected weights `W` at the means without limits. A constant
/// is in it even after `noconstant`. A row without an outcome or a weight adds nothing to the sums, but
/// has a value.
struct Leverage(Vec<Option<f64>>);

impl Leverage {
    fn new(
        session: &StataSession,
        est: &EstimationResult,
        nooffset: bool,
    ) -> Result<Self, SessionError> {
        let text = |name: &str| est.macros.get(name).map(String::as_str);
        let (family, link, denom) = fitted_family(est);
        // Black-box: not with "Robust", but with the "Semirobust" of `irls`.
        if text("vcetype") == Some("Robust") {
            let form = "hat and likelihood are not allowed after a robust variance";
            return Err(SessionError::runtime(198, form));
        }
        if est.extra_matrices.contains_key("Cns") {
            let form = "predict, hat or likelihood after glm with constraints() is not implemented";
            return Err(SessionError::not_implemented(form));
        }
        let data = session.dataset();
        let finite = |value: StataNum| match value {
            StataNum::Finite(value) => Some(value),
            StataNum::Missing(_) => None,
        };
        let number = |name: &str, row| finite(data.variable(name)?.data().get_num(row)?);
        let offset = text("offset").map(|name| match name.strip_prefix("ln(") {
            Some(inner) => (inner.trim_end_matches(')'), true),
            None => (name, false),
        });
        let weight = fitted_weight(est)?;
        let adds_constant = !est.design.include_constant;
        let mut rows = Vec::new();
        // All weights of the sample, also of rows that have lost a regressor
        let (mut count, mut total) = (0.0, 0.0);
        let sample = session.e_sample().unwrap_or_default();
        for row in (0..data.n_obs()).filter(|&row| sample.get(row) == Some(&true)) {
            let w = match &weight {
                Some(weight) => finite(eval_expr(weight, session, Some(row))?.as_num()?),
                None => Some(1.0),
            };
            if let Some(w) = w {
                (count, total) = (count + 1.0, total + w);
            }
            let Some(mut x) = est
                .design
                .evaluate_row(data, row, UnseenLevelPolicy::Zero)?
            else {
                continue;
            };
            let off = match offset {
                Some((name, true)) => number(name, row).filter(|v| *v > 0.0).map(f64::ln),
                Some((name, false)) => number(name, row),
                None => Some(0.0),
            };
            let m = match &denom {
                Denom::Const(m) => Some(*m),
                Denom::Var(name) => number(name, row),
            };
            // Black-box: with `nooffset` a row whose offset is lost has a leverage, but no part in the sums.
            let has_offset = off.is_some();
            let off = if nooffset { Some(0.0) } else { off };
            let (Some(off), Some(m)) = (off, m) else {
                continue;
            };
            let w = w.filter(|_| has_offset && number(&est.depvar, row).is_some());
            let eta = x.iter().zip(&est.b).map(|(x, b)| x * b).sum::<f64>() + off;
            let mu = link.mu(eta, m);
            let g1 = link.slope_at(mu, m);
            let own = 1.0 / (family.variance(mu, m).0 * g1 * g1);
            if own.is_finite() {
                x.extend(adds_constant.then_some(1.0));
                rows.push((row, x, w.unwrap_or(0.0), own));
            }
        }
        let scale = match text("wtype") {
            Some("aweight") => count / total,
            _ => 1.0,
        };
        let no_weight = text("wtype") == Some("aweight") && total == 0.0;
        if no_weight || rows.iter().all(|(_, _, w, _)| *w == 0.0) {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        let information: f64 = rows.iter().map(|(_, _, w, own)| scale * w * own).sum();
        if information <= 0.0 {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        let k = est.b.len() + usize::from(adds_constant);
        let mut products = vec![0.0; k * k];
        for (_, x, w, own) in &rows {
            for i in (0..k).filter(|&i| x[i] != 0.0) {
                let by = scale * w * own * x[i];
                for j in i..k {
                    products[i * k + j] += by * x[j];
                }
            }
        }
        for i in 0..k {
            for j in 0..i {
                products[i * k + j] = products[j * k + i];
            }
        }
        let (inverse, _) = sym_invsym_pivoted(&products, k);
        let mut diagonal = vec![None; data.n_obs()];
        let all: Vec<usize> = (0..k).collect();
        let inverse = Covariance::new(&inverse, k);
        let mut found = Vec::new();
        for (row, x, _, own) in &rows {
            found.clear();
            found.extend(x.iter().copied().enumerate().filter(|(_, x)| *x != 0.0));
            diagonal[*row] = Some(own * inverse.quad_form(&found, &all).max(0.0));
        }
        Ok(Self(diagonal))
    }

    fn of(&self, row: usize) -> Option<f64> {
        self.0.get(row).copied().flatten()
    }
}

/// `predict` after `poisson` and `glm`.
#[allow(clippy::too_many_lines)]
pub(crate) fn predict_glm_count(
    session: &mut StataSession,
    est: &EstimationResult,
    rest: &str,
) -> Result<(), SessionError> {
    let is_glm = est.cmd == "glm";
    let after_irls = est.macros.get("opt").is_some_and(|opt| opt == "irls");
    let (main_raw, opts_raw) = split_options(rest);
    let mut stat: Option<CountStat> = None;
    let mut unimpl_stat: Option<String> = None;
    let mut unimpl_mod: Option<String> = None;
    let mut nooffset = false;
    let mut nocooksd = false;
    let mut adjusted = false;
    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let name = if is_glm {
            opt.name.as_str()
        } else {
            lower.as_str()
        };
        let arg = opt.arg.as_deref();
        let s = if !is_glm && name == "n" {
            CountStat::N
        } else if !is_glm && name == "ir" {
            CountStat::Ir
        } else if (name == "xb" || (is_glm && abbrev(name, "eta", 1))) && arg.is_none() {
            CountStat::Xb
        } else if name == "stdp" && arg.is_none() {
            CountStat::Stdp
        } else if !is_glm && name == "pr" && arg.is_some() {
            let (a, b) = parse_pr_arg(arg.unwrap_or(""))?;
            CountStat::Pr(a, b)
        } else if is_glm && abbrev(name, "mu", 1) && arg.is_none() {
            CountStat::Mu
        } else if is_glm && abbrev(name, "response", 1) && arg.is_none() {
            CountStat::Response
        } else if is_glm && abbrev(name, "pearson", 1) && arg.is_none() {
            CountStat::Pearson
        } else if is_glm && abbrev(name, "deviance", 1) && arg.is_none() {
            CountStat::Deviance
        } else if is_glm && abbrev(name, "anscombe", 1) && arg.is_none() {
            CountStat::Anscombe
        } else if is_glm && abbrev(name, "likelihood", 1) && arg.is_none() {
            CountStat::Likelihood
        } else if is_glm && abbrev(name, "hat", 1) && arg.is_none() {
            CountStat::Hat
        } else if is_glm && abbrev(name, "working", 1) && arg.is_none() {
            CountStat::Working
        } else if is_glm && (abbrev(name, "score", 2) || name == "scores") && arg.is_none() {
            CountStat::Score
        } else if abbrev(name, "nooffset", 5) && arg.is_none() {
            if nooffset {
                return Err(SessionError::runtime(
                    198,
                    "option nooffset may not be specified more than once",
                ));
            }
            nooffset = true;
            continue;
        } else if is_glm && abbrev(name, "nocooksd", 3) && arg.is_none() {
            if nocooksd {
                return Err(SessionError::runtime(
                    198,
                    "option nocooksd may not be specified more than once",
                ));
            }
            nocooksd = true;
            continue;
        } else if is_glm && abbrev(name, "cooksd", 1) && arg.is_none() {
            if nocooksd {
                return Err(SessionError::runtime(
                    198,
                    "options cooksd and nocooksd may not be combined",
                ));
            }
            if stat.is_some() || unimpl_stat.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one statistic may be specified",
                ));
            }
            unimpl_stat = Some(opt.name.clone());
            continue;
        } else if ((!is_glm && abbrev(name, "score", 3)) || (is_glm && name == "s"))
            && arg.is_none()
        {
            if is_glm && nocooksd {
                return Err(SessionError::runtime(
                    198,
                    "option nocooksd not allowed with score",
                ));
            }
            if stat.is_some() || unimpl_stat.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one statistic may be specified",
                ));
            }
            unimpl_stat = Some(opt.name.clone());
            continue;
        } else if is_glm && abbrev(name, "adjusted", 3) && arg.is_none() {
            adjusted = true;
            continue;
        } else if is_glm
            && arg.is_none()
            && (abbrev(name, "standardized", 3)
                || abbrev(name, "studentized", 4)
                || abbrev(name, "modified", 3))
        {
            unimpl_mod = Some(opt.name.clone());
            continue;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        };
        if stat.is_some() || unimpl_stat.is_some() {
            return Err(SessionError::runtime(
                198,
                "only one statistic may be specified",
            ));
        }
        stat = Some(s);
    }
    if is_glm && adjusted {
        if matches!(stat, Some(CountStat::Deviance)) {
            return Err(SessionError::not_implemented(
                "predict, deviance adjusted after glm is not implemented",
            ));
        }
        return Err(SessionError::runtime(198, "option adjusted not allowed"));
    }
    if is_glm && nocooksd {
        if stat == Some(CountStat::Stdp) || (stat == Some(CountStat::Score) && !after_irls) {
            return Err(SessionError::runtime(
                198,
                "option nocooksd not allowed with stdp or score",
            ));
        }
        if let Some(ref u) = unimpl_stat {
            let lu = u.as_str();
            if abbrev(lu, "cooksd", 1) || lu == "s" {
                return Err(SessionError::runtime(
                    198,
                    format!("option nocooksd not allowed with {u}"),
                ));
            }
        }
    }
    let ml_score = stat == Some(CountStat::Score) && !after_irls;
    if ml_score && nooffset {
        return Err(SessionError::option_not_allowed("nooffset"));
    }
    let plain_only = ml_score || matches!(stat, Some(CountStat::Likelihood | CountStat::Hat));
    if let (true, Some(name)) = (plain_only, &unimpl_mod) {
        return Err(SessionError::option_not_allowed(name));
    }
    if let Some(opt_name) = unimpl_stat.or(unimpl_mod) {
        return Err(SessionError::not_implemented(format!(
            "predict, {opt_name} after {} is not implemented",
            est.cmd
        )));
    }
    let stat = stat.unwrap_or(if is_glm { CountStat::Mu } else { CountStat::N });
    let (head, mask) = predict_head_and_mask(session, main_raw)?;
    let targets = parse_predict_targets(session, &head, 1, session.default_numeric_type())?;
    if targets.vars.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    est.design.validate_variables_present(session.dataset())?;
    let (family, link, denom) = fitted_family(est);
    let offset = est.macros.get("offset").cloned();
    let offset_expr: Option<(String, bool)> = offset.map(|o| match o.strip_prefix("ln(") {
        Some(inner) => (inner.trim_end_matches(')').to_string(), true),
        None => (o, false),
    });
    let k = est.stripes.len();
    let range: Vec<usize> = (0..k).collect();
    let n_obs = session.dataset().n_obs();
    let data_of = |name: &str| session.dataset().variable(name).map(StataVariable::data);
    let num_at = |data: Option<&ColumnData>, row: usize| match data?.get_num(row) {
        Some(StataNum::Finite(v)) => Some(v),
        _ => None,
    };
    let depvar = data_of(&est.depvar);
    let offset = offset_expr.as_ref().filter(|_| !nooffset);
    let offset = offset.map(|(name, is_log)| (data_of(name), *is_log));
    let denom_var = match &denom {
        Denom::Const(_) => None,
        Denom::Var(name) => data_of(name),
    };
    let outside_the_family = || {
        let text = format!("{} has values outside the family's domain", est.depvar);
        SessionError::runtime(499, text)
    };
    if is_glm {
        let no_outcome = matches!(stat, CountStat::Xb | CountStat::Stdp | CountStat::Mu);
        let with_hat = matches!(stat, CountStat::Hat | CountStat::Likelihood);
        let trials = match &denom {
            Denom::Var(name) if stat != CountStat::Stdp => Some(name),
            _ => None,
        };
        let offset = offset_expr.as_ref().filter(|_| !nooffset || with_hat);
        let checked = ml_score && !matches!(family, Family::Gaussian | Family::Gamma);
        let needed = [
            (Some(&est.depvar).filter(|_| !no_outcome), checked),
            (trials, checked),
            (offset.map(|(name, _)| name), false),
        ];
        for (name, in_family) in needed {
            let Some(name) = name.filter(|name| session.dataset().variable(name).is_none()) else {
                continue;
            };
            // Black-box: the first check of the likelihood stops with its own code.
            return Err(match in_family {
                true => outside_the_family(),
                false => SessionError::runtime(111, format!("variable {name} not found")),
            });
        }
    }
    if ml_score {
        // Black-box: `ml` evaluates the likelihood again. It first looks at the outcome and the trials
        // of all rows that were asked for, whatever else is missing there.
        for row in (0..n_obs).filter(|&row| mask[row]) {
            let y = num_at(depvar, row);
            let outside = match &family {
                Family::Binomial(trials) => {
                    let m = match trials {
                        Denom::Const(m) => Some(*m),
                        Denom::Var(_) => num_at(denom_var, row),
                    };
                    m.is_some_and(|m| m <= 0.0 || y.is_some_and(|y| y > m))
                        || y.is_some_and(|y| y < 0.0)
                }
                Family::Poisson | Family::IGaussian | Family::Nbinomial { .. } => {
                    y.is_some_and(|y| y < 0.0)
                }
                Family::Gaussian | Family::Gamma => false,
            };
            if outside {
                return Err(outside_the_family());
            }
        }
    }
    let leverage = match stat {
        CountStat::Hat | CountStat::Likelihood => Some(Leverage::new(session, est, nooffset)?),
        _ => None,
    };
    let weight = match stat {
        CountStat::Score if !after_irls => fitted_weight(est)?,
        _ => None,
    };
    let mut scored_rows = 0;
    let mut no_scores = false;
    let phi = match est.scalars.get("phi") {
        Some(crate::session::StataScalar::Float(phi)) => *phi,
        _ => 1.0,
    };
    let mut rows = XbRows::of_model(est, session.dataset());
    let covariance = Covariance::new(&est.v, k);
    let mut x = Vec::new();
    let mut values: Vec<Option<f64>> = vec![None; n_obs];
    for (row, &active) in mask.iter().enumerate() {
        if !active {
            continue;
        }
        let Some(xb0) = rows.get(row)? else {
            continue;
        };
        if stat == CountStat::Hat {
            values[row] = leverage.as_ref().and_then(|leverage| leverage.of(row));
            continue;
        }
        if ml_score {
            // Black-box: rows without an outcome or a weight, or with a weight of 0, are left out. Other
            // weights are checked before anything else can be missing.
            if num_at(depvar, row).is_none() {
                continue;
            }
            if let Some(weight) = &weight {
                let w = match eval_expr(weight, session, Some(row))?.as_num()? {
                    StataNum::Finite(w) if w != 0.0 => w,
                    _ => continue,
                };
                let kind = est.macros.get("wtype").map(String::as_str);
                if w < 0.0 && kind != Some("iweight") {
                    return Err(SessionError::runtime(402, "negative weights encountered"));
                }
                if w.fract() != 0.0 && kind == Some("fweight") {
                    let text = "may not use noninteger frequency weights";
                    return Err(SessionError::runtime(401, text));
                }
            }
        }
        let off = match offset {
            Some((data, is_log)) => match num_at(data, row) {
                Some(v) if is_log => {
                    if v > 0.0 {
                        v.ln()
                    } else if stat == CountStat::Score && !after_irls {
                        f64::NAN
                    } else {
                        continue;
                    }
                }
                Some(v) => v,
                None => continue,
            },
            _ => 0.0,
        };
        let eta = xb0 + off;
        let m = match &denom {
            Denom::Const(c) => *c,
            Denom::Var(_) => match num_at(denom_var, row) {
                Some(x) => x,
                None if is_glm && stat == CountStat::Stdp => 1.0,
                None => {
                    no_scores = true;
                    continue;
                }
            },
        };
        let val = match stat {
            CountStat::Xb => eta,
            CountStat::Stdp => {
                rows.nonzeros(row, &mut x)?;
                covariance.quad_form(&x, &range).max(0.0).sqrt()
            }
            CountStat::N | CountStat::Mu => link.mu(eta, m),
            CountStat::Ir => xb0.exp(),
            CountStat::Pr(a, b) => {
                let mu = eta.exp();
                poisson_interval(mu, a, b)
            }
            CountStat::Hat => unreachable!("done above"),
            CountStat::Score => {
                let Some(y) = num_at(depvar, row) else {
                    continue;
                };
                if after_irls {
                    let mu = link.mu(eta, m);
                    (y - mu) / (family.variance(mu, m).0 * link.slope_at(mu, m))
                } else {
                    scored_rows += 1;
                    no_scores |= matches!(family, Family::IGaussian) && y == 0.0;
                    let (mu, eta) = limited_mean(&family, link, eta, m);
                    no_scores |= !mu.is_finite();
                    let share = link.is_share() && !matches!(family, Family::Binomial(_));
                    if share && !link.has_slope(mu, m) {
                        continue;
                    }
                    (y - mu) / (family.variance(mu, m).0 * link.derivs(mu, eta, m).0) / phi
                }
            }
            CountStat::Response
            | CountStat::Pearson
            | CountStat::Deviance
            | CountStat::Likelihood
            | CountStat::Working
            | CountStat::Anscombe => {
                let Some(y) = num_at(depvar, row) else {
                    continue;
                };
                let mu = link.mu(eta, m);
                let pearson = || {
                    let v = family.variance(mu, m).0;
                    (v > 0.0 && v.is_finite()).then(|| (y - mu) / v.sqrt())
                };
                let deviance = || {
                    let d = family.deviance(y, mu, m);
                    if !d.is_finite() {
                        return None;
                    }
                    let in_closed = match family {
                        Family::Gaussian => mu.is_finite(),
                        Family::Binomial(_) => mu >= 0.0 && mu <= m,
                        Family::Poisson | Family::Nbinomial { .. } => mu >= 0.0 && mu.is_finite(),
                        Family::Gamma | Family::IGaussian => mu > 0.0 && mu.is_finite(),
                    };
                    if d < 0.0 {
                        (d > -1e-12 && in_closed).then_some(0.0)
                    } else if (y - mu) == 0.0 {
                        Some(0.0)
                    } else {
                        Some((y - mu).signum() * d.sqrt())
                    }
                };
                match stat {
                    CountStat::Response => y - mu,
                    CountStat::Working => (y - mu) * link.slope_at(mu, m),
                    CountStat::Pearson => match pearson() {
                        Some(residual) => residual,
                        None => continue,
                    },
                    CountStat::Deviance => match deviance() {
                        Some(residual) => residual,
                        None => continue,
                    },
                    CountStat::Likelihood => {
                        let hat = leverage.as_ref().and_then(|leverage| leverage.of(row));
                        let (Some(hat), Some(d), Some(p)) = (hat, deviance(), pearson()) else {
                            continue;
                        };
                        // A leverage of 1 up to rounding leaves no residual.
                        if 1.0 - hat <= 8.0 * f64::EPSILON {
                            continue;
                        }
                        (y - mu).signum() * (d * d + p * p * hat / (1.0 - hat)).sqrt()
                    }
                    CountStat::Anscombe => match anscombe_residual(&family, y, mu, m) {
                        Some(v) => v,
                        None => continue,
                    },
                    _ => unreachable!(),
                }
            }
        };
        if val.is_finite() {
            values[row] = Some(val);
        }
    }
    drop(rows);
    if stat == CountStat::Score && !after_irls {
        if scored_rows == 0 {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        // Black-box: one row without a likelihood takes the scores of all.
        if no_scores {
            values.fill(None);
        }
    }
    let dv = &est.depvar;
    let label = match stat {
        CountStat::N => "Predicted number of events".to_string(),
        CountStat::Ir => "Predicted incidence rate".to_string(),
        CountStat::Xb => "Linear prediction".to_string(),
        CountStat::Stdp => "S.E. of the prediction".to_string(),
        CountStat::Pr(a, None) => {
            format!("Pr({dv}={})", crate::estimation::ml_common::fmt_value(a))
        }
        CountStat::Pr(a, Some(b)) => {
            if b.is_infinite() {
                format!("Pr({dv}>={})", crate::estimation::ml_common::fmt_value(a))
            } else {
                format!(
                    "Pr({}<={dv}<={})",
                    crate::estimation::ml_common::fmt_value(a),
                    crate::estimation::ml_common::fmt_value(b)
                )
            }
        }
        CountStat::Mu => format!("Predicted mean {dv}"),
        CountStat::Response => "response residual".to_string(),
        CountStat::Pearson => "Pearson residual".to_string(),
        CountStat::Deviance => "deviance residual".to_string(),
        CountStat::Anscombe => "Anscombe residual".to_string(),
        CountStat::Likelihood => "likelihood residual".to_string(),
        CountStat::Score if after_irls => "score residual".to_string(),
        CountStat::Score => "equation-level score from glm".to_string(),
        CountStat::Hat => "hat diagonal".to_string(),
        CountStat::Working => "working residual".to_string(),
    };
    let (name, ty) = &targets.vars[0];
    add_prediction_variable(session, name, *ty, &values, &label)?;
    Ok(())
}

/// `Pr(a <= Y <= b)` for `Y ~ Poisson(mu)` (`b = None`: `Pr(Y = a)`).
fn poisson_interval(mu: f64, a: f64, b: Option<f64>) -> f64 {
    let pmf = |k: f64| -> f64 {
        if k < 0.0 || k.fract() != 0.0 {
            0.0
        } else {
            (k * mu.ln() - mu - ln_gamma(k + 1.0)).exp()
        }
    };
    match b {
        None => pmf(a),
        Some(hi) => {
            let lo = a.max(0.0).ceil();
            if hi.is_infinite() {
                let below: f64 = (0..lo as i64).map(|k| pmf(k as f64)).sum();
                (1.0 - below).max(0.0)
            } else {
                let hi = hi.floor();
                if hi < lo {
                    return 0.0;
                }
                (lo as i64..=hi as i64).map(|k| pmf(k as f64)).sum()
            }
        }
    }
}
