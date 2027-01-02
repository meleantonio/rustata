//! `margins`: predictive margins and marginal effects with delta-method standard errors, their
//! contrasts and pairwise comparisons, and the `saving()` dataset. `estpost margins` posts them.
//!
//! - continuous `x`: `AME = mean_i g'(xb_i) * d(xb_i)/dx`;
//! - factor `f` (`f` or `i.f` when `f` enters the model as a factor): one column per observed
//!   level (`#b.f` for the base, posted as `0` with zero variance) with
//!   `AME_l = mean_i [g(xb_i | f = l) - g(xb_i | f = base)]`;
//! - `r(V) = J e(V) J'` where `J` (`r(Jacobian)`) holds the derivatives of every margin with
//!   respect to every model coefficient (zero for base/omitted columns).

pub(crate) mod posted;
pub(crate) mod pwcompare;

mod as_number;
mod expression;
mod indexed;
mod outcomes;
mod random_part;
mod rows;
mod variance;

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use as_number::{
    AS_NUMBER, check_levels, listed_covariates, mark_numbers, plain_name, refuse_both, refuse_lags,
    refuse_shift, settle_numbers,
};
use expression::{IN_EXPRESSION, Jet, MarginsExpression};
use indexed::{Point, TwoEquations, ZinbStatistic, zinb_prediction};
use outcomes::{Multinomial, Ordered};
use random_part::{IN_RANDOM_PART, RandomPart, check_level, random_factors};
use rows::equations::{Bundle, BundleSums, Equations, together};
use rows::{Margin, Offsets, Quantity, Sample, ShortRows, Summand, add_up};
use statrs::distribution::{
    ChiSquared, Continuous, ContinuousCDF, FisherSnedecor, Normal, StudentsT,
};
use variance::delta_variance;

use crate::commands::{RowSelection, parse_options, split_options};
use crate::dataset::{CHAR_TS_VAR, ColumnData, StataNum};
use crate::estimation::estimability::{DesignAliasSnapshot, DesignAliases};
use crate::estimation::factor::{FittedColumnSpec, FittedComponent, FittedDesignSpec, LevelTag};
use crate::estimation::result::{
    EstimationResult, PredictionLink, normal_critical_value, tail_at_level, two_sided_tail,
};
use crate::estimation::sample::{WeightKind, WeightSpec, extract_weight_clause_with_default};
use crate::estimation::svy;
use crate::runtime::expr::{Expr, eval_expr, parse_expr};
use crate::session::column_summary::compensated_sum;
use crate::session::{
    MatrixCell, ReturnStore, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

/// Parameterization of the random-intercept variance component in `e(b)` for marginal
/// random-effects binary predictions (`xtlogit, re`, `xtprobit, re`, `melogit`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReAncKind {
    /// `xtlogit, re` / `xtprobit, re`: `/lnsig2u = ln(sigma_u^2)`.
    LogVar,
    /// `melogit`: `/var(_cons[id]) = sigma_u^2`.
    Var,
}

type GhNodes = Arc<(Vec<f64>, Vec<f64>)>;

/// Cached Gauss-Hermite nodes and weights for standard normal `Z ~ N(0, 1)` at `n_quad` points
/// (matching Stata's model `e(n_quad)`: default 7 for `melogit`, 12 for `xtlogit`/`xtprobit`).
fn gh_normal_cached(n_quad: usize) -> GhNodes {
    let q = n_quad.max(2);
    if q == 7 {
        static GH7: OnceLock<GhNodes> = OnceLock::new();
        return Arc::clone(
            GH7.get_or_init(|| Arc::new(crate::estimation::heavy_math::gauss_hermite_normal(7))),
        );
    }
    if q == 12 {
        static GH12: OnceLock<GhNodes> = OnceLock::new();
        return Arc::clone(
            GH12.get_or_init(|| Arc::new(crate::estimation::heavy_math::gauss_hermite_normal(12))),
        );
    }
    static EXTRA: OnceLock<Mutex<HashMap<usize, GhNodes>>> = OnceLock::new();
    let map = EXTRA.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().expect("gh cache lock");
    Arc::clone(
        guard
            .entry(q)
            .or_insert_with(|| Arc::new(crate::estimation::heavy_math::gauss_hermite_normal(q))),
    )
}

/// Evaluate `(g, g1, g2, g3, dg_dsigma, dg1_dsigma)` for the exact discrete `n_quad`-point
/// Gauss-Hermite sum `sum_q w_q * f(eta + sigma_u * z_q)` (where `f = Lambda` when `is_logit`,
/// else `f = Phi`). Differentiating the discrete quadrature sum directly avoids Stein's-lemma
/// divergence at large `sigma_u` and matches Stata's `margins` to machine precision for every
/// `intpoints(#)`.
fn re_binary_gh_eval(
    eta: f64,
    sigma_u: f64,
    n_quad: usize,
    is_logit: bool,
) -> (f64, f64, f64, f64, f64, f64) {
    let gh = gh_normal_cached(n_quad);
    let (nodes, weights) = (&gh.0, &gh.1);
    let norm = std_normal();
    let mut g = 0.0;
    let mut g1 = 0.0;
    let mut g2 = 0.0;
    let mut g3 = 0.0;
    let mut dg_ds = 0.0;
    let mut dg1_ds = 0.0;
    for (&zq, &wq) in nodes.iter().zip(weights) {
        let u = eta + sigma_u * zq;
        let (p, d1, d2, d3) = if is_logit {
            let p = if u >= 0.0 {
                1.0 / (1.0 + (-u).exp())
            } else {
                let eu = u.exp();
                eu / (1.0 + eu)
            };
            let d1 = p * (1.0 - p);
            let d2 = d1 * (1.0 - 2.0 * p);
            let d3 = d1 * (1.0 - 6.0 * p + 6.0 * p * p);
            (p, d1, d2, d3)
        } else {
            let p = norm.cdf(u);
            let d1 = norm.pdf(u);
            let d2 = -u * d1;
            let d3 = (u * u - 1.0) * d1;
            (p, d1, d2, d3)
        };
        g += wq * p;
        g1 += wq * d1;
        g2 += wq * d2;
        g3 += wq * d3;
        dg_ds += wq * zq * d1;
        dg1_ds += wq * zq * d2;
    }
    (g, g1, g2, g3, dg_ds, dg1_ds)
}

/// Response function of a supported model.
#[derive(Clone, Copy, PartialEq)]
enum Response {
    Linear,
    Probit,
    Logistic,
    PoissonExp,
    /// Mean `exp(eta + shift)` of a random-effects count model. `shift` depends on ancillary
    /// parameters, with derivatives `anc`.
    ShiftedExp {
        shift: f64,
        anc: [f64; 2],
    },
    /// Median or mean time `exp(by_eta * eta + shift)` of an exponential or Weibull model.
    /// `by_ln_p` holds the derivatives of the two numbers with respect to `/ln_p`.
    SurvivalTime {
        by_eta: f64,
        shift: f64,
        by_ln_p: [f64; 2],
        is_mean: bool,
    },
    /// Tobit `Pr(ll < y* < ul)` with scale `sigma = sqrt(/var(e.y))`.
    TobitPr {
        ll: Option<f64>,
        ul: Option<f64>,
        sigma: f64,
    },
    /// Tobit censored expectation `E(y* | ll, ul)` with scale `sigma = sqrt(/var(e.y))`.
    TobitYstar {
        ll: Option<f64>,
        ul: Option<f64>,
        sigma: f64,
    },
    /// Tobit truncated expectation `E(y | ll < y < ul)` with scale `sigma = sqrt(/var(e.y))`.
    TobitE {
        ll: Option<f64>,
        ul: Option<f64>,
        sigma: f64,
    },
    /// Random-intercept logistic marginal probability `sum_q w_q Lambda(eta + sigma_u * z_q)`.
    ReLogitPr {
        sigma_u: f64,
        anc_kind: ReAncKind,
        n_quad: usize,
    },
    /// Random-intercept probit marginal probability `sum_q w_q Phi(eta + sigma_u * z_q)` with
    /// ancillary parameter `/lnsig2u = ln(sigma_u^2)`.
    ReProbitPr {
        sigma_u: f64,
        n_quad: usize,
    },
    /// The mean over the effects of a [`RandomPart`].
    RandomMean,
    /// Two-equation `fracreg probit, het(...)` conditional mean `Phi(eta / exp(zeta))`.
    HetProbitCm,
    /// Two-equation `fracreg probit, het(...)` linear prediction `eta`.
    HetProbitXb,
    /// Two-equation `fracreg probit, het(...)` scale prediction `exp(zeta)`.
    HetProbitSigma,
    /// `ivprobit` MLE conditional ASF probability `Phi((eta1 + g' v_i) / sc)` with observed
    /// first-stage residuals `v_i` held fixed and full-`theta` delta-method derivatives.
    IvprobitAsf,
    /// Two-equation bivariate normal joint probability `Phi_2(s1*eta1, s2*eta2, s1*s2*rho)`
    /// (`biprobit` / `heckprobit` `p11`, `p10`, `p01`, `p00`).
    BvnProb {
        s1: f64,
        s2: f64,
    },
    /// Two-equation bivariate normal conditional probability (`pcond1`/`pcond` = `p11/Phi(eta2)`,
    /// `pcond2` = `p11/Phi(eta1)`).
    BvnCond {
        cond_on_eq2: bool,
    },
    /// Equation-1 probit probability `Phi(eta1)` in a two-equation model (`pmarg1`, `pmargin`).
    Eq1Probit,
    /// Equation-2 probit probability `Phi(eta2)` in a two-equation model (`pmarg2`, `psel`).
    Eq2Probit,
    /// Equation-1 linear prediction `eta1` in a two-equation model (`xb1`/`xb`).
    Eq1Linear,
    /// Equation-2 linear prediction `eta2` in a two-equation model (`xb2`/`xbsel`).
    Eq2Linear,
    /// `heckman` ML conditional expectation `eta1 + lambda * inv_mills(eta2)` (`ycond`).
    HeckmanYcond,
    /// `heckman` ML unconditional expectation `Phi(eta2)*eta1 + lambda*phi(eta2)` (`yexpected`).
    HeckmanYexpected,
    /// `heckman` inverse Mills' ratio `phi(eta2) / Phi(eta2)` (`mills`/`nshazard`).
    HeckmanMills,
    /// `etregress` mean given the treatment taken, `yctrt` or `ycntrt` by `is_treated`. The design
    /// has the treatment at that level. With `effect` it is `cte`, the first equation holds the
    /// difference of both designs, and `is_treated` tells the treatment of the observation.
    Treated {
        effect: bool,
        is_treated: bool,
    },
    /// Predictions after `zinb`, where a zero is sure with a `probit` or logit probability.
    ZeroInflated {
        statistic: ZinbStatistic,
        probit: bool,
    },
}

/// Evaluate `(Phi(z), phi(z), z*phi(z), z^2*phi(z), z^3*phi(z))` safely for `Option<f64>` bound.
fn tobit_bound_terms(
    bound: Option<f64>,
    mu: f64,
    sigma: f64,
    is_upper: bool,
) -> (f64, f64, f64, f64, f64) {
    match bound {
        None => (if is_upper { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0),
        Some(v) => {
            let z = (v - mu) / sigma;
            let n = std_normal();
            let cdf = n.cdf(z);
            let pdf = n.pdf(z);
            let z1 = z * pdf;
            let z2 = z * z1;
            let z3 = z * z2;
            (cdf, pdf, z1, z2, z3)
        }
    }
}

impl Response {
    /// `predict(median time)` or `predict(mean time)` after `streg`; `ln_p` is 0 in an exponential
    /// model. In the hazard metric the time falls with the linear prediction.
    fn survival_time(ln_p: f64, hazard_metric: bool, is_mean: bool) -> Self {
        let inverse_p = (-ln_p).exp();
        let (shift, shift_by_ln_p) = if is_mean {
            let slope = statrs::function::gamma::digamma(1.0 + inverse_p);
            let shift = statrs::function::gamma::ln_gamma(1.0 + inverse_p);
            (shift, -inverse_p * slope)
        } else {
            let shift = std::f64::consts::LN_2.ln() * inverse_p;
            (shift, -shift)
        };
        Self::SurvivalTime {
            by_eta: if hazard_metric { -inverse_p } else { 1.0 },
            shift,
            by_ln_p: [if hazard_metric { inverse_p } else { 0.0 }, shift_by_ln_p],
            is_mean,
        }
    }

    fn has_ancillary_deriv(self) -> bool {
        matches!(
            self,
            Self::TobitPr { .. }
                | Self::TobitYstar { .. }
                | Self::TobitE { .. }
                | Self::ReLogitPr { .. }
                | Self::ReProbitPr { .. }
                | Self::ShiftedExp { .. }
                | Self::SurvivalTime { .. }
        )
    }

    fn is_hetprobit(self) -> bool {
        matches!(
            self,
            Self::HetProbitCm | Self::HetProbitXb | Self::HetProbitSigma
        )
    }

    fn is_two_eq_sel(self) -> bool {
        matches!(
            self,
            Self::BvnProb { .. }
                | Self::BvnCond { .. }
                | Self::Eq1Probit
                | Self::Eq2Probit
                | Self::Eq1Linear
                | Self::Eq2Linear
                | Self::HeckmanYcond
                | Self::HeckmanYexpected
                | Self::HeckmanMills
                | Self::Treated { .. }
                | Self::ZeroInflated { .. }
        )
    }

    /// `(g, g1, g2)` at one point, evaluating what the three share only once.
    fn jet(self, z: f64) -> (f64, f64, f64) {
        match self {
            Self::Linear => (z, 1.0, 0.0),
            Self::Logistic => {
                let p = self.g(z);
                (p, p * (1.0 - p), p * (1.0 - p) * (1.0 - 2.0 * p))
            }
            Self::PoissonExp | Self::ShiftedExp { .. } => {
                let mu = self.g(z);
                (mu, mu, mu)
            }
            Self::Probit => {
                let pdf = self.g1(z);
                (self.g(z), pdf, -z * pdf)
            }
            Self::TobitE { ll, ul, sigma } => tobit_e_moments(ll, ul, z, sigma)
                .map_or((f64::NAN, f64::NAN, f64::NAN), |(g, g1, g2, _, _)| {
                    (g, g1, g2)
                }),
            Self::ReLogitPr {
                sigma_u, n_quad, ..
            } => {
                let (g, g1, g2, ..) = re_binary_gh_eval(z, sigma_u, n_quad, true);
                (g, g1, g2)
            }
            Self::ReProbitPr { sigma_u, n_quad } => {
                let (g, g1, g2, ..) = re_binary_gh_eval(z, sigma_u, n_quad, false);
                (g, g1, g2)
            }
            _ => (self.g(z), self.g1(z), self.g2(z)),
        }
    }

    fn g(self, z: f64) -> f64 {
        match self {
            Self::Linear | Self::HetProbitXb | Self::Eq1Linear | Self::Eq2Linear => z,
            Self::Probit
            | Self::HetProbitCm
            | Self::IvprobitAsf
            | Self::BvnProb { .. }
            | Self::BvnCond { .. }
            | Self::Eq1Probit
            | Self::Eq2Probit => std_normal().cdf(z),
            Self::HeckmanYcond
            | Self::HeckmanYexpected
            | Self::HeckmanMills
            | Self::Treated { .. }
            | Self::RandomMean
            | Self::ZeroInflated { .. } => z,
            Self::Logistic => {
                if z >= 0.0 {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    let ez = z.exp();
                    ez / (1.0 + ez)
                }
            }
            Self::PoissonExp | Self::HetProbitSigma => z.exp(),
            Self::ShiftedExp { shift, .. } => (z + shift).exp(),
            Self::SurvivalTime { by_eta, shift, .. } => (by_eta * z + shift).exp(),
            Self::TobitPr { ll, ul, sigma } => {
                let (cdf_a, _, _, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (cdf_b, _, _, _, _) = tobit_bound_terms(ul, z, sigma, true);
                (cdf_b - cdf_a).clamp(0.0, 1.0)
            }
            Self::TobitYstar { ll, ul, sigma } => {
                let (cdf_a, pdf_a, _, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (cdf_b, pdf_b, _, _, _) = tobit_bound_terms(ul, z, sigma, true);
                let p = (cdf_b - cdf_a).clamp(0.0, 1.0);
                let left = ll.map_or(0.0, |a| a * cdf_a);
                let right = ul.map_or(0.0, |b| b * (1.0 - cdf_b));
                left + right + z * p + sigma * (pdf_a - pdf_b)
            }
            Self::TobitE { ll, ul, sigma } => {
                tobit_e_moments(ll, ul, z, sigma).map_or(f64::NAN, |(g, _, _, _, _)| g)
            }
            Self::ReLogitPr {
                sigma_u, n_quad, ..
            } => re_binary_gh_eval(z, sigma_u, n_quad, true).0,
            Self::ReProbitPr { sigma_u, n_quad } => re_binary_gh_eval(z, sigma_u, n_quad, false).0,
        }
    }

    fn g1(self, z: f64) -> f64 {
        match self {
            Self::Linear
            | Self::HetProbitXb
            | Self::Eq1Linear
            | Self::Eq2Linear
            | Self::HeckmanYcond
            | Self::HeckmanYexpected
            | Self::HeckmanMills
            | Self::Treated { .. }
            | Self::RandomMean
            | Self::ZeroInflated { .. } => 1.0,
            Self::Probit
            | Self::HetProbitCm
            | Self::IvprobitAsf
            | Self::BvnProb { .. }
            | Self::BvnCond { .. }
            | Self::Eq1Probit
            | Self::Eq2Probit => std_normal().pdf(z),
            Self::Logistic => {
                let p = self.g(z);
                p * (1.0 - p)
            }
            Self::PoissonExp | Self::HetProbitSigma => z.exp(),
            Self::ShiftedExp { shift, .. } => (z + shift).exp(),
            Self::SurvivalTime { by_eta, .. } => by_eta * self.g(z),
            Self::TobitPr { ll, ul, sigma } => {
                let (_, pdf_a, _, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (_, pdf_b, _, _, _) = tobit_bound_terms(ul, z, sigma, true);
                (pdf_a - pdf_b) / sigma
            }
            Self::TobitYstar { ll, ul, sigma } => {
                let (cdf_a, _, _, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (cdf_b, _, _, _, _) = tobit_bound_terms(ul, z, sigma, true);
                (cdf_b - cdf_a).clamp(0.0, 1.0)
            }
            Self::TobitE { ll, ul, sigma } => {
                tobit_e_moments(ll, ul, z, sigma).map_or(f64::NAN, |(_, g1, _, _, _)| g1)
            }
            Self::ReLogitPr {
                sigma_u, n_quad, ..
            } => re_binary_gh_eval(z, sigma_u, n_quad, true).1,
            Self::ReProbitPr { sigma_u, n_quad } => re_binary_gh_eval(z, sigma_u, n_quad, false).1,
        }
    }

    fn g2(self, z: f64) -> f64 {
        match self {
            Self::Linear
            | Self::HetProbitXb
            | Self::Eq1Linear
            | Self::Eq2Linear
            | Self::HeckmanYcond
            | Self::HeckmanYexpected
            | Self::HeckmanMills
            | Self::Treated { .. }
            | Self::RandomMean
            | Self::ZeroInflated { .. } => 0.0,
            Self::Probit
            | Self::HetProbitCm
            | Self::IvprobitAsf
            | Self::BvnProb { .. }
            | Self::BvnCond { .. }
            | Self::Eq1Probit
            | Self::Eq2Probit => -z * std_normal().pdf(z),
            Self::Logistic => {
                let p = self.g(z);
                p * (1.0 - p) * (1.0 - 2.0 * p)
            }
            Self::PoissonExp | Self::HetProbitSigma => z.exp(),
            Self::ShiftedExp { shift, .. } => (z + shift).exp(),
            Self::SurvivalTime { by_eta, .. } => by_eta * by_eta * self.g(z),
            Self::TobitPr { ll, ul, sigma } => {
                let (_, _, z1_a, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (_, _, z1_b, _, _) = tobit_bound_terms(ul, z, sigma, true);
                (z1_a - z1_b) / (sigma * sigma)
            }
            Self::TobitYstar { ll, ul, sigma } => {
                let (_, pdf_a, _, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (_, pdf_b, _, _, _) = tobit_bound_terms(ul, z, sigma, true);
                (pdf_a - pdf_b) / sigma
            }
            Self::TobitE { ll, ul, sigma } => {
                tobit_e_moments(ll, ul, z, sigma).map_or(f64::NAN, |(_, _, g2, _, _)| g2)
            }
            Self::ReLogitPr {
                sigma_u, n_quad, ..
            } => re_binary_gh_eval(z, sigma_u, n_quad, true).2,
            Self::ReProbitPr { sigma_u, n_quad } => re_binary_gh_eval(z, sigma_u, n_quad, false).2,
        }
    }

    /// Chain rule from the shift of `ShiftedExp`, whose derivative is in the first slot of
    /// `ancillary`, to the parameters it depends on.
    fn spread_shift(self, ancillary: &mut [f64]) {
        if let Self::ShiftedExp { anc, .. } = self {
            let by_shift = ancillary[0];
            for (slot, by_param) in ancillary.iter_mut().zip(anc) {
                *slot = by_shift * by_param;
            }
        }
    }

    /// Derivative `dg / d(theta_anc)` with respect to the single ancillary variance parameter
    /// (`Tobit` `/var(e.y)`, `xtlogit`/`xtprobit` `/lnsig2u`, `melogit` `/var(_cons[id])`, or
    /// `xtmelogit` `lns1_1_1:_cons`; `0.0` for all other response types). For `ShiftedExp` it is
    /// with respect to the shift, see [`Self::spread_shift`].
    fn g_anc(self, z: f64) -> f64 {
        match self {
            Self::ShiftedExp { .. } => self.g(z),
            Self::SurvivalTime { by_ln_p, .. } => self.g(z) * (by_ln_p[0] * z + by_ln_p[1]),
            Self::TobitPr { ll, ul, sigma } => {
                let (_, _, z1_a, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (_, _, z1_b, _, _) = tobit_bound_terms(ul, z, sigma, true);
                ((z1_a - z1_b) / sigma) / (2.0 * sigma)
            }
            Self::TobitYstar { ll, ul, sigma } => {
                let (_, pdf_a, _, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (_, pdf_b, _, _, _) = tobit_bound_terms(ul, z, sigma, true);
                (pdf_a - pdf_b) / (2.0 * sigma)
            }
            Self::TobitE { ll, ul, sigma } => {
                tobit_e_moments(ll, ul, z, sigma).map_or(f64::NAN, |(_, _, _, ga, _)| ga)
            }
            Self::ReLogitPr {
                sigma_u,
                anc_kind,
                n_quad,
            } => {
                let (_, _, g2, _, dg_ds, _) = re_binary_gh_eval(z, sigma_u, n_quad, true);
                match anc_kind {
                    ReAncKind::LogVar => 0.5 * sigma_u * dg_ds,
                    ReAncKind::Var => {
                        if sigma_u > 1e-6 {
                            (0.5 / sigma_u) * dg_ds
                        } else {
                            0.5 * g2
                        }
                    }
                }
            }
            Self::ReProbitPr { sigma_u, n_quad } => {
                let (_, _, _, _, dg_ds, _) = re_binary_gh_eval(z, sigma_u, n_quad, false);
                0.5 * sigma_u * dg_ds
            }
            _ => 0.0,
        }
    }

    /// Mixed derivative `d(g1) / d(theta_anc) = d^2g / (d(eta) d(theta_anc))` (`0.0` for all
    /// other response types).
    fn g1_anc(self, z: f64) -> f64 {
        match self {
            Self::ShiftedExp { .. } => self.g1(z),
            Self::SurvivalTime {
                by_eta, by_ln_p, ..
            } => by_ln_p[0] * self.g(z) + by_eta * self.g_anc(z),
            Self::TobitPr { ll, ul, sigma } => {
                let (_, pdf_a, _, z2_a, _) = tobit_bound_terms(ll, z, sigma, false);
                let (_, pdf_b, _, z2_b, _) = tobit_bound_terms(ul, z, sigma, true);
                let dg1_ds = ((z2_a - pdf_a) - (z2_b - pdf_b)) / (sigma * sigma);
                dg1_ds / (2.0 * sigma)
            }
            Self::TobitYstar { ll, ul, sigma } => {
                let (_, _, z1_a, _, _) = tobit_bound_terms(ll, z, sigma, false);
                let (_, _, z1_b, _, _) = tobit_bound_terms(ul, z, sigma, true);
                ((z1_a - z1_b) / sigma) / (2.0 * sigma)
            }
            Self::TobitE { ll, ul, sigma } => {
                tobit_e_moments(ll, ul, z, sigma).map_or(f64::NAN, |(_, _, _, _, g1a)| g1a)
            }
            Self::ReLogitPr {
                sigma_u,
                anc_kind,
                n_quad,
            } => {
                let (_, _, _, g3, _, dg1_ds) = re_binary_gh_eval(z, sigma_u, n_quad, true);
                match anc_kind {
                    ReAncKind::LogVar => 0.5 * sigma_u * dg1_ds,
                    ReAncKind::Var => {
                        if sigma_u > 1e-6 {
                            (0.5 / sigma_u) * dg1_ds
                        } else {
                            0.5 * g3
                        }
                    }
                }
            }
            Self::ReProbitPr { sigma_u, n_quad } => {
                let (_, _, _, _, _, dg1_ds) = re_binary_gh_eval(z, sigma_u, n_quad, false);
                0.5 * sigma_u * dg1_ds
            }
            _ => 0.0,
        }
    }
}

/// 16-point Gauss-Legendre nodes and weights on `[-1, 1]` for overflow- and cancellation-free
/// truncated standard normal moments (`TobitE`).
const GL16_NODES: [f64; 16] = [
    -0.989_400_934_991_649_9,
    -0.944_575_023_073_232_6,
    -0.865_631_202_387_831_8,
    -0.755_404_408_355_003,
    -0.617_876_244_402_643_8,
    -0.458_016_777_657_227_4,
    -0.281_603_550_779_258_9,
    -0.095_012_509_837_637_44,
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_4,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];
const GL16_WEIGHTS: [f64; 16] = [
    0.027_152_459_411_754_095,
    0.062_253_523_938_647_89,
    0.095_158_511_682_492_78,
    0.124_628_971_255_533_87,
    0.149_595_988_816_576_73,
    0.169_156_519_395_002_54,
    0.182_603_415_044_923_59,
    0.189_450_610_455_068_5,
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_59,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_73,
    0.124_628_971_255_533_87,
    0.095_158_511_682_492_78,
    0.062_253_523_938_647_89,
    0.027_152_459_411_754_095,
];

/// Compute `(m1, c2, c3, c4)` = `(E[U], Var(U), E[(U-m1)^3], E[(U-m1)^4])` for `U ~ N(0, 1) | U > alpha`.
fn trunc_norm_lower_moments(alpha: f64) -> (f64, f64, f64, f64) {
    if alpha <= -35.0 {
        return (0.0, 1.0, 0.0, 3.0);
    }
    if alpha <= 4.0 {
        let norm = std_normal();
        let tail = norm.cdf(-alpha);
        let lam = norm.pdf(alpha) / tail;
        let m1 = lam;
        let e2 = 1.0 + alpha * lam;
        let c2 = (e2 - m1 * m1).max(0.0);
        let e3 = (alpha * alpha + 2.0) * lam;
        let c3 = e3 - 3.0 * m1 * e2 + 2.0 * m1 * m1 * m1;
        let e4 = 3.0 + (alpha * alpha * alpha + 3.0 * alpha) * lam;
        let c4 = (e4 - 4.0 * m1 * e3 + 6.0 * m1 * m1 * e2 - 3.0 * m1.powi(4)).max(0.0);
        return (m1, c2, c3, c4);
    }
    // Far upper tail `alpha > 4`: integrate `U = alpha + t / alpha` on `[0, 6]` and `[6, 42]`
    // with `exp(-t - t^2/(2*alpha^2))` so there is zero overflow or subtraction cancellation
    // even for arbitrarily large `alpha`.
    let inv_a = 1.0 / alpha;
    let inv_2a2 = 0.5 * inv_a * inv_a;
    let mut ts = [0.0_f64; 32];
    let mut ws = [0.0_f64; 32];
    let mut w_sum = 0.0_f64;
    let mut t_sum = 0.0_f64;
    for (seg_idx, (lo, hi)) in [(0.0_f64, 6.0_f64), (6.0_f64, 42.0_f64)]
        .into_iter()
        .enumerate()
    {
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for i in 0..16 {
            let t = mid + half * GL16_NODES[i];
            let w = half * GL16_WEIGHTS[i] * (-t - t * t * inv_2a2).exp();
            let k = seg_idx * 16 + i;
            ts[k] = t;
            ws[k] = w;
            w_sum += w;
            t_sum += w * t;
        }
    }
    let t_mean = t_sum / w_sum;
    let m1 = alpha + t_mean * inv_a;
    let (mut c2, mut c3, mut c4) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..32 {
        let du = (ts[k] - t_mean) * inv_a;
        let du2 = du * du;
        let w = ws[k];
        c2 += w * du2;
        c3 += w * du2 * du;
        c4 += w * du2 * du2;
    }
    (m1, (c2 / w_sum).max(0.0), c3 / w_sum, (c4 / w_sum).max(0.0))
}

/// Compute `(m1, c2, c3, c4)` for `U ~ N(0, 1) | a < U < b` with `0 < a < b` using mode-centered
/// shifted 32-point Gauss-Legendre quadrature (`u = a + d`) with zero overflow or cancellation.
fn trunc_norm_pos_interval_moments(a: f64, b: f64) -> Option<(f64, f64, f64, f64)> {
    let width = b - a;
    if !(width > 0.0 && width.is_finite()) {
        return None;
    }
    // `exp(-0.5 * d * (2*a + d)) <= exp(-42) < 6e-19` beyond `delta_max`, capturing full f64 mass.
    let delta_max = -a + (a * a + 84.0).sqrt();
    let delta_hi = width.min(delta_max);
    if !(delta_hi > 0.0 && delta_hi.is_finite()) {
        return None;
    }
    let split = 0.25 * delta_hi;
    let mut ds = [0.0_f64; 32];
    let mut ws = [0.0_f64; 32];
    let mut w_sum = 0.0_f64;
    let mut d_sum = 0.0_f64;
    for (seg_idx, (lo, hi)) in [(0.0_f64, split), (split, delta_hi)]
        .into_iter()
        .enumerate()
    {
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for i in 0..16 {
            let d = mid + half * GL16_NODES[i];
            let w = half * GL16_WEIGHTS[i] * (-0.5 * d * (2.0 * a + d)).exp();
            let k = seg_idx * 16 + i;
            ds[k] = d;
            ws[k] = w;
            w_sum += w;
            d_sum += w * d;
        }
    }
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return None;
    }
    let d_mean = d_sum / w_sum;
    let m1 = a + d_mean;
    let (mut c2, mut c3, mut c4) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..32 {
        let du = ds[k] - d_mean;
        let du2 = du * du;
        let w = ws[k];
        c2 += w * du2;
        c3 += w * du2 * du;
        c4 += w * du2 * du2;
    }
    Some((m1, (c2 / w_sum).max(0.0), c3 / w_sum, (c4 / w_sum).max(0.0)))
}

/// Compute `(m1, c2, c3, c4)` for `U ~ N(0, 1) | alpha < U < beta`, returning `None` when
/// IEEE-754 `Phi(beta) - Phi(alpha) == 0.0` (matching Stata `predict, e(a,b)` missingness).
fn trunc_norm_interval_moments(alpha: f64, beta: f64) -> Option<(f64, f64, f64, f64)> {
    let norm = std_normal();
    if !alpha.is_finite()
        || !beta.is_finite()
        || alpha >= beta
        || norm.cdf(beta) - norm.cdf(alpha) <= 0.0
    {
        return None;
    }
    if alpha > 0.0 {
        return trunc_norm_pos_interval_moments(alpha, beta);
    }
    if beta < 0.0 {
        let (m1_p, c2, c3_p, c4) = trunc_norm_pos_interval_moments(-beta, -alpha)?;
        return Some((-m1_p, c2, -c3_p, c4));
    }
    // Interval straddles the mode `0.0`: density is `< 1e-31` outside `[-12, 12]`.
    let lo = alpha.max(-12.0);
    let hi = beta.min(12.0);
    if lo >= hi {
        return None;
    }
    let mid_split = 0.5 * (lo + hi);
    let mut us = [0.0_f64; 32];
    let mut ws = [0.0_f64; 32];
    let mut w_sum = 0.0_f64;
    let mut u_sum = 0.0_f64;
    for (seg_idx, (a, b)) in [(lo, mid_split), (mid_split, hi)].into_iter().enumerate() {
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        for i in 0..16 {
            let u = mid + half * GL16_NODES[i];
            let w = half * GL16_WEIGHTS[i] * (-0.5 * u * u).exp();
            let k = seg_idx * 16 + i;
            us[k] = u;
            ws[k] = w;
            w_sum += w;
            u_sum += w * u;
        }
    }
    if !(w_sum > 0.0 && w_sum.is_finite()) {
        return None;
    }
    let m1 = u_sum / w_sum;
    let (mut c2, mut c3, mut c4) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..32 {
        let du = us[k] - m1;
        let du2 = du * du;
        let w = ws[k];
        c2 += w * du2;
        c3 += w * du2 * du;
        c4 += w * du2 * du2;
    }
    Some((m1, (c2 / w_sum).max(0.0), c3 / w_sum, (c4 / w_sum).max(0.0)))
}

/// Exact exponential-family derivatives `(g, g1, g2, g_anc, g1_anc)` for Tobit `predict(e(ll, ul))`.
fn tobit_e_moments(
    ll: Option<f64>,
    ul: Option<f64>,
    z: f64,
    sigma: f64,
) -> Option<(f64, f64, f64, f64, f64)> {
    let (m1, c2, c3, c4) = match (ll, ul) {
        (None, None) => (0.0, 1.0, 0.0, 3.0),
        (Some(a), None) => trunc_norm_lower_moments((a - z) / sigma),
        (None, Some(b)) => {
            let (m1_r, c2_r, c3_r, c4_r) = trunc_norm_lower_moments((z - b) / sigma);
            (-m1_r, c2_r, -c3_r, c4_r)
        }
        (Some(a), Some(b)) => trunc_norm_interval_moments((a - z) / sigma, (b - z) / sigma)?,
    };
    let g = z + sigma * m1;
    let g1 = c2;
    let g2 = c3 / sigma;
    let g_anc = (2.0 * m1 * c2 + c3) / (2.0 * sigma);
    let g1_anc = (c4 - c2 * c2 + 2.0 * m1 * c3 - 2.0 * c2) / (2.0 * sigma * sigma);
    Some((g, g1, g2, g_anc, g1_anc))
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

/// One requested `dydx()` term.
enum DydxTerm {
    Continuous(String),
    Factor {
        var: String,
        levels: Vec<i64>,
        /// The base level of the model, which `levels` then includes.
        base: Option<i64>,
    },
}

/// Parse `e(offset)` / `e(offset1)` into `(variable_name, is_log_exposure)`.
fn parse_model_offset(e: &crate::session::ReturnStore) -> Option<(String, bool)> {
    let raw = e
        .get_macro("offset")
        .or_else(|| e.get_macro("offset1"))?
        .trim();
    if raw.is_empty() {
        return None;
    }
    if let Some(inner) = raw.strip_prefix("ln(").and_then(|s| s.strip_suffix(')')) {
        Some((inner.trim().to_string(), true))
    } else {
        Some((raw.to_string(), false))
    }
}

/// Whether standalone `margins` supports results of `e(cmd)` `e_cmd` with prediction `link`
/// (estimation posting stores their [`DesignAliases`] for its estimability check).
#[must_use]
pub fn supports_standalone_margins(e_cmd: &str, link: PredictionLink) -> bool {
    matches!(
        (e_cmd, link),
        (
            "regress"
                | "anova"
                | "areg"
                | "reghdfe"
                | "rreg"
                | "qreg"
                | "xtreg"
                | "xtregar"
                | "xtpcse"
                | "xtgls"
                | "mixed"
                | "xtmixed"
                | "ivregress"
                | "ivreg"
                | "ivreg2"
                | "ivreghdfe"
                | "newey"
                | "prais"
                | "tobit"
                | "meta regress"
                | "meta meregress"
                | "ivprobit"
                | "cox"
                | "xtivreg"
                | "etregress"
                | "streg"
                | "weibull"
                | "ereg",
            PredictionLink::Linear
        ) | (
            "probit" | "heckprobit" | "xtprobit" | "fracreg",
            PredictionLink::Probit
        ) | (
            "logit" | "logistic" | "clogit" | "xtlogit" | "meglm" | "xtmelogit" | "fracreg",
            PredictionLink::Logistic
        ) | (
            "poisson" | "ppmlhdfe" | "nbreg" | "xtnbreg" | "xtpoisson" | "zinb" | "meglm",
            PredictionLink::PoissonExp
        ) | (
            "glm" | "xtgee",
            PredictionLink::Linear
                | PredictionLink::PoissonExp
                | PredictionLink::Logistic
                | PredictionLink::Probit
        ) | ("biprobit", _)
            | ("heckman", PredictionLink::Linear)
    )
}

/// `pieces` on lines of at most `limit` characters; the piece that starts a line loses a blank.
fn fill_lines(pieces: impl Iterator<Item = String>, limit: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for piece in pieces {
        match lines.last_mut() {
            Some(line) if line.chars().count() + piece.chars().count() <= limit => {
                line.push_str(&piece);
            }
            _ => lines.push(piece.strip_prefix(' ').unwrap_or(&piece).to_string()),
        }
    }
    lines
}

/// The length of the longest text.
fn longest<T: AsRef<str>>(texts: impl Iterator<Item = T>) -> usize {
    let lengths = texts.map(|text| text.as_ref().chars().count());
    lengths.max().unwrap_or(0)
}

fn shown_cell(cell: &MatrixCell, fmt: &str) -> String {
    let value = match cell {
        MatrixCell::Finite(x) => StataNum::Finite(*x),
        MatrixCell::Missing(code) => StataNum::Missing(*code),
    };
    crate::runtime::expr_ext::format_display(value, fmt).unwrap_or_default()
}

fn variable_names(session: &StataSession) -> Vec<String> {
    let variables = session.dataset().variables().iter();
    variables.map(|var| var.name.clone()).collect()
}

/// The levels and variables of a column name; none when a part names no level (`x`, `L.x`).
fn stripe_levels(name: &str) -> Option<Vec<(i64, &str)>> {
    let part = |part| {
        let level = stripe_level(part).trim_end_matches(|c: char| !c.is_ascii_digit());
        Some((level.parse().ok()?, stripe_variable(part)))
    };
    name.split('#').map(part).collect()
}

/// `1.g` of `1bn.g` and `1o.g`.
fn plain_level((level, var): &(i64, &str)) -> String {
    format!("{level}.{var}")
}

/// The covariates that `at()`, `atmeans` and `asbalanced` fix, from `r(at)` and `r(atstats#)`.
/// Black-box StataNow/SE 19.5: a factor at one level shows as `g = 2`, the mixture of `(mean) g`
/// level by level, and a factor that is in every margin is `hidden`, but counts in the widths.
fn at_legend(
    r_at: &StataMatrix,
    atstats: &[Vec<String>],
    vars: &[String],
    hidden: impl Fn(&str) -> bool,
) -> Vec<String> {
    type Entry = (String, Option<(String, String)>);
    // The longest name and value that count in the widths without being shown.
    let (mut unseen, mut unseen_value) = (0, 0);
    let rows = r_at.row_stripes.iter().enumerate().map(|(i, (_, row))| {
        let levels = stripe_levels(row).unwrap_or_default();
        let point = levels.iter().find(|(_, var)| *var == "_at");
        let point = point.map_or(0, |(k, _)| (*k - 1) as usize);
        let group = levels.iter().filter(|(_, var)| *var != "_at");
        let group = group.map(plain_level).collect::<Vec<_>>().join("#");
        let cells = &r_at.values[i * r_at.cols..(i + 1) * r_at.cols];
        let mut entries: Vec<Entry> = Vec::new();
        let mut hides = false;
        let mut j = 0;
        while j < cells.len() {
            let name = &r_at.col_stripes[j].1;
            let var = stripe_variable(name);
            let is_factor = !stripe_level(name).is_empty();
            let same = |(_, other): &&(String, String)| {
                stripe_variable(other) == var && stripe_level(other).is_empty() != is_factor
            };
            let width = r_at.col_stripes[j..].iter().take_while(same).count();
            let word = atstats[point][j].as_str();
            let fixed = || (j..j + width).filter(|k| cells[*k] == MatrixCell::Finite(1.0));
            let suffix = match word {
                "value" | "values" | "zero" | "base" => String::new(),
                stat => format!(" ({stat})"),
            };
            let value = |k: usize| shown_cell(&cells[k], "%9.0g");
            let shown = entries.len();
            match &cells[j] {
                MatrixCell::Missing(_) if word == "asobserved" => {}
                MatrixCell::Missing(_) if word == "asbalanced" => entries.push((var.into(), None)),
                MatrixCell::Missing(_) => {
                    entries.push((var.into(), Some((word.to_string(), String::new()))));
                }
                MatrixCell::Finite(_) if is_factor && fixed().count() == 1 => {
                    let level = fixed().filter_map(|k| stripe_levels(&r_at.col_stripes[k].1));
                    let level = level.map(|l| l[0].0.to_string()).collect();
                    entries.push((var.into(), Some((level, String::new()))));
                }
                MatrixCell::Finite(_) => entries.extend((j..j + width).map(|k| {
                    let levels = stripe_levels(&r_at.col_stripes[k].1);
                    let name = levels.map_or(var.to_string(), |l| plain_level(&l[0]));
                    (name, Some((value(k), suffix.clone())))
                })),
            }
            if is_factor && hidden(var) {
                for (name, value) in entries.drain(shown..) {
                    hides = true;
                    unseen = unseen.max(name.len());
                    unseen_value = unseen_value.max(value.map_or(0, |(value, _)| value.len()));
                }
            }
            j += width;
        }
        // Nothing stands for a point that fixes hidden factors only.
        (!hides || !entries.is_empty()).then_some((point, group, entries))
    });
    let mut rows: Vec<(usize, String, Vec<Entry>)> = rows.flatten().collect();
    if rows.iter().all(|(_, _, entries)| entries.is_empty()) {
        return Vec::new();
    }
    let several = atstats.len() > 1;
    let all = |rows: &[(usize, String, Vec<Entry>)]| -> Vec<Entry> {
        rows.iter().flat_map(|row| row.2.clone()).collect()
    };
    // The first covariate counts as well when a point has everything as observed.
    if rows.iter().any(|(_, _, entries)| entries.is_empty()) {
        let first = &r_at.col_stripes[0].1;
        let levels = stripe_levels(first);
        unseen = unseen.max(levels.map_or(first.len(), |l| plain_level(&l[0]).len()));
    }
    if several && (unseen > 16 || all(&rows).iter().any(|(name, _)| name.len() > 16)) {
        unseen = unseen.min(16);
        for (name, _) in rows.iter_mut().flat_map(|row| &mut row.2) {
            *name = crate::estimation::estout::abbrev_row_label(name, 16, true, vars);
        }
    }
    let entries = all(&rows);
    let name_width = longest(entries.iter().map(|(name, _)| name)).max(unseen);
    let values = entries.iter().filter_map(|(_, value)| value.as_ref());
    let value_width = longest(values.map(|(value, _)| value)).max(unseen_value);
    let label = |point: usize| match several {
        true => format!("{point}._at:"),
        false => "At:".to_string(),
    };
    let mut lines = Vec::new();
    let mut last = usize::MAX;
    for (point, group, entries) in rows {
        let mut texts = Vec::new();
        let indent = if group.is_empty() { "" } else { "    " };
        texts.extend((!group.is_empty()).then_some(group));
        if entries.is_empty() {
            let text = format!("{:<name_width$}   {:value_width$}", "(asobserved)", "");
            texts.push(format!("{indent}{text}"));
        }
        texts.extend(entries.into_iter().map(|(name, value)| match value {
            None => format!("{indent}{name:<name_width$}   (asbalanced)"),
            Some((value, suffix)) => {
                format!("{indent}{name:<name_width$} = {value:>value_width$}{suffix}")
            }
        }));
        let width = label(atstats.len()).len();
        for text in texts {
            let start = (point != last).then(|| label(point + 1));
            last = point;
            lines.push(format!("{:<width$} {text}", start.unwrap_or_default()));
        }
    }
    lines
}

/// What `margins` prints above its tables, read from the results `r`. Black-box StataNow/SE 19.5.
fn margins_header(
    session: &StataSession,
    r: &crate::session::ReturnStore,
    opts: &MarginsOptions,
) -> Vec<String> {
    let e = session.e_returns();
    let text = |name: &str| r.get_macro(name).unwrap_or_default().to_string();
    // As `%11.0gc`, which leaves out the commas of fractions here.
    let number = |value: Option<&StataScalar>| match value {
        Some(StataScalar::Float(x)) if x.fract() != 0.0 => {
            let cell = |digits| shown_cell(&MatrixCell::Finite(*x), &format!("%24.{digits}fc"));
            let text = (1..9).rev().map(cell).find(|text| text.len() <= 10);
            text.map_or_else(|| cell(0), |text| text.trim_end_matches('0').to_string())
        }
        Some(StataScalar::Float(x)) => shown_cell(&MatrixCell::Finite(*x), "%12.0gc"),
        _ => ".".to_string(),
    };
    let vce = r.get_macro("model_vcetype").map(str::to_string);
    let vce = vce.or_else(|| {
        r.get_macro("model_vce").map(|vce| match vce {
            "ols" | "oim" | "opg" | "eim" | "iid" => vce.to_uppercase(),
            _ => {
                let mut rest = vce.chars();
                let first = rest.next().into_iter().flat_map(char::to_uppercase);
                first.chain(rest).collect()
            }
        })
    });
    let vce = vce.filter(|_| !opts.nose && r.get_macro("vce") != Some("unconditional"));
    let mut right = vec![("Number of obs", number(r.get_scalar("N")))];
    let subpop = r.get_scalar("N_sub");
    let subpop = subpop.map(|n| ("Subpop. no. obs", number(Some(n))));
    let mut lines = Vec::new();
    for (asked, action) in [
        (opts.contrast.is_some(), ["contrast", "applying contrasts"]),
        (opts.pwcompare, ["pwcompare", "making pairwise comparisons"]),
    ] {
        if asked && r.get_macro("cmd") == Some("margins") {
            let [option, action] = action;
            lines.extend(note_lines(
                &format!(
                    "note: ignoring {option} options because there are no margins for {action}."
                ),
                78,
            ));
        }
    }
    lines.push(String::new());
    let mut left = vec![text("title")];
    let is_svy = e.get_macro("prefix") == Some("svy") && !opts.nose;
    if is_svy || left[0].len() > 45 {
        lines.extend([left.remove(0), String::new()]);
    }
    if is_svy {
        let [strata, psu] = ["N_strata", "N_psu"].map(|name| number(e.get_scalar(name)));
        let width = strata.len().max(psu.len());
        left.push(format!("Number of strata = {strata:>width$}"));
        left.push(format!("Number of PSUs   = {psu:>width$}"));
        right.push(("Population size", number(e.get_scalar("N_pop"))));
        if let Some(subpop) = subpop {
            right.extend([subpop, ("Subpop. size", number(r.get_scalar("N_subpop")))]);
        }
        right.push(("Design df", number(e.get_scalar("df_r"))));
    } else {
        right.extend(subpop);
    }
    left.resize(left.len().max(right.len() - 1), String::new());
    left.push(vce.map_or(String::new(), |vce| format!("Model VCE: {vce}")));
    let label_width = longest(right.iter().map(|(label, _)| label));
    let value_width = longest(right.iter().map(|(_, value)| value));
    for (i, left) in left.iter().enumerate() {
        let right = right.get(i).map_or(String::new(), |(label, value)| {
            format!("{label:<label_width$} = {value:>value_width$}")
        });
        let line = format!("{left}{right:>0$}", 78_usize.saturating_sub(left.len()));
        lines.extend((!line.trim().is_empty()).then(|| line.trim_end().to_string()));
    }

    let predictions = (1..).map_while(|i| {
        let label = r.get_macro(&format!("predict{i}_label"))?;
        let options = text(&format!("predict{i}_opts"));
        Some(format!("{label}, predict({options})"))
    });
    let predictions: Vec<String> = predictions.collect();
    let several = predictions.len() > 1;
    let mut settings: Vec<(String, String)> = Vec::new();
    if !several {
        let labels = ["predict_label", "predict1_label"].map(|name| r.get_macro(name));
        let label = labels.into_iter().flatten().next();
        let label = label.map_or(String::new(), |label| format!("{label}, "));
        settings.push(("Expression:".into(), label + &text("expression")));
    }
    if r.get_macro("derivatives").is_some() {
        let names = text("xvars");
        let names = names.split(' ').filter(|name| !is_base_stripe(name));
        let label = format!("{} wrt:", text("derivatives"));
        settings.push((label, names.collect::<Vec<_>>().join(" ")));
    }
    if r.get_macro("over").is_some() {
        settings.push(("Over:".into(), text("over")));
    }
    if r.get_macro("emptycells") == Some("reweight") {
        settings.push(("Empty cells:".into(), text("emptycells")));
    }
    let width = longest(settings.iter().map(|(label, _)| label));
    let mut blocks = vec![Vec::new()];
    for (label, value) in &settings {
        let words = value.split(' ').map(|word| format!(" {word}"));
        for (i, line) in fill_lines(words, 77 - width).iter().enumerate() {
            let label = if i == 0 { label } else { "" };
            blocks[0].push(format!("{label:<width$} {line}"));
        }
    }
    if several {
        let width = format!("{}._predict:", predictions.len()).len();
        let line = |(i, prediction): (usize, &String)| {
            format!("{:<width$} {prediction}", format!("{}._predict:", i + 1))
        };
        blocks.push(predictions.iter().enumerate().map(line).collect());
    }
    let r_at = r.get_matrix("at");
    if let Some(r_at) = r_at.filter(|_| !opts.given.contains("noatlegend")) {
        let words = |text: &str| text.split(' ').map(str::to_string).collect();
        let atstats = (1..).map_while(|i| r.get_macro(&format!("atstats{i}")).map(words));
        let vars = variable_names(session);
        // `over()` variables are in the names of all margins as well. A derivative alone is named
        // like its variable.
        let has_derivatives = r.get_macro("derivatives").is_some();
        let hidden = |var: &str| {
            let is_in = |(equation, name): &(String, String)| {
                let mut parts = name.split(['#', '@']);
                !(has_derivatives && equation.is_empty())
                    && parts.any(|part| stripe_variable(part) == var)
            };
            let margins = r.get_matrix("b").map(|b| b.col_stripes.iter().all(is_in));
            margins == Some(true) && !text("over").split(' ').any(|over| over == var)
        };
        let legend = at_legend(r_at, &atstats.collect::<Vec<_>>(), &vars, hidden);
        blocks.extend(several.then(Vec::new));
        blocks.last_mut().expect("a block").extend(legend);
    }
    for block in blocks.into_iter().filter(|block| !block.is_empty()) {
        lines.push(String::new());
        lines.extend(block);
    }
    lines
}

/// A note on lines of at most `width` characters, all but the first indented.
fn note_lines(note: &str, width: usize) -> Vec<String> {
    let words = note.split(' ').map(|word| format!(" {word}"));
    let mut lines = fill_lines(words, width);
    if lines.len() > 1 {
        let words = lines[1..].join(" ");
        let words = words.split(' ').map(|word| format!(" {word}"));
        lines.truncate(1);
        lines.extend(
            fill_lines(words, width - 6)
                .iter()
                .map(|line| format!("      {line}")),
        );
    }
    lines
}

/// `text`, or its start and `..` when it has more than `limit` characters.
fn cut_label(text: &str, limit: usize) -> String {
    if text.chars().count() > limit {
        text.chars().take(limit - 2).chain("..".chars()).collect()
    } else {
        text.to_string()
    }
}

/// The variables of a column name: `g#h@q` of `r2vs1.g#1.h@2bn.q`, `g@h#q` of `r2vs1.g@1.h@2bn.q`.
fn term_name(name: &str) -> String {
    let variable = |piece: &str| -> String { stripe_variable(piece).to_string() };
    let term: String = name.split_inclusive(['#', '@']).map(variable).collect();
    match term.split_once('@') {
        Some((compared, within)) => format!("{compared}@{}", within.replace('@', "#")),
        None => term,
    }
}

/// Whether a part of a contrast's name has an operator, as `r2vs1.g` and `p1.g` have.
fn has_operator(part: &str) -> bool {
    stripe_level(part).starts_with(|c: char| c.is_ascii_alphabetic())
}

/// Whether each dimension that a contrast covers has an operator, so that it is not only tested.
fn compares_all(name: &str) -> bool {
    let compared = name.split('@').next().unwrap_or_default();
    compared.split('#').all(has_operator)
}

/// The number of a level that stands before letters, as in `2bn`.
fn level_number(text: &str) -> i64 {
    let digits = text.trim_end_matches(|c: char| !c.is_ascii_digit());
    digits.parse().unwrap_or_default()
}

/// A part of the name of a contrast, as `margins` prints it.
enum ContrastPiece {
    /// `(linear)`, `(joint)`.
    Word(String),
    /// `(2 vs 1)`, and the two sides cut to the width of the column.
    Versus(String, [String; 2]),
}

/// A line of a row's name, and what separates it from the bar.
type NameLine = (String, &'static str);

/// How `margins` names the rows of a table. Black-box StataNow/SE 19.5.
struct RowNames<'a> {
    dataset: &'a crate::dataset::StataDataset,
    vars: Vec<String>,
    /// `nofvlabel`.
    unlabelled: bool,
    /// The characters that the first column may have.
    widest: usize,
    /// The digits of the longest level of each variable, and of the longest that one is compared
    /// with. Black-box StataNow/SE 19.5: a number is padded to them, except in a margin without
    /// another variable; labelled levels count with their number.
    digits: BTreeMap<String, [usize; 2]>,
}

impl RowNames<'_> {
    fn short(&self, name: &str, width: usize) -> String {
        crate::estimation::estout::abbrev_row_label(name, width - 1, true, &self.vars)
    }

    /// The value label of a variable; `L.g` has that of `g`.
    fn label_name(&self, var: &str) -> Option<&String> {
        let ts = crate::dataset::ts_ops::parse_ts_varname(var);
        let var = ts.as_ref().map_or(var, |ts| &ts.var);
        let name = self.dataset.variable(var)?.value_label_name.as_ref();
        name.filter(|_| !self.unlabelled)
    }

    fn label(&self, var: &str, level: i64) -> Option<String> {
        let labels = self.dataset.value_labels().get(self.label_name(var)?)?;
        labels.get(&i32::try_from(level).ok()?).cloned()
    }

    fn text(&self, var: &str, level: i64) -> String {
        self.label(var, level).unwrap_or_else(|| level.to_string())
    }

    /// The number of a level as wide as its variable needs, for `other` where one is compared with.
    fn number(&self, &(level, var): &(i64, &str), other: bool) -> String {
        let digits = self.digits.get(var).map_or(0, |d| d[usize::from(other)]);
        format!("{level:>digits$}")
    }

    /// The label of a level, or that number.
    fn padded(&self, level: &(i64, &str), other: bool) -> String {
        let label = self.label(level.1, level.0);
        label.unwrap_or_else(|| self.number(level, other))
    }

    fn measure(&mut self, name: &str) {
        for part in name.split(['#', '@']) {
            let level = stripe_level(part);
            let levels = level.trim_start_matches(|c: char| c.is_ascii_alphabetic());
            let operator = &level[..level.len() - levels.len()];
            if levels.is_empty() || operator.starts_with(['p', 'q']) {
                continue;
            }
            let (level, other) = levels.split_once("vs").unwrap_or((levels, levels));
            let mut found = [level, other].map(|level| level_number(level).to_string().len());
            match operator.chars().next() {
                // Both sides of a pair have one width.
                None => found = [found[0].max(found[1]); 2],
                Some('g') => found[1] = 0,
                _ => {}
            }
            let digits = self.digits.entry(stripe_variable(part).to_string());
            let digits = digits.or_default();
            *digits = [digits[0].max(found[0]), digits[1].max(found[1])];
        }
    }

    fn is_labelled(&self, levels: &[(i64, &str)]) -> bool {
        let mut labels = levels.iter().map(|(level, var)| self.label(var, *level));
        labels.any(|label| label.is_some())
    }

    /// The heading of the term of a column.
    fn term(&self, name: &str) -> Vec<NameLine> {
        let term = term_name(name);
        let pieces = term.split_inclusive(['#', '@']).map(|piece| {
            let var = piece.trim_end_matches(['#', '@']);
            self.short(var, self.widest) + &piece[var.len()..]
        });
        let lines = fill_lines(pieces, self.widest - 1);
        let last = lines.len() - 1;
        let end = |i| if i == last { " " } else { "" };
        let lines = lines.into_iter().enumerate();
        lines.map(|(i, line)| (line, end(i))).collect()
    }

    /// `texts` on one line, or on several where they do not fit or labels are to be on their own.
    fn levels(&self, texts: Vec<String>, labelled: bool, breaks: bool) -> Vec<NameLine> {
        let joined = texts.join("#");
        if labelled && (breaks || joined.chars().count() > self.widest - 2) {
            let last = texts.len() - 1;
            let end = |i| if i == last { "  " } else { " #" };
            let texts = texts.into_iter().enumerate();
            return texts.map(|(i, text)| (text, end(i))).collect();
        }
        let lines = match labelled {
            true => vec![joined],
            false => {
                let pieces = texts.iter().map(|text| format!(" {text}"));
                fill_lines(pieces, self.widest - 2)
            }
        };
        lines.into_iter().map(|line| (line, "  ")).collect()
    }

    /// The levels of a margin.
    fn margin(&self, levels: &[(i64, &str)]) -> Vec<NameLine> {
        let texts = levels.iter().map(|level| match levels.len() {
            1 => self.text(level.1, level.0),
            _ => self.padded(level, false),
        });
        let texts = texts.map(|text| cut_label(&text, self.widest - 2));
        self.levels(texts.collect(), self.is_labelled(levels), false)
    }

    /// The levels that a pairwise comparison compares, on one line or on three or more.
    fn pair(&self, name: &str) -> Vec<NameLine> {
        // The `c.x` of `2vs1.g#c.x`, of `pwcompare`, has no levels.
        let parts = name.split('#').filter_map(|part| {
            let (a, b) = stripe_level(part).split_once("vs")?;
            Some([a, b].map(|level| (level_number(level), stripe_variable(part))))
        });
        let parts: Vec<[(i64, &str); 2]> = parts.collect();
        let sides = [0, 1].map(|side| parts.iter().map(|part| part[side]).collect::<Vec<_>>());
        let labelled = sides.iter().any(|levels| self.is_labelled(levels));
        let room = self.widest - 2;
        let texts = |levels: &[(i64, &str)], limit: usize, by_number: bool| -> Vec<String> {
            let texts = levels.iter().map(|level| match by_number {
                true => self.number(level, false),
                false => self.padded(level, false),
            });
            let mut texts: Vec<String> = texts.map(|text| cut_label(&text, limit)).collect();
            if texts.len() > 1 {
                texts[0].insert(0, '(');
                texts.last_mut().expect("a level").push(')');
            }
            texts
        };
        // Black-box StataNow/SE 19.5: labels of the second side alone show only if all fits on one
        // line, and do not count for the mark.
        let by_number = parts.len() > 1 && !self.is_labelled(&sides[0]);
        let mark = if by_number { " " } else { "#" };
        let limit = if parts.len() > 1 { usize::MAX } else { room };
        let fits = |text: &str| text.chars().count() <= room;
        let mut whole = sides
            .each_ref()
            .map(|side| texts(side, limit, false).join(mark));
        let line = whole.join(" vs ");
        if fits(&line) {
            return vec![(line, "  ")];
        }
        if by_number {
            whole = sides
                .each_ref()
                .map(|side| texts(side, limit, true).join(mark));
            // The blank behind "vs" is missing, but counts.
            if fits(&whole.join(" vs ")) {
                return vec![(whole.join(" vs"), "  ")];
            }
        }
        let [a, b] = match whole.iter().all(|side| fits(side)) {
            true => whole.map(|side| vec![(side, "  ")]),
            false => sides.map(|side| {
                let texts = texts(&side, room - 1, by_number);
                self.levels(texts, labelled && !by_number, true)
            }),
        };
        [a, vec![("vs".to_string(), "  ")], b].concat()
    }

    /// What a part of a contrast's name stands for; `joint` for one that has no operator.
    fn contrast_piece(&self, part: &str, joint: bool) -> ContrastPiece {
        const POLYNOMIALS: [&str; 9] = [
            "linear",
            "quadratic",
            "cubic",
            "quartic",
            "quintic",
            "sextic",
            "septic",
            "octic",
            "nonic",
        ];
        let var = stripe_variable(part);
        let level = stripe_level(part);
        let operator = level.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let (operator, levels) = level.split_at(level.len() - operator.len());
        let (level, other) = match levels.split_once("vs") {
            Some((level, other)) => (level, Some(other)),
            None => (levels, None),
        };
        let (level, other) = (level_number(level), other.map(level_number));
        let versus = match (operator.chars().next(), other) {
            (None, _) if joint => return ContrastPiece::Word("(joint)".to_string()),
            (None, _) => Versus::Base,
            (Some('p' | 'q'), _) => {
                let name = POLYNOMIALS.get((level as usize).wrapping_sub(1));
                let name = name.map_or(format!("degree {level}"), |name| name.to_string());
                return ContrastPiece::Word(format!("({name})"));
            }
            (Some('h' | 'j'), Some(other)) => Versus::Remaining(other),
            (Some('h'), None) => Versus::Later,
            (Some('j'), None) => Versus::Earlier,
            (_, Some(other)) => Versus::Level(other),
            (_, None) => Versus::Mean,
        };
        let [_, other] = versus.sides(level, |level| self.padded(&(level, var), true));
        let text = self.text(var, level);
        let indent = self.padded(&(level, var), false).len() - text.len();
        let indent = " ".repeat(indent);
        let whole = format!("{indent}({text} vs {other})");
        let [a, b] = [text, other].map(|side| cut_label(&side, self.widest - 3));
        ContrastPiece::Versus(whole, [format!("({a}"), format!("{b})")])
    }

    /// A contrast, or for `joint` the contrasts that differ in the levels of the dimensions
    /// without an operator only.
    fn contrast(&self, name: &str, joint: bool) -> Vec<NameLine> {
        let (compared, within) = name.split_once('@').unwrap_or((name, ""));
        let within = within.replace('@', "#");
        let within = stripe_levels(&within).unwrap_or_default();
        let joint_only = joint && !compared.split('#').any(has_operator);
        let parts = compared.split('#').filter(|_| !joint_only);
        let pieces: Vec<_> = parts.map(|part| self.contrast_piece(part, joint)).collect();
        let mut compared_parts = compared.split('#');
        let labelled = compared_parts.any(|part| self.label_name(stripe_variable(part)).is_some());
        let mark = if labelled || self.is_labelled(&within) {
            "#"
        } else {
            " "
        };
        let levels = within.iter().map(|level| self.padded(level, false));
        let levels: Vec<String> = levels.collect();
        let whole = |piece: &ContrastPiece| match piece {
            ContrastPiece::Word(text) | ContrastPiece::Versus(text, _) => text.clone(),
        };
        let mut texts: Vec<String> = pieces.iter().map(whole).collect();
        texts.extend((!levels.is_empty()).then(|| levels.join(mark)));
        let room = self.widest - 2;
        let line = texts.join(" ");
        if line.chars().count() <= room {
            return vec![(line, "  ")];
        }
        let mut lines: Vec<String> = Vec::new();
        let mut open = false;
        for piece in pieces {
            match piece {
                ContrastPiece::Versus(text, [a, b]) if text.chars().count() > room => {
                    lines.extend([a, "vs".to_string(), b]);
                    open = false;
                }
                ContrastPiece::Word(text) | ContrastPiece::Versus(text, _) => {
                    add_word(&mut lines, &text, room, &mut open);
                }
            }
        }
        for level in levels {
            let long = level.chars().count() > self.widest - 3;
            let level = if long {
                cut_label(&level, self.widest - 4)
            } else {
                level
            };
            add_word(&mut lines, &level, room, &mut open);
        }
        lines.into_iter().map(|line| (line, "  ")).collect()
    }
}

/// Add a word to the last of the `lines` if that is `open` and has room, else to a new one.
fn add_word(lines: &mut Vec<String>, word: &str, room: usize, open: &mut bool) {
    match lines.last_mut() {
        Some(line) if *open && line.chars().count() + 1 + word.chars().count() <= room => {
            line.push(' ');
            line.push_str(word);
        }
        _ => lines.push(word.to_string()),
    }
    *open = true;
}

/// What a line of a table shows behind the bar: the text, and for `r(PT)` its numbers and the note
/// or the letters after them.
#[derive(Default)]
struct RowCells {
    text: String,
    values: Vec<MatrixCell>,
    note: String,
}

/// A line of a table of `margins` below its titles.
enum TableLine {
    Divider,
    /// The heading of a derivative, and what is behind the bar.
    Equation(String, String),
    Row(NameLine, RowCells),
}

/// A line of a table as `r(PT)` has it.
struct StoredRow {
    title: String,
    align: &'static str,
    separator: &'static str,
    note: String,
    values: Vec<MatrixCell>,
}

/// A table that `margins` prints.
#[derive(Default)]
struct PrintedTable {
    lines: Vec<String>,
    /// `PT_wald`, `PT_g`, `PT`, `PT_vs`, or empty if it is not in `r()`.
    name: &'static str,
    /// The titles of its columns, each with the number of columns below it.
    titles: Vec<Vec<(String, usize)>>,
    formats: Vec<String>,
    rows: Vec<StoredRow>,
}

impl PrintedTable {
    /// Leave the first table of a name in `r()`, for programs that draw it elsewhere. Black-box
    /// StataNow/SE 19.5: a row for each line, with `.b` where that has no number, and nothing if
    /// all rows are hidden.
    fn store(&self, r: &mut crate::session::ReturnStore) {
        let name = self.name;
        if name.is_empty() || self.rows.is_empty() || r.get_matrix(name).is_some() {
            return;
        }
        let mut set = |part: &str, texts: &mut dyn Iterator<Item = String>| {
            let texts: Vec<String> = texts.map(|text| format!("`\"{text}\"'")).collect();
            r.set_macro(format!("{name}_{part}"), texts.join(" "));
        };
        for (i, titles) in (1..).zip(&self.titles) {
            set(
                &format!("ctitles{i}"),
                &mut titles.iter().map(|title| title.0.clone()),
            );
            set(
                &format!("cspans{i}"),
                &mut titles.iter().map(|title| title.1.to_string()),
            );
        }
        set("cformats", &mut self.formats.iter().cloned());
        set(
            "rtitles",
            &mut self.rows.iter().map(|row| row.title.clone()),
        );
        set(
            "raligns",
            &mut self.rows.iter().map(|row| row.align.to_string()),
        );
        set(
            "rseps",
            &mut self.rows.iter().map(|row| row.separator.to_string()),
        );
        set("rnotes", &mut self.rows.iter().map(|row| row.note.clone()));
        let has_legend = |titles: &Vec<(String, usize)>| titles.iter().any(|t| t.0 == "Legend");
        let counts = [
            ("k_ctitles", self.titles.len()),
            (
                "has_legend",
                usize::from(self.titles.iter().any(has_legend)),
            ),
            ("has_cnotes", 0),
        ];
        for (part, count) in counts {
            r.set_scalar(
                format!("{name}_{part}"),
                StataScalar::from_f64(count as f64),
            );
        }
        let names =
            |letter: char, n: usize| (1..=n).map(move |i| (String::new(), format!("{letter}{i}")));
        let n = self.formats.len();
        let rows = names('r', self.rows.len()).collect();
        let mut table = matrix(rows, names('c', n).collect(), Vec::new());
        for row in &self.rows {
            let blank = MatrixCell::Missing(StataMissing::B);
            table
                .values
                .extend((0..n).map(|j| row.values.get(j).copied().unwrap_or(blank)));
        }
        r.set_matrix(name, table);
        let tables = format!("{} {name}", r.get_macro("put_tables").unwrap_or_default());
        r.set_macro("put_tables", tables.trim_start());
    }
}

/// The rows of a table of `margins`.
#[derive(Default)]
struct TableRows {
    /// The width for the names of the derivatives, the base levels as `0b.g`.
    equation_width: usize,
    lines: Vec<TableLine>,
    vsquish: bool,
    eq: Option<String>,
    /// The term of the last row, and whether it has a heading.
    last: Option<(String, bool)>,
}

impl TableRows {
    /// The heading of a derivative, unless the last row belongs to it already.
    fn equation(&mut self, eq: &str, title: String, note: &str) {
        if self.eq.as_deref() != Some(eq) {
            self.lines.push(TableLine::Divider);
            self.equation_width = self.equation_width.max(eq.len() + 1);
            if !eq.is_empty() {
                self.lines
                    .push(TableLine::Equation(title, note.to_string()));
            }
            self.eq = Some(eq.to_string());
            self.last = None;
        }
    }

    fn row(&mut self, term: &str, heading: Vec<NameLine>, name: Vec<NameLine>, numbers: RowCells) {
        let has_heading = !heading.is_empty();
        if self.last.as_ref().is_none_or(|last| last.0 != term) {
            if self.last.as_ref().is_some_and(|last| last.1 || has_heading) && !self.vsquish {
                self.blank();
            }
            self.lines(heading, RowCells::default());
        }
        self.last = Some((term.to_string(), has_heading));
        self.lines(name, numbers);
    }

    fn blank(&mut self) {
        self.lines(vec![(String::new(), "")], RowCells::default());
    }

    /// The lines of a name, the last one with the numbers.
    fn lines(&mut self, mut name: Vec<NameLine>, numbers: RowCells) {
        let last = name.pop().map(|line| TableLine::Row(line, numbers));
        let row = |line| TableLine::Row(line, RowCells::default());
        self.lines.extend(name.into_iter().map(row));
        self.lines.extend(last);
    }

    /// The table, whose first column grows by one when a name or a level needs it (the name of a
    /// derivative only without `vsquish`). `body` is the width of the numbers.
    fn draw(
        self,
        names: &RowNames,
        titles: &[String],
        body: usize,
        notes: &[String],
    ) -> PrintedTable {
        let widths = self.lines.iter().map(|line| match line {
            TableLine::Row((text, end), _) => {
                let goes_on = text.ends_with(['#', '@']) || end.ends_with('#');
                text.chars().count() + end.len() + usize::from(goes_on)
            }
            _ => 0,
        });
        let equations = if self.vsquish { 0 } else { self.equation_width };
        let width = widths.max().unwrap_or(0).max(equations);
        let width = width.clamp(13, names.widest.max(13));
        let mut rows: Vec<StoredRow> = Vec::new();
        let mut separator = "";
        for line in &self.lines {
            let no_values = Vec::new();
            let (title, align, note, values) = match line {
                TableLine::Divider => {
                    separator = if rows.is_empty() { "" } else { "sep" };
                    continue;
                }
                TableLine::Equation(name, note) => (name.clone(), "left", note.trim(), &no_values),
                TableLine::Row((text, end), cells) => {
                    let (title, align) = match (text.as_str(), end.len()) {
                        ("Joint", _) => ("Joint ".to_string(), "right"),
                        (_, 2) => (format!("{text}{}", end.trim()), "level"),
                        _ => (text.clone(), "right"),
                    };
                    (title, align, cells.note.as_str(), &cells.values)
                }
            };
            rows.push(StoredRow {
                title,
                align,
                separator: std::mem::take(&mut separator),
                note: note.to_string(),
                values: values.clone(),
            });
        }
        let rule = "-".repeat(width + 1 + body);
        let mut out = vec![rule.clone()];
        out.extend(titles.iter().map(|title| format!("{:width$}|{title}", "")));
        out.extend(self.lines.into_iter().map(|line| match line {
            TableLine::Divider => format!("{}+{}", "-".repeat(width), "-".repeat(body)),
            TableLine::Equation(name, note) if name.is_empty() => format!("{name:width$} {note}"),
            TableLine::Equation(name, note) => {
                format!("{:<width$}|{note}", names.short(&name, width))
            }
            TableLine::Row((text, end), numbers) => {
                format!("{text:>0$}{end}|{1}", width - end.len(), numbers.text)
            }
        }));
        out.push(rule);
        out.extend(
            notes
                .iter()
                .flat_map(|note| note_lines(note, width + 1 + body)),
        );
        PrintedTable {
            lines: out,
            rows,
            ..PrintedTable::default()
        }
    }
}

/// The tables of estimates that `margins` prints.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EstimatesTable {
    Margins,
    Contrasts,
    Pairs,
    /// The margins with their group letters.
    Groups,
}

/// Prints the results of one run of `margins`.
struct MarginsPrinter<'a> {
    session: &'a StataSession,
    opts: &'a MarginsOptions,
    /// `r()`, or `e()` for posted results.
    results: &'a crate::session::ReturnStore,
    tables: &'a RunTables,
    level: f64,
}

impl MarginsPrinter<'_> {
    fn given(&self, name: &str) -> bool {
        self.opts.given.contains(name)
    }

    /// How the rows of `table` are named.
    fn names(&self, table: &StataMatrix, widest: usize) -> RowNames<'_> {
        let mut names = RowNames {
            dataset: self.session.dataset(),
            vars: variable_names(self.session),
            unlabelled: self.given("nofvlabel"),
            widest,
            digits: BTreeMap::new(),
        };
        let columns = table.col_stripes.iter();
        columns.for_each(|(_, name)| names.measure(name));
        names
    }

    fn rows(&self) -> TableRows {
        let vsquish = self.given("vsquish");
        TableRows {
            vsquish,
            ..TableRows::default()
        }
    }

    /// Whether the tests of contrasts are shown.
    fn has_wald(&self) -> bool {
        let shown = self.opts.contrast.as_ref();
        self.results.get_macro("cmd") == Some("contrast")
            && !shown.is_some_and(|shown| shown.nowald)
            && !self.given("nose")
    }

    /// The tables, each with what belongs to it.
    fn all_tables(&self) -> Vec<PrintedTable> {
        use EstimatesTable::{Contrasts, Groups, Margins, Pairs};
        let (opts, method) = (self.opts, self.tables.method);
        let none = McompareMethod::NoAdjust;
        let asked = opts.mcompare.filter(|asked| *asked != none);
        let is_contrast = self.results.get_macro("cmd") == Some("contrast");
        // The adjusted tables of a run, with the number of comparisons or why there is none.
        let adjusted = |mut tables: Vec<PrintedTable>| {
            if let Some(asked) = asked.filter(|_| !tables.is_empty()) {
                let asked = asked.as_stata_name();
                if method != none {
                    tables.insert(0, self.comparisons());
                } else {
                    let option = match self.tables.pairs {
                        Some(_) => asked.to_string(),
                        None => format!("mcompare({asked})"),
                    };
                    let pairs = self.tables.pairs.as_ref().map(|pairs| &pairs.table_vs);
                    let why = match pairs.unwrap_or(&self.tables.shown).cols {
                        1 => "there is only one comparison",
                        _ => "all terms provide only one comparison",
                    };
                    let note = format!("note: option {option} ignored since {why}");
                    tables[0].lines.splice(0..0, note_lines(&note, 78));
                }
            }
            tables
        };
        let effects = |kind, [pvalues, limits, both]: [bool; 3]| {
            let forms = [
                (pvalues, [true, false]),
                (limits, [false, true]),
                (both, [true; 2]),
            ];
            let forms = forms.into_iter().filter(|(shown, _)| *shown);
            forms.map(|(_, form)| self.estimates(kind, form)).collect()
        };
        if self.tables.pairs.is_some() {
            let [groups, margins] = opts.pwcompare_margins;
            let mut out = Vec::new();
            if groups {
                let mut table = self.estimates(Groups, [false; 2]);
                let is_note = table.rows.is_empty();
                if !(is_note || margins || opts.coeflegend) {
                    table.name = "PT";
                }
                out.extend(if is_note {
                    vec![table]
                } else {
                    adjusted(vec![table])
                });
            }
            let mut forms = opts.pwcompare_effects;
            if opts.coeflegend {
                out.push(self.estimates(Margins, [true; 2]));
            } else {
                out.extend(margins.then(|| self.estimates(Margins, [false, true])));
                forms[1] |= !(groups || margins || forms.contains(&true));
            }
            out.extend(adjusted(effects(Pairs, forms)));
            return out;
        }
        if !is_contrast {
            let form = match opts.coeflegend {
                true => [true; 2],
                false => [!self.given("nopvalues"), !self.given("noci")],
            };
            return adjusted(vec![self.estimates(Margins, form)]);
        }
        let shown = opts.contrast.clone().unwrap_or_default();
        let mut out = Vec::new();
        out.extend(self.has_wald().then(|| self.wald()));
        let mut forms = shown.effects;
        let mut names = self.tables.table.col_stripes.iter().map(|(_, name)| name);
        let operators = names.any(|name| compares_all(name));
        forms[1] |= !(shown.noeffects || forms.contains(&true))
            && (operators || shown.nowald || self.given("nose") || asked.is_some());
        let mut estimates = effects(Contrasts, forms);
        if opts.coeflegend {
            estimates.fill_with(|| self.estimates(Contrasts, [true; 2]));
        }
        // Black-box StataNow/SE 19.5: below the tests, adjusted limits are not in `r()`.
        if method != none && self.has_wald() && !forms[0] {
            estimates.iter_mut().for_each(|table| table.name = "");
        }
        out.extend(adjusted(estimates));
        out
    }

    /// The table of estimates, with p-values and with confidence limits.
    fn estimates(&self, kind: EstimatesTable, [tests, limits]: [bool; 2]) -> PrintedTable {
        use EstimatesTable::{Contrasts, Groups, Margins, Pairs};
        let (opts, r) = (self.opts, self.results);
        let table = match &self.tables.pairs {
            Some(pairs) if kind == Pairs => &pairs.table_vs,
            _ => &self.tables.shown,
        };
        let is_plain = r.get_macro("cmd") == Some("margins");
        let is_legend = opts.coeflegend && matches!(kind, Margins | Contrasts);
        let derivative = r.get_macro("derivatives");
        let (over, statistic) = match (kind, derivative) {
            (_, derivative) if is_plain => ("", derivative.unwrap_or("Margin")),
            (Contrasts | Pairs, Some(derivative)) => ("Contrast", derivative),
            (Contrasts | Pairs, None) => ("", "Contrast"),
            _ => ("", "Margin"),
        };
        let method = match kind {
            Groups | Pairs => self.tables.method.title(),
            Margins if self.tables.pairs.is_some() => McompareMethod::NoAdjust.title(),
            _ if self.tables.method == McompareMethod::NoAdjust => "",
            _ => self.tables.method.title(),
        };

        let cformat = opts.cformat.as_deref().unwrap_or("%9.0g");
        let mut columns = vec![(0, cformat, 11), (1, cformat, 11)];
        if tests {
            columns.push((2, opts.sformat.as_deref().unwrap_or("%8.2f"), 9));
            columns.push((3, opts.pformat.as_deref().unwrap_or("%5.3f"), 8));
        }
        if limits {
            columns.extend([(4, cformat, if tests { 13 } else { 14 }), (5, cformat, 12)]);
        }
        let mut body: usize = columns.iter().map(|(_, _, width)| width).sum();
        let mut titles = vec![format!("{over:>11}"), format!("{statistic:>11}")];
        // The method stands above the middle of what it adjusts.
        let vcetype = r.get_macro("vcetype").unwrap_or_default();
        titles[0] = format!("{:<1$}{vcetype}", titles[0], 18 - vcetype.len() / 2);
        titles[1] += "   std. err.";
        let middles = [(tests, 33), (limits, if tests { 54 } else { 38 })];
        for (_, middle) in middles.iter().filter(|m| m.0 && !method.is_empty()) {
            let start = middle - method.len().div_ceil(2);
            titles[0] = format!("{:<start$}{method}", titles[0]);
        }
        let own = |title: &str| (title.to_string(), 1);
        let above_two = |title: &str| match title {
            "" => [own(""), own("")],
            _ => [(title.to_string(), 2), (String::new(), 0)],
        };
        let mut above = vec![own(over), own(vcetype)];
        let mut below = vec![own(statistic), own("std. err.")];
        let symbol = r.get_scalar("df_r").map_or("z", |_| "t");
        if tests {
            titles[1] += &format!("{symbol:>7}    P>|{symbol}|");
            above.extend(above_two(method));
            below.extend([own(symbol), own(&format!("P>|{symbol}|"))]);
        }
        if limits {
            let limits = format!("[{}% conf. interval]", fmt_g(self.level));
            titles[1] += &format!("{limits:>25}");
            above.extend(above_two(method));
            below.extend(above_two(&limits));
        }
        let mut formats: Vec<String> = columns.iter().map(|column| column.1.to_string()).collect();
        let mut letters = Vec::new();
        match kind {
            Groups => {
                letters = match &self.tables.groups {
                    Some((Some(letters), _)) => letters.clone(),
                    _ => {
                        let note = "Note: Too many groups to be reported in a table.";
                        return PrintedTable {
                            lines: vec![note.to_string()],
                            ..PrintedTable::default()
                        };
                    }
                };
                let longest = letters.iter().map(String::len).max().unwrap_or(0);
                body = (if method.len() > 9 { 35 } else { 32 }).max(25 + longest);
                for (title, last) in titles.iter_mut().zip([method, "groups"]) {
                    *title = format!("{title}{last:>0$}", body - title.len());
                }
                above.extend([own(""), own(method)]);
                below.extend([own(""), own("groups")]);
                formats.resize(4, "%9.0g".to_string());
            }
            _ if opts.nose || is_legend => {
                columns.truncate(1);
                let legend = if is_legend { "   Legend" } else { "" };
                titles = vec![format!("{over:>11}"), format!("{statistic:>11}{legend}")];
                titles.retain(|title| !title.trim().is_empty());
                above.splice(1.., vec![own(""); formats.len() - 1]);
                below = above.clone();
                (below[0], below[1]) = (own(statistic), own(legend.trim()));
                body = if is_plain { 64 } else { body };
            }
            _ => {}
        }

        let names = self.names(table, 78_usize.saturating_sub(body).max(13));
        let by_equation = table.col_stripes.iter().any(|(eq, _)| !eq.is_empty());
        let bases = self.given("baselevels") || self.given("allbaselevels");
        let shown = |j: &usize| by_equation || bases || !is_base_stripe(&table.col_stripes[*j].1);
        let mut shown: Vec<usize> = (0..table.cols).filter(shown).collect();
        if opts.pwcompare_sort {
            let same_term = |a: &usize, b: &usize| {
                let [a, b] = [a, b].map(|j| &table.col_stripes[*j]);
                a.0 == b.0 && term_name(&a.1) == term_name(&b.1)
            };
            let value = |j: &usize| match table.values[*j] {
                MatrixCell::Finite(x) => x,
                MatrixCell::Missing(_) => f64::INFINITY,
            };
            for term in shown.chunk_by_mut(same_term) {
                term.sort_by(|a, b| value(a).total_cmp(&value(b)));
            }
        }
        let mut levels_of: BTreeMap<&str, BTreeSet<i64>> = BTreeMap::new();
        let levels = |j: &usize| stripe_levels(&table.col_stripes[*j].1);
        for (level, var) in shown.iter().filter_map(levels).flatten() {
            levels_of.entry(var).or_default().insert(level);
        }
        let error = if kind == Pairs { "error_vs" } else { "error" };
        let error = r.get_matrix(error).map(|error| &error.values);
        let positive = |cell: &MatrixCell| matches!(cell, MatrixCell::Finite(x) if *x > 0.0);
        let mut rows = self.rows();
        for &j in &shown {
            let (eq, name) = &table.col_stripes[j];
            let title = stripe_levels(eq).map_or(eq.clone(), |l| plain_level(&l[0]));
            if is_base_stripe(eq) {
                rows.equation(eq, title, "  (base outcome)");
                continue;
            }
            rows.equation(eq, title, "");
            let cell = |row: usize| &table.values[row * table.cols + j];
            let failed = error.and_then(|error| error.get(j)).is_some_and(positive);
            let marked = is_marked_omitted(name);
            let nothing = matches!(kind, Contrasts | Pairs)
                && !opts.nose
                && *cell(0) == MatrixCell::Finite(0.0)
                && !positive(cell(1));
            // `nose` hides none.
            if kind != Pairs && !opts.nose && (failed || marked || nothing) {
                let hides = match is_plain && self.tables.empty.contains(name) {
                    true => self.given("noemptycells switch"),
                    false => self.given("noomitted"),
                };
                if hides {
                    continue;
                }
            }
            let shown = |(row, fmt, width): &(usize, &str, usize)| match cell(*row) {
                MatrixCell::Missing(_) if kind == Groups => {
                    let zero = shown_cell(&MatrixCell::Finite(0.0), fmt);
                    format!("{zero:>width$}")
                }
                cell => format!("{:>width$}", shown_cell(cell, fmt)),
            };
            let without = |value: MatrixCell, text: &str, note: &str| RowCells {
                text: format!("{text:>11}  {note}"),
                values: vec![value],
                note: note.to_string(),
            };
            let zero = |note| without(MatrixCell::Finite(0.0), "0", note);
            let missing = MatrixCell::Missing(StataMissing::Dot);
            let mut numbers = match () {
                () if is_legend => {
                    let value = if marked { &missing } else { cell(0) };
                    let mark = if eq.is_empty() { "" } else { ":" };
                    let note = format!("_b[{eq}{mark}{name}]");
                    without(*value, &shown_cell(value, cformat), &note)
                }
                () if failed => without(missing, ".", "(not estimable)"),
                () if is_base_stripe(name) => zero("(base)"),
                () if marked && by_equation => zero("(empty)"),
                () if marked || nothing => zero("(omitted)"),
                () => RowCells {
                    text: columns.iter().map(shown).collect(),
                    values: columns.iter().map(|column| *cell(column.0)).collect(),
                    note: String::new(),
                },
            };
            if let Some(letters) = letters.get(j).filter(|l| !failed && !l.is_empty()) {
                numbers.text += &format!("{letters:>0$}", body - 22);
                numbers.note = letters.trim().to_string();
            }
            let (heading, lines) = match (kind, stripe_levels(name)) {
                (Contrasts, _) => (names.term(name), names.contrast(name, false)),
                (Pairs, _) => (names.term(name), names.pair(name)),
                (_, None) => {
                    let name = names.short(name.trim_start_matches("o."), names.widest);
                    (Vec::new(), vec![(name, " ")])
                }
                (_, Some(levels)) => match levels.as_slice() {
                    [one]
                        if one.0 < 1000
                            && levels_of[one.1].len() == 1
                            && names.label(one.1, one.0).is_none() =>
                    {
                        let name = names.short(&plain_level(one), names.widest);
                        (Vec::new(), vec![(name, " ")])
                    }
                    levels => (names.term(name), names.margin(levels)),
                },
            };
            let term = if heading.is_empty() {
                name.clone()
            } else {
                term_name(name)
            };
            rows.row(&term, heading, lines, numbers);
        }
        let mut notes = Vec::new();
        if kind == Groups {
            notes.push(format!(
                "Note: Margins sharing a letter in the group label are not significantly \
                 different at the {}% level.",
                shown_cell(&MatrixCell::Finite(100.0 - self.level), "%9.0g")
            ));
        }
        // `dydx(2.g)`, which implies `continuous`, has the note as well.
        let is_level = |name: &str| stripe_levels(name).is_some();
        let mut xvars = r.get_macro("xvars").unwrap_or_default().split(' ');
        if let Some(derivative) =
            derivative.filter(|_| !self.given("continuous") && xvars.any(is_level))
        {
            notes.push(format!(
                "Note: {derivative} for factor levels is the discrete change from the base level."
            ));
        }
        let mut table = PrintedTable {
            name: match kind {
                Margins | Contrasts => "PT",
                Pairs => "PT_vs",
                Groups => "PT_g",
            },
            titles: vec![above, below],
            formats,
            ..rows.draw(&names, &titles, body, &notes)
        };
        if titles.len() == 1 {
            table.titles.remove(0);
        }
        let clusters = r.get_macro("clustvar").zip(r.get_scalar("N_clust"));
        let clusters = clusters.filter(|_| r.get_macro("vce") == Some("unconditional"));
        if let Some((name, StataScalar::Float(n))) = clusters {
            let n = shown_cell(&MatrixCell::Finite(*n), "%12.0fc");
            let note = format!("(Std. err. adjusted for {n} clusters in {name})");
            let width = table.lines[0].len();
            table.lines.insert(0, format!("{note:>width$}"));
        }
        table
    }

    /// The tests of the terms of `contrast`.
    fn wald(&self) -> PrintedTable {
        let (r, table) = (self.results, &self.tables.shown);
        // After `nose`, there are no tests in `e()`.
        let title = match r.get_matrix("chi2").is_none() && r.get_scalar("df_r").is_some() {
            true => "F",
            false => "chi2",
        };
        // Those that a run posted are not adjusted for the survey design.
        let is_adjusted_for_survey = self.opts.adjusts_for_survey(self.session);
        let replayed = std::ptr::eq(r, self.session.e_returns()) && is_adjusted_for_survey;
        let tests = match replayed {
            true => survey_tests(r),
            false => BTreeMap::new(),
        };
        let [df, statistic, p] = ["df", title, "p"].map(|name| {
            let cells = tests.get(name).or(r.get_matrix(name));
            let cells = cells.map(|matrix| matrix.values.clone());
            cells.unwrap_or_default()
        });
        // The columns of a term, and the names of the contrasts that are tested together.
        type Test<'a> = (String, &'a str, Vec<usize>);
        let mut terms: Vec<(&str, String, Vec<Test<'_>>)> = Vec::new();
        for (j, (eq, name)) in table.col_stripes.iter().enumerate() {
            let term = term_name(name);
            if terms
                .last()
                .is_none_or(|last| (last.0, &last.1) != (eq, &term))
            {
                terms.push((eq, term, Vec::new()));
            }
            let part = |part: &str| match has_operator(part) {
                true => part.to_string(),
                false => stripe_variable(part).to_string(),
            };
            let (compared, within) = name.split_once('@').unwrap_or((name, ""));
            let key = compared.split('#').map(part).collect::<Vec<_>>().join("#") + "@" + within;
            let tests = &mut terms.last_mut().expect("a term").2;
            match tests.iter_mut().find(|test| test.0 == key) {
                Some(test) => test.2.push(j),
                None => tests.push((key, name, vec![j])),
            }
        }
        let testable = |i: usize| df.get(i).is_some_and(|df| *df != MatrixCell::Finite(0.0));
        let method = self.tables.method;
        let is_adjusted = method != McompareMethod::NoAdjust;
        let mut place = 0;
        let mut single = false;
        for (_, _, tests) in &terms {
            for test in tests {
                single |= is_adjusted && test.2.len() == 1 && testable(place);
                place += 1;
            }
            place += usize::from(tests.len() > 1);
        }
        let numbers = |i: usize, columns: &[usize]| -> RowCells {
            if !testable(i) {
                return RowCells {
                    text: "  (not testable)".to_string(),
                    note: "(not testable)".to_string(),
                    ..RowCells::default()
                };
            }
            let mut cells = RowCells {
                text: format!(
                    "{:>11}{:>12}{:>11}",
                    shown_cell(&df[i], "%9.0g"),
                    shown_cell(&statistic[i], "%9.2f"),
                    shown_cell(&p[i], "%9.4f")
                ),
                values: vec![df[i], statistic[i], p[i]],
                note: String::new(),
            };
            if let ([j], true) = (columns, single) {
                let p = table.values[3 * table.cols + j];
                cells.text += &format!("{:>11}", shown_cell(&p, "%9.4f"));
                cells.values.push(p);
            }
            cells
        };

        let body = if single { 45 } else { 34 };
        let names = self.names(table, 79 - body);
        let mut rows = self.rows();
        place = 0;
        for (eq, term, tests) in &terms {
            rows.equation(eq, eq.to_string(), "");
            let heading = names.term(term);
            if let [test] = tests.as_slice() {
                rows.row(term, heading, Vec::new(), RowCells::default());
                if let Some(TableLine::Row(_, cells)) = rows.lines.last_mut() {
                    *cells = numbers(place, &test.2);
                }
                place += 1;
                continue;
            }
            for (_, name, columns) in tests {
                let name = names.contrast(name, true);
                rows.row(term, heading.clone(), name, numbers(place, columns));
                place += 1;
            }
            rows.lines(vec![("Joint".to_string(), "  ")], numbers(place, &[]));
            place += 1;
        }
        if place < df.len() {
            rows.blank();
            rows.lines(vec![("Overall".to_string(), " ")], numbers(place, &[]));
        }
        let is_svy = self.session.e_returns().get_macro("prefix") == Some("svy");
        let df_r = r.get_scalar("df_r").and_then(scalar_f64);
        if let Some(df_r) = df_r.filter(|_| title == "F") {
            let name = if is_svy { "Design" } else { "Denominator" };
            if !is_adjusted_for_survey {
                rows.blank();
            }
            let df_r = MatrixCell::Finite(df_r);
            let cells = RowCells {
                text: format!("{:>11}", shown_cell(&df_r, "%9.0g")),
                values: vec![df_r],
                note: String::new(),
            };
            rows.lines(vec![(name.to_string(), " ")], cells);
        }
        let tail = format!("P>{title}");
        let mut titles = vec![format!("{:>11}{title:>12}{tail:>11}", "df")];
        if single {
            titles[0] += &format!("{tail:>11}");
            titles.insert(0, format!("{:>45}", method.title()));
        }
        let mut notes = Vec::new();
        if is_adjusted {
            notes.push(format!(
                "Note: {}-adjusted p-values are reported for tests on individual contrasts only.",
                method.title()
            ));
        }
        if is_adjusted_for_survey {
            notes.push("Note: F statistics are adjusted for the survey design.".to_string());
        }
        // Long names of derivatives are abbreviated here.
        rows.equation_width = 0;
        let own = |title: &str| (title.to_string(), 1);
        let mut below = vec![own("df"), own(title), own(&tail)];
        let mut stored = Vec::new();
        if single {
            below.push(own(&tail));
            stored.push(vec![own(""), own(""), own(""), own(method.title())]);
        }
        let formats = ["%9.0g", "%9.2f", "%9.4f", "%9.4f"].map(str::to_string);
        PrintedTable {
            name: "PT_wald",
            formats: formats[..below.len()].to_vec(),
            titles: [stored, vec![below]].concat(),
            ..rows.draw(&names, &titles, body, &notes)
        }
    }

    /// How many comparisons `mcompare()` adjusts for.
    fn comparisons(&self) -> PrintedTable {
        let mut rows = self.rows();
        let pairs = self.tables.pairs.as_ref().map(|pairs| &pairs.table_vs);
        let table = pairs.unwrap_or(&self.tables.shown);
        let (names, stripes) = (self.names(table, 65), &table.col_stripes);
        let is_plain = self.results.get_macro("cmd") == Some("margins");
        let count = |j: usize| usize::from(!is_plain || self.tables.compared[j]);
        let number = |count: usize| format!("{count:>13}");
        if self.opts.mcompare_adjustall {
            let all = (0..stripes.len()).map(count).sum();
            rows.equation("All", "All".to_string(), &number(all));
        } else {
            let mut counts: Vec<(&str, String, usize)> = Vec::new();
            for (j, (eq, name)) in stripes.iter().enumerate() {
                let term = term_name(name.trim_start_matches("o."));
                match counts.last_mut() {
                    Some(last) if (last.0, &last.1) == (eq, &term) => last.2 += count(j),
                    _ => counts.push((eq, term, count(j))),
                }
            }
            for (eq, term, count) in counts {
                if is_base_stripe(eq) {
                    rows.equation(eq, String::new(), " (base outcome)");
                    continue;
                }
                let title = stripe_levels(eq).map_or(eq.to_string(), |l| plain_level(&l[0]));
                rows.equation(eq, title, "");
                let cells = RowCells {
                    text: number(count),
                    ..RowCells::default()
                };
                rows.lines(names.term(&term), cells);
            }
        }
        let titles = ["   Number of", " comparisons"].map(|title| format!("{title:>13}"));
        rows.draw(&names, &titles, 13, &[])
    }
}

impl RunTables {
    /// `r(groups#)` and `r(k_groups)` of pairwise comparisons.
    fn store_groups(&self, r: &mut crate::session::ReturnStore) {
        let Some((letters, counts)) = &self.groups else {
            return;
        };
        for (i, letters) in letters.iter().flatten().enumerate() {
            if !letters.is_empty() {
                r.set_macro(format!("groups{}", i + 1), letters.clone());
            }
        }
        let rows = (1..=counts.len()).map(|i| (String::new(), format!("r{i}")));
        let counts = counts.iter().map(|count| *count as f64).collect();
        let column = vec![(String::new(), "c1".to_string())];
        r.set_matrix("k_groups", matrix(rows.collect(), column, counts));
    }

    /// The letters of `pwcompare(groups)`: margins of a term that share one do not differ from each
    /// other. The groups start at the smallest margin. Each has a column of its own if no term has
    /// more than 40. There are symbols for 62 groups of a term, and no table for more.
    ///
    /// Stata compares a new member of a group only with the two smallest, so margins that it reports
    /// as different can share a letter. Here a member is alike with all others of its group.
    fn group_letters(&self, level: f64) -> Option<(Option<Vec<String>>, Vec<usize>)> {
        let table = &self.shown;
        let (pairs, m) = (self.pairs.as_ref()?, table.cols);
        // With `nose` nothing is tested.
        let p_values = pairs.table_vs.values.get(3 * pairs.table_vs.cols..)?;
        let value = |j: usize| match table.values[j] {
            MatrixCell::Finite(x) => x,
            MatrixCell::Missing(_) => f64::INFINITY,
        };
        let finite = (0..m).map(value).filter(|x| x.is_finite());
        // Margins that are equal by algebra differ by rounding noise at most.
        let noise = 1e-14 * finite.fold(0.0, |largest: f64, x| largest.max(x.abs()));
        let (mut are_alike, mut can_share) = (vec![false; m * m], vec![false; m * m]);
        for (&(a, b), p) in pairs.pairs.iter().zip(p_values) {
            if a.max(b) >= m {
                continue;
            }
            let is_alike = matches!(p, MatrixCell::Finite(p) if *p >= 1.0 - level / 100.0);
            // Margins that are equal by algebra have no p-value. They can share a letter, but do
            // not get one for that alone. A certain difference has no p-value either.
            let is_equal = matches!(p, MatrixCell::Missing(_))
                && value(a).is_finite()
                && (value(a) - value(b)).abs() <= noise;
            for at in [a * m + b, b * m + a] {
                (are_alike[at], can_share[at]) = (is_alike, is_alike || is_equal);
            }
        }
        let alike = |a: usize, b: usize| are_alike[a * m + b];
        let can_share = |a: usize, b: usize| can_share[a * m + b];
        let mut terms: Vec<(String, Vec<usize>)> = Vec::new();
        for (j, (eq, name)) in table.col_stripes.iter().enumerate() {
            let term = format!("{eq}:{}", term_name(name));
            match terms.last_mut() {
                Some(last) if last.0 == term => last.1.push(j),
                _ => terms.push((term, vec![j])),
            }
        }
        let mut groups_of = vec![Vec::new(); m];
        let (mut counts, mut most) = (Vec::new(), 0);
        for (_, mut members) in terms {
            let term = members[0]..=members[members.len() - 1];
            // Black-box StataNow/SE 19.5: a margin that is not estimable is at 0.
            let place = |j: &usize| Some(value(*j)).filter(|x| x.is_finite()).unwrap_or(0.0);
            members.sort_by(|a, b| place(a).total_cmp(&place(b)));
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for (at, &first) in members.iter().enumerate() {
                let near = members[at + 1..].iter().copied();
                let near: Vec<usize> = near.filter(|j| can_share(first, *j)).collect();
                let mut rest = near.clone();
                rest.retain(|j| alike(first, *j));
                while let Some(&second) = rest.first() {
                    let mut group = vec![first, second];
                    for &other in &near {
                        if group.iter().all(|one| can_share(*one, other)) {
                            group.push(other);
                        }
                    }
                    rest.retain(|j| !group.contains(j));
                    let is_new = |j: &usize| {
                        let mut groups = groups.iter();
                        alike(first, *j) && !groups.any(|g| g.contains(&first) && g.contains(j))
                    };
                    if group.iter().any(is_new) {
                        groups.push(group);
                    }
                }
            }
            // Black-box StataNow/SE 19.5: if the comparisons have one standard error, or the first
            // has none, two that are alike share a letter with all between them, the widest first.
            let errors = pairs.table_vs.values[pairs.table_vs.cols..].iter();
            let errors = errors.map(crate::estimation::estimates::matrix_cell_f64);
            let errors = pairs.pairs.iter().zip(errors);
            let errors = errors.filter(|(pair, _)| term.contains(&pair.0));
            let errors: Vec<f64> = errors.map(|(_, error)| error).collect();
            let is_far = |x: &f64| (x - errors[0]).abs() > 1e-7 * (errors[0] + 1.0);
            if !errors.iter().any(is_far) {
                let n = members.len();
                let mut spans: Vec<(usize, usize)> = Vec::new();
                let all = (1..n).rev();
                for (a, z) in all.flat_map(|size| (size..n).map(move |z| (z - size, z))) {
                    let is_new = !spans.iter().any(|span| span.0 <= a && z <= span.1);
                    if is_new && alike(members[a], members[z]) {
                        spans.push((a, z));
                    }
                }
                groups = spans.iter().map(|s| members[s.0..=s.1].to_vec()).collect();
            }
            // Stata counts none in a term with a margin that is not estimable.
            let is_estimable = members.iter().all(|j| value(*j).is_finite());
            counts.push(if is_estimable { groups.len() } else { 0 });
            most = most.max(groups.len());
            for j in members.into_iter().filter(|j| value(*j).is_finite()) {
                groups_of[j] = groups.iter().map(|group| group.contains(&j)).collect();
            }
        }
        let symbols: Vec<char> = ('A'..='Z').chain('a'..='z').chain('0'..='9').collect();
        let letters = |groups: Vec<bool>| -> String {
            let letters = groups.iter().zip(&symbols);
            let letters = letters.filter(|(is_in, _)| **is_in || most <= 40);
            letters
                .map(|(is_in, letter)| if *is_in { *letter } else { ' ' })
                .collect()
        };
        let letters = (most <= symbols.len()).then(|| groups_of.into_iter().map(letters).collect());
        Some((letters, counts))
    }
}

/// Print the results of a run of `margins`, which are in `r()`, or those that it posted. Black-box
/// StataNow/SE 19.5: a format wider than its column counts for nothing, and a narrow one is widened.
fn write_margins_output(
    session: &mut StataSession,
    opts: &MarginsOptions,
    tables: &RunTables,
    level: f64,
    is_replay: bool,
) {
    use crate::commands::vars_egen::widened_label_format;
    use crate::runtime::expr_ext;
    let results = if is_replay {
        session.e_returns()
    } else {
        session.r_returns()
    };
    let mut lines = Vec::new();
    let mut opts = opts.clone();
    for (name, format, widest) in [
        ("cformat", &mut opts.cformat, 9),
        ("sformat", &mut opts.sformat, 8),
        ("pformat", &mut opts.pformat, 5),
    ] {
        let Some(text) = format.as_deref() else {
            continue;
        };
        let parsed = expr_ext::parse_display_format(text);
        if parsed.is_some_and(|parsed| expr_ext::display_width(&parsed) > widest) {
            lines.push(format!("note: invalid {name}(), using default"));
            *format = None;
        } else if let Some(wide) = widened_label_format(text, widest) {
            *format = Some(wide);
        }
    }
    let opts = &opts;
    if results.get_macro("est_cmd") == Some("qreg") && !is_replay {
        lines.push("warning: cannot perform check for estimable functions.".to_string());
    }
    lines.extend(margins_header(session, results, opts));
    let printer = MarginsPrinter {
        session,
        opts,
        results,
        tables,
        level,
    };
    // Without output only the tests are in `r()`.
    let tables = match session.output_enabled() {
        true => printer.all_tables(),
        false => printer
            .has_wald()
            .then(|| printer.wald())
            .into_iter()
            .collect(),
    };
    for table in &tables {
        lines.push(String::new());
        lines.extend(table.lines.iter().cloned());
    }
    for line in &lines {
        session.write_output_line(line);
    }
    for table in &tables {
        table.store(session.r_returns_mut());
    }
}

/// Execute `estpost margins [...]`. Black-box Stata 19.5: it runs `margins` and posts its `r()`
/// on top of the `e()` of the model, whose `estadd` additions and `e(sample)` stay.
pub fn estpost_margins(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    // Black-box Stata 19.5: `estpost margins` leaves no `r()` results behind, failed or not.
    session.r_returns_mut().clear();
    let (main, options) = split_options(tail);
    let mut parsed = parse_options(options)?;
    let mut options = options.trim().to_string();
    let shown = session.output_enabled();
    // The option `quietly` is one of `estpost`; the others are options of `margins`.
    let quietly = parsed
        .iter()
        .position(|opt| opt.arg.is_none() && "quietly".starts_with(&opt.raw_name));
    if let Some(at) = quietly {
        parsed.remove(at);
        let text = |opt: &crate::commands::ParsedOption| match &opt.arg {
            Some(arg) => format!("{}({arg})", opt.raw_name),
            None => opt.raw_name.clone(),
        };
        options = parsed.iter().map(text).collect::<Vec<_>>().join(" ");
        session.set_output_enabled(false);
    }
    let posted = post_margins(session, main.trim(), &options, &parsed);
    session.set_output_enabled(shown);
    session.r_returns_mut().clear();
    posted
}

/// `margins <main>, <options>` and its results in `e()`, for [`estpost_margins`].
fn post_margins(
    session: &mut StataSession,
    main: &str,
    options: &str,
    parsed: &[crate::commands::ParsedOption],
) -> Result<(), SessionError> {
    session.materialize_deferred_esample();
    let mut posted = session.e_returns().clone();
    // The results are no longer the ones `estimates store` saved.
    posted.macros.remove("_estimates_name");
    let n_obs = session.dataset().n_obs();
    let esample = session.e_sample().filter(|live| live.len() == n_obs);
    let esample = esample.map_or_else(|| vec![false; n_obs], <[bool]>::to_vec);

    if replays_margins(&posted) {
        // Black-box Stata 19.5: `estpost margins` after itself replays: only the level and the
        // table change.
        exec_margins(session, &format!("{main}, {options}"))?;
        let mut results = std::mem::take(session.r_returns_mut());
        results.macros.retain(|_, value| !value.is_empty());
        let e = session.e_returns_mut();
        e.macros.remove("_estimates_name");
        e.scalars.extend(results.scalars);
        e.macros.extend(results.macros);
        e.matrices.extend(results.matrices);
        return Ok(());
    }
    for name in parsed.iter().map(|opt| opt.raw_name.as_str()) {
        if name == "post" || (name.len() >= 5 && "coeflegend".starts_with(name)) {
            return Err(SessionError::runtime(
                198,
                format!("option {name} not allowed"),
            ));
        }
    }
    exec_margins(session, &format!("{main}, {options}"))?;
    let mut results = std::mem::take(session.r_returns_mut());
    results.macros.retain(|_, value| !value.is_empty());
    let finite = |name: &str| -> Result<Vec<f64>, SessionError> {
        let matrix = results.matrices.get(name);
        let matrix = matrix.ok_or_else(|| {
            SessionError::runtime(503, format!("margins left no matrix r({name})"))
        })?;
        let value = |cell: &MatrixCell| match cell {
            MatrixCell::Finite(x) => *x,
            MatrixCell::Missing(_) => f64::NAN,
        };
        Ok(matrix.values.iter().map(value).collect())
    };
    let (b, v) = (finite("b")?, finite("V")?);
    let stripes = results.matrices["b"].col_stripes.clone();

    let mut scalars = BTreeMap::from(posted.scalars);
    scalars.extend(results.scalars);
    let mut macros = posted.macros;
    macros.extend(results.macros);
    let mut extra = posted.matrices;
    extra.extend(results.matrices);
    extra.retain(|name, _| name != "b" && name != "V");
    let text = |name: &str| macros.get(name).cloned().unwrap_or_default();
    let (cmd, depvar, title) = (text("cmd"), text("depvar"), text("title"));
    if cmd == "margins" {
        macros.insert("predict".to_string(), "_no_predict".to_string());
    }
    // Black-box Stata 19.5: the `e(df_r)` of the model decides, also when `margins` used z
    // (`xtreg, fe`).
    let use_t = scalars.contains_key("df_r");
    let result = EstimationResult {
        cmd,
        depvar,
        title,
        stripes,
        b,
        v,
        scalars,
        macros,
        extra_matrices: extra,
        esample,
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
        use_t_dist: use_t,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    session.set_output_enabled(false);
    result.publish_to_session(session)
}

/// `e(mlist#)`, the factors of each term, and `e(marg_dims)`, the dimensions along which the
/// margins of `results` differ, as `estpost margins` posts them. Black-box Stata 19.5.
/// `all_outcomes`: several predictions are the outcomes of the model.
fn margins_dimensions(
    results: &crate::session::ReturnStore,
    all_outcomes: bool,
) -> Vec<(String, String)> {
    let count = |name: &str| results.scalars.get(name).and_then(scalar_f64);
    let text = |name: &str| results.macros.get(name).map_or("", String::as_str);
    let over: Vec<&str> = text("by").split_whitespace().collect();
    let mut terms: Vec<Vec<&str>> = Vec::new();
    for (_, name) in &results.matrices["b"].col_stripes {
        let mut factors: Vec<&str> = name.split(['#', '@']).map(stripe_variable).collect();
        factors.retain(|var| !matches!(*var, "_at" | "_predict"));
        for var in &over {
            if let Some(at) = factors.iter().position(|factor| factor == var) {
                factors.remove(at);
            }
        }
        // The overall margin, also the one of `grand`.
        if factors.is_empty() || count("k_margins") == Some(0.0) {
            factors = vec!["_cons"];
        }
        if !terms.contains(&factors) {
            terms.push(factors);
        }
    }

    let mut dims: Vec<String> = Vec::new();
    let mut add = |dim: String| {
        if !dims.contains(&dim) {
            dims.push(dim);
        }
    };
    let pairs = text("cmd") == "pwcompare";
    for dim in ["_pw0", "_pw1", "_pw"].iter().filter(|_| pairs) {
        add(dim.to_string());
    }
    for var in terms.iter().flatten().filter(|_| !pairs) {
        if *var != "_cons" {
            add(var.to_string());
        }
    }
    let mut moves = false;
    if let Some(at) = results.matrices.get("at") {
        for col in 0..at.cols {
            // A statistic such as `(mean)` differs between the groups of `over()` too.
            let differs = (1..at.rows).any(|row| at.values[row * at.cols + col] != at.values[col]);
            moves |= differs;
            if differs && !pairs {
                add(format!("at({})", stripe_variable(&at.col_stripes[col].1)));
            }
        }
    }
    for var in over.iter().filter(|_| !pairs) {
        add(var.to_string());
    }
    let several = |name: &str| count(name).is_some_and(|n| n > 1.0);
    for (dim, applies) in [
        ("_deriv", results.macros.contains_key("xvars")),
        ("_term", several("k_margins")),
        ("_atopt", moves),
        ("_predict", several("k_predict")),
        ("_outcome", several("k_predict") && all_outcomes),
    ] {
        if applies {
            add(dim.to_string());
        }
    }
    let named = |(i, factors): (usize, &Vec<&str>)| (format!("mlist{}", i + 1), factors.join(" "));
    let mut out: Vec<_> = terms.iter().enumerate().map(named).collect();
    if !dims.is_empty() {
        out.push(("marg_dims".to_string(), dims.join(" ")));
    }
    out
}

/// `e(label#)` of `estpost margins`: why margin `#`, or pairwise comparison `#`, is not estimated.
/// Black-box Stata 19.5.
fn margins_labels(results: &crate::session::ReturnStore) -> Vec<(String, String)> {
    let plain = results
        .macros
        .get("cmd")
        .is_some_and(|cmd| cmd == "margins");
    let mut out = Vec::new();
    for suffix in ["", "_vs"] {
        let get = |name: &str| results.matrices.get(&format!("{name}{suffix}"));
        let (Some(b), Some(v), Some(error)) = (get("b"), get("V"), get("error")) else {
            continue;
        };
        let zero = MatrixCell::Finite(0.0);
        for (j, (eq, name)) in b.col_stripes.iter().enumerate() {
            let crossed = |dim: &str| name.split('#').any(|part| stripe_variable(part) == dim);
            let label = if error.values[j] != zero {
                "(not estimable)"
            } else if b.values[j] != zero || v.values[j * b.cols + j] != zero {
                continue;
            } else if plain && (crossed("_at") || crossed("_predict")) {
                "(empty)"
            } else if plain && eq.is_empty() && is_base_stripe(name) {
                "(base)"
            } else {
                "(omitted)"
            };
            out.push((format!("label{}", j + 1), label.to_string()));
        }
    }
    out
}

/// Black-box Stata 19.5: after `svy:`, `margins` does not take `e(df_r)` from a text.
fn check_survey_df_r(e: &ReturnStore, nose: bool) -> Result<(), SessionError> {
    let is_survey = e.get_macro("prefix") == Some("svy");
    if is_survey && !nose && e.get_scalar("df_r").is_none() && e.macro_number("df_r").is_some() {
        let text = "e(df_r) of survey results must be a scalar";
        return Err(SessionError::runtime(4027, text));
    }
    Ok(())
}

fn scalar_f64(s: &StataScalar) -> Option<f64> {
    match s {
        StataScalar::Float(v) => Some(*v),
        _ => None,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn matrix(
    row_stripes: Vec<(String, String)>,
    col_stripes: Vec<(String, String)>,
    values: Vec<f64>,
) -> StataMatrix {
    StataMatrix {
        rows: row_stripes.len(),
        cols: col_stripes.len(),
        row_stripes,
        col_stripes,
        values: values.into_iter().map(MatrixCell::Finite).collect(),
        notes: Default::default(),
    }
}

/// `e(table)`: `b se t|z pvalue ll ul df crit eform` rows by margin column.
fn results_table(
    names: &[String],
    b: &[f64],
    v: &[f64],
    use_t: bool,
    df_r: Option<f64>,
    level: f64,
) -> StataMatrix {
    let m = names.len();
    let df = if use_t { df_r } else { None };
    let crit = match df {
        Some(d) => crate::runtime::expr_ext::eval_inv_t_tail_pub(d, tail_at_level(level))
            .unwrap_or(f64::NAN),
        None => normal_critical_value(level),
    };
    let stat_name = if use_t { "t" } else { "z" };
    let row_names = [
        "b", "se", stat_name, "pvalue", "ll", "ul", "df", "crit", "eform",
    ];
    let missing = MatrixCell::Missing(StataMissing::Dot);
    let mut values = vec![missing; 9 * m];
    for j in 0..m {
        let se = v[j * m + j].max(0.0).sqrt();
        values[j] = MatrixCell::Finite(b[j]);
        if se > 0.0 && se.is_finite() {
            let stat = b[j] / se;
            let pvalue = match df {
                Some(d) if d >= 1e7 => {
                    // Cornish-Fisher normal equivalent avoids slow incomplete-beta evaluation
                    // for very large df (e.g. df(2e9)) with < 1e-13 error.
                    let t_abs = stat.abs();
                    let z_eq = t_abs * (1.0 - (t_abs * t_abs + 1.0) / (4.0 * d));
                    2.0 * std_normal().cdf(-z_eq)
                }
                Some(d) => StudentsT::new(0.0, 1.0, d)
                    .map(|t| 2.0 * t.sf(stat.abs()))
                    .unwrap_or(f64::NAN),
                None => two_sided_tail(stat, None),
            };
            values[m + j] = MatrixCell::Finite(se);
            values[2 * m + j] = MatrixCell::Finite(stat);
            values[3 * m + j] = MatrixCell::Finite(pvalue);
            values[4 * m + j] = MatrixCell::Finite(b[j] - crit * se);
            values[5 * m + j] = MatrixCell::Finite(b[j] + crit * se);
        }
        if let Some(d) = df {
            values[6 * m + j] = MatrixCell::Finite(d);
        }
        values[7 * m + j] = MatrixCell::Finite(crit);
        values[8 * m + j] = MatrixCell::Finite(0.0);
    }
    StataMatrix {
        rows: 9,
        cols: m,
        row_stripes: row_names
            .iter()
            .map(|r| (String::new(), (*r).to_string()))
            .collect(),
        col_stripes: names.iter().map(|t| (String::new(), t.clone())).collect(),
        values,
        notes: Default::default(),
    }
}

/// Every dataset variable referenced by the fitted design.
fn referenced_vars(design: &FittedDesignSpec) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for col in &design.columns {
        for comp in &col.components {
            let name = match comp {
                FittedComponent::Continuous { var, .. }
                | FittedComponent::FactorLevel { var, .. } => var,
                FittedComponent::Constant => continue,
            };
            if !out.contains(name) {
                out.push(name.clone());
            }
        }
    }
    out
}

fn is_level(value: f64, level: i64) -> bool {
    value >= 0.0 && value.fract() == 0.0 && value as i64 == level
}

/// The base level of `var` in the fitted design; `ibn.g` and `1.g 2.g` have none.
fn model_base(design: &FittedDesignSpec, var: &str) -> Option<i64> {
    let mut components = design.columns.iter().flat_map(|c| &c.components);
    components.find_map(|comp| match comp {
        FittedComponent::FactorLevel {
            var: v,
            level,
            tag: LevelTag::Base,
        } if v == var => Some(*level),
        _ => None,
    })
}

/// Whether the fitted design has `ibn.var`.
fn has_no_base(design: &FittedDesignSpec, var: &str) -> bool {
    let mut components = design.columns.iter().flat_map(|c| &c.components);
    components.any(|comp| {
        matches!(comp, FittedComponent::FactorLevel { var: v, tag: LevelTag::BaseNone, .. } if v == var)
    })
}

/// Add `levels` of `var`, and the model's base level, to its derivative term.
fn add_factor_levels(
    terms: &mut Vec<DydxTerm>,
    design: &FittedDesignSpec,
    var: &str,
    levels: Vec<i64>,
) {
    let base = model_base(design, var);
    let known = terms.iter_mut().find_map(|t| match t {
        DydxTerm::Factor { var: v, levels, .. } if v == var => Some(levels),
        _ => None,
    });
    if let Some(known) = known {
        known.extend(levels);
        known.sort_unstable();
        known.dedup();
    } else {
        let all: BTreeSet<i64> = levels.into_iter().chain(base).collect();
        terms.push(DydxTerm::Factor {
            var: var.to_string(),
            levels: all.into_iter().collect(),
            base,
        });
    }
}

/// Store the margins of `post` in `e()` without printing them and without touching `r()`. Under
/// `nose` Stata stores no `e(V)`: a later `test` is r(321), and a replay shows only the margins.
fn store_posted_margins(
    session: &mut StataSession,
    result: &EstimationResult,
    level: f64,
    nose: bool,
) -> Result<(), SessionError> {
    let shown = session.output_enabled();
    session.set_output_enabled(false);
    let saved_r = session.r_returns().clone();
    let published = result.publish_with_display(
        session,
        level,
        crate::estimation::result::DisplayOptions::default(),
    );
    *session.r_returns_mut() = saved_r;
    session.set_output_enabled(shown);
    let e = session.e_returns_mut();
    if nose {
        e.matrices.remove("V");
    }
    let properties = if nose { "b" } else { "b V" };
    e.macros
        .insert("properties".to_string(), properties.to_string());
    published
}

/// Resolve the `dydx()` varlist against the model's covariates.
fn parse_dydx(
    dataset: &crate::dataset::StataDataset,
    design: &FittedDesignSpec,
    raw: &str,
) -> Result<Vec<DydxTerm>, SessionError> {
    let in_factor = |name: &str| {
        design.columns.iter().any(|c| {
            c.components
                .iter()
                .any(|comp| matches!(comp, FittedComponent::FactorLevel { var, .. } if var == name))
        })
    };
    let in_continuous = |name: &str| {
        design.columns.iter().any(|c| {
            c.components
                .iter()
                .any(|comp| matches!(comp, FittedComponent::Continuous { var, .. } if var == name))
        })
    };
    let push_factor_term = |name: &str, terms: &mut Vec<DydxTerm>| -> Result<(), SessionError> {
        let mut model_levels: Vec<i64> = Vec::new();
        for c in &design.columns {
            for comp in &c.components {
                if let FittedComponent::FactorLevel { var, level, .. } = comp
                    && var == name
                    && !model_levels.contains(level)
                {
                    model_levels.push(*level);
                }
            }
        }
        model_levels.sort_unstable();
        let all_levels = design.factor_levels.get(name).cloned().unwrap_or_default();
        if all_levels.is_empty() && model_levels.is_empty() {
            return Err(SessionError::runtime(
                322,
                format!("variable {name} not found in list of covariates"),
            ));
        }
        // The levels present in the model, falling back to `all_levels`.
        let levels = if !model_levels.is_empty() {
            model_levels
        } else {
            all_levels
        };
        add_factor_levels(terms, design, name, levels);
        Ok(())
    };
    // Black-box Stata 19.5: `x*` and `a-b` stand for variables of the model, in its order, with or
    // without lags: after `y L.x1 x2`, `x*` is `x1 x2`, and `x1` is not a covariate.
    let mut variables: Vec<String> = Vec::new();
    for name in referenced_vars(design) {
        let name = plain_name(name.rsplit('.').next().unwrap_or(&name)).to_string();
        if !variables.contains(&name) {
            variables.push(name);
        }
    }
    let names = |pattern: &str| {
        if pattern == "*" {
            return Ok(vec![pattern.to_string()]);
        }
        let mut names = Vec::new();
        if let Some((first, last)) = pattern.split_once('-') {
            let place = |name: &str| {
                let name = match crate::commands::varabbrev_enabled() {
                    true => resolve_unique_prefix(name, &variables).ok()?,
                    false => name,
                };
                variables.iter().position(|v| v == name)
            };
            if let (Some(first), Some(last)) = (place(first), place(last))
                && first <= last
            {
                names.extend_from_slice(&variables[first..=last]);
            }
        } else if let Ok(found) = crate::commands::resolve_varlist(dataset, pattern, false) {
            names.extend(
                variables
                    .iter()
                    .filter(|name| found.contains(name))
                    .cloned(),
            );
        }
        if names.is_empty() {
            let message = format!("{pattern} not found in list of covariates");
            return Err(SessionError::runtime(322, message));
        }
        Ok(names)
    };
    let mut tokens: Vec<String> = Vec::new();
    for (token, _) in expand_marginlist(raw, &names)? {
        // `L(0/1).x` is `x L.x`.
        let list = token.split_once('(').and_then(|(op, rest)| {
            let (lags, name) = rest.split_once(')')?;
            let is_op = "LlFfDdSs".contains(op) && op.len() == 1;
            (is_op && !lags.contains(',')).then_some((
                op,
                lags,
                name.strip_prefix('.').unwrap_or(name),
            ))
        });
        let Some((op, lags, name)) = list else {
            tokens.push(token);
            continue;
        };
        let term = |lag: i64| match lag {
            0 => name.to_string(),
            _ => format!("{op}{lag}.{name}"),
        };
        tokens.extend(parse_nonneg_int_levels(lags)?.into_iter().map(term));
    }
    let mut terms = Vec::new();
    for token in &tokens {
        let token = token.as_str();
        let refuse = || {
            let message = format!("invalid dydx() variable `{token}`");
            Err(SessionError::runtime(198, message))
        };
        if split_interaction(token)?.0.len() > 1 {
            return refuse();
        }
        let is_all = token == "*" || token == "_all" || token.eq_ignore_ascii_case("c.*");
        if is_all || matches!(token, "_continuous" | "_factor") {
            let covs = referenced_vars(design);
            for var in &covs {
                if is_all {
                    refuse_both("dydx", var, &covs)?;
                }
            }
            for var in covs {
                if in_factor(&var) {
                    if token != "_continuous" {
                        push_factor_term(&var, &mut terms)?;
                    }
                } else if token != "_factor"
                    && !terms
                        .iter()
                        .any(|t| matches!(t, DydxTerm::Continuous(v) if v == &var))
                {
                    terms.push(DydxTerm::Continuous(var));
                }
            }
            continue;
        }
        let lower = token.to_ascii_lowercase();
        let mut base = None;
        let (want_factor, want_cont, token_rebuilt, parsed_levels) = if let Some(rest) =
            lower.strip_prefix("c.")
        {
            (
                false,
                true,
                token[token.len() - rest.len()..].to_string(),
                None,
            )
        } else if let Some((ts_pref, 'c', inner_var)) = split_ts_before_fv_dydx(token) {
            (false, true, format!("{ts_pref}.{inner_var}"), None)
        } else if let Some(rest) = lower.strip_prefix("i.") {
            (
                true,
                false,
                token[token.len() - rest.len()..].to_string(),
                None,
            )
        } else if token.contains('.') && crate::dataset::ts_ops::parse_ts_varname(token).is_none() {
            let mut atom = parse_marginlist_atom(token, token)?;
            // Black-box Stata 19.5: `r2.g` and `p(2).g` are `2.g` here.
            if let Some(op) = atom.contrast {
                if op.degrees.is_power_of_two() {
                    atom.explicit_levels = Some(vec![op.degrees.trailing_zeros().into()]);
                }
                let is_level = atom.explicit_levels.as_ref().is_some_and(|l| l.len() == 1);
                if !is_level || op.base.is_some() {
                    return refuse();
                }
            }
            base = atom.inline_base;
            (true, false, atom.raw_var, atom.explicit_levels)
        } else {
            (false, false, token.to_string(), None)
        };
        let name = token_rebuilt.as_str();
        // Black-box Stata 19.5: explicit-level factor tokens inside `dydx()`/`eydx()` (e.g.
        // `margins, eydx(1.g)`, `dydx(1.g 2.g)`, `dydx(L.1.f)`, `dydx(1L.f)`, `dydx(L.i(1 2).f)`)
        // join the fitted base level in ONE `DydxTerm::Factor`, deduplicated and sorted in
        // ascending level order.
        if !want_cont && let Some(req_lvls) = parsed_levels {
            let cov_all = referenced_vars(design);
            let fvar_owned = if in_factor(name) {
                Some(name.to_string())
            } else if let Some(ts_ref) = crate::dataset::ts_ops::parse_ts_varname(name) {
                resolve_ts_covariate(&ts_ref, name, &cov_all)
                    .ok()
                    .filter(|r| in_factor(r))
            } else {
                None
            };
            if let Some(fvar) = fvar_owned {
                let all_levels = factor_eb_levels(design, &fvar);
                for &lvl in &req_lvls {
                    if !all_levels.contains(&lvl) {
                        return Err(SessionError::runtime(
                            322,
                            format!("factor level {token} not found in e(b)"),
                        ));
                    }
                }
                add_factor_levels(&mut terms, design, &fvar, req_lvls);
                continue;
            }
        }
        let cov_all = referenced_vars(design);
        let resolved_owned = if in_factor(name) || in_continuous(name) {
            name.to_string()
        } else if let Some(ts_ref) = crate::dataset::ts_ops::parse_ts_varname(name) {
            resolve_ts_covariate(&ts_ref, name, &cov_all)?
        } else if name.contains('.') {
            return Err(SessionError::not_implemented(format!(
                "estpost margins dydx({token})"
            )));
        } else {
            resolve_unique_prefix(name, &cov_all)?.to_string()
        };
        let name = resolved_owned.as_str();
        let factor = in_factor(name);
        let cont = in_continuous(name);
        if !want_factor {
            refuse_both("dydx", name, &cov_all)?;
        }
        // Black-box Stata 19.5: the derivative ignores the base of `ib(#2).g`, which has to exist.
        let lacks = |base: MlInlineBase| {
            let levels = factor_eb_levels(design, name);
            matches!(base, MlInlineBase::Nth(_)) && base.among(&levels, &BTreeMap::new()).is_err()
        };
        if (!factor && (want_factor || !cont)) || base.is_some_and(lacks) {
            return Err(SessionError::runtime(
                322,
                format!("variable {name} not found in list of covariates"),
            ));
        }
        // `c.g` is `i.g` where the model has no `c.g`.
        if factor && !(want_cont && cont) {
            push_factor_term(name, &mut terms)?;
        } else if !terms
            .iter()
            .any(|t| matches!(t, DydxTerm::Continuous(v) if v == name))
        {
            terms.push(DydxTerm::Continuous(name.to_string()));
        }
    }
    if terms.is_empty() {
        return Err(SessionError::syntax("dydx() requires a varlist"));
    }
    // Black-box Stata 19.5: `margins, dydx(...)` orders derivative terms in fitted model
    // covariate order (e.g. after `logit yb i.g4 i.h x`, `dydx(x 1.h)` emits `[0b.h 1.h x]`).
    let cov_order = referenced_vars(design);
    terms.sort_by_key(|t| {
        let vname = match t {
            DydxTerm::Factor { var, .. } => var.as_str(),
            DydxTerm::Continuous(s) => {
                if cov_order.iter().any(|c| c == s) {
                    s.as_str()
                } else {
                    s.split_once('.').map_or(s.as_str(), |(_, v)| v)
                }
            }
        };
        cov_order
            .iter()
            .position(|c| c == vname)
            .unwrap_or(usize::MAX)
    });
    Ok(terms)
}

// =============================================================================================
// Standalone `margins`
// =============================================================================================
//
// Linear prediction (`predict(xb)`) after `regress`, `areg` and `reghdfe`. Every output column is
// the sample average of an observation-level quantity evaluated in a counterfactual covariate
// environment:
//
// - `at()` fixes covariates (values, numlists — cartesian products within one `at()` — or
//   statistics such as `(mean)`), `atmeans` fixes every other covariate at its sample mean
//   (factor indicators at their sample proportions), `asbalanced` gives every factor level of
//   unfixed factor covariates equal weight;
// - a factor marginlist (`margins g`) fixes the factor at each level; `over(g)` averages within
//   the groups of `g` instead;
// - `dydx()`/`eyex()`/`eydx()`/`dyex()` replace the prediction by its derivative (continuous
//   covariates) or by the discrete change from the base level (factor covariates).
//
// Every quantity is linear in `b` except the `ey` elasticities, so the delta-method Jacobian is
// analytic: `V = J e(V) J'`.

/// `raw` design-column values with the omitted (base / collinear) columns zeroed.
fn active_only(design: &FittedDesignSpec, mut raw: Vec<f64>) -> Vec<f64> {
    for (x, col) in raw.iter_mut().zip(&design.columns) {
        if col.is_omitted {
            *x = 0.0;
        }
    }
    raw
}

/// Value of one covariate in a counterfactual environment.
#[derive(Debug, Clone, PartialEq)]
enum Cov {
    Value(f64),
    /// Factor-level weights (`atmeans` proportions; held in `float` like other at values).
    Mix(Vec<(i64, f64)>),
    /// `asbalanced` equal factor-level weights (exact).
    Balanced(Vec<(i64, f64)>),
}

/// Covariate environment of one observation.
struct Env<'a> {
    observed: &'a HashMap<String, f64>,
    fixed: &'a HashMap<String, Cov>,
}

impl Env<'_> {
    fn value(&self, var: &str) -> f64 {
        if let Some((lvl_s, vname)) = var.split_once('.')
            && let Ok(lvl) = lvl_s.parse::<i64>()
        {
            return self.indicator(vname, (lvl, false));
        }
        match self.fixed.get(var) {
            Some(Cov::Value(v)) => *v,
            Some(Cov::Mix(levels) | Cov::Balanced(levels)) => {
                levels.iter().map(|(l, w)| *l as f64 * w).sum()
            }
            None => self.observed.get(var).copied().unwrap_or(f64::NAN),
        }
    }

    /// With `below`, a fixed value between two levels counts as its integer.
    fn indicator(&self, var: &str, (level, below): (i64, bool)) -> f64 {
        match self.fixed.get(var) {
            Some(Cov::Mix(levels) | Cov::Balanced(levels)) => levels
                .iter()
                .find(|(l, _)| *l == level)
                .map_or(0.0, |(_, w)| *w),
            held => {
                let v = self.value(var);
                let v = if below && held.is_some() {
                    v.trunc()
                } else {
                    v
                };
                f64::from(is_level(v, level))
            }
        }
    }

    /// Design-column values with base and omitted columns at their actual values (the
    /// estimability design row, see [`DesignAliases`]).
    fn raw_columns(&self, design: &FittedDesignSpec) -> Vec<f64> {
        design
            .columns
            .iter()
            .map(|col| {
                let below = col.components.len() > 1;
                col.components.iter().fold(1.0, |acc, comp| match comp {
                    FittedComponent::Constant => acc,
                    FittedComponent::Continuous { var, .. } => acc * self.value(var),
                    FittedComponent::FactorLevel { var, level, .. } => {
                        acc * self.indicator(var, (*level, below))
                    }
                })
            })
            .collect()
    }

    /// Derivative of every design column with respect to the continuous covariate `x` (or a
    /// single-level indicator token `<lvl>.<var>` treated continuously by Stata `margins, dydx()`).
    fn derivatives(&self, design: &FittedDesignSpec, x: &str) -> Vec<f64> {
        let single_ind = x
            .split_once('.')
            .and_then(|(lvl_s, vname)| lvl_s.parse::<i64>().ok().map(|lvl| (vname, lvl)));
        design
            .columns
            .iter()
            .map(|col| {
                if col.is_omitted {
                    return 0.0;
                }
                let mut total = 0.0;
                for (pos, comp) in col.components.iter().enumerate() {
                    let matched = match (single_ind, comp) {
                        (Some((vname, lvl)), FittedComponent::FactorLevel { var, level, .. }) => {
                            var == vname && *level == lvl
                        }
                        (None, FittedComponent::Continuous { var, .. }) => var == x,
                        _ => false,
                    };
                    if !matched {
                        continue;
                    }
                    let mut prod = 1.0;
                    for (other_pos, other) in col.components.iter().enumerate() {
                        if other_pos == pos {
                            continue;
                        }
                        prod *= match other {
                            FittedComponent::Constant => 1.0,
                            FittedComponent::Continuous { var, .. } => self.value(var),
                            FittedComponent::FactorLevel { var, level, .. } => {
                                self.indicator(var, (*level, col.components.len() > 2))
                            }
                        };
                    }
                    total += prod;
                }
                total
            })
            .collect()
    }
}

/// Covariate values of a `margins` sample: one row per observation, one slot per variable.
struct ObsTable {
    slots: HashMap<String, usize>,
    cells: Vec<f64>,
    rows: usize,
    /// The slots and levels of the sample rows outside `subpop()`.
    levels_outside: BTreeSet<(usize, i64)>,
}

impl ObsTable {
    /// An empty table with one slot per distinct variable, in first-appearance order.
    fn new<'a>(vars: impl IntoIterator<Item = &'a String>) -> Self {
        let mut slots = HashMap::new();
        for var in vars {
            let next = slots.len();
            slots.entry(var.clone()).or_insert(next);
        }
        Self {
            slots,
            cells: Vec::new(),
            rows: 0,
            levels_outside: BTreeSet::new(),
        }
    }

    fn width(&self) -> usize {
        self.slots.len()
    }

    fn len(&self) -> usize {
        self.rows
    }

    fn push(&mut self, row: &[f64]) {
        assert_eq!(row.len(), self.width());
        self.cells.extend_from_slice(row);
        self.rows += 1;
    }

    /// Leave out a row outside `subpop()`. Black-box Stata 19.5: the marginlist keeps its levels.
    fn leave_out(&mut self, row: &[f64]) {
        let levels = row.iter().enumerate().filter(|(_, v)| is_factor_level(**v));
        self.levels_outside
            .extend(levels.map(|(slot, v)| (slot, *v as i64)));
    }

    fn row(&self, idx: usize) -> &[f64] {
        let width = self.width();
        &self.cells[idx * width..][..width]
    }

    /// Accessor for one variable's value by observation index; reading an unknown variable panics.
    fn column(&self, var: &str) -> impl Fn(usize) -> f64 + '_ {
        let (slot, width) = (self.slots.get(var).copied(), self.width());
        move |idx| self.cells[idx * width + slot.expect("a variable of the table")]
    }
}

/// One factor of a design-column product once the fixed covariates are known.
#[derive(Clone, Copy)]
enum PlanTerm {
    Const(f64),
    /// The observed value in one [`ObsTable`] slot.
    Cell(usize),
    /// `hit` on rows where `DesignPlan::code_slots[code]` is at `level`, `miss` elsewhere.
    Level {
        code: usize,
        level: i64,
        hit: f64,
        miss: f64,
    },
}

/// `prefix * terms[0] * terms[1] * ...` for one design column, in component order.
struct PlanProduct {
    column: usize,
    prefix: f64,
    terms: std::ops::Range<usize>,
}

/// A design and one fixed covariate environment compiled to slot lookups. [`Env`] defines the
/// values; the plan resolves every variable name once instead of once per observation, and
/// multiplies in the same order, so each value is bit-identical to the [`Env`] result.
struct DesignPlan {
    code_slots: Vec<usize>,
    codes: Vec<i64>,
    terms: Vec<PlanTerm>,
    raw_products: Vec<PlanProduct>,
    deriv_products: Vec<PlanProduct>,
    x_term: PlanTerm,
    omitted: Vec<bool>,
    /// [`Env::raw_columns`] of the loaded observation.
    raw: Vec<f64>,
    /// `raw` with the omitted columns zeroed ([`active_only`]).
    active: Vec<f64>,
    /// [`Env::derivatives`] with respect to `x` (zero when no `x` was given).
    deriv: Vec<f64>,
    /// [`Env::value`] of `x`.
    x: f64,
    /// The plan to subtract in the first equation, for `predict(cte)` after `etregress`.
    minus: Option<Box<DesignPlan>>,
}

/// In front of variables that `at()` sets otherwise than the factor of that name.
const MARKS: [char; 3] = [IN_EXPRESSION, IN_RANDOM_PART, AS_NUMBER];

/// A factor of a design in a plan, whatever the level.
#[derive(Clone, Copy)]
enum FactorTerm<'f> {
    /// The share of each level.
    Shares(&'f [(i64, f64)]),
    /// Its value, and whether that is fixed.
    Value(PlanTerm, bool),
}

/// The factors that a plan has met, by the name in the design. A design has a column for each level.
type KnownFactors<'d, 'f> = Vec<(&'d str, FactorTerm<'f>)>;

impl DesignPlan {
    fn new(
        design: &FittedDesignSpec,
        observed: &ObsTable,
        fixed: &HashMap<String, Cov>,
        x: Option<&str>,
        moved: &MovedLags,
    ) -> Self {
        let width = design.columns.len();
        let mut plan = Self {
            code_slots: Vec::new(),
            codes: Vec::new(),
            terms: Vec::new(),
            raw_products: Vec::new(),
            deriv_products: Vec::new(),
            x_term: PlanTerm::Const(f64::NAN),
            omitted: design.columns.iter().map(|c| c.is_omitted).collect(),
            raw: vec![0.0; width],
            active: vec![0.0; width],
            deriv: vec![0.0; width],
            x: f64::NAN,
            minus: None,
        };
        let mut known = KnownFactors::new();
        for (column, col) in design.columns.iter().enumerate() {
            let whole = (None, false);
            let product = plan.product(
                column,
                &col.components,
                whole,
                (observed, fixed, &mut known),
            );
            if product.terms.is_empty() {
                plan.raw[column] = product.prefix;
                if !col.is_omitted {
                    plan.active[column] = product.prefix;
                }
            } else {
                plan.raw_products.push(product);
            }
        }
        if let Some(x) = x {
            plan.x_term = plan.value(x, observed, fixed);
            let single_ind = x
                .split_once('.')
                .and_then(|(lvl_s, vname)| lvl_s.parse::<i64>().ok().map(|lvl| (vname, lvl)));
            for (column, col) in design.columns.iter().enumerate() {
                if col.is_omitted {
                    continue;
                }
                let is_x = |comp: &FittedComponent| match (single_ind, comp) {
                    (Some((vname, lvl)), FittedComponent::FactorLevel { var, level, .. }) => {
                        // Black-box Stata 19.5: not in the random part.
                        var.trim_start_matches(IN_EXPRESSION) == vname && *level == lvl
                    }
                    (None, FittedComponent::Continuous { var, .. }) => {
                        var == x || moved.terms.contains(var)
                    }
                    _ => false,
                };
                let last = col.components.iter().rposition(is_x);
                for pos in 0..col.components.len() {
                    if is_x(&col.components[pos]) {
                        let skip = if moved.as_power { last } else { Some(pos) };
                        let part = (skip, moved.shifts);
                        let all = (observed, fixed, &mut known);
                        let product = plan.product(column, &col.components, part, all);
                        plan.deriv_products.push(product);
                    }
                }
            }
        }
        plan.codes = vec![-1; plan.code_slots.len()];
        plan
    }

    /// [`Env::value`] as a term.
    fn value(&mut self, var: &str, observed: &ObsTable, fixed: &HashMap<String, Cov>) -> PlanTerm {
        if let Some((lvl_s, vname)) = var.split_once('.')
            && let Ok(lvl) = lvl_s.parse::<i64>()
        {
            let mut known = KnownFactors::new();
            return self.indicator(vname, (lvl, false), (observed, fixed, &mut known));
        }
        match fixed.get(var) {
            Some(Cov::Value(v)) => PlanTerm::Const(*v),
            Some(Cov::Mix(levels) | Cov::Balanced(levels)) => {
                PlanTerm::Const(levels.iter().map(|(l, w)| *l as f64 * w).sum())
            }
            None => observed
                .slots
                .get(var.trim_start_matches(MARKS))
                .map_or(PlanTerm::Const(f64::NAN), |&slot| PlanTerm::Cell(slot)),
        }
    }

    fn factor<'f>(
        &mut self,
        var: &str,
        observed: &ObsTable,
        fixed: &'f HashMap<String, Cov>,
    ) -> FactorTerm<'f> {
        let var = match var.strip_prefix(IN_EXPRESSION) {
            Some(name) if !matches!(fixed.get(name), Some(Cov::Balanced(_))) => name,
            _ => var,
        };
        match fixed.get(var) {
            Some(Cov::Mix(levels) | Cov::Balanced(levels)) => FactorTerm::Shares(levels),
            of_var => FactorTerm::Value(self.value(var, observed, fixed), of_var.is_some()),
        }
    }

    /// [`Env::indicator`] as a term.
    fn indicator<'d, 'f>(
        &mut self,
        var: &'d str,
        (level, below): (i64, bool),
        (observed, fixed, known): (
            &ObsTable,
            &'f HashMap<String, Cov>,
            &mut KnownFactors<'d, 'f>,
        ),
    ) -> PlanTerm {
        let of_factor = match known.iter().find(|(name, _)| *name == var) {
            Some((_, term)) => *term,
            None => {
                let term = self.factor(var, observed, fixed);
                known.push((var, term));
                term
            }
        };
        let (value, is_fixed) = match of_factor {
            FactorTerm::Shares(levels) => {
                let weight = levels.iter().find(|(l, _)| *l == level);
                return PlanTerm::Const(weight.map_or(0.0, |(_, w)| *w));
            }
            FactorTerm::Value(value, is_fixed) => (value, is_fixed),
        };
        let at_level = |v: f64| if is_level(v, level) { 1.0 } else { 0.0 };
        let below = below && is_fixed;
        match value {
            PlanTerm::Const(v) => PlanTerm::Const(at_level(if below { v.trunc() } else { v })),
            // `level_code` marks non-level values with -1, which no level can equal.
            PlanTerm::Cell(_) if level < 0 => PlanTerm::Const(0.0),
            PlanTerm::Cell(slot) => {
                let known = self.code_slots.iter().position(|&s| s == slot);
                let code = known.unwrap_or_else(|| {
                    self.code_slots.push(slot);
                    self.code_slots.len() - 1
                });
                PlanTerm::Level {
                    code,
                    level,
                    hit: 1.0,
                    miss: 0.0,
                }
            }
            PlanTerm::Level {
                code,
                level: inner,
                hit,
                miss,
            } => PlanTerm::Level {
                code,
                level: inner,
                hit: at_level(hit),
                miss: at_level(miss),
            },
        }
    }

    /// Product of a column's components (without component `skip`), its leading constants folded.
    /// Black-box Stata 19.5: at 2.6 `i.g` has no level if it stands alone and level 2 in an
    /// interaction. The chain rule takes `x` out first, unless Stata `shifts` the data.
    fn product<'d, 'f>(
        &mut self,
        column: usize,
        components: &'d [FittedComponent],
        (skip, shifts): (Option<usize>, bool),
        (observed, fixed, known): (
            &ObsTable,
            &'f HashMap<String, Cov>,
            &mut KnownFactors<'d, 'f>,
        ),
    ) -> PlanProduct {
        let start = self.terms.len();
        let mut prefix = 1.0;
        let taken_out = usize::from(skip.is_some() && !shifts);
        let below = components.len() - taken_out > 1;
        for (pos, comp) in components.iter().enumerate() {
            if skip == Some(pos) {
                continue;
            }
            let term = match comp {
                FittedComponent::Constant => continue,
                FittedComponent::Continuous { var, .. } => self.value(var, observed, fixed),
                FittedComponent::FactorLevel { var, level, .. } => {
                    self.indicator(var, (*level, below), (observed, fixed, known))
                }
            };
            match term {
                PlanTerm::Const(v) if self.terms.len() == start => prefix *= v,
                _ => self.terms.push(term),
            }
        }
        PlanProduct {
            column,
            prefix,
            terms: start..self.terms.len(),
        }
    }

    /// Evaluate the plan on one [`ObsTable`] row.
    fn load(&mut self, row: &[f64]) {
        for (code, &slot) in self.codes.iter_mut().zip(&self.code_slots) {
            let v = row[slot];
            *code = if v >= 0.0 && v.fract() == 0.0 {
                v as i64
            } else {
                -1
            };
        }
        let codes = &self.codes;
        let term_value = |term: &PlanTerm| match *term {
            PlanTerm::Const(v) => v,
            PlanTerm::Cell(slot) => row[slot],
            PlanTerm::Level {
                code,
                level,
                hit,
                miss,
            } => {
                if codes[code] == level {
                    hit
                } else {
                    miss
                }
            }
        };
        let evaluate = |product: &PlanProduct| {
            self.terms[product.terms.clone()]
                .iter()
                .fold(product.prefix, |acc, term| acc * term_value(term))
        };
        for product in &self.raw_products {
            let v = evaluate(product);
            self.raw[product.column] = v;
            if !self.omitted[product.column] {
                self.active[product.column] = v;
            }
        }
        for product in &self.deriv_products {
            self.deriv[product.column] = 0.0;
        }
        for product in &self.deriv_products {
            self.deriv[product.column] += evaluate(product);
        }
        self.x = term_value(&self.x_term);
        if let Some(minus) = &mut self.minus {
            minus.load(row);
        }
    }
}

/// Rows times margins from which several margins are prepared before they are added up.
const MUCH_WORK: usize = 200_000;
/// Columns in the plans of the margins that are prepared at the same time.
const MOST_PLANS: usize = 1 << 18;

/// A margin whose covariates are settled.
struct PreparedMargin<'a> {
    margin: Margin<'a>,
    /// The same after a model with two equations.
    bundle: Option<Bundle<'a, TwoEquations<'a>>>,
    fixed: HashMap<String, Cov>,
    one_row: OneRow,
    /// The offsets of both equations, where `at()` or `atmeans` sets them.
    explicit_offsets: [Option<f64>; 2],
    /// Evaluated one [`Jet`] at a time.
    by_jets: bool,
    shifts: bool,
    reads_levels: bool,
    plain_xb: bool,
}

/// Plans for one output column: the prediction or the `dydx()` numerator level, and for a factor
/// contrast its base level.
fn deriv_plans(
    design: &FittedDesignSpec,
    observed: &ObsTable,
    fixed: &HashMap<String, Cov>,
    deriv: Option<&(String, Option<(i64, i64)>)>,
    moved: &MovedLags,
) -> (DesignPlan, Option<DesignPlan>) {
    let at_level = |var: &String, level: i64| {
        let mut fixed = fixed.clone();
        let level = level as f64;
        let lags = moved
            .terms
            .iter()
            .map(|term| (term.clone(), Cov::Value(of_constant(term, level))));
        fixed.extend(lags);
        fixed.insert(var.clone(), Cov::Value(level));
        for mark in MARKS {
            fixed.insert(format!("{mark}{var}"), Cov::Value(level));
        }
        DesignPlan::new(design, observed, &fixed, None, &MovedLags::default())
    };
    match deriv {
        Some((var, Some((level, base)))) => (at_level(var, *level), Some(at_level(var, *base))),
        _ => {
            let x = deriv.map(|(x, _)| x.as_str());
            (DesignPlan::new(design, observed, fixed, x, moved), None)
        }
    }
}

/// `acc += scale * x`, element by element.
fn add_scaled(acc: &mut [f64], x: &[f64], scale: f64) {
    for (a, v) in acc.iter_mut().zip(x) {
        *a += scale * v;
    }
}

/// Requested derivative flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DerivKind {
    Dydx,
    Eyex,
    Eydx,
    Dyex,
}

impl DerivKind {
    fn label(self) -> &'static str {
        match self {
            Self::Dydx => "dy/dx",
            Self::Eyex => "ey/ex",
            Self::Eydx => "ey/dx",
            Self::Dyex => "dy/ex",
        }
    }
}

/// One `at()` statistic for a covariate.
#[derive(Debug, Clone, PartialEq)]
enum AtStat {
    Mean,
    Median,
    Min,
    Max,
    Zero,
    AsObserved,
    Pctile(f64),
}

/// One covariate setting of an `at()` point.
#[derive(Debug, Clone, PartialEq)]
enum AtSetting {
    Value(f64),
    Stat(AtStat),
}

/// One `at()` point: ordered covariate settings.
type AtPoint = Vec<(String, AtSetting)>;

/// Resolve an exact or unambiguous prefix variable name against a model variable list.
/// Returns `r(111)` when a non-exact prefix matches multiple covariates (matching Stata 19.5).
fn resolve_unique_prefix<'a>(
    raw: &'a str,
    candidates: &'a [String],
) -> Result<&'a str, SessionError> {
    if let Some(exact) = candidates.iter().find(|c| c.as_str() == raw) {
        return Ok(exact.as_str());
    }
    let mut matched: Option<&str> = None;
    for c in candidates {
        if c.starts_with(raw) {
            if matched.is_some() {
                return Err(SessionError::runtime(
                    111,
                    format!("{raw} ambiguous abbreviation"),
                ));
            }
            matched = Some(c.as_str());
        }
    }
    Ok(matched.unwrap_or(raw))
}

/// Resolve a parsed time-series variable reference (e.g. `l.x`, `L1.x`, `d.x`, `l2.inc`) to its
/// canonical covariate name in `candidates` (e.g. `L.x`, `D.x`, `L2.income`).
fn resolve_ts_covariate(
    ts_ref: &crate::dataset::ts_ops::TsVarRef,
    raw: &str,
    candidates: &[String],
) -> Result<String, SessionError> {
    if ts_ref.chain.is_identity() {
        return resolve_unique_prefix(&ts_ref.var, candidates).map(str::to_string);
    }
    let canon = ts_ref.canonical_name();
    if candidates.iter().any(|c| c == &canon) {
        return Ok(canon);
    }
    let prefix = format!("{}.", ts_ref.chain.prefix());
    let mut matched: Option<&str> = None;
    for c in candidates {
        if let Some(rem) = c.strip_prefix(&prefix)
            && !rem.contains('.')
            && rem.starts_with(&ts_ref.var)
        {
            if matched.is_some() {
                return Err(SessionError::runtime(
                    111,
                    format!("{raw} ambiguous abbreviation"),
                ));
            }
            matched = Some(c.as_str());
        }
    }
    Ok(matched.map_or(canon, str::to_string))
}

/// Resolve a covariate token in `margins` `at(...)` (accepting exact matches, optional `c.`
/// prefix, canonical/case/order TS spellings like `l.x`/`L1.x`/`c.L.x`/`d.x`, and unambiguous
/// prefixes). Black-box Stata 19.5: `c.` is valid in `at()`, whereas `i.` is always `r(198)`.
fn resolve_covariate_token(raw: &str, covariates: &[String]) -> Result<String, SessionError> {
    if covariates.iter().any(|c| c == raw) {
        return Ok(raw.to_string());
    }
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("i.") {
        return Err(SessionError::runtime(
            198,
            format!("factor-variable operator i. not allowed in at(): `{raw}`"),
        ));
    }
    let stripped = if let Some(rest) = lower.strip_prefix("c.") {
        &raw[raw.len() - rest.len()..]
    } else {
        raw
    };
    if covariates.iter().any(|c| c == stripped) {
        return Ok(stripped.to_string());
    }
    // `l.c.x` and `cL.x` are `L.x`.
    let lagged = match split_ts_before_fv_dydx(raw) {
        Some((operators, 'c', var)) => format!("{operators}.{var}"),
        _ => stripped.to_string(),
    };
    if let Some(ts_ref) = crate::dataset::ts_ops::parse_ts_varname(&lagged) {
        return resolve_ts_covariate(&ts_ref, raw, covariates);
    }
    resolve_unique_prefix(stripped, covariates).map(str::to_string)
}

/// True when `cov` is a non-identity time-series operated term on `base_var` (e.g. `L.d`, `L2.d`,
/// `F.d`, `D.d`, `S.d` for `base_var == "d"`).
fn is_ts_sibling_of(cov: &str, base_var: &str) -> bool {
    !base_var.contains('.')
        && crate::dataset::ts_ops::parse_ts_varname(cov)
            .is_some_and(|r| !r.chain.is_identity() && r.var == base_var)
}

/// `L.x` or `D.x` where `x` is the constant `v`.
fn of_constant(term: &str, v: f64) -> f64 {
    let chain = term.rsplit_once('.').map_or("", |(chain, _)| chain);
    if chain.contains(['D', 'S']) { 0.0 } else { v }
}

/// Black-box Stata 19.5: a margin for which `at()` and the marginlist leave no covariate to the data
/// is evaluated in one row, the first of the dataset, whatever the sample. `expression()` reads its
/// other variables there.
#[derive(Clone, Copy, Default)]
struct OneRow {
    used: bool,
    /// A lag or lead of a marginlist factor is missing in the first row, so that the margin is not
    /// estimable and its slope missing.
    lacks_lag: bool,
}

impl OneRow {
    /// `fixed` holds what `at()` and `atmeans` set, not yet the marginlist. Predictions with an
    /// offset, and `vce(unconditional)`, need every row.
    fn of(
        fixed: &HashMap<String, Cov>,
        covariates: &[String],
        marginlist: &[(String, i64)],
        opts: &MarginsOptions,
        function: Option<&MarginsExpression>,
        offset: bool,
        session: &StataSession,
    ) -> Self {
        let predicts = function.is_none_or(|f| !f.predictions.is_empty());
        if opts.unconditional || offset && predicts {
            return Self::default();
        }
        let is_listed = listed_covariates(covariates, marginlist, fixed);
        let is_held = |c: &&String| matches!(fixed.get(*c), Some(Cov::Value(_) | Cov::Mix(_)));
        let (held, left): (Vec<&String>, Vec<&String>) = covariates
            .iter()
            .filter(|c| !marginlist.iter().any(|(var, _)| var == *c))
            .partition(is_held);
        let used = !covariates.is_empty()
            && covariates.iter().all(|c| is_listed(c) || is_held(&c))
            && !(held.is_empty() && opts.atmeans);
        // `F.h` is there if the row it refers to is, whatever the value of `h`.
        let time = session.dataset().characteristic("_dta", CHAR_TS_VAR);
        let is_missing = |term: &&String| {
            let chain = term.rsplit_once('.').map_or("", |(chain, _)| chain);
            let term = format!("{chain}.{}", time.unwrap_or_default());
            let first = parse_expr(&term).and_then(|term| eval_expr(&term, session, Some(0)));
            !matches!(first.map(|v| v.as_num()), Ok(Ok(StataNum::Finite(_))))
        };
        Self {
            used,
            lacks_lag: used && predicts && left.iter().any(|c| c.contains('.') && is_missing(c)),
        }
    }
}

/// Black-box Stata 19.5: the margins that hold a covariate at a value compute `L.x` and `D.x`
/// from that value, unless `at()` or `atmeans` sets them too, or they are `observed`. A factor only
/// does so in the marginlist, not in `at()`.
fn fix_lags(
    fixed: &mut HashMap<String, Cov>,
    covariates: &[String],
    is_factor: impl Fn(&str) -> bool,
    marginlist: &[(String, i64)],
    observed: &[String],
) {
    let lagged = |term: &&String| !fixed.contains_key(*term) && !observed.contains(term);
    let values: Vec<(String, f64)> = covariates
        .iter()
        .filter(lagged)
        .filter_map(|term| {
            let of = |var: &str| is_ts_sibling_of(term, var);
            let level = marginlist.iter().find(|(var, _)| of(var));
            let value = level.map(|(_, level)| *level as f64).or_else(|| {
                fixed.iter().find_map(|(var, cov)| match cov {
                    Cov::Value(v) if of(var) && !is_factor(var) => Some(*v),
                    _ => None,
                })
            })?;
            Some((term.clone(), of_constant(term, value)))
        })
        .collect();
    fixed.extend(values.into_iter().map(|(term, v)| (term, Cov::Value(v))));
}

/// The terms such as `L.x` that a derivative with respect to `x` moves with it.
#[derive(Default)]
struct MovedLags {
    terms: Vec<String>,
    /// The chain rule of Stata 19.5 (black-box) reads the k factors of a product that move with
    /// `x` as `x^k`: k times the product without the last one, so `c.x#c.L.x` gives `2*x`.
    as_power: bool,
    /// The continuous variable of the derivative and its lags in `dydx()`, which keep their values
    /// in the data under `at(x=1)`.
    observed: Vec<String>,
    /// Stata shifts the data instead of using the chain rule.
    shifts: bool,
}

/// Black-box Stata 19.5: `L.x` moves with `x` unless it is held at a value or `dydx()` lists it
/// beside a continuous `x`. So does `D.x`, except where Stata `shifts` the data by a small step
/// instead of using the chain rule. A contrast leaves a lag of the marginlist where it is.
fn moved_lags(
    fixed: &HashMap<String, Cov>,
    covariates: &[String],
    marginlist: &[(String, i64)],
    deriv: Option<&(String, Option<(i64, i64)>)>,
    listed: &[DydxTerm],
    shifts: bool,
) -> MovedLags {
    let Some((var, levels)) = deriv else {
        return MovedLags::default();
    };
    let is_listed = |term: &String| {
        listed
            .iter()
            .any(|t| matches!(t, DydxTerm::Continuous(v) if v == term))
    };
    let moves = |term: &&String| {
        is_ts_sibling_of(term, var)
            && !fixed.contains_key(*term)
            && !marginlist.iter().any(|(listed, _)| listed == *term)
            && (levels.is_some() || !(is_listed(term) || shifts && of_constant(term, 1.0) == 0.0))
    };
    let terms: Vec<String> = covariates.iter().filter(moves).cloned().collect();
    let as_power = !shifts && !terms.is_empty();
    let stays = |term: &&String| *term == var || (is_ts_sibling_of(term, var) && is_listed(term));
    let own = covariates.iter().filter(|_| levels.is_none());
    MovedLags {
        observed: own.filter(stays).cloned().collect(),
        terms,
        as_power,
        shifts,
    }
}

/// Parse one `at(...)` specification into its points: the product of its numlists. Black-box Stata
/// 19.5: the first covariate of the model varies slowest, however `at()` orders them.
fn parse_at_spec(
    spec: &str,
    covariates: &[String],
    factor_vars: &[String],
) -> Result<Vec<AtPoint>, SessionError> {
    // Black-box Stata 19.5: commas are valid inside parenthesized numlists `at(x=(1,2,3))`,
    // whereas a top-level comma outside parentheses `at(x1=0, x2=1)` is `r(198)`.
    let mut comma_depth = 0i32;
    for ch in spec.chars() {
        match ch {
            '(' => comma_depth += 1,
            ')' => comma_depth -= 1,
            ',' if comma_depth == 0 => {
                return Err(SessionError::runtime(198, format!("at({spec}) invalid")));
            }
            _ => {}
        }
    }
    let tokens = split_at_tokens(spec);
    let mut dims: Vec<(String, Vec<AtSetting>)> = Vec::new();
    // Black-box Stata 19.5: bare covariate names in `at()` default to `(mean)`, and explicit
    // `var = val` assignments do NOT reset the active `(stat)` for subsequent bare covariates
    // (e.g. `at(x1 x2 = 0)` -> `x1=(mean), x2=0`; `at((median) x1 x2 = 0 x3)` -> `x1,x3=(median)`).
    let mut current_stat = AtStat::Mean;
    let set = |dims: &mut Vec<(String, Vec<AtSetting>)>, var: &str, vals: Vec<AtSetting>| {
        if let Some(slot) = dims.iter_mut().find(|(v, _)| v == var) {
            // Black-box Stata 19.5: `at(x=0 x=1)` / `at(x==0 x==1)` appends value points
            // for the same covariate, and explicit `var=val` settings always take precedence
            // over `(stat)` specs (even a later `(mean) _all`, `(asobserved) _all`, or `(mean) x`).
            let existing_values = slot.1.iter().all(|s| matches!(s, AtSetting::Value(_)));
            let incoming_values = vals.iter().all(|s| matches!(s, AtSetting::Value(_)));
            if existing_values && incoming_values {
                for v in vals {
                    if !slot.1.contains(&v) {
                        slot.1.push(v);
                    }
                }
            } else if existing_values && !incoming_values {
                // Keep explicit numeric setting(s).
            } else {
                slot.1 = vals;
            }
        } else {
            dims.push((var.to_string(), vals));
        }
    };
    for token in tokens {
        if token.starts_with('(') && token.ends_with(')') {
            current_stat = parse_at_stat(&token[1..token.len() - 1])?;
            continue;
        }
        if let Some((var_raw, value)) = token.split_once('=') {
            let var_trim = var_raw.trim();
            if var_trim.is_empty()
                || var_trim.contains('(')
                || var_trim.contains(')')
                || var_trim.contains(char::is_whitespace)
            {
                return Err(SessionError::runtime(198, format!("at({token}) invalid")));
            }
            let var = resolve_covariate_token(var_trim, covariates)?;
            let value = value.trim().strip_prefix('=').unwrap_or(value).trim();
            if !covariates.iter().any(|c| c == &var) {
                return Err(SessionError::runtime(
                    322,
                    format!("variable {var} not found in list of covariates"),
                ));
            }
            refuse_both("at", &var, covariates)?;
            let inner = value
                .strip_prefix('(')
                .and_then(|v| v.strip_suffix(')'))
                .unwrap_or(value);
            let nums = crate::runtime::control_flow::expand_numlist(inner)?;
            if nums.is_empty() {
                return Err(SessionError::syntax(format!("at({token}) invalid")));
            }
            // Black-box Stata 19.5: a repeated value is one at-point (`at(x=(0 1 0))` is 0 1).
            let mut vals: Vec<AtSetting> = Vec::new();
            for v in nums.into_iter().map(AtSetting::Value) {
                if !vals.contains(&v) {
                    vals.push(v);
                }
            }
            set(&mut dims, &var, vals);
            continue;
        }
        let stat = current_stat.clone();
        let vars: Vec<String> = match token.as_str() {
            "_all" => covariates.to_vec(),
            "_continuous" => covariates
                .iter()
                .filter(|c| !factor_vars.contains(c))
                .cloned()
                .collect(),
            "_factor" => factor_vars.to_vec(),
            name => {
                if name.contains('(') || name.contains(')') {
                    return Err(SessionError::runtime(198, format!("at({token}) invalid")));
                }
                let resolved = resolve_covariate_token(name, covariates)?;
                if !covariates.iter().any(|c| c == &resolved) {
                    return Err(SessionError::runtime(
                        322,
                        format!("variable {name} not found in list of covariates"),
                    ));
                }
                refuse_both("at", &resolved, covariates)?;
                vec![resolved]
            }
        };
        for var in vars {
            set(&mut dims, &var, vec![AtSetting::Stat(stat.clone())]);
        }
    }
    // Black-box Stata 19.5: empty `at()` or bare `at((mean))` with no covariates listed after the
    // statistic fixes no covariates (`r(at)` stays 1x1 missing).
    if dims.is_empty() {
        return Ok(Vec::new());
    }
    dims.sort_by_key(|(var, _)| covariates.iter().position(|c| c == var));
    let mut points: Vec<AtPoint> = vec![Vec::new()];
    for (var, vals) in &dims {
        let mut next = Vec::with_capacity(points.len() * vals.len());
        for point in &points {
            for val in vals {
                let mut p = point.clone();
                p.push((var.clone(), val.clone()));
                next.push(p);
            }
        }
        points = next;
    }
    Ok(points)
}

fn parse_at_stat(text: &str) -> Result<AtStat, SessionError> {
    let t = text.trim().to_ascii_lowercase();
    Ok(match t.as_str() {
        "mean" | "means" => AtStat::Mean,
        "median" | "medians" => AtStat::Median,
        "min" | "mins" => AtStat::Min,
        "max" | "maxs" => AtStat::Max,
        "zero" => AtStat::Zero,
        "asobserved" => AtStat::AsObserved,
        p if p.starts_with('p')
            && p[1..]
                .parse::<f64>()
                .is_ok_and(|v| v.is_finite() && v > 0.0 && v < 100.0) =>
        {
            AtStat::Pctile(p[1..].parse::<f64>().unwrap_or(50.0))
        }
        other => {
            return Err(SessionError::runtime(
                198,
                format!("margins at(({other})): invalid statistic"),
            ));
        }
    })
}

/// Split an `at()` body into `(stat)`, `var=value`, `var=(numlist)` and bare-name tokens.
fn split_at_tokens(spec: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_stat_paren = false;
    let mut in_val_paren = false;
    let chars: Vec<char> = spec.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        match ch {
            '(' => {
                if depth == 0 {
                    if cur.ends_with('=') {
                        in_val_paren = true;
                    } else {
                        if !cur.is_empty() {
                            out.push(std::mem::take(&mut cur));
                        }
                        in_stat_paren = true;
                    }
                }
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth -= 1;
                cur.push(ch);
                if depth == 0 && (in_stat_paren || in_val_paren) {
                    out.push(std::mem::take(&mut cur));
                    in_stat_paren = false;
                    in_val_paren = false;
                }
            }
            '=' if depth == 0 => {
                // Glue `var = value` / `var == value` together.
                while cur.ends_with(' ') {
                    cur.pop();
                }
                if cur.is_empty()
                    && let Some(prev) = out.pop()
                {
                    cur = prev;
                }
                cur.push('=');
                i += 1;
                if i < chars.len() && chars[i] == '=' {
                    i += 1;
                }
                while i < chars.len() && chars[i].is_whitespace() {
                    i += 1;
                }
                continue;
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() && !cur.ends_with('=') {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
        i += 1;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Factor levels of `var` actually present in the fitted `e(b)` design columns (so `regress y
/// 1.g 2.g x` exposes only `{1, 2}` rather than unobserved/omitted dataset level `0`).
fn factor_eb_levels(design: &FittedDesignSpec, var: &str) -> Vec<i64> {
    let mut out = Vec::new();
    for col in &design.columns {
        for comp in &col.components {
            if let FittedComponent::FactorLevel { var: v, level, .. } = comp
                && v == var
                && !out.contains(level)
            {
                out.push(*level);
            }
        }
    }
    out.sort_unstable();
    out
}

/// Factor variables of the fitted design with their observed levels and base level.
fn factor_info(design: &FittedDesignSpec) -> Vec<(String, Vec<i64>, i64)> {
    let mut out: Vec<(String, Vec<i64>, i64)> = Vec::new();
    for col in &design.columns {
        for comp in &col.components {
            if let FittedComponent::FactorLevel { var, .. } = comp
                && !out.iter().any(|(v, _, _)| v == var)
            {
                // `etregress` adds `1.treatment` to its equation without a list of the levels.
                let levels = design.factor_levels.get(var).cloned();
                let levels = levels.unwrap_or_else(|| vec![0, 1]);
                let base = model_base(design, var)
                    .or_else(|| levels.first().copied())
                    .unwrap_or(0);
                out.push((var.clone(), levels, base));
            }
        }
    }
    out
}

/// Whether the base level of a factor has a column of its own but another level has none.
fn lacks_a_level(design: &FittedDesignSpec, factors: &[(String, Vec<i64>, i64)]) -> bool {
    let has_own = |name: &str, wanted: i64| {
        design.columns.iter().any(|c| {
            matches!(c.components.as_slice(), [FittedComponent::FactorLevel { var, level, .. }]
                if var == name && *level == wanted)
        })
    };
    factors.iter().any(|(var, levels, base)| {
        has_own(var, *base) && levels.iter().any(|&level| !has_own(var, level))
    })
}

/// The variable whose groups `xtreg, fe` and `areg` absorb, by the results that they store.
fn absorbed_variable<'a>(e: impl Fn(&str) -> Option<&'a str>) -> Option<&'a str> {
    match e("cmd")? {
        "areg" => e("absvar"),
        "xtreg" if e("model") == Some("fe") => e("ivar"),
        _ => None,
    }
}

/// Whether a column has a level of a factor or is an interaction.
///
/// Black-box Stata 19.5: `margins` looks for functions that are not estimable only in an equation
/// that has such a term. `regress`, `anova` and a fit that absorbs groups need none.
fn has_factor_term(columns: &[FittedColumnSpec]) -> bool {
    let is_level = |c: &FittedComponent| matches!(c, FittedComponent::FactorLevel { .. });
    let mut terms = columns.iter().map(|c| &c.components);
    terms.any(|parts| parts.len() > 1 || parts.iter().any(is_level))
}

/// The design in which `margins` looks for functions that are not estimable: of an ordered model its
/// regressors with a constant for the cutpoints, of `mlogit` the first equation that is not the base.
pub(crate) fn estimability_design(est: &EstimationResult) -> FittedDesignSpec {
    let mut design = est.design.clone();
    let cmd = est.macros.get("cmd").unwrap_or(&est.cmd);
    match cmd.as_str() {
        "ologit" | "oprobit" => {
            let is_cut = |c: &FittedColumnSpec| {
                let mut parts = c.components.iter();
                parts.all(|part| matches!(part, FittedComponent::Constant))
            };
            design.columns.retain(|c| !is_cut(c));
            design.columns.push(FittedColumnSpec {
                stripe: (String::new(), "_cons".to_string()),
                components: vec![FittedComponent::Constant],
                is_base: false,
                is_empty: false,
                is_duplicate: false,
                is_omitted: false,
                drops_predicted_obs: false,
                perfect_pred_kept_value: 0.0,
            });
            design.include_constant = true;
        }
        "mlogit" => {
            let first = design.columns.iter().find(|c| !c.is_omitted);
            if let Some(name) = first.map(|c| c.stripe.0.clone()) {
                design.columns.retain(|c| c.stripe.0 == name);
            }
        }
        _ => {}
    }
    design
}

/// [`DesignAliases::compute_from_snapshot`], which reads all rows of the fit. They never change, so
/// that the next `margins` after the same fit gets the answer of the last one.
fn aliases_in_fit(
    design: &FittedDesignSpec,
    fitted: &Arc<DesignAliasSnapshot>,
) -> Option<DesignAliases> {
    type Last = (
        Weak<DesignAliasSnapshot>,
        Vec<FittedColumnSpec>,
        Option<DesignAliases>,
    );
    /// Coefficients that are worth keeping.
    const MOST_KEPT: usize = 1 << 21;
    thread_local! {
        static LAST: RefCell<Option<Last>> = const { RefCell::new(None) };
    }
    let last = LAST.with_borrow(|last| {
        // The address is not used again while the `Weak` is there.
        let (of, columns, aliases) = last.as_ref()?;
        let is_same = of.as_ptr() == Arc::as_ptr(fitted) && *columns == design.columns;
        is_same.then(|| aliases.clone())
    });
    last.unwrap_or_else(|| {
        let aliases = DesignAliases::compute_from_snapshot(design, fitted);
        let size = |a: &DesignAliases| a.omitted.len().saturating_mul(a.active.len());
        let is_kept = aliases.as_ref().map_or(0, size) <= MOST_KEPT;
        let kept = is_kept.then(|| {
            let of = Arc::downgrade(fitted);
            (of, design.columns.clone(), aliases.clone())
        });
        LAST.set(kept);
        aliases
    })
}

/// The dependencies in [`estimability_design`], of `n_cols` columns, that `estimates save` kept.
fn saved_aliases(design: &FittedDesignSpec, n_cols: usize) -> Option<DesignAliases> {
    let saved = design.aliases.clone()?;
    let mut columns = saved.omitted.iter().map(|(j, _)| j).chain(&saved.active);
    let fits = !saved.omitted.is_empty() && columns.all(|&j| j < n_cols);
    fits.then_some(saved)
}

/// `snap` with the groups that the fit absorbs, for [`absorbed_aliases`], and without the
/// observations [`unused_in_survey`].
///
/// Black-box Stata 19.5: a cell that is empty in `svy, subpop()`, or has only weights of zero, is not
/// estimable, whatever the rest of the sample has there. That is settled by the fit, also if `in1`
/// of `subpop(in1)` is replaced or dropped later.
pub(crate) fn with_absorbed_groups(
    mut snap: DesignAliasSnapshot,
    macros: &BTreeMap<String, String>,
    unused: &[usize],
    session: &StataSession,
) -> Arc<DesignAliasSnapshot> {
    if let Some(name) = absorbed_variable(|name| macros.get(name).map(String::as_str))
        && snap.columns.iter().all(|(known, _)| known != name)
        && let Some(groups) = session.dataset().variable(name)
    {
        snap.columns.push((name.to_string(), groups.data_arc()));
    }
    if !unused.is_empty() {
        let used = Arc::make_mut(&mut snap.esample);
        for &row in unused {
            // A deferred sample is still empty.
            if let Some(used) = used.get_mut(row) {
                *used = false;
            }
        }
    }
    Arc::new(snap)
}

/// The observations that a `svy` fit does not use: those outside `e(subpop)`, and those whose survey
/// weight is zero. None without `svy`.
pub(crate) fn unused_in_survey(
    session: &StataSession,
    macros: &BTreeMap<String, String>,
) -> Vec<usize> {
    let is_svy = macros.get("prefix").is_some_and(|prefix| prefix == "svy");
    let rows = is_svy.then(|| survey_rows_without_use(session, macros).ok());
    rows.flatten().unwrap_or_default()
}

fn survey_rows_without_use(
    session: &StataSession,
    macros: &BTreeMap<String, String>,
) -> Result<Vec<usize>, SessionError> {
    let prefix = subpop_of_fit(macros.get("subpop").map_or("", String::as_str))?;
    let design = svy::SvyDesign::default();
    let sample = svy::build_svy_sample(session, &design, &prefix, None, None, &[], &[])?;
    // Asked for `regress`, this returns the weights for any command.
    let weights = crate::estimation::estimability::capture_weights_for_estimation(
        session,
        "regress",
        Some("pweight"),
        macros.get("wexp").map(String::as_str),
    );
    let has_weight = |row: usize| weights.as_ref().is_none_or(|weights| weights[row] > 0.0);
    let rows = sample.rows.iter().zip(&sample.in_subpop);
    Ok(rows
        .filter(|(row, is_in)| !(**is_in && has_weight(**row)))
        .map(|(row, _)| *row)
        .collect())
}

/// `subpop()` of `svy` from `e(subpop)`.
fn subpop_of_fit(subpop: &str) -> Result<svy::SvyPrefixOpts, SessionError> {
    let (name, condition, _) = crate::commands::extract_if_in(subpop)?;
    let mut prefix = svy::SvyPrefixOpts::default();
    prefix.subpop_var = Some(name).filter(|name| !name.is_empty());
    prefix.subpop_if = condition;
    Ok(prefix)
}

/// The alias structure of a model that absorbs the groups of `panel` (`xtreg, fe`, `areg`).
///
/// Black-box Stata 19.5: `margins` projects on the design that these fit, the regressors in
/// deviations from their group means with the overall means added back. There a regressor that is
/// constant within groups is its mean times `_cons`. So beside an omitted `i.arm`, `margins hw` is
/// estimable in a sample that has the model's shares of `arm`, and `margins arm` is not. All of it
/// is that of the fit, also after `drop id` or `replace`.
///
/// `None` if only bases and empty cells are omitted.
fn absorbed_aliases(design: &FittedDesignSpec, panel: &str) -> Option<DesignAliases> {
    let fitted = design.alias_snapshot.as_deref()?;
    let mut columns = design.columns.iter();
    if !columns.any(|c| c.is_omitted && !c.is_base && !c.is_empty) {
        return None;
    }
    // Every column but `_cons` is a product of variables and levels of variables.
    let place = |name: &str| fitted.columns.iter().position(|(n, _)| n == name);
    let part = |c: &FittedComponent| match c {
        FittedComponent::Constant => None,
        FittedComponent::Continuous { var, .. } => Some(place(var).map(|v| (v, None))),
        FittedComponent::FactorLevel { var, level, .. } => {
            Some(place(var).map(|v| (v, Some(*level))))
        }
    };
    let is_constant = |j: &usize| {
        let mut parts = design.columns[*j].components.iter();
        parts.all(|c| matches!(c, FittedComponent::Constant))
    };
    let (constants, work): (Vec<usize>, Vec<usize>) =
        (0..design.columns.len()).partition(is_constant);
    let parts_of = |&j: &usize| {
        design.columns[j]
            .components
            .iter()
            .filter_map(part)
            .collect()
    };
    let parts: Vec<Vec<(usize, Option<i64>)>> = work.iter().map(parts_of).collect::<Option<_>>()?;
    let value = |j: usize, row: &[f64]| -> f64 {
        let part = |&(var, level): &(usize, Option<i64>)| match level {
            Some(level) => f64::from(is_level(row[var], level)),
            None => row[var],
        };
        parts[j].iter().map(part).product()
    };
    // A product of levels is visited only on the rows that have its first level.
    let mut varying = Vec::new();
    let mut by_level: BTreeMap<usize, HashMap<i64, Vec<usize>>> = BTreeMap::new();
    for (j, parts) in parts.iter().enumerate() {
        match parts[0] {
            (var, Some(level)) if parts.iter().all(|part| part.1.is_some()) => {
                let levels = by_level.entry(var).or_default();
                levels.entry(level).or_default().push(j);
            }
            _ => varying.push(j),
        }
    }

    // Cross-products of the deviations from the group means, and the overall means. A continuous
    // column is taken from its value on the first row of the group, so that nothing cancels.
    let m = work.len();
    let groups = &fitted.columns[place(panel)?].1;
    let used: BTreeSet<usize> = parts.iter().flatten().map(|&(var, _)| var).collect();
    let (mut total, mut mean, mut cross) = (0.0, vec![0.0; m], vec![0.0; m * m]);
    let (mut shift, mut sums) = (vec![0.0; m], vec![0.0; m]);
    let mut row_values = vec![0.0; fitted.columns.len()];
    let mut nonzero: Vec<(usize, f64)> = Vec::new();
    let sample = fitted.esample.iter().enumerate().filter(|(_, s)| **s);
    let mut rows: Vec<usize> = sample.map(|(row, _)| row).collect();
    rows.sort_by(|&a, &b| groups.cmp_rows(a, b));
    for group in rows.chunk_by(|&a, &b| groups.cmp_rows(a, b).is_eq()) {
        let mut weight = 0.0;
        for (k, &row) in group.iter().enumerate() {
            for &var in &used {
                let Some(StataNum::Finite(v)) = fitted.columns[var].1.get_num(row) else {
                    return None;
                };
                row_values[var] = v;
            }
            let w = fitted.weights.as_ref().map_or(1.0, |w| w[row]);
            weight += w;
            nonzero.clear();
            for &j in &varying {
                let v = value(j, &row_values);
                if k == 0 {
                    shift[j] = v;
                }
                mean[j] += w * v;
                nonzero.push((j, v - shift[j]));
            }
            for (&var, levels) in &by_level {
                let level = row_values[var] as i64;
                for &j in levels.get(&level).into_iter().flatten() {
                    let v = value(j, &row_values);
                    mean[j] += w * v;
                    nonzero.push((j, v));
                }
            }
            nonzero.retain(|&(_, v)| v != 0.0);
            for &(a, va) in &nonzero {
                sums[a] += w * va;
                for &(b, vb) in &nonzero {
                    cross[a * m + b] += w * va * vb;
                }
            }
        }
        total += weight;
        let touched: Vec<usize> = (0..m).filter(|&j| sums[j] != 0.0).collect();
        for &a in &touched {
            for &b in &touched {
                cross[a * m + b] -= sums[a] * sums[b] / weight;
            }
        }
        touched.iter().for_each(|&j| sums[j] = 0.0);
    }
    mean.iter_mut().for_each(|v| *v /= total);

    // Each omitted column on the active ones; `_cons` takes up the means.
    let active = design.active_col_indices();
    let constant = active.iter().position(|j| constants.contains(j))?;
    let places = active.iter().enumerate();
    let places = places.filter_map(|(at, j)| Some((at, work.binary_search(j).ok()?)));
    let fits: Vec<(usize, usize)> = places.filter(|&(_, a)| cross[a * m + a] > 0.0).collect();
    let k = fits.len();
    let block = fits
        .iter()
        .flat_map(|a| fits.iter().map(move |b| (a.1, b.1)));
    let block: Vec<f64> = block.map(|(a, b)| cross[a * m + b]).collect();
    let inverse = crate::estimation::ml_common::invert_sym(&block, k)?;
    let mut omitted = Vec::new();
    for (o, &column) in work.iter().enumerate() {
        if !design.columns[column].is_omitted {
            continue;
        }
        let mut coefs = vec![0.0; active.len()];
        coefs[constant] = mean[o];
        for (i, &(at, a)) in fits.iter().enumerate() {
            let terms = fits.iter().enumerate();
            let terms = terms.map(|(j, &(_, b))| inverse[i * k + j] * cross[b * m + o]);
            coefs[at] = terms.sum();
            coefs[constant] -= coefs[at] * mean[a];
        }
        if coefs.iter().any(|v| !v.is_finite()) {
            return None;
        }
        omitted.push((column, coefs));
    }
    Some(DesignAliases { active, omitted })
}

/// Percentile `p` of `(value, weight)` pairs, as `summarize, detail` has it (black-box Stata 19.5).
/// Without weights two neighbours are averaged where the rank is whole. With weights, even equal
/// ones, they are averaged where the running weight misses the target by less than 1e-7 of the
/// total on one side only.
fn percentile(mut pairs: Vec<(f64, f64)>, has_weights: bool, p: f64) -> f64 {
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pairs.iter().map(|(_, w)| *w).sum();
    let target = total * p / 100.0;
    let slack = if has_weights { 1e-7 } else { 1e-12 };
    let near = |running: f64| (running - target).abs() < slack * total;
    let average_from = |i: usize| match pairs.get(i + 1) {
        Some(next) => 0.5 * (pairs[i].0 + next.0),
        None => pairs[i].0,
    };
    let mut below = 0.0;
    for (i, &(x, w)) in pairs.iter().enumerate() {
        let running = below + w;
        if (running - target).abs() <= 1e-12 * total {
            return average_from(i);
        }
        if running > target {
            return match (i > 0 && near(below), near(running)) {
                (true, false) => average_from(i - 1),
                (false, true) => average_from(i),
                _ => x,
            };
        }
        below = running;
    }
    pairs.last().map_or(f64::NAN, |&(x, _)| x)
}

/// `r(error)` code of a margin that is not estimable (black-box Stata 19.5: after
/// `regress y x i.g if g<2`, `margins, noesample` averages over rows with `g = 2`, whose design
/// rows break the `0b.g + 1.g = _cons` identity of the model, so the margin is posted as
/// `r(b) = 0`, `r(V) = 0`, `r(error) = 8` with missing `b`/`se`/`t`/`pvalue`/`ll`/`ul` in
/// `r(table)` and `r(_N) = e(N)`; `noestimcheck` reports the finite value). See
/// [`DesignAliases`].
const ESTIMABILITY_ERROR: f64 = 8.0;

/// Default `estimtolerance()` (black-box Stata 19.5: `1e-5`).
const DEFAULT_ESTIMTOLERANCE: f64 = 1e-5;

/// `df(...)` option value: unspecified, `df(.)` (force normal/z inference), or finite `df(#)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum DfOption {
    #[default]
    Unspecified,
    ForceNormal,
    Finite(f64),
}

/// Multiple-comparison adjustment method for `margins, mcompare(...)` / `pwcompare`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McompareMethod {
    NoAdjust,
    Bonferroni,
    Sidak,
    Scheffe,
}

impl McompareMethod {
    fn as_stata_name(self) -> &'static str {
        match self {
            Self::NoAdjust => "noadjust",
            Self::Bonferroni => "bonferroni",
            Self::Sidak => "sidak",
            Self::Scheffe => "scheffe",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::NoAdjust => "Unadjusted",
            Self::Bonferroni => "Bonferroni",
            Self::Sidak => "Sidak",
            Self::Scheffe => "Scheffe",
        }
    }
}

fn parse_mcompare_spec(raw: &str) -> Result<(McompareMethod, bool), SessionError> {
    if raw.contains(',') {
        return Err(SessionError::runtime(
            198,
            format!("mcompare({raw}) invalid"),
        ));
    }
    let toks: Vec<String> = raw
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if toks.is_empty() {
        return Ok((McompareMethod::NoAdjust, false));
    }
    if toks.len() > 2 {
        return Err(SessionError::runtime(
            198,
            format!("mcompare({raw}) invalid"),
        ));
    }
    let t = toks[0].as_str();
    let ab = |full: &str, min: usize| t.len() >= min && full.starts_with(t);
    let method = if ab("noadjust", 5) {
        McompareMethod::NoAdjust
    } else if ab("bonferroni", 3) {
        McompareMethod::Bonferroni
    } else if ab("sidak", 3) {
        McompareMethod::Sidak
    } else if ab("scheffe", 3) {
        McompareMethod::Scheffe
    } else if ab("tukey", 3) || ab("dunnett", 3) || t == "snk" || ab("duncan", 3) {
        return Err(SessionError::runtime(
            322,
            format!("method mcompare({t}) is not allowed with results from margins"),
        ));
    } else {
        return Err(SessionError::runtime(
            198,
            format!("mcompare({raw}) invalid"),
        ));
    };
    let adjustall = if let Some(sub) = toks.get(1) {
        if sub.len() >= 6 && "adjustall".starts_with(sub.as_str()) {
            true
        } else if sub.len() >= 8 && "noadjustall".starts_with(sub.as_str()) {
            false
        } else {
            return Err(SessionError::runtime(
                198,
                format!("mcompare({raw}) invalid"),
            ));
        }
    } else {
        false
    };
    // Black-box Stata 19.5: only Bonferroni and Sidak take `adjustall`.
    if adjustall && !matches!(method, McompareMethod::Bonferroni | McompareMethod::Sidak) {
        return Err(SessionError::runtime(
            198,
            format!("mcompare({raw}) invalid"),
        ));
    }
    Ok((method, adjustall))
}

/// Options of standalone `margins`.
#[derive(Debug, Default, Clone)]
struct MarginsOptions {
    /// The options given, by their full names.
    given: HashSet<&'static str>,
    at: Vec<String>,
    over: Vec<String>,
    deriv: Option<(DerivKind, String)>,
    /// `post`: overwrite `e(b)`/`e(V)` with the margin estimates.
    post: bool,
    /// `coeflegend` / `coefl`: display `_b[...]` coefficient legend instead of SE/z/CI columns.
    coeflegend: bool,
    level: Option<f64>,
    nose: bool,
    atmeans: bool,
    asbalanced: bool,
    /// `df(#)` / `df(.)`: override degrees of freedom or force normal inference.
    df: DfOption,
    /// `continuous`: differentiate factor indicators continuously at observed data.
    continuous: bool,
    /// `noesample`: predict and average over every `if`/`in` row, not only `e(sample)`.
    noesample: bool,
    /// `noestimcheck`: skip the estimability check (see [`ESTIMABILITY_ERROR`]).
    noestimcheck: bool,
    /// `noweights`: ignore estimation weights when averaging margins.
    noweights: bool,
    /// Weights typed on `margins`, which replace those of the model in the averages.
    weight: Option<WeightSpec>,
    /// `estimtolerance(#)`: the estimability tolerance (see [`DesignAliases`]).
    estimtolerance: Option<f64>,
    /// Optional `predict(...)` statistic override (`xb`, `pr`, `mu`, `n`).
    predict: Option<String>,
    /// Per-`predict(...)` specifications in caller order for single- and multi-equation models
    /// (supports mixing e.g. `predict(outcome(1)) predict(xb outcome(2))`, and distinguishes
    /// truly empty `predict()` from whitespace-only `predict( )`).
    predict_specs: Vec<MarginsPredictSpec>,
    /// `expression()` as typed, unless it is the `predict()` option under another name.
    expression: Option<String>,
    nochainrule: bool,
    /// `expression()` was given. The default prediction is then that of `predict`, also for
    /// `expression(predict())`.
    own_predict: bool,
    /// `expression()` was given, if only for a prediction.
    is_expression: bool,
    /// `expression()`, read for the active model; `predict_specs` are its predictions.
    function: Option<MarginsExpression>,
    /// `cformat(%fmt)` display format validated at parse time and checked for margins table width.
    cformat: Option<String>,
    /// `pformat(%fmt)` display format validated at parse time and checked for margins table width.
    pformat: Option<String>,
    /// `sformat(%fmt)` display format validated at parse time and checked for margins table width.
    sformat: Option<String>,
    /// `vce(unconditional)`: include covariate-sampling variability in VCE.
    unconditional: bool,
    /// What `over()` says about its variables, in the order given.
    over_atoms: Vec<MlAtomSpec>,
    /// The same for each variable, from [`settle_over`].
    over_factors: Vec<MlFactor>,
    /// The operators of the variables in `over()` (e.g. `over(r.g)`).
    over_contrasts: ContrastVarList,
    /// `over()` contrasts by itself.
    over_decides: bool,
    /// `over()` has a pattern such as `g*` that stands for several variables.
    over_is_pattern: bool,
    /// `grand`: also include the overall margin when a marginlist is given.
    grand: bool,
    /// `subpop([varname] [if exp])`: restrict evaluation to a subpopulation.
    subpop: Option<String>,
    /// `saving(filename [, replace double])`: save margins results dataset as `.dta`.
    saving: Option<(String, bool, bool)>,
    /// `plot` / `plot(marginsplot_opts)`: invoke `marginsplot` after `margins`.
    plot: Option<String>,
    /// `pwcompare` / `pwcompare(subopts)`: compute pairwise comparisons of margins.
    pwcompare: bool,
    /// `pwcompare(groups)` and `pwcompare(cimargins)`.
    pwcompare_margins: [bool; 2],
    /// `pwcompare()` with `pveffects`, `cieffects`, and `effects`.
    pwcompare_effects: [bool; 3],
    /// Print the margins and the comparisons of each term in ascending order.
    pwcompare_sort: bool,
    /// `contrast` / `contrast(subopts)`: compute contrasts & Wald tests of margins.
    contrast: Option<MarginsContrastOpts>,
    /// `mcompare(method [adjustall])`: multiple-comparison adjustment for margins or `pwcompare`.
    mcompare: Option<McompareMethod>,
    mcompare_adjustall: bool,
}

/// Contrast operator of a marginlist or `over()` factor, `atcontrast()`, or `predictcontrast()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContrastOp {
    kind: ContrastKind,
    /// The level of `rb2`, `gb(last)`. Black-box Stata 19.5: any operator takes one, which has to
    /// exist, and only `r` compares with it.
    base: Option<MlInlineBase>,
    /// A bit for each degree that `p2` or `q(1 3)` asks for, 0 for all of them.
    degrees: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContrastKind {
    /// `r`: against a reference level.
    Ref,
    /// `ar`: against the previous level.
    Ar,
    /// `a`: against the next level.
    Adj,
    /// `g`, `gw`: against the mean of all levels. The flag of this and the next two asks for
    /// levels weighted by their share of the margins sample.
    Grand(bool),
    /// `h`, `hw`: against the mean of the later levels.
    Helmert(bool),
    /// `j`, `jw`: against the mean of the earlier levels.
    Reverse(bool),
    /// `p`, `pw`, `q`, `qw`: orthogonal polynomials in the levels or, for `q`, in their places.
    Polynomial { by_value: bool, weighted: bool },
}

impl ContrastOp {
    const REF: Self = Self {
        kind: ContrastKind::Ref,
        base: None,
        degrees: 0,
    };

    fn is_weighted(self) -> bool {
        use ContrastKind::{Grand, Helmert, Polynomial, Reverse};
        matches!(
            self.kind,
            Grand(true) | Helmert(true) | Reverse(true) | Polynomial { weighted: true, .. }
        )
    }

    fn is_polynomial(self) -> bool {
        matches!(self.kind, ContrastKind::Polynomial { .. })
    }

    /// Black-box Stata 19.5: `margins rb99.g` and `margins ab99.g` show a missing level 99.
    fn shows_base(self) -> bool {
        use ContrastKind::{Adj, Ar, Ref};
        matches!(self.kind, Ref | Ar | Adj)
    }
}

/// A contrast operator with the levels that it compares.
type OperatorWithLevels = (ContrastOp, Option<Vec<i64>>);

/// Read `r`, `rb2`, `gw(1 3)`, `r(2 7)b4`, ... with the levels that it compares. The numbers of a
/// polynomial are degrees. `None` is no operator.
fn read_contrast_op(prefix: &str) -> Result<Option<OperatorWithLevels>, SessionError> {
    let prefix = prefix.trim();
    let is_end = |c: char| !c.is_ascii_alphabetic() || matches!(c, 'b' | 'B');
    let (name, rest) = prefix.split_at(prefix.find(is_end).unwrap_or(prefix.len()));
    let name = name.to_ascii_lowercase();
    let weighted = name.ends_with('w');
    let kind = match name.as_str() {
        "r" => ContrastKind::Ref,
        "ar" => ContrastKind::Ar,
        "a" => ContrastKind::Adj,
        "g" | "gw" => ContrastKind::Grand(weighted),
        "h" | "hw" => ContrastKind::Helmert(weighted),
        "j" | "jw" => ContrastKind::Reverse(weighted),
        "p" | "pw" | "q" | "qw" => ContrastKind::Polynomial {
            by_value: name.starts_with('p'),
            weighted,
        },
        _ => return Ok(None),
    };
    let end = match rest.strip_prefix('(') {
        Some(inner) => inner.find(')').map_or(rest.len(), |at| at + 2),
        None => rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len()),
    };
    let (levels, base) = rest.split_at(end);
    let error = |rc| SessionError::runtime(rc, format!("invalid contrast operator `{prefix}`"));
    let mut op = ContrastOp {
        kind,
        ..ContrastOp::REF
    };
    if !base.is_empty() {
        let base = base.strip_prefix(['b', 'B']).ok_or_else(|| error(198))?;
        op.base = Some(read_inline_base(base)?.ok_or_else(|| error(198))?);
    }
    if levels.is_empty() {
        return Ok(Some((op, None)));
    }
    let levels = levels.trim_matches(['(', ')']).replace(',', " ");
    let mut levels = parse_nonneg_int_levels(&levels)?;
    if !op.is_polynomial() {
        // Black-box Stata 19.5: `g2b4.g` compares levels 2 and 4.
        let base = op.base.and_then(MlInlineBase::level);
        levels.extend(base.filter(|base| !levels.contains(base)));
        levels.sort_unstable();
        return Ok(Some((op, Some(levels))));
    }
    for degree in levels {
        if !(1..64).contains(&degree) {
            return Err(error(175));
        }
        op.degrees |= 1 << degree;
    }
    Ok(Some((op, None)))
}

/// The base behind `ib`, `rb`, `gwb`, ...: `2`, `(2)`, `(#2)` (the second level), `(first)`,
/// `(last)`, `(freq)`. `None` is `(none)`.
fn read_inline_base(text: &str) -> Result<Option<MlInlineBase>, SessionError> {
    // Black-box Stata 19.5: `rb2b.g` and `rb(2)b.g` are `rb2.g`.
    let is_end = |c: char| c.is_ascii_digit() || c == ')';
    let body = text.trim_end_matches(['b', 'B']);
    let text = if body.ends_with(is_end) { body } else { text };
    let inner = text.strip_prefix('(').and_then(|s| s.strip_suffix(')'));
    let word = inner.unwrap_or(text).trim();
    let end = text.rsplit(')').next().unwrap_or(text).to_ascii_lowercase();
    let is_refused = if end.is_empty() {
        matches!(word, "#" | "frequen")
    } else {
        let mut marks = end.replacen("bn", "", 1);
        marks.retain(|c| !matches!(c, 'b' | 'c' | 'o'));
        marks.is_empty()
    };
    let error = |rc: i32| SessionError::runtime(rc, format!("invalid base level `{text}`"));
    let is_number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if is_number(word) {
        let level = word.parse().map_err(|_| error(175))?;
        return Ok(Some(MlInlineBase::Val(level)));
    }
    if let Some(place) = word
        .strip_prefix('#')
        .filter(|s| inner.is_some() && is_number(s))
    {
        let place = place.parse().map_err(|_| error(175))?;
        return Ok(Some(MlInlineBase::Nth(place)));
    }
    match (inner.is_some(), word) {
        (true, "first") => Ok(Some(MlInlineBase::First)),
        (true, "last") => Ok(Some(MlInlineBase::Last)),
        (true, "freq" | "frequ" | "freque" | "frequent") => Ok(Some(MlInlineBase::Freq)),
        (true, "none") => Ok(None),
        // `rb(3 4)`, `rb(2)n`, `rb-1`; else `rb`, `rblast`, `rb2n`, `rb(2)o`, `rb(2)bn`.
        _ if text.starts_with(['(', '-', '+']) && !is_refused => Err(error(111)),
        _ => Err(error(198)),
    }
}

/// What a compared level is compared with, as named by the value labels of `saving()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Versus {
    /// A dimension without an operator of its own.
    Base,
    Level(i64),
    /// The one level that is left for `h` or `j`.
    Remaining(i64),
    Mean,
    Later,
    Earlier,
}

impl Versus {
    /// The two sides of `(2 vs 1)`.
    fn sides(self, level: i64, name: impl Fn(i64) -> String) -> [String; 2] {
        let other = match self {
            Self::Base => "base".to_string(),
            Self::Level(other) => name(other),
            Self::Remaining(other) => format!(" {}", name(other)),
            Self::Mean => "mean".to_string(),
            Self::Later => format!(">{}", name(level)),
            Self::Earlier => format!("<{}", name(level)),
        };
        [name(level), other]
    }

    fn label(self, level: i64, name: impl Fn(i64) -> String) -> String {
        self.sides(level, name).join(" vs ")
    }
}

/// One contrast along one dimension.
struct ContrastStep {
    /// Its stripe, `ar3vs1.g`.
    stripe: String,
    /// The compared level.
    level: i64,
    versus: Versus,
    weights: Vec<(i64, f64)>,
}

/// Orthogonal polynomials over `levels` of `dim`, where each level has one of the `shares`. Black-box
/// Stata 19.5: they have mean 0 and variance 1, and a positive leading coefficient.
fn polynomial_steps(
    op: ContrastOp,
    dim: &str,
    levels: &[i64],
    shares: &[f64],
    name: &str,
) -> Vec<ContrastStep> {
    let mean = |values: &[f64]| -> f64 { values.iter().zip(shares).map(|(v, s)| v * s).sum() };
    let by_value = matches!(op.kind, ContrastKind::Polynomial { by_value: true, .. });
    let value = |(at, level): (usize, &i64)| if by_value { *level as f64 } else { at as f64 };
    let mut x: Vec<f64> = levels.iter().enumerate().map(value).collect();
    let center = mean(&x);
    x.iter_mut().for_each(|x| *x -= center);
    let times =
        |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a * b).collect() };
    let mut basis = vec![vec![1.0; levels.len()]];
    let mut steps = Vec::new();
    for degree in 1..levels.len() {
        let mut next = times(&x, &basis[degree - 1]);
        // Twice, because of the rounding of the first time.
        for known in basis.iter().chain(&basis) {
            let along = mean(&times(&next, known));
            add_scaled(&mut next, known, -along);
        }
        let size = mean(&times(&next, &next)).sqrt();
        next.iter_mut().for_each(|v| *v /= size);
        if op.degrees == 0 || (degree < 64 && op.degrees >> degree & 1 == 1) {
            let weights = times(&next, shares);
            steps.push(ContrastStep {
                stripe: format_factor_stripe_part(&format!("{name}{degree}"), dim),
                level: degree as i64,
                versus: Versus::Mean,
                weights: levels.iter().copied().zip(weights).collect(),
            });
        }
        basis.push(next);
    }
    steps
}

/// The contrasts of the operators other than `r` over `levels` of `dim`. `counts` weighs the
/// levels; `_at` and `_predict` have none, and their stripes then drop the `w` of `gw`, `hw`, `jw`
/// (black-box Stata 19.5).
fn contrast_steps(
    op: ContrastOp,
    dim: &str,
    levels: &[i64],
    counts: &BTreeMap<i64, f64>,
) -> Vec<ContrastStep> {
    let weighted = !counts.is_empty() && op.is_weighted();
    let step = |letter: &str, level: i64, others: &[i64], versus: Versus| {
        let size = |l: &i64| {
            if weighted {
                counts.get(l).copied().unwrap_or(0.0)
            } else {
                1.0
            }
        };
        let total: f64 = others.iter().map(size).sum();
        let mut weights: Vec<(i64, f64)> = others.iter().map(|l| (*l, -size(l) / total)).collect();
        match weights.iter_mut().find(|(l, _)| *l == level) {
            Some((_, weight)) => *weight += 1.0,
            None => weights.insert(0, (level, 1.0)),
        }
        let w = if weighted { "w" } else { "" };
        let mark = match versus {
            Versus::Level(other) | Versus::Remaining(other) => {
                format!("{letter}{w}{level}vs{other}")
            }
            _ => format!("{letter}{w}{level}"),
        };
        let stripe = format_factor_stripe_part(&mark, dim);
        ContrastStep {
            stripe,
            level,
            versus,
            weights,
        }
    };
    let pairs = levels.windows(2);
    let all = 0..levels.len();
    if let ContrastKind::Polynomial { by_value, .. } = op.kind {
        let size = |level| {
            if weighted {
                counts.get(level).copied().unwrap_or(0.0)
            } else {
                1.0
            }
        };
        let mut shares: Vec<f64> = levels.iter().map(size).collect();
        let total: f64 = shares.iter().sum();
        shares.iter_mut().for_each(|share| *share /= total);
        let (letter, w) = (
            if by_value { "p" } else { "q" },
            // Black-box Stata 19.5: without shares, `pw` keeps its name and `qw` does not.
            if weighted || by_value && op.is_weighted() {
                "w"
            } else {
                ""
            },
        );
        return polynomial_steps(op, dim, levels, &shares, &format!("{letter}{w}"));
    }
    match op.kind {
        ContrastKind::Ref | ContrastKind::Polynomial { .. } => Vec::new(),
        ContrastKind::Ar => pairs
            .map(|w| step("ar", w[1], &w[..1], Versus::Level(w[0])))
            .collect(),
        ContrastKind::Adj => pairs
            .map(|w| step("a", w[0], &w[1..], Versus::Level(w[1])))
            .collect(),
        ContrastKind::Grand(_) => all
            .map(|i| step("g", levels[i], levels, Versus::Mean))
            .collect(),
        ContrastKind::Helmert(_) => all
            .take(levels.len().saturating_sub(1))
            .map(|i| match &levels[i + 1..] {
                last @ [level] => step("h", levels[i], last, Versus::Remaining(*level)),
                later => step("h", levels[i], later, Versus::Later),
            })
            .collect(),
        ContrastKind::Reverse(_) => all
            .skip(1)
            .map(|i| match &levels[..i] {
                first @ [level] => step("j", levels[i], first, Versus::Remaining(*level)),
                earlier => step("j", levels[i], earlier, Versus::Earlier),
            })
            .collect(),
    }
}

/// Parsed suboptions of `margins, contrast[(subopts)]`.
#[derive(Debug, Clone, Default)]
struct MarginsContrastOpts {
    overall: bool,
    marginswithin: bool,
    atjoint: bool,
    overjoint: bool,
    predictjoint: bool,
    /// Display-only `sort` suboption (black-box Stata 19.5: exact spelling `"sort"`, accepted
    /// with `rc = 0` when a contrast runs and rejected with `r(198)` when no contrast runs).
    sort: bool,
    nowald: bool,
    /// Without it, `f_tail(k, d - k + 1)` of `(d - k + 1) / (k d) W` after `svy:`.
    nosvyadjust: bool,
    noeffects: bool,
    /// `pveffects`, `cieffects`, and `effects`.
    effects: [bool; 3],
    atcontrast: Option<ContrastOp>,
    predictcontrast: Option<ContrastOp>,
}

fn parse_dim_contrast_op(raw: &str, dim_suffix: &str) -> Result<ContrastOp, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SessionError::runtime(
            198,
            "contrast operator cannot be empty",
        ));
    }
    let invalid = || SessionError::runtime(198, format!("invalid contrast operator `{raw}`"));
    // Black-box Stata 19.5: `r.i._at` and `i.r._at` are `r._at`, and `r._AT` names another variable.
    let operator = match (trimmed.strip_suffix(dim_suffix), trimmed.rsplit_once('.')) {
        (Some(operator), _) => {
            let mut parts = operator
                .split('.')
                .filter(|part| !part.eq_ignore_ascii_case("i"));
            let operator = parts.next().ok_or_else(invalid)?;
            if parts.next().is_some() {
                return Err(invalid());
            }
            operator
        }
        // `r.`, `r.g`, and `zz._AT` are no operators.
        (None, Some((operator, name))) if !name.contains(')') => {
            let valid = !operator.contains('.') && read_contrast_op(operator)?.is_some();
            if !valid || !name.starts_with('_') {
                return Err(invalid());
            }
            return Err(SessionError::runtime(111, format!("{name} not found")));
        }
        _ => trimmed,
    };
    // Black-box Stata 19.5: `rb( 2)` is `rb2`, and there is no other blank.
    let base = operator.split_once('(').map(|(_, base)| base.trim_start());
    let base = base.filter(|base| base.starts_with(|c: char| c.is_ascii_digit()));
    if base.unwrap_or(operator).contains(char::is_whitespace) {
        let message = format!("invalid contrast operator `{raw}`");
        return Err(SessionError::runtime(111, message));
    }
    match read_contrast_op(operator)?.ok_or_else(invalid)? {
        (op, None) => Ok(op),
        _ => Err(SessionError::not_implemented(format!(
            "margins, contrast operator {operator} of {dim_suffix}"
        ))),
    }
}

/// Black-box Stata 19.5: only `noemptycells` may be repeated, and the two exclude each other.
fn check_emptycells(no: bool, seen: &mut HashSet<&'static str>) -> Result<(), SessionError> {
    let (on, off) = ("emptycells switch", "noemptycells switch");
    let is_new = seen.insert(if no { off } else { on });
    if !(no || is_new) || (seen.contains(on) && seen.contains(off)) {
        let message = "options emptycells and noemptycells conflict";
        return Err(SessionError::runtime(198, message));
    }
    Ok(())
}

/// The switches given to `contrast()` or `pwcompare()`. Black-box Stata 19.5: their names are
/// case-sensitive, each has a shortest abbreviation and a `no` form, and giving one twice, in
/// either form, is `r(198)`.
struct Switches {
    option: &'static str,
    /// Names and lengths of the shortest abbreviations.
    known: &'static [(&'static str, usize)],
    given: Vec<(&'static str, bool)>,
}

impl Switches {
    fn new(option: &'static str, known: &'static [(&'static str, usize)]) -> Self {
        let given = Vec::new();
        Self {
            option,
            known,
            given,
        }
    }

    fn read(&mut self, word: &str) -> Result<(), SessionError> {
        let (body, on) = match word.strip_prefix("no") {
            Some(body) => (body, false),
            None => (word, true),
        };
        let refuse = |why: &str| {
            let message = format!("{}(): suboption {word} {why}", self.option);
            Err(SessionError::runtime(198, message))
        };
        let mut known = self.known.iter();
        let Some((name, _)) = known.find(|(name, min)| abbreviates(body, name, *min)) else {
            return refuse("not allowed");
        };
        if self.given.iter().any(|(given, _)| given == name) {
            return refuse("specified more than once");
        }
        self.given.push((name, on));
        Ok(())
    }

    fn has(&self, name: &'static str, on: bool) -> bool {
        self.given.contains(&(name, on))
    }

    /// Whether `pveffects`, `cieffects`, and `effects` are given.
    fn effects(&self) -> [bool; 3] {
        ["pveffects", "cieffects", "effects"].map(|name| self.has(name, true))
    }
}

/// Whether `word` is `name` shortened to at least `min` characters.
fn abbreviates(word: &str, name: &str, min: usize) -> bool {
    word.len() >= min && name.starts_with(word)
}

fn parse_contrast_subopts(raw: &str) -> Result<MarginsContrastOpts, SessionError> {
    let mut c = MarginsContrastOpts::default();
    let mut switches = Switches::new(
        "contrast",
        &[
            ("effects", 3),
            ("cieffects", 2),
            ("pveffects", 2),
            ("wald", 4),
            ("lincom", 6),
            ("overall", 7),
            ("sort", 4),
            ("marginswithin", 8),
            ("atjoint", 2),
            ("overjoint", 4),
            ("predictjoint", 4),
            ("svyadjust", 3),
        ],
    );
    // Unlike the other `no` forms, `noeffects` may be repeated.
    let mut noeffects = false;
    let refuse = |message: String| Err(SessionError::runtime(198, message));
    for opt in parse_options(raw.trim())? {
        let word = opt.raw_name.as_str();
        let Some(arg) = opt.arg.as_deref().map(str::trim) else {
            if abbreviates(word, "noeffects", 5) {
                noeffects = true;
            } else {
                switches.read(word)?;
            }
            continue;
        };
        let (slot, dim) = if abbreviates(word, "atcontrast", 2) {
            (&mut c.atcontrast, "._at")
        } else if abbreviates(word, "predictcontrast", 4) {
            (&mut c.predictcontrast, "._predict")
        } else {
            return refuse(format!("contrast(): suboption {word}() not allowed"));
        };
        if arg.is_empty() {
            return refuse(format!("contrast(): option {word}() requires an argument"));
        }
        if slot.is_some() {
            return refuse(format!("contrast(): option {word}() given more than once"));
        }
        *slot = Some(parse_dim_contrast_op(arg, dim)?);
    }
    c.effects = switches.effects();
    if noeffects && c.effects.contains(&true) {
        return refuse("contrast(): noeffects may not be combined with effects".to_string());
    }
    c.noeffects = noeffects;
    c.nowald = switches.has("wald", false);
    c.overall = switches.has("overall", true);
    c.sort = switches.has("sort", true);
    c.marginswithin = switches.has("marginswithin", true);
    c.atjoint = switches.has("atjoint", true);
    c.overjoint = switches.has("overjoint", true);
    c.predictjoint = switches.has("predictjoint", true);
    c.nosvyadjust = switches.has("svyadjust", false);
    Ok(c)
}

/// Parsed `%t` datetime format properties for StataNow/SE 19.5 display format validation.
struct DatetimeFmtInfo {
    contains_dot: bool,
    rendered_width: usize,
}

/// Parse a Stata `%[-]?t{c,C,d,w,m,q,h,y,g}[codes]` display format (without the leading `%[-]?`).
fn parse_stata_datetime_fmt(rest: &str) -> Option<DatetimeFmtInfo> {
    let trest = rest.strip_prefix('t')?;
    // Black-box StataNow/SE 19.5: total datetime format string length excluding optional `-`
    // (i.e. `%` + `rest`) is capped at 56 bytes (`%td` + 53 chars valid; 54 chars rejected).
    if 1 + rest.len() > 56 {
        return None;
    }
    let mut chars = trest.chars();
    let unit = chars.next()?;
    let mut codes = chars.as_str();
    if unit == 'g' {
        return codes.is_empty().then_some(DatetimeFmtInfo {
            contains_dot: false,
            rendered_width: 9,
        });
    }
    if !matches!(unit, 'c' | 'C' | 'd' | 'w' | 'm' | 'q' | 'h' | 'y') {
        return None;
    }
    // Black-box StataNow/SE 19.5: `%t` datetime display formats share one token table across
    // units `c/C/d/w/m/q/h/y`. Named date/time tokens (`Month`, `Mon`, `Dayname`, `Day`, `HH`,
    // `Hh`, `SS`, `ss`, `AM`, `am`, `A.M.`, `a.m.`, `.s`, `.ss`, `.sss`) cannot be mixed with
    // single-letter shorthands (`C/c/Y/y/M/m/N/n/D/d/J/j/W/w/L/l`), whereas numeric tokens
    // (`CC`, `YY`, `NN`, `DD`, `JJJ`, `WW`, `MM`, `mm`, `hh`, `h`, `q`) are compatible with both.
    const NON_SHORT_TOKENS: &[(&str, usize)] = &[
        ("Dayname", 9),
        ("dayname", 9),
        ("Month", 9),
        ("month", 9),
        ("A.M.", 4),
        ("a.m.", 4),
        (".sss", 4),
        ("Mon", 3),
        ("mon", 3),
        ("Day", 3),
        ("day", 3),
        (".ss", 3),
        (".s", 2),
        ("HH", 2),
        ("Hh", 2),
        ("SS", 2),
        ("ss", 2),
        ("AM", 2),
        ("am", 2),
    ];
    const COMPAT_TOKENS: &[(&str, usize, usize)] = &[
        ("JJJ", 3, 9),
        ("jjj", 3, 9),
        ("CC", 2, 4),
        ("cc", 2, 4),
        ("YY", 2, 4),
        ("yy", 2, 4),
        ("NN", 2, 4),
        ("nn", 2, 4),
        ("DD", 2, 4),
        ("dd", 2, 4),
        ("MM", 2, 4),
        ("mm", 2, 4),
        ("WW", 2, 4),
        ("ww", 2, 4),
        ("hh", 2, 2),
        ("h", 1, 1),
        ("q", 1, 1),
        ("-", 1, 1),
        ("/", 1, 1),
        (":", 1, 1),
        (",", 1, 1),
        (".", 1, 1),
        ("_", 1, 1),
        (" ", 1, 1),
        ("+", 1, 1),
    ];
    const SHORT_DATE_TOKENS: &[(&str, usize)] = &[
        ("M", 9),
        ("L", 9),
        ("m", 3),
        ("l", 3),
        ("J", 3),
        ("j", 3),
        ("C", 2),
        ("c", 2),
        ("Y", 2),
        ("y", 2),
        ("N", 2),
        ("n", 2),
        ("D", 2),
        ("d", 2),
        ("W", 2),
        ("w", 2),
    ];
    let mut has_non_short = false;
    let mut has_short_date = false;
    let mut contains_dot = false;
    let mut normal_width = 0usize;
    let mut short_width = 0usize;
    while !codes.is_empty() {
        if let Some(after) = codes.strip_prefix('!') {
            let mut it = after.chars();
            let ch = it.next()?;
            if ch == '.' {
                contains_dot = true;
            }
            normal_width += 1;
            short_width += 1;
            codes = it.as_str();
            continue;
        }
        let mut matched = false;
        for &(tok, w) in NON_SHORT_TOKENS {
            if let Some(after) = codes.strip_prefix(tok) {
                codes = after;
                has_non_short = true;
                if tok.contains('.') {
                    contains_dot = true;
                }
                normal_width += w;
                short_width += w;
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        for &(tok, w_norm, w_short) in COMPAT_TOKENS {
            if let Some(after) = codes.strip_prefix(tok) {
                codes = after;
                if tok == "." {
                    contains_dot = true;
                }
                normal_width += w_norm;
                short_width += w_short;
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }
        for &(tok, w_short) in SHORT_DATE_TOKENS {
            if let Some(after) = codes.strip_prefix(tok) {
                codes = after;
                has_short_date = true;
                normal_width += w_short;
                short_width += w_short;
                matched = true;
                break;
            }
        }
        if !matched {
            return None;
        }
    }
    if has_non_short && has_short_date {
        return None;
    }
    let rendered_width = if has_short_date {
        short_width
    } else {
        normal_width
    };
    Some(DatetimeFmtInfo {
        contains_dot,
        rendered_width,
    })
}

/// Black-box StataNow/SE 19.5: when `margins` displays its coefficient table (`output_enabled`),
/// a `%t*` datetime format containing `.` whose rendered display width is `<= max_reject_width`
/// (`9` for `cformat()`, `8` for `sformat()`, `5` for `pformat()`) fails with `r(198)` before
/// writing `saving()`.
fn is_margins_short_dot_datetime_fmt(raw: &str, max_reject_width: usize) -> bool {
    let mut s = raw.trim();
    if let Some(inner) = s
        .strip_prefix("`\"")
        .and_then(|t| t.strip_suffix("\"'"))
        .or_else(|| s.strip_prefix('"').and_then(|t| t.strip_suffix('"')))
    {
        s = inner.trim();
    }
    let Some(rest) = s.strip_prefix('%') else {
        return false;
    };
    let rest = rest.strip_prefix('-').unwrap_or(rest);
    parse_stata_datetime_fmt(rest)
        .is_some_and(|info| info.contains_dot && info.rendered_width <= max_reject_width)
}

/// Validate a Stata numeric display format (`%[-]?[0]?w(.|,)d(f|fc|g|gc|e)`, `%[-]?21x`,
/// `%[-]?[0]*{8,16}{H,L}`, `%[-]?d`, `%[-]?t{c,C,d,w,m,q,h,y,g}[codes]`), matching StataNow/SE 19.5.
/// Unquotes matching outer `"..."` or `` `"..."' `` before validating. Rejects string formats
/// (`%9s`), tilde alignment (`%~9.3f`), omitted decimals (`%9f`, `%9g`, `%9e`), `d >= w`
/// (`%2.2f`, `%4.4f`, `%8.8e`, `%8.20f`), width outside `1..=2045`, and `%ec`.
pub(crate) fn is_valid_numeric_stata_fmt(raw: &str) -> bool {
    let mut s = raw.trim();
    if let Some(inner) = s
        .strip_prefix("`\"")
        .and_then(|t| t.strip_suffix("\"'"))
        .or_else(|| s.strip_prefix('"').and_then(|t| t.strip_suffix('"')))
    {
        s = inner.trim();
    }
    let Some(rest) = s.strip_prefix('%') else {
        return false;
    };
    let rest = rest.strip_prefix('-').unwrap_or(rest);
    if rest == "d" {
        return true;
    }
    // Check `%t*` BEFORE `strip_suffix('x')` so escaped literals like `%td!x!x` and `%td!!!x`
    // are parsed as datetime formats rather than rejected by the `%21x` check.
    if rest.starts_with('t') {
        return parse_stata_datetime_fmt(rest).is_some();
    }
    // IEEE binary hex formats `%[-][0]*8H`, `%[-][0]*16H`, `%[-][0]*8L`, `%[-][0]*16L`
    // accept leading zeros up to 4 total width digits (`%0008H`, `%0016L` valid; `%00008H` invalid).
    if let Some(hl_digits) = rest.strip_suffix('H').or_else(|| rest.strip_suffix('L')) {
        return !hl_digits.is_empty()
            && hl_digits.len() <= 4
            && hl_digits.bytes().all(|b| b.is_ascii_digit())
            && matches!(hl_digits.parse::<usize>(), Ok(8 | 16));
    }
    if let Some(x_digits) = rest.strip_suffix('x') {
        return !x_digits.is_empty()
            && x_digits.len() <= 4
            && x_digits.bytes().all(|b| b.is_ascii_digit())
            && x_digits.parse::<usize>() == Ok(21);
    }
    let bytes = rest.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    // Black-box Stata 19.5: both width and decimal digit runs are capped at 4 ASCII digits
    // (including leading zeros: `%0009.3f` and `%9.0000f` are valid, `%00009.3f` and `%9.00003f` are r(7)).
    if i == 0 || i > 4 {
        return false;
    }
    let Ok(w) = rest[..i].parse::<usize>() else {
        return false;
    };
    if w == 0 || w > 2045 {
        return false;
    }
    if i >= bytes.len() || (bytes[i] != b'.' && bytes[i] != b',') {
        return false;
    }
    i += 1;
    let d_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let d_len = i - d_start;
    if d_len == 0 || d_len > 4 {
        return false;
    }
    let Ok(d) = rest[d_start..i].parse::<usize>() else {
        return false;
    };
    if d >= w {
        return false;
    }
    matches!(&rest[i..], "f" | "fc" | "g" | "gc" | "e")
}

/// Scan raw `margins` options text and return one boolean per `option(...)` (or an abbreviation
/// of at least `min_len` characters, in caller order) indicating whether its raw
/// inside-parentheses text was non-empty whitespace (e.g. `predict( )` -> `true`, vs truly empty
/// `predict()` -> `false`), before `parse_options` trims option arguments.
fn scan_whitespace_flags(raw: &str, option: &str, min_len: usize) -> Vec<bool> {
    let bytes = raw.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut flags = Vec::new();
    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let name_start = i;
        while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' {
            i += 1;
        }
        let name = &raw[name_start..i];
        let is_option = name.len() >= min_len && option.starts_with(name);
        let mut j = i;
        while j < n && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < n && bytes[j] == b'(' {
            i = j;
            let arg_start = i + 1;
            let mut depth = 1usize;
            i += 1;
            let mut in_dq = false;
            while i < n && depth > 0 {
                let b = bytes[i];
                if b == b'"' {
                    in_dq = !in_dq;
                } else if !in_dq {
                    if b == b'(' {
                        depth += 1;
                    } else if b == b')' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
                i += 1;
            }
            let inner = &raw[arg_start..i.min(n)];
            if i < n && bytes[i] == b')' {
                i += 1;
            }
            if is_option {
                flags.push(!inner.is_empty() && inner.trim().is_empty());
            }
        } else if is_option {
            flags.push(false);
        }
    }
    flags
}

fn parse_margins_options(raw: &str) -> Result<MarginsOptions, SessionError> {
    let mut o = MarginsOptions::default();
    let mut seen_opts: HashSet<&'static str> = HashSet::new();
    let mut seen_nonempty_vce = false;
    let pred_ws_flags = scan_whitespace_flags(raw, "predict", 2);
    let mut pred_opt_cursor = 0usize;
    let check_flag = |opt: &crate::commands::ParsedOption,
                      seen: &mut std::collections::HashSet<&'static str>,
                      key: &'static str|
     -> Result<(), SessionError> {
        if opt.arg.is_some() {
            return Err(SessionError::runtime(
                198,
                format!("option {} takes no argument", opt.raw_name),
            ));
        }
        if !seen.insert(key) {
            return Err(SessionError::runtime(
                198,
                format!("option {} specified more than once", opt.raw_name),
            ));
        }
        Ok(())
    };
    for opt in parse_options(raw)? {
        // Black-box Stata 19.5: `margins` option names are case-sensitive (`SAVING(...)` is
        // r(198)), reject unexpected arguments on flag options (`atmeans(bad)` is r(198)), and
        // reject duplicate non-repeatable options (`nose nose` is r(198)).
        let raw_n = opt.raw_name.as_str();
        let arg = opt.arg.as_deref().unwrap_or_default().trim().to_string();
        if crate::estimation::result::is_level_option(raw_n) {
            // Black-box StataNow/SE 19.5: repeated `level()` is accepted when the subsequent level
            // equals the default `95` (`level(90) level(95)` / `level(95) level(95)` -> rc 0), and
            // rejected with `r(198)` when a subsequent repeated level differs from 95 (`level(95)
            // level(90)` / `level(90) level(90)` -> r(198)).
            let lv = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
            if o.level.is_some() && (lv - DEFAULT_LEVEL_FALLBACK).abs() > 1e-9 {
                return Err(SessionError::runtime(
                    198,
                    "option level() specified more than once",
                ));
            }
            o.level = Some(lv);
            continue;
        }
        // Black-box Stata 19.5: `estimtolerance(#)` abbreviates to `estimtol` (`estimto` is
        // r(198)) and takes a nonnegative number (`-1`, `abc` and an empty argument are r(198)).
        if raw_n.len() >= 8 && "estimtolerance".starts_with(raw_n) {
            if !seen_opts.insert("estimtolerance") {
                return Err(SessionError::runtime(
                    198,
                    "option estimtolerance() specified more than once",
                ));
            }
            let tol = opt
                .arg
                .as_deref()
                .map(str::trim)
                .and_then(|a| a.parse::<f64>().ok())
                .filter(|t| t.is_finite() && *t >= 0.0)
                .ok_or_else(|| {
                    SessionError::runtime(198, "option estimtolerance() incorrectly specified")
                })?;
            o.estimtolerance = Some(tol);
            continue;
        }
        let deriv = match raw_n {
            "dydx" => Some(DerivKind::Dydx),
            "eyex" => Some(DerivKind::Eyex),
            "eydx" => Some(DerivKind::Eydx),
            "dyex" => Some(DerivKind::Dyex),
            _ => None,
        };
        if let Some(kind) = deriv {
            if o.deriv.is_some() {
                return Err(SessionError::runtime(
                    198,
                    "only one of dydx(), eyex(), eydx(), dyex() is allowed",
                ));
            }
            if arg.is_empty() {
                return Err(SessionError::syntax(format!(
                    "{raw_n}() requires a varlist"
                )));
            }
            o.deriv = Some((kind, arg));
            continue;
        }
        match raw_n {
            "at" => {
                if opt.arg.is_none() {
                    return Err(SessionError::runtime(
                        198,
                        "option at() requires an argument",
                    ));
                }
                o.at.push(arg);
            }
            // `by()` is the older name of `over()`; naming both is r(198).
            "over" | "by" => {
                if opt.arg.is_none() {
                    return Err(SessionError::runtime(
                        198,
                        "option over() requires an argument",
                    ));
                }
                if !seen_opts.insert("over") {
                    return Err(SessionError::runtime(
                        198,
                        "option over() specified more than once",
                    ));
                }
                o.over.clear();
                o.over_atoms.clear();
                // `settle_over` looks up `g*` and `a-b`.
                for (tok, _) in expand_marginlist(&arg, &|name| Ok(vec![name.to_string()]))? {
                    let tok = tok.as_str();
                    if split_interaction(tok)?.0.len() > 1 {
                        let message = format!("over(): interaction {tok} not allowed");
                        return Err(SessionError::runtime(198, message));
                    }
                    if token_has_ts_operator(tok) {
                        return Err(SessionError::runtime(
                            101,
                            "time-series operators not allowed",
                        ));
                    }
                    let (pref, var) = tok.split_once('.').unwrap_or(("", tok));
                    // Black-box Stata 19.5: `over(c.g)` lists margins, but cannot be contrasted.
                    let continuous = ["c", "co", "oc", "o"];
                    let is_continuous = continuous.iter().any(|c| pref.eq_ignore_ascii_case(c));
                    if is_continuous && var.contains('.') {
                        let message = format!("over(): invalid term {tok}");
                        return Err(SessionError::runtime(198, message));
                    }
                    let atom = if is_continuous {
                        MlAtomSpec {
                            has_bn: true,
                            ..parse_marginlist_atom(var, tok)?
                        }
                    } else {
                        parse_marginlist_atom(tok, tok)?
                    };
                    // Black-box Stata 19.5: `over(rb( #2 ).g)` is refused, and `over(rb( 2).g)`
                    // compares with another level than 2. The marginlist allows both.
                    if atom.contrast.is_some() && tok.contains(char::is_whitespace) {
                        let message = format!("over(): blanks in {tok} not allowed");
                        return Err(SessionError::runtime(111, message));
                    }
                    if !o.over.contains(&atom.raw_var) {
                        o.over.push(atom.raw_var.clone());
                    }
                    o.over_atoms.push(atom);
                }
            }
            "post" => {
                check_flag(&opt, &mut seen_opts, "post")?;
                o.post = true;
            }
            "nose" => {
                check_flag(&opt, &mut seen_opts, "nose")?;
                o.nose = true;
            }
            _ if raw_n.len() >= 6 && "atmeans".starts_with(raw_n) => {
                check_flag(&opt, &mut seen_opts, "atmeans")?;
                o.atmeans = true;
            }
            _ if raw_n.len() >= 5 && "asbalanced".starts_with(raw_n) => {
                check_flag(&opt, &mut seen_opts, "asbalanced")?;
                o.asbalanced = true;
            }
            _ if raw_n.len() >= 5 && "asobserved".starts_with(raw_n) => {
                check_flag(&opt, &mut seen_opts, "asobserved")?;
            }
            _ if raw_n.len() >= 3 && "noesample".starts_with(raw_n) => {
                check_flag(&opt, &mut seen_opts, "noesample")?;
                o.noesample = true;
            }
            "noestimcheck" => {
                check_flag(&opt, &mut seen_opts, "noestimcheck")?;
                o.noestimcheck = true;
            }
            "noweights" => {
                check_flag(&opt, &mut seen_opts, "noweights")?;
                o.noweights = true;
            }
            _ if raw_n.len() >= 7 && "noatlegend".starts_with(raw_n) => {
                check_flag(&opt, &mut seen_opts, "noatlegend")?;
            }
            _ if raw_n.len() >= 5 && "coeflegend".starts_with(raw_n) => {
                check_flag(&opt, &mut seen_opts, "coeflegend")?;
                o.coeflegend = true;
            }
            "force" => check_flag(&opt, &mut seen_opts, "force")?,
            "nochainrule" => {
                // Black-box Stata 19.5: `nochainrule` may be repeated, but conflicts with `chainrule`.
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option nochainrule takes no argument",
                    ));
                }
                if seen_opts.contains("chainrule") {
                    return Err(SessionError::runtime(
                        198,
                        "options chainrule and nochainrule may not be combined",
                    ));
                }
                seen_opts.insert("nochainrule");
                o.nochainrule = true;
            }
            "chainrule" => {
                check_flag(&opt, &mut seen_opts, "chainrule")?;
                if seen_opts.contains("nochainrule") {
                    return Err(SessionError::runtime(
                        198,
                        "options chainrule and nochainrule may not be combined",
                    ));
                }
            }
            _ if opt.arg.is_none()
                && (abbreviates(raw_n, "noemptycells", 7)
                    || abbreviates(raw_n, "emptycells", 5)) =>
            {
                check_emptycells(raw_n.starts_with('n'), &mut seen_opts)?;
            }
            "vsquish" => check_flag(&opt, &mut seen_opts, "vsquish")?,
            _ if raw_n.len() >= 4 && "continuous".starts_with(raw_n) => {
                check_flag(&opt, &mut seen_opts, "continuous")?;
                o.continuous = true;
            }
            "nopvalues" => check_flag(&opt, &mut seen_opts, "nopvalues")?,
            "noci" => check_flag(&opt, &mut seen_opts, "noci")?,
            "nolstretch" => check_flag(&opt, &mut seen_opts, "nolstretch")?,
            "nofvlabel" => {
                // Black-box Stata 19.5: `nofvlabel` may be repeated (`nofvlabel nofvlabel` -> rc 0).
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option nofvlabel takes no argument",
                    ));
                }
                seen_opts.insert("nofvlabel");
            }
            "cformat" | "pformat" | "sformat" => {
                let key: &'static str = match raw_n {
                    "cformat" => "cformat",
                    "pformat" => "pformat",
                    _ => "sformat",
                };
                if !seen_opts.insert(key) {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {raw_n}() specified more than once"),
                    ));
                }
                if opt.arg.is_none() || arg.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {raw_n}() requires a format"),
                    ));
                }
                if !is_valid_numeric_stata_fmt(&arg) {
                    return Err(SessionError::runtime(
                        7,
                        format!("invalid %fmt in {raw_n}({arg})"),
                    ));
                }
                if key == "cformat" {
                    o.cformat = Some(arg);
                } else if key == "pformat" {
                    o.pformat = Some(arg);
                } else if key == "sformat" {
                    o.sformat = Some(arg);
                }
            }
            "df" => {
                if !seen_opts.insert("df") {
                    return Err(SessionError::runtime(
                        198,
                        "option df() specified more than once",
                    ));
                }
                let raw_df = opt.arg.as_deref().map(str::trim).unwrap_or("");
                if raw_df.is_empty() {
                    return Err(SessionError::runtime(198, "option df() invalid"));
                }
                if raw_df == "."
                    || (raw_df.starts_with('.')
                        && raw_df.len() == 2
                        && raw_df.as_bytes()[1].is_ascii_lowercase())
                {
                    o.df = DfOption::ForceNormal;
                    continue;
                }
                if raw_df.split_whitespace().count() > 1
                    || raw_df.contains('/')
                    || raw_df.contains(',')
                {
                    let pieces: Vec<&str> = raw_df
                        .split(|c: char| c.is_ascii_whitespace() || c == '/' || c == ',')
                        .filter(|p| !p.is_empty())
                        .collect();
                    if pieces.len() >= 2
                        && pieces
                            .iter()
                            .all(|p| p.parse::<f64>().is_ok_and(f64::is_finite))
                    {
                        return Err(SessionError::runtime(
                            123,
                            "invalid numlist has too many elements",
                        ));
                    }
                }
                let d: f64 = raw_df
                    .parse()
                    .map_err(|_| SessionError::runtime(121, format!("invalid df({raw_df})")))?;
                if !d.is_finite() || d <= 0.0 {
                    return Err(SessionError::runtime(125, "df() must be positive"));
                }
                o.df = DfOption::Finite(d);
            }
            "fvwrap" => {
                if !seen_opts.insert("fvwrap") {
                    return Err(SessionError::runtime(
                        198,
                        "option fvwrap() specified more than once",
                    ));
                }
                let raw_fw = opt.arg.as_deref().map(str::trim).unwrap_or("");
                let fw: f64 = raw_fw
                    .parse()
                    .map_err(|_| SessionError::runtime(198, "option fvwrap() invalid"))?;
                if !fw.is_finite() || fw < 0.0 || fw.fract() != 0.0 {
                    return Err(SessionError::runtime(198, "option fvwrap() invalid"));
                }
            }
            _ if abbreviates(raw_n, "emptycells", 6) => {
                if !seen_opts.insert("emptycells") {
                    return Err(SessionError::runtime(
                        198,
                        "option emptycells() specified more than once",
                    ));
                }
                let ev = opt.arg.as_deref().map(str::trim).unwrap_or("");
                let known = matches!(ev, "" | "strict") || abbreviates(ev, "reweight", 3);
                if !known {
                    return Err(SessionError::runtime(
                        198,
                        format!("option emptycells({ev}) invalid"),
                    ));
                }
                if !matches!(ev, "" | "strict") {
                    seen_opts.insert("emptycells(reweight)");
                }
            }
            "allbaselevels" | "allbaselevel" | "allbase" => {
                check_flag(&opt, &mut seen_opts, "allbaselevels")?;
            }
            "baselevels" => check_flag(&opt, &mut seen_opts, "baselevels")?,
            "nobaselevels" => check_flag(&opt, &mut seen_opts, "nobaselevels")?,
            "noomitted" => check_flag(&opt, &mut seen_opts, "noomitted")?,
            "omitted" => check_flag(&opt, &mut seen_opts, "omitted")?,
            "grand" => {
                check_flag(&opt, &mut seen_opts, "grand")?;
                o.grand = true;
            }
            "subpop" => {
                if !seen_opts.insert("subpop") {
                    return Err(SessionError::runtime(
                        198,
                        "option subpop() specified more than once",
                    ));
                }
                if opt.arg.is_none() || arg.is_empty() {
                    return Err(SessionError::syntax("subpop() requires an argument"));
                }
                o.subpop = Some(arg);
            }
            "plot" => {
                if !seen_opts.insert("plot") {
                    return Err(SessionError::runtime(
                        198,
                        "option plot specified more than once",
                    ));
                }
                o.plot = Some(arg);
            }
            _ if raw_n.len() >= 3 && "saving".starts_with(raw_n) => {
                if let Some(target) = parse_saving(raw, opt.arg.is_some(), &arg)? {
                    o.saving = target;
                }
            }
            _ if raw_n.len() >= 2 && "predict".starts_with(raw_n) => {
                let is_ws_arg = pred_ws_flags.get(pred_opt_cursor).copied().unwrap_or(false);
                pred_opt_cursor += 1;
                if opt.arg.is_none() {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {raw_n}() requires an argument"),
                    ));
                }
                // Black-box Stata 19.5: nested `predict(...)` option names (`xb`, `pr`, `p`, `mu`,
                // `n`, `ir`, `eta`, `outcome(...)`..`o(...)`) are case-sensitive (`XB`, `Xb`, `PR`,
                // `OUTCOME(2)` all return r(198)).
                let parse_outcome_arg =
                    |s: &str| -> Result<(Option<String>, String), SessionError> {
                        for prefix in [
                            "outcome(", "outcom(", "outco(", "outc(", "out(", "ou(", "o(",
                        ] {
                            if let Some(pos) = s.find(prefix) {
                                // Require a token boundary before `outcome(` / `o(`.
                                if pos > 0
                                    && !s[..pos]
                                        .chars()
                                        .next_back()
                                        .is_some_and(char::is_whitespace)
                                {
                                    continue;
                                }
                                let tail = &s[pos + prefix.len()..];
                                let end = tail.find(')').ok_or_else(|| {
                                    SessionError::syntax("predict(outcome(...)) missing `)`")
                                })?;
                                let val = tail[..end].trim().to_string();
                                let mut rem = String::new();
                                rem.push_str(s[..pos].trim());
                                let after = tail[end + 1..].trim();
                                if !after.is_empty() {
                                    if !rem.is_empty() {
                                        rem.push(' ');
                                    }
                                    rem.push_str(after);
                                }
                                return Ok((Some(val), rem));
                            }
                        }
                        Ok((None, s.trim().to_string()))
                    };
                if arg.is_empty() {
                    o.predict = None;
                    o.predict_specs.push(MarginsPredictSpec {
                        stat: None,
                        outcome: None,
                        is_whitespace_default: is_ws_arg,
                        explicit_pr_with_outcome: false,
                        nooffset: false,
                        raw_arg: String::new(),
                    });
                } else {
                    let (out_val, rem) = parse_outcome_arg(&arg)?;
                    if let Some(ov) = out_val {
                        let mut nooffset = false;
                        let mut kept_words: Vec<&str> = Vec::new();
                        for tok in rem.split_whitespace() {
                            if tok.len() >= 5 && "nooffset".starts_with(tok) {
                                nooffset = true;
                            } else {
                                kept_words.push(tok);
                            }
                        }
                        let norm_rem = kept_words.join(" ");
                        let explicit_pr = matches!(norm_rem.as_str(), "pr" | "p");
                        let st = if norm_rem.is_empty() || explicit_pr {
                            Some("pr".to_string())
                        } else if matches!(norm_rem.as_str(), "xb" | "ue" | "u" | "e") {
                            Some(norm_rem.clone())
                        } else {
                            return Err(SessionError::runtime(
                                198,
                                format!("option {norm_rem} not allowed in predict({arg})"),
                            ));
                        };
                        o.predict = st.clone();
                        o.predict_specs.push(MarginsPredictSpec {
                            stat: st,
                            outcome: Some(ov),
                            is_whitespace_default: false,
                            explicit_pr_with_outcome: explicit_pr,
                            nooffset,
                            raw_arg: arg.clone(),
                        });
                    } else {
                        let mut nooffset = false;
                        let mut kept_words: Vec<&str> = Vec::new();
                        for tok in rem.split_whitespace() {
                            if tok.len() >= 5 && "nooffset".starts_with(tok) {
                                nooffset = true;
                            } else {
                                kept_words.push(tok);
                            }
                        }
                        let norm_rem = kept_words.join(" ");
                        let is_fixedonly_combo = matches!(
                            norm_rem.as_str(),
                            "fixedonly"
                                | "mu fixedonly"
                                | "fixedonly mu"
                                | "pr fixedonly"
                                | "fixedonly pr"
                                | "p fixedonly"
                                | "fixedonly p"
                        );
                        let is_marginal_combo = matches!(
                            norm_rem.as_str(),
                            "marginal"
                                | "mu marginal"
                                | "marginal mu"
                                | "pr marginal"
                                | "marginal pr"
                                | "p marginal"
                                | "marginal p"
                        );
                        let ivprobit_pr_combo: Option<&str> = {
                            let ws: Vec<&str> = norm_rem.split_whitespace().collect();
                            if ws.len() == 2 {
                                let (a, b) = (ws[0], ws[1]);
                                let is_pr_tok = |t: &str| matches!(t, "pr" | "p");
                                let modifier = if is_pr_tok(a) {
                                    Some(b)
                                } else if is_pr_tok(b) {
                                    Some(a)
                                } else {
                                    None
                                };
                                match modifier {
                                    Some("asf") => Some("pr_asf"),
                                    Some("fixedasf") => Some("pr_fixedasf"),
                                    Some(m) if m.len() >= 3 && "structural".starts_with(m) => {
                                        Some("pr_structural")
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        };
                        // Black-box Stata 19.5: the shortest abbreviations that `predict` takes.
                        // `rst` stays as it is: `rstandard` after `regress`, unknown after `mixed`.
                        let known = [
                            ("residuals", 1),
                            ("cooksd", 1),
                            ("leverage", 1),
                            ("hat", 1),
                            ("welsch", 1),
                            ("score", 2),
                            ("rstandard", 4),
                            ("covratio", 3),
                            ("dfits", 3),
                            ("fitted", 3),
                            ("reffects", 3),
                            ("rstudent", 4),
                            ("reses", 4),
                            ("nu0", 2),
                            ("iru0", 3),
                            ("median time", 11),
                            ("mean time", 9),
                        ]
                        .into_iter()
                        .find(|(name, min)| abbreviates(&norm_rem, name, *min));
                        let norm_rem = known.map_or(norm_rem, |(name, _)| {
                            name.trim_end_matches(" time").to_string()
                        });
                        // `equation(inflate)`, also with `xb`.
                        let alone = norm_rem.strip_prefix("xb ");
                        let alone = alone.or(norm_rem.strip_suffix(" xb")).unwrap_or(&norm_rem);
                        let is_equation = alone.split_once('(').is_some_and(|(name, arg)| {
                            !arg.contains(',') && abbreviates(name, "equation", 1)
                        });
                        // Empty brackets name no equation.
                        let is_xb = alone != norm_rem && alone.ends_with("()");
                        let norm_rem = if is_equation && is_xb {
                            "xb".to_string()
                        } else if is_equation {
                            alone.to_string()
                        } else {
                            norm_rem
                        };
                        let sel_biprobit_stat: Option<&str> = match norm_rem.as_str() {
                            "p11" => Some("p11"),
                            "p10" => Some("p10"),
                            "p01" => Some("p01"),
                            "p00" => Some("p00"),
                            "pmarg1" => Some("pmarg1"),
                            "pmarg2" => Some("pmarg2"),
                            "pcond1" => Some("pcond1"),
                            "pcond2" => Some("pcond2"),
                            "xb1" => Some("xb1"),
                            "xb2" => Some("xb2"),
                            s if s.len() >= 2 && "ycond".starts_with(s) => Some("ycond"),
                            s if s.len() >= 2 && "yexpected".starts_with(s) => Some("yexpected"),
                            s if s.len() >= 2 && "psel".starts_with(s) => Some("psel"),
                            s if s == "m" || (s.len() >= 2 && "mills".starts_with(s)) => {
                                Some("mills")
                            }
                            s if s.len() >= 2 && "nshazard".starts_with(s) => Some("mills"),
                            s if s.len() >= 3 && "xbsel".starts_with(s) => Some("xbsel"),
                            s if s.len() >= 2 && "pmargin".starts_with(s) => Some("pmarg"),
                            s if s.len() >= 2 && "pcond".starts_with(s) => Some("pcond"),
                            _ => None,
                        };
                        if (nooffset && norm_rem.is_empty())
                            || matches!(
                                norm_rem.as_str(),
                                "xb" | "eta"
                                    | "pr"
                                    | "p"
                                    | "mu"
                                    | "n"
                                    | "ir"
                                    | "pu0"
                                    | "nu0"
                                    | "iru0"
                                    | "pmarg"
                                    | "cm"
                                    | "sigma"
                                    | "rate"
                                    | "fitted"
                                    | "stdp"
                                    | "reffects"
                                    | "reses"
                                    | "residuals"
                                    | "rst"
                                    | "rstandard"
                                    | "rstudent"
                                    | "stdf"
                                    | "stdr"
                                    | "cooksd"
                                    | "leverage"
                                    | "hat"
                                    | "welsch"
                                    | "covratio"
                                    | "dfits"
                                    | "score"
                                    | "hr"
                                    | "nohr"
                                    | "basesurv"
                                    | "basehc"
                                    | "basechazard"
                                    | "mgale"
                                    | "csnell"
                                    | "deviance"
                                    | "scores"
                                    | "esr"
                                    | "median"
                                    | "mean"
                                    | "ptrt"
                                    | "xbtrt"
                                    | "yctrt"
                                    | "ycntrt"
                                    | "cte"
                                    | "ue"
                                    | "u"
                                    | "e"
                            )
                            || is_fixedonly_combo
                            || is_marginal_combo
                            || ivprobit_pr_combo.is_some()
                            || sel_biprobit_stat.is_some()
                            || is_tobit_predict_expr(&norm_rem)
                            || is_equation
                        {
                            let canon = if norm_rem.is_empty() {
                                None
                            } else if is_fixedonly_combo {
                                Some("fixedonly".to_string())
                            } else if is_marginal_combo {
                                Some("mu".to_string())
                            } else if let Some(ivp) = ivprobit_pr_combo {
                                Some(ivp.to_string())
                            } else if let Some(sb) = sel_biprobit_stat {
                                Some(sb.to_string())
                            } else {
                                Some(norm_rem)
                            };
                            o.predict = canon.clone();
                            o.predict_specs.push(MarginsPredictSpec {
                                stat: canon,
                                outcome: None,
                                is_whitespace_default: false,
                                explicit_pr_with_outcome: false,
                                nooffset,
                                raw_arg: arg.clone(),
                            });
                        } else {
                            return Err(SessionError::runtime(
                                198,
                                format!("option {arg} not allowed in predict()"),
                            ));
                        }
                    }
                }
            }
            "vce" => {
                if opt.arg.is_none() {
                    return Err(SessionError::runtime(
                        198,
                        "option vce() requires an argument",
                    ));
                }
                if !seen_opts.insert("vce") {
                    return Err(SessionError::runtime(
                        198,
                        "option vce() specified more than once",
                    ));
                }
                // Black-box Stata 19.5: `vce()` argument is case-sensitive (`vce(DELTA)` is r(198));
                // empty `vce()` does NOT conflict with `nose` (`vce() nose` -> rc 0).
                if arg.is_empty() {
                    o.unconditional = false;
                } else if arg == "delta" {
                    o.unconditional = false;
                    seen_nonempty_vce = true;
                } else if arg.len() >= 6 && "unconditional".starts_with(&arg) {
                    o.unconditional = true;
                    seen_nonempty_vce = true;
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("vce({arg}) not allowed"),
                    ));
                }
            }
            // Black-box Stata 19.5: `pwcompare` and `pwcompare(...)` are two options that may be
            // combined, each given once; so are `contrast` and `contrast(...)`. The empty
            // `pwcompare()` and `contrast()` compare nothing.
            _ if raw_n.len() >= 6 && "pwcompare".starts_with(raw_n) => {
                let form = ["pwcompare", "pwcompare()"][usize::from(opt.arg.is_some())];
                if !seen_opts.insert(form) {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {form} specified more than once"),
                    ));
                }
                if arg.is_empty() && (opt.arg.is_some() || o.pwcompare) {
                    continue;
                }
                let mut switches = Switches::new(
                    "pwcompare",
                    &[
                        ("effects", 3),
                        ("cieffects", 2),
                        ("pveffects", 2),
                        ("cimargins", 3),
                        ("groups", 5),
                        ("sort", 4),
                    ],
                );
                for word in arg.split_whitespace() {
                    switches.read(word)?;
                }
                o.pwcompare_margins = ["groups", "cimargins"].map(|name| switches.has(name, true));
                o.pwcompare_effects = switches.effects();
                o.pwcompare_sort = switches.has("sort", true);
                o.pwcompare = true;
            }
            _ if raw_n.len() >= 5 && "mcompare".starts_with(raw_n) => {
                if !seen_opts.insert("mcompare") {
                    return Err(SessionError::runtime(
                        198,
                        "option mcompare() specified more than once",
                    ));
                }
                if opt.arg.is_none() {
                    return Err(SessionError::runtime(
                        198,
                        "option mcompare() requires an argument",
                    ));
                }
                let (method, adjustall) = parse_mcompare_spec(&arg)?;
                o.mcompare = Some(method);
                o.mcompare_adjustall = adjustall;
            }
            _ if raw_n.len() >= 5 && "contrast".starts_with(raw_n) => {
                let form = ["contrast", "contrast()"][usize::from(opt.arg.is_some())];
                if !seen_opts.insert(form) {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {form} specified more than once"),
                    ));
                }
                if arg.is_empty() && (opt.arg.is_some() || o.contrast.is_some()) {
                    continue;
                }
                o.contrast = Some(parse_contrast_subopts(&arg)?);
            }
            _ if raw_n.len() >= 3 && "expression".starts_with(raw_n) => {
                if o.expression.is_some() || opt.arg.is_none() {
                    return Err(SessionError::runtime(
                        198,
                        "option expression() incorrectly specified",
                    ));
                }
                // `syntax` leaves one blank between the words.
                o.expression = Some(arg.split_whitespace().collect::<Vec<_>>().join(" "));
                o.own_predict = true;
            }
            "within" => {
                return Err(SessionError::not_implemented(format!("margins, {raw_n}()")));
            }
            other => {
                return Err(SessionError::runtime(
                    198,
                    format!("option {other} not allowed"),
                ));
            }
        }
    }
    // Black-box Stata 19.5: mutually conflicting option combinations fail with r(198) before
    // computing margins or touching any `saving()` file.
    if seen_opts.contains("asbalanced") && seen_opts.contains("asobserved") {
        return Err(SessionError::runtime(
            198,
            "options asbalanced and asobserved may not be combined",
        ));
    }
    if (seen_opts.contains("baselevels") || seen_opts.contains("allbaselevels"))
        && seen_opts.contains("nobaselevels")
    {
        return Err(SessionError::runtime(
            198,
            "options baselevels and nobaselevels may not be combined",
        ));
    }
    if seen_opts.contains("noomitted") && seen_opts.contains("omitted") {
        return Err(SessionError::runtime(
            198,
            "options noomitted and omitted may not be combined",
        ));
    }
    if seen_opts.contains("noci") && seen_opts.contains("nopvalues") {
        return Err(SessionError::runtime(
            198,
            "options noci and nopvalues may not be combined",
        ));
    }
    if seen_opts.contains("coeflegend") && !o.post {
        return Err(SessionError::runtime(
            198,
            "option coeflegend not allowed without post option",
        ));
    }
    if seen_opts.contains("nose") && seen_nonempty_vce {
        return Err(SessionError::runtime(
            198,
            "options nose and vce() may not be combined",
        ));
    }
    if o.pwcompare && o.contrast.is_some() {
        return Err(SessionError::runtime(
            198,
            "options contrast and pwcompare may not be combined",
        ));
    }
    if o.pwcompare_margins[0] && o.mcompare_adjustall {
        return Err(SessionError::runtime(
            198,
            "pwcompare(groups) may not be combined with mcompare(adjustall)",
        ));
    }
    if let Some(text) = &o.expression {
        o.is_expression = true;
        if !o.predict_specs.is_empty() {
            return Err(SessionError::runtime(
                198,
                "options expression() and predict() may not be combined",
            ));
        }
        if let Some(spec) = expression::only_prediction(text) {
            o.predict_specs.push(spec?);
            o.expression = None;
        }
    }
    o.given = seen_opts;
    Ok(o)
}

/// Factor level assignments `(varname, level)` for a marginlist cell or `over()` group.
type LevelFixList = Vec<(String, i64)>;

/// One cell in a marginlist group: `(fixed factor levels, optional formatted stripe)`.
type MlGroupEntry = (LevelFixList, Option<String>);

/// One parsed marginlist term (single factor `g1` or interaction `g1#g2`).
#[derive(Debug)]
struct MlTerm {
    /// Factor variable names in term order.
    vars: Vec<String>,
    /// Expanded Cartesian level combinations: `(fixed factor levels, formatted stripe)`.
    combos: Vec<(LevelFixList, String)>,
}

/// Format a `DydxTerm::Continuous` internal key for Stata column/equation stripes: single-level
/// TS indicators stored internally as `"<lvl>.<tsvar>"` (e.g. `"1.L.f"`) format as `"1L.f"`,
/// while plain covariates (`"x"`, `"L.x"`) and non-TS single indicators (`"1.g"`) pass through.
fn format_dydx_continuous_stripe(key: &str) -> String {
    if let Some((lvl, rest)) = key.split_once('.')
        && !lvl.is_empty()
        && lvl.bytes().all(|b| b.is_ascii_digit())
    {
        return format_factor_stripe_part(lvl, rest);
    }
    key.to_string()
}

/// Format a factor level token for plain (`g` -> `1.g`, `0bn.g`, `r1vs0.g`) or time-series
/// (`L.f` -> `1L.f`, `0bnL.f`, `r1vs0L.f`) factor variables.
fn format_factor_stripe_part(prefix: &str, var: &str) -> String {
    if var.contains('.') {
        format!("{prefix}{var}")
    } else {
        format!("{prefix}.{var}")
    }
}

/// Split a `marginlist` string into tokens on whitespace at parenthesis depth 0 so numlists like
/// `i(1 2).g` or `i(0 2).L.f#h` stay intact.
fn split_marginlist_tokens(text: &str) -> Result<Vec<String>, SessionError> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in text.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid marginlist `{}`", text.trim()),
                    ));
                }
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if depth != 0 {
        return Err(SessionError::runtime(
            198,
            format!("invalid marginlist `{}`", text.trim()),
        ));
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    Ok(tokens)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MlInlineBase {
    Val(i64),
    /// `ib(#2)`: a place in the order of the levels.
    Nth(i64),
    First,
    Last,
    Freq,
}

#[derive(Clone, Debug)]
struct MlAtomSpec {
    raw_var: String,
    /// `None` = all levels of the factor; `Some(levels)` = explicitly requested levels (sorted,
    /// deduplicated, non-negative integers).
    explicit_levels: Option<Vec<i64>>,
    /// Contrast operator on this atom.
    contrast: Option<ContrastOp>,
    /// Inline base modifier (`ib#.`, `b#.`, `ib(first).`, `ib(last).`, `ib(freq).`) honored when
    /// `margins, contrast` contrasts this marginlist factor.
    inline_base: Option<MlInlineBase>,
    /// True when the atom carried a `bn` ("no-base") modifier (`ibn.g`, `i(1 2)bn.g`, `1bn.g`),
    /// which Stata 19.5 rejects with `r(198)` whenever `, contrast` or `r.` is active.
    has_bn: bool,
}

enum MlFvPrefix {
    All {
        inline_base: Option<MlInlineBase>,
        has_bn: bool,
    },
    /// `r.g`, or `r(3 5).g` with its levels.
    Contrast(ContrastOp, Option<Vec<i64>>),
    Levels {
        levels: Vec<i64>,
        /// The level of `2b.g`, which is a base too.
        inline_base: Option<MlInlineBase>,
        has_bn: bool,
    },
    InvalidSyntax,
    Unknown,
}

/// Returns `true` if `tok` contains any time-series operator (pure `L.f`, dotted `L.i.f` /
/// `i.L.f` / `r.L.f` / `rb1.L.f`, or undotted `Li.f` / `iL.f` / `1L.f` / `rb1L.f`).
fn token_has_ts_operator(tok: &str) -> bool {
    if !tok.contains('.') {
        return false;
    }
    if crate::dataset::ts_ops::parse_ts_varname(tok).is_some_and(|ts| !ts.chain.is_identity()) {
        return true;
    }
    let parts: Vec<&str> = tok.split('.').collect();
    for seg in &parts[..parts.len().saturating_sub(1)] {
        if crate::dataset::ts_ops::parse_ts_varname(&format!("{seg}.__x"))
            .is_some_and(|ts| !ts.chain.is_identity())
        {
            return true;
        }
        let mut depth = 0i32;
        for (idx, ch) in seg.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ if depth == 0 && idx > 0 => {
                    let left = &seg[..idx];
                    let right = &seg[idx..];
                    if !ch.is_ascii_digit()
                        && crate::dataset::ts_ops::parse_ts_varname(&format!("{left}.__x"))
                            .is_some_and(|ts| !ts.chain.is_identity())
                        && (right.eq_ignore_ascii_case("c")
                            || matches!(
                                parse_ml_fv_prefix(right),
                                Ok(MlFvPrefix::All { .. }
                                    | MlFvPrefix::Contrast(..)
                                    | MlFvPrefix::Levels { .. })
                            ))
                    {
                        return true;
                    }
                    if crate::dataset::ts_ops::parse_ts_varname(&format!("{right}.__x"))
                        .is_some_and(|ts| !ts.chain.is_identity())
                        && (left.eq_ignore_ascii_case("c")
                            || matches!(
                                parse_ml_fv_prefix(left),
                                Ok(MlFvPrefix::All { .. }
                                    | MlFvPrefix::Contrast(..)
                                    | MlFvPrefix::Levels { .. })
                            ))
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Reject difference/seasonal TS operators (`D.`, `S.`) combined with factor operators (`r(198)`).
fn reject_ts_diff_with_factor(ts_str: &str) -> Result<(), SessionError> {
    if let Some(ts) = crate::dataset::ts_ops::parse_ts_varname(ts_str)
        && (ts.chain.diff > 0 || !ts.chain.seasonal.is_empty())
    {
        return Err(SessionError::runtime(
            198,
            "factor variables and D./S. operators may not be combined",
        ));
    }
    Ok(())
}

/// Split a `dydx()` token combining TS operators with `i.`/`c.` — dotted (`L.i.f`, `L2.i.f`,
/// `L.D.i.f`, `L.c.x`) or undotted (`Li.f`, `L1i.f`, `iL.f`, `Lc.x`, `cL.x`, `l2c.x`) —
/// into `(ts_prefix, fv_kind, var_rest)`.
fn split_ts_before_fv_dydx(token: &str) -> Option<(String, char, String)> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() >= 3 {
        for split_at in 1..(parts.len() - 1) {
            let ts_pref = parts[..split_at].join(".");
            if crate::dataset::ts_ops::parse_ts_varname(&format!("{ts_pref}.__x"))
                .is_some_and(|ts| !ts.chain.is_identity())
            {
                let mid = parts[split_at].to_ascii_lowercase();
                let rest = parts[(split_at + 1)..].join(".");
                if mid == "i" {
                    return Some((ts_pref, 'i', rest));
                }
                if mid == "c" {
                    return Some((ts_pref, 'c', rest));
                }
            }
        }
    }
    // Undotted combined prefix before the first `.`: `Li.f`, `L1i.f`, `Lc.x`, `l2c.x`, `iL.f`, `cL.x`.
    let (p1, rest) = token.split_once('.')?;
    if p1.len() >= 2 && !rest.is_empty() {
        let last = p1.as_bytes()[p1.len() - 1].to_ascii_lowercase() as char;
        if matches!(last, 'i' | 'c') {
            let ts_pref = &p1[..p1.len() - 1];
            if crate::dataset::ts_ops::parse_ts_varname(&format!("{ts_pref}.__x"))
                .is_some_and(|ts| !ts.chain.is_identity())
            {
                return Some((ts_pref.to_string(), last, rest.to_string()));
            }
        }
        let first = p1.as_bytes()[0].to_ascii_lowercase() as char;
        if matches!(first, 'i' | 'c') {
            let ts_pref = &p1[1..];
            if crate::dataset::ts_ops::parse_ts_varname(&format!("{ts_pref}.__x"))
                .is_some_and(|ts| !ts.chain.is_identity())
            {
                return Some((ts_pref.to_string(), first, rest.to_string()));
            }
        }
    }
    None
}

fn parse_nonneg_int_levels(spec: &str) -> Result<Vec<i64>, SessionError> {
    let nums = crate::runtime::control_flow::expand_numlist(spec)?;
    if nums.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("invalid factor level list `({spec})`"),
        ));
    }
    let mut lvls = Vec::with_capacity(nums.len());
    for v in nums {
        if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > i64::MAX as f64 {
            return Err(SessionError::runtime(
                198,
                "factor variables may not contain negative or noninteger values",
            ));
        }
        let l = v as i64;
        if !lvls.contains(&l) {
            lvls.push(l);
        }
    }
    lvls.sort_unstable();
    Ok(lvls)
}

fn parse_ml_fv_prefix(prefix: &str) -> Result<MlFvPrefix, SessionError> {
    let p = prefix.trim();
    if p.is_empty() {
        return Ok(MlFvPrefix::InvalidSyntax);
    }
    let pl = p.to_ascii_lowercase();
    if pl.starts_with('-') || pl.starts_with('(') || pl == "c" || pl == "co" || pl == "oc" {
        return Ok(MlFvPrefix::InvalidSyntax);
    }
    // Black-box Stata 19.5: `r(3 5).g` is `r.g#i(3 5).g`, and so are `ar(3 5).g` and `a(3 5).g`,
    // while `g(3 5).g` still compares with the mean of all levels.
    if let Some((op, levels)) = read_contrast_op(p)? {
        return Ok(MlFvPrefix::Contrast(op, levels));
    }
    // Single level: `1`, `0`, `1bn`, `1b`, `1o`, `i1`, `i0`, `i1bn`, `i1b`; `1n` is `r(198)`.
    let level_body = pl.strip_prefix('i').unwrap_or(&pl);
    let level_has_bn = level_body.ends_with("bn");
    let level_digits = level_body
        .strip_suffix("bn")
        .or_else(|| level_body.strip_suffix(['b', 'o']))
        .unwrap_or(level_body);
    if !level_digits.is_empty() && level_digits.bytes().all(|b| b.is_ascii_digit()) {
        let lvl = level_digits
            .parse::<i64>()
            .map_err(|_| SessionError::runtime(198, format!("invalid factor level `{prefix}`")))?;
        return Ok(MlFvPrefix::Levels {
            levels: vec![lvl],
            inline_base: level_body.ends_with('b').then_some(MlInlineBase::Val(lvl)),
            has_bn: level_has_bn,
        });
    }
    // Multi-level numlist: `i(1 2)`, `i(0/2)`, `i(1 2)bn`, `i(1 2)o` (black-box Stata 19.5: trailing
    // `bn` and `o` are valid on `i(...)`, whereas bare `b` or `n` is `r(198)`).
    if let Some(rest) = pl.strip_prefix("i(")
        && let Some((inner, end)) = rest.rsplit_once(')')
    {
        match end {
            "" | "bn" | "o" | "bno" | "obn" => {
                return Ok(MlFvPrefix::Levels {
                    levels: parse_nonneg_int_levels(inner)?,
                    inline_base: None,
                    has_bn: end.contains("bn"),
                });
            }
            "b" | "n" => return Ok(MlFvPrefix::InvalidSyntax),
            _ => {}
        }
    }
    // Standard full-factor prefixes: `i`, `ib`, `ibn`, `ib#`, `ib(first|last|freq)`, `b#`.
    if pl == "i" {
        return Ok(MlFvPrefix::All {
            inline_base: None,
            has_bn: false,
        });
    }
    if let Some(rest) = pl.strip_prefix('i').unwrap_or(&pl).strip_prefix('b') {
        let inline_base = match rest {
            "n" => None,
            _ => read_inline_base(&p[p.len() - rest.len()..])?,
        };
        return Ok(MlFvPrefix::All {
            inline_base,
            has_bn: inline_base.is_none(),
        });
    }
    if matches!(pl.as_str(), "e" | "w" | "n" | "m") {
        return Ok(MlFvPrefix::InvalidSyntax);
    }
    Ok(MlFvPrefix::Unknown)
}

fn parse_marginlist_atom(raw: &str, full_token: &str) -> Result<MlAtomSpec, SessionError> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("invalid marginlist term `{full_token}`"),
        ));
    }
    if !raw.contains('.') {
        return Ok(MlAtomSpec {
            raw_var: raw.to_string(),
            explicit_levels: None,
            contrast: None,
            inline_base: None,
            has_bn: false,
        });
    }
    // Pure time-series factor (`L.f`, `L1.f`, `l.f`, `L2.f`, `F.h`, `D.f`, `L.D.f`).
    if crate::dataset::ts_ops::parse_ts_varname(raw).is_some_and(|ts| !ts.chain.is_identity()) {
        return Ok(MlAtomSpec {
            raw_var: raw.to_string(),
            explicit_levels: None,
            contrast: None,
            inline_base: None,
            has_bn: false,
        });
    }
    let Some((p1, rest)) = raw.split_once('.') else {
        unreachable!();
    };
    let rest = rest.trim();
    if rest.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("invalid marginlist term `{full_token}`"),
        ));
    }
    // TS-before-FV prefix (`L.i.f`, `l.i.f`, `L2.i.f`, `F.i.f`, `L.1.f`, `L.i(1 2)bn.f`,
    // `L.r.f`, `L.rb1.f`): strip the pure TS operator and parse `rest` recursively.
    if rest.contains('.')
        && crate::dataset::ts_ops::parse_ts_varname(&format!("{p1}.__x"))
            .is_some_and(|ts| !ts.chain.is_identity())
    {
        reject_ts_diff_with_factor(&format!("{p1}.__x"))?;
        let mut inner = parse_marginlist_atom(rest, full_token)?;
        inner.raw_var = format!("{p1}.{}", inner.raw_var);
        reject_ts_diff_with_factor(&inner.raw_var)?;
        return Ok(inner);
    }
    // Black-box Stata 19.5: `r.i.g`, `i.r.g`, and `r.L.i.g` are `r.g` and `r.L.g`.
    let parts: Vec<&str> = rest.split('.').collect();
    if let Some(at) = parts[..parts.len() - 1]
        .iter()
        .position(|part| part.eq_ignore_ascii_case("i"))
    {
        let inner = [&parts[..at], &parts[at + 1..]].concat().join(".");
        return parse_marginlist_atom(&format!("{p1}.{inner}"), full_token);
    }
    if p1.eq_ignore_ascii_case("i")
        && rest.contains('.')
        && crate::dataset::ts_ops::parse_ts_varname(rest).is_none_or(|ts| ts.chain.is_identity())
    {
        return parse_marginlist_atom(rest, full_token);
    }
    // `rb1L` is refused as a whole, but `rb1L.f` is the `rb1` of `L.f`.
    let (fv_parsed, refusal) = match parse_ml_fv_prefix(p1) {
        Ok(prefix) => (prefix, None),
        Err(refusal) => (MlFvPrefix::Unknown, Some(refusal)),
    };
    match fv_parsed {
        MlFvPrefix::All {
            inline_base,
            has_bn,
        } => {
            if rest.contains('.') {
                if crate::dataset::ts_ops::parse_ts_varname(rest)
                    .is_some_and(|ts| !ts.chain.is_identity())
                {
                    reject_ts_diff_with_factor(rest)?;
                } else if let Ok(mut inner) = parse_marginlist_atom(rest, full_token)
                    && crate::dataset::ts_ops::parse_ts_varname(&inner.raw_var)
                        .is_some_and(|ts| !ts.chain.is_identity())
                {
                    reject_ts_diff_with_factor(&inner.raw_var)?;
                    inner.has_bn = inner.has_bn || has_bn;
                    if inner.inline_base.is_none() {
                        inner.inline_base = inline_base;
                    }
                    return Ok(inner);
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid marginlist term `{full_token}`"),
                    ));
                }
            }
            return Ok(MlAtomSpec {
                raw_var: rest.to_string(),
                explicit_levels: None,
                contrast: None,
                inline_base,
                has_bn,
            });
        }
        MlFvPrefix::Contrast(b, levels) => {
            if rest.contains('.') {
                if crate::dataset::ts_ops::parse_ts_varname(rest)
                    .is_none_or(|ts| ts.chain.is_identity())
                {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid marginlist term `{full_token}`"),
                    ));
                }
                reject_ts_diff_with_factor(rest)?;
            }
            return Ok(MlAtomSpec {
                raw_var: rest.to_string(),
                explicit_levels: levels,
                contrast: Some(b),
                inline_base: None,
                has_bn: false,
            });
        }
        MlFvPrefix::Levels {
            levels,
            inline_base,
            has_bn,
        } => {
            if rest.contains('.') {
                if crate::dataset::ts_ops::parse_ts_varname(rest)
                    .is_none_or(|ts| ts.chain.is_identity())
                {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid marginlist term `{full_token}`"),
                    ));
                }
                reject_ts_diff_with_factor(rest)?;
            }
            return Ok(MlAtomSpec {
                raw_var: rest.to_string(),
                explicit_levels: Some(levels),
                contrast: None,
                inline_base,
                has_bn,
            });
        }
        MlFvPrefix::InvalidSyntax => {
            return Err(SessionError::runtime(
                198,
                format!("invalid marginlist term `{full_token}`"),
            ));
        }
        MlFvPrefix::Unknown => {}
    }
    // Check inline combined FV + TS prefix (`1L.f`, `1bnL.f`, `iL.f`, `rL.f`, `rb1L2.f`, `i(1 2)L.f`).
    let mut depth = 0i32;
    for (idx, ch) in p1.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ if depth == 0 && idx > 0 => {
                let candidate_ts = format!("{}.{rest}", &p1[idx..]);
                if crate::dataset::ts_ops::parse_ts_varname(&candidate_ts)
                    .is_some_and(|ts| !ts.chain.is_identity())
                {
                    match parse_ml_fv_prefix(&p1[..idx])? {
                        MlFvPrefix::All {
                            inline_base,
                            has_bn,
                        } => {
                            reject_ts_diff_with_factor(&candidate_ts)?;
                            return Ok(MlAtomSpec {
                                raw_var: candidate_ts,
                                explicit_levels: None,
                                contrast: None,
                                inline_base,
                                has_bn,
                            });
                        }
                        MlFvPrefix::Contrast(b, levels) => {
                            reject_ts_diff_with_factor(&candidate_ts)?;
                            return Ok(MlAtomSpec {
                                raw_var: candidate_ts,
                                explicit_levels: levels,
                                contrast: Some(b),
                                inline_base: None,
                                has_bn: false,
                            });
                        }
                        MlFvPrefix::Levels {
                            levels,
                            inline_base,
                            has_bn,
                        } => {
                            reject_ts_diff_with_factor(&candidate_ts)?;
                            return Ok(MlAtomSpec {
                                raw_var: candidate_ts,
                                explicit_levels: Some(levels),
                                contrast: None,
                                inline_base,
                                has_bn,
                            });
                        }
                        MlFvPrefix::InvalidSyntax => {
                            return Err(SessionError::runtime(
                                198,
                                format!("invalid marginlist term `{full_token}`"),
                            ));
                        }
                        MlFvPrefix::Unknown => {}
                    }
                }
            }
            _ => {}
        }
    }
    // Check inline combined TS + FV prefix (`Li.f`, `L1i.f`, `L2i.f`, `Lib2.f`, `Lb2.f`, `Lr.f`).
    let mut depth = 0i32;
    for (idx, ch) in p1.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ if depth == 0 && idx > 0 && !ch.is_ascii_digit() => {
                let ts_pref = &p1[..idx];
                if crate::dataset::ts_ops::parse_ts_varname(&format!("{ts_pref}.__x"))
                    .is_some_and(|ts| !ts.chain.is_identity())
                {
                    let candidate_ts = format!("{ts_pref}.{rest}");
                    match parse_ml_fv_prefix(&p1[idx..])? {
                        MlFvPrefix::All {
                            inline_base,
                            has_bn,
                        } => {
                            reject_ts_diff_with_factor(&candidate_ts)?;
                            return Ok(MlAtomSpec {
                                raw_var: candidate_ts,
                                explicit_levels: None,
                                contrast: None,
                                inline_base,
                                has_bn,
                            });
                        }
                        MlFvPrefix::Contrast(b, levels) => {
                            reject_ts_diff_with_factor(&candidate_ts)?;
                            return Ok(MlAtomSpec {
                                raw_var: candidate_ts,
                                explicit_levels: levels,
                                contrast: Some(b),
                                inline_base: None,
                                has_bn: false,
                            });
                        }
                        MlFvPrefix::Levels {
                            levels,
                            inline_base,
                            has_bn,
                        } => {
                            reject_ts_diff_with_factor(&candidate_ts)?;
                            return Ok(MlAtomSpec {
                                raw_var: candidate_ts,
                                explicit_levels: Some(levels),
                                contrast: None,
                                inline_base,
                                has_bn,
                            });
                        }
                        MlFvPrefix::InvalidSyntax => {
                            return Err(SessionError::runtime(
                                198,
                                format!("invalid marginlist term `{full_token}`"),
                            ));
                        }
                        MlFvPrefix::Unknown => {}
                    }
                }
            }
            _ => {}
        }
    }
    let message = format!("invalid marginlist term `{full_token}`");
    Err(refusal.unwrap_or_else(|| SessionError::runtime(198, message)))
}

/// The base that an atom gives; `Some(None)` is `bn`.
fn base_of_atom(atom: &MlAtomSpec) -> Option<Option<MlInlineBase>> {
    let base = atom.contrast.and_then(|op| op.base).or(atom.inline_base);
    atom.has_bn.then_some(None).or(base.map(Some))
}

/// Merge the atoms of a marginlist token or of `over()`. Black-box Stata 19.5: a factor that is
/// named twice (`1.g#3.g`, `g##h#rb3.g`) counts once, with the levels, the operator, and the base of
/// both. A base stands for its level if the first mention gives it: `ib2.g#5.g` has 2 and 5,
/// `5.g#ib2.g` and `g#ib2.g#5.g` only 5.
fn merge_ml_atoms(list: &[MlAtomSpec]) -> Result<Vec<MlAtomSpec>, SessionError> {
    let mut atoms: Vec<MlAtomSpec> = Vec::new();
    for atom in list {
        let Some(known) = atoms.iter_mut().find(|a| a.raw_var == atom.raw_var) else {
            atoms.push(atom.clone());
            continue;
        };
        let (base, more) = (base_of_atom(known), base_of_atom(atom));
        let differ_in_base = base.zip(more).is_some_and(|(a, b)| a != b);
        let kinds = known.contrast.zip(atom.contrast);
        if differ_in_base || kinds.is_some_and(|(a, b)| a.kind != b.kind) {
            let message = format!("factor {} has several operators or bases", atom.raw_var);
            return Err(SessionError::runtime(198, message));
        }
        known.inline_base = base.or(more).flatten();
        known.has_bn |= atom.has_bn;
        known.contrast = known.contrast.or(atom.contrast);
        if let (Some(known), Some(op)) = (&mut known.contrast, atom.contrast) {
            known.degrees |= op.degrees;
        }
        if let Some(more) = &atom.explicit_levels {
            let first = list.iter().find(|a| a.raw_var == atom.raw_var);
            let first = first.and_then(base_of_atom).flatten();
            let first = first.and_then(MlInlineBase::level);
            let levels = known
                .explicit_levels
                .get_or_insert(first.into_iter().collect());
            levels.extend(more);
            levels.sort_unstable();
            levels.dedup();
        }
    }
    Ok(atoms)
}

/// Resolve the variables of `over()`, and settle what it says about them. Black-box Stata 19.5: the
/// rules are those of the marginlist, also that the first variable with an operator or a base decides
/// whether `over()` contrasts (`over(ib1.a r.b)` does not), but a variable cannot have two levels.
fn settle_over(
    dataset: &crate::dataset::StataDataset,
    opts: &mut MarginsOptions,
) -> Result<(), SessionError> {
    let mut atoms = Vec::new();
    let mut has_several = false;
    for atom in &opts.over_atoms {
        let names = names_in_data(dataset, &atom.raw_var)?;
        has_several |= names.len() > 1;
        for raw_var in names {
            atoms.push(MlAtomSpec {
                raw_var,
                ..atom.clone()
            });
        }
    }
    opts.over_atoms = atoms;
    let atoms = merge_ml_atoms(&opts.over_atoms)?;
    opts.over = atoms.iter().map(|atom| atom.raw_var.clone()).collect();
    for atom in atoms {
        let base = base_of_atom(&atom);
        let name = atom.raw_var;
        let fvset = fvset_base(dataset, &name);
        let mut selected = atom.explicit_levels.unwrap_or_default();
        let level = fvset.flatten().and_then(MlInlineBase::level);
        let level = level.filter(|_| base.is_none() && !selected.is_empty());
        selected.extend(level.filter(|level| !selected.contains(level)));
        if selected.len() > 1 {
            let message = format!("over(): several levels of {name}");
            return Err(SessionError::runtime(111, message));
        }
        if let Some(op) = atom.contrast {
            let op = ContrastOp { base: None, ..op };
            opts.over_contrasts.push((name.clone(), op));
        }
        opts.over_factors.push(MlFactor {
            base: base.or(fvset),
            fvset,
            contrast: atom.contrast.is_some(),
            selected,
            ..MlFactor::new(name)
        });
    }
    opts.over_decides = contrasts_by_itself(&opts.over_factors);
    opts.over_is_pattern = has_several;
    Ok(())
}

/// Rewrite `r.g@k#h` as `r.g#k#h`, with the number of factors before the `@`, and what joins each
/// factor behind it. Black-box Stata 19.5: `|` is `@`.
fn read_nested(token: &str) -> Result<Option<(String, usize, Vec<char>)>, SessionError> {
    let Some((compared, held)) = token.split_once(['@', '|']) else {
        return Ok(None);
    };
    let unsupported = || {
        let message = format!("margins {token}: contrasts within levels");
        SessionError::not_implemented(message)
    };
    if token.contains("##") {
        return Err(unsupported());
    }
    let marks = held.chars().filter(|c| matches!(c, '@' | '|' | '#'));
    let marks = marks.map(|c| if c == '#' { '#' } else { '@' });
    let marks: Vec<char> = std::iter::once('@').chain(marks).collect();
    let joined = format!("{compared}#{}", held.replace(['@', '|'], "#"));
    let (atoms, _) = split_interaction(&joined)?;
    let n_compared = split_interaction(compared)?.0.len();
    let of_bracket = n_compared == 1 && atoms[0].contains(".(") && atoms[0].ends_with(')');
    // Black-box Stata 19.5: `r.(g)@(k)#h` works, unlike `r.(g)@k`, `r.(g)@(k)` or `r.(g)@k#(h)`.
    if of_bracket && !(held.starts_with('(') && marks.get(1) == Some(&'#')) {
        let message = format!("`{token}`: a contrast operator on a bracket");
        return Err(SessionError::runtime(198, message));
    }
    // `split_interaction` leaves `b(#2).h` and `(h#m)` whole, `marks` counts their `#`.
    let hides = |atom: &String| atom.replace("(#", "(").contains('#');
    if atoms.len() != n_compared + marks.len() || atoms.iter().any(hides) {
        return Err(unsupported());
    }
    let has_op = |atom: &String| {
        let atom = parse_marginlist_atom(atom, token)?;
        Ok::<_, SessionError>(atom.contrast.is_some())
    };
    for atom in &atoms[n_compared..] {
        if has_op(atom)? {
            let message = format!("`{token}`: a contrast operator within levels");
            return Err(SessionError::runtime(198, message));
        }
    }
    if !has_op(&atoms[0])? {
        return Err(unsupported());
    }
    Ok(Some((joined, n_compared, marks)))
}

/// Expand one paren-aware marginlist token (e.g. `g1`, `1.g1`, `i(1 2).g1`, `L.f`, `1.L.f#h`,
/// `i.g1##i.g2`) into structured terms preserving level filters and `r.`/`rb#.` contrast flags.
fn parse_marginlist_token_specs(
    token: &str,
    resolve: impl Fn(&str) -> Result<String, SessionError>,
) -> Result<Vec<Vec<MlAtomSpec>>, SessionError> {
    let (atoms, ops) = split_interaction(token)?;
    let mut parsed_atoms: Vec<MlAtomSpec> = atoms
        .iter()
        .map(|a| parse_marginlist_atom(a, token))
        .collect::<Result<_, _>>()?;
    for atom in &mut parsed_atoms {
        atom.raw_var = resolve(&atom.raw_var)?;
    }
    let factors = merge_ml_atoms(&parsed_atoms)?;
    // Each term is a set of places in `factors`.
    let place_of = |atom: &MlAtomSpec| factors.iter().position(|a| a.raw_var == atom.raw_var);
    let mut places = parsed_atoms.iter().filter_map(place_of);
    let mut acc: Vec<BTreeSet<usize>> = vec![places.next().into_iter().collect()];
    for (op_double, place) in ops.into_iter().zip(places) {
        let mut next = Vec::new();
        if op_double {
            next.clone_from(&acc);
            next.push(BTreeSet::from([place]));
        }
        for mut term in acc {
            term.insert(place);
            next.push(term);
        }
        acc = next;
    }
    let mut seen = HashSet::new();
    acc.retain(|term| seen.insert(term.clone()));
    let atoms_of = |term: BTreeSet<usize>| term.iter().map(|&at| factors[at].clone()).collect();
    Ok(acc.into_iter().map(atoms_of).collect())
}

/// Finds the variables that `g*` or `x1-x5` stands for.
type NamesOf<'a> = &'a dyn Fn(&str) -> Result<Vec<String>, SessionError>;

/// The variables of `g*` or `x1-x5` in the data. Black-box Stata 19.5: `x5-x1` is refused.
fn names_in_data(
    dataset: &crate::dataset::StataDataset,
    pattern: &str,
) -> Result<Vec<String>, SessionError> {
    let found = crate::commands::resolve_varlist(dataset, pattern, false)?;
    let place = |name: Option<&String>| {
        dataset
            .variables()
            .iter()
            .position(|v| Some(&v.name) == name)
    };
    if place(found.first()) > place(found.last()) {
        let message = format!("{pattern} invalid varlist");
        return Err(SessionError::runtime(111, message));
    }
    Ok(found)
}

/// The terms of a marginlist, `over()`, or `dydx()`, with its groups and patterns written out, and
/// whether each comes from an interaction, as `g` does from `g##(h k)`.
fn expand_marginlist(text: &str, names: NamesOf) -> Result<Vec<(String, bool)>, SessionError> {
    let mut terms = Vec::new();
    for token in split_marginlist_tokens(text)? {
        let mut changed = false;
        let written_out = write_out_term(&token, names, &mut changed)?;
        if changed {
            terms.extend(written_out);
        } else {
            let joined = split_interaction(&token)?.0.len() > 1;
            terms.push((token, joined));
        }
    }
    Ok(terms)
}

/// Black-box Stata 19.5: `i.(g h)#k` is `i.g#k i.h#k`, and `k##(g h)` is `k g h k#g k#h`.
fn write_out_term(
    token: &str,
    names: NamesOf,
    changed: &mut bool,
) -> Result<Vec<(String, bool)>, SessionError> {
    let (atoms, ops) = split_interaction(token)?;
    let joined = !ops.is_empty();
    let mut terms: Vec<(String, bool)> = Vec::new();
    for (place, atom) in atoms.iter().enumerate() {
        let mut opens = atom.match_indices('(').map(|(at, _)| at);
        let is_prefix = |text: &str| {
            let names = text.strip_suffix('.');
            names.is_some_and(|names| names.split('.').all(|name| !name.is_empty()))
        };
        let group = opens.find(|&at| at == 0 || is_prefix(&atom[..at]));
        let (prefix, name) = atom.split_at(atom.rfind('.').map_or(0, |at| at + 1));
        let mut next = Vec::new();
        if let Some(at) = group {
            *changed = true;
            let error = || SessionError::runtime(198, format!("invalid term `{token}`"));
            let inner = atom[at + 1..].strip_suffix(')').ok_or_else(error)?;
            for inner in split_marginlist_tokens(inner)? {
                for (term, inner) in write_out_term(&inner, names, changed)? {
                    let parts = split_interaction(&term)?.0;
                    let parts = parts.iter().map(|part| format!("{}{part}", &atom[..at]));
                    next.push((parts.collect::<Vec<_>>().join("#"), joined || inner));
                }
            }
        } else if name.contains(['*', '?', '~', '-']) && !name.contains(')') {
            // Black-box Stata 19.5: `k#a-b` is valid, `a-b#k` is not.
            if place == 0 && !ops.is_empty() && name.contains('-') {
                let text = format!("`{token}`: a range cannot start an interaction");
                return Err(SessionError::runtime(198, text));
            }
            *changed = true;
            let found = names(name)?.into_iter();
            next.extend(found.map(|name| (format!("{prefix}{name}"), joined)));
        } else {
            next.push((atom.clone(), joined));
        }
        if place == 0 {
            terms = next;
            continue;
        }
        let mut crossed = Vec::new();
        for (term, _) in &terms {
            crossed.extend(
                next.iter()
                    .map(|(other, _)| (format!("{term}#{other}"), true)),
            );
        }
        if ops[place - 1] {
            terms.extend(next);
            terms.extend(crossed);
        } else {
            terms = crossed;
        }
    }
    Ok(terms)
}

/// The parts of `g#ib(#2).h##k`, and whether a `##` joins each to those before it.
fn split_interaction(token: &str) -> Result<(Vec<String>, Vec<bool>), SessionError> {
    let mut atoms: Vec<String> = Vec::new();
    let mut ops: Vec<bool> = Vec::new(); // true = `##`, false = `#`
    let bytes = token.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut depth = 0i32;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth -= 1;
                i += 1;
            }
            b'#' if depth == 0 => {
                let part = token[start..i].trim();
                if part.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        format!("invalid marginlist term `{token}`"),
                    ));
                }
                atoms.push(part.to_string());
                if i + 1 < bytes.len() && bytes[i + 1] == b'#' {
                    ops.push(true);
                    i += 2;
                } else {
                    ops.push(false);
                    i += 1;
                }
                start = i;
            }
            _ => i += 1,
        }
    }
    let tail = token[start..].trim();
    if tail.is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("invalid marginlist term `{token}`"),
        ));
    }
    atoms.push(tail.to_string());
    Ok((atoms, ops))
}

/// Resolved marginlist term before final level expansion: either all levels or an explicit list of
/// requested level tuples (merging separate terms like `1.g 2.g`, `1.g#0.h 2.g#1.h`, `1.g g`, and
/// commuted interactions like `1.g#0.h 0.h#1.g` / `g#h h#g`).
struct ResolvedMlTerm {
    /// Canonical factor order (first occurrence in `marginlist`).
    vars: Vec<String>,
    /// What each occurrence asks of the factors, in the order of `vars`.
    occurrences: Vec<Vec<MlLevels>>,
    /// Per raw token position, whether ANY occurrence of this unordered factor set specified an
    /// explicit level at that position (matches black-box Stata 19.5 interaction merging).
    raw_pos_has_explicit: Vec<bool>,
    /// The factors behind an `@`, and the `@` or `#` before each.
    held: Vec<(String, char)>,
}

/// The levels of `1.g`, `i(1 2).g`, ..., and the base of `rb2.g`, `ib2.g`, ....
type MlLevels = (Option<Vec<i64>>, Option<i64>);

type ContrastVarList = Vec<(String, ContrastOp)>;

/// Black-box Stata 19.5: a factor may repeat its operator, and `g.` takes the base of a `gb#.`.
fn add_contrast_op(
    vars: &mut ContrastVarList,
    name: &str,
    op: ContrastOp,
) -> Result<(), SessionError> {
    let Some((_, known)) = vars.iter_mut().find(|(x, _)| x == name) else {
        vars.push((name.to_string(), op));
        return Ok(());
    };
    let one_base = known.base.is_none() || op.base.is_none() || known.base == op.base;
    if known.kind != op.kind || !one_base {
        let message = format!("factor {name} has several contrast operators");
        return Err(SessionError::runtime(198, message));
    }
    known.base = known.base.or(op.base);
    known.degrees |= op.degrees;
    Ok(())
}

impl MlInlineBase {
    fn level(self) -> Option<i64> {
        match self {
            Self::Val(level) => Some(level),
            _ => None,
        }
    }

    /// The base among `levels`, or the missing level that was asked for.
    fn among(self, levels: &[i64], counts: &BTreeMap<i64, f64>) -> Result<i64, i64> {
        let count = |level: &i64| counts.get(level).copied().unwrap_or(0.0);
        match self {
            Self::Val(level) if !levels.contains(&level) => Err(level),
            Self::Val(level) => Ok(level),
            Self::Nth(place) => {
                let at = usize::try_from(place - 1).ok();
                at.and_then(|at| levels.get(at)).copied().ok_or(place)
            }
            Self::First => Ok(levels[0]),
            Self::Last => Ok(levels[levels.len() - 1]),
            // The first of several.
            Self::Freq => Ok(levels
                .iter()
                .rev()
                .copied()
                .max_by(|a, b| count(a).total_cmp(&count(b)))
                .expect("a contrast has levels")),
        }
    }
}

/// The total weight of each level of `var` in the margins sample. Black-box Stata 19.5: when the
/// last margin of the plain grid is `constant` (see [`MarginCell::is_constant`]), the levels weigh
/// as much as they have observations, unless the predictions of the model have an offset.
fn level_counts(
    observed: &ObsTable,
    weights: &[f64],
    constant: bool,
    var: &str,
) -> BTreeMap<i64, f64> {
    let mut counts = BTreeMap::new();
    if observed.slots.contains_key(var) {
        let value = observed.column(var);
        for (idx, &w) in weights.iter().enumerate().take(observed.len()) {
            let v = value(idx);
            if is_factor_level(v) {
                *counts.entry(v as i64).or_insert(0.0) += if constant { 1.0 } else { w };
            }
        }
    }
    counts
}

/// Settle the operators of the marginlist and of `over()`, and return whether the run compares
/// margins with each other. Black-box Stata 19.5: `contrast(marginswithin)` turns those of the
/// marginlist off, and is `r(198)` with them when something else is contrasted. So is `bn`, or a
/// factor with several operators, wherever anything is compared. Those of `over()` count if it
/// contrasts by itself or for `contrast(overjoint)`, and are `r(198)` if only others compare. Its
/// bases and levels do not matter where the data have a single group.
fn settle_contrast_operators(
    operators: MlOperators,
    opts: &MarginsOptions,
    n_at: usize,
    over_groups: &[Vec<(String, i64)>],
    n_pred: usize,
    contrast_vars: &mut ContrastVarList,
    factors: &mut Vec<MlFactor>,
) -> Result<bool, SessionError> {
    let has_groups = over_groups.len() > 1;
    let lacks_base = |factor: &MlFactor| factor.fvset == Some(None);
    let refused = opts.over_decides || !contrast_vars.is_empty();
    if opts.pwcompare && (refused || (has_groups && opts.over_factors.iter().any(lacks_base))) {
        let message = "option pwcompare allows no contrast operator, and needs the bases of over()";
        return Err(SessionError::runtime(198, message));
    }
    let option = opts.contrast.as_ref();
    let within = option.is_some_and(|c| c.marginswithin);
    let over = (opts.over_decides && (has_groups || !within))
        || option.is_some_and(|c| c.overjoint && has_groups);
    let others = option.is_some_and(|c| {
        ((c.atjoint || c.atcontrast.is_some()) && n_at > 1)
            || ((c.predictjoint || c.predictcontrast.is_some()) && n_pred > 1)
    });
    // An option without `marginswithin` contrasts the marginlist.
    let active = over || others || option.is_some_and(|c| !c.marginswithin);
    let contrast = active || (operators.contrast && !within);
    let pairs = opts.pwcompare && (has_groups || opts.over.is_empty());
    // The data of `saving()` name the compared levels.
    let is_polynomial = |op: &ContrastOp| op.is_polynomial();
    let mut operators_of = contrast_vars.iter().chain(&opts.over_contrasts);
    let lacks_levels = operators_of.any(|(_, op)| op.is_polynomial())
        || factors.iter().any(|factor| !factor.held_in.is_empty())
        || option.is_some_and(|c| {
            let of_option = [&c.atcontrast, &c.predictcontrast];
            of_option.into_iter().flatten().any(is_polynomial)
        });
    if contrast && lacks_levels && opts.saving.is_some() {
        let message = "margins, saving() with polynomial contrasts or contrasts within levels";
        return Err(SessionError::not_implemented(message));
    }
    // Black-box Stata 19.5: with `over(g*)`, every contrast is shown as zero, which says nothing.
    if opts.over_is_pattern && contrast {
        let message = "margins, contrasts with over() variables given by a pattern";
        return Err(SessionError::not_implemented(message));
    }
    let conflict = operators.conflict && (contrast || pairs);
    let refuse = || {
        let message = "contrast operators conflict with each other or bn";
        Err(SessionError::runtime(198, message))
    };
    // Black-box Stata 19.5: `bn` is checked first, unless `over()` contrasts.
    if conflict && !over {
        return refuse();
    }
    if has_groups && (over || others || (contrast && !within && !factors.is_empty())) {
        for factor in &opts.over_factors {
            let name = &factor.name;
            let groups = over_groups.iter().flatten();
            let levels: BTreeSet<i64> = groups.filter(|g| g.0 == *name).map(|g| g.1).collect();
            let levels: Vec<i64> = levels.into_iter().collect();
            // Black-box Stata 19.5: any `ib(#3)` will do where the variable has a single level.
            let lacks = |base: MlInlineBase| {
                let is_free = matches!(base, MlInlineBase::Nth(_)) && levels.len() == 1;
                !is_free && base.among(&levels, &BTreeMap::new()).is_err()
            };
            let (code, what) = if factor.base == Some(None) || (factor.contrast && !over) {
                (198, "cannot be contrasted")
            } else if factor.base.flatten().is_some_and(lacks) {
                (175, "lacks its base level")
            } else if factor.selected.iter().any(|level| !levels.contains(level)) {
                (111, "lacks its level")
            } else {
                continue;
            };
            let message = format!("over(): factor {name} {what}");
            return Err(SessionError::runtime(code, message));
        }
        factors.extend(opts.over_factors.iter().cloned());
    }
    if conflict {
        return refuse();
    }
    if !contrast {
        contrast_vars.clear();
    }
    if over {
        contrast_vars.splice(..0, opts.over_contrasts.iter().cloned());
    }
    Ok(opts.pwcompare || active || !contrast_vars.is_empty())
}

struct ParsedMarginlist {
    terms: Vec<ResolvedMlTerm>,
    contrast_vars: ContrastVarList,
    factors: Vec<MlFactor>,
    operators: MlOperators,
}

/// What the `r.`, `gw.`, ... and `bn.` of a marginlist do by themselves.
#[derive(Clone, Copy)]
struct MlOperators {
    /// They contrast the margins. Black-box Stata 19.5: the first factor with an operator or a base
    /// (also of `fvset base`) decides, in the order of first mention, so that `r.g ib2.k` contrasts
    /// and `ib2.k r.g` does not. An operator within an interaction does not count for a factor that
    /// an earlier term names without one (`g r.g#h`, `g h r.g##h`), but its base does (`g rb2.g#h`).
    contrast: bool,
    /// There is a `bn` or `fvset base none`, or an interaction gives a factor another operator than
    /// an earlier term.
    conflict: bool,
}

/// What the terms of a marginlist, or `over()`, say about a factor.
#[derive(Clone, Debug, Default)]
struct MlFactor {
    name: String,
    /// `Some(None)` is `bn`. Without a base in the marginlist, that of `fvset base`.
    base: Option<Option<MlInlineBase>>,
    /// The base of `fvset base`.
    fvset: Option<Option<MlInlineBase>>,
    /// The marginlist gives another base.
    is_inline: bool,
    /// The first of the marginlist's tokens that names the factor without an operator.
    plain_since: Option<usize>,
    /// Some operator counts by itself.
    contrast: bool,
    /// An operator contrasts by itself, and keeps all levels beside selected ones (`g.g 2.g`), also
    /// when `contrast(marginswithin)` then turns it off.
    keeps_all: bool,
    /// The base level that the first mention gives, or `fvset base`.
    first_base: Option<i64>,
    /// The levels that some term asks for (`1.g`), with the base when it stands for its level.
    selected: Vec<i64>,
    /// It compares the levels of the whole marginlist, not only those of earlier terms: a term
    /// selects some, or another order of an interaction has a level in its place (`g#h 1.h#g`).
    takes_all: bool,
    /// The terms, counted from 1, that have it behind an `@`, and what joins it to those before it.
    held_in: Vec<(usize, char)>,
}

impl MlFactor {
    fn new(name: String) -> Self {
        Self {
            name,
            ..Self::default()
        }
    }
}

/// Whether the first of the factors with an operator or a base has an operator.
fn contrasts_by_itself(factors: &[MlFactor]) -> bool {
    let mut factors = factors.iter();
    let first = factors.find(|factor| factor.contrast || factor.base.is_some());
    first.is_some_and(|factor| factor.contrast)
}

/// Parse, validate, resolve abbreviations/TS operators, and collect `r.`/`rb#.` contrast vars,
/// inline `ib#.`/`b#.`/`ib(last|first|freq).` bases, and `bn` flags from `marginlist_text`.
#[allow(clippy::too_many_arguments)]
fn parse_and_resolve_marginlist(
    session: &StataSession,
    marginlist_text: &str,
    factors: &[(String, Vec<i64>, i64)],
    over_vars: &[String],
) -> Result<ParsedMarginlist, SessionError> {
    let factor_names: Vec<String> = factors.iter().map(|(v, _, _)| v.clone()).collect();
    let resolve_ml_var = |raw: &str| -> Result<String, SessionError> {
        if factors.iter().any(|(v, _, _)| v == raw) {
            return Ok(raw.to_string());
        }
        if crate::dataset::ts_ops::parse_ts_varname(raw).is_some() {
            let resolved = resolve_covariate_token(raw, &factor_names)?;
            if factors.iter().any(|(v, _, _)| v == &resolved) {
                return Ok(resolved);
            }
            return Err(SessionError::runtime(
                322,
                format!("factor {raw} not found in e(b)"),
            ));
        }
        let idx = crate::commands::abbreviated_variable_index(session.dataset(), raw)?;
        Ok(session.dataset().variables()[idx].name.clone())
    };
    if marginlist_text.contains(['@', '|']) {
        // The names of `r.g@h` are wrong before the operator is missing.
        let is_name = |s: &&str| {
            s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        };
        for part in marginlist_text.split([' ', '#', '@', '|']) {
            let name = part.rsplit('.').next().unwrap_or(part);
            if let Some(name) = Some(name.trim_matches(['(', ')'])).filter(is_name) {
                let name = resolve_ml_var(name)?;
                let is_factor = |f: &String| f.rsplit('.').next() == Some(name.as_str());
                if !factor_names.iter().any(is_factor) {
                    let message = format!("factor {name} not found in e(b)");
                    return Err(SessionError::runtime(322, message));
                }
            }
        }
    }

    let mut contrast_vars = ContrastVarList::new();
    let mut named: Vec<MlFactor> = Vec::new();
    let mut clash = false;

    let mut terms: Vec<ResolvedMlTerm> = Vec::new();
    let names = |pattern: &str| names_in_data(session.dataset(), pattern);
    let mut tokens = Vec::new();
    for token in split_marginlist_tokens(marginlist_text)? {
        let nested = read_nested(&token)?;
        let token = nested.as_ref().map_or(&token, |(joined, ..)| joined);
        let expanded = expand_marginlist(token, &names)?;
        tokens.extend(expanded.into_iter().map(|term| (term, nested.clone())));
    }
    for (at, ((token, joined), nested)) in tokens.iter().enumerate() {
        let raw_terms = parse_marginlist_token_specs(token, resolve_ml_var)?;
        let unsupported = || {
            let message = format!("margins {marginlist_text}: contrasts of these levels");
            SessionError::not_implemented(message)
        };
        // Black-box Stata 19.5: `g2b4.g 7.g` has level 4, `7.g g2b4.g` does not.
        let repeats_base = |atom: &MlAtomSpec| {
            let base = atom.contrast.and_then(|op| op.base?.level());
            let levels = atom.explicit_levels.as_deref().unwrap_or_default();
            levels.len() > 1
                && base.is_some_and(|base| levels.contains(&base))
                && named.iter().any(|factor| factor.name == atom.raw_var)
        };
        for atom in split_interaction(token)?.0 {
            let mut atom = parse_marginlist_atom(&atom, token)?;
            atom.raw_var = resolve_ml_var(&atom.raw_var)?;
            if repeats_base(&atom) {
                return Err(unsupported());
            }
        }
        let mut held = Vec::new();
        if let Some((_, n_compared, marks)) = nested {
            let atoms = raw_terms.iter().flatten().map(|atom| atom.raw_var.clone());
            held.extend(atoms.skip(*n_compared).zip(marks.iter().copied()));
            if held.len() < marks.len() || raw_terms[0].len() != n_compared + marks.len() {
                return Err(unsupported());
            }
        }
        let is_single = !joined;
        let is_alone = !joined && raw_terms.iter().all(|term| term.len() == 1);
        for raw_term in raw_terms {
            let is_interaction = raw_term.len() > 1;
            let mut vars = Vec::with_capacity(raw_term.len());
            let mut lvls_spec = Vec::with_capacity(raw_term.len());
            for atom in raw_term {
                let base = base_of_atom(&atom);
                let name = atom.raw_var;
                if over_vars.iter().any(|ov| ov == &name) {
                    return Err(SessionError::runtime(
                        198,
                        format!("factor {name} may not appear in both marginlist and over()"),
                    ));
                }
                if !factors.iter().any(|(v, _, _)| v == &name) {
                    return Err(SessionError::runtime(
                        322,
                        format!("factor {name} not found in e(b)"),
                    ));
                }
                let level = base.flatten().and_then(MlInlineBase::level);
                let known = named.iter().position(|factor| factor.name == name);
                let is_first = known.is_none();
                let known = known.unwrap_or_else(|| {
                    // In `1.g#rb3.g`, the base does not stand for its level.
                    let levels = atom.explicit_levels.as_ref();
                    let has_level = |level: &i64| levels.is_none_or(|l| l.contains(level));
                    named.push(MlFactor {
                        first_base: level.filter(has_level),
                        ..MlFactor::new(name.clone())
                    });
                    named.len() - 1
                });
                let factor = &mut named[known];
                if let Some(base) = base {
                    // Black-box Stata 19.5: `ib3.g ib(last).g` is refused where 3 is the last level.
                    if *factor.base.get_or_insert(base) != base {
                        let message = format!("factor {name} has several base levels");
                        return Err(SessionError::runtime(198, message));
                    }
                }
                if let Some(op) = atom.contrast {
                    let earlier = contrast_vars.iter().find(|(var, _)| *var == name);
                    if !is_single && earlier.is_some_and(|(_, known)| known.kind != op.kind) {
                        clash = true;
                    } else {
                        let op = ContrastOp { base: None, ..op };
                        add_contrast_op(&mut contrast_vars, &name, op)?;
                    }
                    let counts = |since| since == at;
                    factor.contrast |= is_single || factor.plain_since.is_none_or(counts);
                } else {
                    factor.plain_since.get_or_insert(at);
                }
                factor
                    .selected
                    .extend(atom.explicit_levels.iter().flatten());
                vars.push(name);
                // Black-box Stata 19.5: `ib2.g 1.g` has level 2, while `1.g ib2.g`,
                // `1.g#h ib2.g 1.g`, and `ib2.g##h 1.g` do not.
                let counts = is_interaction || (is_alone && is_first);
                lvls_spec.push((atom.explicit_levels, level.filter(|_| counts)));
            }
            let mut sorted_key = vars.clone();
            sorted_key.sort();
            if let Some(existing) = terms.iter_mut().find(|t| {
                if t.vars.len() != vars.len() {
                    return false;
                }
                let mut ek = t.vars.clone();
                ek.sort();
                ek == sorted_key
            }) {
                if existing.held != held {
                    return Err(unsupported());
                }
                for (raw_idx, (levels, _)) in lvls_spec.iter().enumerate() {
                    if levels.is_some() {
                        existing.raw_pos_has_explicit[raw_idx] = true;
                    }
                }
                // Permute `lvls_spec` into `existing.vars` canonical order.
                let mut used = vec![false; vars.len()];
                let mut canonical_spec: Vec<MlLevels> = Vec::with_capacity(vars.len());
                for ev in &existing.vars {
                    let pos = vars
                        .iter()
                        .enumerate()
                        .find(|(idx, v)| !used[*idx] && *v == ev)
                        .map(|(idx, _)| idx)
                        .expect("sorted factor sets match");
                    used[pos] = true;
                    canonical_spec.push(lvls_spec[pos].clone());
                }
                existing.occurrences.push(canonical_spec);
            } else {
                let raw_pos_has_explicit = lvls_spec.iter().map(|(l, _)| l.is_some()).collect();
                terms.push(ResolvedMlTerm {
                    vars,
                    occurrences: vec![lvls_spec],
                    raw_pos_has_explicit,
                    held: held.clone(),
                });
            }
        }
    }
    for factor in &mut named {
        // Black-box Stata 19.5: where the marginlist gives no base, `fvset base 5 g` stands for an
        // `ib5.` on the term of `g` alone (`3.g` shows level 5 too, `3.g#h` does not).
        let fvset = fvset_base(session.dataset(), &factor.name);
        factor.fvset = fvset;
        factor.is_inline = factor.base.is_some();
        if !factor.is_inline && fvset.is_some() {
            factor.base = fvset;
            factor.first_base = fvset.flatten().and_then(MlInlineBase::level);
            let own = terms
                .iter_mut()
                .find(|term| term.vars == [factor.name.as_str()]);
            if let (Some(own), Some(_)) = (own, factor.first_base) {
                own.occurrences.insert(0, vec![(None, factor.first_base)]);
            }
        }
        // Black-box Stata 19.5: `gb2.g 3.g` compares levels 2 and 3 with the mean, `3.g gb2.g`
        // only 3.
        if !factor.selected.is_empty() {
            factor.selected.extend(factor.first_base);
        }
        factor.takes_all = terms.iter().any(|term| {
            let mut places = term.vars.iter().zip(&term.raw_pos_has_explicit);
            places.any(|(var, explicit)| *explicit && *var == factor.name)
        }) || !factor.selected.is_empty();
    }
    let contrast = contrasts_by_itself(&named);
    for factor in &mut named {
        for (at, term) in terms.iter().enumerate() {
            let held = term.held.iter().filter(|(var, _)| *var == factor.name);
            factor.held_in.extend(held.map(|(_, mark)| (at + 1, *mark)));
        }
        let mut ops = contrast_vars.iter().filter(|(var, _)| *var == factor.name);
        factor.keeps_all = contrast && factor.contrast && ops.any(|(_, op)| !op.shows_base());
    }
    let operators = MlOperators {
        contrast,
        conflict: clash || named.iter().any(|factor| factor.base == Some(None)),
    };
    Ok(ParsedMarginlist {
        terms,
        contrast_vars,
        factors: named,
        operators,
    })
}

/// Materialize resolved marginlist terms into `MlTerm`s using `levels_for(var)` for unrestricted
/// factors. Merges multiple explicit/partial/commuted occurrences (`1.g 2.g`, `1.g#0.h 1.g#h`,
/// `1.g#h g#0.h`, `1.g#0.h 0.h#1.g`, `g#h h#g`, `1.g g`) per black-box StataNow/SE 19.5 semantics,
/// appends out-of-range explicit `rb#.` and `ib#.` bases for 1-factor terms, lets a base stand for
/// its level beside explicit levels (`rb0.g 1.g`, `1.g#h rb2.g#h`), and tags `bn` on each factor's
/// first emitted level across the full marginlist iff that factor takes `>= 2` distinct values
/// across the marginlist.
fn materialize_ml_terms<F>(
    resolved: Vec<ResolvedMlTerm>,
    contrast_vars: &[(String, ContrastOp)],
    factors: &[MlFactor],
    mut levels_for: F,
) -> Vec<MlTerm>
where
    F: FnMut(&str) -> Vec<i64>,
{
    // Black-box Stata 19.5: `g.g 2.g` compares level 2 with the mean of all levels, while
    // `r.g 2.g` leaves only level 2, and so does `2.g g.g#h, contrast`.
    let shows_all = |var: &String| {
        let mut ops = contrast_vars.iter();
        let keeps_all = ops.any(|(v, op)| v == var && !op.shows_base());
        let mut factors = factors.iter();
        factors.any(|f| f.name == *var && (f.keeps_all || (f.contrast && keeps_all)))
    };
    // Black-box Stata 19.5: with `fvset base 5 g`, levels that the data lack join the others wherever
    // the factor stands without a level: 5 itself, those of its own term (`2.g g#h`, not `2.g#h g`),
    // and that of a base that names the factor first (`ib2.g g#h`). None do where the marginlist has
    // another base and its own term selects levels without 5 (`1.g ib3.g#h`, unless it is the first
    // `margins` of a Stata session).
    let mut named: HashMap<String, Vec<i64>> = HashMap::new();
    for factor in factors {
        let Some(fvset) = factor.fvset.flatten().and_then(MlInlineBase::level) else {
            continue;
        };
        let mut terms = resolved.iter();
        let own = terms.find(|term| term.vars == [factor.name.as_str()]);
        let mut levels = Vec::new();
        if let Some(own) = own {
            let explicit = own.occurrences.iter().filter_map(|o| o[0].0.as_ref());
            levels.extend(explicit.flatten());
            levels.extend(own.occurrences[0][0].1);
            let is_selective = factor.is_inline && own.raw_pos_has_explicit[0];
            if shows_all(&factor.name) {
                levels.clear();
            } else if is_selective && !levels.contains(&fvset) {
                continue;
            }
        }
        levels.push(fvset);
        named.insert(factor.name.clone(), levels);
    }
    let mut own_levels = |var: &String| {
        let mut levels = levels_for(var);
        for &level in named.get(var).into_iter().flatten() {
            if !levels.contains(&level) {
                levels.push(level);
            }
        }
        levels
    };
    let mut materialized: Vec<(Vec<String>, Vec<Vec<i64>>)> = Vec::with_capacity(resolved.len());
    for term in resolved {
        let has_explicit = term.raw_pos_has_explicit.iter().any(|&b| b);
        let var_has_explicit: Vec<bool> = (0..term.vars.len())
            .map(|vi| term.occurrences.iter().any(|o| o[vi].0.is_some()))
            .collect();
        let mut raw_combos: BTreeSet<Vec<i64>> = BTreeSet::new();
        if let [var] = term.vars.as_slice()
            && shows_all(var)
        {
            raw_combos.extend(own_levels(var).into_iter().map(|level| vec![level]));
        }
        let is_full = !raw_combos.is_empty();
        let takes_base = |vi: usize| var_has_explicit[vi] || term.raw_pos_has_explicit[vi];
        for occ in &term.occurrences {
            // Black-box Stata 19.5: beside explicit levels of a factor (`rb0.g 1.g`,
            // `1.g#h rb2.g#h`), or of the factor in its place (`ib2.g#h 1.h#g`), its base in
            // another occurrence stands for that level.
            let level_of = |(vi, (levels, base)): (usize, &MlLevels)| match base {
                Some(_) if is_full => levels.clone(),
                Some(base) if levels.is_none() && takes_base(vi) => Some(vec![*base]),
                _ => levels.clone(),
            };
            let mut eff_occ: Vec<Option<Vec<i64>>> = occ.iter().enumerate().map(level_of).collect();
            if let (true, [Some(levels)]) = (is_full, eff_occ.as_mut_slice()) {
                levels.retain(|&level| raw_combos.contains(&vec![level]));
            }
            // Black-box Stata 19.5: when an explicit level term (`1.g`, `1.g#0.h`, `2.g#h`) is
            // combined with an all-unrestricted occurrence (`g`, `g#h`), drop the unrestricted one.
            let has_base = !is_full && occ.iter().any(|(_, base)| base.is_some());
            if has_explicit && !has_base && eff_occ.iter().all(Option::is_none) {
                continue;
            }
            let per_var: Vec<Vec<i64>> = term
                .vars
                .iter()
                .zip(&eff_occ)
                .enumerate()
                .map(|(vi, (v, opt))| {
                    if !term.raw_pos_has_explicit[vi] {
                        let mut lvls = own_levels(v);
                        // Black-box Stata 19.5: an `rb99.g` or `ib99.g` that names the factor first
                        // appends a missing base as a cell (`99.g` in `r(_N)`, `99o.g` in `r(L)`),
                        // whereas `g ib99.g`, `rb99.g#h`, and `over(rb99.g)` do not.
                        if term.vars.len() == 1 {
                            let extra_base = term.occurrences[0][0].1.filter(|_| !shows_all(v));
                            let extra_base = extra_base.filter(|base| !lvls.contains(base));
                            lvls.extend(extra_base);
                        }
                        lvls
                    } else {
                        match opt {
                            Some(explicit) => explicit.clone(),
                            None => vec![0],
                        }
                    }
                })
                .collect();
            let mut acc: Vec<Vec<i64>> = vec![Vec::new()];
            for lvls in &per_var {
                let mut next = Vec::with_capacity(acc.len() * lvls.len());
                for pref in &acc {
                    for &l in lvls {
                        let mut row = pref.clone();
                        row.push(l);
                        next.push(row);
                    }
                }
                acc = next;
            }
            for row in acc {
                raw_combos.insert(row);
            }
        }
        let sorted_rows: Vec<Vec<i64>> = raw_combos.into_iter().collect();
        materialized.push((term.vars, sorted_rows));
    }

    // Black-box Stata 19.5 cross-term `bn` rule: for each factor appearing anywhere in the
    // marginlist, collect its distinct emitted levels and first emitted level in emission order;
    // tag that first emitted level with `bn` everywhere the factor has `>= 2` distinct levels.
    let mut first_emitted: HashMap<String, i64> = HashMap::new();
    let mut distinct_global: HashMap<String, BTreeSet<i64>> = HashMap::new();
    for (vars, rows) in &materialized {
        for row in rows {
            for (v, &lvl) in vars.iter().zip(row) {
                first_emitted.entry(v.clone()).or_insert(lvl);
                distinct_global.entry(v.clone()).or_default().insert(lvl);
            }
        }
    }

    let mut out = Vec::with_capacity(materialized.len());
    for (vars, sorted_rows) in materialized {
        let combos: Vec<(LevelFixList, String)> = sorted_rows
            .into_iter()
            .map(|row| {
                let fix: LevelFixList = vars
                    .iter()
                    .zip(&row)
                    .map(|(v, &l)| (v.clone(), l))
                    .collect();
                let parts: Vec<String> = vars
                    .iter()
                    .zip(&row)
                    .map(|(v, &l)| {
                        let first_lvl = first_emitted[v];
                        let multi = distinct_global[v].len() > 1;
                        let tag = if l == first_lvl && multi {
                            format!("{l}bn")
                        } else {
                            format!("{l}")
                        };
                        format_factor_stripe_part(&tag, v)
                    })
                    .collect();
                (fix, parts.join("#"))
            })
            .collect();
        out.push(MlTerm { vars, combos });
    }
    out
}

/// One output column definition.
#[derive(Debug, Default)]
struct MarginColumn {
    /// Plain equation (derivative variable) and column name.
    stripe: (String, String),
    /// Derivative: `(variable, factor (level, base))`.
    deriv: Option<(String, Option<(i64, i64)>)>,
    /// 1-based marginlist term index (`_term` in `saving()`).
    term_idx: usize,
    /// Index into `target_preds` (`0` for single prediction).
    pred_idx: usize,
    /// At point index (`None`: no `at()` and not `atmeans`).
    at: Option<usize>,
    /// Marginlist factor(s) fixed at specific levels.
    fix_levels: Vec<(String, i64)>,
    /// Index into `over_groups` (`0` when `over()` is absent).
    over_group_idx: usize,
    /// The levels of the `over()` variables when no group has them (a contrast in an empty cell).
    empty_over: Vec<(String, i64)>,
    /// Base factor-level column of a `dydx()` (posted as zero with zero variance).
    is_base: bool,
}

impl MarginColumn {
    /// The levels of the `over()` variables.
    fn over_levels<'a>(
        &'a self,
        groups: &'a [Vec<(String, i64)>],
    ) -> Option<&'a Vec<(String, i64)>> {
        let empty = Some(&self.empty_over).filter(|levels| !levels.is_empty());
        empty.or(groups.get(self.over_group_idx))
    }
}

/// Normalize Stata's repeated `predict(...)` option list before validating or computing margins.
///
/// Black-box Stata 19.5 semantics:
/// - Single-default estimators (`regress`, `logit`, `probit`, `poisson`, `areg`, ...) strip at most
///   one leading empty `predict()` when 2+ `predict()` options are given (`predict() predict(xb)` ->
///   `[xb]`, `predict() predict() predict(xb)` -> `[default, xb]`, `predict() predict() predict()` ->
///   `[default]`, 4 empties -> `r(198)`).
/// - Multi-outcome default estimators (`mlogit`, `ologit`, `oprobit`) keep a leading empty `predict()`
///   as the full default outcome expansion (`predict() predict(pr)` -> `[default_K, pr]`,
///   `predict() predict(xb)` -> `[default_K, xb]`).
/// - Both strip at most one trailing empty `predict()` when 2+ specs remain, and reject ANY
///   remaining interior/extra empty `predict()` (`i > 0`) with `r(198)` before touching `saving()`.
#[derive(Debug, Clone, Default)]
struct MarginsPredictSpec {
    stat: Option<String>,
    outcome: Option<String>,
    /// True for `predict( )` (whitespace inside parentheses) vs truly empty `predict()`.
    is_whitespace_default: bool,
    /// True when `pr` or `p` was explicitly written alongside `outcome(...)`.
    explicit_pr_with_outcome: bool,
    nooffset: bool,
    /// Original trimmed argument text inside `predict(...)` (empty for default/bare `predict()`).
    raw_arg: String,
}

impl MarginsPredictSpec {
    fn is_truly_empty(&self) -> bool {
        self.stat.is_none()
            && self.outcome.is_none()
            && !self.is_whitespace_default
            && !self.nooffset
    }

    /// Black-box Stata 19.5: `r(is_xb1)` is 0 for `xb outcome(2)` and 1 for `xb eq(2)`.
    fn is_plain_xb(&self) -> bool {
        self.outcome.is_none() || self.raw_arg.starts_with("xb eq(")
    }

    fn is_equation(&self) -> bool {
        let stat = self.stat.as_deref();
        stat.is_some_and(|s| s.starts_with('e') && s.ends_with(')') && !s.contains(','))
    }

    /// `equation()` with `xb`. Black-box Stata 19.5: `r(is_xb1)` is 0 for `xb e(inflate)`.
    fn is_xb_of_equation(&self) -> bool {
        let is_equation = self.stat.as_ref().is_some_and(|s| s.starts_with("eq"));
        is_equation && self.raw_arg.split_whitespace().any(|word| word == "xb")
    }

    fn expr_string(&self) -> String {
        let t = self.raw_arg.trim();
        if t.is_empty() {
            "predict()".to_string()
        } else {
            format!("predict({t})")
        }
    }
}

fn normalize_predict_specs(
    opts: &MarginsOptions,
    strip_one_leading_empty: bool,
) -> Result<Vec<MarginsPredictSpec>, SessionError> {
    let raw = &opts.predict_specs;
    if opts.function.is_some() {
        return Ok(raw.clone());
    }
    if raw.is_empty() {
        return Ok(vec![MarginsPredictSpec::default()]);
    }
    let mut specs = raw.clone();
    if strip_one_leading_empty && specs.len() >= 2 && specs[0].is_truly_empty() {
        specs.remove(0);
    }
    if specs.len() >= 2 && specs.last().unwrap().is_truly_empty() {
        specs.pop();
    }
    // Black-box StataNow/SE 19.5: `predict( )` (whitespace inside parens) at index 0 is kept as
    // a single default prediction (never stripped, and on multi-eq selects outcome #1 only),
    // while ANY empty `predict()` or whitespace `predict( )` remaining at index > 0 is r(198).
    if specs
        .iter()
        .skip(1)
        .any(|s| s.is_truly_empty() || s.is_whitespace_default)
    {
        return Err(SessionError::runtime(
            198,
            "option predict() incorrectly specified",
        ));
    }
    Ok(specs)
}

/// `predict(...)` of each prediction after a model with `outcomes`. An empty one asks for all.
fn outcome_expressions(
    opts: &MarginsOptions,
    outcomes: &[f64],
) -> Result<Vec<String>, SessionError> {
    let texts = |spec: &MarginsPredictSpec| match spec.is_truly_empty() {
        true => outcomes
            .iter()
            .map(|outcome| format!("predict(pr outcome({}))", fmt_g(*outcome)))
            .collect(),
        false => vec![spec.expr_string()],
    };
    let specs = normalize_predict_specs(opts, false)?;
    Ok(specs.iter().flat_map(texts).collect())
}

/// Execute standalone `margins [marginlist] [if] [in] [, options]`.
pub fn exec_margins(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
        exec_margins_inner(session, rest)
    })
}

/// Whether `margins` replays its own results in `e()` instead of computing new ones.
fn replays_margins(e: &crate::session::ReturnStore) -> bool {
    match e.get_macro("cmd") {
        Some("margins") => true,
        Some("pwcompare" | "contrast") => e.get_macro("cmd2") == Some("margins"),
        _ => false,
    }
}

/// Whether results that `estpost margins` posted can be replayed. They keep the `e(k_eq)` of the
/// model. Black-box Stata 19.5: `e(b)` needs that many equations, exactly that many when some are
/// auxiliary parameters, and there is no replay when one of those is a transformed one.
fn estpost_margins_replayable(e: &crate::session::ReturnStore, b: &[(String, String)]) -> bool {
    let count = |name: &str| e.get_scalar(name).and_then(scalar_f64);
    let equations: BTreeSet<&str> = b.iter().map(|(eq, _)| eq.as_str()).collect();
    let equations = equations.len() as f64;
    match e.get_macro("est_cmd").unwrap_or_default() {
        "nbreg" | "biprobit" | "xtlogit" | "xtprobit" | "ivprobit" | "heckman" | "heckprobit"
        | "heckprob" => count("k_eq").is_none(),
        "mixed" | "xtmixed" => true,
        _ => match (count("k_eq"), count("k_aux")) {
            (Some(k_eq), Some(k_aux)) if k_aux > 0.0 => equations == k_eq,
            (Some(k_eq), _) => equations >= k_eq,
            (None, k_aux) => k_aux.is_none_or(|k_aux| equations > k_aux),
        },
    }
}

/// The `mcompare()` groups of posted margins, from their stripes: equation, term, and prediction.
/// Black-box Stata 19.5: as in a new run, several terms are adjusted by prediction, contrasts
/// over all predictions.
fn replay_groups(
    stripes: &[(String, String)],
    by_prediction: bool,
) -> Vec<(String, usize, Option<String>, usize)> {
    let mut terms: Vec<Vec<&str>> = Vec::new();
    let mut groups: Vec<_> = Vec::with_capacity(stripes.len());
    for (eq, name) in stripes {
        let mut prediction = 0;
        let mut term = Vec::new();
        for part in name.split(['#', '@']) {
            match stripe_variable(part) {
                "_predict" => {
                    let digits = part.trim_end_matches(|c: char| !c.is_ascii_digit());
                    prediction = digits.parse().unwrap_or(0);
                }
                var => term.push(var),
            }
        }
        let known = terms.iter().position(|known| *known == term);
        let term = known.unwrap_or_else(|| {
            terms.push(term);
            terms.len() - 1
        });
        groups.push((eq.clone(), term, None, prediction));
    }
    if !by_prediction || terms.len() < 2 {
        groups.iter_mut().for_each(|group| group.3 = 0);
    }
    groups
}

/// Replay posted `margins` results (`e(cmd) == "margins"`, or `pwcompare`/`contrast` from
/// `margins, post`), supporting `coeflegend` / `coefl`, `level()`, `mcompare()`, and display
/// options while leaving `e()` untouched and posting `r(table)` (black-box Stata 19.5 semantics).
fn exec_margins_replay(
    session: &mut StataSession,
    model: &EstimationResult,
    e: &crate::session::ReturnStore,
    marginlist_text: &str,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    opts_raw: &str,
) -> Result<(), SessionError> {
    if !marginlist_text.trim().is_empty() || if_expr.is_some() || in_range.is_some() {
        return Err(SessionError::runtime(
            322,
            "cannot compute margins after margins",
        ));
    }
    let mut seen: HashSet<&'static str> = HashSet::new();
    let mut coeflegend = false;
    let mut level: Option<f64> = None;
    let mut cformat: Option<String> = None;
    let mut pformat: Option<String> = None;
    let mut sformat: Option<String> = None;
    let mut mcompare: Option<McompareMethod> = None;
    let mut mcompare_adjustall = false;
    let check_flag = |opt: &crate::commands::ParsedOption,
                      seen: &mut std::collections::HashSet<&'static str>,
                      key: &'static str|
     -> Result<(), SessionError> {
        if opt.arg.is_some() {
            return Err(SessionError::runtime(
                198,
                format!("option {} takes no argument", opt.raw_name),
            ));
        }
        if !seen.insert(key) {
            return Err(SessionError::runtime(
                198,
                format!("option {} specified more than once", opt.raw_name),
            ));
        }
        Ok(())
    };
    // Shortest abbreviations, black-box Stata 19.5.
    let abbreviated = [
        ("coeflegend", 5),
        ("nopvalues", 4),
        ("baselevels", 4),
        ("nobaselevels", 6),
        ("allbaselevels", 7),
        ("omitted", 4),
        ("noomitted", 6),
        ("fvlabel", 5),
        ("nofvlabel", 7),
        ("noemptycells", 7),
        ("emptycells", 5),
        ("mcompare", 5),
        ("noatlegend", 5),
    ];
    for opt in parse_options(opts_raw)? {
        let raw_n = opt.raw_name.as_str();
        let mut known = abbreviated.iter();
        let full = known.find(|(name, min)| abbreviates(raw_n, name, *min));
        let raw_n = full.map_or(raw_n, |(name, _)| name);
        let arg = opt.arg.as_deref().unwrap_or_default().trim().to_string();
        if crate::estimation::result::is_level_option(raw_n) {
            let lv = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
            if level.is_some() && (lv - DEFAULT_LEVEL_FALLBACK).abs() > 1e-9 {
                return Err(SessionError::runtime(
                    198,
                    "option level() specified more than once",
                ));
            }
            level = Some(lv);
            continue;
        }
        match raw_n {
            "coeflegend" => {
                check_flag(&opt, &mut seen, "coeflegend")?;
                coeflegend = true;
            }
            "noci" => check_flag(&opt, &mut seen, "noci")?,
            "nopvalues" => check_flag(&opt, &mut seen, "nopvalues")?,
            "baselevels" => check_flag(&opt, &mut seen, "baselevels")?,
            "nobaselevels" => check_flag(&opt, &mut seen, "nobaselevels")?,
            "allbaselevels" => check_flag(&opt, &mut seen, "allbaselevels")?,
            "omitted" => check_flag(&opt, &mut seen, "omitted")?,
            "noomitted" => check_flag(&opt, &mut seen, "noomitted")?,
            "fvlabel" => check_flag(&opt, &mut seen, "fvlabel")?,
            "nofvlabel" => {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        "option nofvlabel takes no argument",
                    ));
                }
                seen.insert("nofvlabel");
            }
            "vsquish" => check_flag(&opt, &mut seen, "vsquish")?,
            "noatlegend" if opt.arg.is_none() && !seen.contains("noatlegend") => {
                seen.insert("noatlegend");
            }
            "noemptycells" | "emptycells" if opt.arg.is_none() => {
                check_emptycells(raw_n.starts_with('n'), &mut seen)?;
            }
            "fvwrap" => {
                if !seen.insert("fvwrap") {
                    return Err(SessionError::runtime(
                        198,
                        "option fvwrap() specified more than once",
                    ));
                }
                let fw: f64 = arg
                    .parse()
                    .map_err(|_| SessionError::runtime(198, "option fvwrap() invalid"))?;
                if !fw.is_finite() || fw < 0.0 || fw.fract() != 0.0 {
                    return Err(SessionError::runtime(198, "option fvwrap() invalid"));
                }
            }
            "cformat" | "pformat" | "sformat" => {
                let key = match raw_n {
                    "cformat" => "cformat",
                    "pformat" => "pformat",
                    _ => "sformat",
                };
                if !seen.insert(key) {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {raw_n}() specified more than once"),
                    ));
                }
                if opt.arg.is_none() || arg.is_empty() {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {raw_n}() requires a format"),
                    ));
                }
                if !is_valid_numeric_stata_fmt(&arg) {
                    return Err(SessionError::runtime(
                        7,
                        format!("invalid %fmt in {raw_n}({arg})"),
                    ));
                }
                match key {
                    "cformat" => cformat = Some(arg),
                    "pformat" => pformat = Some(arg),
                    _ => sformat = Some(arg),
                }
            }
            "mcompare" => {
                if !seen.insert("mcompare") {
                    return Err(SessionError::runtime(
                        198,
                        "option mcompare() specified more than once",
                    ));
                }
                if opt.arg.is_none() {
                    return Err(SessionError::runtime(
                        198,
                        "option mcompare() requires an argument",
                    ));
                }
                let (method, adjustall) = parse_mcompare_spec(&arg)?;
                mcompare = Some(method);
                mcompare_adjustall = adjustall;
            }
            other => {
                return Err(SessionError::runtime(
                    198,
                    format!("option {other} not allowed"),
                ));
            }
        }
    }
    if (seen.contains("baselevels") || seen.contains("allbaselevels"))
        && seen.contains("nobaselevels")
    {
        return Err(SessionError::runtime(
            198,
            "options baselevels and nobaselevels may not be combined",
        ));
    }
    if seen.contains("noomitted") && seen.contains("omitted") {
        return Err(SessionError::runtime(
            198,
            "options noomitted and omitted may not be combined",
        ));
    }
    if seen.contains("noci") && seen.contains("nopvalues") {
        return Err(SessionError::runtime(
            198,
            "options noci and nopvalues may not be combined",
        ));
    }
    if session.output_enabled()
        && (cformat
            .as_deref()
            .is_some_and(|f| is_margins_short_dot_datetime_fmt(f, 9))
            || sformat
                .as_deref()
                .is_some_and(|f| is_margins_short_dot_datetime_fmt(f, 8))
            || pformat
                .as_deref()
                .is_some_and(|f| is_margins_short_dot_datetime_fmt(f, 5)))
    {
        return Err(SessionError::runtime(
            198,
            "invalid display format for margins table",
        ));
    }

    if !estpost_margins_replayable(e, &model.stripes) {
        return Err(SessionError::runtime(
            322,
            "cannot compute margins after margins",
        ));
    }

    let c_level = crate::runtime::ado_spine::confidence_level(session);
    let lv = level.unwrap_or(c_level);
    let is_pwcompare_replay = e.get_macro("cmd") == Some("pwcompare");
    let nose = e.get_matrix("V").is_none();
    let df_r = e.get_scalar("df_r").and_then(scalar_f64);
    let use_t = model.use_t_dist && df_r.is_some();
    let m = model.b.len();
    let nonestimable: Vec<bool> = e
        .get_matrix("error")
        .filter(|em| em.values.len() == m)
        .map(|em| {
            em.values
                .iter()
                .map(|cell| matches!(cell, MatrixCell::Finite(x) if *x > 0.0))
                .collect()
        })
        .unwrap_or_else(|| vec![false; m]);

    let opts = MarginsOptions {
        given: seen,
        coeflegend,
        cformat,
        pformat,
        sformat,
        nose,
        mcompare,
        mcompare_adjustall,
        ..MarginsOptions::default()
    };
    let mut names = model.stripes.iter().map(|(_, name)| name);
    let levels = TableLevels::new(
        &opts,
        e.get_macro("cmd") == Some("contrast"),
        is_pwcompare_replay,
        names.any(|name| compares_all(name)),
        lv,
        c_level,
    );
    let mut tables = run_tables(
        &Margins {
            grid: None,
            stripes: &model.stripes,
            est: &model.b,
            v: &model.v,
            nonestimable: &nonestimable,
            use_t,
            df_r,
        },
        replay_groups(&model.stripes, e.get_macro("cmd") == Some("margins")),
        &opts,
        is_pwcompare_replay,
        &levels,
        false,
    )?;
    tables.empty = model.design.factor_levels.keys().cloned().collect();
    let tests = match opts.adjusts_for_survey(session) {
        true => survey_tests(e),
        false => BTreeMap::new(),
    };
    let labels = margins_labels(e);
    let shown = session.output_enabled();
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("level", StataScalar::from_f64(lv));
    r.set_scalar("k_eform", StataScalar::from_f64(1.0));
    tables.store_groups(r);
    r.macros.extend(labels);
    r.macros.extend(tables.macros.clone());
    r.set_macro("citype", "normal");
    r.set_macro("isloco", "0");
    r.matrices.extend(tests);
    if let Some(pairs) = &tables.pairs {
        r.set_matrix("table_vs", pairs.table_vs.clone());
    }
    r.set_matrix("table", tables.table.clone());
    write_margins_output(session, &opts, &tables, lv, true);
    session.set_displayed_etable(Some(crate::session::DisplayedEtable::Margins {
        level: lv,
        shown,
        pwcompare: is_pwcompare_replay,
    }));
    Ok(())
}

fn exec_margins_inner(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let (typed, opts_raw) = split_options(rest);
    let (main_raw, weight) = extract_weight_clause_with_default(typed, WeightKind::Frequency)?;
    let (marginlist_text, if_expr, in_range) = crate::commands::extract_if_in(&main_raw)?;
    let is_second = |text: &str| -> Result<bool, SessionError> {
        Ok(
            extract_weight_clause_with_default(text, WeightKind::Frequency)?
                .1
                .is_some(),
        )
    };
    if weight.is_some()
        && (!typed.trim_start().starts_with(&marginlist_text) || is_second(&main_raw)?)
    {
        return Err(SessionError::syntax(
            "weights must follow the marginlist, once",
        ));
    }
    if let Some(active) = session.active_estimation().cloned() {
        let e = session.e_returns().clone();
        if replays_margins(&e) {
            if weight.is_some() {
                return Err(SessionError::runtime(
                    322,
                    "weights are not allowed with margins that are already posted",
                ));
            }
            return exec_margins_replay(
                session,
                &active,
                &e,
                &marginlist_text,
                if_expr.as_deref(),
                in_range.as_ref(),
                opts_raw,
            );
        }
    }
    let mut opts = parse_margins_options(opts_raw)?;
    if weight.is_some() && opts.noweights {
        return Err(SessionError::syntax(
            "weights and option noweights may not be combined",
        ));
    }
    if session.output_enabled()
        && (opts
            .cformat
            .as_deref()
            .is_some_and(|f| is_margins_short_dot_datetime_fmt(f, 9))
            || opts
                .sformat
                .as_deref()
                .is_some_and(|f| is_margins_short_dot_datetime_fmt(f, 8))
            || opts
                .pformat
                .as_deref()
                .is_some_and(|f| is_margins_short_dot_datetime_fmt(f, 5)))
    {
        return Err(SessionError::runtime(
            198,
            "invalid display format for margins table",
        ));
    }

    session.materialize_deferred_esample();
    let mut model = session
        .active_estimation()
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    settle_over(session.dataset(), &mut opts)?;
    // Black-box Stata 19.5: `use` and `drop` can take the sample away. Then only `noesample` says
    // which rows to average over, and `vce(unconditional)` has no scores.
    let lost_sample =
        || SessionError::runtime(322, "e(sample) does not identify the estimation sample");
    let n_rows = session.dataset().n_obs();
    let live = session.e_sample();
    let live = live.filter(|live| live.len() == n_rows && live.contains(&true));
    let has_sample = live.is_some();
    model.esample = live.map_or_else(|| vec![false; n_rows], <[bool]>::to_vec);
    if !has_sample && (!opts.noesample || opts.unconditional) {
        // This will fail. Unknown names in `if`, `in` and the weights come first.
        crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
        if let Some(typed) = &weight {
            let typed = crate::runtime::expr::parse_expr(&typed.expr)?;
            if n_rows > 0 {
                crate::runtime::expr::eval_expr(&typed, session, Some(0))?;
            }
        }
        if !opts.noesample {
            return Err(lost_sample());
        }
    }
    let e = session.e_returns().clone();
    let e_cmd = e.get_macro("cmd").unwrap_or(model.cmd.as_str()).to_string();
    let is_svy_est = e.get_macro("prefix") == Some("svy");
    if is_svy_est && opts.noweights && opts.unconditional {
        return Err(SessionError::runtime(
            198,
            "option noweights not allowed with vce(unconditional) after svy",
        ));
    }
    let own_weight = |typed: &WeightSpec| {
        let wexp = e.get_macro("wexp").unwrap_or("").trim_start_matches('=');
        e.get_macro("wtype") == Some(typed.kind.stata_name()) && wexp.trim() == typed.expr
    };
    opts.weight = weight.filter(|typed| is_svy_est || !own_weight(typed));
    // Black-box Stata 19.5: `vce(unconditional)` is rejected with r(322) when the active
    // estimation uses model-based VCE (e.g. ordinary `regress`, `logit`, `poisson`, `ologit`)
    // OR after commands without scores (even with `vce(robust)`/`vce(cluster)`), before touching
    // any `saving()` file.
    if opts.unconditional {
        let has_scores = !matches!(
            e_cmd.as_str(),
            "areg"
                | "prais"
                | "xtnbreg"
                | "xtpoisson"
                | "xtivreg"
                | "reghdfe"
                | "ivreg2"
                | "ivreghdfe"
                | "qreg"
        );
        if !has_scores {
            return Err(SessionError::runtime(
                322,
                format!("vce(unconditional) is not allowed after {e_cmd}"),
            ));
        }
        if e.get_macro("marginsprop").is_some_and(|m| {
            m.split_whitespace()
                .any(|t| t.eq_ignore_ascii_case("nolinearize"))
        }) {
            return Err(SessionError::runtime(
                322,
                format!("vce(unconditional) is not allowed after {e_cmd}"),
            ));
        }
        let model_vce = e.get_macro("vce").unwrap_or("").trim().to_ascii_lowercase();
        let allowed_uncond =
            is_svy_est || matches!(model_vce.as_str(), "robust" | "cluster" | "linearized");
        if !allowed_uncond {
            return Err(SessionError::runtime(
                322,
                "vce(unconditional) is not allowed with model-based VCE",
            ));
        }
        // Black-box Stata 19.5: these weights multiply the scores but not the Hessian, so the
        // standard errors depend on the unit of the weights. They are r(101) after `svy`.
        if opts.weight.is_some() {
            if is_svy_est {
                return Err(SessionError::runtime(101, "weights not allowed"));
            }
            if has_sample {
                return Err(SessionError::not_implemented(
                    "margins, vce(unconditional) with weights other than those of the model",
                ));
            }
        }
        if !has_sample {
            return Err(lost_sample());
        }
        // Black-box StataNow/SE 19.5: `noweights` with `vce(unconditional)` after an `[fw=...]`
        // model fails with r(459) when any `e(sample)` row has weight != 1 (whereas unit `[fw=1]`
        // succeeds with rc 0).
        if !opts.nose
            && opts.noweights
            && e.get_macro("wtype")
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("fweight")
        {
            let wexp = e.get_macro("wexp").unwrap_or("").trim();
            let rhs = wexp.strip_prefix('=').unwrap_or(wexp).trim();
            let has_non_unit_fw = if rhs.is_empty() {
                true
            } else if let Ok(ast) = crate::runtime::expr::parse_expr(rhs) {
                model
                    .esample
                    .iter()
                    .enumerate()
                    .filter(|(_, in_s)| **in_s)
                    .any(|(row, _)| {
                        matches!(
                            crate::runtime::expr::eval_expr(&ast, session, Some(row)),
                            Ok(crate::dataset::StataValue::Numeric(StataNum::Finite(w)))
                                if (w - 1.0).abs() > 1e-12
                        )
                    })
            } else {
                true
            };
            if has_non_unit_fw {
                return Err(SessionError::runtime(
                    459,
                    "option noweights not allowed with vce(unconditional) after fweight estimation",
                ));
            }
        }
    }
    for spec in opts.predict_specs.iter_mut().filter(|s| s.is_plain_xb()) {
        let eq = spec.outcome.as_deref();
        spec.outcome = eq.map(|eq| expression::equation(&model, eq).to_string());
    }
    if let Some(text) = &opts.expression {
        let covariates = referenced_vars(&model.design);
        let function = MarginsExpression::parse(session, &model, &covariates, text)?;
        opts.predict_specs.clone_from(&function.predictions);
        opts.function = Some(function);
    }
    let predicts = (opts.function.as_ref()).is_none_or(|f| !f.predictions.is_empty());
    // `partial(_cons)` leaves `e(partial)` empty.
    let n_partial = e.get_scalar("partial_ct").and_then(scalar_f64);
    if predicts && e_cmd == "ivreg2" && n_partial.is_some_and(|n| n > 0.0) {
        return Err(SessionError::runtime(
            322,
            "margins cannot work with its current predict() option after partial()",
        ));
    }
    // Black-box Stata 19.5: `xb()` in `expression()` finds no parameter.
    let of_parameter =
        |s: &MarginsPredictSpec| s.outcome.as_ref().is_some_and(|eq| eq.starts_with('/'));
    if e_cmd == "zinb" && opts.predict_specs.iter().any(of_parameter) {
        return Err(SessionError::runtime(303, "equation not found"));
    }
    if e_cmd != "zinb" && opts.predict_specs.iter().any(|s| s.is_equation()) {
        return Err(SessionError::not_implemented(format!(
            "margins, predict(equation()) after {e_cmd}"
        )));
    }
    let is_fracreg_het = e_cmd == "fracreg" && e.get_macro("estimator") == Some("hetprobit");
    let is_two_eq_sel = matches!(
        e_cmd.as_str(),
        "biprobit" | "heckman" | "heckprobit" | "etregress" | "zinb"
    );
    if opts.unconditional
        && !opts.nose
        && (matches!(
            e_cmd.as_str(),
            "clogit"
                | "mprobit"
                | "mixed"
                | "xtmixed"
                | "xtpcse"
                | "xtgls"
                | "xtregar"
                | "xtgee"
                | "xtlogit"
                | "xtprobit"
                | "meglm"
                | "xtmelogit"
                | "meta regress"
                | "ivprobit"
                | "cox"
        ) || is_fracreg_het
            || (e_cmd == "nbreg"
                && !(e.get_macro("dispers") == Some("mean")
                    && matches!(e.get_macro("vce"), Some("robust" | "cluster")))))
    {
        return Err(SessionError::not_implemented(format!(
            "margins, vce(unconditional) after {e_cmd}"
        )));
    }
    if e_cmd == "ologit" || e_cmd == "oprobit" {
        return exec_ordered_margins(
            session,
            rest,
            &model,
            &e,
            &opts,
            &marginlist_text,
            if_expr.as_deref(),
            in_range.as_ref(),
        );
    }
    if e_cmd == "mlogit" || e_cmd == "mprobit" {
        return exec_mlogit_margins(
            session,
            rest,
            &model,
            &e,
            &opts,
            &marginlist_text,
            if_expr.as_deref(),
            in_range.as_ref(),
        );
    }
    let cmd2 = e.get_macro("cmd2").unwrap_or("meglm");
    if e_cmd == "meglm" && !matches!(cmd2, "melogit" | "mepoisson" | "menbreg") {
        return Err(SessionError::not_implemented(format!(
            "standalone margins after {cmd2}"
        )));
    }
    if e_cmd == "xtgee"
        && e.get_macro("denom")
            .is_some_and(|d| !d.trim().is_empty() && d.trim() != "1")
    {
        return Err(SessionError::not_implemented(
            "standalone margins after xtgee with binomial denominator",
        ));
    }
    // `xtivreg, fd` predicts differences; `streg, ancillary()` and `strata()` model `ln_p` too.
    let has_model_of_ln_p = matches!(e_cmd.as_str(), "weibull" | "ereg")
        && (model.stripes.iter()).any(|(eq, _)| eq != "_t" && !eq.starts_with('/'));
    if !supports_standalone_margins(&e_cmd, model.prediction_link)
        || (e_cmd == "xtivreg" && e.get_macro("model") == Some("fd"))
        || has_model_of_ln_p
    {
        return Err(SessionError::not_implemented(format!(
            "standalone margins after this {e_cmd} model"
        )));
    }
    if e_cmd == "cox" && e.get_macro("texp").is_some() {
        return Err(SessionError::not_implemented(
            "standalone margins after stcox with tvc()",
        ));
    }
    if e_cmd == "ppmlhdfe"
        && (!model.absorbed_fe.is_empty()
            || e.get_macro("absvars")
                .is_some_and(|a| !a.is_empty() && a != "_cons"))
    {
        return Err(SessionError::not_implemented(
            "standalone margins after ppmlhdfe with absorb()",
        ));
    }
    let is_filtered = opts.noesample || if_expr.is_some() || in_range.is_some();
    let weights = AveragingWeights::new(session, &opts, &e, is_filtered)?;
    let wtype_str = weights.kind.clone();
    // With `noweights` too: the Hessian has them.
    if opts.unconditional && !opts.nose && !is_svy_est && e.get_macro("wtype") == Some("iweight") {
        return Err(SessionError::not_implemented(
            "margins, vce(unconditional) after iweight estimation",
        ));
    }
    let is_fweight = wtype_str == "fweight";
    let mut design = model.design.clone();
    let allows_extra_params = matches!(
        e_cmd.as_str(),
        "nbreg"
            | "xtnbreg"
            | "xtpoisson"
            | "tobit"
            | "heckprobit"
            | "mixed"
            | "xtmixed"
            | "xtlogit"
            | "xtprobit"
            | "meglm"
            | "xtmelogit"
            | "meta meregress"
            | "ivprobit"
            | "weibull"
    ) || (e_cmd == "xtreg" && e.get_macro("model") == Some("ml"));
    let (p_eq1, p_eq2, sel_eq1_name, sel_eq2_name) = if is_fracreg_het {
        let first_eq = design
            .columns
            .first()
            .map(|c| c.stripe.0.clone())
            .unwrap_or_default();
        let n1 = design
            .columns
            .iter()
            .take_while(|c| c.stripe.0 == first_eq)
            .count();
        (
            n1,
            design.columns.len().saturating_sub(n1),
            first_eq,
            String::new(),
        )
    } else if is_two_eq_sel {
        let first_eq = design
            .columns
            .first()
            .map(|c| c.stripe.0.clone())
            .unwrap_or_default();
        let n1 = design
            .columns
            .iter()
            .take_while(|c| c.stripe.0 == first_eq && !c.stripe.0.starts_with('/'))
            .count();
        let second_eq = design
            .columns
            .get(n1)
            .map(|c| c.stripe.0.clone())
            .unwrap_or_default();
        let n2 = design
            .columns
            .iter()
            .skip(n1)
            .take_while(|c| c.stripe.0 == second_eq && !c.stripe.0.starts_with('/'))
            .count();
        if n1 + n2 < design.columns.len() {
            design.columns.truncate(n1 + n2);
            design.aliases = None;
        }
        (n1, n2, first_eq, second_eq)
    } else if allows_extra_params {
        let eq1_len = if matches!(e_cmd.as_str(), "mixed" | "xtmixed")
            && let Some(kr) = e.get_scalar("k_r").and_then(scalar_f64)
            && kr >= 0.0
            && (kr.round() as usize) < design.columns.len()
        {
            design.columns.len() - (kr.round() as usize)
        } else if matches!(e_cmd.as_str(), "meglm" | "xtmelogit")
            && let Some(ka) = e.get_scalar("k_aux").and_then(scalar_f64)
            && ka >= 0.0
            && (ka.round() as usize) < design.columns.len()
        {
            design.columns.len() - (ka.round() as usize)
        } else {
            let first_eq = design
                .columns
                .first()
                .map(|c| c.stripe.0.clone())
                .unwrap_or_default();
            design
                .columns
                .iter()
                .take_while(|c| {
                    c.stripe.0 == first_eq
                        && !c.stripe.0.starts_with('/')
                        && !c.stripe.1.starts_with('/')
                })
                .count()
        };
        if eq1_len < design.columns.len() {
            design.columns.truncate(eq1_len);
            design.aliases = None;
        }
        (design.columns.len(), 0, String::new(), String::new())
    } else {
        (design.columns.len(), 0, String::new(), String::new())
    };
    let is_heck_twostep = e_cmd == "heckman" && e.get_macro("method") == Some("two-step");
    if is_fracreg_het {
        if design.columns.len() != model.b.len() || p_eq1 == 0 || p_eq1 >= model.b.len() {
            return Err(SessionError::runtime(
                459,
                "estimation design does not match e(b)",
            ));
        }
    } else if is_two_eq_sel {
        let k_aux = e.get_scalar("k_aux").and_then(scalar_f64);
        let expected_aux = match (e_cmd.as_str(), k_aux) {
            ("heckman", _) if !is_heck_twostep => 2,
            ("etregress", Some(k_aux)) => k_aux as usize,
            _ => 1,
        };
        if p_eq1 == 0 || p_eq2 == 0 || p_eq1 + p_eq2 + expected_aux != model.b.len() {
            return Err(SessionError::runtime(
                459,
                "estimation design does not match e(b)",
            ));
        }
    } else if (!allows_extra_params && p_eq1 != model.b.len())
        || (allows_extra_params && (p_eq1 == 0 || p_eq1 > model.b.len()))
    {
        return Err(SessionError::runtime(
            459,
            "estimation design does not match e(b)",
        ));
    }
    let tobit_sigma: Option<f64> = if e_cmd == "tobit" && p_eq1 < model.b.len() {
        let var_e = model.b[p_eq1];
        (var_e.is_finite() && var_e > 0.0).then(|| var_e.sqrt())
    } else {
        None
    };
    let xt_re_sigma_u: Option<f64> =
        if matches!(e_cmd.as_str(), "xtlogit" | "xtprobit") && p_eq1 < model.b.len() {
            let lnsig2u = model.b[p_eq1];
            lnsig2u.is_finite().then(|| (0.5 * lnsig2u).exp())
        } else {
            None
        };
    let melogit_re_info: Option<(f64, ReAncKind)> = if cmd2 == "melogit" {
        let k_r = e
            .get_scalar("k_r")
            .and_then(scalar_f64)
            .unwrap_or(0.0)
            .round() as usize;
        let ivars_cnt = e
            .get_macro("ivars")
            .map(|s| s.split_whitespace().count())
            .unwrap_or(0);
        let is_single_re_intercept = k_r == 1
            && ivars_cnt == 1
            && p_eq1 + 1 == model.b.len()
            && model
                .stripes
                .get(p_eq1)
                .is_some_and(|(_, col)| col.starts_with("var(_cons["));
        if is_single_re_intercept {
            let raw = model.b[p_eq1];
            raw.is_finite()
                .then(|| (raw.max(0.0).sqrt(), ReAncKind::Var))
        } else {
            None
        }
    } else {
        None
    };
    let melogit_has_re =
        e_cmd == "meglm" && e.get_scalar("k_r").and_then(scalar_f64).unwrap_or(0.0) > 0.0;
    let n_rows = session.dataset().n_obs();
    if model.esample.len() != n_rows {
        return Err(SessionError::runtime(
            459,
            "data have changed since estimation",
        ));
    }
    let level = opts
        .level
        .unwrap_or_else(|| crate::runtime::ado_spine::confidence_level(session));
    let zinb_probit = e.get_macro("inflate") == Some("probit");
    let link_response = if is_fracreg_het {
        Response::HetProbitCm
    } else if e_cmd == "zinb" {
        zinb_prediction(None, "", zinb_probit)?.0
    } else if e_cmd == "biprobit" {
        Response::BvnProb { s1: 1.0, s2: 1.0 }
    } else if matches!(e_cmd.as_str(), "heckman" | "etregress") {
        Response::Eq1Linear
    } else if e_cmd == "heckprobit" {
        Response::Eq1Probit
    } else if e_cmd == "cox" {
        Response::PoissonExp
    } else {
        match model.prediction_link {
            PredictionLink::Linear => Response::Linear,
            PredictionLink::Probit => Response::Probit,
            PredictionLink::Logistic => Response::Logistic,
            PredictionLink::PoissonExp => Response::PoissonExp,
            PredictionLink::Unsupported => {
                return Err(SessionError::not_implemented(format!(
                    "standalone margins after {e_cmd}"
                )));
            }
        }
    };
    // Validate EVERY `predict(...)` spec against the fitted single-equation estimator
    // (black-box Stata 19.5: interior empty `predict()` is r(198), `outcome()` on ML models is
    // r(303) and on linear models is r(198), `predict(n)` on logit/probit is r(322), and
    // `predict(ir)` suppresses `exposure()`/`offset()` for prediction evaluation ONLY — never for
    // the estimation scores/Hessian used by `vce(unconditional)`).
    let normalized_preds = normalize_predict_specs(&opts, true)?;
    let is_ml_single_eq = matches!(
        e_cmd.as_str(),
        "logit"
            | "logistic"
            | "probit"
            | "poisson"
            | "ppmlhdfe"
            | "glm"
            | "nbreg"
            | "xtnbreg"
            | "xtpoisson"
            | "tobit"
            | "clogit"
            | "heckprobit"
            | "xtlogit"
            | "xtprobit"
            | "xtgee"
            | "meglm"
            | "xtmelogit"
            | "fracreg"
            | "ivprobit"
            | "biprobit"
            | "heckman"
            | "zinb"
    );
    let model_n_quad: usize = e
        .get_scalar("n_quad")
        .and_then(scalar_f64)
        .or_else(|| {
            e.get_macro("n_quad")
                .and_then(|s| s.split_whitespace().next())
                .and_then(|tok| tok.parse::<f64>().ok())
        })
        .map_or_else(
            || if e_cmd == "meglm" { 7 } else { 12 },
            |q| (q.round() as usize).max(2),
        );
    let xt_count_normal = e_cmd == "xtpoisson" && e.get_macro("distrib") == Some("Gaussian");
    let resolve_single_eq_predict = |st: Option<&str>| -> Result<(Response, bool), SessionError> {
        if is_fracreg_het {
            return match st {
                None | Some("cm") => Ok((Response::HetProbitCm, true)),
                Some("xb") => Ok((Response::HetProbitXb, true)),
                Some("sigma") => Ok((Response::HetProbitSigma, true)),
                Some(other) => Err(SessionError::runtime(
                    198,
                    format!("option {other} not allowed"),
                )),
            };
        }
        match (e_cmd.as_str(), st) {
            ("zinb", _) => zinb_prediction(st, &sel_eq1_name, zinb_probit),
            ("xtlogit", None | Some("pr" | "p")) => {
                let sigma_u = xt_re_sigma_u.ok_or_else(|| {
                    SessionError::runtime(459, "xtlogit random-effects parameter missing in e(b)")
                })?;
                Ok((
                    Response::ReLogitPr {
                        sigma_u,
                        anc_kind: ReAncKind::LogVar,
                        n_quad: model_n_quad,
                    },
                    true,
                ))
            }
            ("xtlogit", Some("pu0")) => Ok((Response::Logistic, true)),
            ("xtlogit", Some("xb")) => Ok((Response::Linear, true)),
            ("xtprobit", None | Some("pr" | "p")) => {
                let sigma_u = xt_re_sigma_u.ok_or_else(|| {
                    SessionError::runtime(459, "xtprobit random-effects parameter missing in e(b)")
                })?;
                Ok((
                    Response::ReProbitPr {
                        sigma_u,
                        n_quad: model_n_quad,
                    },
                    true,
                ))
            }
            ("xtprobit", Some("pu0")) => Ok((Response::Probit, true)),
            ("xtprobit", Some("xb")) => Ok((Response::Linear, true)),
            ("xtpoisson", None | Some("n")) if xt_count_normal => {
                let half_var = 0.5 * model.b[p_eq1].exp();
                let mean = Response::ShiftedExp {
                    shift: half_var,
                    anc: [half_var, 0.0],
                };
                Ok((mean, true))
            }
            ("xtnbreg" | "xtpoisson", None | Some("xb")) => Ok((Response::Linear, true)),
            ("xtnbreg", Some(stat @ ("nu0" | "iru0"))) if p_eq1 + 2 == model.b.len() => {
                let (r, s) = (model.b[p_eq1].exp(), model.b[p_eq1 + 1].exp());
                let mean = Response::ShiftedExp {
                    shift: (s / (r - 1.0)).ln(),
                    anc: [-r / (r - 1.0), 1.0],
                };
                Ok((mean, stat == "nu0"))
            }
            ("xtnbreg" | "xtpoisson", Some(stat @ ("nu0" | "iru0"))) => {
                Ok((Response::PoissonExp, stat == "nu0"))
            }
            ("xtnbreg" | "xtpoisson", Some("stdp")) => Err(SessionError::runtime(
                498,
                "prediction is a function of possibly stochastic quantities other than e(b)",
            )),
            ("meglm", Some(stat @ ("pr" | "p"))) if cmd2 != "melogit" => Err(
                SessionError::runtime(198, format!("option {stat} not allowed")),
            ),
            ("meglm", Some("reffects")) => Err(SessionError::runtime(
                322,
                "predict option reffects not appropriate with margins",
            )),
            ("meglm", None | Some("mu" | "pr" | "p")) => {
                if !melogit_has_re {
                    Ok((link_response, true))
                } else if let Some((sigma_u, anc_kind)) = melogit_re_info {
                    Ok((
                        Response::ReLogitPr {
                            sigma_u,
                            anc_kind,
                            n_quad: model_n_quad,
                        },
                        true,
                    ))
                } else {
                    Ok((Response::RandomMean, true))
                }
            }
            ("meglm", Some("fixedonly")) => Ok((link_response, true)),
            ("meglm", Some("xb" | "eta")) => Ok((Response::Linear, true)),
            ("xtmelogit", None | Some("xb")) => Ok((Response::Linear, true)),
            ("xtmelogit", Some("mu")) => Err(SessionError::runtime(
                498,
                "prediction is a function of possibly stochastic quantities other than e(b)",
            )),
            ("xtmelogit", Some("fixedonly")) => Ok((Response::Logistic, true)),
            ("mixed" | "xtmixed", None | Some("xb")) => Ok((Response::Linear, true)),
            (
                "mixed" | "xtmixed" | "meta meregress",
                Some("fitted" | "stdp" | "reffects" | "reses" | "residuals" | "rstandard"),
            )
            | (
                "regress",
                Some(
                    "stdp" | "stdf" | "stdr" | "residuals" | "rst" | "rstandard" | "rstudent"
                    | "cooksd" | "leverage" | "hat" | "welsch" | "covratio" | "dfits" | "score"
                    | "scores",
                ),
            )
            | ("prais", Some("stdp" | "residuals"))
            | ("poisson", Some("stdp" | "score" | "scores")) => Err(SessionError::runtime(
                498,
                "prediction is a function of possibly stochastic quantities other than e(b)",
            )),
            ("xtpcse" | "xtgls", None | Some("xb")) => Ok((Response::Linear, true)),
            ("xtgls", Some("stdp")) => Err(SessionError::runtime(
                498,
                "prediction is a function of possibly stochastic quantities other than e(b)",
            )),
            ("xtregar", None | Some("xb")) => Ok((Response::Linear, true)),
            ("xtregar", Some("ue" | "u" | "e")) => Err(SessionError::runtime(
                322,
                format!(
                    "predict({}) not supported by margins after xtregar",
                    st.unwrap_or("")
                ),
            )),
            ("xtgee", None | Some("mu")) => Ok((link_response, true)),
            ("xtgee", Some("rate")) => Ok((link_response, false)),
            ("xtgee", Some("xb")) => Ok((Response::Linear, true)),
            ("fracreg", None | Some("cm")) => Ok((link_response, true)),
            ("fracreg", Some("xb")) => Ok((Response::Linear, true)),
            ("meta regress", None | Some("xb" | "fitted")) => Ok((Response::Linear, true)),
            ("meta meregress", None | Some("xb")) => Ok((Response::Linear, true)),
            ("ivprobit", None | Some("xb")) => Ok((Response::Linear, true)),
            ("ivprobit", Some("pr" | "p" | "pr_asf")) => {
                if e.get_macro("method") == Some("twostep") {
                    Err(SessionError::runtime(198, "option pr not allowed"))
                } else if opts.atmeans {
                    Err(SessionError::not_implemented(
                        "margins, predict(pr) atmeans after ivprobit",
                    ))
                } else if opts.noesample {
                    Err(SessionError::not_implemented(
                        "margins, predict(pr) noesample after ivprobit",
                    ))
                } else {
                    Ok((Response::IvprobitAsf, true))
                }
            }
            ("ivprobit", Some("pr_fixedasf" | "pr_structural")) => {
                if e.get_macro("method") == Some("twostep") {
                    Err(SessionError::runtime(198, "option pr not allowed"))
                } else {
                    Ok((Response::Probit, true))
                }
            }
            ("biprobit", None | Some("p11")) => Ok((Response::BvnProb { s1: 1.0, s2: 1.0 }, true)),
            ("biprobit", Some("p10")) => Ok((Response::BvnProb { s1: 1.0, s2: -1.0 }, true)),
            ("biprobit", Some("p01")) => Ok((Response::BvnProb { s1: -1.0, s2: 1.0 }, true)),
            ("biprobit", Some("p00")) => Ok((Response::BvnProb { s1: -1.0, s2: -1.0 }, true)),
            ("biprobit", Some("pmarg1")) => Ok((Response::Eq1Probit, true)),
            ("biprobit", Some("pmarg2")) => Ok((Response::Eq2Probit, true)),
            ("biprobit", Some("pcond1")) => Ok((Response::BvnCond { cond_on_eq2: true }, true)),
            ("biprobit", Some("pcond2")) => Ok((Response::BvnCond { cond_on_eq2: false }, true)),
            ("biprobit", Some("xb1" | "xb")) => Ok((Response::Eq1Linear, true)),
            ("biprobit", Some("xb2")) => Ok((Response::Eq2Linear, true)),
            ("heckman", None | Some("xb")) => Ok((Response::Eq1Linear, true)),
            ("heckman", Some("ycond")) => {
                if is_heck_twostep {
                    Err(SessionError::runtime(
                        322,
                        "predict(ycond) not supported by margins after heckman, twostep",
                    ))
                } else {
                    Ok((Response::HeckmanYcond, true))
                }
            }
            ("heckman", Some("yexpected")) => {
                if is_heck_twostep {
                    Err(SessionError::runtime(
                        322,
                        "predict(yexpected) not supported by margins after heckman, twostep",
                    ))
                } else {
                    Ok((Response::HeckmanYexpected, true))
                }
            }
            ("heckman", Some("psel")) => Ok((Response::Eq2Probit, true)),
            ("heckman", Some("mills")) => Ok((Response::HeckmanMills, true)),
            ("heckman", Some("xbsel")) => Ok((Response::Eq2Linear, true)),
            ("etregress", None | Some("xb")) => Ok((Response::Eq1Linear, true)),
            ("etregress", Some("ptrt")) => Ok((Response::Eq2Probit, true)),
            ("etregress", Some("xbtrt")) => Ok((Response::Eq2Linear, true)),
            ("weibull" | "ereg", None | Some("median" | "mean")) => {
                let ln_p = model.b.get(p_eq1).copied().unwrap_or(0.0);
                let is_hazard = e.get_macro("frm2") == Some("hazard");
                let time = Response::survival_time(ln_p, is_hazard, st == Some("mean"));
                Ok((time, true))
            }
            ("weibull" | "ereg", Some("xb")) => Ok((Response::Linear, true)),
            // Black-box Stata 19.5: `cte` is no option of `predict` after a two-step fit.
            ("etregress", Some(stat @ ("yctrt" | "ycntrt" | "cte")))
                if e.get_macro("method") == Some("twostep") =>
            {
                let rc = if stat == "cte" { 198 } else { 322 };
                let message =
                    format!("predict({stat}) not allowed by margins after a two-step fit");
                Err(SessionError::runtime(rc, message))
            }
            ("etregress", Some(stat @ ("yctrt" | "ycntrt" | "cte"))) if opts.function.is_none() => {
                let response = Response::Treated {
                    effect: stat == "cte",
                    is_treated: stat == "yctrt",
                };
                Ok((response, true))
            }
            ("etregress", Some("yctrt" | "ycntrt" | "cte")) | ("weibull" | "ereg", Some("hr")) => {
                Err(SessionError::not_implemented(format!(
                    "margins, predict({}) after {e_cmd}",
                    st.unwrap_or("")
                )))
            }
            ("heckprobit", None | Some("pmarg")) => Ok((Response::Eq1Probit, true)),
            ("heckprobit", Some("p11")) => Ok((Response::BvnProb { s1: 1.0, s2: 1.0 }, true)),
            ("heckprobit", Some("p10")) => Ok((Response::BvnProb { s1: 1.0, s2: -1.0 }, true)),
            ("heckprobit", Some("p01")) => Ok((Response::BvnProb { s1: -1.0, s2: 1.0 }, true)),
            ("heckprobit", Some("p00")) => Ok((Response::BvnProb { s1: -1.0, s2: -1.0 }, true)),
            ("heckprobit", Some("psel")) => Ok((Response::Eq2Probit, true)),
            ("heckprobit", Some("pcond")) => Ok((Response::BvnCond { cond_on_eq2: true }, true)),
            ("heckprobit", Some("xb")) => Ok((Response::Eq1Linear, true)),
            ("heckprobit", Some("xbsel")) => Ok((Response::Eq2Linear, true)),
            (_, None) => Ok((link_response, true)),
            (
                "regress" | "anova" | "areg" | "reghdfe" | "rreg" | "qreg" | "xtreg" | "ivregress"
                | "ivreg" | "ivreg2" | "ivreghdfe" | "newey" | "prais" | "xtivreg",
                Some("xb"),
            ) => Ok((Response::Linear, true)),
            ("logit" | "logistic" | "probit", Some("pr" | "p")) => Ok((link_response, true)),
            ("logit" | "logistic" | "probit", Some("xb")) => Ok((Response::Linear, true)),
            ("clogit", Some("pu0")) => Ok((Response::Logistic, true)),
            ("clogit", Some("xb")) => Ok((Response::Linear, true)),
            ("logit" | "logistic", Some("n")) => Err(SessionError::runtime(
                322,
                format!("predict(n) not supported by margins after {e_cmd}"),
            )),
            ("probit", Some("n")) => Err(SessionError::runtime(
                198,
                "option n not allowed".to_string(),
            )),
            ("poisson" | "ppmlhdfe" | "nbreg", Some("n")) => Ok((Response::PoissonExp, true)),
            ("poisson" | "ppmlhdfe" | "nbreg", Some("ir")) => Ok((Response::PoissonExp, false)),
            ("poisson" | "ppmlhdfe" | "nbreg", Some("xb")) => Ok((Response::Linear, true)),
            ("tobit", Some("xb")) => Ok((Response::Linear, true)),
            ("tobit", Some(expr)) if is_tobit_predict_expr(expr) => {
                let sigma = tobit_sigma.ok_or_else(|| {
                    SessionError::runtime(459, "tobit variance parameter missing in e(b)")
                })?;
                Ok((parse_tobit_predict_response(expr, sigma)?, true))
            }
            ("glm", Some("mu")) => Ok((link_response, true)),
            ("glm", Some("xb" | "eta")) => Ok((Response::Linear, true)),
            ("cox", Some("hr" | "nohr")) => Ok((Response::PoissonExp, true)),
            ("cox", Some("xb")) => Ok((Response::Linear, true)),
            ("cox", Some("stdp" | "basesurv" | "basechazard")) => Err(SessionError::runtime(
                498,
                "prediction is a function of possibly stochastic quantities other than e(b)",
            )),
            ("cox", Some("basehc" | "mgale" | "csnell" | "deviance" | "scores" | "esr")) => {
                Err(SessionError::runtime(
                    322,
                    format!(
                        "predict({}) not supported by margins after cox",
                        st.unwrap_or("")
                    ),
                ))
            }
            (_, Some(other)) => Err(SessionError::runtime(
                198,
                format!("option {other} not allowed"),
            )),
        }
    };
    // Black-box StataNow/SE 19.5: on `logit`/`logistic`, `predict(n)` returns r(322) taking
    // precedence over `predict(ir)`'s r(198) when both appear; on `probit`, `predict(n)` returns
    // r(198).
    if matches!(e_cmd.as_str(), "logit" | "logistic")
        && normalized_preds
            .iter()
            .any(|s| s.outcome.is_none() && s.stat.as_deref() == Some("n"))
    {
        return Err(SessionError::runtime(
            322,
            format!("predict(n) not supported by margins after {e_cmd}"),
        ));
    }
    let mut target_preds: Vec<(Response, bool)> = Vec::with_capacity(normalized_preds.len());
    for spec in &normalized_preds {
        if matches!(spec.stat.as_deref(), Some("ue" | "u" | "e"))
            || (matches!(spec.stat.as_deref(), Some("reffects" | "residuals"))
                && e_cmd == "xtregar")
        {
            if matches!(e_cmd.as_str(), "xtregar" | "xtivreg") {
                return Err(SessionError::runtime(
                    322,
                    format!(
                        "predict({}) not supported by margins after {e_cmd}",
                        spec.stat.as_deref().unwrap_or("")
                    ),
                ));
            }
            return Err(SessionError::runtime(
                198,
                format!(
                    "option {} not allowed in predict()",
                    spec.stat.as_deref().unwrap_or("")
                ),
            ));
        }
        if let Some(ref ov) = spec.outcome {
            if e_cmd == "zinb" && !spec.explicit_pr_with_outcome {
                let equation = format!("equation({ov})");
                target_preds.push(resolve_single_eq_predict(Some(&equation))?);
                continue;
            }
            if is_ml_single_eq {
                // Black-box StataNow/SE 19.5: on single-eq ML estimators (`logit`, `probit`,
                // `poisson`, ...), empty `outcome()` and equation `#1` (`outcome(#1)`) exist on
                // the single equation: with explicit `pr` they fail with r(198), and otherwise
                // (`outcome(#1)`, `xb outcome(#1)`, `outcome()`) they evaluate `xb` (rc 0). Any
                // other non-empty equation (`#0`, `#2`, `0`, `1`, `2`, ...) fails with r(303)
                // even when combined with `pr`.
                let is_eq1 = ov.is_empty() || ov == "#1";
                if !is_eq1 {
                    return Err(SessionError::runtime(
                        303,
                        format!("equation {ov} not found"),
                    ));
                }
                if spec.explicit_pr_with_outcome {
                    return Err(SessionError::runtime(
                        198,
                        format!("option outcome() not allowed with predict(pr) after {e_cmd}"),
                    ));
                }
                target_preds.push((Response::Linear, !spec.nooffset));
                continue;
            }
            return Err(SessionError::runtime(
                198,
                format!("option outcome() not allowed after {e_cmd}"),
            ));
        }
        // Black-box Stata 19.5: `xb equation(/lnalpha)` is refused, `equation(/lnalpha)` is not.
        if spec.is_xb_of_equation() && spec.raw_arg.contains('/') {
            return Err(SessionError::runtime(303, "equation not found"));
        }
        if spec.nooffset
            && (matches!(e_cmd.as_str(), "xtregar" | "xtivreg")
                || (e_cmd == "etregress" && spec.stat.as_deref() != Some("xb")))
        {
            return Err(SessionError::runtime(198, "option nooffset not allowed"));
        }
        let default_stat = spec.stat.is_none() && (spec.nooffset || opts.own_predict);
        if default_stat
            && matches!(e_cmd.as_str(), "xtlogit" | "xtprobit" | "xtpoisson")
            && (spec.nooffset || e.get_macro("model") != Some("fe"))
        {
            // Black-box Stata 19.5: `margins, predict(nooffset)` after the random-effects panel
            // models is the default statistic of `predict`, which is `xb`.
            target_preds.push((Response::Linear, !spec.nooffset));
        } else if default_stat
            && opts.own_predict
            && matches!(e_cmd.as_str(), "xtlogit" | "clogit" | "xtmelogit")
        {
            let rc = if e_cmd == "xtmelogit" { 498 } else { 322 };
            return Err(SessionError::runtime(
                rc,
                format!("prediction is not a function of possibly fixed effects after {e_cmd}"),
            ));
        } else {
            let (resp, use_off) = resolve_single_eq_predict(spec.stat.as_deref())?;
            target_preds.push((resp, use_off && !spec.nooffset));
        }
    }
    if target_preds.is_empty() {
        target_preds.push(resolve_single_eq_predict(None)?);
    }
    let response = target_preds[0].0;
    let est_offset = parse_model_offset(&e);
    // Black-box Stata 19.5: multilevel models with random effects keep the offset here, or take that
    // of the first row of the data, and so does `expression()` without random effects.
    let keeps_offset = |spec: &MarginsPredictSpec| {
        let is_xb = spec.stat.as_deref() == Some("xb");
        let is_usual = !is_xb || !melogit_has_re && !opts.own_predict;
        spec.nooffset && (spec.outcome.is_some() || !is_usual)
    };
    if e_cmd == "meglm" && est_offset.is_some() && normalized_preds.iter().any(keeps_offset) {
        return Err(SessionError::not_implemented(
            "margins, predict(xb nooffset) after a multilevel model with an offset",
        ));
    }
    let active_offset = if target_preds.iter().any(|(_, use_off)| *use_off) {
        est_offset.clone()
    } else {
        None
    };
    let active_offset2: Option<String> = if (is_fracreg_het || is_two_eq_sel)
        && (e_cmd == "zinb" || target_preds.iter().any(|(_, use_off)| *use_off))
    {
        e.get_macro("offset2")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    } else {
        None
    };
    // Black-box Stata 19.5: `margins` uses t-distribution df when `df(#)` is specified, or for
    // `regress`, `areg`, `tobit` (`xb`), any `e(df_r)` with explicit `predict(xb)`, and any
    // `svy:` model (`e(prefix) == "svy"`); `df(.)` explicitly forces normal (z) inference with
    // missing `r(df_r)`. Below version 13 only `df(#)` and `svy:` models lead to a t distribution.
    let is_svy = e.get_macro("prefix").is_some_and(|p| p == "svy");
    let tobit_uses_t = e_cmd == "tobit" && target_preds.iter().all(|(r, _)| *r == Response::Linear);
    let explicit_xb_uses_t = normalized_preds
        .iter()
        .all(|s| s.stat.as_deref() == Some("xb"));
    let has_own_program = e.get_macro(posted::OWN_LABEL).is_some();
    let (mut use_t, mut df_r) = match opts.df {
        // Black-box Stata 19.5: `svy` results keep the design degrees of freedom.
        DfOption::ForceNormal if !is_svy || opts.nose => (false, None),
        DfOption::Finite(d) if !is_svy || opts.nose => (true, Some(d)),
        _ => {
            let uses_t = (is_svy && !opts.nose)
                || session.version_num() >= 13.0
                    && opts.function.is_none()
                    && (matches!(e_cmd.as_str(), "regress" | "anova" | "areg") && !has_own_program
                        || tobit_uses_t
                        || explicit_xb_uses_t);
            let df = e.get_scalar("df_r").and_then(scalar_f64);
            let df = df.or_else(|| e.macro_number("df_r"));
            check_survey_df_r(&e, opts.nose)?;
            (uses_t && df.is_some(), df.filter(|_| uses_t))
        }
    };

    // Covariates (model order) and factor information. Keep any offset/exposure variable OUT of
    // `covariates` so `r(at)`, `atmeans`, and `dydx(*)` only operate on model covariates while
    // every observation retains its own offset (matching black-box Stata 19.5 `mean_i g(xbar'b + off_i)`).
    let marked_design = mark_numbers(Cow::Borrowed(&design), &design);
    let covariates = referenced_vars(&marked_design);
    let eq2_vars: BTreeSet<String> = if is_two_eq_sel {
        let mut d2 = marked_design.clone().into_owned();
        d2.columns = d2.columns.split_off(p_eq1);
        referenced_vars(&d2).into_iter().collect()
    } else {
        BTreeSet::new()
    };
    let sel_eq2_only_sample = matches!(e_cmd.as_str(), "heckman" | "heckprobit")
        && target_preds
            .iter()
            .all(|(r, _)| matches!(r, Response::Eq2Probit | Response::Eq2Linear));
    let factors = factor_info(&design);
    let factor_names: Vec<String> = factors.iter().map(|(v, _, _)| v.clone()).collect();
    let factor_of = |name: &str| factors.iter().find(|(v, _, _)| v == name);
    let is_random_mean = |(resp, _): &(Response, bool)| *resp == Response::RandomMean;
    let random_part = if target_preds.iter().any(is_random_mean) {
        let n_quad = Some(model_n_quad).filter(|_| cmd2 == "melogit");
        let b = (&*model.stripes, &*model.b);
        Some(RandomPart::new(session, b, p_eq1, n_quad, &design)?)
    } else {
        None
    };

    // Black-box Stata 19.5: a prediction after these needs data that are `stset`, unless it is the
    // linear one of `stcox`. An `expression()` need not have any.
    let is_xb = |(response, _): &(Response, bool)| matches!(response, Response::Linear);
    let function = opts.function.as_ref();
    let predicts = function.is_none_or(|f| !f.predictions.is_empty());
    let needs_st = matches!(e_cmd.as_str(), "weibull" | "ereg")
        || (e_cmd == "cox" && !target_preds.iter().all(is_xb));
    let st_version = session.dataset().characteristic("_dta", "st_ver");
    if predicts && needs_st && st_version.is_none() {
        return Err(SessionError::runtime(119, "data not st"));
    }

    // Sample rows with complete covariates (plus optional `subpop(...)` restriction).
    let if_in =
        crate::commands::eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    // Black-box StataNow/SE 19.5: without `noesample`, `vce(unconditional)` requires `if`/`in` to
    // cover the entire `e(sample)` (subsetting `e(sample)` returns r(459) before touching
    // `saving()`; use `subpop()` or `noesample`).
    if opts.unconditional
        && !opts.nose
        && !opts.noesample
        && model
            .esample
            .iter()
            .enumerate()
            .any(|(row, &in_s)| in_s && !if_in.contains(row))
    {
        return Err(SessionError::runtime(
            459,
            "vce(unconditional) requires margins over the estimation sample; use subpop()",
        ));
    }
    // Without `subpop()` every observation counts.
    let mut subpop: Option<Vec<bool>> = None;
    if let Some(subpop_raw) = opts.subpop.as_deref() {
        let (sp_var_raw, sp_if, sp_in) = crate::commands::extract_if_in(subpop_raw)?;
        let in_subpop = subpop.insert(crate::commands::eval_row_mask(
            session,
            sp_if.as_deref(),
            sp_in.as_ref(),
        )?);
        let sp_var = sp_var_raw.trim();
        if !sp_var.is_empty() {
            let var = session.dataset().variable(sp_var).ok_or_else(|| {
                SessionError::runtime(111, format!("variable {sp_var} not found"))
            })?;
            for (r, m_slot) in in_subpop.iter_mut().enumerate() {
                if *m_slot {
                    *m_slot = matches!(
                        var.data().get_num(r),
                        Some(StataNum::Finite(v)) if v != 0.0
                    );
                }
            }
        }
    }
    let in_subpop = |row: usize| subpop.as_ref().is_none_or(|subpop| subpop[row]);
    let mut over_vars = opts.over.clone();
    over_vars.retain(|v| !v.is_empty());
    // Black-box Stata 19.5: validate over() variables exist (`r(111)`) and are numeric (`r(109)`).
    for ov in &over_vars {
        let var = session
            .dataset()
            .variable(ov)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {ov} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::runtime(109, format!("{ov}: type mismatch")));
        }
    }

    // Parse & resolve marginlist tokens (including level-specific `1.g`/`i(1 2).g`, TS factors
    // `L.f`/`1.L.f`/`L.i.f`/`r.L.f`, and `r.`/`rb#.` contrast operators) and validate overlap with `over()`.
    let parsed_ml = parse_and_resolve_marginlist(session, &marginlist_text, &factors, &over_vars)?;
    let mut contrast_vars = parsed_ml.contrast_vars;
    let ml_operators = parsed_ml.operators;
    let resolved_ml_terms = parsed_ml.terms;
    let mut ml_factors = parsed_ml.factors;

    // Materialize any time-series operator columns (e.g. `L.x`, `D.x`) referenced by the fitted
    // model or its offsets before scanning observations.
    let mut ts_terms: Vec<String> = covariates
        .iter()
        .filter(|v| v.contains('.'))
        .cloned()
        .collect();
    if let Some((ref ov, _)) = active_offset
        && ov.contains('.')
    {
        ts_terms.push(ov.clone());
    }
    if let Some(ref ov2) = active_offset2
        && ov2.contains('.')
    {
        ts_terms.push(ov2.clone());
    }
    if opts.unconditional {
        let outcomes = e.get_macro("depvar").unwrap_or("").split_whitespace();
        ts_terms.extend(outcomes.filter(|y| y.contains('.')).map(str::to_string));
    }
    if !ts_terms.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
    }

    let mut rows: Vec<usize> = Vec::new();
    // Black-box Stata 19.5: variables that only have random slopes are no covariates, and must not
    // be missing.
    let slopes: Vec<String> = random_part.iter().flat_map(RandomPart::variables).collect();
    let mut observed = ObsTable::new(covariates.iter().chain(&over_vars).chain(&slopes));
    // The slot of each `over()` variable, and whether an earlier variable already filled it.
    let over_slots: Vec<(usize, bool)> = over_vars
        .iter()
        .enumerate()
        .map(|(i, ov)| {
            let filled = covariates.contains(ov) || over_vars[..i].contains(ov);
            (observed.slots[ov], filled)
        })
        .collect();
    let mut values = vec![f64::NAN; observed.width()];
    // Looked up once. A name without a variable fails at the first observation that needs it.
    let dataset = session.dataset();
    let data_of = |name: &str| dataset.variable(name).map(|var| var.data());
    let regressors: Vec<(&String, usize, Option<&ColumnData>)> = covariates
        .iter()
        .chain(&slopes)
        .map(|name| (name, observed.slots[name], data_of(plain_name(name))))
        .collect();
    let of_offset = active_offset.as_ref().map(|(name, _)| data_of(name));
    let of_offset2 = active_offset2.as_ref().map(|name| data_of(name));
    let of_groups: Vec<Option<&ColumnData>> = over_vars.iter().map(|v| data_of(v)).collect();
    let of_weight = weights.variable(session);
    let mut obs_offsets: Vec<f64> = Vec::new();
    let mut obs_offsets2: Vec<f64> = Vec::new();
    let mut obs_weights: Vec<f64> = Vec::new();
    let eff_noesample = opts.noesample && !opts.unconditional;
    // `r(N)` counts the sample, `r(N_sub)` its rows in `subpop()` and in an `over()` group.
    let (mut n_obs, mut n_left_out) = (0.0, 0.0);
    let mut sample: Vec<(usize, f64)> = Vec::new();
    let mut posted_sample = vec![false; if opts.post { n_rows } else { 0 }];
    let mut unweighted = 0;
    // Black-box Stata 19.5: after `svy`, an observation of weight 0 counts in `r(N)` only. With
    // `subpop()` there, `vce(unconditional)` counts all of the design, and needs the regressors of
    // the averaged observations only.
    let whole_design =
        opts.unconditional && !opts.nose && is_svy_est && e.get_macro("subpop").is_some();
    // The observations of weight 0 in each `over()` group.
    let mut weightless: BTreeMap<Vec<i64>, usize> = BTreeMap::new();
    for row in averaged_rows(&if_in, &model.esample, eff_noesample) {
        let Some((row_weight, is_missing)) = weights.weigh(session, of_weight, row)? else {
            unweighted += 1;
            continue;
        };
        let mut complete = true;
        let mut lacks_slope = false;
        for &(name, slot, data) in &regressors {
            let data = data
                .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
            match data.get_num(row) {
                Some(StataNum::Finite(v)) if v.is_finite() => values[slot] = v,
                _ if sel_eq2_only_sample && !eq2_vars.contains(name) => {
                    values[slot] = factor_of(name).map_or(0.0, |(_, _, base)| *base as f64);
                }
                _ if !covariates.contains(name) => lacks_slope = true,
                _ => {
                    complete = false;
                    break;
                }
            }
        }
        if !complete && !whole_design {
            continue;
        }
        let row_offset = if sel_eq2_only_sample {
            0.0
        } else {
            match &active_offset {
                Some((off_var, is_log)) => {
                    let data = of_offset.flatten().ok_or_else(|| {
                        SessionError::runtime(111, format!("variable {off_var} not found"))
                    })?;
                    match data.get_num(row) {
                        Some(StataNum::Finite(v)) if v.is_finite() && (!*is_log || v > 0.0) => {
                            if *is_log {
                                v.ln()
                            } else {
                                v
                            }
                        }
                        _ => f64::NAN,
                    }
                }
                None => 0.0,
            }
        };
        let row_offset2 = match &active_offset2 {
            Some(off2_var) => {
                let data = of_offset2.flatten().ok_or_else(|| {
                    SessionError::runtime(111, format!("variable {off2_var} not found"))
                })?;
                match data.get_num(row) {
                    Some(StataNum::Finite(v)) if v.is_finite() => v,
                    _ => f64::NAN,
                }
            }
            None => 0.0,
        };
        let lacks_data = !complete || row_offset.is_nan() || row_offset2.is_nan() || lacks_slope;
        let group = Some(row).filter(|&row| in_subpop(row));
        let group = group.and_then(|row| levels_in(&of_groups, row));
        if lacks_data && group.is_some() && row_weight != 0.0 {
            return Err(SessionError::runtime(
                322,
                "cannot compute the predictions of all observations",
            ));
        }
        let row_count = if is_fweight { row_weight } else { 1.0 };
        n_obs += row_count;
        if let Some(stays) = posted_sample.get_mut(row) {
            let is_zero = row_weight == 0.0 && !is_missing && weights.keeps_zeros;
            *stays = stays_in_sample(session, &opts, &over_vars, row, is_zero);
        }
        if is_missing {
            unweighted += 1;
        } else {
            sample.push((row, row_weight));
        }
        if row_weight == 0.0 {
            if group.is_none() || weights.keeps_zeros && !is_missing {
                n_left_out += row_count;
            }
            if let Some(group) = group {
                let is_zero = !is_missing && !weights.keeps_zeros && !is_fweight;
                *weightless.entry(group).or_default() += usize::from(is_zero);
            }
            continue;
        }
        if lacks_data || !in_subpop(row) {
            n_left_out += row_count;
            if complete {
                observed.leave_out(&values[..covariates.len()]);
            }
            continue;
        }
        // Black-box Stata 19.5: non-covariate `over()` variables with missing values do NOT
        // drop the row from `r(N)` (only from the `over()` subpopulation counts `r(_N)`),
        // while any finite negative or non-integer `over()` value fails with `r(198)`.
        for ((ov, data), &(slot, filled)) in over_vars.iter().zip(&of_groups).zip(&over_slots) {
            let v_opt = if filled {
                Some(values[slot])
            } else {
                match data.expect("over variable validated above").get_num(row) {
                    Some(StataNum::Finite(v)) if v.is_finite() => Some(v),
                    _ => None,
                }
            };
            match v_opt {
                Some(v) => {
                    if v < 0.0 || v.fract() != 0.0 {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "{ov}: factor variables may not contain negative or noninteger values"
                            ),
                        ));
                    }
                    values[slot] = v;
                }
                None => values[slot] = f64::NAN,
            }
        }
        if over_slots.iter().any(|&(slot, _)| values[slot].is_nan()) {
            n_left_out += row_count;
            observed.leave_out(&values[..covariates.len()]);
            continue;
        }
        rows.push(row);
        observed.push(&values);
        obs_offsets.push(row_offset);
        obs_offsets2.push(row_offset2);
        obs_weights.push(row_weight);
    }
    // Black-box Stata 19.5: `vce(unconditional)` needs the regressors of every estimation
    // observation, such as those without an outcome after `heckman`, but not of those outside the
    // subpopulation of `svy`.
    let n_esample = model.esample.iter().filter(|&&used| used).count();
    let n_counted = sample.len() + if is_svy_est { 0 } else { unweighted };
    if opts.unconditional && !opts.nose && !opts.noesample && n_counted < n_esample {
        return Err(SessionError::runtime(
            459,
            "vce(unconditional) requires margins over the estimation sample",
        ));
    }
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    // Black-box Stata 19.5: `if` and `in` also leave their part of the survey design, whose degrees
    // of freedom count unless `dof()` has set others. Strata without the subpopulation stay in it.
    let survey = if opts.unconditional && !opts.nose && is_svy_est {
        let of_model = survey_sample(session, &e, None, None)?;
        let part = survey_sample(session, &e, if_expr.as_deref(), in_range.as_ref())?;
        let mut subpop = of_model.rows.iter().zip(&of_model.in_subpop);
        if !subpop.any(|(&row, &counts)| counts && if_in.contains(row)) {
            return Err(SessionError::runtime(
                461,
                "no observations in the subpopulation",
            ));
        }
        let [df, psus, strata] =
            ["df_r", "N_psu", "N_strata"].map(|name| e.get_scalar(name).and_then(scalar_f64));
        if df == psus.zip(strata).map(|(psus, strata)| psus - strata) {
            df_r = Some((part.n_psu - part.n_strata) as f64).filter(|df| *df > 0.0);
            use_t = df_r.is_some();
        }
        Some([of_model, part])
    } else {
        None
    };
    if let Some(function) = &mut opts.function {
        function.read_data(session, &rows)?;
    }
    let function = opts.function.clone();
    let n_pred = opts.count_predictions(target_preds.len());

    // Observed `over()` groups (lexicographically sorted; empty combinations excluded) and their
    // observations.
    let mut groups: BTreeMap<Vec<i64>, Vec<usize>> = BTreeMap::new();
    if over_vars.is_empty() {
        groups.insert(Vec::new(), (0..observed.len()).collect());
    } else {
        let mut levels = Vec::new();
        for idx in 0..observed.len() {
            let obs = observed.row(idx);
            levels.clear();
            levels.extend(over_slots.iter().map(|&(slot, _)| obs[slot] as i64));
            match groups.get_mut(&levels) {
                Some(of_group) => of_group.push(idx),
                None => _ = groups.insert(levels.clone(), vec![idx]),
            }
        }
    }
    let named = |levels: Vec<i64>| -> Vec<(String, i64)> {
        over_vars.iter().cloned().zip(levels).collect()
    };
    let (over_groups, group_obs_indices): (Vec<_>, Vec<_>) = groups
        .into_iter()
        .map(|(levels, rows)| (named(levels), rows))
        .unzip();
    refuse_weightless(weightless.keys(), &over_groups)?;

    // Sample statistics (computed within an `over()` group for `at((stat))` and `atmeans`).
    let stat_of = |var: &str, stat: &AtStat, obs_indices: &[usize]| -> f64 {
        let value = observed.column(var);
        match stat {
            AtStat::Mean | AtStat::AsObserved => {
                let mut wsum = 0.0;
                let mut xsum = 0.0;
                for &idx in obs_indices {
                    let w = obs_weights[idx];
                    wsum += w;
                    xsum += w * value(idx);
                }
                xsum / wsum
            }
            AtStat::Min => obs_indices
                .iter()
                .map(|&idx| value(idx))
                .fold(f64::INFINITY, f64::min),
            AtStat::Max => obs_indices
                .iter()
                .map(|&idx| value(idx))
                .fold(f64::NEG_INFINITY, f64::max),
            AtStat::Zero => 0.0,
            AtStat::Median | AtStat::Pctile(_) => {
                let p = match stat {
                    AtStat::Median => 50.0,
                    AtStat::Pctile(p) => *p,
                    _ => unreachable!(),
                };
                let pairs = obs_indices.iter().map(|&i| (value(i), obs_weights[i]));
                percentile(pairs.collect(), weights.expr.is_some(), p)
            }
        }
    };
    let proportions = |var: &str, levels: &[i64], obs_indices: &[usize]| -> Vec<(i64, f64)> {
        let value = observed.column(var);
        let total_w: f64 = obs_indices.iter().map(|&idx| obs_weights[idx]).sum();
        let mut known = levels.to_vec();
        known.sort_unstable();
        known.dedup();
        // The sum of no weight at all, which may be a negative zero.
        let nothing: f64 = std::iter::empty::<f64>().sum();
        let mut sums = vec![nothing; known.len()];
        for &idx in obs_indices {
            let level = Some(value(idx)).filter(|v| is_factor_level(*v));
            if let Some(Ok(at)) = level.map(|v| known.binary_search(&(v as i64))) {
                sums[at] += obs_weights[idx];
            }
        }
        let sum_of = |l: &i64| sums[known.binary_search(l).expect("a known level")];
        levels.iter().map(|l| (*l, sum_of(l) / total_w)).collect()
    };

    // `at()` points (tracking 1-based `at()` option index per generated point for `_atopt`).
    let mut at_points: Vec<AtPoint> = Vec::new();
    let mut at_opt_indices: Vec<usize> = Vec::new();
    for (opt_idx, spec) in opts.at.iter().enumerate() {
        let opt_num = opt_idx + 1;
        if spec.trim().eq_ignore_ascii_case("means") || spec.trim() == "(mean) _all" {
            at_points.push(
                covariates
                    .iter()
                    .map(|c| (c.clone(), AtSetting::Stat(AtStat::Mean)))
                    .collect(),
            );
            at_opt_indices.push(opt_num);
            continue;
        }
        let pts = parse_at_spec(spec, &covariates, &factor_names)?;
        at_opt_indices.extend(std::iter::repeat_n(opt_num, pts.len()));
        at_points.extend(pts);
    }
    let compares = settle_contrast_operators(
        ml_operators,
        &opts,
        at_points.len().max(1),
        &over_groups,
        n_pred,
        &mut contrast_vars,
        &mut ml_factors,
    )?;
    check_factor_settings(&design, &factors, &at_points)?;
    let has_at = !at_points.is_empty();

    // Resolve every (at point, over group) into fixed covariate environments.
    // Black-box Stata 19.5: `atmeans` and `at((stat) ...)` evaluate statistics within each
    // `over()` subpopulation rather than pooled across groups.
    let resolve_point = |point: Option<&AtPoint>, obs_indices: &[usize]| -> HashMap<String, Cov> {
        let mut fixed: HashMap<String, Cov> = HashMap::new();
        if let Some(point) = point {
            for (var, setting) in point {
                let factor = factor_of(var);
                let cov = match setting {
                    AtSetting::Value(v) => Cov::Value(*v),
                    AtSetting::Stat(AtStat::AsObserved) => continue,
                    AtSetting::Stat(AtStat::Mean) if factor.is_some() => {
                        let (_, levels, _) = factor.expect("checked");
                        Cov::Mix(proportions(var, levels, obs_indices))
                    }
                    AtSetting::Stat(stat) => Cov::Value(stat_of(var, stat, obs_indices)),
                };
                fixed.insert(var.clone(), cov);
            }
        }
        // Black-box Stata 19.5: a setting in `at()`, also `(asobserved)`, wins over
        // `asbalanced`, which wins over `atmeans` for factor variables.
        for var in &covariates {
            if point.is_some_and(|p| p.iter().any(|(v, _)| v == var)) {
                continue;
            }
            let cov = match factor_of(var) {
                Some(_) if opts.asbalanced => {
                    if over_vars.contains(var) {
                        continue;
                    }
                    // Black-box Stata 19.5: over the levels that the model lists, so that a model
                    // with `1.g` alone puts every row at level 1.
                    let levels = factor_eb_levels(&design, var);
                    let w = 1.0 / levels.len() as f64;
                    Cov::Balanced(levels.iter().map(|&l| (l, w)).collect())
                }
                _ if !opts.atmeans => continue,
                Some((_, levels, _)) => Cov::Mix(proportions(var, levels, obs_indices)),
                None => Cov::Value(stat_of(var, &AtStat::Mean, obs_indices)),
            };
            fixed.insert(var.clone(), cov);
        }
        fixed
    };
    let at_envs_by_group: Vec<Vec<HashMap<String, Cov>>> = if has_at {
        at_points
            .iter()
            .map(|p| {
                group_obs_indices
                    .iter()
                    .map(|idxs| resolve_point(Some(p), idxs))
                    .collect()
            })
            .collect()
    } else {
        vec![
            group_obs_indices
                .iter()
                .map(|idxs| resolve_point(None, idxs))
                .collect(),
        ]
    };

    // Marginlist terms expanded over observed levels (or explicitly requested levels for `1.g`,
    // `i(1 2).g`, `1.L.f`, etc., merging separate occurrences on the same factor tuple).
    let ml_terms: Vec<MlTerm> =
        materialize_ml_terms(resolved_ml_terms, &contrast_vars, &ml_factors, |v| {
            observed_levels(&observed, v)
        });

    let over_stripes = over_group_stripes(&over_groups);

    // Derivative terms.
    let deriv_terms: Vec<DydxTerm> = match &opts.deriv {
        Some((_, raw)) => parse_dydx(session.dataset(), &marked_design, raw)?,
        None => Vec::new(),
    };
    let derivatives = resolve_derivatives(&mut opts, &deriv_terms, &ml_terms)?;
    if e_cmd == "ivprobit"
        && target_preds
            .iter()
            .any(|(r, _)| matches!(r, Response::IvprobitAsf | Response::Probit))
        && crate::estimation::ivprobit::any_row_ruled_out(session, &model, &rows)
    {
        return Err(SessionError::runtime(
            322,
            "prediction has missing values under separation rules",
        ));
    }
    // Black-box Stata 19.5: `ivprobit` ASF `margins, predict(pr)` changes its internal control-
    // function semantics when `asbalanced`/`continuous` is set, when `at()` fixes any factor
    // variable, or when all structural covariates are simultaneously fixed (`at((means) _all)`,
    // `at(x1=0 y2=0)` with no unfixed covariates, `margins g, at(x1=0 y2=0)`). Fail closed `r(199)`.
    if target_preds
        .iter()
        .any(|(r, _)| matches!(r, Response::IvprobitAsf))
    {
        if opts.asbalanced {
            return Err(SessionError::not_implemented(
                "margins, predict(pr) asbalanced after ivprobit",
            ));
        }
        if opts.continuous {
            return Err(SessionError::not_implemented(
                "margins, predict(pr) continuous after ivprobit",
            ));
        }
        let any_factor_at = at_envs_by_group.iter().any(|grp| {
            grp.iter()
                .any(|fixed| fixed.keys().any(|v| factor_of(v).is_some()))
        });
        if any_factor_at {
            return Err(SessionError::not_implemented(
                "margins, predict(pr) with factor variable in at() after ivprobit",
            ));
        }
        let ml_var_sets: Vec<&[String]> = if ml_terms.is_empty() {
            vec![&[]]
        } else {
            ml_terms.iter().map(|t| t.vars.as_slice()).collect()
        };
        let deriv_factor_vars: Vec<&str> = deriv_terms
            .iter()
            .filter_map(|t| match t {
                DydxTerm::Factor { var, .. } => Some(var.as_str()),
                DydxTerm::Continuous(_) => None,
            })
            .collect();
        let all_eq1_fixed = !covariates.is_empty()
            && at_envs_by_group.iter().any(|grp| {
                grp.iter().any(|fixed| {
                    ml_var_sets.iter().any(|mlv| {
                        covariates.iter().all(|c| {
                            fixed.contains_key(c)
                                || mlv.iter().any(|m| m == c)
                                || over_vars.iter().any(|o| o == c)
                                || deriv_factor_vars.contains(&c.as_str())
                        })
                    })
                })
            });
        if all_eq1_fixed {
            return Err(SessionError::not_implemented(
                "margins, predict(pr) fixing all structural covariates after ivprobit",
            ));
        }
    }
    // Black-box Stata 19.5: `eydx()` IS valid on factor variables (only `y` is logged), while
    // `eyex()` and `dyex()` reject factor variables (including single-level `1.g`) with r(198).
    let deriv_kind = opts.deriv.as_ref().map(|(k, _)| *k);
    if let Some(kind) = deriv_kind
        && matches!(kind, DerivKind::Eyex | DerivKind::Dyex)
        && deriv_terms
            .iter()
            .any(|t| matches!(t, DydxTerm::Factor { .. }))
    {
        return Err(SessionError::runtime(
            198,
            "factor variables may not be specified in eyex() or dyex()",
        ));
    }

    // Output columns (exact black-box Stata 19.5 nesting):
    //   derivative term > marginlist term > at point > over() group > marginlist level combo.
    // Stripe component order: `[_at] # [over] # [marginlist]`.
    let n_at = at_envs_by_group.len();
    let mut ml_groups: Vec<Vec<MlGroupEntry>> = if !ml_terms.is_empty() {
        ml_terms
            .iter()
            .map(|term| {
                term.combos
                    .iter()
                    .map(|(fix, name)| (fix.clone(), Some(name.clone())))
                    .collect()
            })
            .collect()
    } else {
        vec![vec![(Vec::new(), None)]]
    };
    if opts.grand && !ml_terms.is_empty() {
        ml_groups.push(vec![(Vec::new(), None)]);
    }
    let at_active = at_pattern_active(
        &opts,
        &at_points,
        &covariates,
        &factor_names,
        &ml_terms,
        &deriv_terms,
    );
    let mut columns = margin_grid(
        &derivatives,
        n_pred,
        n_at,
        &over_stripes,
        &ml_groups,
        at_active,
    )?;

    // Evaluate every column: margin and Jacobian row.
    let p = model.b.len();
    let b = &model.b[..p_eq1];
    let anc_idx: Option<usize> = if matches!(
        e_cmd.as_str(),
        "tobit"
            | "xtlogit"
            | "xtprobit"
            | "meglm"
            | "xtmelogit"
            | "xtnbreg"
            | "xtpoisson"
            | "weibull"
    ) && p_eq1 < p
    {
        Some(p_eq1)
    } else {
        None
    };
    let mut m = columns.len();
    let mut est = vec![0.0; m];
    let mut jac = vec![vec![0.0; p]; m];
    let mut col_n = vec![0usize; m];
    let mut nonestimable = vec![false; m];
    let mut col_obs_vals: Vec<Vec<(usize, f64)>> = if opts.unconditional && !opts.nose {
        vec![Vec::new(); m]
    } else {
        Vec::new()
    };
    let ivprobit_asf_ctx = if e_cmd == "ivprobit"
        && target_preds
            .iter()
            .any(|(r, _)| matches!(r, Response::IvprobitAsf))
    {
        Some(crate::estimation::ivprobit::IvprobitAsfContext::build(
            session, &model, &rows,
        )?)
    } else {
        None
    };
    let mut col_wsums: Vec<f64> = vec![0.0; m];
    let model_n = e.get_scalar("N").and_then(scalar_f64).map_or_else(
        || model.esample.iter().filter(|&&s| s).count(),
        |n| n as usize,
    );
    // The estimability projection of the FITTED design over `e(sample)`, posted with the
    // estimation (so data edits since the fit never change it); a result posted without one is
    // projected over the current data. Skipped with `noestimcheck` or after `qreg` and `ivreghdfe`.
    // Black-box Stata 19.5: `clogit` absorbs group intercepts (no `_cons` in `e(b)`), so base
    // factor levels `0b.d` are collinear with the absorbed intercept + active levels; adding a
    // virtual active `_cons` solely for the alias projection keeps valid `clogit` factor margins
    // estimable while still catching genuine empty interaction cells.
    let mut clogit_virtual_cons = false;
    let xtpoisson_fe = e_cmd == "xtpoisson" && e.get_macro("model") == Some("fe");
    // Black-box Stata 19.5: not with `vce(cluster c)` unless `c` names the absorbed variable.
    let clusters = e.get_macro("clustvar");
    let absorbed = absorbed_variable(|name| e.get_macro(name))
        .filter(|panel| clusters.is_none_or(|c| c.is_empty() || c == *panel));
    let mut skip_check = opts.skips_estimability()
        || matches!(e_cmd.as_str(), "qreg" | "ivreghdfe")
        || !(matches!(e_cmd.as_str(), "regress" | "anova")
            || absorbed.is_some()
            || has_factor_term(&design.columns[..p_eq1.min(design.columns.len())]));
    if !skip_check && xtpoisson_fe {
        // Black-box Stata 19.5: `xtpoisson, fe` keeps a factor that is constant within panels as
        // unmarked zeros, and drops a collinear continuous regressor. Neither spoils a margin. An
        // empty cell or an omitted level still can.
        let is_level = |c: &FittedComponent| matches!(c, FittedComponent::FactorLevel { .. });
        let at_base = |c: &FittedComponent| match c {
            FittedComponent::FactorLevel { var, level, .. } => {
                model_base(&design, var) == Some(*level)
            }
            _ => false,
        };
        let omitted =
            |c: &&FittedColumnSpec| c.is_omitted && !c.is_base && !c.components.iter().any(at_base);
        let is_spoiler =
            |c: &FittedColumnSpec| c.is_empty || (omitted(&c) && c.components.iter().any(is_level));
        skip_check = !design.columns.iter().any(is_spoiler);
        let mut dropped = design.columns.iter().filter(omitted);
        if !skip_check
            && (lacks_a_level(&design, &factors)
                || dropped.any(|c| !c.components.iter().any(is_level)))
        {
            return Err(SessionError::not_implemented(
                "margins after xtpoisson, fe with an omitted factor level beside a regressor \
                 that is constant within panels or collinear",
            ));
        }
    }
    // The dependencies in a part of the fitted design. The data in memory may be others by now.
    let in_the_fit = |part: &FittedDesignSpec| match &part.alias_snapshot {
        Some(fitted) => aliases_in_fit(part, fitted),
        None => DesignAliases::compute(part, session.dataset(), &model.esample),
    };
    let (estimability, estimability_eq2) = if skip_check {
        (None, None)
    } else if is_fracreg_het {
        let mut d1 = design.clone();
        d1.columns.truncate(p_eq1);
        let mut d2 = design.clone();
        d2.columns = d2.columns.split_off(p_eq1);
        // `lnsigma` has an implicit constant 0 (`sigma = 1` at the base level), so base factor
        // levels in `het(i.g)` are collinear with the implicit intercept + active levels; adding
        // a virtual active `_cons` solely for the equation-2 alias projection keeps valid
        // `het(i.g)` margins estimable while still catching genuine empty interaction cells.
        d2.columns.push(FittedColumnSpec {
            stripe: (String::new(), "_cons".to_string()),
            components: vec![FittedComponent::Constant],
            is_base: false,
            is_omitted: false,
            is_duplicate: false,
            is_empty: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        });
        d2.include_constant = true;
        (in_the_fit(&d1), in_the_fit(&d2))
    } else if is_two_eq_sel {
        // Black-box Stata 19.5: `biprobit`, `heckman`, and `heckprobit` run the estimability
        // projection on equation 1 only (empty interaction cells in eq2 do not mark margins
        // non-estimable).
        let mut d1 = design.clone();
        d1.columns.truncate(p_eq1);
        (in_the_fit(&d1), None)
    } else if (matches!(e_cmd.as_str(), "clogit" | "cox") || xtpoisson_fe)
        && !design.include_constant
    {
        clogit_virtual_cons = true;
        let mut est_design = design.clone();
        est_design.columns.push(FittedColumnSpec {
            stripe: (String::new(), "_cons".to_string()),
            components: vec![FittedComponent::Constant],
            is_base: false,
            is_omitted: false,
            is_duplicate: false,
            is_empty: false,
            drops_predicted_obs: false,
            perfect_pred_kept_value: 0.0,
        });
        est_design.include_constant = true;
        (in_the_fit(&est_design), None)
    } else if e_cmd == "xtregar" && e.get_macro("model") == Some("fe") {
        // Black-box Stata 19.5: legacy `xtregar, fe` omits time-invariant regressors in the
        // within transform without an `o.` stripe prefix, so `margins` treats only base/empty/
        // `o.`-marked columns as omitted in its `H = G X'X` estimability projection (keeping
        // valid time-varying margins estimable while still catching empty interaction cells).
        let mut est_design = design.clone();
        for col in &mut est_design.columns {
            if col.is_omitted
                && !col.is_base
                && !col.is_empty
                && !col.is_duplicate
                && !col.stripe.1.split('#').any(|part| {
                    part.starts_with("o.")
                        || part.split_once('.').is_some_and(|(p, _)| p.ends_with('o'))
                })
            {
                col.is_omitted = false;
            }
        }
        est_design.aliases = None;
        (
            est_design.resolve_aliases(session.dataset(), &model.esample),
            None,
        )
    } else {
        let within = absorbed.and_then(|panel| absorbed_aliases(&design, panel));
        (
            within.or_else(|| design.aliases.clone().or_else(|| in_the_fit(&design))),
            None,
        )
    };
    // Black-box Stata 19.5: `predict(equation(inflate))` after `zinb` looks at its own equation.
    let of_inflation = &design.columns[p_eq1..];
    let inflation_check =
        if e_cmd == "zinb" && !opts.skips_estimability() && has_factor_term(of_inflation) {
            let mut design = design.clone();
            design.columns = of_inflation.to_vec();
            let is_constant = |c: &FittedColumnSpec| c.stripe.1 == "_cons";
            design.include_constant = design.columns.iter().any(is_constant);
            in_the_fit(&design)
        } else {
            None
        };
    let estim_tol = opts.estimtolerance.unwrap_or(DEFAULT_ESTIMTOLERANCE);
    let design_len = design.columns.len();
    // Black-box Stata 19.5 `r(is_xb1)`: a linear prediction asked for as `predict(xb)`, or the
    // default one of a few estimators.
    let is_plain_xb = |stat: Option<&str>| match stat {
        None if has_own_program => false,
        None => matches!(
            e_cmd.as_str(),
            "regress" | "areg" | "anova" | "tobit" | "xtmelogit"
        ),
        Some(stat) => stat == "xb",
    };
    let pred_is_xb: Vec<bool> = (0..n_pred)
        .filter(|_| function.is_none())
        .map(|pi| {
            let spec = normalized_preds.get(pi);
            spec.is_some_and(MarginsPredictSpec::is_xb_of_equation)
                || spec.is_none_or(MarginsPredictSpec::is_plain_xb)
                    && is_plain_xb(spec.and_then(|s| s.stat.as_deref()))
        })
        .collect();
    // Predictions of models with random effects or an auxiliary equation go through logs even
    // when `r(is_xb1)` is 1.
    let logs_of_xb = matches!(e_cmd.as_str(), "xtprobit" | "ivprobit")
        || xt_count_normal
        || (e_cmd == "xtlogit" && p_eq1 < model.b.len())
        || (e_cmd == "meglm" && melogit_has_re);
    let uses_offset = (est_offset.is_some() || active_offset2.is_some())
        && !normalized_preds.iter().all(|spec| spec.nooffset);
    let of_both = random_part.as_ref().map(|part| part.extend(&design));
    let of_both = of_both.as_ref().unwrap_or(&design);
    let plan_design = opts.plan_design(of_both, &design);
    let plan_len = of_both.columns.len();
    // The treatment variable and its slot, where a prediction puts it at a level.
    let is_treated = |(resp, _): &(Response, bool)| matches!(resp, Response::Treated { .. });
    let treatment = e.get_macro("depvar").and_then(|names| {
        let name = names.split_whitespace().nth(1)?;
        Some((name.to_string(), *observed.slots.get(name)?))
    });
    let treatment = treatment.filter(|_| target_preds.iter().any(is_treated));
    if treatment.is_none() && target_preds.iter().any(is_treated) {
        return Err(SessionError::not_implemented(
            "margins, predict(cte) without the treatment among the regressors",
        ));
    }
    // Statistics without the random effects, and `r(xb)`.
    let is_xb = |spec: &MarginsPredictSpec| match spec.stat.as_deref() {
        Some("xb") => true,
        Some("pu0" | "nu0" | "iru0") => e_cmd != "meglm",
        _ => false,
    };
    let is_xb_of_mixed: Vec<bool> = match &function {
        Some(_) => vec![normalized_preds.iter().all(is_xb); n_pred],
        None => normalized_preds.iter().map(is_xb).collect(),
    };
    let random_factors = match e_cmd.as_str() {
        "meglm" => random_factors(&model.stripes, p_eq1),
        _ => Vec::new(),
    };
    // Black-box Stata 19.5: these commands do not predict at a value that is no level of a factor.
    let has_effects = model.stripes[p_eq1..].iter().any(|(_, name)| {
        let name = name.trim_start_matches('/');
        name.starts_with("var(") || name.starts_with("lnsig2u")
    });
    let needs_levels = e_cmd == "meglm" || e_cmd.starts_with("xt") && has_effects;
    let mut is_checked = !opts.checks_expression();
    let mut contrast_error = None;
    let mut shared = Sample::new(&observed, &obs_weights);
    // All that a margin needs before it is added up over the rows.
    let prepare = |col: &MarginColumn,
                   shared: &mut Sample|
     -> Result<PreparedMargin<'_>, SessionError> {
        let (col_response, col_use_offset) = target_preds[col.pred_idx];
        let is_slope = matches!(col.deriv, Some((_, None)));
        let plain_xb =
            pred_is_xb.get(col.pred_idx) == Some(&true) && !logs_of_xb && !opts.own_predict;
        // Black-box Stata 19.5: where all covariates are fixed, it takes the other variables from the
        // first row of the data, whatever the sample.
        let mut others = slopes.iter().filter(|name| !covariates.contains(name));
        if let Some(name) = others.next()
            && col.cell().is_constant(
                &opts,
                &covariates,
                &at_envs_by_group[col.at.unwrap_or(0)][col.over_group_idx],
            )
        {
            return Err(SessionError::not_implemented(format!(
                "margins at fixed values of all covariates with a random slope of {name}, which is not among them",
            )));
        }
        let mut fixed = float_env(&at_envs_by_group[col.at.unwrap_or(0)][col.over_group_idx]);
        // Black-box Stata 19.5: `asbalanced` balances other factor covariates, never the factor
        // variable currently being differentiated (e.g. `logit yy 1.g##c.x; margins, dydx(1.g)
        // asbalanced` evaluates `1.g` at observed values, matching `margins, dydx(1.g)`).
        if let Some((deriv_key, _)) = &col.deriv {
            let deriv_var = deriv_key
                .split_once('.')
                .map_or(deriv_key.as_str(), |(_, v)| v);
            if matches!(fixed.get(deriv_var), Some(Cov::Balanced(_))) {
                fixed.remove(deriv_var);
            }
        }
        // Black-box Stata 19.5: what shifts the data. `nochainrule` has no effect on the
        // statistics whose derivatives a command has built in.
        let built_in = match (e_cmd.as_str(), col_response) {
            ("logit" | "logistic" | "probit", resp) => !matches!(resp, Response::Linear),
            ("poisson" | "nbreg", resp) => matches!(resp, Response::PoissonExp),
            ("heckman" | "biprobit", resp) => {
                !matches!(resp, Response::Eq1Linear | Response::Eq2Linear)
            }
            _ => false,
        };
        let always_shifts = opts.own_predict || logs_of_xb || e_cmd == "etregress";
        let shifts = always_shifts || opts.nochainrule && !built_in;
        let reads_levels = needs_levels && !is_xb_of_mixed.get(col.pred_idx).unwrap_or(&false);
        refuse_lags(&fixed, &covariates, &col.fix_levels, col.deriv.as_ref())?;
        let moved = moved_lags(
            &fixed,
            &covariates,
            &col.fix_levels,
            col.deriv.as_ref(),
            &deriv_terms,
            shifts,
        );
        let one_row = OneRow::of(
            &fixed,
            &covariates,
            &col.fix_levels,
            &opts,
            function.as_ref(),
            uses_offset,
            session,
        );
        let is_function = function.is_some();
        let log_check = LogCheck::new(plain_xb, is_function, is_slope, opts.counts_rows(&one_row));
        if one_row.lacks_lag && col.deriv.is_some() {
            return Err(SessionError::runtime(504, "matrix has missing values"));
        }
        let n_fixed = fixed.len();
        fix_lags(
            &mut fixed,
            &covariates,
            |v| factor_of(v).is_some(),
            &col.fix_levels,
            &moved.observed,
        );
        // Black-box Stata 19.5: the first-stage residuals of `ivprobit` follow the lags.
        let has_residuals = target_preds
            .iter()
            .any(|(resp, _)| matches!(resp, Response::IvprobitAsf));
        if has_residuals && (fixed.len() > n_fixed || !moved.terms.is_empty()) {
            return Err(SessionError::not_implemented(
                "margins, predict(pr) after ivprobit where lags follow a covariate",
            ));
        }
        if let (Some((treatment, _)), Response::Treated { .. }) = (&treatment, col_response) {
            // What Stata does here depends on how the model is written.
            let names = |var: &str| {
                let var = plain_name(var);
                var.split_once('.').map_or(var, |(_, name)| name) == treatment
            };
            // An empty or omitted cell of the treatment.
            let is_odd = |c: &FittedColumnSpec| {
                let mut levels = c.components.iter().filter_map(|part| match part {
                    FittedComponent::FactorLevel { var, level, .. } => Some((var, *level)),
                    _ => None,
                });
                levels.clone().any(|(var, _)| names(var))
                    && (c.is_empty
                        || c.is_omitted
                            && !c.is_base
                            && !levels.any(|(var, level)| model_base(&design, var) == Some(level)))
            };
            // Black-box Stata 19.5: `cte` of two error variances is not estimable at a value of
            // `c.tr` that is no level. Elsewhere such a value has no effect here.
            let number = format!("{AS_NUMBER}{treatment}");
            let is_between =
                matches!(fixed.get(&number), Some(Cov::Value(v)) if *v != 0.0 && *v != 1.0);
            let has_effect = matches!(col_response, Response::Treated { effect: true, .. });
            let is_exotic = is_between && has_effect && e.get_macro("poutcomes").is_some()
                || fixed.contains_key(treatment)
                || col.deriv.as_ref().is_some_and(|(var, _)| names(var))
                || matches!(deriv_kind, Some(DerivKind::Eyex | DerivKind::Eydx))
                || covariates
                    .iter()
                    .any(|var| plain_name(var) != treatment && names(var))
                || design.columns[..p_eq1].iter().any(is_odd);
            if is_exotic {
                return Err(SessionError::not_implemented(
                    "margins of a conditional mean after etregress with this use of the treatment",
                ));
            }
            if is_between {
                fixed.remove(&number);
            }
        }
        for (var, l) in &col.fix_levels {
            fixed.insert(var.clone(), Cov::Value(*l as f64));
        }
        settle_numbers(&mut fixed, &covariates, &col.fix_levels, col.deriv.as_ref());
        if let Some(function) = &function {
            function.hold_factors(&mut fixed, &col.fix_levels, one_row.used);
        }
        let x = col.deriv.as_ref().filter(|(_, levels)| levels.is_none());
        let x = x.map(|(x, _)| x.as_str());
        if reads_levels {
            let factors = random_factors.iter().filter(|var| factor_of(var).is_none());
            for var in factors {
                check_level(var, &fixed, x)?;
            }
        } else {
            let is_both = |part: &FittedComponent| {
                matches!(part, FittedComponent::FactorLevel { var, .. }
                    if covariates.contains(&format!("{AS_NUMBER}{var}")))
            };
            let mut of_second = design.columns[p_eq1..].iter().flat_map(|c| &c.components);
            let is_linear = matches!(
                col_response,
                Response::Linear | Response::Eq1Linear | Response::Eq2Linear
            );
            let is_line = (is_linear || e_cmd == "etregress" && !of_second.any(is_both))
                && !matches!(deriv_kind, Some(DerivKind::Eyex | DerivKind::Eydx));
            let is_curved = opts.own_predict
                || shifts && !is_line
                || matches!(col_response, Response::SurvivalTime { .. });
            if is_curved || shifts || needs_levels {
                refuse_shift(
                    &fixed,
                    col.deriv.as_ref(),
                    (!is_curved).then_some(&design.columns[..]),
                )?;
            }
        }
        if let Some(part) = &random_part {
            part.hold_factors(&mut fixed, &col.fix_levels, one_row.used, session)?;
        }
        // Per-observation offset (retained untouched under `atmeans` when the offset variable
        // is not a model covariate; evaluated at its fixed value whenever pinned via `at(var=#)`
        // or when the offset variable is itself a model covariate fixed by `atmeans`).
        let explicit_at_offset: Option<f64> =
            active_offset
                .as_ref()
                .and_then(|(ov, is_log)| match fixed.get(ov) {
                    Some(Cov::Value(v)) if !*is_log || *v > 0.0 => {
                        Some(if *is_log { v.ln() } else { *v })
                    }
                    _ => None,
                });
        let explicit_at_offset2: Option<f64> =
            active_offset2.as_ref().and_then(|ov| match fixed.get(ov) {
                Some(Cov::Value(v)) => Some(*v),
                _ => None,
            });
        let by_jets = function.is_some()
            || random_part.is_some()
            || col_response.is_hetprobit()
            || col_response.is_two_eq_sel()
            || matches!(col_response, Response::IvprobitAsf);
        let plans = |fixed: &HashMap<String, Cov>| {
            deriv_plans(&plan_design, &observed, fixed, col.deriv.as_ref(), &moved)
        };
        let (plan, base) = match (col_response, &treatment) {
            (Response::Treated { effect, is_treated }, Some((treatment, _))) => {
                let at = |is_treated: bool| {
                    let mut fixed = fixed.clone();
                    let level = if is_treated { 1.0 } else { 0.0 };
                    fixed.insert(treatment.clone(), Cov::Value(level));
                    fixed.insert(format!("{AS_NUMBER}{treatment}"), Cov::Value(level));
                    plans(&fixed)
                };
                let (mut plan1, mut plan0) = at(is_treated || effect);
                if effect {
                    let (minus1, minus0) = at(false);
                    plan1.minus = Some(Box::new(minus1));
                    if let Some(plan0) = &mut plan0 {
                        plan0.minus = minus0.map(Box::new);
                    }
                }
                (plan1, plan0)
            }
            _ => plans(&fixed),
        };
        let quantity = match &col.deriv {
            None => Quantity::Prediction,
            Some((_, Some(_))) => Quantity::Contrast {
                of_log: deriv_kind == Some(DerivKind::Eydx),
            },
            Some((_, None)) => Quantity::Slope(deriv_kind.unwrap_or(DerivKind::Dydx)),
        };
        let rows = group_obs_indices[col.over_group_idx].as_slice();
        // The same sums as in the loop below, with fewer steps.
        let of_plans = (&plan, base.as_ref());
        let is_plain = function.is_none() && design_len == p_eq1 + p_eq2;
        let bundle = (is_plain && col_response.is_two_eq_sel()).then(|| {
            let offset = |uses: bool, held: Option<f64>, by_row| match held {
                _ if !uses => Offsets::Same(0.0),
                Some(offset) => Offsets::Same(offset),
                None => Offsets::ByRow(by_row),
            };
            // The offset of the second equation enters all predictions of counts.
            let is_count = matches!(col_response, Response::ZeroInflated { .. });
            let uses_second = col_use_offset || is_count;
            let offsets = [
                offset(col_use_offset, explicit_at_offset, &obs_offsets),
                offset(uses_second, explicit_at_offset2, &obs_offsets2),
            ];
            let of_two = TwoEquations::new(col_response, &model.b, (p_eq1, p_eq2), offsets);
            let b = &model.b[..design_len];
            let rows = (col.over_group_idx, rows);
            Bundle::new(shared, of_plans, of_two, b, rows, quantity, vec![log_check])
        });
        let mut bundle = bundle.flatten();
        if let Some(bundle) = &mut bundle {
            bundle.recorded = (opts.unconditional && !opts.nose).then(Vec::new);
        }
        let short = (!by_jets).then(|| ShortRows::new(shared, of_plans, b, rows.len(), quantity));
        let margin = Margin {
            short: short.flatten(),
            plan,
            base,
            rows,
            group: col.over_group_idx,
            response: col_response,
            offsets: match explicit_at_offset {
                _ if !col_use_offset => Offsets::Same(0.0),
                Some(offset) => Offsets::Same(offset),
                None => Offsets::ByRow(&obs_offsets),
            },
            has_ancillary: anc_idx.is_some() && col_response.has_ancillary_deriv(),
            log_check,
            recorded: (opts.unconditional && !opts.nose).then(Vec::new),
            sums: None,
        };
        Ok(PreparedMargin {
            margin,
            bundle,
            fixed,
            one_row,
            explicit_offsets: [explicit_at_offset, explicit_at_offset2],
            by_jets,
            shifts,
            reads_levels,
            plain_xb,
        })
    };
    // Margins of many rows are prepared a few at a time, for threads that add them up side by side.
    // After models with two equations, contrasts with the same base are added up together.
    // An error waits until its margin has its turn.
    let threads = session.processors();
    let is_much = observed.len().saturating_mul(columns.len()) >= MUCH_WORK;
    let has_two = target_preds
        .iter()
        .any(|(response, _)| response.is_two_eq_sel());
    let n_ahead = if threads > 1 && is_much || has_two && columns.len() > 1 {
        (MOST_PLANS / plan_len.max(1)).max(1)
    } else {
        1
    };
    let mut prepared: VecDeque<Result<PreparedMargin<'_>, SessionError>> = VecDeque::new();
    // Of the last margin.
    let mut is_one_row = false;
    for (ci, col) in columns.iter().enumerate() {
        let is_counted = |col: &&MarginColumn| !col.is_base || opts.continuous;
        if !is_counted(&col) {
            continue;
        }
        if prepared.is_empty() {
            for col in columns[ci..].iter().filter(is_counted).take(n_ahead) {
                prepared.push_back(prepare(col, &mut shared));
                if prepared.back().is_some_and(Result::is_err) {
                    break;
                }
            }
            let mut margins: Vec<&mut dyn Summand<'_>> = Vec::new();
            let mut bundles = Vec::new();
            for of in prepared.iter_mut().flatten() {
                margins.push(&mut of.margin);
                bundles.extend(&mut of.bundle);
            }
            let mut bundles = together(bundles, threads);
            margins.extend(bundles.iter_mut().map(|bundles| bundles as _));
            add_up(threads, &mut shared, margins);
        }
        let PreparedMargin {
            margin,
            bundle,
            fixed,
            one_row,
            explicit_offsets: [explicit_at_offset, explicit_at_offset2],
            by_jets,
            shifts,
            reads_levels,
            plain_xb,
        } = prepared.pop_front().expect("a prepared margin")?;
        let (col_response, col_use_offset) = target_preds[col.pred_idx];
        let (mut plan1, mut plan0, mut log_check) = (margin.plan, margin.base, margin.log_check);
        let is_slope = log_check.is_slope;
        // Average prediction design rows (`z` of [`DesignAliases`]); a factor contrast checks
        // both of its predictions.
        let contrast = matches!(col.deriv, Some((_, Some(_))));
        let mut z1 = vec![0.0; design_len];
        let mut z0 = vec![0.0; design_len];
        is_one_row = one_row.used;
        let mut sum = 0.0;
        let mut jsum = vec![0.0; p];
        let mut count = 0usize;
        let mut wsum = 0.0;
        let mut dropped_nonpos = false;
        let offsets = |use_offset: bool, obs_idx: usize| -> (f64, f64) {
            if use_offset {
                (
                    explicit_at_offset.unwrap_or(obs_offsets[obs_idx]),
                    explicit_at_offset2.unwrap_or(obs_offsets2[obs_idx]),
                )
            } else {
                (0.0, 0.0)
            }
        };
        let record_obs = opts.unconditional && !opts.nose;
        if record_obs {
            col_obs_vals[ci].reserve(group_obs_indices[col.over_group_idx].len());
        }
        let het_val_grad = |resp: Response, c: &[f64], off1: f64, off2: f64| -> (f64, Vec<f64>) {
            let eta = dot(&c[..p_eq1], &model.b[..p_eq1]) + off1;
            let zeta = dot(&c[p_eq1..], &model.b[p_eq1..]) + off2;
            let mut g_b = vec![0.0; p];
            match resp {
                Response::HetProbitXb => {
                    g_b[..p_eq1].copy_from_slice(&c[..p_eq1]);
                    (eta, g_b)
                }
                Response::HetProbitSigma => {
                    let sig = zeta.exp();
                    for k in p_eq1..p {
                        g_b[k] = sig * c[k];
                    }
                    (sig, g_b)
                }
                _ => {
                    let inv_sig = (-zeta).exp();
                    let v = eta * inv_sig;
                    let n = std_normal();
                    let phi = n.pdf(v);
                    let f_x = phi * inv_sig;
                    let f_z = -v * phi;
                    for k in 0..p_eq1 {
                        g_b[k] = f_x * c[k];
                    }
                    for k in p_eq1..p {
                        g_b[k] = f_z * c[k];
                    }
                    (n.cdf(v), g_b)
                }
            }
        };
        let het_deriv_grad = |resp: Response,
                              c: &[f64],
                              d: &[f64],
                              off1: f64,
                              off2: f64|
         -> (f64, Vec<f64>, f64, Vec<f64>) {
            let eta = dot(&c[..p_eq1], &model.b[..p_eq1]) + off1;
            let zeta = dot(&c[p_eq1..], &model.b[p_eq1..]) + off2;
            let eta_w = dot(&d[..p_eq1], &model.b[..p_eq1]);
            let zeta_w = dot(&d[p_eq1..], &model.b[p_eq1..]);
            let mut dy_db = vec![0.0; p];
            let mut ds_db = vec![0.0; p];
            match resp {
                Response::HetProbitXb => {
                    dy_db[..p_eq1].copy_from_slice(&c[..p_eq1]);
                    ds_db[..p_eq1].copy_from_slice(&d[..p_eq1]);
                    (eta, dy_db, eta_w, ds_db)
                }
                Response::HetProbitSigma => {
                    let sig = zeta.exp();
                    let slope = sig * zeta_w;
                    for k in p_eq1..p {
                        dy_db[k] = sig * c[k];
                        ds_db[k] = sig * (zeta_w * c[k] + d[k]);
                    }
                    (sig, dy_db, slope, ds_db)
                }
                _ => {
                    let inv_sig = (-zeta).exp();
                    let v = eta * inv_sig;
                    let v_w = eta_w * inv_sig - v * zeta_w;
                    let n = std_normal();
                    let yhat = n.cdf(v);
                    let phi = n.pdf(v);
                    let slope = phi * v_w;
                    let f_x = phi * inv_sig;
                    let f_z = -v * phi;
                    let c_x_scale = v * v_w + zeta_w;
                    let c_z_scale = (v * v - 1.0) * v_w;
                    for k in 0..p_eq1 {
                        dy_db[k] = f_x * c[k];
                        ds_db[k] = f_x * (d[k] - c_x_scale * c[k]);
                    }
                    for k in p_eq1..p {
                        dy_db[k] = f_z * c[k];
                        ds_db[k] = phi * (c_z_scale * c[k] - v * d[k]);
                    }
                    (yhat, dy_db, slope, ds_db)
                }
            }
        };
        // Prediction `k` at an observation whose design is loaded in `plan`.
        let prediction_jet = |k: usize, plan: &DesignPlan, obs_idx: usize| -> Jet {
            let (resp, use_offset) = target_preds[k];
            let (off, off2) = offsets(use_offset, obs_idx);
            let (c, d) = (&plan.active[..design_len], &plan.deriv[..design_len]);
            if resp.is_two_eq_sel() {
                let p = (p_eq1, p_eq2);
                let at = |resp: Response, (c, d): (&[f64], &[f64]), offsets| {
                    let d = Some(d).filter(|_| is_slope);
                    resp.jet_in_indices(&model.b, p, (c, d), offsets)
                };
                return match (resp, &plan.minus) {
                    (Response::Treated { .. }, Some(minus)) => {
                        let treated = treatment.as_ref().expect("the treatment of etregress");
                        let is_treated = match fixed.get(&treated.0) {
                            Some(Cov::Value(level)) => *level != 0.0,
                            _ => observed.row(obs_idx)[treated.1] != 0.0,
                        };
                        let less = |row: &[f64], minus: &[f64]| -> Vec<f64> {
                            let of_first = row.iter().zip(&minus[..p_eq1]).map(|(v, m)| v - m);
                            of_first.chain(row[p_eq1..].iter().copied()).collect()
                        };
                        let row = (less(c, &minus.active), less(d, &minus.deriv));
                        let effect = Response::Treated {
                            effect: true,
                            is_treated,
                        };
                        at(effect, (&row.0, &row.1), [off, off2])
                    }
                    // The offset of the second equation enters all predictions of counts.
                    (Response::ZeroInflated { .. }, _) => {
                        at(resp, (c, d), [off, offsets(true, obs_idx).1])
                    }
                    _ => at(resp, (c, d), [off, off2]),
                };
            }
            let eta = dot(c, b) + off;
            if let (Response::RandomMean, Some(part)) = (resp, &random_part) {
                return part.jet(&model.b, plan, design_len, (eta, dot(d, b)));
            }
            let asf = || ivprobit_asf_ctx.as_ref().expect("ivprobit ASF context");
            let (y, y_b, slope, slope_b) = match resp {
                _ if resp.is_hetprobit() && is_slope => het_deriv_grad(resp, c, d, off, off2),
                _ if resp.is_hetprobit() => {
                    let (y, y_b) = het_val_grad(resp, c, off, off2);
                    (y, y_b, 0.0, Vec::new())
                }
                Response::IvprobitAsf if is_slope => {
                    asf().deriv_and_grad(obs_idx, c, d, eta, dot(d, b))
                }
                Response::IvprobitAsf => {
                    let (y, y_b) = asf().val_and_grad(obs_idx, c, eta);
                    (y, y_b, 0.0, Vec::new())
                }
                _ => {
                    let ((y, g1, g2), eta_x) = (resp.jet(eta), dot(d, b));
                    let (mut y_b, mut slope_b) = (vec![0.0; p], vec![0.0; p]);
                    add_scaled(&mut y_b[..p_eq1], c, g1);
                    add_scaled(&mut slope_b[..p_eq1], c, g2 * eta_x);
                    add_scaled(&mut slope_b[..p_eq1], d, g1);
                    if let Some(anc) = anc_idx
                        && resp.has_ancillary_deriv()
                    {
                        y_b[anc] = resp.g_anc(eta);
                        slope_b[anc] = resp.g1_anc(eta) * eta_x;
                        resp.spread_shift(&mut y_b[p_eq1..]);
                        resp.spread_shift(&mut slope_b[p_eq1..]);
                    }
                    (y, y_b, g1 * eta_x, slope_b)
                }
            };
            Jet {
                y,
                y_b,
                slope,
                slope_b,
            }
        };
        let jet_at = |plan: &DesignPlan, obs_idx: usize| match &function {
            Some(function) => {
                let prediction = |k| prediction_jet(k, plan, obs_idx);
                let row = (obs_idx, one_row.used);
                function.jet(session, &model.b, (plan, plan_len), row, prediction)
            }
            None => Ok(prediction_jet(col.pred_idx, plan, obs_idx)),
        };
        if let (false, Some(function)) = (is_checked, &function) {
            is_checked = true;
            let rows = || group_obs_indices.iter().flatten().copied();
            function.check_sample(&plan_design, &observed, rows(), |plan, obs| {
                let prediction = |k| prediction_jet(k, plan, obs);
                function.jet(
                    session,
                    &model.b,
                    (plan, plan_len),
                    (obs, false),
                    prediction,
                )
            })?;
        }
        let mut remaining = margin.rows;
        if let Some(sums) = margin.sums {
            (count, sum, wsum) = (remaining.len(), sums.sum, sums.wsum);
            (z1, z0) = (sums.z1, sums.z0);
            jsum[..p_eq1].copy_from_slice(&sums.jsum);
            if let Some(anc) = anc_idx.filter(|_| margin.has_ancillary) {
                jsum[anc] = sums.ancillary;
            }
            if let Some(recorded) = margin.recorded {
                col_obs_vals[ci] = recorded;
            }
            remaining = &[];
        }
        if let Some(bundle) = bundle
            && let Some(mut sums) = bundle.sums
        {
            (count, sum, wsum) = (remaining.len(), sums.sum[0], sums.wsum);
            (z1, z0) = (sums.z1, sums.z0);
            jsum = sums.jsum.swap_remove(0);
            log_check = bundle.log_checks[0];
            if let Some(recorded) = bundle.recorded {
                col_obs_vals[ci] = recorded;
            }
            remaining = &[];
        }
        for &obs_idx in remaining {
            let obs = observed.row(obs_idx);
            plan1.load(obs);
            let (obs_off, _) = offsets(col_use_offset, obs_idx);
            let w = obs_weights[obs_idx];
            count += 1;
            wsum += w;
            let obs_contrib: f64;
            match &col.deriv {
                None => {
                    add_scaled(&mut z1, &plan1.raw, w);
                    let c = plan1.active.as_slice();
                    if by_jets {
                        let jet = jet_at(&plan1, obs_idx)?;
                        if !log_check.usable(&[&jet], w) {
                            continue;
                        }
                        obs_contrib = jet.y;
                        sum += w * jet.y;
                        add_scaled(&mut jsum, &jet.y_b, w);
                    } else {
                        let eta = dot(c, b) + obs_off;
                        let (g_val, g1_val, _) = col_response.jet(eta);
                        obs_contrib = g_val;
                        sum += w * g_val;
                        add_scaled(&mut jsum[..p_eq1], c, w * g1_val);
                        if let Some(anc) = anc_idx
                            && col_response.has_ancillary_deriv()
                        {
                            jsum[anc] += w * col_response.g_anc(eta);
                        }
                    }
                }
                Some((_, Some(_))) => {
                    let plan0 = plan0.as_mut().expect("a contrast has a base plan");
                    plan0.load(obs);
                    add_scaled(&mut z1, &plan1.raw, w);
                    add_scaled(&mut z0, &plan0.raw, w);
                    let (c1, c0) = (plan1.active.as_slice(), plan0.active.as_slice());
                    if by_jets {
                        let (jet1, jet0) = (jet_at(&plan1, obs_idx)?, jet_at(plan0, obs_idx)?);
                        if !log_check.usable(&[&jet1, &jet0], w) {
                            continue;
                        }
                        let (y1, g1b, y0, g0b) = (jet1.y, jet1.y_b, jet0.y, jet0.y_b);
                        match deriv_kind.unwrap_or(DerivKind::Dydx) {
                            DerivKind::Eydx => {
                                if !log_check.contrast(y1, y0) {
                                    continue;
                                }
                                obs_contrib = y1.ln() - y0.ln();
                                sum += w * obs_contrib;
                                for k in 0..p {
                                    jsum[k] += w * (g1b[k] / y1 - g0b[k] / y0);
                                }
                            }
                            _ => {
                                obs_contrib = y1 - y0;
                                sum += w * obs_contrib;
                                for k in 0..p {
                                    jsum[k] += w * (g1b[k] - g0b[k]);
                                }
                            }
                        }
                    } else {
                        let eta1 = dot(c1, b) + obs_off;
                        let eta0 = dot(c0, b) + obs_off;
                        let (y1, d1, _) = col_response.jet(eta1);
                        let (y0, d0, _) = col_response.jet(eta0);
                        let pairs = c1.iter().zip(c0);
                        match deriv_kind.unwrap_or(DerivKind::Dydx) {
                            DerivKind::Eydx => {
                                if !log_check.contrast(y1, y0) {
                                    continue;
                                }
                                obs_contrib = y1.ln() - y0.ln();
                                sum += w * obs_contrib;
                                for (j, (x1, x0)) in jsum[..p_eq1].iter_mut().zip(pairs) {
                                    *j += w * (d1 * x1 / y1 - d0 * x0 / y0);
                                }
                                if let Some(anc) = anc_idx
                                    && col_response.has_ancillary_deriv()
                                {
                                    jsum[anc] += w
                                        * (col_response.g_anc(eta1) / y1
                                            - col_response.g_anc(eta0) / y0);
                                }
                            }
                            _ => {
                                obs_contrib = y1 - y0;
                                sum += w * obs_contrib;
                                for (j, (x1, x0)) in jsum[..p_eq1].iter_mut().zip(pairs) {
                                    *j += w * (d1 * x1 - d0 * x0);
                                }
                                if let Some(anc) = anc_idx
                                    && col_response.has_ancillary_deriv()
                                {
                                    jsum[anc] +=
                                        w * (col_response.g_anc(eta1) - col_response.g_anc(eta0));
                                }
                            }
                        }
                    }
                }
                Some((_, None)) => {
                    add_scaled(&mut z1, &plan1.raw, w);
                    let (c, d) = (plan1.active.as_slice(), plan1.deriv.as_slice());
                    let xv = plan1.x;
                    if by_jets {
                        let jet = jet_at(&plan1, obs_idx)?;
                        if !log_check.usable(&[&jet], w) {
                            continue;
                        }
                        let (yhat, dy_db, slope, ds_db) = (jet.y, jet.y_b, jet.slope, jet.slope_b);
                        match deriv_kind.unwrap_or(DerivKind::Dydx) {
                            DerivKind::Dydx => {
                                obs_contrib = slope;
                                sum += w * slope;
                                for k in 0..p {
                                    jsum[k] += w * ds_db[k];
                                }
                            }
                            DerivKind::Dyex => {
                                obs_contrib = slope * xv;
                                sum += w * obs_contrib;
                                for k in 0..p {
                                    jsum[k] += w * ds_db[k] * xv;
                                }
                            }
                            DerivKind::Eydx | DerivKind::Eyex => {
                                if function.is_some()
                                    || random_part.is_some()
                                    || matches!(
                                        col_response,
                                        Response::Eq1Linear
                                            | Response::Eq2Linear
                                            | Response::ZeroInflated { .. }
                                    )
                                {
                                    log_check.slope(yhat);
                                } else if col_response.is_two_eq_sel()
                                    && !(yhat > 0.0 && yhat.is_finite())
                                {
                                    count -= 1;
                                    wsum -= w;
                                    for (acc, &rv) in z1.iter_mut().zip(&plan1.raw) {
                                        *acc -= w * rv;
                                    }
                                    dropped_nonpos = true;
                                    continue;
                                }
                                let scale = if deriv_kind == Some(DerivKind::Eyex) {
                                    xv
                                } else {
                                    1.0
                                };
                                obs_contrib = scale * slope / yhat;
                                sum += w * obs_contrib;
                                for k in 0..p {
                                    jsum[k] += w * scale * (ds_db[k] * yhat - slope * dy_db[k])
                                        / (yhat * yhat);
                                }
                            }
                        }
                    } else {
                        let eta = dot(c, b) + obs_off;
                        let eta_x = dot(d, b);
                        let (yhat, g1_val, g2_val) = col_response.jet(eta);
                        let slope = g1_val * eta_x;
                        let terms = jsum[..p_eq1].iter_mut().zip(c.iter().zip(d));
                        match deriv_kind.unwrap_or(DerivKind::Dydx) {
                            DerivKind::Dydx => {
                                obs_contrib = slope;
                                sum += w * slope;
                                for (j, (ck, dk)) in terms {
                                    *j += w * (g2_val * eta_x * ck + g1_val * dk);
                                }
                                if let Some(anc) = anc_idx
                                    && col_response.has_ancillary_deriv()
                                {
                                    jsum[anc] += w * col_response.g1_anc(eta) * eta_x;
                                }
                            }
                            DerivKind::Dyex => {
                                obs_contrib = slope * xv;
                                sum += w * obs_contrib;
                                for (j, (ck, dk)) in terms {
                                    *j += w * (g2_val * eta_x * ck + g1_val * dk) * xv;
                                }
                                if let Some(anc) = anc_idx
                                    && col_response.has_ancillary_deriv()
                                {
                                    jsum[anc] += w * col_response.g1_anc(eta) * eta_x * xv;
                                }
                            }
                            DerivKind::Eydx | DerivKind::Eyex => {
                                log_check.slope(yhat);
                                let scale = if deriv_kind == Some(DerivKind::Eyex) {
                                    xv
                                } else {
                                    1.0
                                };
                                obs_contrib = scale * slope / yhat;
                                sum += w * obs_contrib;
                                for (j, (ck, dk)) in terms {
                                    let dslope = g2_val * eta_x * ck + g1_val * dk;
                                    let dyhat = g1_val * ck;
                                    *j +=
                                        w * scale * (dslope * yhat - slope * dyhat) / (yhat * yhat);
                                }
                                if let Some(anc) = anc_idx
                                    && col_response.has_ancillary_deriv()
                                {
                                    let dslope = col_response.g1_anc(eta) * eta_x;
                                    let dyhat = col_response.g_anc(eta);
                                    jsum[anc] +=
                                        w * scale * (dslope * yhat - slope * dyhat) / (yhat * yhat);
                                }
                            }
                        }
                    }
                }
            }
            if record_obs {
                col_obs_vals[ci].push((obs_idx, obs_contrib));
            }
        }
        if count == 0 || wsum <= 0.0 {
            if dropped_nonpos {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
            return Err(SessionError::runtime(2000, "no observations"));
        }
        let (check, equation) = match (e_cmd.as_str(), col_response) {
            ("zinb", Response::Eq2Linear) => (&inflation_check, p_eq1..design_len),
            ("zinb", response) if response.is_parameter() => (&None, 0..0),
            _ => (&estimability, 0..p_eq1),
        };
        if let Some(check) = check {
            let mean_slice = |z: &[f64], add_cons: bool| -> Vec<f64> {
                let mut v: Vec<f64> = z.iter().map(|val| val / wsum).collect();
                if add_cons {
                    v.push(1.0);
                }
                v
            };
            let of =
                |z: &[f64]| check.reldif(&mean_slice(&z[equation.clone()], clogit_virtual_cons));
            let mut reldif = of(&z1);
            if contrast {
                reldif = reldif.max(of(&z0));
            }
            if let Some(check2) = &estimability_eq2 {
                reldif = reldif.max(check2.reldif(&mean_slice(&z1[p_eq1..], true)));
                if contrast {
                    reldif = reldif.max(check2.reldif(&mean_slice(&z0[p_eq1..], true)));
                }
            }
            nonestimable[ci] = reldif > estim_tol;
        }
        // Black-box Stata 19.5: `vce(unconditional)` needs a value of `expression()` for every slope,
        // else r(111), and for every contrast, else r(100). The first slope that fails decides, then
        // the contrasts, where r(459) comes first.
        let needs_value = opts.unconditional && opts.is_expression;
        if needs_value && (is_slope || contrast) && log_check.is_empty() {
            let message = "expression() has no value for a derivative";
            if is_slope {
                return Err(SessionError::runtime(111, message));
            }
            contrast_error.get_or_insert(SessionError::runtime(100, message));
            continue;
        }
        // It divides by the weight of all observations, with those that `expression()` leaves out.
        col_wsums[ci] = wsum;
        let weight = is_fweight.then_some(wsum.round());
        col_n[ci] = log_check.count(count, weight, model_n as f64) as usize;
        // Black-box Stata 19.5: a linear margin that needs the data also counts those of weight 0,
        // but not with an offset, be it that of another equation.
        let has_offset = col_use_offset && (est_offset.is_some() || active_offset2.is_some());
        if plain_xb && !has_offset && col.deriv.is_none() && !one_row.used {
            let group = over_groups[col.over_group_idx].iter();
            let levels: Vec<i64> = group.map(|(_, level)| *level).collect();
            col_n[ci] += weightless.get(&levels).copied().unwrap_or(0);
        }
        nonestimable[ci] |= one_row.lacks_lag;
        if !nonestimable[ci] {
            match log_check.settle(contrast, (&mut sum, &mut jsum), &mut wsum) {
                Err(error) if needs_value && contrast => {
                    contrast_error = Some(error);
                    continue;
                }
                settled => nonestimable[ci] = !settled?,
            }
        }
        if nonestimable[ci] {
            // Black-box Stata 19.5: a non-estimable margin posts `r(_N)` = e(N).
            col_n[ci] = model_n;
            continue;
        }
        if reads_levels {
            let deriv = col.deriv.as_ref();
            let moves = has_effects || shifts;
            check_levels(&fixed, &covariates, &random_factors, deriv, moves)?;
        }
        if !sum.is_finite() || jsum.iter().any(|v| !v.is_finite()) {
            return Err(SessionError::runtime(
                322,
                "could not calculate numerical derivatives -- flat or discontinuous region encountered",
            ));
        }
        est[ci] = sum / wsum;
        if !by_jets {
            col_response.spread_shift(&mut jsum[p_eq1..]);
        }
        jac[ci] = jsum.into_iter().map(|v| v / wsum).collect();
    }

    if let Some(error) = contrast_error {
        return Err(error);
    }

    // Black-box Stata 19.5: `r(_N)` and `r(Jacobian)` cover the grid of the plain run, whatever
    // the run compares.
    let cells: Vec<MarginCell<'_>> = columns.iter().map(MarginColumn::cell).collect();
    let env_of = |cell: &MarginCell<'_>| &at_envs_by_group[cell.at][cell.over];
    let is_constant =
        |cell: &MarginCell<'_>| !uses_offset && cell.is_constant(&opts, &covariates, env_of(cell));
    let constant = cells.last().is_some_and(is_constant);
    let named_c1 = |cell: &MarginCell<'_>| n_pred == 1 && is_constant(cell);
    let n_matrix = cell_counts(named_c1, &cells, |ci| col_n[ci] as f64);
    let jac_matrix = matrix(
        cells.iter().map(|c| c.stripe.clone()).collect(),
        model.stripes.clone(),
        jac.iter().flatten().copied().collect(),
    );
    let order = listed_margins(compares, &cells, ml_terms.len());
    let grid = PlainGrid::new(order, &cells, &est, &jac, &nonestimable, opts.nose);
    reorder(&mut columns, &grid.order);
    reorder(&mut est, &grid.order);
    reorder(&mut jac, &grid.order);
    reorder(&mut nonestimable, &grid.order);
    reorder(&mut col_wsums, &grid.order);
    if !col_obs_vals.is_empty() {
        reorder(&mut col_obs_vals, &grid.order);
    }
    m = columns.len();

    // Compute linearized unconditional VCE BEFORE contrast transforms so contrasts (`r.g`,
    // `over(r.g)`) propagate `C V_uncond C'` rather than falling back to delta VCE.
    let v_uncond = if opts.unconditional && !opts.nose {
        compute_unconditional_vce(
            session,
            &model,
            &e,
            &e_cmd,
            link_response,
            &design,
            &covariates,
            &wtype_str,
            &est_offset,
            &rows,
            &columns,
            &col_obs_vals,
            &group_obs_indices,
            &col_wsums,
            &est,
            &jac,
            &nonestimable,
            (&sample, opts.noesample),
            opts.is_expression || matches!(e_cmd.as_str(), "etregress" | "weibull" | "ereg"),
            (p_eq1, p_eq2),
            survey.as_ref(),
        )
    } else {
        None
    };
    let (mut v_uncond_opt, n_clust) = v_uncond.unzip();
    if v_uncond_opt.as_ref().is_some_and(Vec::is_empty) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if v_uncond_opt.iter().flatten().any(|v| !v.is_finite()) {
        return Err(SessionError::runtime(504, "matrix has missing values"));
    }
    if opts.unconditional && !opts.nose && v_uncond_opt.is_none() {
        return Err(SessionError::not_implemented(format!(
            "margins, vce(unconditional) after this {e_cmd} model",
        )));
    }

    let pre_contrast_stripes: Vec<(String, String)> =
        columns.iter().map(|c| c.stripe.clone()).collect();
    // Apply unified `r.` / `rb#.` / `over(r.)` / `margins, contrast[(subopts)]` transformation.
    let contrast_applied = apply_margins_contrasts(
        session,
        &contrast_meta(&columns),
        &pre_contrast_stripes,
        &est,
        &jac,
        &nonestimable,
        v_uncond_opt.as_deref(),
        &over_groups,
        n_pred,
        n_at,
        &contrast_vars,
        &ml_factors,
        &|var: &str| level_counts(&observed, &obs_weights, constant, var),
        opts.contrast.as_ref(),
    )?;
    let is_contrast_active = contrast_applied.is_some();
    let mut contrast_bases: ContrastBases = HashMap::new();
    let mut contrast_operators = false;
    let mut contrast_l_matrix: Option<StataMatrix> = None;
    let mut contrast_wald_groups: Vec<WaldGroup> = Vec::new();
    if let Some(ca) = contrast_applied {
        columns = contrast_columns(ca.items, ca.stripes, at_active);
        est = ca.est;
        jac = ca.jac;
        nonestimable = ca.nonestimable;
        if let Some(vn) = ca.v_uncond {
            v_uncond_opt = Some(vn);
        }
        contrast_bases = ca.contrast_bases;
        contrast_operators = ca.operators;
        contrast_l_matrix = Some(grid.widen(ca.l_matrix));
        contrast_wald_groups = ca.wald_groups;
        m = columns.len();
    }

    // V = linearized unconditional VCE when `vce(unconditional)` is requested (incorporating
    // both covariate-sampling variability and estimation score influence), else delta V = J e(V) J'.
    let mut v = vec![0.0; m * m];
    let mut computed_uncond = false;
    if let Some(v_uncond) = v_uncond_opt {
        v = v_uncond;
        computed_uncond = true;
    }
    if !opts.nose && !computed_uncond {
        // Black-box Stata 19.5: `areg` slopes stay exact for a regressor whose level dwarfs its
        // spread, but the variance of a margin's level cancels to rounding noise there (r(498)).
        // Slopes and contrasts have no level, so theirs may be 0.
        if e_cmd == "areg" {
            let stat = |name: &str| e.get_scalar(name).and_then(scalar_f64).unwrap_or(f64::NAN);
            // The variance of a mean, for margins whose variance is 0, such as the overall one
            // with clusters of the absorbed variable. Their rounding noise is harmless below it.
            let of_a_mean = stat("rmse").powi(2) / stat("N");
            let cons = model.stripes.iter().position(|(_, name)| name == "_cons");
            let of_levels = |name: &str| {
                name.split('#')
                    .all(|part| part.starts_with(|c: char| c.is_ascii_digit()))
            };
            let lost = |row: &[f64]| {
                let by_cons = cons.map_or(0.0, |c| row[c]);
                // Averages can leave 1e-16 of `_cons` in a contrast of factor levels.
                let by_levels = (row.iter().zip(&model.stripes))
                    .filter(|(_, (_, name))| of_levels(name))
                    .fold(0.0f64, |most, (by, _)| most.max(by.abs()));
                if by_cons.abs() <= 1e-12 * by_levels {
                    return false;
                }
                let (mut variance, mut terms) = (0.0f64, 0.0f64);
                for a in 0..p {
                    for b in 0..p {
                        let term = row[a] * model.v[a * p + b] * row[b];
                        variance += term;
                        terms += term.abs();
                    }
                }
                f64::EPSILON * terms > 0.01 * variance.max(by_cons * by_cons * of_a_mean)
            };
            if jac.iter().any(|row| lost(row)) {
                return Err(SessionError::runtime(
                    498,
                    "prediction is a function of possibly stochastic quantities other than e(b)",
                ));
            }
        }
        v = delta_variance(threads, &jac, &model.v);
    }

    let is_factor = |v: &str| factor_of(v).is_some();
    let (r_at, atstats) = build_at_matrix_and_stats(
        &design,
        &covariates,
        &factors,
        &at_points,
        &at_opt_indices,
        &at_envs_by_group,
        &over_groups,
        at_active,
        &opts,
    );

    // Labels.
    let model_depvar = e
        .get_macro("depvar")
        .map(str::to_string)
        .unwrap_or_else(|| model.depvar.clone());
    let label = |response: Response, uses_offset: bool, spec: &MarginsPredictSpec| match response {
        _ if e_cmd == "zinb" => {
            response.zinb_label(&model_depvar, spec.stat.as_deref() == Some("ir"))
        }
        Response::Treated { effect: true, .. } => "Conditional treatment effect".to_string(),
        Response::Treated { is_treated, .. } => {
            let (e, c) = if is_treated { ("e", 1) } else { ("E", 0) };
            format!(
                "{e}({sel_eq1_name}|{}={c})",
                if is_treated { "c" } else { "C" }
            )
        }
        Response::ZeroInflated { .. } => unreachable!("a prediction after zinb"),
        _ if e_cmd == "glm" && !matches!(spec.stat.as_deref(), Some("xb" | "eta")) => {
            format!("Predicted mean {model_depvar}")
                .trim_end()
                .to_string()
        }
        Response::Linear
            if matches!(
                e_cmd.as_str(),
                "mixed" | "xtmixed" | "xtmelogit" | "meta meregress"
            ) =>
        {
            "Linear prediction, fixed portion".to_string()
        }
        Response::Linear if e_cmd == "meglm" => {
            if !melogit_has_re {
                "Linear prediction".to_string()
            } else if spec.stat.as_deref() == Some("eta") {
                "Marginal linear prediction".to_string()
            } else {
                "Linear prediction, fixed portion only".to_string()
            }
        }
        Response::Linear if matches!(e_cmd.as_str(), "newey" | "rreg" | "xtpcse" | "xtgls") => {
            "Fitted values".to_string()
        }
        Response::Linear if e_cmd == "meta regress" => {
            "Fitted values; fixed portion (xb)".to_string()
        }
        Response::Linear if e_cmd == "xtgee" => {
            if est_offset.is_some() && spec.stat.as_deref() != Some("xb") {
                if uses_offset {
                    "Linear prediction considering offset".to_string()
                } else {
                    "Linear prediction not considering offset".to_string()
                }
            } else {
                "Linear prediction".to_string()
            }
        }
        Response::Linear if e_cmd == "ivprobit" => {
            if spec.stat.as_deref() == Some("xb") {
                "Linear prediction".to_string()
            } else {
                "Fitted values".to_string()
            }
        }
        Response::IvprobitAsf => "Average structural function probabilities".to_string(),
        Response::Probit if e_cmd == "ivprobit" => {
            if spec.stat.as_deref() == Some("pr_fixedasf") {
                "Fixed structural function probabilities".to_string()
            } else {
                "Average structural function probabilities".to_string()
            }
        }
        Response::BvnProb { s1, s2 } => {
            let v1 = if s1 > 0.0 { 1 } else { 0 };
            let v2 = if s2 > 0.0 { 1 } else { 0 };
            format!("Pr({sel_eq1_name}={v1},{sel_eq2_name}={v2})")
        }
        Response::BvnCond { cond_on_eq2 } => {
            if cond_on_eq2 {
                format!("Pr({sel_eq1_name}=1|{sel_eq2_name}=1)")
            } else {
                format!("Pr({sel_eq2_name}=1|{sel_eq1_name}=1)")
            }
        }
        Response::Eq1Probit => format!("Pr({sel_eq1_name}=1)"),
        Response::Eq2Probit => {
            if e_cmd == "biprobit" {
                format!("Pr({sel_eq2_name}=1)")
            } else {
                format!("Pr({sel_eq2_name})")
            }
        }
        Response::Eq1Linear => {
            if matches!(e_cmd.as_str(), "heckman" | "etregress") {
                "Linear prediction".to_string()
            } else {
                format!("Linear prediction of {sel_eq1_name}")
            }
        }
        Response::Eq2Linear => format!("Linear prediction of {sel_eq2_name}"),
        Response::HeckmanYcond => format!("E({sel_eq1_name}|Zg>0)"),
        Response::HeckmanYexpected => format!("E({sel_eq1_name}*|Pr({sel_eq2_name}))"),
        Response::HeckmanMills => "Mills' ratio".to_string(),
        Response::Linear
            if spec.outcome.is_none() && matches!(e_cmd.as_str(), "logit" | "logistic") =>
        {
            "Linear prediction (log odds)".to_string()
        }
        Response::Linear | Response::HetProbitXb => "Linear prediction".to_string(),
        Response::HetProbitCm => {
            if model_depvar.is_empty() {
                "Conditional mean".to_string()
            } else {
                format!("Conditional mean of {model_depvar}")
            }
        }
        Response::HetProbitSigma => "Sigma".to_string(),
        Response::Logistic | Response::Probit if e_cmd == "fracreg" => {
            if model_depvar.is_empty() {
                "Conditional mean".to_string()
            } else {
                format!("Conditional mean of {model_depvar}")
            }
        }
        Response::Logistic if e_cmd == "clogit" => {
            if model_depvar.is_empty() {
                "Pr(fixed effect is 0)".to_string()
            } else {
                format!("Pr({model_depvar}|fixed effect is 0)")
            }
        }
        Response::Logistic if e_cmd == "xtlogit" => {
            if model_depvar.is_empty() {
                "Pr(y=1 | u_i=0)".to_string()
            } else {
                format!("Pr({model_depvar}=1 | u_i=0)")
            }
        }
        Response::Probit if e_cmd == "xtprobit" => {
            if model_depvar.is_empty() {
                "Pr(y=1 | u_i=0)".to_string()
            } else {
                format!("Pr({model_depvar}=1 | u_i=0)")
            }
        }
        Response::Logistic | Response::PoissonExp if e_cmd == "meglm" => {
            if !melogit_has_re {
                "Predicted mean".to_string()
            } else {
                "Predicted mean, fixed portion only".to_string()
            }
        }
        Response::Logistic if e_cmd == "xtmelogit" => {
            "Predicted mean, fixed portion only".to_string()
        }
        Response::RandomMean => "Marginal predicted mean".to_string(),
        Response::ReLogitPr { .. } if matches!(e_cmd.as_str(), "meglm" | "xtmelogit") => {
            "Marginal predicted mean".to_string()
        }
        Response::ReLogitPr { .. } | Response::ReProbitPr { .. } => {
            if model_depvar.is_empty() {
                "Pr(y=1)".to_string()
            } else {
                format!("Pr({model_depvar}=1)")
            }
        }
        Response::Logistic | Response::Probit if e_cmd == "xtgee" => {
            let base = if model_depvar.is_empty() {
                "Pr(y != 0)".to_string()
            } else {
                format!("Pr({model_depvar} != 0)")
            };
            if est_offset.is_some() {
                if uses_offset {
                    format!("{base} considering offset")
                } else {
                    format!("{base} not considering offset")
                }
            } else {
                base
            }
        }
        Response::Probit if e_cmd == "heckprobit" => {
            if model_depvar.is_empty() {
                "Pr(y=1)".to_string()
            } else {
                format!("Pr({model_depvar}=1)")
            }
        }
        Response::Logistic | Response::Probit => {
            if model_depvar.is_empty() {
                "Pr".to_string()
            } else {
                format!("Pr({model_depvar})")
            }
        }
        Response::PoissonExp if e_cmd == "xtgee" => {
            if est_offset.is_some() {
                if uses_offset {
                    "Exponentiated linear prediction considering offset".to_string()
                } else {
                    "Exponentiated linear prediction not considering offset".to_string()
                }
            } else {
                "Exponentiated linear prediction".to_string()
            }
        }
        Response::SurvivalTime { is_mean, .. } => {
            let what = if is_mean { "mean" } else { "median" };
            format!("Predicted {what} {}", model.depvar)
        }
        Response::PoissonExp | Response::ShiftedExp { .. } => {
            let stat = spec.stat.as_deref();
            if stat == Some("nu0") {
                "Predicted number of events (assuming u_i=0)".to_string()
            } else if stat == Some("iru0") {
                "Predicted incidence rate (assuming u_i=0)".to_string()
            } else if matches!(response, Response::ShiftedExp { .. }) {
                format!("Marginal predicted mean ({model_depvar})")
            } else if e_cmd == "cox" {
                "Predicted hazard ratio".to_string()
            } else if spec.stat.as_deref() == Some("ir") {
                "Predicted incidence rate".to_string()
            } else {
                "Predicted number of events".to_string()
            }
        }
        Response::TobitPr { ll, ul, .. }
        | Response::TobitYstar { ll, ul, .. }
        | Response::TobitE { ll, ul, .. } => tobit_predict_label(response, &model_depvar, ll, ul),
    };
    let predictions = target_preds.iter().zip(&normalized_preds);
    let predictions = predictions.filter(|_| function.is_none());
    let own_label = e.get_macro(posted::OWN_LABEL);
    let predict_labels: Vec<String> = predictions
        .map(|(&(response, uses_offset), spec)| match own_label {
            Some(own) => own.to_string(),
            None => label(response, uses_offset, spec),
        })
        .collect();
    let predict_exprs = normalized_preds.iter().map(MarginsPredictSpec::expr_string);
    let predict_exprs: Vec<String> = predict_exprs.collect();
    let pwcompare = pwcompare_applies(
        &opts,
        !ml_terms.is_empty(),
        over_groups.len(),
        columns.iter().map(|c| (&c.deriv, c.term_idx)),
    )?;
    let r_cmd = if pwcompare {
        "pwcompare"
    } else if is_contrast_active {
        "contrast"
    } else {
        "margins"
    };
    let title = margins_title(
        &covariates,
        &is_factor,
        &at_points,
        &ml_terms,
        &columns
            .iter()
            .filter_map(|c| c.deriv.as_ref().map(|(v, _)| v.as_str()))
            .collect::<Vec<_>>(),
        r_cmd,
        &opts,
    );
    // Black-box Stata 19.5: the panel estimators name their default statistic.
    let expression = match (normalized_preds.as_slice(), response) {
        _ if function.is_some() => opts.expression.clone().unwrap_or_default(),
        ([only], Response::ReLogitPr { .. } | Response::ReProbitPr { .. })
            if only.raw_arg.trim().is_empty()
                && matches!(e_cmd.as_str(), "xtlogit" | "xtprobit") =>
        {
            "predict(pr)".to_string()
        }
        ([only], Response::Logistic)
            if only.raw_arg.trim().is_empty() && matches!(e_cmd.as_str(), "xtlogit" | "clogit") =>
        {
            "predict(pu0)".to_string()
        }
        ([only], Response::ShiftedExp { .. }) if only.raw_arg.trim().is_empty() => {
            "predict(n)".to_string()
        }
        ([only], _) => only.expr_string(),
        _ => "predict()".to_string(),
    };
    // Black-box Stata 19.5: for `dydx(factor)` base equations with an explicit inner term
    // (marginlist, `over()`, or `at()`), `r(b)` and `r(table)` mark the inner terms omitted
    // (`1b.g2:0bno.ov1#1bno.g1`), while `r(V)`, `r(Jacobian)`, `r(error)`, and `r(_N)` retain
    // the plain stripes (`1b.g2:0bn.ov1#1bn.g1`).
    let plain_stripes: Vec<(String, String)> = columns.iter().map(|c| c.stripe.clone()).collect();
    // Black-box Stata 19.5: `contrast`, `pwcompare`, and `nose` runs mark nothing omitted.
    let marks_omitted = r_cmd == "margins" && !opts.nose;
    let model_vcetype = e.get_macro("vcetype").unwrap_or_default().to_string();
    let model_vce = e.get_macro("vce").unwrap_or_default().to_string();

    let mut scalars: BTreeMap<String, StataScalar> = BTreeMap::new();
    let k_at = if at_active { opts.at.len().max(1) } else { 0 };
    for (key, val) in [
        ("N", n_obs),
        ("k_at", k_at as f64),
        ("numeric", f64::from(xt_count_normal)),
    ] {
        scalars.insert(key.to_string(), StataScalar::from_f64(val));
    }
    if opts.subpop.is_some() || n_left_out > 0.0 {
        let n_sub = StataScalar::from_f64(n_obs - n_left_out);
        scalars.insert("N_sub".to_string(), n_sub);
    }
    let clustered = opts.unconditional && !opts.nose && model_vce == "cluster";
    if clustered && let Some(n) = n_clust.or(e.get_scalar("N_clust").and_then(scalar_f64)) {
        scalars.insert("N_clust".to_string(), StataScalar::from_f64(n));
    }
    insert_run_counts(
        &mut scalars,
        &opts,
        &e_cmd,
        [over_groups.len(), ml_terms.len()],
        &pred_is_xb,
        |i| {
            let stat = normalized_preds.get(i).and_then(|s| s.stat.as_deref());
            stat.is_some_and(|stat| stat.starts_with("xb"))
        },
    );
    if use_t && let Some(d) = df_r {
        scalars.insert("df_r".to_string(), StataScalar::from_f64(d));
    }
    let mut macros: BTreeMap<String, String> = BTreeMap::new();
    insert_prediction_macros(&mut macros, &predict_labels, &predict_exprs);
    for (key, val) in [
        (
            "cmdline",
            format!("margins {}", rest.trim()).trim().to_string(),
        ),
        ("est_cmd", e_cmd.clone()),
        (
            "est_cmdline",
            e.get_macro("cmdline").unwrap_or_default().to_string(),
        ),
        ("est_depvar", model_depvar.clone()),
        ("title", title.clone()),
        ("expression", expression.clone()),
        (
            "vce",
            if opts.nose {
                ""
            } else if opts.unconditional {
                "unconditional"
            } else {
                "delta"
            }
            .to_string(),
        ),
        (
            "vcetype",
            if opts.nose {
                ""
            } else if opts.unconditional && !is_svy {
                "Unconditional"
            } else if opts.unconditional {
                "Linearized"
            } else {
                "Delta-method"
            }
            .to_string(),
        ),
        ("model_vce", model_vce),
        ("model_vcetype", model_vcetype),
        (
            "clustvar",
            e.get_macro("clustvar")
                .filter(|_| clustered)
                .unwrap_or_default()
                .to_string(),
        ),
        ("emptycells", opts.emptycells().to_string()),
    ] {
        if !val.is_empty() {
            macros.insert(key.to_string(), val);
        }
    }
    insert_derivative_macros(&mut macros, &opts, &derivatives);
    if !over_vars.is_empty() {
        let joined = over_vars.join(" ");
        macros.insert("over".to_string(), joined.clone());
        macros.insert("by".to_string(), joined);
    }
    for (i, words) in atstats.iter().enumerate() {
        macros.insert(format!("atstats{}", i + 1), words.clone());
    }
    if !ml_terms.is_empty() {
        macros.insert(
            "margins".to_string(),
            ml_terms
                .iter()
                .map(|t| t.vars.join("#"))
                .collect::<Vec<_>>()
                .join(" "),
        );
    }

    let levels = TableLevels::new(
        &opts,
        is_contrast_active,
        pwcompare,
        contrast_operators,
        level,
        crate::runtime::ado_spine::confidence_level(session),
    );
    let cells: Vec<_> = columns.iter().map(MarginColumn::cell).collect();
    let margins = Margins {
        grid: Some(&grid),
        stripes: &plain_stripes,
        est: &est,
        v: &v,
        nonestimable: &nonestimable,
        use_t,
        df_r,
    };
    let mut tables = run_tables(
        &margins,
        comparison_keys(&cells, !is_contrast_active),
        &opts,
        pwcompare,
        &levels,
        marks_omitted,
    )?;
    let mut r = crate::session::ReturnStore::default();
    (r.scalars, r.macros) = (scalars.into(), macros);
    r.set_matrix("Jacobian", jac_matrix);
    r.set_matrix("_N", n_matrix);
    if at_active {
        r.set_matrix("at", r_at.clone());
    }
    let is_factor =
        |term: &DydxTerm| matches!(term, DydxTerm::Factor { levels, .. } if levels.len() > 1);
    let results = RunResults {
        opts: &opts,
        model: &model,
        margins,
        tables: &mut tables,
        rows: &rows,
        posted_sample,
        is_balanced: pwcompare
            && is_balanced((&observed, &obs_weights), &cells, &over_groups, is_one_row),
        contrasts: contrast_l_matrix.map(|l_matrix| (contrast_wald_groups, l_matrix)),
        has_operators: contrast_operators,
        r,
        has_factor_derivative: deriv_terms.iter().any(is_factor),
        level,
    };
    results.publish(session)?;
    {
        let pred_vlab_entries = if n_pred > 1 {
            predict_exprs
        } else {
            Vec::new()
        };
        let run = MarginsSave {
            opts: opts.clone(),
            cmd: r_cmd,
            title,
            expression,
            predict_label: (predict_labels.len() == 1).then(|| predict_labels[0].clone()),
            pred_vlab_entries,
            columns,
            table: tables.table,
            pw: tables.pairs,
            r_at,
            covariates,
            factor_names,
            at_points,
            at_opt_indices,
            at_active,
            ml_terms,
            over_vars,
            over_groups,
            contrast_bases,
            use_t,
            df_r,
            level,
            limits_level: levels.saved,
        };
        finish_run(session, run)?;
    }
    if let Some(plot_arg) = opts.plot {
        let plot_rest = if plot_arg.trim().is_empty() {
            String::new()
        } else {
            format!(", {plot_arg}")
        };
        crate::commands::graphics::exec_marginsplot(session, &plot_rest)?;
    }
    Ok(())
}

/// Whether a run has an `at()` pattern (`k_at > 0`, `r(at)`, `_at#` columns). Black-box Stata
/// 19.5: two or more at points always make one. With at most one point some covariate must be
/// fixed or averaged; a factor that `asbalanced` balances counts only if some margin term leaves
/// it free (not in `over()`, the term, or the derivative).
fn at_pattern_active(
    opts: &MarginsOptions,
    at_points: &[AtPoint],
    covariates: &[String],
    factor_names: &[String],
    ml_terms: &[MlTerm],
    deriv_terms: &[DydxTerm],
) -> bool {
    if at_points.len() > 1 {
        return true;
    }
    let mut term_vars: Vec<&[String]> = ml_terms.iter().map(|t| t.vars.as_slice()).collect();
    if term_vars.is_empty() || opts.grand {
        term_vars.push(&[]);
    }
    let stays_free = |var: &String| {
        !opts.over.contains(var)
            && term_vars.iter().any(|t| !t.contains(var))
            && (deriv_terms.is_empty()
                || deriv_terms.len() > 1
                || !matches!(&deriv_terms[0], DydxTerm::Factor { var: d, .. } if d == var))
    };
    covariates.iter().any(|var| {
        let setting = at_points
            .first()
            .and_then(|p| p.iter().find(|(v, _)| v == var));
        match setting {
            Some((_, setting)) => !matches!(setting, AtSetting::Stat(AtStat::AsObserved)),
            None if opts.asbalanced && factor_names.contains(var) => stays_free(var),
            None => opts.atmeans,
        }
    })
}

/// Whether `pwcompare` compares anything, given the `(derivative, term)` of each margin.
/// Black-box Stata 19.5: margins are compared within these groups. When every group has one
/// margin, the run is plain `margins`, or r(322) if the margins come from a marginlist.
fn pwcompare_applies<K: Ord>(
    opts: &MarginsOptions,
    has_marginlist: bool,
    n_over_groups: usize,
    groups: impl Iterator<Item = K>,
) -> Result<bool, SessionError> {
    if !opts.pwcompare {
        return Ok(false);
    }
    // Black-box Stata 19.5: `pwcompare` stops when `over()` leaves a single group.
    if !opts.over.is_empty() && n_over_groups == 1 {
        return Err(SessionError::runtime(
            111,
            "pwcompare: over() has one group",
        ));
    }
    let mut sizes: BTreeMap<K, usize> = BTreeMap::new();
    for group in groups {
        *sizes.entry(group).or_default() += 1;
    }
    let single = sizes.values().any(|&n| n < 2);
    if single && has_marginlist {
        return Err(SessionError::runtime(
            322,
            "pwcompare: a margin term has nothing to compare",
        ));
    }
    Ok(!single)
}

/// The file name, `replace` and `double` of the option `saving()` in the options `raw`; `None` where
/// Stata ignores the option.
#[allow(clippy::type_complexity)]
fn parse_saving(
    raw: &str,
    has_arg: bool,
    arg: &str,
) -> Result<Option<Option<(String, bool, bool)>>, SessionError> {
    if !has_arg {
        return Err(SessionError::syntax("saving() requires a filename"));
    }
    let saving_ws_flags = scan_whitespace_flags(raw, "saving", 3);
    if saving_ws_flags.len() > 1 {
        return Err(SessionError::runtime(
            198,
            "option saving() specified more than once",
        ));
    }
    // Black-box Stata 19.5: `saving()` is ignored; `saving( )` and
    // `saving(, replace)` are r(100). So is a quoted name ignored unless it is one
    // nonempty string (`""`, `"a" "b"`), but its suboptions are checked. An unquoted
    // name ends at a quote. Either is r(198) once a quoted piece holds a blank
    // (`"a b" replace`, `a "b c"`).
    if arg.is_empty() && saving_ws_flags != [true] {
        return Ok(None);
    }
    let (fname, sub) = split_options(arg);
    let fname = fname.trim();
    if fname.is_empty() {
        return Err(SessionError::runtime(100, "saving() requires a filename"));
    }
    let quoted = |open: &str, close: &str| {
        let inner = fname.strip_prefix(open)?.strip_suffix(close)?;
        Some(inner).filter(|name| !name.contains(close))
    };
    let single = quoted("`\"", "\"'").or_else(|| quoted("\"", "\""));
    let blank_piece = |name: &str| name.split('"').skip(1).step_by(2).any(|q| q.contains(' '));
    if single.is_none() && blank_piece(fname) {
        return Err(SessionError::runtime(198, "saving(): invalid filename"));
    }
    let fname = if fname.starts_with(['"', '`']) {
        single
    } else {
        fname.split('"').next()
    };
    // Black-box Stata 19.5: `saving()` suboptions are spelled out in lowercase
    // (`REPLACE`, `repl` are r(198)) and cannot be repeated.
    let (mut replace, mut seen_double) = (false, false);
    for s in parse_options(sub)? {
        match (s.raw_name.as_str(), s.arg.as_deref()) {
            ("replace", None) if !replace => replace = true,
            ("double", None) if !seen_double => seen_double = true,
            ("every", Some(n)) if n.trim().parse::<u32>().is_ok() => {}
            (name, _) => {
                return Err(SessionError::runtime(
                    198,
                    format!("saving(): option {name} not allowed"),
                ));
            }
        }
    }
    let fname = fname.filter(|name| !name.is_empty());
    Ok(Some(
        fname.map(|name| (name.to_string(), replace, seen_double)),
    ))
}

/// One finished `margins` run as `saving()` and `_marg_save` need it.
#[derive(Debug)]
pub(crate) struct MarginsSave {
    opts: MarginsOptions,
    /// `margins`, `contrast`, or `pwcompare`.
    cmd: &'static str,
    title: String,
    expression: String,
    predict_label: Option<String>,
    /// `_predict` value label texts (empty for a single prediction).
    pred_vlab_entries: Vec<String>,
    columns: Vec<MarginColumn>,
    table: StataMatrix,
    pw: Option<PwcompareOutput>,
    r_at: StataMatrix,
    covariates: Vec<String>,
    factor_names: Vec<String>,
    at_points: Vec<AtPoint>,
    at_opt_indices: Vec<usize>,
    at_active: bool,
    ml_terms: Vec<MlTerm>,
    over_vars: Vec<String>,
    over_groups: Vec<Vec<(String, i64)>>,
    contrast_bases: ContrastBases,
    use_t: bool,
    df_r: Option<f64>,
    level: f64,
    /// The confidence level of the saved limits; the labels name `level`.
    limits_level: f64,
}

#[cfg(any(test, debug_assertions))]
impl MarginsSave {
    /// All but the options, which the command has given, as text: two runs with the same one write the
    /// same file.
    pub(crate) fn text_to_compare(&self) -> String {
        // No `..` here: whoever adds a field has to compare it.
        let Self {
            opts: _,
            cmd,
            title,
            expression,
            predict_label,
            pred_vlab_entries,
            columns,
            table,
            pw,
            r_at,
            covariates,
            factor_names,
            at_points,
            at_opt_indices,
            at_active,
            ml_terms,
            over_vars,
            over_groups,
            contrast_bases,
            use_t,
            df_r,
            level,
            limits_level,
        } = self;
        let names = (cmd, title, expression, predict_label, pred_vlab_entries);
        let cells = (columns, table, pw, r_at, use_t, df_r, level, limits_level);
        let points = (
            covariates,
            factor_names,
            at_points,
            at_opt_indices,
            at_active,
        );
        let groups = (ml_terms, over_vars, over_groups);
        let bases: BTreeMap<_, _> = contrast_bases.iter().collect();
        format!("{names:?} {cells:?} {points:?} {groups:?} {bases:?}")
    }
}

/// The last runs of `margins`, for `_marg_save`, which takes the one whose results are in `r()`.
#[derive(Debug, Clone, Default)]
pub(crate) struct MarginsRuns {
    /// With their size and the `r()` they left. A copy of the session has them in common with it.
    runs: VecDeque<(usize, Arc<ReturnStore>, Arc<MarginsSave>)>,
    /// The size of all.
    size: usize,
    /// How many there have been, with those that are gone.
    number: u64,
}

impl MarginsRuns {
    /// Programs hold and restore `r()` around other runs, so more than the last one counts. The
    /// limit is on the matrix cells, with 1,000 more for each run.
    const KEPT: usize = 500_000;

    pub(crate) fn keep(&mut self, r: ReturnStore, run: Arc<MarginsSave>) {
        let cells = r.matrices.values().map(|matrix| matrix.values.len());
        let size = 1_000 + cells.sum::<usize>();
        self.size += size;
        self.number += 1;
        self.runs.push_back((size, Arc::new(r), run));
        while self.size > Self::KEPT && self.runs.len() > 1 {
            self.size -= self.runs.pop_front().map_or(0, |(size, ..)| size);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.runs.clear();
        self.size = 0;
    }

    pub(crate) const fn number(&self) -> u64 {
        self.number
    }

    pub(crate) fn last(&self) -> Option<&Arc<MarginsSave>> {
        self.runs.back().map(|(.., run)| run)
    }

    /// The run whose results are all in `r`, where a program may have added others.
    fn find(&self, r: &ReturnStore) -> Option<Arc<MarginsSave>> {
        let is_in = |kept: &ReturnStore| {
            let (mut scalars, mut macros) = (kept.scalars.iter(), kept.macros.iter());
            scalars.all(|(name, value)| r.scalars.get(name) == Some(value))
                && macros.all(|(name, value)| r.macros.get(name) == Some(value))
                && (kept.matrices.iter()).all(|(name, value)| r.matrices.get(name) == Some(value))
        };
        let run = self.runs.iter().rev().find(|(_, kept, _)| is_in(kept));
        run.map(|(.., run)| Arc::clone(run))
    }
}

/// Keep a finished run, whose results are in `r()`, and write the file of its `saving()`.
fn finish_run(session: &mut StataSession, run: MarginsSave) -> Result<(), SessionError> {
    let run = Arc::new(run);
    let r = session.r_returns().clone();
    session.margins_runs.keep(r, Arc::clone(&run));
    match &run.opts.saving {
        Some(target) => save_margins_dataset(session, target, None, false, &run),
        None => Ok(()),
    }
}

/// `_marg_save, saving(filename [, replace double]) [level(#)]`: the file of `margins, saving()`,
/// written from the margins in `r()`. Black-box Stata 19.5: labels and formats are those of the
/// data in memory now, and `r()` stays.
pub(crate) fn exec_marg_save(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, raw) = split_options(rest);
    if !main.trim().is_empty() {
        session.r_returns_mut().clear();
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let r = session.r_returns();
    let run = session.margins_runs.find(r);
    let is_margins = r.get_macro("cmd") == Some("margins") && r.get_macro("est_cmdline").is_some();
    if run.is_none() && !is_margins {
        session.r_returns_mut().clear();
        return Err(SessionError::runtime(301, "last margins results not found"));
    }
    let (mut target, mut level) = (None, None);
    for opt in parse_options(raw)? {
        let (name, arg) = (opt.raw_name.as_str(), opt.arg.as_deref());
        if name.len() >= 3 && "saving".starts_with(name) {
            target = parse_saving(raw, arg.is_some(), arg.unwrap_or_default().trim())?.flatten();
        } else if !name.is_empty() && "level".starts_with(name) && level.is_none() {
            level = Some(crate::estimation::result::parse_level_option(arg)?);
        } else {
            return Err(SessionError::option_not_allowed(name));
        }
    }
    let Some(target) = target else {
        return Err(SessionError::syntax("option saving() required"));
    };
    let Some(run) = run else {
        let message = "_marg_save after margins results that a program changed";
        return Err(SessionError::not_implemented(message));
    };
    let at_vars = run.covariates.iter().filter(|_| run.at_active);
    let factors = run.ml_terms.iter().flat_map(|term| &term.vars);
    for name in factors.chain(at_vars).chain(&run.over_vars) {
        let name = plain_name(name).rsplit('.').next().unwrap_or(name);
        let found = session.dataset().variable(name);
        found.ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
    }
    let adjusts = !matches!(run.opts.mcompare, None | Some(McompareMethod::NoAdjust));
    if adjusts && (level.is_some() || run.opts.level.is_some()) {
        let message = "_marg_save after margins with both mcompare() and level()";
        return Err(SessionError::not_implemented(message));
    }
    check_saving_target(session, &target)?;
    save_margins_dataset(session, &target, level, true, &run)
}

fn margins_saving_path(
    session: &StataSession,
    raw_path: &str,
) -> Result<std::path::PathBuf, SessionError> {
    // Black-box Stata 19.5: a file name without a dot gets `.dta`; one last dot is dropped.
    let file_name = raw_path.rsplit(['/', '\\']).next().unwrap_or(raw_path);
    let path = match raw_path.strip_suffix('.') {
        Some(_) if file_name == "." => {
            let message = format!("file {raw_path} could not be opened");
            return Err(SessionError::runtime(603, message));
        }
        Some(stem) => stem.to_string(),
        None if file_name.contains('.') => raw_path.to_string(),
        None => format!("{raw_path}.dta"),
    };
    session.authorize_path(
        &session.lexical_path(path),
        crate::session::PathAccess::Write,
    )
}

/// Refuse a `saving()` target that exists (r(602)) or has no folder (r(603)) before anything is
/// shown or posted. Black-box Stata 19.5: `r()` is empty afterwards and `e()` is untouched.
fn check_margins_saving(
    session: &mut StataSession,
    opts: &MarginsOptions,
) -> Result<(), SessionError> {
    let Some(target) = &opts.saving else {
        return Ok(());
    };
    check_saving_target(session, target).inspect_err(|_| session.r_returns_mut().clear())
}

fn check_saving_target(
    session: &StataSession,
    (raw_path, replace, _): &(String, bool, bool),
) -> Result<(), SessionError> {
    let path = margins_saving_path(session, raw_path)?;
    let (rc, what) = if !replace && session.fs_exists(&path) {
        (602, "already exists")
    } else if path.parent().is_some_and(|p| !session.fs_is_dir(p)) {
        (603, "could not be opened")
    } else {
        return Ok(());
    };
    let message = format!("file {} {what}", path.display());
    Err(SessionError::runtime(rc, message))
}

/// Write Stata's `margins, saving(file [, replace double])` dataset (`_deriv`, `_term`,
/// `_predict`, `_at`, `_atopt`, `_margin`, `_se_margin`, `_statistic`, `_pvalue`, `_ci_lb`,
/// `_ci_ub`, plus `_m#` / `_at#` / `_by#` / `_pw` columns, value labels, and `_dta[...]` /
/// variable characteristics). Black-box StataNow/SE 19.5: index columns start as `float` and
/// identifier columns as `double`, and the file is written compressed.
fn save_margins_dataset(
    session: &mut StataSession,
    (raw_path, replace, save_double): &(String, bool, bool),
    // The level asked for by `_marg_save`.
    own_level: Option<f64>,
    is_marg_save: bool,
    run: &MarginsSave,
) -> Result<(), SessionError> {
    use crate::commands::vars_egen::{smallest_integer_type, storage_bytes, widened_label_format};
    use crate::dataset::{ColumnData, StataDataset, StataNum, StataStorageType, StataVariable};
    const DOT: StataNum = StataNum::Missing(StataMissing::Dot);

    let MarginsSave {
        opts,
        columns,
        r_at,
        covariates,
        factor_names,
        at_points,
        at_opt_indices,
        ml_terms,
        over_vars,
        over_groups,
        ..
    } = run;
    let (replace, save_double) = (*replace, *save_double);
    let level = own_level.unwrap_or(run.level);
    let atmeans = opts.atmeans;
    let n_predict = run.pred_vlab_entries.len().max(1);
    let has_grand = opts.grand && !ml_terms.is_empty() && run.cmd == "margins";

    let resolved = margins_saving_path(session, raw_path)?;

    // One saved row per margin, contrast, or pairwise comparison: `(column, table column)`. A
    // comparison carries the identifiers of its first margin.
    // Black-box Stata 19.5:
    // - `margins, dydx(i.g) saving(...)` omits base-level rows (`0b.g`) when non-base rows exist.
    // - `margins, eydx(1.g) continuous saving(...)` retains ALL derivative rows including base
    //   (`0bno.g` as `_deriv = 1`, `1.g` as `_deriv = 2`).
    // - A base-only discrete request (`margins, dydx(0.g) saving(...)`) retains its base row
    //   (`_N = 1`, `_margin = 0`) with `_deriv = .` (missing).
    // - Without a subgrid, a base row that is not zero (`dydx(1.g x)` after `i.g#c.x`) stays, with
    //   the `_deriv` code of the row above.
    let has_subgrid =
        at_points.len() > 1 || over_groups.len() > 1 || n_predict > 1 || !ml_terms.is_empty();
    let is_base = |c: usize| columns[c].is_base || is_reference(&columns[c].deriv);
    let mut rows: Vec<(usize, usize)> = match &run.pw {
        Some(pw) => pw.pairs.iter().enumerate().map(|(k, p)| (p.0, k)).collect(),
        None => (0..columns.len()).map(|c| (c, c)).collect(),
    };
    let is_base_only = !rows.is_empty() && rows.iter().all(|&(c, _)| is_base(c));
    let table = run.pw.as_ref().map_or(&run.table, |pw| &pw.table_vs);
    let mut first_dropped = false;
    if !is_base_only {
        first_dropped = rows.first().is_some_and(|&(c, _)| is_base(c));
        let nonzero = |k: usize| matches!(table.values[k], MatrixCell::Finite(b) if b != 0.0);
        rows.retain(|&(c, k)| !is_base(c) || (!has_subgrid && nonzero(k)));
    }
    // Black-box Stata 19.5: the saved p-values and limits ignore `mcompare()`, which those of
    // `_marg_save` do not, and their level can differ from that of `r(table)`.
    let has_level = opts.level.or(own_level).is_some();
    let recompute = (opts.mcompare.is_some() && !is_marg_save || has_level) && !opts.nose;
    let unadjusted = recompute.then(|| {
        let n = table.cols;
        let cell = |row: usize, j: usize| match table.values[row * n + j] {
            MatrixCell::Finite(x) => x,
            MatrixCell::Missing(_) => f64::NAN,
        };
        let b: Vec<f64> = (0..n).map(|j| cell(0, j)).collect();
        let mut v = vec![0.0; n * n];
        for j in 0..n {
            v[j * n + j] = cell(1, j).powi(2);
        }
        let names = vec![String::new(); n];
        let level = own_level.unwrap_or(run.limits_level);
        results_table(&names, &b, &v, run.use_t, run.df_r, level)
    });
    let table = unadjusted.as_ref().unwrap_or(table);
    let mut ds = StataDataset::new();
    ds.set_obs(rows.len())?;
    ds.set_dataset_label(Some(
        "Created by command margins; also see char list".to_string(),
    ));

    // Black-box Stata 19.5:
    // - When a subgrid (`at()` with 2+ points, `over()` with 2+ groups, multi-`predict()`, or a
    //   marginlist) is present, `_deriv` codes index ALL derivative columns including omitted base
    //   levels (`2, 3, 4`).
    // - Without a subgrid (`dydx(*)`, `dydx(g)`, or single-point `at()`), `_deriv` codes index
    //   only the kept non-base derivative columns (`1, 2, 3`, or `1..=100`).
    let deriv_name = |col: &MarginColumn| {
        col.deriv.as_ref().map(|(var, lvl)| match lvl {
            Some((l, _)) => format_factor_stripe_part(&l.to_string(), var),
            // `dydx(L.g) continuous` is keyed `1.L.g`.
            None => match var.split_once('.') {
                Some((l, rest)) if l.parse::<i64>().is_ok() => format_factor_stripe_part(l, rest),
                _ => plain_name(var).to_string(),
            },
        })
    };
    let mut deriv_names: Vec<String> = Vec::new();
    let mut add_deriv = |col: &MarginColumn| {
        if let Some(name) = deriv_name(col)
            && !deriv_names.contains(&name)
        {
            deriv_names.push(name);
        }
    };
    if has_subgrid {
        columns.iter().for_each(&mut add_deriv);
    } else {
        let named = rows.iter().filter(|&&(c, _)| !is_base(c));
        named.for_each(|&(c, _)| add_deriv(&columns[c]));
    }
    // Black-box StataNow/SE 19.5: `_at` and `_atopt` stay `.` until the first indexed
    // stripe row (`1.k`, `r1vs0.k`, `1bn._at`, `1bn._predict`, `1bn.g`, `0bn.h`), after
    // which they carry their 1-based at-point and `at()` option indices.
    let is_indexed_stripe = |c: usize| {
        columns[c].stripe.1.split('#').any(|part| {
            part.split_once('.')
                .is_some_and(|(op, _)| !op.starts_with(['L', 'F', 'D', 'S']))
        })
    };
    let first_indexed = rows
        .iter()
        .position(|&(c, _)| is_indexed_stripe(c))
        .unwrap_or(rows.len());
    let at_of = |k: usize, c: usize| columns[c].at.filter(|_| k >= first_indexed);
    let code = |v: Option<usize>| v.map_or(DOT, |x| StataNum::Finite(x as f64));
    // Black-box Stata 19.5: without a subgrid a time-series derivative (`L.x`, `2L.g`) has no
    // label, and its code is that of the bare variable, else of the row above.
    let is_ts = |name: &str| {
        name.rsplit_once('.')
            .is_some_and(|(op, _)| op.parse::<i32>().is_err())
    };
    let mut last_code = 1;
    let deriv_codes: Vec<StataNum> = rows
        .iter()
        .map(|&(c, _)| {
            let name = deriv_name(&columns[c]).filter(|_| !is_base_only)?;
            let bare = match name.rsplit_once('.') {
                Some((_, var)) if !has_subgrid && is_ts(&name) => var,
                _ => name.as_str(),
            };
            if let Some(i) = deriv_names.iter().position(|d| d == bare) {
                last_code = i + 1;
            }
            Some(last_code)
        })
        .map(code)
        .collect();

    // Add one column: `vals` stored compressed from `ty`, labelled, with `fmt` widened to the
    // attached value label.
    let add_col = |ds: &mut StataDataset,
                   name: &str,
                   mut vals: Vec<StataNum>,
                   (ty, fmt): (StataStorageType, &str),
                   label: Option<&str>,
                   vlab: Option<&str>|
     -> Result<(), SessionError> {
        if ty == StataStorageType::Float {
            for v in &mut vals {
                // Below the smallest normal `float` Stata stores 0.
                *v = match *v {
                    StataNum::Finite(x) if x.abs() < f64::from(f32::MIN_POSITIVE) => {
                        StataNum::Finite(0.0)
                    }
                    v => v.to_packed_float().to_stata_num(),
                };
            }
        }
        let ty = smallest_integer_type(&vals)
            .filter(|&t| storage_bytes(t) < storage_bytes(ty))
            .unwrap_or(ty);
        let mut data = ColumnData::empty_of_type(ty, vals.len());
        for (row, v) in vals.into_iter().enumerate() {
            data.set_value(row, crate::dataset::StataValue::Numeric(v))?;
        }
        let mut var = StataVariable::new(name.to_string(), data);
        // `_deriv` is also wide enough for its second-language label `_derivl`.
        let second = (vlab == Some("_deriv")).then_some("_derivl");
        let width = vlab
            .into_iter()
            .chain(second)
            .filter_map(|l| ds.value_labels().get(l))
            .flat_map(|m| m.values().map(String::len))
            .max()
            .unwrap_or(0);
        var.display_format = widened_label_format(fmt, width).unwrap_or_else(|| fmt.to_string());
        var.label = label.map(str::to_string);
        var.value_label_name = vlab.map(str::to_string);
        ds.add_variable(var)
    };
    let index_kind = (StataStorageType::Float, "%9.0g");

    let mut vl = BTreeMap::new();
    let mut vll = BTreeMap::new();
    if !is_base_only {
        for (i, dname) in deriv_names.iter().enumerate() {
            if (is_ts(dname) && !has_subgrid) || !deriv_codes.contains(&code(Some(i + 1))) {
                continue;
            }
            let code = (i + 1) as i32;
            vl.insert(code, dname.clone());
            let nice = if let Some((lvl_s, vname)) = dname.split_once('.') {
                lvl_s
                    .parse::<i32>()
                    .ok()
                    .and_then(|lv| {
                        let vlab = session
                            .dataset()
                            .variable(vname)?
                            .value_label_name
                            .as_deref()?;
                        session
                            .dataset()
                            .value_labels()
                            .get(vlab)?
                            .get(&lv)
                            .cloned()
                    })
                    .unwrap_or_else(|| dname.clone())
            } else {
                session
                    .dataset()
                    .variable(dname)
                    .and_then(|v| v.label.clone())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| dname.clone())
            };
            vll.insert(code, nice);
        }
    }
    let has_deriv_labels = !vl.is_empty();
    if has_deriv_labels {
        ds.define_value_label("_deriv", vl);
        ds.define_value_label("_derivl", vll);
    }
    // Black-box Stata 19.5: the `_term` label is lost when the first row of a subgrid is a dropped
    // base row (`margins, dydx(g) at(x=(0 1))`).
    let has_term_label = !has_subgrid || !first_dropped;
    // Black-box Stata 19.5: `contrast(marginswithin)` labels a compared `g#h#k` as `g@h#k`.
    let within = opts.contrast.as_ref().is_some_and(|c| c.marginswithin);
    let joint = ["#", "@"][usize::from(within && run.cmd == "contrast")];
    // Factors stand in the order of first mention: `h#k` is `k#h` in `g#k h#k`.
    let mut mentioned: Vec<&str> = Vec::new();
    for var in ml_terms.iter().flat_map(|term| &term.vars) {
        if !mentioned.contains(&var.as_str()) {
            mentioned.push(var);
        }
    }
    let label = |term: &MlTerm| {
        let mut vars = mentioned.clone();
        vars.retain(|var| term.vars.iter().any(|v| v == var));
        vars.join("#").replacen('#', joint, 1)
    };
    let mut terms: Vec<String> = ml_terms.iter().map(label).collect();
    if terms.is_empty() || has_grand {
        terms.push("_cons".to_string());
    }
    // Black-box Stata 19.5: a run that compares nothing numbers two or more terms on through its
    // predictions (`margins g f, predict(pr) predict(xb)`: 1 2 3 4, labelled g f g f).
    let numbered_on = run.cmd == "margins" && terms.len() > 1;
    let term_code = |c: &MarginColumn| {
        c.term_idx.max(1)
            + if numbered_on {
                c.pred_idx * terms.len()
            } else {
                0
            }
    };
    if has_term_label {
        let runs = if numbered_on { n_predict } else { 1 };
        let names = std::iter::repeat_n(&terms, runs).flatten().cloned();
        ds.define_value_label("_term", (1..).zip(names).collect());
    }

    // Build `atopt#` strings, `k_at`, and `_atopt` / `_predict` value labels matching Stata 19.5.
    let at_prefix = match (opts.asbalanced, atmeans) {
        (true, true) => "(asbalanced) _factor (mean) _continuous",
        (true, false) => "(asbalanced) _factor (mean)",
        (false, true) => "(mean) _factor (mean) _continuous",
        (false, false) => "",
    };
    let atopts: Vec<String> = if !run.at_active {
        Vec::new()
    } else if opts.at.is_empty() {
        vec![at_prefix.to_string()]
    } else {
        opts.at
            .iter()
            .map(|spec| {
                let words = at_prefix.split_whitespace().chain(spec.split_whitespace());
                words.collect::<Vec<_>>().join(" ")
            })
            .collect()
    };
    let k_at = atopts.len();
    if k_at > 0 {
        ds.define_value_label("_atopt", (1..).zip(atopts.iter().cloned()).collect());
    }
    if n_predict > 1 {
        let texts = run.pred_vlab_entries.iter().cloned();
        ds.define_value_label("_predict", (1..).zip(texts).collect());
    }

    for (name, vals, label, vlab) in [
        (
            "_deriv",
            deriv_codes,
            "Derivatives w.r.t.",
            has_deriv_labels,
        ),
        (
            "_term",
            rows.iter()
                .map(|&(c, _)| code(Some(term_code(&columns[c]))))
                .collect(),
            "Margin term index",
            has_term_label,
        ),
        (
            "_predict",
            rows.iter()
                .map(|&(c, _)| code((n_predict > 1).then_some(columns[c].pred_idx + 1)))
                .collect(),
            "predict() option index",
            n_predict > 1,
        ),
        (
            "_at",
            rows.iter()
                .enumerate()
                .map(|(k, &(c, _))| code(at_of(k, c).map(|a| a + 1)))
                .collect(),
            "Covariates fixed values index",
            false,
        ),
        (
            "_atopt",
            rows.iter()
                .enumerate()
                .map(|(k, &(c, _))| {
                    code(at_of(k, c).map(|a| at_opt_indices.get(a).copied().unwrap_or(1)))
                })
                .collect(),
            "at() option index",
            k_at > 0,
        ),
    ] {
        add_col(
            &mut ds,
            name,
            vals,
            index_kind,
            Some(label),
            vlab.then_some(name),
        )?;
    }
    // Black-box Stata 19.5: compared predictions are labelled "2 vs 1", in a column as wide as
    // the predictions need.
    if let Some(bases) = run.contrast_bases.get("_predict") {
        let text = |(&level, versus): (&i64, &Versus)| {
            let label = versus.label(level, |l| l.to_string());
            Some((i32::try_from(level).ok()?, label))
        };
        ds.define_value_label("_predict", bases.iter().filter_map(text).collect());
    }

    let margin_label = if n_predict > 1 {
        "predict()".to_string()
    } else if let Some(lbl) = run.predict_label.as_deref().filter(|s| !s.is_empty()) {
        format!("{lbl}, {}", run.expression)
    } else {
        run.expression.to_string()
    };
    let (stat_label_str, pval_label_str) = if run.use_t {
        ("t-statistic", "P>|t|")
    } else {
        ("z-statistic", "P>|z|")
    };
    let lvl_txt = fmt_g(level);
    let stat_kind = if save_double {
        (StataStorageType::Double, "%10.0g")
    } else {
        (StataStorageType::Float, "%9.0g")
    };
    for (i, (name, stripes, label)) in [
        ("_margin", ["b", "b"], margin_label.as_str()),
        ("_se_margin", ["se", "se"], "Standard error"),
        ("_statistic", ["t", "z"], stat_label_str),
        ("_pvalue", ["pvalue", "pvalue"], pval_label_str),
        (
            "_ci_lb",
            ["ll", "ll"],
            &format!("{lvl_txt}% Confidence interval, LB"),
        ),
        (
            "_ci_ub",
            ["ul", "ul"],
            &format!("{lvl_txt}% Confidence interval, UB"),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let row = table
            .row_stripes
            .iter()
            .position(|(_, n)| stripes.contains(&n.as_str()))
            .unwrap_or(i);
        let vals = rows
            .iter()
            .map(|&(_, t)| match table.values.get(row * table.cols + t) {
                Some(MatrixCell::Finite(v)) => StataNum::from_f64(*v),
                _ => DOT,
            })
            .collect();
        add_col(&mut ds, name, vals, stat_kind, Some(label), None)?;
    }

    // Contrast value label (`_m#` / `_at#` / `_by#`) of a contrasted variable: "Mid vs Low". A
    // factor contrasted without its own operator (`margins g, contrast`) reads "Mid vs base".
    let contrast_vlab = |src: &StataDataset, var_name: &str| -> Option<BTreeMap<i32, String>> {
        let bases = run.contrast_bases.get(var_name)?;
        let src_vmap = src
            .variable(var_name)
            .and_then(|sv| sv.value_label_name.as_deref())
            .and_then(|vl| src.value_labels().get(vl));
        let level_text = |lv: i64| -> String {
            i32::try_from(lv)
                .ok()
                .and_then(|l| src_vmap?.get(&l).cloned())
                .unwrap_or_else(|| lv.to_string())
        };
        let cmap: BTreeMap<i32, String> = rows
            .iter()
            .filter_map(|&(c, _)| {
                let col = &columns[c];
                let (_, lv) = col
                    .fix_levels
                    .iter()
                    .chain(col.over_levels(over_groups).into_iter().flatten())
                    .find(|(v, _)| v == var_name)?;
                let label = bases.get(lv)?.label(*lv, level_text);
                Some((i32::try_from(*lv).ok()?, label))
            })
            .collect();
        (!cmap.is_empty()).then_some(cmap)
    };
    // Identifier columns copy the source variable's label, display format, and value label (or
    // take the contrast label, named after the column).
    let add_id_col = |session: &StataSession,
                      ds: &mut StataDataset,
                      src_name: &str,
                      col_name: &str,
                      vals: Vec<StataNum>|
     -> Result<(), SessionError> {
        let src = session.dataset();
        let source = src.variable(src_name);
        // Black-box Stata 19.5: `L.x` takes the format of `x` in `_at#` but not in `_m#`, and its
        // value label only if an earlier column has brought it into the file.
        let ts_var = src_name.rsplit_once('.').map(|(_, var)| var);
        let shown = ts_var.map_or(source, |var| src.variable(var));
        let label = source
            .and_then(|sv| sv.label.as_deref())
            .filter(|s| !s.is_empty())
            .unwrap_or(src_name);
        let vlab = if let Some(cmap) = contrast_vlab(src, src_name) {
            ds.define_value_label(col_name, cmap);
            Some(col_name)
        } else {
            let name = shown.and_then(|sv| sv.value_label_name.as_deref());
            name.filter(|n| {
                if ts_var.is_some() {
                    return ds.value_labels().contains_key(*n);
                }
                src.value_labels()
                    .get(*n)
                    .map(|m| ds.define_value_label(*n, m.clone()))
                    .is_some()
            })
        };
        let fmt = shown
            .filter(|_| ts_var.is_none() || !col_name.starts_with("_m"))
            .map_or("%10.0g", |sv| sv.display_format.as_str());
        add_col(
            ds,
            col_name,
            vals,
            (StataStorageType::Double, fmt),
            Some(label),
            vlab,
        )?;
        ds.set_characteristic(col_name, "varname", src_name.to_string());
        Ok(())
    };

    // Black-box StataNow/SE 19.5: identifier columns follow `_ci_ub` in order
    // `_m1..`, `_at1..`, `_by1..`, `_pw`.
    let mut ml_vars: Vec<String> = Vec::new();
    for v in ml_terms.iter().flat_map(|t| &t.vars) {
        if !ml_vars.contains(v) {
            ml_vars.push(v.clone());
        }
    }
    let level_in = |fixed: &[(String, i64)], var: &str| {
        let hit = fixed.iter().find(|(v, _)| v == var);
        hit.map_or(DOT, |(_, l)| StataNum::Finite(*l as f64))
    };
    for (mi, mv) in ml_vars.iter().enumerate() {
        let vals = rows
            .iter()
            .map(|&(c, _)| level_in(&columns[c].fix_levels, mv))
            .collect();
        add_id_col(session, &mut ds, mv, &format!("_m{}", mi + 1), vals)?;
    }
    // `_at1`, `_at2`, ... for ALL model covariates when `at()`, `atmeans`, or `asbalanced` is
    // specified (matching Stata's `r(at)` schema: unfixed `asobserved` covariates like `g` are
    // stored with `.o` in `_at1` and fixed covariates like `x` appear in their covariate position).
    let at_var_names: Vec<String> = if k_at == 0 {
        Vec::new()
    } else if !covariates.is_empty() {
        covariates.to_vec()
    } else {
        let mut names = Vec::new();
        for (v, _) in at_points.iter().flatten() {
            if !names.contains(v) {
                names.push(v.clone());
            }
        }
        names
    };
    if let Some(var) = at_var_names.iter().find_map(|v| v.strip_prefix(AS_NUMBER)) {
        let text = format!(
            "invalid at() dimension information;\nusing variable {var} as a factor variable and a regular variable is not supported"
        );
        return Err(SessionError::runtime(322, text));
    }
    let is_factor = |v: &str| factor_names.iter().any(|f| f == v);
    let save_atstats: Vec<String> = if at_var_names.is_empty() {
        Vec::new()
    } else {
        (0..at_points.len().max(1))
            .map(|pi| {
                at_point_words(
                    at_points,
                    at_opt_indices,
                    pi,
                    &at_var_names,
                    &is_factor,
                    opts,
                )
                .join(" ")
            })
            .collect()
    };

    for (ai, av) in at_var_names.iter().enumerate() {
        let col_idx = r_at.col_stripes.iter().position(|(_, n)| n == av);
        let vals = rows
            .iter()
            .map(|&(c, _)| {
                let col = &columns[c];
                // Black-box StataNow/SE 19.5: unindexed scalar rows (`_cons`, bare continuous
                // derivative names like `x`/`z` with no factor/contrast/`_at`/`_predict`/`over`
                // stripe index) store `.` in `_at1.._atK`, whereas indexed rows (`1.k`, `r1vs0.k`,
                // `1bn._at`, `1bn._predict`, `1bn.g`, `0bn.h`) keep their `at()` / `.o` values.
                let Some(at_idx) = col.at.filter(|_| is_indexed_stripe(c)) else {
                    return DOT;
                };
                let setting_at = |point: usize| {
                    let point = at_points.get(point)?;
                    point.iter().find(|(v, _)| v == av).map(|(_, st)| st)
                };
                let setting = setting_at(at_idx);
                let is_balanced = setting.is_none() && opts.asbalanced && is_factor(av);
                let is_fixed = setting.is_some() || (atmeans && !is_balanced);
                // `r_at` has `n_at * n_over` rows (ordered by `(at_idx, over_idx)`), so index
                // using `at_idx * n_over + over_idx` (or `at_points[at_idx]` for fixed values).
                // Black-box Stata 19.5: an empty `over()` cell shows the values of the first row,
                // and `.` when there is only one `at()` point.
                let is_empty_cell = !col.empty_over.is_empty();
                if is_empty_cell && is_fixed && at_points.len() < 2 {
                    return DOT;
                }
                let (point, group) = if is_empty_cell {
                    (0, 0)
                } else {
                    (at_idx, col.over_group_idx)
                };
                let r_at_row = point * over_groups.len().max(1) + group;
                if let Some(cidx) = col_idx.filter(|_| is_fixed || !is_empty_cell)
                    && let Some(MatrixCell::Finite(x)) =
                        r_at.values.get(r_at_row * r_at.cols + cidx)
                {
                    return StataNum::Finite(*x);
                }
                let over = over_groups.get(group);
                match setting_at(point).filter(|_| is_fixed) {
                    Some(AtSetting::Value(x)) => StataNum::Finite(*x),
                    // The mean of a factor is its level inside an `over()` group, else `.`.
                    Some(AtSetting::Stat(AtStat::Mean)) => over.map_or(DOT, |g| level_in(g, av)),
                    None if is_balanced => StataNum::Missing(StataMissing::B),
                    None if atmeans => over.map_or(DOT, |g| level_in(g, av)),
                    _ => StataNum::Missing(StataMissing::O),
                }
            })
            .collect();
        let col_name = format!("_at{}", ai + 1);
        add_id_col(session, &mut ds, av, &col_name, vals)?;
        if let Some(st) = save_atstats.get(ai) {
            ds.set_characteristic(&col_name, "stats", st.clone());
        }
    }
    // `_by1`, `_by2`, ... for `over()` variables.
    for (bi, bv) in over_vars.iter().enumerate() {
        let vals = rows
            .iter()
            .map(|&(c, _)| {
                let group = columns[c].over_levels(over_groups);
                group.map_or(DOT, |g| level_in(g, bv))
            })
            .collect();
        add_id_col(session, &mut ds, bv, &format!("_by{}", bi + 1), vals)?;
    }
    if let Some(pw) = &run.pw {
        // `_pw`: "2 vs 1", or "(1 2) vs (1 1)" when a margin has several indices.
        let cell = |c: usize| {
            let idx: Vec<String> = columns[c]
                .stripe
                .1
                .split('#')
                .map(|part| part.chars().take_while(char::is_ascii_digit).collect())
                .collect();
            match idx.as_slice() {
                [one] => one.clone(),
                _ => format!("({})", idx.join(" ")),
            }
        };
        let texts = pw
            .pairs
            .iter()
            .map(|&(a, b)| format!("{} vs {}", cell(a), cell(b)));
        ds.define_value_label("_pw", (1..).zip(texts).collect());
        let vals = (1..=rows.len()).map(|i| code(Some(i))).collect();
        add_col(&mut ds, "_pw", vals, index_kind, None, Some("_pw"))?;
    }

    // Extract user-specified `at()` covariates (`u_at_vars` / `_u_at_vars`) in order of mention,
    // excluding keyword wildcards (`_all`, `_factor`, `_continuous`, `means`).
    let mut u_at_vars: Vec<String> = Vec::new();
    let mut u_at_cols: Vec<String> = Vec::new();
    if !at_var_names.is_empty() {
        for spec in &opts.at {
            for tok in split_at_tokens(spec) {
                if tok.starts_with('(') && tok.ends_with(')') {
                    continue;
                }
                let candidate = tok
                    .split_once('=')
                    .map_or(tok.as_str(), |(lhs, _)| lhs)
                    .trim();
                if candidate.is_empty()
                    || candidate.eq_ignore_ascii_case("means")
                    || matches!(candidate, "_all" | "_factor" | "_continuous")
                {
                    continue;
                }
                if let Ok(resolved_v) = resolve_covariate_token(candidate, &at_var_names)
                    && let Some(pos) = at_var_names.iter().position(|c| c == &resolved_v)
                    && !u_at_vars.contains(&resolved_v)
                {
                    u_at_vars.push(resolved_v);
                    u_at_cols.push(format!("_at{}", pos + 1));
                }
            }
        }
    }

    // Populate `_dta[...]` dataset characteristics (and `_deriv[_lang_l_derivlabels]`) matching
    // StataNow/SE 19.5's `margins, saving()` metadata schema.
    ds.set_characteristic("_dta", "marg_save_version", "2");
    if !ml_vars.is_empty() {
        ds.set_characteristic("_dta", "margin_vars", ml_vars.join(" "));
    }
    ds.set_characteristic("_dta", "cmd", run.cmd);
    for (i, aopt) in atopts.iter().enumerate() {
        ds.set_characteristic("_dta", format!("atopt{}", i + 1), aopt.clone());
    }
    for (i, astat) in save_atstats.iter().enumerate() {
        ds.set_characteristic("_dta", format!("atstats{}", i + 1), astat.clone());
    }
    ds.set_characteristic("_dta", "k_at", k_at.to_string());
    if !at_var_names.is_empty() {
        ds.set_characteristic("_dta", "at_vars", at_var_names.join(" "));
    }
    if !u_at_vars.is_empty() {
        ds.set_characteristic("_dta", "u_at_vars", u_at_vars.join(" "));
        ds.set_characteristic("_dta", "_u_at_vars", u_at_cols.join(" "));
    }
    if !over_vars.is_empty() {
        let joined = over_vars.join(" ");
        ds.set_characteristic("_dta", "over", joined.clone());
        ds.set_characteristic("_dta", "by_vars", joined);
    }
    ds.set_characteristic("_dta", "title", run.title.as_str());
    if let Some(lbl) = run.predict_label.as_deref().filter(|s| !s.is_empty()) {
        ds.set_characteristic("_dta", "predict_label", lbl);
    }
    ds.set_characteristic("_dta", "expression", run.expression.as_str());
    if n_predict > 1 {
        ds.set_characteristic("_dta", "k_predict", n_predict.to_string());
    }
    if has_deriv_labels {
        ds.set_characteristic("_dta", "_lang_list", "default derivlabels");
        ds.set_characteristic("_dta", "_lang_c", "default");
        ds.set_characteristic("_deriv", "_lang_l_derivlabels", "_derivl");
    }

    session.fs_write_dta(&ds, &resolved, replace)?;
    if !is_marg_save {
        session.write_output_line(&format!("file {} saved", resolved.display()));
    }
    Ok(())
}

/// Shared sample + `over()` + `subpop()` + weights preparation for multi-equation `margins`
/// (`ologit`, `oprobit`, `mlogit`).
struct MultiEqMarginsSample {
    rows: Vec<usize>,
    observed: ObsTable,
    obs_offsets: Vec<f64>,
    obs_weights: Vec<f64>,
    has_weights: bool,
    is_fweight: bool,
    n_obs: usize,
    n_sub: Option<usize>,
    over_groups: Vec<Vec<(String, i64)>>,
    group_obs_indices: Vec<Vec<usize>>,
    /// `e(sample)` with `post`.
    posted_sample: Vec<bool>,
}

/// Whether the likelihood behind `vce(unconditional)` has more than one linear prediction, or
/// parameters beside it (see `indexed`).
fn has_parameters(e_cmd: &str) -> bool {
    let of_two = ["zinb", "etregress", "heckman", "heckprobit", "biprobit"];
    matches!(e_cmd, "nbreg" | "weibull" | "ereg" | "tobit") || of_two.contains(&e_cmd)
}

/// Compute Stata's linearized `vce(unconditional)` covariance matrix for robust/cluster estimators
/// (`regress`, `logit`, `logistic`, `probit`, `poisson`, `ppmlhdfe`, `glm`, `nbreg`, `zinb`,
/// `etregress`, `streg`, `heckman`, `heckprobit`, `biprobit`, `tobit`), combining covariate-sampling variability `(m_i - mbar) * w_i / W` with
/// the estimation score influence `J * H^{-1} * s_i`. Returns `None` when an estimator's
/// score/Hessian cannot be formed cleanly (e.g. replication VCE), and the number of clusters with
/// the matrix. The matrix is empty if no observation counts. After `svy`, it is the survey variance
/// of the total of the same influences (black-box Stata 19.5).
#[allow(clippy::too_many_arguments)]
fn compute_unconditional_vce(
    session: &StataSession,
    model: &EstimationResult,
    e: &crate::session::ReturnStore,
    e_cmd: &str,
    link_response: Response,
    design: &FittedDesignSpec,
    covariates: &[String],
    wtype_str: &str,
    est_offset: &Option<(String, bool)>,
    rows: &[usize],
    columns: &[MarginColumn],
    // The values of each margin, and the observations of each `over()` group.
    col_obs_vals: &[Vec<(usize, f64)>],
    groups: &[Vec<usize>],
    col_wsums: &[f64],
    est: &[f64],
    jac: &[Vec<f64>],
    nonestimable: &[bool],
    // The margins sample, `subpop()` or not, with its weights. Under `noesample`, only it enters.
    (sample, noesample): (&[(usize, f64)], bool),
    // Without the chain rule, a slope of 0 at each observation counts for nothing.
    no_chain_rule: bool,
    // The coefficients in each equation.
    p_eqs: (usize, usize),
    survey: Option<&[svy::SvySampleRows; 2]>,
) -> Option<(Vec<f64>, f64)> {
    let is_regression = matches!(
        e_cmd,
        "regress" | "logit" | "logistic" | "probit" | "poisson" | "ppmlhdfe" | "glm" | "fracreg"
    );
    if !is_regression && !has_parameters(e_cmd) {
        return None;
    }
    let model_vce = e.get_macro("vce").unwrap_or("").trim().to_ascii_lowercase();
    let is_cluster = model_vce == "cluster";
    if survey.is_none() && !matches!(model_vce.as_str(), "robust" | "cluster") {
        return None;
    }
    let est_wtype = e.get_macro("wtype").unwrap_or("").trim();
    let is_est_fw = est_wtype.eq_ignore_ascii_case("fweight");
    let is_est_aw = est_wtype.eq_ignore_ascii_case("aweight");
    let is_marg_fw = wtype_str.eq_ignore_ascii_case("fweight");
    let is_marg_aw = wtype_str.eq_ignore_ascii_case("aweight");
    // Always parse the estimation model's own weights from `e(wexp)` so the estimation Hessian
    // `H = sum_i ew_i * info_w_i * x_i x_i'` uses the true estimation weights even when
    // `margins, noweights` sets `wtype_str = ""` for margins averaging and `_robust` scoring.
    let est_weight_ast = if !est_wtype.is_empty() {
        let wexp = e.get_macro("wexp").unwrap_or("").trim();
        let rhs = wexp.strip_prefix('=').unwrap_or(wexp).trim();
        if rhs.is_empty() {
            return None;
        }
        crate::runtime::expr::parse_expr(rhs).ok()
    } else {
        None
    };
    let depvar_name = e
        .get_macro("depvar")
        .filter(|s| !s.is_empty())
        .unwrap_or(model.depvar.as_str());
    // The dependent variables of both equations. That of the selection can be unnamed.
    let mut depvars = depvar_name.split_whitespace();
    let dep_var = session.dataset().variable(depvars.next()?)?;
    let second = depvars.next();
    let is_selection = matches!(e_cmd, "heckman" | "heckprobit");
    let number = |name: &str, row: usize| match session
        .dataset()
        .variable(plain_name(name))?
        .data()
        .get_num(row)
    {
        Some(StataNum::Finite(v)) => Some(v),
        _ => None,
    };
    let offset2 = e.get_macro("offset2").map_or("", str::trim);
    let offset2 = Some(offset2).filter(|name| e_cmd != "fracreg" && !name.is_empty());
    // A limit of `tobit`, a number or a variable, which can be called `inf`. No outcome is above an
    // upper limit that is missing.
    let limit = |name: &str, none: f64, row: usize| match e.get_macro(name).map(str::trim) {
        None | Some("") => Some(none),
        Some(text) if session.dataset().variable(text).is_some() => {
            number(text, row).or((none > 0.0).then_some(none))
        }
        Some(text) => text.parse().ok(),
    };
    let n_rows = session.dataset().n_obs();
    let est_weight = |row: usize| match &est_weight_ast {
        Some(ast) => match crate::runtime::expr::eval_expr(ast, session, Some(row)) {
            Ok(crate::dataset::StataValue::Numeric(StataNum::Finite(w))) if w >= 0.0 => Some(w),
            _ => None,
        },
        None => Some(1.0),
    };
    let p = model.b.len();
    let is_active = |k: &usize| design.columns.get(*k).is_none_or(|c| !c.is_omitted);
    let active_idx: Vec<usize> = (0..p).filter(is_active).collect();
    let pa = active_idx.len();
    if pa == 0 {
        return None;
    }
    let b = &model.b;
    let norm = std_normal();
    let mut h_mat = vec![0.0_f64; pa * pa];
    // The gradient of the likelihood, 0 at the estimates.
    let mut gradient = vec![0.0_f64; pa];
    let mut est_scores: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut n_est = 0usize;
    let mut w_total = 0.0_f64;
    let mut row_ew = vec![1.0_f64; n_rows];
    let sample_slots = ObsTable::new(covariates);
    let mut row_values = vec![f64::NAN; sample_slots.width()];
    let mut plan = DesignPlan::new(
        design,
        &sample_slots,
        &HashMap::new(),
        None,
        &MovedLags::default(),
    );
    // The aweights of `tobit` have mean 1. They divide the error variance in the Hessian, and
    // multiply the scores.
    let mut scored = model.esample.clone();
    if let Some([of_model, _]) = survey {
        for (&row, &counts) in of_model.rows.iter().zip(&of_model.in_subpop) {
            scored[row] &= counts;
        }
    }
    let used = |row: &usize| scored[*row];
    let of_variance = e_cmd == "tobit" && is_est_aw;
    let used_weights = (0..scored.len()).filter(used).filter_map(est_weight);
    let (count, total) = used_weights.fold((0.0, 0.0), |(n, sum), w| (n + 1.0, sum + w));

    for (row, &is_scored) in scored.iter().enumerate() {
        if !is_scored {
            continue;
        }
        // An observation whose data are gone has no score, but was in the Hessian of the model.
        let ew = est_weight(row)?;
        if ew == 0.0 {
            continue;
        }
        let outcome = match dep_var.data().get_num(row) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        };
        let is_second = match second {
            Some(name) => number(name, row)? != 0.0,
            None => outcome.is_some(),
        };
        // An observation that is not selected has no outcome, and may lack its regressors.
        let is_unselected = is_selection && !is_second;
        let yv = outcome.or(is_unselected.then_some(0.0))?;
        for (slot, cv) in covariates.iter().enumerate() {
            row_values[slot] = number(cv, row).or(is_unselected.then_some(0.0))?;
        }
        let eoff = match est_offset {
            _ if is_unselected => 0.0,
            Some((ov, is_log)) => {
                let v = number(ov, row).filter(|v| !*is_log || *v > 0.0)?;
                if *is_log { v.ln() } else { v }
            }
            None => 0.0,
        };
        plan.load(&row_values);
        let c_full = &plan.active;
        // The slopes of the likelihood where they are not those of the scores.
        let mut slopes = None;
        let off2 = match offset2 {
            Some(name) => number(name, row)?,
            None => 0.0,
        };
        let point = Point::of_likelihood(b, p_eqs, c_full, [eoff, off2]);
        let eta = point.index[0];
        let relative = ew * count / total;
        let ln_likelihood = match e_cmd {
            "nbreg" => indexed::ln_negative_binomial(yv, &point),
            "zinb" => {
                let probit = e.get_macro("inflate") == Some("probit");
                indexed::zinb_ln_likelihood(yv, probit, &point)
            }
            "etregress" => indexed::etregress_ln_likelihood(yv, is_second, &point),
            _ if is_unselected => indexed::ln_unselected(&point),
            "heckman" => indexed::etregress_ln_likelihood(yv, true, &point),
            "heckprobit" | "biprobit" => {
                indexed::biprobit_ln_likelihood([yv != 0.0, is_second], &point)
            }
            "tobit" => {
                let lower = limit("llopt", f64::NEG_INFINITY, row)?;
                let upper = limit("ulopt", f64::INFINITY, row)?;
                let of_weight = |w| indexed::tobit_ln_likelihood(yv, (lower, upper), w, &point);
                let mut weighted = of_weight(if of_variance { relative } else { 1.0 });
                slopes = Some(weighted.d);
                weighted.d = of_weight(1.0).d;
                weighted
            }
            "weibull" | "ereg" => {
                let failed = number("_d", row)? != 0.0;
                let is_hazard = e.get_macro("frm2") == Some("hazard");
                let times = (number("_t0", row)?, yv);
                indexed::survival_ln_likelihood(times, failed, is_hazard, &point)
            }
            // The observed negative Hessian (`-d^2 l / d eta^2`) also where the link is not
            // canonical, such as `probit`.
            _ => point.of_score(match (e_cmd, link_response) {
                ("glm", _) => {
                    crate::estimation::glm_count::glm_obs_score_and_info(e, yv, eta, 1.0)?
                }
                ("regress", _) => (yv - eta, 1.0),
                ("logit" | "logistic", _) => {
                    let pr = Response::Logistic.g(eta);
                    let y01 = if yv != 0.0 { 1.0 } else { 0.0 };
                    (y01 - pr, pr * (1.0 - pr))
                }
                ("probit", _) => {
                    let pr = Response::Probit.g(eta).clamp(1e-15, 1.0 - 1e-15);
                    let phi = norm.pdf(eta);
                    let y01 = if yv != 0.0 { 1.0 } else { 0.0 };
                    let (score_eta, obs_hess_eta) = if y01 > 0.5 {
                        let r = phi / pr;
                        (r, r * (eta + r))
                    } else {
                        let r = phi / (1.0 - pr);
                        (-r, r * (-eta + r))
                    };
                    (score_eta, obs_hess_eta)
                }
                ("poisson" | "ppmlhdfe", _) => {
                    let mu = Response::PoissonExp.g(eta);
                    (yv - mu, mu)
                }
                ("fracreg", Response::Logistic) => {
                    let (_, s, h) = crate::estimation::fracreg::frac_logit_obs(yv, eta);
                    (s, h)
                }
                ("fracreg", Response::Probit) => {
                    let (_, s, h) = crate::estimation::fracreg::frac_probit_obs(yv, eta);
                    (s, h)
                }
                _ => return None,
            }),
        };
        // The index and the regressor of each coefficient, 1 for a parameter.
        let regressor = |&k: &usize| {
            let x = c_full.get(k).copied().unwrap_or(1.0);
            (indexed::index_of(k, p_eqs), x)
        };
        let regressors: Vec<(usize, f64)> = active_idx.iter().map(regressor).collect();
        // Under `[fw=w]`, each dataset row represents `ew` replicated unit observations, so
        // the per-unit score is unscaled (`resid_score * xk`) and the outer sum applies `ew`
        // multiplicity once (`sum_i ew_i * u_i^2`, cluster sum `sum_{i in c} ew_i * u_i`).
        // Under `margins, noweights` (`wtype_str.is_empty()`), Stata's `_robust` similarly weights
        // the equation score by the unweighted margins weight `1.0` while `H` retains `ew`.
        let (score_mult, bend_mult) = if of_variance {
            (relative, 1.0)
        } else {
            (ew, ew)
        };
        let score_mult = if is_est_fw || wtype_str.is_empty() {
            1.0
        } else {
            score_mult
        };
        let score = |&(i, x): &(usize, f64)| score_mult * ln_likelihood.d[i] * x;
        let s_act: Vec<f64> = regressors.iter().map(score).collect();
        let slopes = slopes.unwrap_or(ln_likelihood.d);
        for (ia, &(i, xi)) in regressors.iter().enumerate() {
            gradient[ia] += bend_mult * slopes[i] * xi;
            for (ib, &(j, xj)) in regressors.iter().enumerate() {
                h_mat[ia * pa + ib] -= bend_mult * ln_likelihood.bend[i][j] * xi * xj;
            }
        }
        est_scores.push((row, s_act));
        row_ew[row] = ew;
        w_total += ew;
        n_est += 1;
    }
    if n_est <= 1 || w_total <= 0.0 {
        return None;
    }
    // Invert symmetric positive-definite Hessian `h_mat` via Gauss-Jordan with partial pivoting,
    // scaled to a unit diagonal, so that the units of the regressors do not matter.
    let scale: Vec<f64> = (0..pa)
        .map(|k| h_mat[k * pa + k].abs().sqrt().recip())
        .collect();
    if scale.iter().any(|s| !s.is_normal()) {
        return None;
    }
    let mut aug = vec![0.0_f64; pa * (2 * pa)];
    for r in 0..pa {
        for c in 0..pa {
            aug[r * (2 * pa) + c] = scale[r] * h_mat[r * pa + c] * scale[c];
        }
        aug[r * (2 * pa) + pa + r] = 1.0;
    }
    for col in 0..pa {
        let mut piv_row = col;
        let mut piv_abs = aug[col * (2 * pa) + col].abs();
        for r in (col + 1)..pa {
            let v = aug[r * (2 * pa) + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if piv_abs < 1e-14 {
            return None;
        }
        if piv_row != col {
            for c in 0..(2 * pa) {
                aug.swap(col * (2 * pa) + c, piv_row * (2 * pa) + c);
            }
        }
        let piv = aug[col * (2 * pa) + col];
        for c in 0..(2 * pa) {
            aug[col * (2 * pa) + c] /= piv;
        }
        for r in 0..pa {
            if r == col {
                continue;
            }
            let f = aug[r * (2 * pa) + col];
            if f != 0.0 {
                for c in 0..(2 * pa) {
                    aug[r * (2 * pa) + c] -= f * aug[col * (2 * pa) + c];
                }
            }
        }
    }
    let mut h_inv = vec![0.0_f64; pa * pa];
    for r in 0..pa {
        for c in 0..pa {
            h_inv[r * pa + c] = scale[r] * aug[r * (2 * pa) + pa + c] * scale[c];
        }
    }

    // Build per-dataset-row influence matrix `u[row][col]` for every margin column.
    let m = columns.len();
    let mut u = vec![vec![0.0_f64; m]; n_rows];
    let mut row_active = vec![false; n_rows];
    // How far each margin is from the one that a model of the data in memory would give, more than
    // 1% of a standard error if the data have changed or constraints bind. Clusters and strata can
    // make a standard error 0, so the one without them counts if it is larger.
    let step = |r: usize| {
        (0..pa)
            .map(|c| h_inv[r * pa + c] * gradient[c])
            .sum::<f64>()
    };
    let steps: Vec<f64> = (0..pa).map(step).collect();
    let is_stale = |v: &[f64], u: &[Vec<f64>], row_ew: &[f64]| {
        (0..m).any(|ci| {
            let terms = active_idx.iter().zip(&steps);
            let off: f64 = terms.map(|(&k, step)| jac[ci][k] * step).sum();
            let squares = u
                .iter()
                .zip(row_ew)
                .map(|(influence, ew)| influence[ci].powi(2) * if is_est_fw { *ew } else { 1.0 });
            let se = v[ci * m + ci].max(squares.sum()).sqrt();
            !nonestimable[ci] && off.abs() > 1e-2 * se && off.abs() > 1e-10 * est[ci].abs()
        })
    };
    for &(row, _) in sample.iter().filter(|_| noesample) {
        row_active[row] = true;
        row_ew[row] = est_weight(row).unwrap_or(1.0);
    }
    // Black-box Stata 19.5: `noweights` leaves the scores unweighted, and the Hessian of `etregress`
    // has aweights that sum to the number of observations.
    let score_scale = if is_est_aw && !is_marg_aw && e_cmd == "etregress" {
        w_total / n_est as f64
    } else {
        1.0
    };
    for (row, s_act) in &est_scores {
        row_active[*row] |= !noesample;
        let mut psi_act = vec![0.0_f64; pa];
        for r in 0..pa {
            let mut acc = 0.0;
            for c in 0..pa {
                acc += h_inv[r * pa + c] * s_act[c];
            }
            psi_act[r] = acc;
        }
        for ci in 0..m {
            if is_reference(&columns[ci].deriv) || nonestimable[ci] {
                continue;
            }
            let jrow = &jac[ci];
            let mut jpsi = 0.0;
            for (ia, &k) in active_idx.iter().enumerate() {
                jpsi += jrow[k] * psi_act[ia];
            }
            u[*row][ci] += jpsi * score_scale;
        }
    }
    // Black-box Stata 19.5:
    // - Under `[fw=w]`, per-unit covariate-sampling influence is `(val - mbar) / W_sub` (unit
    //   multiplicity `row_ew[row]` is applied in the outer robust/cluster sum).
    // - Under `[aw=w]`, Stata normalizes the aweights to sum to `n_est` (`w_norm = w * n_est / W`)
    //   while dividing by the unnormalized subpopulation weight sum `W_sub`, matching Stata 19.5
    //   to full double precision across robust, cluster, `over()`, and weight-rescaling probes.
    // - Under `[aw=w]` with `noesample`, or with observations left out, the aweights sum to the
    //   number of observations that count, in the scores as well.
    let aw_scale = if is_est_aw && is_marg_aw {
        n_est as f64 / w_total
    } else {
        1.0
    };
    // - An observation that `expression()` leaves out of one margin counts for no margin, while the
    //   divisor stays the weight of all of them. The margin of a group is a ratio of two means, and
    //   only the mean of the values leaves out these observations, which shifts all influences
    //   (not so with clusters).
    // - The observations of a group count for no margin either if a slope of `expression()` is 0 at
    //   each of them. The same holds after `etregress` and `streg`.
    let w_sample: f64 = sample.iter().map(|(_, w)| w).sum();
    let mut weights = vec![0.0; n_rows];
    for &(row, w) in sample {
        weights[row] = w;
    }
    let influence = |row: usize, dev: f64, wsum: f64| {
        let mw = if is_est_fw && is_marg_fw {
            1.0
        } else {
            weights[row] * aw_scale
        };
        mw * dev / wsum
    };
    for ci in 0..m {
        if is_reference(&columns[ci].deriv) || nonestimable[ci] || col_wsums[ci] <= 0.0 {
            continue;
        }
        let (wsum, mbar) = (col_wsums[ci], est[ci]);
        let mut left_out = 0.0;
        let is_flat = no_chain_rule
            && matches!(columns[ci].deriv, Some((_, None)))
            && col_obs_vals[ci].iter().all(|(_, val)| *val == 0.0);
        let mut vals = col_obs_vals[ci].iter().peekable();
        for &obs_idx in &groups[columns[ci].over_group_idx] {
            let row = rows[obs_idx];
            if let Some((_, val)) = vals.next_if(|(obs, _)| *obs == obs_idx) {
                u[row][ci] += influence(row, val - mbar, wsum);
                row_active[row] &= !is_flat;
            } else {
                row_active[row] = false;
                left_out += weights[row];
            }
        }
        if left_out > 0.0 && !is_cluster {
            let shift = wsum / w_sample - (wsum - left_out) / (w_sample - left_out);
            for &(row, _) in sample {
                u[row][ci] += influence(row, mbar * shift, wsum);
            }
        }
    }
    if let Some([_, survey]) = survey {
        let scores: Vec<Vec<f64>> = survey.rows.iter().map(|&row| u[row].clone()).collect();
        // Black-box Stata 19.5: only strata center the totals of the units.
        let has_strata = e.get_macro("strata1").is_some();
        let v = svy::taylor_linearized_vce_with_centering(survey, &scores, m, has_strata).0;
        return (!is_stale(&v, &u, &row_ew)).then_some((v, 0.0));
    }
    let active = || (0..n_rows).filter(|&row| row_active[row]);
    let n_active = active().count() as f64;
    if n_active == 0.0 {
        return Some((Vec::new(), 0.0));
    }
    let w_active: f64 = active().map(|row| row_ew[row]).sum();
    let sample_scale = if is_est_aw && is_marg_aw {
        n_active / w_active / aw_scale
    } else {
        1.0
    };

    let is_ols = e_cmd == "regress";
    // OLS small-sample df uses total fitted regressors `k = pa + df_a` (NOT `e(rank)`, which
    // Stata caps at `G - 1` under cluster VCE), and effective sample size `N_eff = sum(fw)` for
    // `[fw=w]` vs their number otherwise, over the observations that count.
    let n_eff = if is_est_fw { w_active } else { n_active };
    let k_rank = (pa
        + e.get_scalar("df_a")
            .and_then(scalar_f64)
            .map_or(0, |d| d.round().max(0.0) as usize)) as f64;
    for influence in u.iter_mut().flatten() {
        *influence *= sample_scale;
    }
    let mut v_out = vec![0.0_f64; m * m];
    let mut n_clust = 0.0;
    // Black-box Stata 19.5: the variance of one observation or one cluster is zero, and `n_eff`
    // below `k_rank` makes it negative.
    if n_active <= 1.0 {
        n_clust = 1.0;
    } else if is_cluster {
        let clustvar = e.get_macro("clustvar")?;
        let cvar = session.dataset().variable(clustvar)?;
        let mut clusters: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (row, &act) in row_active.iter().enumerate() {
            if !act {
                continue;
            }
            let key = match cvar.data() {
                crate::dataset::ColumnData::Str(col) => {
                    String::from_utf8_lossy(col.bytes_at(row)).into_owned()
                }
                crate::dataset::ColumnData::StrL(v) => {
                    String::from_utf8_lossy(v.get(row)?.as_bytes()).into_owned()
                }
                _ => match cvar.data().get_num(row)? {
                    StataNum::Finite(v) => format!("{}", v.to_bits()),
                    _ => continue,
                },
            };
            let mult = if is_est_fw { row_ew[row] } else { 1.0 };
            let entry = clusters.entry(key).or_insert_with(|| vec![0.0_f64; m]);
            for ci in 0..m {
                entry[ci] += mult * u[row][ci];
            }
        }
        n_clust = clusters.len() as f64;
        let scale = if n_clust <= 1.0 {
            0.0
        } else if is_ols {
            n_clust / (n_clust - 1.0) * ((n_eff - 1.0) / (n_eff - k_rank))
        } else {
            n_clust / (n_clust - 1.0)
        };
        for ug in clusters.values() {
            for r in 0..m {
                for c in 0..=r {
                    v_out[r * m + c] += ug[r] * ug[c];
                }
            }
        }
        for r in 0..m {
            for c in 0..=r {
                let val = scale * v_out[r * m + c];
                v_out[r * m + c] = val;
                v_out[c * m + r] = val;
            }
        }
    } else {
        let scale = n_eff / (n_eff - if is_ols { k_rank } else { 1.0 });
        for (row, &act) in row_active.iter().enumerate() {
            if !act {
                continue;
            }
            let mult = if is_est_fw { row_ew[row] } else { 1.0 };
            for r in 0..m {
                for c in 0..=r {
                    v_out[r * m + c] += mult * u[row][r] * u[row][c];
                }
            }
        }
        for r in 0..m {
            for c in 0..=r {
                let val = scale * v_out[r * m + c];
                v_out[r * m + c] = val;
                v_out[c * m + r] = val;
            }
        }
    }
    (!is_stale(&v_out, &u, &row_ew)).then_some((v_out, n_clust))
}

/// The design behind the `svy` estimation results, or the part of it within `if` and `in`, without
/// the subpopulation.
fn survey_sample(
    session: &StataSession,
    e: &crate::session::ReturnStore,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
) -> Result<svy::SvySampleRows, SessionError> {
    let text = |name: &str| e.get_macro(name).map(str::to_string);
    let design = svy::SvyDesign {
        su1: text("su1"),
        strata1: text("strata1"),
        fpc1: text("fpc1"),
        wexp: text("wexp"),
        singleunit: text("singleunit").unwrap_or_default(),
        ..Default::default()
    };
    let is_part = if_expr.is_some() || in_range.is_some();
    if is_part && design.singleunit == "centered" {
        return Err(SessionError::not_implemented(
            "margins, vce(unconditional) in a part of a singleunit(centered) design",
        ));
    }
    let prefix = match e.get_macro("subpop").filter(|_| !is_part) {
        Some(subpop) => subpop_of_fit(subpop)?,
        None => svy::SvyPrefixOpts::default(),
    };
    let used = match if_expr {
        Some(condition) => &format!("e(sample) & ({condition})"),
        None => "e(sample)",
    };
    let survey = svy::build_svy_sample(session, &design, &prefix, Some(used), in_range, &[], &[])?;
    let n_used = session
        .e_sample()
        .into_iter()
        .flatten()
        .filter(|used| **used);
    if !is_part && survey.rows.len() < n_used.count() {
        return Err(SessionError::not_implemented(
            "margins, vce(unconditional) with missing values in the survey design",
        ));
    }
    Ok(survey)
}

/// Black-box Stata 19.5: `at()` may only fix a factor at a level present in `e(b)`, or at its
/// means (`at((median) _all)` is r(198) if `_all` includes a factor).
fn check_factor_settings(
    design: &FittedDesignSpec,
    factors: &[(String, Vec<i64>, i64)],
    at_points: &[AtPoint],
) -> Result<(), SessionError> {
    let is_factor = |var: &String| factors.iter().any(|(name, _, _)| name == var);
    for (var, setting) in at_points.iter().flatten().filter(|(var, _)| is_factor(var)) {
        let message = match setting {
            AtSetting::Value(v)
                if factor_eb_levels(design, var)
                    .iter()
                    .all(|&l| !is_level(*v, l)) =>
            {
                format!("{var}: level {} not found in e(b)", fmt_g(*v))
            }
            AtSetting::Value(_) | AtSetting::Stat(AtStat::Mean | AtStat::AsObserved) => continue,
            AtSetting::Stat(stat) => format!(
                "factor variable {var} not allowed with ({}) in at()",
                stat_label(stat)
            ),
        };
        return Err(SessionError::runtime(198, message));
    }
    Ok(())
}

/// The rows that `margins` averages over: those of `if` and `in` that the model used, or with
/// `every_row` all of them. In a loop over groups they are few, and the others are passed quickly.
fn averaged_rows(if_in: &RowSelection, used: &[bool], every_row: bool) -> Vec<usize> {
    match every_row {
        true => if_in.rows().collect(),
        false => if_in.rows_marked(used),
    }
}

/// The weights of the averages: those typed on `margins`, or the model's.
struct AveragingWeights {
    /// `pweight`, `aweight`, `fweight`, `iweight`, or empty.
    kind: String,
    expr: Option<Expr>,
    /// What `svyset` names, after `svy`: an observation that lacks one of these does not count.
    design: Vec<Expr>,
    /// Whether an observation of weight 0 counts in `r(N)`, but not in `r(N_sub)`.
    keeps_zeros: bool,
    /// `if`, `in`, or `noesample`.
    is_filtered: bool,
}

impl AveragingWeights {
    fn new(
        session: &StataSession,
        opts: &MarginsOptions,
        e: &crate::session::ReturnStore,
        is_filtered: bool,
    ) -> Result<Self, SessionError> {
        let of_model = e.get_macro("wtype").unwrap_or("").trim();
        let (kind, text) = match &opts.weight {
            Some(typed) => (typed.kind.stata_name(), typed.expr.as_str()),
            None if opts.noweights => ("", ""),
            None => (of_model, e.get_macro("wexp").unwrap_or("").trim()),
        };
        let text = text.strip_prefix('=').unwrap_or(text).trim();
        if !matches!(kind, "" | "pweight" | "aweight" | "fweight" | "iweight") {
            return Err(SessionError::not_implemented(format!(
                "margins after {kind} estimation"
            )));
        }
        if !kind.is_empty() && text.is_empty() {
            return Err(SessionError::runtime(
                459,
                "e(wexp) missing for weighted estimation",
            ));
        }
        let is_svy = e.get_macro("prefix") == Some("svy");
        let mut design = Vec::new();
        if is_svy {
            // Black-box Stata 19.5: the current `svyset` counts, and all that it names has to exist.
            let set = svy::SvyDesign::load(session)
                .ok_or_else(|| SessionError::runtime(119, "data not set up for svy, use svyset"))?;
            for text in [set.su1, set.strata1, set.wexp, set.fpc1].iter().flatten() {
                design.push(parse_expr(text.trim_start_matches(['=', ' ']))?);
            }
        }
        Ok(Self {
            kind: kind.to_string(),
            expr: (!kind.is_empty()).then(|| parse_expr(text)).transpose()?,
            design,
            keeps_zeros: kind == "iweight" || is_svy,
            is_filtered,
        })
    }

    /// The weight of an observation, 0 if missing, and whether it is missing. `None` if it does not
    /// count at all. Black-box Stata 19.5: without a weight (0 or missing), it still counts in
    /// `r(N)` and `r(N_sub)`, unless `if`, `in`, or `noesample` selects.
    fn of_row(
        &self,
        session: &StataSession,
        row: usize,
    ) -> Result<Option<(f64, bool)>, SessionError> {
        self.weigh(session, self.variable(session), row)
    }

    /// The variable that most weights are, for [`Self::weigh`].
    fn variable<'s>(&self, session: &'s StataSession) -> Option<&'s ColumnData> {
        let Some(Expr::Ident(name)) = &self.expr else {
            return None;
        };
        let var = session.dataset().variable(name)?;
        let is_read = !name.starts_with('_') && var.storage_type().is_numeric();
        is_read.then(|| var.data())
    }

    /// [`Self::of_row`] for many observations, with the [`Self::variable`] looked up once.
    fn weigh(
        &self,
        session: &StataSession,
        data: Option<&ColumnData>,
        row: usize,
    ) -> Result<Option<(f64, bool)>, SessionError> {
        for part in &self.design {
            if eval_expr(part, session, Some(row))?.is_missing() {
                return Ok(None);
            }
        }
        let Some(expr) = &self.expr else {
            return Ok(Some((1.0, false)));
        };
        let weight = match data {
            Some(data) => data.get_num(row),
            None => match eval_expr(expr, session, Some(row))? {
                crate::dataset::StataValue::Numeric(weight) => Some(weight),
                _ => None,
            },
        };
        let weight = match weight {
            Some(StataNum::Finite(w)) => Some(w),
            _ => None,
        };
        if weight.is_some_and(|w| w < 0.0) {
            return Err(SessionError::runtime(402, "negative weights encountered"));
        }
        if self.kind == "fweight" && weight.is_some_and(|w| (w - w.round()).abs() > 1e-12) {
            return Err(SessionError::runtime(
                401,
                "may not use noninteger frequency weights",
            ));
        }
        Ok(match weight {
            Some(w) if w > 0.0 || self.keeps_zeros => Some((w, false)),
            _ => (!self.is_filtered).then_some((0.0, weight.is_none())),
        })
    }
}

/// The `over()` group of an observation, unless a value is missing.
fn over_group(session: &StataSession, over_vars: &[String], row: usize) -> Option<Vec<i64>> {
    let data = |v: &String| session.dataset().variable(v).map(|var| var.data());
    levels_in(&over_vars.iter().map(data).collect::<Vec<_>>(), row)
}

/// The values of the columns in `row` as levels, unless one is missing.
fn levels_in(columns: &[Option<&ColumnData>], row: usize) -> Option<Vec<i64>> {
    let level = |data: &Option<&ColumnData>| match (*data)?.get_num(row) {
        Some(StataNum::Finite(level)) => Some(level as i64),
        _ => None,
    };
    columns.iter().map(level).collect()
}

/// Whether `margins, post` keeps an observation of `r(N)` in `e(sample)`. Black-box Stata 19.5:
/// always with `subpop()`, else not if its weight `is_zero`, not missing, and such weights count, nor
/// if it is in no `over()` group.
fn stays_in_sample(
    session: &StataSession,
    opts: &MarginsOptions,
    over_vars: &[String],
    row: usize,
    is_zero: bool,
) -> bool {
    opts.subpop.is_some() || !is_zero && over_group(session, over_vars, row).is_some()
}

/// Whether the levels of each factor in the marginlist and in `over()` have the same weight:
/// `r(balanced)` with `pwcompare`. Black-box Stata 19.5: the cells of several factors may differ.
/// Observations count instead of weights if the last margin is computed in one row ([`OneRow`]).
fn is_balanced(
    (observed, weights): (&ObsTable, &[f64]),
    cells: &[MarginCell],
    over_groups: &[Vec<(String, i64)>],
    is_one_row: bool,
) -> bool {
    let mut factors: BTreeMap<&str, BTreeMap<i64, Vec<f64>>> = BTreeMap::new();
    let listed = cells.iter().flat_map(|cell| cell.fix);
    for (var, level) in listed.chain(over_groups.iter().flatten()) {
        factors.entry(var).or_default().entry(*level).or_default();
    }
    factors.into_iter().all(|(var, mut levels)| {
        let value = observed.column(var);
        for (idx, weight) in weights.iter().enumerate() {
            let level = Some(value(idx)).filter(|v| is_factor_level(*v));
            if let Some(found) = level.and_then(|v| levels.get_mut(&(v as i64))) {
                found.push(if is_one_row { 1.0 } else { *weight });
            }
        }
        let sums = levels.into_values().map(compensated_sum);
        let mut sums = sums.filter(|sum| *sum != 0.0);
        let first = sums.next().unwrap_or(0.0);
        sums.all(|sum| (sum - first).abs() <= 1e-14 * first.abs())
    })
}

/// Stata reports zeros, or r(504), for an `over()` group whose weights are all 0.
fn refuse_weightless<'a>(
    mut weightless: impl Iterator<Item = &'a Vec<i64>>,
    groups: &[Vec<(String, i64)>],
) -> Result<(), SessionError> {
    let has_weight = |key: &Vec<i64>| {
        (groups.iter()).any(|group| group.iter().map(|(_, level)| level).eq(key.iter()))
    };
    if weightless.all(has_weight) {
        return Ok(());
    }
    Err(SessionError::not_implemented(
        "margins, over() with a group whose weights are all 0",
    ))
}

#[allow(clippy::too_many_arguments)]
fn prepare_multi_eq_sample(
    session: &StataSession,
    model: &EstimationResult,
    e: &crate::session::ReturnStore,
    opts: &MarginsOptions,
    covariates: &[String],
    active_offset: &Option<(String, bool)>,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
    allow_predict_outcome_with_xb: bool,
) -> Result<MultiEqMarginsSample, SessionError> {
    if opts.unconditional {
        return Err(SessionError::not_implemented(
            "margins, vce(unconditional) after ordered/multinomial model",
        ));
    }
    if opts.plot.is_some() {
        return Err(SessionError::not_implemented(
            "margins, plot after ordered/multinomial model",
        ));
    }
    for spec in &opts.predict_specs {
        if let Some(p) = spec.stat.as_deref() {
            match p {
                "pr" | "p" | "xb" | "eta" => {}
                other => {
                    return Err(SessionError::runtime(
                        198,
                        format!("option predict({other}) not allowed"),
                    ));
                }
            }
            if matches!(p, "xb" | "eta")
                && spec.outcome.as_deref().is_some_and(|s| !s.is_empty())
                && !allow_predict_outcome_with_xb
            {
                return Err(SessionError::runtime(
                    198,
                    "option outcome() not allowed with predict(xb)",
                ));
            }
        }
    }

    let mut over_vars = opts.over.clone();
    over_vars.retain(|v| !v.is_empty());
    for ov in &over_vars {
        let var = session
            .dataset()
            .variable(ov)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {ov} not found")))?;
        if !var.storage_type().is_numeric() {
            return Err(SessionError::runtime(109, format!("{ov}: type mismatch")));
        }
    }

    let is_filtered = opts.noesample || if_expr.is_some() || in_range.is_some();
    let weights = AveragingWeights::new(session, opts, e, is_filtered)?;
    let is_fweight = weights.kind == "fweight";

    let if_in = crate::commands::eval_row_selection(session, if_expr, in_range)?;
    // Without `subpop()` every observation counts.
    let mut subpop: Option<Vec<bool>> = None;
    if let Some(subpop_raw) = opts.subpop.as_deref() {
        let (sp_var_raw, sp_if, sp_in) = crate::commands::extract_if_in(subpop_raw)?;
        let subpop_mask = subpop.insert(crate::commands::eval_row_mask(
            session,
            sp_if.as_deref(),
            sp_in.as_ref(),
        )?);
        let sp_var = sp_var_raw.trim();
        if !sp_var.is_empty() {
            let var = session.dataset().variable(sp_var).ok_or_else(|| {
                SessionError::runtime(111, format!("variable {sp_var} not found"))
            })?;
            for (r, slot) in subpop_mask.iter_mut().enumerate() {
                if *slot {
                    *slot = matches!(
                        var.data().get_num(r),
                        Some(StataNum::Finite(v)) if v != 0.0
                    );
                }
            }
        }
    }

    let mut observed = ObsTable::new(covariates.iter().chain(&over_vars));
    let mut vals = vec![f64::NAN; observed.width()];
    let mut rows: Vec<usize> = Vec::new();
    let mut obs_offsets: Vec<f64> = Vec::new();
    let mut obs_weights: Vec<f64> = Vec::new();
    let mut obs_over_vals: Vec<Vec<i64>> = Vec::new();
    let (mut n_obs, mut n_left_out) = (0.0, 0.0);
    let in_subpop = |row: usize| subpop.as_ref().is_none_or(|subpop| subpop[row]);
    let n_rows = session.dataset().n_obs();
    let mut posted_sample = vec![false; if opts.post { n_rows } else { 0 }];
    let mut weightless = BTreeSet::new();

    for row in averaged_rows(&if_in, &model.esample, opts.noesample) {
        let Some((w, is_missing)) = weights.of_row(session, row)? else {
            continue;
        };
        let mut ok = true;
        for (slot, name) in covariates.iter().enumerate() {
            let Some(var) = session.dataset().variable(plain_name(name)) else {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {name} not found"),
                ));
            };
            match var.data().get_num(row) {
                Some(StataNum::Finite(v)) => vals[slot] = v,
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let off = match active_offset {
            Some((ov, is_log)) => {
                match session
                    .dataset()
                    .variable(ov)
                    .map(|c| c.data().get_num(row))
                {
                    Some(Some(StataNum::Finite(v))) if !*is_log => v,
                    Some(Some(StataNum::Finite(v))) if v > 0.0 => v.ln(),
                    _ => f64::NAN,
                }
            }
            None => 0.0,
        };
        let group = Some(row).filter(|&row| in_subpop(row));
        let group = group.and_then(|row| over_group(session, &over_vars, row));
        if off.is_nan() && group.is_some() && w != 0.0 {
            return Err(SessionError::runtime(
                322,
                "cannot compute the predictions of all observations",
            ));
        }
        let row_count = if is_fweight { w } else { 1.0 };
        n_obs += row_count;
        if let Some(stays) = posted_sample.get_mut(row) {
            let is_zero = w == 0.0 && !is_missing && weights.keeps_zeros;
            *stays = stays_in_sample(session, opts, &over_vars, row, is_zero);
        }
        if w == 0.0 {
            if group.is_none() || weights.keeps_zeros && !is_missing {
                n_left_out += row_count;
            }
            weightless.extend(group);
            continue;
        }
        if off.is_nan() || !in_subpop(row) {
            n_left_out += row_count;
            observed.leave_out(&vals[..covariates.len()]);
            continue;
        }
        let mut ov_row = Vec::with_capacity(over_vars.len());
        for ov in &over_vars {
            let var = session.dataset().variable(ov);
            match var.and_then(|c| c.data().get_num(row)) {
                Some(StataNum::Finite(v)) if is_factor_level(v) => {
                    vals[observed.slots[ov]] = v;
                    ov_row.push(v as i64);
                }
                Some(StataNum::Finite(_)) => {
                    let message = format!(
                        "{ov}: factor variables may not contain negative or noninteger values"
                    );
                    return Err(SessionError::runtime(198, message));
                }
                _ => break,
            }
        }
        if ov_row.len() < over_vars.len() {
            n_left_out += row_count;
            observed.leave_out(&vals[..covariates.len()]);
            continue;
        }
        rows.push(row);
        observed.push(&vals);
        obs_offsets.push(off);
        obs_weights.push(w);
        obs_over_vals.push(ov_row);
    }
    if observed.len() == 0 {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let n_sub =
        (opts.subpop.is_some() || n_left_out > 0.0).then_some((n_obs - n_left_out) as usize);

    let (over_groups, group_obs_indices) = if over_vars.is_empty() {
        (vec![Vec::new()], vec![(0..observed.len()).collect()])
    } else {
        let mut grp_map: BTreeMap<Vec<i64>, Vec<usize>> = BTreeMap::new();
        for (idx, ov) in obs_over_vals.into_iter().enumerate() {
            grp_map.entry(ov).or_default().push(idx);
        }
        let mut groups = Vec::with_capacity(grp_map.len());
        let mut idxs = Vec::with_capacity(grp_map.len());
        for (vals, rows) in grp_map {
            let pairs: Vec<(String, i64)> = over_vars.iter().cloned().zip(vals).collect();
            groups.push(pairs);
            idxs.push(rows);
        }
        (groups, idxs)
    };
    refuse_weightless(weightless.iter(), &over_groups)?;

    Ok(MultiEqMarginsSample {
        rows,
        observed,
        obs_offsets,
        obs_weights,
        has_weights: weights.expr.is_some(),
        is_fweight,
        n_obs: n_obs as usize,
        n_sub,
        over_groups,
        group_obs_indices,
        posted_sample,
    })
}

/// Build an `at()` / `atmeans` environment over a specific observation subset (`obs_indices`),
/// honoring estimation weights and exact Stata percentile interpolation.
#[allow(clippy::too_many_arguments)]
fn build_multi_eq_at_env(
    point: Option<&AtPoint>,
    atmeans: bool,
    asbalanced: bool,
    over_vars: &[String],
    covariates: &[String],
    factors: &[(String, Vec<i64>, i64)],
    observed: &ObsTable,
    obs_weights: &[f64],
    has_weights: bool,
    obs_indices: &[usize],
) -> HashMap<String, Cov> {
    let factor_of = |name: &str| factors.iter().find(|(v, _, _)| v == name);
    let w_total: f64 = obs_indices.iter().map(|&i| obs_weights[i]).sum();
    let compute_pct = |var: &str, p: f64| -> f64 {
        let value = observed.column(var);
        let pairs = obs_indices.iter().map(|&i| (value(i), obs_weights[i]));
        percentile(pairs.collect(), has_weights, p)
    };
    let mix_of = |var: &str, levels: &[i64]| -> Vec<(i64, f64)> {
        let value = observed.column(var);
        levels
            .iter()
            .map(|&l| {
                let lw: f64 = obs_indices
                    .iter()
                    .filter(|&&i| is_level(value(i), l))
                    .map(|&i| obs_weights[i])
                    .sum();
                (l, lw / w_total)
            })
            .collect()
    };
    let mean_of = |var: &str| -> f64 {
        let value = observed.column(var);
        obs_indices
            .iter()
            .map(|&i| obs_weights[i] * value(i))
            .sum::<f64>()
            / w_total
    };
    let extreme_of = |var: &str, start: f64, pick: fn(f64, f64) -> f64| -> f64 {
        let value = observed.column(var);
        obs_indices.iter().map(|&i| value(i)).fold(start, pick)
    };
    let mut fixed: HashMap<String, Cov> = HashMap::new();
    if let Some(pt) = point {
        for (var, setting) in pt {
            let fac = factor_of(var);
            let cov = match setting {
                AtSetting::Value(v) => Cov::Value(*v),
                AtSetting::Stat(AtStat::AsObserved) => continue,
                AtSetting::Stat(AtStat::Mean) if fac.is_some() => {
                    let (_, lvls, _) = fac.expect("checked");
                    Cov::Mix(mix_of(var, lvls))
                }
                AtSetting::Stat(AtStat::Mean) => Cov::Value(mean_of(var)),
                AtSetting::Stat(AtStat::Min) => {
                    Cov::Value(extreme_of(var, f64::INFINITY, f64::min))
                }
                AtSetting::Stat(AtStat::Max) => {
                    Cov::Value(extreme_of(var, f64::NEG_INFINITY, f64::max))
                }
                AtSetting::Stat(AtStat::Zero) => Cov::Value(0.0),
                AtSetting::Stat(AtStat::Median) => Cov::Value(compute_pct(var, 50.0)),
                AtSetting::Stat(AtStat::Pctile(p)) => Cov::Value(compute_pct(var, *p)),
            };
            fixed.insert(var.clone(), cov);
        }
    }
    // Same precedence as in `exec_margins_inner`: `at()`, `asbalanced`, `atmeans`.
    for var in covariates {
        if point.is_some_and(|p| p.iter().any(|(v, _)| v == var)) {
            continue;
        }
        let cov = match factor_of(var) {
            Some((_, lvls, _)) if asbalanced => {
                if over_vars.contains(var) {
                    continue;
                }
                let w = 1.0 / lvls.len().max(1) as f64;
                Cov::Balanced(lvls.iter().map(|&l| (l, w)).collect())
            }
            _ if !atmeans => continue,
            Some((_, lvls, _)) => Cov::Mix(mix_of(var, lvls)),
            None => Cov::Value(mean_of(var)),
        };
        fixed.insert(var.clone(), cov);
    }
    float_env(&fixed)
}

/// What the tables of every `margins` engine need to know about one margin.
#[derive(Clone, Copy)]
struct MarginCell<'a> {
    stripe: &'a (String, String),
    term: usize,
    pred: usize,
    at: usize,
    over: usize,
    deriv: &'a Option<(String, Option<(i64, i64)>)>,
    fix: &'a [(String, i64)],
    is_base: bool,
}

impl MarginCell<'_> {
    /// Whether the margin gives every covariate a value (`atmeans`, `at(x=3 g=1)`). Black-box Stata
    /// 19.5: not so when `at()` or `atmeans` is given but the marginlist and `dydx()` leave it
    /// nothing to fix.
    fn is_constant(
        &self,
        opts: &MarginsOptions,
        covariates: &[String],
        env: &HashMap<String, Cov>,
    ) -> bool {
        let is_fixed = listed_covariates(covariates, self.fix, env);
        let has_value = |var: &String| {
            is_fixed(var) || matches!(env.get(var), Some(Cov::Value(_) | Cov::Mix(_)))
        };
        let is_open = |var: &String| {
            !self.fix.iter().any(|(fixed, _)| fixed == var)
                && !matches!(self.deriv, Some((name, Some(_))) if name == var)
        };
        !covariates.is_empty()
            && covariates.iter().all(has_value)
            && ((opts.at.is_empty() && !opts.atmeans) || covariates.iter().any(is_open))
    }
}

impl MarginColumn {
    fn cell(&self) -> MarginCell<'_> {
        MarginCell {
            stripe: &self.stripe,
            term: self.term_idx,
            pred: self.pred_idx,
            at: self.at.unwrap_or(0),
            over: self.over_group_idx,
            deriv: &self.deriv,
            fix: &self.fix_levels,
            is_base: self.is_base,
        }
    }
}

/// Dimension tag for one axis in the unified `margins, contrast` / `r.` contrast engine.
#[derive(Clone, Debug, PartialEq, Eq)]
enum ContrastAxisKind {
    Predict,
    At,
    Over(String),
    Margin(String),
}

impl ContrastAxisKind {
    fn dim_name(&self) -> &str {
        match self {
            Self::Predict => "_predict",
            Self::At => "_at",
            Self::Over(v) | Self::Margin(v) => v.as_str(),
        }
    }

    fn value_of(&self, it: &ContrastItemMeta, over_groups: &[Vec<(String, i64)>]) -> Option<i64> {
        match self {
            Self::Predict => Some((it.pred_idx + 1) as i64),
            Self::At => Some((it.at_idx + 1) as i64),
            Self::Over(v) => over_groups
                .get(it.over_idx)
                .and_then(|g| g.iter().find(|(ov, _)| ov == v))
                .map(|(_, l)| *l),
            Self::Margin(v) => it
                .fix_levels
                .iter()
                .find(|(fv, _)| fv == v)
                .map(|(_, l)| *l),
        }
    }
}

/// Black-box Stata/SE 19.5: a matrix has at most 11,000 columns.
fn check_column_count(count: usize) -> Result<(), SessionError> {
    if count > 11_000 {
        let message = "unable to allocate matrix; more than 11,000 columns";
        return Err(SessionError::runtime(915, message));
    }
    Ok(())
}

/// Lightweight per-column descriptor shared by single-eq, ordered, and multinomial `margins`
/// contrast transformations and Wald test construction.
#[derive(Clone)]
struct ContrastItemMeta {
    eq: String,
    term_idx: usize,
    pred_idx: usize,
    at_idx: usize,
    over_idx: usize,
    empty_over: Vec<(String, i64)>,
    fix_levels: Vec<(String, i64)>,
    deriv: Option<(String, Option<(i64, i64)>)>,
    is_base: bool,
}

/// Group of contrast column indices forming one Wald F/chi2 test row in `r(F)`/`r(chi2)`.
struct WaldGroup {
    col_indices: Vec<usize>,
    kind: TestKind,
}

/// What a test covers, as `r(test_info)` counts it. Black-box StataNow/SE 19.5.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TestKind {
    /// One of the contrasts of a term.
    Single = 0,
    /// A term that has one test only.
    Term = 1,
    /// One of the contrasts within a level.
    Within = 2,
    /// All contrasts of a term.
    Joint = 3,
    /// All contrasts within levels.
    JointWithin = 4,
    /// All terms.
    Overall = 5,
}

/// What each compared level of a dimension (`g`, `_at`, `_predict`) is compared with.
type ContrastBases = HashMap<String, BTreeMap<i64, Versus>>;

/// Output of `apply_margins_contrasts` when at least one dimension is contrasted.
struct ContrastApplied {
    /// New column metadata (retaining each contrast's target `(pred_idx, at_idx, over_idx, fix_levels)`).
    items: Vec<ContrastItemMeta>,
    /// Formatted contrast stripes `(eq, name)`.
    stripes: Vec<(String, String)>,
    /// Contrasted estimates `L * est_old`.
    est: Vec<f64>,
    /// Contrasted Jacobian rows `L * jac_old`.
    jac: Vec<Vec<f64>>,
    /// Non-estimable flag per contrasted column.
    nonestimable: Vec<bool>,
    /// Transformed unconditional covariance `L * V_old * L'` (when `v_uncond` was provided).
    v_uncond: Option<Vec<f64>>,
    /// Linear contrast matrix `L` (`m_c x m_0`, row-major).
    l_matrix: StataMatrix,
    /// The dimensions compared, for the value labels of `saving()`.
    contrast_bases: ContrastBases,
    /// Some term has an operator on each dimension it contrasts.
    operators: bool,
    /// Ordered Wald test column groups (`r(F)` / `r(chi2)`, `r(df)`, `r(df2)`, `r(p)`).
    wald_groups: Vec<WaldGroup>,
}

/// Those of the margins `names`, which are not estimated, that are empty cells, not omitted ones.
/// Black-box StataNow/SE 19.5: at `at()` and for one of several predictions they always are, else
/// if no observation in `rows`, those the run averages over, has this combination of levels.
fn empty_cells<'a>(
    session: &StataSession,
    names: impl Iterator<Item = &'a String>,
    rows: &[usize],
) -> BTreeSet<String> {
    let mut observed: HashMap<Vec<String>, BTreeSet<Vec<i64>>> = HashMap::new();
    let mut is_empty = |name: &&String| {
        let Some(levels) = stripe_levels(name).filter(|levels| levels.len() > 1) else {
            return name.ends_with("._at") || name.ends_with("._predict");
        };
        let (cell, vars): (Vec<i64>, Vec<String>) =
            levels.iter().map(|(l, var)| (*l, var.to_string())).unzip();
        let cells = observed.entry(vars).or_insert_with_key(|vars| {
            let cells = rows
                .iter()
                .filter_map(|row| over_group(session, vars, *row));
            cells.collect()
        });
        !cells.contains(&cell)
    };
    names.filter(|name| is_empty(name)).cloned().collect()
}

/// What `margins` warns about its `expression()`, averaged over `rows`. Black-box StataNow/SE 19.5:
/// that it does not predict, and that it is the same for all of them, before `at()` and the like.
fn expression_warnings(
    session: &StataSession,
    opts: &MarginsOptions,
    rows: &[usize],
) -> Vec<&'static str> {
    let function = opts.function.as_ref();
    let text = opts.expression.as_ref();
    let Some(text) = text.filter(|_| function.is_some_and(|f| f.predictions.is_empty())) else {
        return Vec::new();
    };
    let mut warnings =
        vec!["warning: option expression() does not contain option predict() or xb()."];
    if let Ok(tree) = parse_expr(text) {
        let mut values = rows.iter().map(|row| eval_expr(&tree, session, Some(*row)));
        if let Some(Ok(first)) = values.next()
            && values.all(|value| value.is_ok_and(|value| value == first))
        {
            warnings.push("warning: prediction constant over observations.");
        }
    }
    warnings
}

/// What a run of `margins` leaves behind.
struct RunResults<'a> {
    opts: &'a MarginsOptions,
    model: &'a EstimationResult,
    margins: Margins<'a>,
    tables: &'a mut RunTables,
    /// The observations averaged over.
    rows: &'a [usize],
    /// `e(sample)` with `post`.
    posted_sample: Vec<bool>,
    is_balanced: bool,
    /// The tests of contrasts, and `r(L)`.
    contrasts: Option<(Vec<WaldGroup>, StataMatrix)>,
    /// Whether some contrast has an operator.
    has_operators: bool,
    /// The other results.
    r: crate::session::ReturnStore,
    /// Whether some derivative is that of a factor with several levels.
    has_factor_derivative: bool,
    level: f64,
}

impl RunResults<'_> {
    /// Refuse `emptycells(reweight)` where Stata leaves empty cells out of the average over a
    /// balanced factor. Black-box Stata 19.5: elsewhere the option changes no number.
    fn check_reweighting(&self) -> Result<(), SessionError> {
        let columns = &self.model.design.columns;
        let has_empty = match self.opts.skips_estimability() {
            true => columns.iter().any(|c| c.components.len() > 1),
            false => {
                columns.iter().any(|c| c.is_empty) || self.margins.nonestimable.contains(&true)
            }
        };
        let is_balanced = |(name, words): (&String, &String)| {
            name.starts_with("atstats") && words.contains("asbalanced")
        };
        if self.opts.emptycells() == "reweight"
            && has_empty
            && self.r.macros.iter().any(is_balanced)
        {
            return Err(SessionError::not_implemented(
                "margins, emptycells(reweight) with a balanced factor and empty cells",
            ));
        }
        Ok(())
    }

    /// Leave the results in `r()`, print them, and put them in `e()` with `post`. Black-box
    /// StataNow/SE 19.5: what belongs to the table is not posted, nor are the tests that are
    /// adjusted for the survey design: every replay adjusts them.
    fn publish(self, session: &mut StataSession) -> Result<(), SessionError> {
        self.check_reweighting()?;
        let Self {
            opts,
            model,
            tables,
            rows,
            posted_sample,
            is_balanced,
            mut r,
            ..
        } = self;
        let Margins {
            stripes,
            est,
            v,
            nonestimable,
            use_t,
            df_r,
            ..
        } = self.margins;
        check_margins_saving(session, opts)?;
        let warnings = expression_warnings(session, opts, rows);
        let hides = ["noemptycells switch", "noomitted"].map(|name| opts.given.contains(name));
        if self.contrasts.is_none() && (opts.post || hides.contains(&true)) {
            let names = tables.table.col_stripes.iter().zip(nonestimable);
            let names = names.filter(|((_, name), failed)| **failed || is_marked_omitted(name));
            tables.empty = empty_cells(session, names.map(|((_, name), _)| name), rows);
        }
        let row = |name: &str| vec![(String::new(), name.to_string())];
        let rows = |n: usize| (1..=n).flat_map(|i| row(&format!("r{i}"))).collect();
        let numbered = |n: usize| -> Vec<(String, String)> {
            (1..=n).map(|j| (String::new(), format!("c{j}"))).collect()
        };
        r.macros.extend(tables.macros.clone());
        let is_contrast = self.contrasts.is_some();
        let cmd = match &tables.pairs {
            Some(_) => "pwcompare",
            None if is_contrast => "contrast",
            None => "margins",
        };
        r.set_macro("cmd", cmd);
        r.set_macro("citype", "normal");
        r.set_macro("isloco", "0");
        r.set_scalar("level", StataScalar::from_f64(self.level));
        if cmd != "margins" {
            r.set_macro("cmd2", "margins");
            r.set_macro("properties", if opts.nose { "b" } else { "b V" });
            // Contrasts count the terms of each equation.
            let columns = tables.table.col_stripes.iter();
            let terms = columns.map(|(eq, name)| (is_contrast.then_some(eq), term_name(name)));
            let k_terms = terms.collect::<BTreeSet<_>>().len();
            r.set_scalar("k_terms", StataScalar::from_f64(k_terms as f64));
            r.set_scalar("small", StataScalar::from_f64(0.0));
        }
        let e = session.e_returns();
        if e.get_macro("prefix") == Some("svy") && !opts.nose {
            r.set_macro("prefix", "svy");
            for name in ["N_strata", "N_psu", "N_pop"] {
                if let Some(value) = e.get_scalar(name) {
                    r.set_scalar(name, value.clone());
                }
            }
        }

        // The row is `y1` once `dydx()` covers a factor with several levels.
        let is_y1 = cmd == "margins" && !opts.continuous && self.has_factor_derivative;
        let (b_row, b_columns) = match is_y1 {
            true => ("y1", &tables.table.col_stripes[..]),
            false => ("r1", stripes),
        };
        let b = matrix(row(b_row), b_columns.to_vec(), est.to_vec());
        r.set_matrix("b", b);
        if opts.nose {
            r.matrices.remove("Jacobian");
        } else {
            let mut of_v = matrix(stripes.to_vec(), stripes.to_vec(), Vec::new());
            of_v.values = v.iter().copied().map(MatrixCell::Finite).collect();
            r.set_matrix("V", of_v);
        }
        r.set_matrix("table", tables.table.clone());
        let columns = match cmd {
            "margins" => stripes.to_vec(),
            _ => numbered(stripes.len()),
        };
        let errors = nonestimable.iter();
        let errors = errors.map(|&bad| if bad { ESTIMABILITY_ERROR } else { 0.0 });
        r.set_matrix("error", matrix(row("r1"), columns, errors.collect()));
        if let Some(pairs) = &tables.pairs {
            r.set_scalar("balanced", StataScalar::from_f64(f64::from(is_balanced)));
            r.set_matrix("b_vs", pairs.b_vs.clone());
            if !opts.nose {
                r.set_matrix("V_vs", pairs.v_vs.clone());
            }
            r.set_matrix("table_vs", pairs.table_vs.clone());
            r.set_matrix("L", pairs.l_mat.clone());
            r.set_matrix("error_vs", pairs.error_vs.clone());
        }
        if let Some((groups, l_matrix)) = self.contrasts {
            let tests =
                build_contrast_wald_matrices(est, v, nonestimable, &groups, use_t, df_r, opts.nose);
            for (name, cells) in tests {
                let mut tests = matrix(row("r1"), numbered(groups.len()), Vec::new());
                tests.values = cells;
                r.set_matrix(name, tests);
            }
            r.set_matrix("L", l_matrix);
            // The equation of a test, the first of its contrasts there, and its kind.
            let mut info = vec![0.0; 3 * groups.len()];
            for (i, test) in groups.iter().enumerate() {
                let Some(&first) = test.col_indices.first() else {
                    continue;
                };
                if test.kind != TestKind::Overall {
                    let in_equation = |j: &usize| stripes[*j].0 == stripes[first].0;
                    let start = (0..first).find(in_equation).unwrap_or(first);
                    let equations: BTreeSet<_> = stripes[..=start].iter().map(|s| &s.0).collect();
                    info[i] = equations.len() as f64;
                    info[groups.len() + i] = (first - start + 1) as f64;
                    info[2 * groups.len() + i] = f64::from(test.kind as u8);
                }
            }
            r.set_matrix("test_info", matrix(rows(3), numbered(groups.len()), info));
            if r.get_matrix("F").is_some() {
                let group = matrix(rows(1), numbered(groups.len()), vec![0.0; groups.len()]);
                r.set_matrix("group", group);
            }
            let is_overall = groups.iter().any(|test| test.kind == TestKind::Overall);
            if is_overall {
                r.set_macro("overall", "overall");
            }
            let has_operators = f64::from(u8::from(self.has_operators));
            r.set_scalar("has_full_coding", StataScalar::from_f64(has_operators));
        }
        tables.store_groups(&mut r);
        // Not with `expression()`, nor after models whose predictions take more than one equation.
        let has_rule = !matches!(
            r.get_macro("est_cmd"),
            Some("xtlogit" | "xtprobit" | "ivprobit" | "ivtobit" | "meglm" | "etregress" | "gmm")
        );
        if has_rule && !opts.is_expression {
            r.set_matrix("chainrule", chain_rule(&model.stripes));
        }
        if cmd == "margins" {
            r.set_macro("predict", "_no_predict");
        }
        let mut specs = opts.predict_specs.iter();
        let all_outcomes = specs.len() == 0 || specs.any(MarginsPredictSpec::is_truly_empty);
        let dimensions = margins_dimensions(&r, all_outcomes);
        r.macros.extend(dimensions);
        let labels = margins_labels(&r);
        r.macros.extend(labels);

        let mut posted = opts.post.then(|| r.clone());
        if opts.adjusts_for_survey(session) {
            let tests = survey_tests(&r);
            r.matrices.extend(tests);
        }
        *session.r_returns_mut() = r;
        for warning in warnings {
            session.write_output_line(warning);
        }
        write_margins_output(session, opts, tables, self.level, false);
        if let Some(posted) = &mut posted {
            let is_of_table = |name: &str| {
                let starts = [
                    "citype",
                    "isloco",
                    "label",
                    "groups",
                    "mcmethod",
                    "mctitle",
                    "mcadjustall",
                ];
                starts.iter().any(|start| name.starts_with(start))
            };
            posted.macros.retain(|name, _| !is_of_table(name));
            posted.scalars.remove("level");
            // Contrasts and comparisons of derivatives keep it.
            if cmd == "margins" || posted.get_macro("derivatives").is_none() {
                posted.scalars.remove("k_eform");
            }
            for name in ["b", "V", "table", "table_vs", "k_groups"] {
                posted.matrices.remove(name);
            }
            posted.set_macro("predict", "_no_predict");
            let result = EstimationResult {
                cmd: cmd.to_string(),
                depvar: posted
                    .get_macro("est_depvar")
                    .unwrap_or_default()
                    .to_string(),
                title: posted.get_macro("title").unwrap_or_default().to_string(),
                stripes: tables.table.col_stripes.clone(),
                b: est.to_vec(),
                v: v.to_vec(),
                scalars: std::mem::take(&mut posted.scalars).into(),
                macros: std::mem::take(&mut posted.macros),
                extra_matrices: std::mem::take(&mut posted.matrices),
                // Black-box Stata 19.5: contrasts and comparisons leave `e(sample)` all 0 (`count if
                // e(sample) == 0`, so `eststo` does not materialize an `_est_<name>` variable).
                esample: match cmd {
                    "margins" => posted_sample,
                    _ => vec![false; session.dataset().n_obs()],
                },
                design: FittedDesignSpec {
                    equation: String::new(),
                    columns: Vec::new(),
                    // For replays: a term without levels in the sample.
                    factor_levels: (tables.empty.iter())
                        .map(|cell| (cell.clone(), Vec::new()))
                        .collect(),
                    include_constant: false,
                    aliases: None,
                    alias_snapshot: None,
                },
                absorbed_fe: Vec::new(),
                absorbed_constant_shift: 0.0,
                prediction_link: PredictionLink::Linear,
                use_t_dist: use_t,
                areg_sample_signature: None,
                ml_model: None,
                anova_state: None,
            };
            store_posted_margins(session, &result, self.level, opts.nose)?;
        }
        session.set_displayed_etable(Some(crate::session::DisplayedEtable::Margins {
            level: self.level,
            shown: session.output_enabled(),
            pwcompare: cmd == "pwcompare",
        }));
        Ok(())
    }
}

/// `r(chainrule)`: the first and the last coefficient of each equation of the model, and its constant
/// or else the first one that is not of a factor, or 0. Black-box StataNow/SE 19.5.
fn chain_rule(stripes: &[(String, String)]) -> StataMatrix {
    let is_plain = |(_, name): &(String, String)| {
        let mut parts = name.split('#');
        !parts.any(|part| part.starts_with(|c: char| c.is_ascii_digit()))
    };
    let (mut rules, mut rows, mut start) = (Vec::new(), Vec::new(), 0);
    // Each parameter `/name` is an equation.
    for equation in stripes.chunk_by(|a, b| a.0 == b.0 && a.0 != "/") {
        let constant = equation
            .iter()
            .position(|(_, name)| name.trim_start_matches("o.") == "_cons");
        let plain = constant.or_else(|| equation.iter().position(is_plain));
        let plain = plain.map_or(0, |plain| start + plain + 1);
        rules.extend([start + 1, start + equation.len(), plain].map(|j| j as f64));
        start += equation.len();
        rows.push((String::new(), format!("r{}", rows.len() + 1)));
    }
    let columns = (1..=3).map(|j| (String::new(), format!("c{j}")));
    matrix(rows, columns.collect(), rules)
}

/// `F` and `p` of the tests in `results`, adjusted for the survey design. Black-box Stata 19.5.
fn survey_tests(results: &crate::session::ReturnStore) -> BTreeMap<String, StataMatrix> {
    let get = |name: &str| results.get_matrix(name).cloned();
    let (Some(mut f), Some(mut p), Some(df), Some(df2)) =
        (get("F"), get("p"), get("df"), get("df2"))
    else {
        return BTreeMap::new();
    };
    for (i, f) in f.values.iter_mut().enumerate() {
        let (MatrixCell::Finite(value), MatrixCell::Finite(df), MatrixCell::Finite(df2)) =
            (*f, df.values[i], df2.values[i])
        else {
            continue;
        };
        let left = df2 - df + 1.0;
        let value = value * (left / df2);
        let tail = crate::estimation::ml_common::f_tail(df, left, value);
        *f = MatrixCell::Finite(value);
        p.values[i] = finite_or_missing(tail);
    }
    BTreeMap::from([("F".to_string(), f), ("p".to_string(), p)])
}

fn finite_or_missing(value: f64) -> MatrixCell {
    if value.is_finite() {
        MatrixCell::Finite(value)
    } else {
        MatrixCell::Missing(StataMissing::Dot)
    }
}

/// The tests of contrasts: `F` and `df2`, or `chi2`; `df` and `p`. Not adjusted for a survey.
fn build_contrast_wald_matrices(
    est: &[f64],
    v: &[f64],
    nonestimable: &[bool],
    wald_groups: &[WaldGroup],
    use_t: bool,
    df_r: Option<f64>,
    nose: bool,
) -> Vec<(&'static str, Vec<MatrixCell>)> {
    use crate::estimation::ml_common::{chi2_tail, f_tail, wald_invsym};
    let df_r = df_r.filter(|_| use_t);
    let [mut statistics, mut dfs, mut ps] = [(); 3].map(|()| Vec::new());
    for WaldGroup { col_indices, .. } in wald_groups {
        let is_estimable = !col_indices.iter().any(|&idx| nonestimable[idx]);
        let is_tested = !nose && is_estimable && !col_indices.is_empty();
        let (chi2, rank) = match is_tested {
            true => wald_invsym(est, v, est.len(), col_indices),
            false => (f64::NAN, 0),
        };
        let df = if chi2.is_finite() { rank as f64 } else { 0.0 };
        dfs.push(MatrixCell::Finite(df));
        let (statistic, p) = match df_r {
            _ if df == 0.0 && is_tested && rank == 0 && df_r.is_none() => (0.0, f64::NAN),
            _ if df == 0.0 => (f64::NAN, f64::NAN),
            Some(df_r) => (chi2 / df, f_tail(df, df_r, chi2 / df)),
            None => (chi2, chi2_tail(df, chi2)),
        };
        statistics.push(finite_or_missing(statistic));
        ps.push(finite_or_missing(p));
    }
    let mut out = vec![("df", dfs), ("p", ps)];
    match df_r {
        Some(df_r) => {
            out.push(("df2", vec![MatrixCell::Finite(df_r); wald_groups.len()]));
            out.push(("F", statistics));
        }
        None => out.push(("chi2", statistics)),
    }
    out
}

/// The base that `fvset base` gives a factor (`Some(None)`: `none`). A base within the regression,
/// `ib5.g`, does not matter for contrasts of margins (black-box Stata 19.5).
fn fvset_base(dataset: &crate::dataset::StataDataset, var: &str) -> Option<Option<MlInlineBase>> {
    let raw = dataset.characteristic(var, "_fv_base").or_else(|| {
        crate::dataset::ts_ops::parse_ts_varname(var)
            .and_then(|r| dataset.characteristic(&r.var, "_fv_base"))
    })?;
    match raw {
        "first" => Some(Some(MlInlineBase::First)),
        "last" => Some(Some(MlInlineBase::Last)),
        "freq" | "frequ" | "freque" | "frequent" => Some(Some(MlInlineBase::Freq)),
        "none" => Some(None),
        // `char g[_fv_base] -1` refuses contrasts, too.
        level => {
            let level: i64 = level.parse().ok()?;
            Some((level >= 0).then_some(MlInlineBase::Val(level)))
        }
    }
}

/// Unified contrast transformation for `margins r.` / `rb#.` / `over(r.)` AND `margins, contrast`
/// / `contrast(subopts)` across single-equation, ordered, and multinomial estimators.
///
/// Returns `Ok(None)` when no dimension is actually contrasted (e.g. `margins, contrast` with no
/// marginlist/atcontrast/predictcontrast, or `margins g#h, contrast(marginswithin)`), matching
/// black-box Stata 19.5's fallback to plain `margins`.
#[allow(clippy::too_many_arguments)]
fn apply_margins_contrasts(
    session: &StataSession,
    items: &[ContrastItemMeta],
    orig_stripes: &[(String, String)],
    est_old: &[f64],
    jac_old: &[Vec<f64>],
    nonest_old: &[bool],
    v_uncond_old: Option<&[f64]>,
    over_groups: &[Vec<(String, i64)>],
    n_pred: usize,
    n_at: usize,
    explicit_var_contrasts: &[(String, ContrastOp)],
    ml_factors: &[MlFactor],
    level_counts: &dyn Fn(&str) -> BTreeMap<i64, f64>,
    contrast_opts: Option<&MarginsContrastOpts>,
) -> Result<Option<ContrastApplied>, SessionError> {
    if explicit_var_contrasts.is_empty() && contrast_opts.is_none() {
        return Ok(None);
    }
    let m_old = items.len();
    if m_old == 0 {
        return Ok(None);
    }
    let max_vars = session.set_options().get("maxvar");
    let max_vars: usize = max_vars.and_then(|v| v.parse().ok()).unwrap_or(5000);
    let c_opts = contrast_opts.cloned().unwrap_or_default();
    let over_var_names: Vec<String> = over_groups
        .first()
        .map(|g| g.iter().map(|(v, _)| v.clone()).collect())
        .unwrap_or_default();
    let over_has_explicit = over_var_names
        .iter()
        .any(|ov| explicit_var_contrasts.iter().any(|(v, _)| v == ov));
    let ml_has_explicit = explicit_var_contrasts
        .iter()
        .any(|(v, _)| !over_var_names.contains(v));
    let implicit_ml_contrast =
        !c_opts.marginswithin && (contrast_opts.is_some() || ml_has_explicit || over_has_explicit);

    // Partition pre-contrast items into contiguous `(eq, term_idx)` blocks.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < m_old {
        let eq = &items[start].eq;
        let tid = items[start].term_idx;
        let mut end = start + 1;
        while end < m_old && items[end].eq == *eq && items[end].term_idx == tid {
            end += 1;
        }
        blocks.push((start, end));
        start = end;
    }

    let mut new_items: Vec<ContrastItemMeta> = Vec::new();
    let mut new_stripes: Vec<(String, String)> = Vec::new();
    let mut new_est: Vec<f64> = Vec::new();
    let mut new_jac: Vec<Vec<f64>> = Vec::new();
    let mut new_nonest: Vec<bool> = Vec::new();
    let mut l_rows: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut contrast_bases: ContrastBases = HashMap::new();
    let mut wald_groups: Vec<WaldGroup> = Vec::new();
    let mut any_contrasted = false;
    let mut operators = false;
    let mut n_contrasted_blocks = 0usize;

    let distinct_axis_levels =
        |b_start: usize, b_end: usize, axis: &ContrastAxisKind| -> Vec<i64> {
            let mut lvls = Vec::new();
            for it in &items[b_start..b_end] {
                if let Some(v) = axis.value_of(it, over_groups)
                    && !lvls.contains(&v)
                {
                    lvls.push(v);
                }
            }
            lvls.sort_unstable();
            lvls
        };

    // The levels of a factor in the order in which the terms so far, or all, show them.
    let shown_levels = |b_start: usize, b_end: usize, axis: &ContrastAxisKind| -> Vec<i64> {
        let factor = match axis {
            ContrastAxisKind::Margin(var) => ml_factors.iter().find(|f| f.name == *var),
            _ => None,
        };
        let Some(factor) = factor else {
            return distinct_axis_levels(b_start, b_end, axis);
        };
        let end = if factor.takes_all { m_old } else { b_end };
        let mut seen = HashSet::new();
        let levels = items[..end]
            .iter()
            .filter_map(|it| axis.value_of(it, over_groups));
        levels.filter(|level| seen.insert(*level)).collect()
    };
    // Black-box Stata 19.5: where the levels stand in the marginlist's order and not by size, the
    // stripes and weights still go by position, so that a level stands for another one.
    let by_position = |lvls: &[i64]| -> BTreeMap<i64, i64> {
        let mut sorted = lvls.to_vec();
        sorted.sort_unstable();
        lvls.iter().copied().zip(sorted).collect()
    };
    let selected_levels = |axis: &ContrastAxisKind| -> &[i64] {
        let (ContrastAxisKind::Margin(var) | ContrastAxisKind::Over(var)) = axis else {
            return &[];
        };
        let factor = ml_factors.iter().find(|f| f.name == *var);
        factor.map_or(&[], |f| &f.selected)
    };

    // The base that the marginlist, `over()`, or the operator of another dimension asks for.
    let asked_base = |axis: &ContrastAxisKind,
                      of_op: Option<MlInlineBase>,
                      lvls: &[i64],
                      counts: &BTreeMap<i64, f64>|
     -> Result<Option<i64>, SessionError> {
        let dname = axis.dim_name();
        let base = match axis {
            ContrastAxisKind::Margin(_) | ContrastAxisKind::Over(_) => {
                let factor = ml_factors.iter().find(|f| f.name == dname);
                factor.and_then(|f| f.base.flatten())
            }
            _ => of_op,
        };
        // `1.g rb(#2).g` has nothing to compare before it lacks its base.
        let is_place = matches!(base, Some(MlInlineBase::Nth(_)));
        let base = base.filter(|_| !is_place || lvls.len() > 1);
        let selected = selected_levels(axis);
        let asked = base.map(|base| base.among(lvls, counts)).transpose();
        let asked = asked.map_err(|missing| {
            let message = format!("factor {dname} has no level {missing}");
            let is_selected = !is_place && selected.contains(&missing);
            SessionError::runtime(if is_selected { 111 } else { 175 }, message)
        })?;
        // `gw.g 99.g`
        if let Some(level) = selected.iter().find(|level| !lvls.contains(level)) {
            let message = format!("factor {dname} has no level {level}");
            return Err(SessionError::runtime(111, message));
        }
        Ok(asked)
    };

    for &(b_start, b_end) in &blocks {
        let first = &items[b_start];
        let eq = first.eq.clone();
        let ml_vars: Vec<String> = first.fix_levels.iter().map(|(v, _)| v.clone()).collect();

        // Decide which axes are contrasted vs held as within (`@`) for this block.
        // Order: _predict, _at, over vars, marginlist vars; held marginlist vars come first.
        let ml_has_contrast = !ml_vars.is_empty() && implicit_ml_contrast;
        let mut contrasted_axes: Vec<(ContrastAxisKind, ContrastOp, bool)> = Vec::new(); // (axis, op, is_explicit_op)
        let mut within_axes: Vec<ContrastAxisKind> = Vec::new();

        // 1. `_predict`
        if n_pred > 1 {
            let axis = ContrastAxisKind::Predict;
            let lvls = distinct_axis_levels(b_start, b_end, &axis);
            if lvls.len() >= 2 {
                if let Some(op) = c_opts.predictcontrast {
                    contrasted_axes.push((axis, op, true));
                } else if c_opts.predictjoint {
                    contrasted_axes.push((axis, ContrastOp::REF, false));
                } else {
                    within_axes.push(axis);
                }
            }
        }
        // 2. `_at`
        if n_at > 1 {
            let axis = ContrastAxisKind::At;
            let lvls = distinct_axis_levels(b_start, b_end, &axis);
            if lvls.len() >= 2 {
                if let Some(op) = c_opts.atcontrast {
                    contrasted_axes.push((axis, op, true));
                } else if c_opts.atjoint {
                    contrasted_axes.push((axis, ContrastOp::REF, false));
                } else {
                    within_axes.push(axis);
                }
            }
        }
        // 3. `over()` vars
        if over_groups.len() > 1 {
            for ov in &over_var_names {
                let axis = ContrastAxisKind::Over(ov.clone());
                if let Some((_, op)) = explicit_var_contrasts.iter().find(|(v, _)| v == ov) {
                    contrasted_axes.push((axis, *op, true));
                } else if over_has_explicit || c_opts.overjoint {
                    contrasted_axes.push((axis, ContrastOp::REF, false));
                } else {
                    within_axes.push(axis);
                }
            }
        }
        // 4. Marginlist vars
        let mut held_margins = 0;
        // What joins each of `within_axes` to the one before.
        let mut marks: Vec<char> = Vec::new();
        for mv in &ml_vars {
            let axis = ContrastAxisKind::Margin(mv.clone());
            let factor = ml_factors.iter().find(|f| f.name == *mv);
            let mut held = factor.iter().flat_map(|f| &f.held_in);
            if let Some((_, mark)) = held.find(|(term, _)| *term == first.term_idx) {
                if !ml_has_contrast || n_pred.max(n_at).max(over_groups.len()) > 1 {
                    let message = "margins, contrasts within levels beside other dimensions";
                    return Err(SessionError::not_implemented(message));
                }
                within_axes.push(axis);
                held_margins += 1;
                marks.push(*mark);
            } else if ml_has_contrast {
                let explicit_entry = explicit_var_contrasts.iter().find(|(v, _)| v == mv);
                if let Some((_, op)) = explicit_entry {
                    contrasted_axes.push((axis, *op, true));
                } else {
                    contrasted_axes.push((axis, ContrastOp::REF, false));
                }
            } else {
                within_axes.insert(held_margins, axis);
                held_margins += 1;
            }
        }

        if contrasted_axes.is_empty() {
            continue;
        }
        // Black-box Stata 19.5: the full grid, with its empty cells, has to fit in `c(maxvar)`.
        let axes = contrasted_axes.iter().map(|(axis, ..)| axis);
        let grid_size = axes.chain(&within_axes).fold(1_usize, |size, axis| {
            size.saturating_mul(distinct_axis_levels(b_start, b_end, axis).len())
        });
        if grid_size > max_vars {
            return Err(SessionError::runtime(907, "maxvar too small"));
        }
        // Black-box Stata 19.5: `contrast(marginswithin)` still looks up the bases and levels of the
        // marginlist (`1.g ib3.g, over(r.a)`), and only then refuses its operators.
        for axis in &within_axes[..held_margins] {
            let lvls = shown_levels(b_start, b_end, axis);
            asked_base(axis, None, &lvls, &level_counts(axis.dim_name()))?;
        }
        any_contrasted = true;
        operators |= contrasted_axes.iter().all(|(_, _, explicit)| *explicit);
        n_contrasted_blocks += 1;

        // Build 1D contrast steps for each contrasted axis. Black-box Stata 19.5: a factor compares
        // the levels that some term selects (`r.g#h 3.g`), or all, with its base, by default the
        // first level of the marginlist. Levels and base may come from another term (`r.g 3.g#h`),
        // but without selected levels only from an earlier one (`rb99.g g#h`, not `g#h rb99.g`),
        // and cells without a margin drop out. The levels keep the order in which the marginlist
        // first shows them: `ar.g g#h i(2 4).g` compares 4 with 2.
        let mut axis_steps: Vec<(ContrastAxisKind, Vec<ContrastStep>)> = Vec::new();
        for (axis, op, is_explicit) in &contrasted_axes {
            let dname = axis.dim_name();
            let factor = match axis {
                ContrastAxisKind::Margin(var) => ml_factors.iter().find(|f| f.name == *var),
                _ => None,
            };
            let selected = selected_levels(axis);
            let lvls = shown_levels(b_start, b_end, axis);
            let first_level = lvls[0];
            let counts = match axis {
                ContrastAxisKind::Margin(var) | ContrastAxisKind::Over(var) => level_counts(var),
                _ => BTreeMap::new(),
            };
            // Black-box Stata 19.5: `gw` equals `g` here, and the stripes follow only when there is
            // one margin for each level. Else rounding decides between `g1._at` and `gw1._at`.
            if counts.is_empty() && op.is_weighted() && m_old > lvls.len() {
                return Err(SessionError::not_implemented(
                    "margins, contrast operators gw, hw, and jw of several _at or _predict margins",
                ));
            }
            let asked = asked_base(axis, op.base, &lvls, &counts)?;
            let is_compared = |level: i64| selected.is_empty() || selected.contains(&level);
            if op.is_polynomial() {
                // A level without weight leaves too few points for the highest degree. Black-box
                // Stata 19.5: from 14 levels on, rounding decides about its polynomials.
                let is_empty = |level| counts.get(level).is_none_or(|count| *count <= 0.0);
                let has_empty = op.is_weighted() && !counts.is_empty() && lvls.iter().any(is_empty);
                if !selected.is_empty() || !lvls.is_sorted() || has_empty || lvls.len() > 13 {
                    return Err(SessionError::not_implemented(
                        "margins, polynomial contrasts of some levels or of more than 13",
                    ));
                }
                // Black-box Stata 19.5: an interaction takes no single degrees.
                let highest = 64 - op.degrees.leading_zeros() as usize;
                let is_joined = matches!(axis, ContrastAxisKind::Margin(_)) && ml_vars.len() > 1;
                if highest > lvls.len() + 1 || (is_joined && highest > 0) {
                    let message = format!("{dname}: no polynomial of this degree");
                    return Err(SessionError::runtime(175, message));
                }
                if highest > lvls.len() {
                    let message = format!("{dname} has too few levels for the polynomial");
                    return Err(SessionError::runtime(322, message));
                }
            }
            let mut steps = if op.kind == ContrastKind::Ref {
                // Black-box Stata 19.5: beside empty `over()` cells, the level of the first group
                // gives its name to the default base. The other names follow in order, and the
                // numbers stay those of the sorted levels.
                let first = match (axis, asked) {
                    (ContrastAxisKind::Over(var), None) => over_groups[0]
                        .iter()
                        .find_map(|(v, level)| (v == var).then_some(*level)),
                    _ => None,
                };
                let base_level = asked.unwrap_or(first_level);
                let base = first.unwrap_or(base_level);
                let except = |out: i64| lvls.iter().copied().filter(move |&l| l != out);
                let mut targets: Vec<(i64, i64)> = except(base).zip(except(base_level)).collect();
                targets.retain(|(level, _)| is_compared(*level));
                let multi = targets.len() > 1;
                // The `bn` of the stripes: the lowest level beside a given base, else the first.
                let mut levels = targets.iter().map(|(level, _)| *level);
                let marked = if asked.is_some() {
                    levels.min()
                } else {
                    levels.next()
                };
                let step = |(lvl, level): (i64, i64)| {
                    let (mark, versus) = if *is_explicit {
                        (format!("r{lvl}vs{base}"), Versus::Level(base))
                    } else if multi && Some(lvl) == marked {
                        (format!("{lvl}bn"), Versus::Base)
                    } else {
                        (format!("{lvl}"), Versus::Base)
                    };
                    ContrastStep {
                        stripe: format_factor_stripe_part(&mark, dname),
                        level: lvl,
                        versus,
                        weights: vec![(level, 1.0), (base_level, -1.0)],
                    }
                };
                targets.into_iter().map(step).collect()
            } else {
                contrast_steps(*op, dname, &lvls, &counts)
            };
            steps.retain(|step| is_compared(step.level));
            if steps.is_empty() {
                let message = format!("factor {dname} has only 1 level; cannot form contrast");
                return Err(SessionError::runtime(322, message));
            }
            // Black-box Stata 19.5: the factor's own term may lack levels (`3.g gw.g#h`). Unless
            // there are several margins for each level, Stata then weighs those levels by stray
            // numbers, and the base of `rb(freq).` depends on them.
            let mut own = Vec::new();
            if n_pred.max(n_at).max(over_groups.len()) <= 1 && factor.is_some() {
                let alone = items.iter().filter(|it| it.fix_levels.len() == 1);
                own.extend(alone.filter_map(|it| axis.value_of(it, over_groups)));
            }
            let is_stray = |level: &i64| {
                !own.is_empty()
                    && !own.contains(level)
                    && counts.get(level).is_some_and(|n| *n > 0.0)
            };
            let has_stray = if op.kind == ContrastKind::Ref {
                let by_freq = factor.is_some_and(|f| f.base == Some(Some(MlInlineBase::Freq)));
                by_freq && lvls.iter().any(is_stray)
            } else {
                let is_other = |step: &ContrastStep, level: i64| {
                    level != step.level || matches!(step.versus, Versus::Mean)
                };
                let weighs = |step: &ContrastStep| {
                    let mut levels = step.weights.iter().map(|(level, _)| level);
                    levels.any(|level| is_other(step, *level) && is_stray(level))
                };
                op.is_weighted() && steps.iter().any(weighs)
            };
            if has_stray {
                return Err(SessionError::not_implemented(format!(
                    "margins, contrasts of {dname} by frequency beside selected levels"
                )));
            }
            // Levels outside `subpop()` weigh nothing.
            if steps
                .iter()
                .any(|step| step.weights.iter().any(|(_, w)| w.is_nan()))
            {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
            // Black-box Stata 19.5: pairs such as `ar1vs3` are an error.
            let is_backward = |step: &ContrastStep| match step.versus {
                Versus::Level(other) | Versus::Remaining(other) => match op.kind {
                    ContrastKind::Ar | ContrastKind::Reverse(_) => other > step.level,
                    ContrastKind::Adj | ContrastKind::Helmert(_) => other < step.level,
                    _ => false,
                },
                _ => false,
            };
            if steps.iter().any(is_backward) {
                let message = format!("the marginlist shows the levels of {dname} out of order");
                return Err(SessionError::runtime(3598, message));
            }
            // Black-box Stata 19.5: beside other dimensions, the stripes are in the order of the
            // levels, and the weights apply to the sorted levels by position. So `r.g 2.g 1.g#h`
            // has `r1vs2.g` right and `r1vs2.g#1.h` with the opposite sign.
            if !lvls.is_sorted() && contrasted_axes.len() + within_axes.len() > 1 {
                let places = by_position(&lvls);
                let by_place = |(level, w): &(i64, f64)| (places[level], *w);
                let weights: Vec<Vec<(i64, f64)>> = steps
                    .iter()
                    .map(|step| step.weights.iter().map(by_place).collect())
                    .collect();
                steps.sort_by_key(|step| step.level);
                for (step, weights) in steps.iter_mut().zip(weights) {
                    step.weights = weights;
                }
            }
            contrast_bases
                .entry(dname.to_string())
                .or_default()
                .extend(steps.iter().map(|step| (step.level, step.versus)));
            axis_steps.push((axis.clone(), steps));
        }

        // Collect all distinct within-axis tuples appearing in this block, sorted lexicographically.
        let mut within_tuples_set: BTreeSet<Vec<i64>> = BTreeSet::new();
        for it in &items[b_start..b_end] {
            let tup: Vec<i64> = within_axes
                .iter()
                .map(|ax| ax.value_of(it, over_groups).unwrap_or(0))
                .collect();
            within_tuples_set.insert(tup);
        }
        // Black-box Stata 19.5: `r.g, over(1.a)` contrasts only where `a` is 1, and likewise the
        // selected levels of the marginlist hold for all of its terms with
        // `over(r.a) contrast(marginswithin)`. An empty cell of several variables has zero contrasts.
        let mut within_places = Vec::with_capacity(within_axes.len());
        for (wi, axis) in within_axes.iter().enumerate() {
            let known = shown_levels(b_start, b_end, axis);
            let selected = selected_levels(axis);
            if let Some(level) = selected.iter().find(|level| !known.contains(level)) {
                let message = format!("factor {} has no level {level}", axis.dim_name());
                return Err(SessionError::runtime(111, message));
            }
            let mut lvls = known.clone();
            lvls.retain(|level| selected.is_empty() || selected.contains(level));
            let places = by_position(&known);
            let places: Vec<i64> = lvls.iter().map(|level| places[level]).collect();
            lvls.sort_unstable();
            within_places.push(lvls.iter().copied().zip(places).collect::<BTreeMap<_, _>>());
            let with_level = |tup: &Vec<i64>, lvl: i64| {
                let mut tup = tup.clone();
                tup[wi] = lvl;
                tup
            };
            within_tuples_set = within_tuples_set
                .iter()
                .flat_map(|tup| lvls.iter().map(move |&lvl| with_level(tup, lvl)))
                .collect();
        }
        let within_tuples: Vec<Vec<i64>> = if within_axes.is_empty() {
            vec![Vec::new()]
        } else {
            within_tuples_set.into_iter().collect()
        };
        let within_distinct: Vec<BTreeSet<i64>> = (0..within_axes.len())
            .map(|wi| within_tuples.iter().map(|t| t[wi]).collect())
            .collect();
        let format_within_tuple = |tup: &[i64]| -> String {
            let mut text = String::new();
            for (wi, (ax, &val)) in within_axes.iter().zip(tup).enumerate() {
                let first_v = *within_distinct[wi].first().expect("non-empty");
                let multi = within_distinct[wi].len() > 1;
                let pref = if val == first_v && multi {
                    format!("{val}bn")
                } else {
                    format!("{val}")
                };
                if wi > 0 {
                    text.push(marks.get(wi).copied().unwrap_or('#'));
                }
                text += &format_factor_stripe_part(&pref, ax.dim_name());
            }
            text
        };

        // Expand Cartesian product of contrasted axis steps (OUTER), then within tuples (INNER).
        let mut step_combos: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
        for (ai, (_, steps)) in axis_steps.iter().enumerate() {
            let mut next = Vec::with_capacity(step_combos.len() * steps.len());
            for pref in &step_combos {
                for si in 0..steps.len() {
                    let mut row = pref.clone();
                    row.push((ai, si));
                    next.push(row);
                }
            }
            step_combos = next;
        }
        let added = step_combos.len().saturating_mul(within_tuples.len());
        check_column_count(new_items.len().saturating_add(added))?;

        let block_out_start = new_items.len();
        // Partition columns by `(explicit_axis_step_indices, within_idx)` in encounter order:
        // - Implicit `margins g, contrast`: no explicit axes -> 1 group per `within_idx` (+ Joint).
        // - Explicit `r.g` / `atcontrast(r)` alone: 1 group per `(explicit_steps, within_idx)` (+ Joint).
        // - Crossed `margins g, contrast(predictcontrast(r))` / `at(x=(0 1 2)) contrast(atcontrast(r))`:
        //   1 group per explicit contrast step `(r2vs1#g, r3vs1#g)` (+ Joint when >= 2 groups).
        let mut group_order: Vec<(Vec<usize>, usize)> = Vec::new();
        let mut group_cols: Vec<Vec<usize>> = Vec::new();

        for sc in &step_combos {
            let explicit_key: Vec<usize> = sc
                .iter()
                .filter_map(|&(ai, si)| contrasted_axes[ai].2.then_some(si))
                .collect();
            let contrast_tags: Vec<&str> = sc
                .iter()
                .map(|&(ai, si)| axis_steps[ai].1[si].stripe.as_str())
                .collect();
            let contrast_part = contrast_tags.join("#");

            // Kronecker product of 1D weights -> list of `(axis_val_tuple, weight)`.
            let mut kron: Vec<(Vec<i64>, f64)> = vec![(Vec::new(), 1.0)];
            for &(ai, si) in sc {
                let wlist = &axis_steps[ai].1[si].weights;
                let mut next = Vec::with_capacity(kron.len() * wlist.len());
                for (vals, w_acc) in &kron {
                    for &(lvl, w_cur) in wlist {
                        let mut nv = vals.clone();
                        nv.push(lvl);
                        next.push((nv, w_acc * w_cur));
                    }
                }
                kron = next;
            }
            let target_axis_vals: Vec<i64> = sc
                .iter()
                .map(|&(ai, si)| axis_steps[ai].1[si].level)
                .collect();

            for (wi, wtup) in within_tuples.iter().enumerate() {
                let col_name = if within_axes.is_empty() {
                    contrast_part.clone()
                } else {
                    format!("{contrast_part}@{}", format_within_tuple(wtup))
                };

                // Look up matching pre-contrast item for every Kronecker term.
                // Black-box StataNow/SE 19.5: `r(L)` projects Kronecker weights onto the
                // pre-contrast columns actually present in `items[b_start..b_end]` (absent
                // cells in partial-grid interactions such as `rb0.g#rb0.h 1.g#1.h`,
                // `ib2.g#ib1.h 1.g#0.h, contrast`, or unobserved `over(r.g r.h)` combinations
                // simply omit that column from `r(L)` without forcing non-estimability).
                let mut row_weights: Vec<(usize, f64)> = Vec::with_capacity(kron.len());
                let mut any_ne = false;
                for (c_vals, weight) in &kron {
                    let found = (b_start..b_end).find(|&idx| {
                        let it = &items[idx];
                        let c_ok = axis_steps
                            .iter()
                            .zip(c_vals)
                            .all(|((ax, _), &v)| ax.value_of(it, over_groups) == Some(v));
                        let mut within = within_axes.iter().zip(&within_places).zip(wtup);
                        let w_ok = within.all(|((ax, places), v)| {
                            ax.value_of(it, over_groups) == places.get(v).copied()
                        });
                        c_ok && w_ok
                    });
                    if let Some(idx) = found {
                        any_ne |= nonest_old[idx] && *weight != 0.0;
                        row_weights.push((idx, *weight));
                    }
                }
                let is_ne = any_ne;
                let p_cols = jac_old.first().map_or(0, Vec::len);
                let (e_val, j_val) = if is_ne {
                    (0.0, vec![0.0; p_cols])
                } else {
                    let mut e_acc = 0.0;
                    let mut j_acc = vec![0.0; p_cols];
                    for &(idx, w) in &row_weights {
                        e_acc += w * est_old[idx];
                        for (ja, &jo) in j_acc.iter_mut().zip(&jac_old[idx]) {
                            *ja += w * jo;
                        }
                    }
                    (e_acc, j_acc)
                };

                // Target item metadata (for `saving()` metadata lookup).
                let steps = axis_steps.iter().map(|(ax, _)| ax).zip(&target_axis_vals);
                let target: Vec<_> = steps.chain(within_axes.iter().zip(wtup)).collect();
                let mut found = items[b_start..b_end].iter().filter(|it| {
                    let mut target = target.iter();
                    target.all(|(ax, v)| ax.value_of(it, over_groups) == Some(**v))
                });
                let mut meta = found.next().cloned().unwrap_or_else(|| {
                    let mut it = items[b_start].clone();
                    let mut over = Vec::new();
                    for (axis, value) in &target {
                        match axis {
                            ContrastAxisKind::Predict => it.pred_idx = (**value - 1) as usize,
                            ContrastAxisKind::At => it.at_idx = (**value - 1) as usize,
                            ContrastAxisKind::Over(var) => over.push((var.clone(), **value)),
                            ContrastAxisKind::Margin(var) => {
                                let mut levels = it.fix_levels.iter_mut();
                                if let Some((_, level)) = levels.find(|(name, _)| name == var) {
                                    *level = **value;
                                }
                            }
                        }
                    }
                    let mut groups = over_groups.iter();
                    match groups.position(|group| over.iter().all(|cell| group.contains(cell))) {
                        Some(group) => it.over_idx = group,
                        None => it.empty_over = over,
                    }
                    it
                });
                meta.is_base &= meta
                    .deriv
                    .as_ref()
                    .is_some_and(|(_, level)| level.is_none());

                let out_idx = new_items.len();
                new_items.push(meta);
                new_stripes.push((eq.clone(), col_name));
                new_est.push(e_val);
                new_jac.push(j_val);
                new_nonest.push(is_ne);
                l_rows.push(if is_ne { Vec::new() } else { row_weights });
                let gkey = (explicit_key.clone(), wi);
                if let Some(pos) = group_order.iter().position(|k| k == &gkey) {
                    group_cols[pos].push(out_idx);
                } else {
                    group_order.push(gkey);
                    group_cols.push(vec![out_idx]);
                }
            }
        }
        let block_out_end = new_items.len();

        for grp in &group_cols {
            if !grp.is_empty() {
                wald_groups.push(WaldGroup {
                    col_indices: grp.clone(),
                    kind: match (group_cols.len(), within_axes.is_empty()) {
                        (1, _) => TestKind::Term,
                        (_, true) => TestKind::Single,
                        (_, false) => TestKind::Within,
                    },
                });
            }
        }
        if group_cols.len() >= 2 && block_out_end > block_out_start {
            wald_groups.push(WaldGroup {
                col_indices: (block_out_start..block_out_end).collect(),
                kind: match within_axes.is_empty() {
                    true => TestKind::Joint,
                    false => TestKind::JointWithin,
                },
            });
        }
    }

    if any_contrasted && c_opts.marginswithin && ml_has_explicit {
        let message = "contrast operators are not allowed with contrast(marginswithin)";
        return Err(SessionError::runtime(198, message));
    }
    if !any_contrasted {
        if c_opts.sort {
            return Err(SessionError::runtime(198, "option sort not allowed"));
        }
        return Ok(None);
    }

    let m_new = new_items.len();
    if c_opts.overall && n_contrasted_blocks >= 2 && m_new > 0 {
        wald_groups.push(WaldGroup {
            col_indices: (0..m_new).collect(),
            kind: TestKind::Overall,
        });
    }

    // Transform `v_uncond` via `V_new = L * V_old * L'`.
    let v_uncond = v_uncond_old.map(|v_old| {
        let mut v_new = vec![0.0_f64; m_new * m_new];
        for (r, wr) in l_rows.iter().enumerate() {
            for (c, wc) in l_rows.iter().enumerate() {
                let mut acc = 0.0_f64;
                for &(ir, ar) in wr {
                    for &(ic, ac) in wc {
                        acc += ar * ac * v_old[ir * m_old + ic];
                    }
                }
                v_new[r * m_new + c] = acc;
            }
        }
        // Black-box Stata 19.5: a contrast with a negative variance (`noesample` on fewer
        // observations than coefficients) is not estimable.
        for r in 0..m_new {
            let parts = l_rows[r]
                .iter()
                .map(|(i, a)| a * a * v_old[i * m_old + i].abs());
            if v_new[r * m_new + r] < -1e-12 * parts.sum::<f64>() {
                new_nonest[r] = true;
                new_est[r] = 0.0;
                new_jac[r].fill(0.0);
                for c in 0..m_new {
                    v_new[r * m_new + c] = 0.0;
                    v_new[c * m_new + r] = 0.0;
                }
            }
        }
        v_new
    });

    // Build `L` (`m_new x m_old`).
    let mut l_vals = vec![MatrixCell::Finite(0.0); m_new * m_old];
    for (r, wr) in l_rows.iter().enumerate().filter(|(r, _)| !new_nonest[*r]) {
        for &(c, w) in wr {
            l_vals[r * m_old + c] = MatrixCell::Finite(w);
        }
    }
    let l_matrix = StataMatrix {
        rows: m_new,
        cols: m_old,
        row_stripes: new_stripes.clone(),
        col_stripes: orig_stripes.to_vec(),
        values: l_vals,
        notes: Default::default(),
    };

    Ok(Some(ContrastApplied {
        items: new_items,
        stripes: new_stripes,
        est: new_est,
        jac: new_jac,
        nonestimable: new_nonest,
        v_uncond,
        l_matrix,
        contrast_bases,
        operators,
        wald_groups,
    }))
}

/// What the predictions are, and the options with which `expressions` ask for them.
/// Black-box StataNow/SE 19.5.
fn insert_prediction_macros(
    macros: &mut BTreeMap<String, String>,
    labels: &[String],
    expressions: &[String],
) {
    if let [label] = labels {
        macros.insert("predict_label".to_string(), label.clone());
    }
    for (i, label) in labels.iter().enumerate() {
        macros.insert(format!("predict{}_label", i + 1), label.clone());
        let options = expressions[i].strip_prefix("predict(");
        let options = options.and_then(|options| options.strip_suffix(')'));
        if let Some(options) = options.filter(|options| !options.is_empty()) {
            macros.insert(format!("predict{}_opts", i + 1), options.to_string());
        }
    }
}

/// `r(k_margins)`, `r(k_mlist)` (the marginlist terms and the `grand` margin), `r(k_predict)`, and
/// `r(is_xb1)`, `r(is_xb2)`, ...: which predictions are plain linear predictions. Black-box Stata
/// 19.5: `r(deriv#)` is 1 for the nonlinear predictions of the commands listed here. A linear one
/// may name its equation (`xb1`, `xb outcome(2)`); it is then no plain `xb`.
fn insert_run_counts(
    scalars: &mut BTreeMap<String, StataScalar>,
    opts: &MarginsOptions,
    est_cmd: &str,
    [n_groups, n_terms]: [usize; 2],
    pred_is_xb: &[bool],
    is_linear: impl Fn(usize) -> bool,
) {
    let own_derivatives = matches!(
        est_cmd,
        "logit"
            | "logistic"
            | "probit"
            | "cloglog"
            | "poisson"
            | "nbreg"
            | "ologit"
            | "oprobit"
            | "mlogit"
            | "biprobit"
    );
    let mut set = |name: String, count: usize| {
        scalars.insert(name, StataScalar::from_f64(count as f64));
    };
    set("k_eform".to_string(), 1);
    set("k_by".to_string(), n_groups);
    set("k_margins".to_string(), n_terms);
    let grand = opts.grand || n_terms == 0;
    set("k_mlist".to_string(), n_terms + usize::from(grand));
    set("k_predict".to_string(), pred_is_xb.len());
    for (i, &xb) in pred_is_xb.iter().enumerate() {
        let deriv = own_derivatives && !xb && !is_linear(i);
        set(format!("is_xb{}", i + 1), usize::from(xb));
        set(format!("deriv{}", i + 1), usize::from(deriv));
        for key in ["outcomeIsEq", "j1_", "j2_"] {
            set(format!("{key}{}", i + 1), 0);
        }
    }
}

impl MarginsOptions {
    /// Whether the F tests of contrasts are adjusted for the survey design. A replay adjusts them.
    fn adjusts_for_survey(&self, session: &StataSession) -> bool {
        let is_unadjusted = |contrast: &MarginsContrastOpts| contrast.nosvyadjust;
        session.e_returns().get_macro("prefix") == Some("svy")
            && !self.contrast.as_ref().is_some_and(is_unadjusted)
    }

    /// The number of predictions in the grid of margins; `expression()` is one.
    fn count_predictions(&self, predictions: usize) -> usize {
        self.function.as_ref().map_or(predictions, |_| 1)
    }

    fn emptycells(&self) -> &'static str {
        match self.given.contains("emptycells(reweight)") {
            true => "reweight",
            false => "strict",
        }
    }

    /// Black-box Stata 19.5: an `expression()` without `xb()` and `predict()` is always estimable.
    fn skips_estimability(&self) -> bool {
        let function = self.function.as_ref();
        self.noestimcheck || function.is_some_and(|f| f.predictions.is_empty())
    }

    /// Black-box Stata 19.5: `eydx()` and `eyex()` do not check `expression()` in the sample.
    fn checks_expression(&self) -> bool {
        self.function.is_some()
            && !matches!(self.deriv, Some((DerivKind::Eydx | DerivKind::Eyex, _)))
    }

    /// Black-box Stata 19.5: `r(_N)` counts the observations of a slope of `expression()` without
    /// fweights, unless it is evaluated in one row.
    fn counts_rows(&self, one_row: &OneRow) -> bool {
        self.is_expression && !one_row.used
    }

    /// The design to evaluate at every observation. `fixed` is that of the fixed part.
    fn plan_design<'a>(
        &self,
        design: &'a FittedDesignSpec,
        fixed: &FittedDesignSpec,
    ) -> Cow<'a, FittedDesignSpec> {
        let design = match &self.function {
            Some(function) => Cow::Owned(function.extend(design)),
            None => Cow::Borrowed(design),
        };
        mark_numbers(design, fixed)
    }
}

/// Predictions of one margin that `eyex()` / `eydx()` cannot take the logarithm of, and missing
/// values of `expression()`.
#[derive(Clone, Copy, Default)]
struct LogCheck {
    /// `r(is_xb#)`: a plain linear prediction is differentiated directly, others through logs.
    plain_xb: bool,
    n: usize,
    /// Unusable predictions; a discrete contrast has a second (base) side.
    bad: [usize; 2],
    is_function: bool,
    is_slope: bool,
    /// `r(_N)` of a slope counts observations without fweights.
    counts_rows: bool,
    /// The observations of `expression()`, those where a side is missing, and those left out with
    /// their weight.
    rows: usize,
    missing: [usize; 2],
    skipped: (usize, f64),
}

impl LogCheck {
    fn new(plain_xb: bool, is_function: bool, is_slope: bool, counts_rows: bool) -> Self {
        Self {
            plain_xb: plain_xb && !is_function,
            is_function,
            is_slope,
            counts_rows,
            ..Self::default()
        }
    }

    /// `false`: the expression is missing, skip the observation of weight `w`.
    fn usable(&mut self, jets: &[&Jet], w: f64) -> bool {
        if !self.is_function {
            return true;
        }
        self.rows += 1;
        let mut ok = true;
        for (side, jet) in self.missing.iter_mut().zip(jets) {
            if !(jet.y + jet.slope).is_finite() {
                *side += 1;
                ok = false;
            }
        }
        if !ok {
            self.skipped.0 += 1;
            self.skipped.1 += w;
        }
        ok
    }

    fn slope(&mut self, y: f64) {
        self.n += 1;
        let ok = y > 0.0 || (self.plain_xb && y < 0.0);
        self.bad[0] += usize::from(!(ok && y.is_finite()));
    }

    /// `false`: one side has no logarithm, skip the observation.
    fn contrast(&mut self, y1: f64, y0: f64) -> bool {
        self.n += 1;
        let ok = [y1, y0].map(|y| y > 0.0 && y.is_finite());
        self.bad[0] += usize::from(!ok[0]);
        self.bad[1] += usize::from(!ok[1]);
        ok[0] && ok[1]
    }

    /// No observation has a value.
    fn is_empty(&self) -> bool {
        let all_bad = self.n > 0 && !self.plain_xb && self.bad.contains(&self.n);
        self.is_function && self.rows > 0 && self.missing.contains(&self.rows) || all_bad
    }

    /// Finish the weighted sums of a margin over observations of weight `wsum`; `false` if it is not
    /// estimable. Black-box Stata 19.5: the first margin with an unusable prediction decides.
    /// r(3598) when all are unusable, else r(459). A discrete contrast with a side that is unusable
    /// throughout is not estimable. Any unusable plain linear prediction is r(459).
    /// `expression()` leaves out the observations where it is missing. Without any left, a slope is 0
    /// and another margin not estimable. The sides of a contrast must be missing at the same ones.
    fn settle(
        &self,
        is_contrast: bool,
        (sum, jsum): (&mut f64, &mut [f64]),
        wsum: &mut f64,
    ) -> Result<bool, SessionError> {
        let is_empty = self.is_empty();
        if is_empty && (is_contrast || self.is_function) {
            *sum = 0.0;
            jsum.fill(0.0);
            return Ok(self.is_slope);
        }
        let uneven = is_contrast && self.missing.iter().any(|n| *n != self.skipped.0);
        if uneven || self.bad != [0, 0] {
            return Err(SessionError::runtime(
                if is_empty { 3598 } else { 459 },
                "could not calculate numerical derivatives -- discontinuous region with missing values encountered",
            ));
        }
        *wsum -= self.skipped.1;
        Ok(true)
    }

    /// `r(_N)` of a margin over `rows` observations of weight `weight`; `total` is `e(N)`.
    fn count(&self, rows: usize, weight: Option<f64>, total: f64) -> f64 {
        match weight {
            _ if self.is_function && self.is_empty() => total,
            Some(weight) if !(self.is_slope && self.counts_rows) => weight - self.skipped.1,
            _ => (rows - self.skipped.0) as f64,
        }
    }
}

/// Apply `DerivKind` (`dydx`, `dyex`, `eydx`, `eyex`) transformation to a single observation's
/// `(y_val, y_jac, dy_val, dy_jac)` given covariate value `xv` and weight `w`.
#[allow(clippy::too_many_arguments)]
fn accumulate_deriv_kind(
    kind: DerivKind,
    w: f64,
    xv: f64,
    y_val: f64,
    y_jac: &[f64],
    dy_val: f64,
    dy_jac: &[f64],
    sum: &mut f64,
    jsum: &mut [f64],
    log_check: &mut LogCheck,
) {
    match kind {
        DerivKind::Dydx => {
            *sum += w * dy_val;
            for (slot, &dj) in jsum.iter_mut().zip(dy_jac) {
                *slot += w * dj;
            }
        }
        DerivKind::Dyex => {
            *sum += w * xv * dy_val;
            for (slot, &dj) in jsum.iter_mut().zip(dy_jac) {
                *slot += w * xv * dj;
            }
        }
        DerivKind::Eydx | DerivKind::Eyex => {
            log_check.slope(y_val);
            let scale = if kind == DerivKind::Eyex { xv } else { 1.0 };
            let denom = y_val * y_val;
            if denom > 0.0 && y_val.is_finite() {
                *sum += w * scale * dy_val / y_val;
                for ((slot, &dj), &yj) in jsum.iter_mut().zip(dy_jac).zip(y_jac) {
                    *slot += w * scale * (dj * y_val - dy_val * yj) / denom;
                }
            }
        }
    }
}

/// `r(_N)` of the plain grid. Its stripes: with one `predict()` without an offset, `c1` for a
/// constant margin (`named_c1`); `deriv:_cons` (no `bn`) for a derivative
/// without at / marginlist / over terms (`dydx(x)`: `x:_cons`); else the `r(b)` stripe, with `bn`
/// kept only while the named margins still show several levels of that factor
/// (`at(x=3) at(x=3 g=1)`: `1._at c1`).
fn cell_counts(
    named_c1: impl Fn(&MarginCell<'_>) -> bool,
    grid: &[MarginCell<'_>],
    count: impl Fn(usize) -> f64,
) -> StataMatrix {
    let mut stripes: Vec<(String, String)> = grid
        .iter()
        .map(|cell| {
            let (stripe, is_deriv) = (cell.stripe, cell.deriv.is_some());
            if named_c1(cell) {
                (String::new(), "c1".to_string())
            } else if is_deriv && stripe.0.is_empty() {
                let level_end = stripe.1.find(|c: char| !c.is_ascii_digit()).unwrap_or(0);
                let (level, rest) = stripe.1.split_at(level_end);
                let rest = rest
                    .strip_prefix("bn")
                    .filter(|_| level_end > 0)
                    .unwrap_or(rest);
                (format!("{level}{rest}"), "_cons".to_string())
            } else {
                stripe.clone()
            }
        })
        .collect();
    let snapshot = stripes.clone();
    // A level of each variable, and whether it is the only one.
    let mut named_levels: HashMap<&str, (&str, bool)> = HashMap::new();
    for term in snapshot.iter().flat_map(|(_, name)| name.split('#')) {
        if let Some((level, var)) = term.split_once('.') {
            let level = level.trim_end_matches("bn");
            let (first, is_only) = named_levels.entry(var).or_insert((level, true));
            *is_only &= *first == level;
        }
    }
    for (_, name) in &mut stripes {
        let terms: Vec<String> = name
            .split('#')
            .map(|term| match term.split_once("bn.") {
                Some((level, var))
                    if named_levels.get(var).is_some_and(|(_, is_only)| *is_only) =>
                {
                    format!("{level}.{var}")
                }
                _ => term.to_string(),
            })
            .collect();
        *name = terms.join("#");
    }
    StataMatrix {
        rows: 1,
        cols: grid.len(),
        row_stripes: vec![(String::new(), "r1".to_string())],
        values: (0..grid.len())
            .map(|i| MatrixCell::Finite(count(i)))
            .collect(),
        col_stripes: stripes,
        notes: Default::default(),
    }
}

/// `over()` group stripes. Black-box Stata 19.5: a single group is omitted; with several groups,
/// a variable tags its smallest level `bn` iff it takes more than one level.
fn over_group_stripes(over_groups: &[Vec<(String, i64)>]) -> Vec<Option<String>> {
    if over_groups.len() <= 1 {
        return vec![None; over_groups.len().max(1)];
    }
    over_groups
        .iter()
        .map(|grp| {
            let parts = grp.iter().enumerate().map(|(k, (var, l))| {
                let levels = || over_groups.iter().map(|g| g[k].1);
                let first = levels().all(|o| o >= *l) && levels().any(|o| o != *l);
                format_factor_stripe_part(&format!("{l}{}", if first { "bn" } else { "" }), var)
            });
            (!grp.is_empty()).then(|| parts.collect::<Vec<_>>().join("#"))
        })
        .collect()
}

/// Build `r(at)` / `e(at)` and `r(atstats#)` / `e(atstats#)`: rows by at point and `over()`
/// group, columns by covariate or level that the model lists (`1.g` alone has no `0b.g`).
/// As-observed and balanced covariates are missing.
#[allow(clippy::too_many_arguments)]
fn build_at_matrix_and_stats(
    design: &FittedDesignSpec,
    covariates: &[String],
    factors: &[(String, Vec<i64>, i64)],
    at_points: &[AtPoint],
    at_opt_indices: &[usize],
    at_envs_by_group: &[Vec<HashMap<String, Cov>>],
    over_groups: &[Vec<(String, i64)>],
    at_active: bool,
    opts: &MarginsOptions,
) -> (StataMatrix, Vec<String>) {
    let at_dim = at_points.len() > 1;
    let factor_of = |name: &str| {
        let factor = factors.iter().find(|(v, _, _)| v == name)?;
        Some((factor_eb_levels(design, name), factor.2))
    };
    let mut at_cols: Vec<(String, String)> = Vec::new();
    for var in covariates {
        match factor_of(var) {
            Some((levels, base)) => {
                let has_base = model_base(design, var).is_some();
                for (i, l) in levels.into_iter().enumerate() {
                    let pref = match has_base {
                        true if l == base => format!("{l}b"),
                        false if i == 0 && has_no_base(design, var) => format!("{l}bn"),
                        _ => format!("{l}"),
                    };
                    at_cols.push((String::new(), format_factor_stripe_part(&pref, var)));
                }
            }
            None => at_cols.push((String::new(), plain_name(var).to_string())),
        }
    }
    let over_stripes = over_group_stripes(over_groups);
    let at_name = |k: usize| -> String {
        if k == 0 {
            "1bn._at".to_string()
        } else {
            format!("{}._at", k + 1)
        }
    };
    let r_at = if at_active && !at_cols.is_empty() {
        let mut row_stripes = Vec::new();
        let mut values = Vec::new();
        for (k, envs_for_at) in at_envs_by_group.iter().enumerate() {
            for (gi, env) in envs_for_at.iter().enumerate() {
                let name = match (at_dim, over_stripes.get(gi).and_then(|o| o.as_ref())) {
                    (true, Some(on)) => format!("{}#{on}", at_name(k)),
                    (true, None) => at_name(k),
                    (false, Some(on)) => on.clone(),
                    (false, None) => "r1".to_string(),
                };
                row_stripes.push((String::new(), name));
                for var in covariates {
                    let setting = env.get(var);
                    match factor_of(var) {
                        Some((levels, _)) => {
                            for l in levels {
                                values.push(match setting {
                                    Some(Cov::Value(v)) => {
                                        MatrixCell::Finite(if is_level(*v, l) { 1.0 } else { 0.0 })
                                    }
                                    Some(Cov::Mix(ws)) => MatrixCell::Finite(
                                        ws.iter().find(|(x, _)| *x == l).map_or(0.0, |(_, w)| *w),
                                    ),
                                    Some(Cov::Balanced(_)) | None => {
                                        MatrixCell::Missing(StataMissing::Dot)
                                    }
                                });
                            }
                        }
                        None => values.push(match setting {
                            Some(Cov::Value(v)) => MatrixCell::Finite(*v),
                            _ => MatrixCell::Missing(StataMissing::Dot),
                        }),
                    }
                }
            }
        }
        StataMatrix {
            rows: row_stripes.len(),
            cols: at_cols.len(),
            row_stripes,
            col_stripes: at_cols,
            values,
            notes: Default::default(),
        }
    } else {
        StataMatrix {
            rows: 1,
            cols: 1,
            row_stripes: vec![(String::new(), "r1".to_string())],
            col_stripes: vec![(String::new(), "c1".to_string())],
            values: vec![MatrixCell::Missing(StataMissing::Dot)],
            notes: Default::default(),
        }
    };
    let mut atstats: Vec<String> = Vec::new();
    if at_active {
        let is_factor = |v: &str| factor_of(v).is_some();
        for pi in 0..at_points.len().max(1) {
            let words = at_point_words(at_points, at_opt_indices, pi, covariates, &is_factor, opts);
            let per_col = covariates.iter().zip(words).flat_map(|(var, word)| {
                std::iter::repeat_n(word, factor_of(var).map_or(1, |(levels, _)| levels.len()))
            });
            atstats.push(per_col.collect::<Vec<_>>().join(" "));
        }
    }
    (r_at, atstats)
}

/// A margin after a model with several outcomes, before the marginlist and `dydx()` move anything.
struct SettledMargin {
    fixed: HashMap<String, Cov>,
    moved: MovedLags,
    one_row: OneRow,
}

/// The sums of a margin after a model with several outcomes.
struct MarginSums {
    sum: f64,
    wsum: f64,
    jsum: Vec<f64>,
    is_contrast: bool,
    /// How far it is from an estimable one.
    reldif: f64,
    log_check: LogCheck,
    one_row: OneRow,
}

impl MarginSums {
    /// The margin and its derivatives, or `None` if it is not estimable.
    fn settle(mut self, tolerance: f64) -> Result<Option<(f64, Vec<f64>)>, SessionError> {
        if self.reldif > tolerance || self.one_row.lacks_lag {
            return Ok(None);
        }
        let sums = (&mut self.sum, &mut self.jsum[..]);
        if !(self.log_check).settle(self.is_contrast, sums, &mut self.wsum)? {
            return Ok(None);
        }
        let wsum = self.wsum;
        let jac = self.jsum.into_iter().map(|v| v / wsum).collect();
        Ok(Some((self.sum / wsum, jac)))
    }
}

/// The sums of all margins in `items` for which [`Bundle`] has them, those of all predictions at
/// once. The others are left to the loop over all columns, and so are all errors.
#[allow(clippy::too_many_arguments)]
fn bundled_margins<M: Equations>(
    threads: usize,
    (items, n_derivatives): (&[MarginColumn], usize),
    (opts, kind, pred_is_xb): (&MarginsOptions, Option<DerivKind>, &[bool]),
    smp: &MultiEqMarginsSample,
    design: &FittedDesignSpec,
    (model, b): (&M, &[f64]),
    settle: impl Fn(&MarginColumn) -> Result<SettledMargin, SessionError>,
    reldif: impl Fn(&BundleSums, bool) -> f64,
) -> Vec<Option<MarginSums>> {
    let mut all: Vec<Option<MarginSums>> = items.iter().map(|_| None).collect();
    if opts.function.is_some() || opts.own_predict || opts.nochainrule {
        return all;
    }
    // The predictions nest between the derivatives and everything else, see `margin_grid`.
    let n_pred = model.n_predictions();
    let stride = items.len() / (n_derivatives.max(1) * n_pred);
    let is_first = |ci: &usize| (ci / stride).is_multiple_of(n_pred);
    let is_counted = |ci: &usize| !items[*ci].is_base || opts.continuous;
    let first: Vec<usize> = (0..items.len())
        .filter(is_first)
        .filter(is_counted)
        .collect();
    let mut sample = Sample::new(&smp.observed, &smp.obs_weights);
    for some in first.chunks((MOST_PLANS / design.columns.len().max(1)).max(1)) {
        let mut bundles = Vec::with_capacity(some.len());
        for &ci in some {
            let it = &items[ci];
            let Ok(settled) = settle(it) else { continue };
            let SettledMargin {
                fixed,
                moved,
                one_row,
            } = settled;
            let deriv = it.deriv.as_ref();
            let (plan, base) = deriv_plans(design, &smp.observed, &fixed, deriv, &moved);
            let quantity = match deriv {
                None => Quantity::Prediction,
                Some((_, Some(_))) => Quantity::Contrast {
                    of_log: kind == Some(DerivKind::Eydx),
                },
                Some((_, None)) => Quantity::Slope(kind.unwrap_or(DerivKind::Dydx)),
            };
            let is_slope = matches!(quantity, Quantity::Slope(_));
            let counts_rows = opts.counts_rows(&one_row);
            let log_checks = (0..n_pred).map(|k| {
                let is_xb = pred_is_xb.get(k) == Some(&true);
                LogCheck::new(is_xb, false, is_slope, counts_rows)
            });
            let plans = (&plan, base.as_ref());
            let group = it.over_group_idx;
            let rows = (group, smp.group_obs_indices[group].as_slice());
            let checks = log_checks.collect();
            let bundle = Bundle::new(&mut sample, plans, model, b, rows, quantity, checks);
            bundles.extend(bundle.map(|bundle| (ci, one_row, bundle)));
        }
        let mut all_bundles = together(bundles.iter_mut().map(|(_, _, bundle)| bundle), threads);
        let of_bundles = all_bundles.iter_mut().map(|bundles| bundles as _);
        add_up(threads, &mut sample, of_bundles.collect());
        for (ci, one_row, bundle) in bundles {
            let Some(sums) = bundle.sums else { continue };
            let is_contrast = matches!(items[ci].deriv, Some((_, Some(_))));
            let reldif = if sums.wsum > 0.0 {
                reldif(&sums, is_contrast)
            } else {
                0.0
            };
            let of_predictions = sums.sum.into_iter().zip(sums.jsum).zip(bundle.log_checks);
            for (k, ((sum, jsum), log_check)) in of_predictions.enumerate() {
                all[ci + k * stride] = Some(MarginSums {
                    sum,
                    wsum: sums.wsum,
                    jsum,
                    is_contrast,
                    reldif,
                    log_check,
                    one_row,
                });
            }
        }
    }
    all
}

/// The observations behind each margin of a multi-equation run.
fn multi_eq_counts(
    model: &EstimationResult,
    smp: &MultiEqMarginsSample,
    opts: &MarginsOptions,
    cells: &[MarginCell<'_>],
    (nonestimable, checks): (&[bool], &[LogCheck]),
) -> Vec<f64> {
    let is_fw = smp.is_fweight;
    let model_n = match model.scalars.get("N") {
        Some(StataScalar::Float(v)) if v.is_finite() => *v,
        _ => smp.n_obs as f64,
    };
    let count = |((cell, &bad), check): ((&MarginCell<'_>, &bool), &LogCheck)| {
        let rows = &smp.group_obs_indices[cell.over];
        let weight = || rows.iter().map(|&row| smp.obs_weights[row]).sum();
        match (cell.is_base && !opts.continuous, bad) {
            (true, _) => 0.0,
            (_, true) => model_n,
            _ => check.count(rows.len(), is_fw.then(weight), model_n),
        }
    };
    cells
        .iter()
        .zip(nonestimable)
        .zip(checks)
        .map(count)
        .collect()
}

/// The margins of a plain run. Black-box Stata 19.5 nests derivatives > predictions > marginlist
/// terms > at points > `over()` groups > term levels, and names a margin
/// `deriv:[_predict]#[_at]#[over]#[term]`. The `grand` margin next to a marginlist is `x:_cons`.
fn margin_grid(
    derivatives: &[Derivative],
    n_pred: usize,
    n_at: usize,
    over_stripes: &[Option<String>],
    ml_groups: &[Vec<MlGroupEntry>],
    at_active: bool,
) -> Result<Vec<MarginColumn>, SessionError> {
    let has_marginlist = ml_groups.iter().flatten().any(|(_, name)| name.is_some());
    let dim = |n: usize, k: usize, name: &str| {
        let mark = if k == 0 { "bn" } else { "" };
        (n > 1).then(|| format!("{}{mark}.{name}", k + 1))
    };
    let slots: Vec<Option<&Derivative>> = match derivatives {
        [] => vec![None],
        _ => derivatives.iter().map(Some).collect(),
    };
    let per_point = ml_groups.iter().map(Vec::len).sum();
    let sizes = [slots.len(), n_pred, n_at, over_stripes.len(), per_point];
    check_column_count(sizes.iter().fold(1, |n: usize, k| n.saturating_mul(*k)))?;
    let mut columns = Vec::new();
    for deriv in slots {
        for pred_idx in 0..n_pred {
            for (ti, group) in ml_groups.iter().enumerate() {
                for k in 0..n_at {
                    for (gi, over_stripe) in over_stripes.iter().enumerate() {
                        for (fix, term_stripe) in group {
                            let dims = [dim(n_pred, pred_idx, "_predict"), dim(n_at, k, "_at")];
                            let parts: Vec<String> = dims
                                .into_iter()
                                .chain([over_stripe.clone(), term_stripe.clone()])
                                .flatten()
                                .collect();
                            let eq = deriv.map_or(String::new(), |d| d.eq.clone());
                            let stripe = match deriv {
                                _ if !parts.is_empty() => (eq, parts.join("#")),
                                Some(d) if !has_marginlist => (String::new(), d.own.clone()),
                                _ => (eq, "_cons".to_string()),
                            };
                            columns.push(MarginColumn {
                                stripe,
                                deriv: deriv.map(|d| d.key.clone()),
                                term_idx: ti + 1,
                                pred_idx,
                                at: at_active.then_some(k),
                                fix_levels: fix.clone(),
                                over_group_idx: gi,
                                empty_over: Vec::new(),
                                is_base: deriv.is_some_and(|d| d.is_base),
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(columns)
}

/// The margins a run lists, as positions in the plain grid. Black-box Stata 19.5: a comparing run
/// drops the `grand` margin and lists the marginlist terms outside the predictions.
fn listed_margins(compares: bool, cells: &[MarginCell<'_>], n_terms: usize) -> Vec<usize> {
    if !compares {
        return (0..cells.len()).collect();
    }
    let mut block = 0;
    let blocks: Vec<usize> = (0..cells.len())
        .map(|i| {
            block += usize::from(i > 0 && cells[i].deriv != cells[i - 1].deriv);
            block
        })
        .collect();
    let mut order: Vec<usize> = (0..cells.len())
        .filter(|&i| cells[i].term <= n_terms.max(1))
        .collect();
    order.sort_by_key(|&i| (blocks[i], cells[i].term));
    order
}

/// The columns of `r(L)`. Black-box Stata 19.5: they are the plain grid, `grand` included,
/// whatever order the run lists its margins in, and they mark the omitted margins (not under
/// `nose`), which `r(b)` and `r(table)` of the same run do not. The row of a comparison that is
/// not estimable is zero.
struct PlainGrid {
    /// The plain position of each listed margin.
    order: Vec<usize>,
    stripes: Vec<(String, String)>,
}

impl PlainGrid {
    fn new(
        order: Vec<usize>,
        cells: &[MarginCell<'_>],
        est: &[f64],
        jac: &[Vec<f64>],
        nonestimable: &[bool],
        nose: bool,
    ) -> Self {
        let omitted = |j: usize| {
            !nose && (nonestimable[j] || (est[j] == 0.0 && jac[j].iter().all(|&d| d == 0.0)))
        };
        let stripes = cells.iter().enumerate().map(|(j, c)| {
            if omitted(j) {
                omitted_stripe(c.stripe)
            } else {
                c.stripe.clone()
            }
        });
        Self {
            order,
            stripes: stripes.collect(),
        }
    }

    /// `l` with one column for each margin of the plain grid.
    fn widen(&self, l: StataMatrix) -> StataMatrix {
        let cols = self.stripes.len();
        let mut values = vec![MatrixCell::Finite(0.0); l.rows * cols];
        for (i, value) in l.values.into_iter().enumerate() {
            values[i / l.cols * cols + self.order[i % l.cols]] = value;
        }
        StataMatrix {
            cols,
            col_stripes: self.stripes.clone(),
            values,
            ..l
        }
    }
}

/// Keep the items at `order` (distinct positions), in that order.
fn reorder<T: Default>(items: &mut Vec<T>, order: &[usize]) {
    let picked = order
        .iter()
        .map(|&i| std::mem::take(&mut items[i]))
        .collect();
    *items = picked;
}

fn contrast_meta(columns: &[MarginColumn]) -> Vec<ContrastItemMeta> {
    let meta = |c: &MarginColumn| ContrastItemMeta {
        eq: c.stripe.0.clone(),
        term_idx: c.term_idx,
        pred_idx: c.pred_idx,
        at_idx: c.at.unwrap_or(0),
        over_idx: c.over_group_idx,
        empty_over: c.empty_over.clone(),
        fix_levels: c.fix_levels.clone(),
        deriv: c.deriv.clone(),
        is_base: c.is_base,
    };
    columns.iter().map(meta).collect()
}

fn contrast_columns(
    items: Vec<ContrastItemMeta>,
    stripes: Vec<(String, String)>,
    at_active: bool,
) -> Vec<MarginColumn> {
    let column = |(it, stripe): (ContrastItemMeta, (String, String))| MarginColumn {
        stripe,
        deriv: it.deriv,
        term_idx: it.term_idx,
        pred_idx: it.pred_idx,
        at: at_active.then_some(it.at_idx),
        fix_levels: it.fix_levels,
        over_group_idx: it.over_idx,
        empty_over: it.empty_over,
        is_base: it.is_base,
    };
    items.into_iter().zip(stripes).map(column).collect()
}

/// Exact analytical Delta-method `margins` after `ologit` / `oprobit` (black-box verified
/// against StataNow/SE 19.5): supports `dydx`/`eyex`/`dyex`/`eydx`, `atmeans`, `at(...)`,
/// `marginlist`, `r.`/`rb#.` contrasts, `over()`, `subpop()`, weights, `predict(outcome(#)|xb)`,
/// and `post`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exec_ordered_margins(
    session: &mut StataSession,
    rest: &str,
    model: &EstimationResult,
    e: &crate::session::ReturnStore,
    opts: &MarginsOptions,
    marginlist_text: &str,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
) -> Result<(), SessionError> {
    let cat_mat = e
        .get_matrix("cat")
        .ok_or_else(|| SessionError::runtime(322, "e(cat) not found for ordered model"))?;
    let cats: Vec<f64> = cat_mat
        .values
        .iter()
        .filter_map(|c| match c {
            MatrixCell::Finite(v) => Some(*v),
            _ => None,
        })
        .collect();
    let n_cat = cats.len();
    let n_cut = n_cat.saturating_sub(1);
    let mut design = model.design.clone();
    let p_total = model.b.len();
    if design.columns.len() == p_total && p_total >= n_cut {
        design.columns.truncate(p_total - n_cut);
    }
    let k_reg = design.columns.len();
    if k_reg + n_cut != p_total || n_cat < 2 {
        return Err(SessionError::runtime(
            459,
            "ordered model e(b) layout does not match design + cutpoints",
        ));
    }
    let beta = &model.b[..k_reg];

    let marked_design = mark_numbers(Cow::Borrowed(&design), &design);
    let covariates = referenced_vars(&marked_design);
    let ts_terms: Vec<String> = covariates
        .iter()
        .filter(|v| v.contains('.'))
        .cloned()
        .collect();
    if !ts_terms.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
    }
    let factors = factor_info(&design);
    let factor_names: Vec<String> = factors.iter().map(|(v, _, _)| v.clone()).collect();
    let factor_of = |name: &str| factors.iter().find(|(v, _, _)| v == name);
    let specs = &opts.predict_specs;
    let has_offset = specs.is_empty() || specs.iter().any(|spec| !spec.nooffset);
    let active_offset = parse_model_offset(e).filter(|_| has_offset);

    let smp = prepare_multi_eq_sample(
        session,
        model,
        e,
        opts,
        &covariates,
        &active_offset,
        if_expr,
        in_range,
        false,
    )?;

    let mut target_nooffset: Vec<bool> = Vec::new();
    let mut pred_is_xb: Vec<bool> = Vec::new();
    let target_preds: Vec<(usize, bool)> = if !opts.predict_specs.is_empty() {
        let normalized_preds = normalize_predict_specs(opts, false)?;
        let mut specs_out = Vec::with_capacity(normalized_preds.len());
        for spec in &normalized_preds {
            let st_opt = &spec.stat;
            let out_opt = &spec.outcome;
            if st_opt
                .as_deref()
                .is_some_and(|s| !matches!(s, "pr" | "p" | "xb"))
            {
                return Err(SessionError::runtime(
                    198,
                    format!(
                        "option {} not allowed in predict()",
                        st_opt.as_deref().unwrap_or("")
                    ),
                ));
            }
            let item_xb = st_opt.as_deref() == Some("xb");
            if item_xb {
                specs_out.push((0, true));
                target_nooffset.push(spec.nooffset);
            } else if let Some(out_spec) = out_opt {
                let mut s = out_spec.trim();
                if let Some(inner) = s
                    .strip_prefix("`\"")
                    .and_then(|t| t.strip_suffix("\"'"))
                    .or_else(|| s.strip_prefix('"').and_then(|t| t.strip_suffix('"')))
                {
                    s = inner.trim();
                }
                // Black-box Stata 19.5: empty `outcome()` selects outcome #1 (`0`); invalid
                // `#0`, `#-1`, `#1.5`, `#1.0`, `#4`, or unknown values return r(111) on ologit.
                let idx = if s.is_empty() {
                    0
                } else if let Some(num) = s.strip_prefix('#') {
                    let num_t = num.trim();
                    if num_t.is_empty() || !num_t.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(SessionError::runtime(
                            111,
                            format!("outcome({out_spec}) not found"),
                        ));
                    }
                    num_t
                        .parse::<usize>()
                        .ok()
                        .and_then(|k| k.checked_sub(1))
                        .filter(|&k| k < n_cat)
                        .ok_or_else(|| {
                            SessionError::runtime(111, format!("outcome({out_spec}) not found"))
                        })?
                } else {
                    let val: f64 = s.parse().map_err(|_| {
                        SessionError::runtime(111, format!("outcome({out_spec}) not found"))
                    })?;
                    cats.iter()
                        .position(|&c| (c - val).abs() < 1e-9)
                        .ok_or_else(|| {
                            SessionError::runtime(111, format!("outcome({out_spec}) not found"))
                        })?
                };
                specs_out.push((idx, false));
                target_nooffset.push(spec.nooffset);
            } else if st_opt.is_some() || spec.is_whitespace_default || spec.nooffset {
                // Black-box Stata 19.5: explicit `predict(pr)` / `predict(p)`, `predict(nooffset)`,
                // or whitespace `predict( )` predicts outcome #1, whereas truly empty `predict()`
                // expands all outcomes.
                specs_out.push((0, false));
                target_nooffset.push(spec.nooffset);
            } else {
                for oi in 0..n_cat {
                    specs_out.push((oi, false));
                    target_nooffset.push(false);
                }
            }
            pred_is_xb.resize(specs_out.len(), item_xb && spec.is_plain_xb());
        }
        specs_out
    } else {
        target_nooffset = vec![false; n_cat];
        (0..n_cat).map(|oi| (oi, false)).collect()
    };
    pred_is_xb.resize(target_preds.len(), false);
    let function = match opts.function.clone() {
        Some(mut function) => {
            function.read_data(session, &smp.rows)?;
            pred_is_xb.clear();
            Some(function)
        }
        None => None,
    };
    let n_pred = opts.count_predictions(target_preds.len());

    let mut at_points: Vec<AtPoint> = Vec::new();
    let mut at_opt_indices: Vec<usize> = Vec::new();
    for (opt_idx, spec) in opts.at.iter().enumerate() {
        if spec.trim().eq_ignore_ascii_case("means") || spec.trim() == "(mean) _all" {
            at_points.push(
                covariates
                    .iter()
                    .map(|c| (c.clone(), AtSetting::Stat(AtStat::Mean)))
                    .collect(),
            );
            at_opt_indices.push(opt_idx + 1);
        } else {
            let pts = parse_at_spec(spec, &covariates, &factor_names)?;
            at_opt_indices.extend(std::iter::repeat_n(opt_idx + 1, pts.len()));
            at_points.extend(pts);
        }
    }
    check_factor_settings(&design, &factors, &at_points)?;
    let over_vars_ordered: Vec<String> = opts
        .over
        .iter()
        .filter(|v| !v.is_empty())
        .cloned()
        .collect();
    let n_at = at_points.len().max(1);
    let listed: Vec<(String, Vec<i64>, i64)> = factors
        .iter()
        .map(|(var, _, base)| (var.clone(), factor_eb_levels(&design, var), *base))
        .collect();
    let at_envs_by_group: Vec<Vec<HashMap<String, Cov>>> = (0..n_at)
        .map(|ai| {
            let pt_opt = at_points.get(ai);
            smp.group_obs_indices
                .iter()
                .map(|g_rows| {
                    build_multi_eq_at_env(
                        pt_opt,
                        opts.atmeans,
                        opts.asbalanced,
                        &over_vars_ordered,
                        &covariates,
                        &listed,
                        &smp.observed,
                        &smp.obs_weights,
                        smp.has_weights,
                        g_rows,
                    )
                })
                .collect()
        })
        .collect();

    let parsed_ml =
        parse_and_resolve_marginlist(session, marginlist_text, &factors, &over_vars_ordered)?;
    let mut contrast_vars = parsed_ml.contrast_vars;
    let mut ml_factors = parsed_ml.factors;
    let compares = settle_contrast_operators(
        parsed_ml.operators,
        opts,
        n_at,
        &smp.over_groups,
        n_pred,
        &mut contrast_vars,
        &mut ml_factors,
    )?;
    let resolved_ml_terms = parsed_ml.terms;
    let ml_terms: Vec<MlTerm> =
        materialize_ml_terms(resolved_ml_terms, &contrast_vars, &ml_factors, |v| {
            observed_levels(&smp.observed, v)
        });
    let mut ml_groups: Vec<Vec<MlGroupEntry>> = if ml_terms.is_empty() {
        vec![vec![(Vec::new(), None)]]
    } else {
        ml_terms
            .iter()
            .map(|t| {
                t.combos
                    .iter()
                    .map(|(fix, s)| (fix.clone(), Some(s.clone())))
                    .collect()
            })
            .collect()
    };
    if opts.grand && !ml_terms.is_empty() {
        ml_groups.push(vec![(Vec::new(), None)]);
    }

    let (deriv_kind, dydx_terms): (Option<DerivKind>, Option<Vec<DydxTerm>>) = match &opts.deriv {
        None => (None, None),
        Some((kind, raw_spec)) => {
            let parsed = parse_dydx(session.dataset(), &marked_design, raw_spec)?;
            if matches!(kind, DerivKind::Eyex | DerivKind::Dyex)
                && parsed.iter().any(|t| matches!(t, DydxTerm::Factor { .. }))
            {
                return Err(SessionError::runtime(
                    198,
                    "factor variables may not be specified in eyex() or dyex()",
                ));
            }
            (Some(*kind), Some(parsed))
        }
    };
    let mut opts = opts.clone();
    let deriv_terms = dydx_terms.as_deref().unwrap_or_default();
    let derivatives = resolve_derivatives(&mut opts, deriv_terms, &ml_terms)?;
    let opts = &opts;
    let at_active = at_pattern_active(
        opts,
        &at_points,
        &covariates,
        &factor_names,
        &ml_terms,
        deriv_terms,
    );
    let mut items = margin_grid(
        &derivatives,
        n_pred,
        n_at,
        &over_group_stripes(&smp.over_groups),
        &ml_groups,
        at_active,
    )?;

    let mut est = vec![0.0_f64; items.len()];
    let mut jac = vec![vec![0.0_f64; p_total]; items.len()];
    let mut nonestimable = vec![false; items.len()];
    let estim_tol = opts.estimtolerance.unwrap_or(DEFAULT_ESTIMTOLERANCE);
    // Ordered models (`ologit` / `oprobit`) have cutpoints acting as the constant term and
    // form an unweighted `H = G X' X` estimability projection over `[X, 1]`.
    let estimability = if opts.skips_estimability() || !has_factor_term(&design.columns) {
        None
    } else {
        let design_with_const = estimability_design(model);
        if let Some(ref snap) = model.design.alias_snapshot {
            DesignAliases::compute_from_snapshot(&design_with_const, snap)
        } else {
            saved_aliases(&model.design, k_reg + 1).or_else(|| {
                DesignAliases::compute(&design_with_const, session.dataset(), &model.esample)
            })
        }
    };

    let uses_offset = active_offset.is_some() && target_nooffset.contains(&false);
    let plan_design = opts.plan_design(&design, &design);
    let mut checks = vec![LogCheck::default(); items.len()];
    let mut is_checked = !opts.checks_expression();
    let offset = |k: usize, obs_idx: usize| -> f64 {
        if target_nooffset.get(k) == Some(&true) {
            0.0
        } else {
            smp.obs_offsets[obs_idx]
        }
    };
    // What `at()`, `atmeans` and the marginlist fix.
    let settle = |it: &MarginColumn| -> Result<SettledMargin, SessionError> {
        let mut fixed = at_envs_by_group[it.at.unwrap_or(0)][it.over_group_idx].clone();
        if let Some((deriv_key, _)) = &it.deriv {
            let deriv_var = deriv_key
                .split_once('.')
                .map_or(deriv_key.as_str(), |(_, v)| v);
            if matches!(fixed.get(deriv_var), Some(Cov::Balanced(_))) {
                fixed.remove(deriv_var);
            }
        }
        let shifts = opts.own_predict || opts.nochainrule && target_preds[it.pred_idx].1;
        refuse_lags(&fixed, &covariates, &it.fix_levels, it.deriv.as_ref())?;
        let moved = moved_lags(
            &fixed,
            &covariates,
            &it.fix_levels,
            it.deriv.as_ref(),
            deriv_terms,
            shifts,
        );
        let one_row = OneRow::of(
            &fixed,
            &covariates,
            &it.fix_levels,
            opts,
            function.as_ref(),
            uses_offset,
            session,
        );
        fix_lags(
            &mut fixed,
            &covariates,
            |v| factor_of(v).is_some(),
            &it.fix_levels,
            &moved.observed,
        );
        for (fv, lv) in &it.fix_levels {
            fixed.insert(fv.clone(), Cov::Value(*lv as f64));
        }
        settle_numbers(&mut fixed, &covariates, &it.fix_levels, it.deriv.as_ref());
        if shifts {
            refuse_shift(&fixed, it.deriv.as_ref(), None)?;
        }
        if let Some(function) = &function {
            function.hold_factors(&mut fixed, &it.fix_levels, one_row.used);
        }
        Ok(SettledMargin {
            fixed,
            moved,
            one_row,
        })
    };
    let outcomes = Ordered {
        is_logit: model.cmd == "ologit",
        norm: std_normal(),
        b: &model.b,
        k_reg,
        predictions: &target_preds,
        nooffset: &target_nooffset,
        offsets: &smp.obs_offsets,
    };
    let mean = |z: &[f64], wsum: f64| -> Vec<f64> { z.iter().map(|v| v / wsum).collect() };
    let mut bundled = bundled_margins(
        session.processors(),
        (&items, derivatives.len()),
        (opts, deriv_kind, &pred_is_xb),
        &smp,
        &plan_design,
        (&outcomes, beta),
        settle,
        |sums, is_contrast| {
            let of = |z: &Vec<f64>| {
                let with_constant = [&z[..], &[sums.wsum]].concat();
                (estimability.as_ref())
                    .map_or(0.0, |check| check.reldif(&mean(&with_constant, sums.wsum)))
            };
            let reldif = of(&sums.z1);
            match is_contrast {
                true => reldif.max(of(&sums.z0)),
                false => reldif,
            }
        },
    );
    // Of the last margin.
    let mut is_one_row = false;
    for (ci, it) in items.iter().enumerate() {
        if it.is_base && !opts.continuous {
            continue;
        }
        if let Some(sums) = bundled[ci].take() {
            is_one_row = sums.one_row.used;
            checks[ci] = sums.log_check;
            match sums.settle(estim_tol)? {
                Some(margin) => (est[ci], jac[ci]) = margin,
                None => nonestimable[ci] = true,
            }
            continue;
        }
        let SettledMargin {
            fixed,
            moved,
            one_row,
        } = settle(it)?;
        is_one_row = one_row.used;
        let mut sum = 0.0_f64;
        let mut wsum = 0.0_f64;
        let mut jsum = vec![0.0_f64; p_total];
        let mut z1 = vec![0.0_f64; k_reg + 1];
        let mut z0 = vec![0.0_f64; k_reg + 1];
        let mut is_factor_contrast = false;
        let mut log_check = LogCheck::new(
            pred_is_xb.get(it.pred_idx) == Some(&true) && !opts.own_predict,
            function.is_some(),
            matches!(it.deriv, Some((_, None))),
            opts.counts_rows(&one_row),
        );
        let eval_ordered_y = |c: &[f64], k: usize, obs_idx: usize| -> (f64, Vec<f64>) {
            let (oi, item_xb) = target_preds[k];
            let eta = dot(c, beta) + offset(k, obs_idx);
            let mut yj = vec![0.0_f64; p_total];
            if item_xb {
                yj[..k_reg].copy_from_slice(&c[..k_reg]);
                (eta, yj)
            } else {
                let [upper, lower] = outcomes.ends(oi, eta);
                let g1 = lower.pdf - upper.pdf;
                for k in 0..k_reg {
                    yj[k] = g1 * c[k];
                }
                if oi < n_cut {
                    yj[k_reg + oi] = upper.pdf;
                }
                if oi > 0 {
                    yj[k_reg + oi - 1] = -lower.pdf;
                }
                (upper.cdf - lower.cdf, yj)
            }
        };
        let value_in = |plan: &DesignPlan, row: (usize, bool)| -> Result<Jet, SessionError> {
            let prediction = |k: usize| Jet::value(eval_ordered_y(&plan.active, k, row.0));
            match &function {
                Some(f) => f.jet(session, &model.b, (plan, k_reg), row, prediction),
                None => Ok(prediction(it.pred_idx)),
            }
        };
        let value_at = |plan: &DesignPlan, obs_idx| value_in(plan, (obs_idx, one_row.used));
        if let (false, Some(function)) = (is_checked, &function) {
            is_checked = true;
            let rows = smp.group_obs_indices.iter().flatten().copied();
            let value = |plan: &DesignPlan, obs| value_in(plan, (obs, false));
            function.check_sample(&plan_design, &smp.observed, rows, value)?;
        }
        let (mut plan1, mut plan0) = deriv_plans(
            &plan_design,
            &smp.observed,
            &fixed,
            it.deriv.as_ref(),
            &moved,
        );
        for &obs_idx in &smp.group_obs_indices[it.over_group_idx] {
            let obs = smp.observed.row(obs_idx);
            plan1.load(obs);
            let w = smp.obs_weights[obs_idx];
            wsum += w;
            match &it.deriv {
                None => {
                    add_scaled(&mut z1[..k_reg], &plan1.raw, w);
                    z1[k_reg] += w;
                    let jet = value_at(&plan1, obs_idx)?;
                    if !log_check.usable(&[&jet], w) {
                        continue;
                    }
                    sum += w * jet.y;
                    add_scaled(&mut jsum, &jet.y_b, w);
                }
                Some((_, None)) => {
                    add_scaled(&mut z1[..k_reg], &plan1.raw, w);
                    z1[k_reg] += w;
                    let (c, d) = (plan1.active.as_slice(), plan1.deriv.as_slice());
                    let xv = plan1.x;
                    let eta_x = dot(d, beta);
                    let slope_of = |k: usize| {
                        let (oi, item_xb) = target_preds[k];
                        if item_xb {
                            let mut dj = vec![0.0_f64; p_total];
                            dj[..k_reg].copy_from_slice(&d[..k_reg]);
                            return (eta_x, dj);
                        }
                        let eta = dot(c, beta) + offset(k, obs_idx);
                        let [upper, lower] = outcomes.ends(oi, eta);
                        let g1 = lower.pdf - upper.pdf;
                        let g2 = upper.dpdf - lower.dpdf;
                        let mut dj = vec![0.0_f64; p_total];
                        for k in 0..k_reg {
                            dj[k] = g2 * eta_x * c[k] + g1 * d[k];
                        }
                        if oi < n_cut {
                            dj[k_reg + oi] = -upper.dpdf * eta_x;
                        }
                        if oi > 0 {
                            dj[k_reg + oi - 1] = lower.dpdf * eta_x;
                        }
                        (g1 * eta_x, dj)
                    };
                    let prediction = |k: usize| {
                        let (slope, slope_b) = slope_of(k);
                        Jet {
                            slope,
                            slope_b,
                            ..Jet::value(eval_ordered_y(c, k, obs_idx))
                        }
                    };
                    let jet = match &function {
                        Some(f) => {
                            let row = (obs_idx, one_row.used);
                            f.jet(session, &model.b, (&plan1, k_reg), row, prediction)?
                        }
                        None => prediction(it.pred_idx),
                    };
                    if !log_check.usable(&[&jet], w) {
                        continue;
                    }
                    accumulate_deriv_kind(
                        deriv_kind.unwrap_or(DerivKind::Dydx),
                        w,
                        xv,
                        jet.y,
                        &jet.y_b,
                        jet.slope,
                        &jet.slope_b,
                        &mut sum,
                        &mut jsum,
                        &mut log_check,
                    );
                }
                Some((_, Some(_))) => {
                    is_factor_contrast = true;
                    let plan0 = plan0.as_mut().expect("a contrast has a base plan");
                    plan0.load(obs);
                    add_scaled(&mut z1[..k_reg], &plan1.raw, w);
                    add_scaled(&mut z0[..k_reg], &plan0.raw, w);
                    z1[k_reg] += w;
                    z0[k_reg] += w;
                    let (jet1, jet0) = (value_at(&plan1, obs_idx)?, value_at(plan0, obs_idx)?);
                    if !log_check.usable(&[&jet1, &jet0], w) {
                        continue;
                    }
                    let (y1, j1, y0, j0) = (jet1.y, jet1.y_b, jet0.y, jet0.y_b);
                    match deriv_kind.unwrap_or(DerivKind::Dydx) {
                        DerivKind::Eydx => {
                            if !log_check.contrast(y1, y0) {
                                continue;
                            }
                            sum += w * (y1.ln() - y0.ln());
                            for k in 0..p_total {
                                jsum[k] += w * (j1[k] / y1 - j0[k] / y0);
                            }
                        }
                        _ => {
                            sum += w * (y1 - y0);
                            for k in 0..p_total {
                                jsum[k] += w * (j1[k] - j0[k]);
                            }
                        }
                    }
                }
            }
        }
        let mut reldif = 0.0;
        if let Some(check) = &estimability
            && wsum > 0.0
        {
            reldif = check.reldif(&mean(&z1, wsum));
            if is_factor_contrast {
                reldif = reldif.max(check.reldif(&mean(&z0, wsum)));
            }
        }
        checks[ci] = log_check;
        let sums = MarginSums {
            sum,
            wsum,
            jsum,
            is_contrast: is_factor_contrast,
            reldif,
            log_check,
            one_row,
        };
        match sums.settle(estim_tol)? {
            Some(margin) => (est[ci], jac[ci]) = margin,
            None => nonestimable[ci] = true,
        }
    }

    // Black-box Stata 19.5: `r(_N)` and `r(Jacobian)` cover the grid of the plain run, whatever
    // the run compares.
    let cells: Vec<MarginCell<'_>> = items.iter().map(MarginColumn::cell).collect();
    let env_of = |cell: &MarginCell<'_>| &at_envs_by_group[cell.at][cell.over];
    let is_constant =
        |cell: &MarginCell<'_>| !uses_offset && cell.is_constant(opts, &covariates, env_of(cell));
    let constant = cells.last().is_some_and(is_constant);
    let counts = multi_eq_counts(model, &smp, opts, &cells, (&nonestimable, &checks));
    let named_c1 = |cell: &MarginCell<'_>| n_pred == 1 && is_constant(cell);
    let n_mat = cell_counts(named_c1, &cells, |ci| counts[ci]);
    let jac_mat = matrix(
        cells.iter().map(|c| c.stripe.clone()).collect(),
        model.stripes.clone(),
        jac.iter().flatten().copied().collect(),
    );
    let order = listed_margins(compares, &cells, ml_terms.len());
    let grid = PlainGrid::new(order, &cells, &est, &jac, &nonestimable, opts.nose);
    reorder(&mut items, &grid.order);
    reorder(&mut est, &grid.order);
    reorder(&mut jac, &grid.order);
    reorder(&mut nonestimable, &grid.order);
    let pre_contrast_stripes: Vec<(String, String)> =
        items.iter().map(|it| it.stripe.clone()).collect();
    let contrast_applied = apply_margins_contrasts(
        session,
        &contrast_meta(&items),
        &pre_contrast_stripes,
        &est,
        &jac,
        &nonestimable,
        None,
        &smp.over_groups,
        n_pred,
        n_at,
        &contrast_vars,
        &ml_factors,
        &|var: &str| level_counts(&smp.observed, &smp.obs_weights, constant, var),
        opts.contrast.as_ref(),
    )?;
    let is_contrast_active = contrast_applied.is_some();
    let mut contrast_bases: ContrastBases = HashMap::new();
    let mut contrast_operators = false;
    let mut contrast_l_matrix: Option<StataMatrix> = None;
    let mut contrast_wald_groups: Vec<WaldGroup> = Vec::new();
    if let Some(ca) = contrast_applied {
        items = contrast_columns(ca.items, ca.stripes, at_active);
        est = ca.est;
        jac = ca.jac;
        nonestimable = ca.nonestimable;
        contrast_bases = ca.contrast_bases;
        contrast_operators = ca.operators;
        contrast_l_matrix = Some(grid.widen(ca.l_matrix));
        contrast_wald_groups = ca.wald_groups;
    }
    let plain_stripes: Vec<(String, String)> = items.iter().map(|it| it.stripe.clone()).collect();
    let m = plain_stripes.len();
    let pwcompare = pwcompare_applies(
        opts,
        !ml_terms.is_empty(),
        smp.over_groups.len(),
        items.iter().map(|it| (&it.deriv, it.term_idx)),
    )?;

    let v = match opts.nose {
        true => vec![0.0; m * m],
        false => delta_variance(session.processors(), &jac, &model.v),
    };

    let level = opts
        .level
        .unwrap_or_else(|| crate::runtime::ado_spine::confidence_level(session));
    check_survey_df_r(e, opts.nose)?;
    let model_df_r = e.get_scalar("df_r").and_then(|s| match s {
        StataScalar::Float(d) if d.is_finite() && *d > 0.0 => Some(*d),
        _ => None,
    });
    // Black-box Stata 19.5: `svy` results keep the design degrees of freedom.
    let is_svy = e.get_macro("prefix").is_some_and(|p| p == "svy");
    let is_xb = !pred_is_xb.is_empty() && pred_is_xb.iter().all(|xb| *xb);
    let df_r = match opts.df {
        DfOption::Finite(d) if !is_svy || opts.nose => Some(d),
        DfOption::ForceNormal if !is_svy || opts.nose => None,
        _ => model_df_r
            .filter(|_| is_svy && !opts.nose || session.version_num() >= 13.0)
            .filter(|_| !(is_svy && opts.nose) || is_xb && opts.function.is_none()),
    };
    let use_t = df_r.is_some();
    let marks_omitted = !(is_contrast_active || pwcompare || opts.nose);
    let levels = TableLevels::new(
        opts,
        is_contrast_active,
        pwcompare,
        contrast_operators,
        level,
        crate::runtime::ado_spine::confidence_level(session),
    );
    let cells: Vec<_> = items.iter().map(MarginColumn::cell).collect();
    let margins = Margins {
        grid: Some(&grid),
        stripes: &plain_stripes,
        est: &est,
        v: &v,
        nonestimable: &nonestimable,
        use_t,
        df_r,
    };
    let mut tables = run_tables(
        &margins,
        comparison_keys(&cells, !is_contrast_active),
        opts,
        pwcompare,
        &levels,
        marks_omitted,
    )?;
    let r_cmd = if pwcompare {
        "pwcompare"
    } else if is_contrast_active {
        "contrast"
    } else {
        "margins"
    };
    let title = margins_title(
        &covariates,
        &|v: &str| factor_names.iter().any(|f| f == v),
        &at_points,
        &ml_terms,
        &items
            .iter()
            .filter_map(|it| it.deriv.as_ref().map(|(v, _)| v.as_str()))
            .collect::<Vec<_>>(),
        r_cmd,
        opts,
    );
    let predict_exprs = outcome_expressions(opts, &cats)?;
    let expression = match (&opts.expression, predict_exprs.as_slice()) {
        (Some(text), _) | (None, [text]) => text.clone(),
        _ => "predict()".to_string(),
    };
    let predict_labels: Vec<String> = target_preds
        .iter()
        .filter(|_| function.is_none())
        .map(|&(oi, is_xb)| {
            if is_xb {
                "Linear prediction (cutpoints excluded)".to_string()
            } else {
                format!("Pr({}=={})", model.depvar, fmt_g(cats[oi]))
            }
        })
        .collect();

    let (r_at, atstats) = build_at_matrix_and_stats(
        &design,
        &covariates,
        &factors,
        &at_points,
        &at_opt_indices,
        &at_envs_by_group,
        &smp.over_groups,
        at_active,
        opts,
    );
    let mut scalars = BTreeMap::new();
    insert_run_counts(
        &mut scalars,
        opts,
        &model.cmd,
        [smp.over_groups.len(), ml_terms.len()],
        &pred_is_xb,
        |i| target_preds[i].1,
    );
    scalars.insert("numeric".to_string(), StataScalar::from_f64(0.0));
    scalars.insert("N".to_string(), StataScalar::Float(smp.n_obs as f64));
    if let Some(d) = df_r {
        scalars.insert("df_r".to_string(), StataScalar::from_f64(d));
    }
    if let Some(ns) = smp.n_sub {
        scalars.insert("N_sub".to_string(), StataScalar::Float(ns as f64));
    }
    let k_at = if at_active { opts.at.len().max(1) } else { 0 };
    scalars.insert("k_at".to_string(), StataScalar::Float(k_at as f64));

    let mut macros = BTreeMap::new();
    macros.insert("cmdline".to_string(), format!("margins {}", rest.trim()));
    macros.insert("title".to_string(), title.clone());
    macros.insert("emptycells".to_string(), opts.emptycells().to_string());
    macros.insert("expression".to_string(), expression.clone());
    insert_prediction_macros(&mut macros, &predict_labels, &predict_exprs);
    macros.insert("est_cmd".to_string(), model.cmd.clone());
    macros.insert("est_depvar".to_string(), model.depvar.clone());
    for name in ["vce", "vcetype"] {
        if let Some(value) = e.get_macro(name) {
            macros.insert(format!("model_{name}"), value.to_string());
        }
    }
    if !opts.nose {
        macros.insert("vce".to_string(), "delta".to_string());
        macros.insert("vcetype".to_string(), "Delta-method".to_string());
    }
    if !opts.over.is_empty() {
        for name in ["over", "by"] {
            macros.insert(name.to_string(), opts.over.join(" "));
        }
    }
    for (i, words) in atstats.iter().enumerate() {
        macros.insert(format!("atstats{}", i + 1), words.clone());
    }
    insert_derivative_macros(&mut macros, opts, &derivatives);
    let mut r = crate::session::ReturnStore::default();
    (r.scalars, r.macros) = (scalars.into(), macros);
    r.set_matrix("Jacobian", jac_mat);
    r.set_matrix("_N", n_mat);
    if at_active {
        r.set_matrix("at", r_at.clone());
    }
    let is_factor =
        |term: &DydxTerm| matches!(term, DydxTerm::Factor { levels, .. } if levels.len() > 1);
    let results = RunResults {
        opts,
        model,
        margins,
        tables: &mut tables,
        rows: &smp.rows,
        posted_sample: smp.posted_sample,
        is_balanced: pwcompare
            && is_balanced(
                (&smp.observed, &smp.obs_weights),
                &cells,
                &smp.over_groups,
                is_one_row,
            ),
        contrasts: contrast_l_matrix.map(|l_matrix| (contrast_wald_groups, l_matrix)),
        has_operators: contrast_operators,
        r,
        has_factor_derivative: deriv_terms.iter().any(is_factor),
        level,
    };
    results.publish(session)?;
    {
        let over_vars: Vec<String> = opts
            .over
            .iter()
            .filter(|v| !v.is_empty())
            .cloned()
            .collect();
        let run = MarginsSave {
            opts: opts.clone(),
            cmd: r_cmd,
            title,
            expression,
            predict_label: (predict_labels.len() == 1).then(|| predict_labels[0].clone()),
            pred_vlab_entries: if predict_labels.len() > 1 {
                predict_exprs
            } else {
                Vec::new()
            },
            columns: items,
            table: tables.table,
            pw: tables.pairs,
            r_at,
            covariates,
            factor_names,
            at_points,
            at_opt_indices,
            at_active,
            ml_terms,
            over_vars,
            over_groups: smp.over_groups,
            contrast_bases,
            use_t,
            df_r,
            level,
            limits_level: levels.saved,
        };
        finish_run(session, run)?;
    }
    Ok(())
}

/// Standalone `margins` after `mlogit`: softmax probabilities `p_j = exp(eta_j) / sum_l exp(eta_l)`
/// or `predict(xb outcome(#))` with exact analytical Delta-method Jacobian wrt all outcome equations.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn exec_mlogit_margins(
    session: &mut StataSession,
    rest: &str,
    model: &EstimationResult,
    e: &crate::session::ReturnStore,
    opts: &MarginsOptions,
    marginlist_text: &str,
    if_expr: Option<&str>,
    in_range: Option<&crate::commands::InRange>,
) -> Result<(), SessionError> {
    let is_mprobit = model.cmd == "mprobit";
    let normal = is_mprobit.then(|| {
        let intpts = e
            .get_scalar("k_points")
            .and_then(scalar_f64)
            .map(|v| v.round() as usize)
            .filter(|&k| k >= 2)
            .unwrap_or(15);
        let probitparam = e
            .get_scalar("probitparam")
            .and_then(scalar_f64)
            .is_some_and(|v| v != 0.0);
        let scale = if probitparam {
            std::f64::consts::SQRT_2
        } else {
            1.0
        };
        let (z, w) = crate::estimation::heavy_math::gauss_hermite_normal(intpts);
        (scale, z, w)
    });
    let out_mat = e
        .get_matrix("out")
        .or_else(|| e.get_matrix("outcomes"))
        .ok_or_else(|| SessionError::runtime(322, format!("e(out) not found for {}", model.cmd)))?;
    let outs: Vec<f64> = out_mat
        .values
        .iter()
        .filter_map(|c| match c {
            MatrixCell::Finite(v) => Some(*v),
            _ => None,
        })
        .collect();
    let n_out = outs.len();
    let p_total = model.b.len();
    let mut distinct_eqs: Vec<&str> = Vec::new();
    for (eq, _) in &model.stripes {
        if !distinct_eqs.contains(&eq.as_str()) {
            distinct_eqs.push(eq.as_str());
        }
    }
    let eq_count = distinct_eqs.len();
    let legacy_no_base = eq_count + 1 == n_out;
    if n_out < 2
        || eq_count == 0
        || (!legacy_no_base && eq_count != n_out)
        || !p_total.is_multiple_of(eq_count)
    {
        return Err(SessionError::runtime(
            459,
            "mlogit e(b) layout does not match outcome count",
        ));
    }
    let kx = p_total / eq_count;
    let base_idx = e
        .get_scalar("ibaseout")
        .or_else(|| e.get_scalar("ibasecat"))
        .and_then(scalar_f64)
        .map(|v| (v.round() as usize).saturating_sub(1))
        .unwrap_or(0)
        .min(n_out - 1);
    let eq_slot_for = |j: usize| -> Option<usize> {
        if !legacy_no_base {
            Some(j)
        } else if j == base_idx {
            None
        } else if j < base_idx {
            Some(j)
        } else {
            Some(j - 1)
        }
    };

    let ref_eq_slot = (0..n_out)
        .find(|&j| j != base_idx)
        .and_then(eq_slot_for)
        .unwrap_or(0);
    if model.design.columns.len() != p_total {
        return Err(SessionError::runtime(
            459,
            "mlogit design columns do not match e(b)",
        ));
    }
    let mut eq_design = model.design.clone();
    eq_design.columns = model.design.columns[ref_eq_slot * kx..(ref_eq_slot + 1) * kx]
        .iter()
        .map(|c| {
            let mut c2 = c.clone();
            c2.stripe.0.clear();
            c2
        })
        .collect();

    let marked_design = mark_numbers(Cow::Borrowed(&eq_design), &eq_design);
    let covariates = referenced_vars(&marked_design);
    let ts_terms: Vec<String> = covariates
        .iter()
        .filter(|v| v.contains('.'))
        .cloned()
        .collect();
    if !ts_terms.is_empty() {
        crate::dataset::ts_ops::materialize_ts_columns(session, &ts_terms)?;
    }
    let factors = factor_info(&eq_design);
    let factor_names: Vec<String> = factors.iter().map(|(v, _, _)| v.clone()).collect();
    let factor_of = |name: &str| factors.iter().find(|(v, _, _)| v == name);

    let smp = prepare_multi_eq_sample(
        session,
        model,
        e,
        opts,
        &covariates,
        &None,
        if_expr,
        in_range,
        true,
    )?;

    let eqnames_str = e
        .get_macro("eqnames")
        .or_else(|| e.get_macro("outeqs"))
        .unwrap_or("");
    let eqnames: Vec<&str> = eqnames_str.split_whitespace().collect();
    let depvar_vlab = session
        .dataset()
        .variable(&model.depvar)
        .and_then(|v| v.value_label_name.as_deref())
        .and_then(|ln| session.dataset().value_labels().get(ln));
    let resolve_mlogit_outcome = |out_spec: &str| -> Result<usize, SessionError> {
        let mut s = out_spec.trim();
        if let Some(inner) = s
            .strip_prefix("`\"")
            .and_then(|t| t.strip_suffix("\"'"))
            .or_else(|| s.strip_prefix('"').and_then(|t| t.strip_suffix('"')))
        {
            s = inner.trim();
        }
        let miss_rc = 303;
        if s.is_empty() && !legacy_no_base {
            return Ok(0);
        }
        if let Some(num) = s.strip_prefix('#') {
            let num_t = num.trim();
            let k = num_t.parse::<usize>().ok().and_then(|v| v.checked_sub(1));
            if legacy_no_base {
                // Black-box Stata 19.5: under legacy `version < 11: mlogit`, `e(b)` omits the base
                // equation, so `outcome(#k)` indexes the `K - 1` non-base equations and `#K` is r(303).
                return k
                    .and_then(|pos| (0..n_out).filter(|&j| j != base_idx).nth(pos))
                    .ok_or_else(|| {
                        SessionError::runtime(303, format!("outcome({out_spec}) not found"))
                    });
            }
            // Black-box Stata 19.5: leading-zero `#01` on modern `mlogit` returns r(303) when
            // that equation is not the base outcome.
            if num_t.len() > 1 && num_t.starts_with('0') && k != Some(base_idx) {
                return Err(SessionError::runtime(
                    miss_rc,
                    format!("outcome({out_spec}) not found"),
                ));
            }
            return k.filter(|&idx| idx < n_out).ok_or_else(|| {
                SessionError::runtime(miss_rc, format!("outcome({out_spec}) not found"))
            });
        }
        if let Ok(val) = s.parse::<f64>() {
            return outs
                .iter()
                .position(|&c| (c - val).abs() < 1e-9)
                .ok_or_else(|| {
                    SessionError::runtime(miss_rc, format!("outcome({out_spec}) not found"))
                });
        }
        if legacy_no_base {
            if let Some(idx) = eqnames
                .iter()
                .position(|&nm| nm == s)
                .and_then(|pos| (0..n_out).filter(|&j| j != base_idx).nth(pos))
            {
                return Ok(idx);
            }
            // Fallback: value label on depvar resolves all outcomes under legacy `version < 11: mlogit`.
            if let Some(vlab) = depvar_vlab
                && let Some(idx) = outs.iter().position(|&c| {
                    c.fract() == 0.0 && vlab.get(&(c as i32)).is_some_and(|l| l == s)
                })
            {
                return Ok(idx);
            }
        } else if let Some(idx) = eqnames.iter().position(|&nm| nm == s) {
            return Ok(idx);
        }
        Err(SessionError::runtime(
            303,
            format!("outcome({out_spec}) not found"),
        ))
    };
    let mut pred_is_xb: Vec<bool> = Vec::new();
    let target_preds: Vec<(usize, bool)> = if !opts.predict_specs.is_empty() {
        let normalized_preds = normalize_predict_specs(opts, false)?;
        let mut specs_out = Vec::with_capacity(normalized_preds.len());
        for spec in &normalized_preds {
            if spec.nooffset {
                return Err(SessionError::runtime(
                    198,
                    "option nooffset not allowed in predict()",
                ));
            }
            let st_opt = &spec.stat;
            let out_opt = &spec.outcome;
            if st_opt
                .as_deref()
                .is_some_and(|s| !matches!(s, "pr" | "p" | "xb"))
            {
                return Err(SessionError::runtime(
                    198,
                    format!(
                        "option {} not allowed in predict()",
                        st_opt.as_deref().unwrap_or("")
                    ),
                ));
            }
            let item_xb = st_opt.as_deref() == Some("xb");
            if let Some(out_spec) = out_opt {
                specs_out.push((resolve_mlogit_outcome(out_spec)?, item_xb));
            } else if st_opt.is_none() && !spec.is_whitespace_default {
                // Black-box Stata 19.5: truly empty `predict()` expands across all outcomes
                // (`1bn._predict .. K._predict`), even when followed by `predict(pr)`/`predict(xb)`.
                for oi in 0..n_out {
                    specs_out.push((oi, false));
                }
            } else if legacy_no_base {
                // Black-box Stata 19.5: under legacy `version < 11: mlogit`, `predict(pr)`
                // without `outcome()` is r(102) and `predict(xb)` without `outcome()` is r(198).
                if item_xb {
                    return Err(SessionError::runtime(
                        198,
                        "predict(xb) requires outcome() after legacy mlogit",
                    ));
                }
                return Err(SessionError::runtime(
                    102,
                    "predict(outcome()) required after legacy mlogit",
                ));
            } else if item_xb {
                // Black-box Stata 19.5: `margins, predict(xb)` after `mlogit` without `outcome()`
                // defaults to equation #1 (index 0, even when outcome #1 is the base outcome).
                specs_out.push((0, true));
            } else {
                // Black-box Stata 19.5: explicit `margins, predict(pr)` or whitespace `predict( )`
                // after `mlogit` predicts outcome #1 (`_cons`), whereas `margins` with no
                // `predict()` or truly empty `predict()` expands across all outcomes.
                specs_out.push((0, false));
            }
            pred_is_xb.resize(specs_out.len(), item_xb && spec.is_plain_xb());
        }
        specs_out
    } else if legacy_no_base {
        // Black-box Stata 19.5: `margins` after legacy `version < 11: mlogit` without explicit
        // `predict(outcome(...))` returns r(102) ("default prediction requires outcome()").
        return Err(SessionError::runtime(
            102,
            "predict(outcome()) required after legacy mlogit",
        ));
    } else {
        (0..n_out).map(|oi| (oi, false)).collect()
    };
    pred_is_xb.resize(target_preds.len(), false);
    let function = match opts.function.clone() {
        Some(mut function) => {
            function.read_data(session, &smp.rows)?;
            pred_is_xb.clear();
            Some(function)
        }
        None => None,
    };
    let n_pred = opts.count_predictions(target_preds.len());

    let mut at_points: Vec<AtPoint> = Vec::new();
    let mut at_opt_indices: Vec<usize> = Vec::new();
    for (opt_idx, spec) in opts.at.iter().enumerate() {
        if spec.trim().eq_ignore_ascii_case("means") || spec.trim() == "(mean) _all" {
            at_points.push(
                covariates
                    .iter()
                    .map(|c| (c.clone(), AtSetting::Stat(AtStat::Mean)))
                    .collect(),
            );
            at_opt_indices.push(opt_idx + 1);
        } else {
            let pts = parse_at_spec(spec, &covariates, &factor_names)?;
            at_opt_indices.extend(std::iter::repeat_n(opt_idx + 1, pts.len()));
            at_points.extend(pts);
        }
    }
    check_factor_settings(&eq_design, &factors, &at_points)?;
    let over_vars_mlogit: Vec<String> = opts
        .over
        .iter()
        .filter(|v| !v.is_empty())
        .cloned()
        .collect();
    let n_at = at_points.len().max(1);
    let listed: Vec<(String, Vec<i64>, i64)> = factors
        .iter()
        .map(|(var, _, base)| (var.clone(), factor_eb_levels(&eq_design, var), *base))
        .collect();
    let at_envs_by_group: Vec<Vec<HashMap<String, Cov>>> = (0..n_at)
        .map(|ai| {
            let pt_opt = at_points.get(ai);
            smp.group_obs_indices
                .iter()
                .map(|g_rows| {
                    build_multi_eq_at_env(
                        pt_opt,
                        opts.atmeans,
                        opts.asbalanced,
                        &over_vars_mlogit,
                        &covariates,
                        &listed,
                        &smp.observed,
                        &smp.obs_weights,
                        smp.has_weights,
                        g_rows,
                    )
                })
                .collect()
        })
        .collect();

    let parsed_ml =
        parse_and_resolve_marginlist(session, marginlist_text, &factors, &over_vars_mlogit)?;
    let mut contrast_vars = parsed_ml.contrast_vars;
    let mut ml_factors = parsed_ml.factors;
    let compares = settle_contrast_operators(
        parsed_ml.operators,
        opts,
        n_at,
        &smp.over_groups,
        n_pred,
        &mut contrast_vars,
        &mut ml_factors,
    )?;
    let resolved_ml_terms = parsed_ml.terms;
    let ml_terms: Vec<MlTerm> =
        materialize_ml_terms(resolved_ml_terms, &contrast_vars, &ml_factors, |v| {
            observed_levels(&smp.observed, v)
        });
    let mut ml_groups: Vec<Vec<MlGroupEntry>> = if ml_terms.is_empty() {
        vec![vec![(Vec::new(), None)]]
    } else {
        ml_terms
            .iter()
            .map(|t| {
                t.combos
                    .iter()
                    .map(|(fix, s)| (fix.clone(), Some(s.clone())))
                    .collect()
            })
            .collect()
    };
    if opts.grand && !ml_terms.is_empty() {
        ml_groups.push(vec![(Vec::new(), None)]);
    }

    let (deriv_kind, dydx_terms): (Option<DerivKind>, Option<Vec<DydxTerm>>) = match &opts.deriv {
        None => (None, None),
        Some((kind, raw_spec)) => {
            let parsed = parse_dydx(session.dataset(), &marked_design, raw_spec)?;
            if matches!(kind, DerivKind::Eyex | DerivKind::Dyex)
                && parsed.iter().any(|t| matches!(t, DydxTerm::Factor { .. }))
            {
                return Err(SessionError::runtime(
                    198,
                    "factor variables may not be specified in eyex() or dyex()",
                ));
            }
            (Some(*kind), Some(parsed))
        }
    };
    let mut opts = opts.clone();
    let deriv_terms = dydx_terms.as_deref().unwrap_or_default();
    let derivatives = resolve_derivatives(&mut opts, deriv_terms, &ml_terms)?;
    let opts = &opts;
    let at_active = at_pattern_active(
        opts,
        &at_points,
        &covariates,
        &factor_names,
        &ml_terms,
        deriv_terms,
    );
    let mut items = margin_grid(
        &derivatives,
        n_pred,
        n_at,
        &over_group_stripes(&smp.over_groups),
        &ml_groups,
        at_active,
    )?;

    let slots = (0..n_out).map(|j| eq_slot_for(j).filter(|_| j != base_idx));
    let outcomes = Multinomial {
        b: &model.b,
        kx,
        equations: slots.collect(),
        predictions: &target_preds,
        normal,
    };
    // The linear predictions of all outcomes. That of the base outcome is 0.
    let eval_etas = |c: &[f64]| -> Vec<f64> {
        let of_slot = |slot: usize| dot(c, &model.b[slot * kx..(slot + 1) * kx]);
        let slots = outcomes.equations.iter();
        slots.map(|slot| slot.map_or(0.0, of_slot)).collect()
    };

    let eval_mlogit_y = |c: &[f64], a: usize, item_xb: bool| -> (f64, Vec<f64>) {
        let mut yj = vec![0.0_f64; p_total];
        if item_xb {
            let Some(slot) = outcomes.equations[a] else {
                return (0.0, yj);
            };
            let of_slot = slot * kx..(slot + 1) * kx;
            let eta = dot(c, &model.b[of_slot.clone()]);
            yj[of_slot].copy_from_slice(&c[..kx]);
            return (eta, yj);
        }
        let of_outcome = outcomes.outcome(a, &eval_etas(c), None);
        for (slot, first) in outcomes.equations.iter().zip(&of_outcome.first) {
            if let Some(slot) = slot {
                for (yj, c) in yj[slot * kx..].iter_mut().zip(&c[..kx]) {
                    *yj = first * c;
                }
            }
        }
        (of_outcome.y, yj)
    };

    let mut est = vec![0.0_f64; items.len()];
    let mut jac = vec![vec![0.0_f64; p_total]; items.len()];
    let mut nonestimable = vec![false; items.len()];
    let estim_tol = opts.estimtolerance.unwrap_or(DEFAULT_ESTIMTOLERANCE);
    let estimability = if opts.skips_estimability() || !has_factor_term(&eq_design.columns) {
        None
    } else if let Some(ref snap) = model.design.alias_snapshot {
        crate::estimation::estimability::DesignAliases::compute_from_snapshot(&eq_design, snap)
    } else if let Some(saved) = saved_aliases(&model.design, kx) {
        Some(saved)
    } else {
        let alias_w = crate::estimation::estimability::capture_weights_for_estimation(
            session,
            &model.cmd,
            model.macros.get("wtype").map(String::as_str),
            model.macros.get("wexp").map(String::as_str),
        );
        crate::estimation::estimability::DesignAliases::compute_weighted(
            &eq_design,
            session.dataset(),
            &model.esample,
            alias_w.as_deref().map(Vec::as_slice),
        )
    };

    let plan_design = opts.plan_design(&eq_design, &eq_design);
    let mut checks = vec![LogCheck::default(); items.len()];
    let mut is_checked = !opts.checks_expression();
    // What `at()`, `atmeans` and the marginlist fix.
    let settle = |it: &MarginColumn| -> Result<SettledMargin, SessionError> {
        let mut fixed = at_envs_by_group[it.at.unwrap_or(0)][it.over_group_idx].clone();
        if let Some((deriv_key, _)) = &it.deriv {
            let deriv_var = deriv_key
                .split_once('.')
                .map_or(deriv_key.as_str(), |(_, v)| v);
            if matches!(fixed.get(deriv_var), Some(Cov::Balanced(_))) {
                fixed.remove(deriv_var);
            }
        }
        // Black-box Stata 19.5: `mlogit` has the derivatives of its probabilities built in.
        let built_in = !is_mprobit && !target_preds[it.pred_idx].1;
        let shifts = opts.own_predict || opts.nochainrule && !built_in;
        refuse_lags(&fixed, &covariates, &it.fix_levels, it.deriv.as_ref())?;
        let moved = moved_lags(
            &fixed,
            &covariates,
            &it.fix_levels,
            it.deriv.as_ref(),
            deriv_terms,
            shifts,
        );
        let one_row = OneRow::of(
            &fixed,
            &covariates,
            &it.fix_levels,
            opts,
            function.as_ref(),
            false,
            session,
        );
        fix_lags(
            &mut fixed,
            &covariates,
            |v| factor_of(v).is_some(),
            &it.fix_levels,
            &moved.observed,
        );
        if one_row.lacks_lag && it.deriv.is_some() {
            return Err(SessionError::runtime(504, "matrix has missing values"));
        }
        for (fv, lv) in &it.fix_levels {
            fixed.insert(fv.clone(), Cov::Value(*lv as f64));
        }
        settle_numbers(&mut fixed, &covariates, &it.fix_levels, it.deriv.as_ref());
        if shifts {
            refuse_shift(&fixed, it.deriv.as_ref(), None)?;
        }
        if let Some(function) = &function {
            function.hold_factors(&mut fixed, &it.fix_levels, one_row.used);
        }
        Ok(SettledMargin {
            fixed,
            moved,
            one_row,
        })
    };
    let mean = |z: &[f64], wsum: f64| -> Vec<f64> { z.iter().map(|v| v / wsum).collect() };
    let mut bundled = bundled_margins(
        session.processors(),
        (&items, derivatives.len()),
        (opts, deriv_kind, &pred_is_xb),
        &smp,
        &plan_design,
        (&outcomes, &model.b[..kx]),
        settle,
        |sums, is_contrast| {
            let of = |z: &Vec<f64>| {
                (estimability.as_ref()).map_or(0.0, |check| check.reldif(&mean(z, sums.wsum)))
            };
            let reldif = of(&sums.z1);
            match is_contrast {
                true => reldif.max(of(&sums.z0)),
                false => reldif,
            }
        },
    );
    // Of the last margin.
    let mut is_one_row = false;
    for (ci, it) in items.iter().enumerate() {
        if it.is_base && !opts.continuous {
            continue;
        }
        if let Some(sums) = bundled[ci].take() {
            is_one_row = sums.one_row.used;
            checks[ci] = sums.log_check;
            match sums.settle(estim_tol)? {
                Some(margin) => (est[ci], jac[ci]) = margin,
                None => nonestimable[ci] = true,
            }
            continue;
        }
        let SettledMargin {
            fixed,
            moved,
            one_row,
        } = settle(it)?;
        is_one_row = one_row.used;
        let mut sum = 0.0_f64;
        let mut wsum = 0.0_f64;
        let mut jsum = vec![0.0_f64; p_total];
        let mut z1 = vec![0.0_f64; kx];
        let mut z0 = vec![0.0_f64; kx];
        let mut is_factor_contrast = false;
        let mut log_check = LogCheck::new(
            pred_is_xb.get(it.pred_idx) == Some(&true) && !opts.own_predict,
            function.is_some(),
            matches!(it.deriv, Some((_, None))),
            opts.counts_rows(&one_row),
        );
        let value_in = |plan: &DesignPlan, row: (usize, bool)| -> Result<Jet, SessionError> {
            let prediction = |k: usize| {
                let (a, item_xb) = target_preds[k];
                Jet::value(eval_mlogit_y(&plan.active, a, item_xb))
            };
            match &function {
                Some(f) => f.jet(session, &model.b, (plan, kx), row, prediction),
                None => Ok(prediction(it.pred_idx)),
            }
        };
        let value_at = |plan: &DesignPlan, obs_idx| value_in(plan, (obs_idx, one_row.used));
        if let (false, Some(function)) = (is_checked, &function) {
            is_checked = true;
            let rows = smp.group_obs_indices.iter().flatten().copied();
            let value = |plan: &DesignPlan, obs| value_in(plan, (obs, false));
            function.check_sample(&plan_design, &smp.observed, rows, value)?;
        }
        let (mut plan1, mut plan0) = deriv_plans(
            &plan_design,
            &smp.observed,
            &fixed,
            it.deriv.as_ref(),
            &moved,
        );
        for &obs_idx in &smp.group_obs_indices[it.over_group_idx] {
            let obs = smp.observed.row(obs_idx);
            plan1.load(obs);
            let w = smp.obs_weights[obs_idx];
            wsum += w;
            match &it.deriv {
                None => {
                    add_scaled(&mut z1, &plan1.raw, w);
                    let jet = value_at(&plan1, obs_idx)?;
                    if !log_check.usable(&[&jet], w) {
                        continue;
                    }
                    sum += w * jet.y;
                    add_scaled(&mut jsum, &jet.y_b, w);
                }
                Some((_, None)) => {
                    add_scaled(&mut z1, &plan1.raw, w);
                    let (c, d) = (plan1.active.as_slice(), plan1.deriv.as_slice());
                    let xv = plan1.x;
                    let slope_of = |a: usize, item_xb: bool| {
                        let mut dj = vec![0.0_f64; p_total];
                        let slopes = eval_etas(d);
                        if item_xb {
                            if let Some(slot) = outcomes.equations[a] {
                                dj[slot * kx..(slot + 1) * kx].copy_from_slice(&d[..kx]);
                            }
                            return (slopes[a], dj);
                        }
                        let of_outcome = outcomes.outcome(a, &eval_etas(c), Some(&slopes));
                        let by_eta = of_outcome.first.iter().zip(&of_outcome.second);
                        for (slot, (first, second)) in outcomes.equations.iter().zip(by_eta) {
                            if let Some(slot) = slot {
                                let of_row = d[..kx].iter().zip(&c[..kx]);
                                for (dj, (d, c)) in dj[slot * kx..].iter_mut().zip(of_row) {
                                    *dj = first * d + second * c;
                                }
                            }
                        }
                        (of_outcome.slope, dj)
                    };
                    let prediction = |k: usize| {
                        let (a, item_xb) = target_preds[k];
                        let (slope, slope_b) = slope_of(a, item_xb);
                        Jet {
                            slope,
                            slope_b,
                            ..Jet::value(eval_mlogit_y(c, a, item_xb))
                        }
                    };
                    let jet = match &function {
                        Some(f) => {
                            let row = (obs_idx, one_row.used);
                            f.jet(session, &model.b, (&plan1, kx), row, prediction)?
                        }
                        None => prediction(it.pred_idx),
                    };
                    if !log_check.usable(&[&jet], w) {
                        continue;
                    }
                    accumulate_deriv_kind(
                        deriv_kind.unwrap_or(DerivKind::Dydx),
                        w,
                        xv,
                        jet.y,
                        &jet.y_b,
                        jet.slope,
                        &jet.slope_b,
                        &mut sum,
                        &mut jsum,
                        &mut log_check,
                    );
                }
                Some((_, Some(_))) => {
                    is_factor_contrast = true;
                    let plan0 = plan0.as_mut().expect("a contrast has a base plan");
                    plan0.load(obs);
                    add_scaled(&mut z1, &plan1.raw, w);
                    add_scaled(&mut z0, &plan0.raw, w);
                    let (jet1, jet0) = (value_at(&plan1, obs_idx)?, value_at(plan0, obs_idx)?);
                    if !log_check.usable(&[&jet1, &jet0], w) {
                        continue;
                    }
                    let (y1, j1, y0, j0) = (jet1.y, jet1.y_b, jet0.y, jet0.y_b);
                    match deriv_kind.unwrap_or(DerivKind::Dydx) {
                        DerivKind::Eydx => {
                            if !log_check.contrast(y1, y0) {
                                continue;
                            }
                            sum += w * (y1.ln() - y0.ln());
                            for k in 0..p_total {
                                jsum[k] += w * (j1[k] / y1 - j0[k] / y0);
                            }
                        }
                        _ => {
                            sum += w * (y1 - y0);
                            for k in 0..p_total {
                                jsum[k] += w * (j1[k] - j0[k]);
                            }
                        }
                    }
                }
            }
        }
        let mut reldif = 0.0;
        if let Some(check) = &estimability
            && wsum > 0.0
        {
            reldif = check.reldif(&mean(&z1, wsum));
            if is_factor_contrast {
                reldif = reldif.max(check.reldif(&mean(&z0, wsum)));
            }
        }
        checks[ci] = log_check;
        let sums = MarginSums {
            sum,
            wsum,
            jsum,
            is_contrast: is_factor_contrast,
            reldif,
            log_check,
            one_row,
        };
        match sums.settle(estim_tol)? {
            Some(margin) => (est[ci], jac[ci]) = margin,
            None => nonestimable[ci] = true,
        }
    }

    // Black-box Stata 19.5: `r(_N)` and `r(Jacobian)` cover the grid of the plain run, whatever
    // the run compares.
    let cells: Vec<MarginCell<'_>> = items.iter().map(MarginColumn::cell).collect();
    let env_of = |cell: &MarginCell<'_>| &at_envs_by_group[cell.at][cell.over];
    let is_constant = |cell: &MarginCell<'_>| cell.is_constant(opts, &covariates, env_of(cell));
    let constant = cells.last().is_some_and(is_constant);
    let counts = multi_eq_counts(model, &smp, opts, &cells, (&nonestimable, &checks));
    let named_c1 = |cell: &MarginCell<'_>| n_pred == 1 && is_constant(cell);
    let n_mat = cell_counts(named_c1, &cells, |ci| counts[ci]);
    let jac_mat = matrix(
        cells.iter().map(|c| c.stripe.clone()).collect(),
        model.stripes.clone(),
        jac.iter().flatten().copied().collect(),
    );
    let order = listed_margins(compares, &cells, ml_terms.len());
    let grid = PlainGrid::new(order, &cells, &est, &jac, &nonestimable, opts.nose);
    reorder(&mut items, &grid.order);
    reorder(&mut est, &grid.order);
    reorder(&mut jac, &grid.order);
    reorder(&mut nonestimable, &grid.order);
    let pre_contrast_stripes: Vec<(String, String)> =
        items.iter().map(|it| it.stripe.clone()).collect();
    let contrast_applied = apply_margins_contrasts(
        session,
        &contrast_meta(&items),
        &pre_contrast_stripes,
        &est,
        &jac,
        &nonestimable,
        None,
        &smp.over_groups,
        n_pred,
        n_at,
        &contrast_vars,
        &ml_factors,
        &|var: &str| level_counts(&smp.observed, &smp.obs_weights, constant, var),
        opts.contrast.as_ref(),
    )?;
    let is_contrast_active = contrast_applied.is_some();
    let mut contrast_bases: ContrastBases = HashMap::new();
    let mut contrast_operators = false;
    let mut contrast_l_matrix: Option<StataMatrix> = None;
    let mut contrast_wald_groups: Vec<WaldGroup> = Vec::new();
    if let Some(ca) = contrast_applied {
        items = contrast_columns(ca.items, ca.stripes, at_active);
        est = ca.est;
        jac = ca.jac;
        nonestimable = ca.nonestimable;
        contrast_bases = ca.contrast_bases;
        contrast_operators = ca.operators;
        contrast_l_matrix = Some(grid.widen(ca.l_matrix));
        contrast_wald_groups = ca.wald_groups;
    }
    let plain_stripes: Vec<(String, String)> = items.iter().map(|it| it.stripe.clone()).collect();
    let m = plain_stripes.len();
    let pwcompare = pwcompare_applies(
        opts,
        !ml_terms.is_empty(),
        smp.over_groups.len(),
        items.iter().map(|it| (&it.deriv, it.term_idx)),
    )?;

    let v = match opts.nose {
        true => vec![0.0; m * m],
        false => delta_variance(session.processors(), &jac, &model.v),
    };

    let level = opts
        .level
        .unwrap_or_else(|| crate::runtime::ado_spine::confidence_level(session));
    check_survey_df_r(e, opts.nose)?;
    let model_df_r = e.get_scalar("df_r").and_then(|s| match s {
        StataScalar::Float(d) if d.is_finite() && *d > 0.0 => Some(*d),
        _ => None,
    });
    // Black-box Stata 19.5: `svy` results keep the design degrees of freedom.
    let is_svy = e.get_macro("prefix").is_some_and(|p| p == "svy");
    let is_xb = !pred_is_xb.is_empty() && pred_is_xb.iter().all(|xb| *xb);
    let df_r = match opts.df {
        DfOption::Finite(d) if !is_svy || opts.nose => Some(d),
        DfOption::ForceNormal if !is_svy || opts.nose => None,
        _ => model_df_r
            .filter(|_| is_svy && !opts.nose || session.version_num() >= 13.0)
            .filter(|_| !(is_svy && opts.nose) || is_xb && opts.function.is_none()),
    };
    let use_t = df_r.is_some();
    let marks_omitted = !(is_contrast_active || pwcompare || opts.nose);
    let levels = TableLevels::new(
        opts,
        is_contrast_active,
        pwcompare,
        contrast_operators,
        level,
        crate::runtime::ado_spine::confidence_level(session),
    );
    let cells: Vec<_> = items.iter().map(MarginColumn::cell).collect();
    let margins = Margins {
        grid: Some(&grid),
        stripes: &plain_stripes,
        est: &est,
        v: &v,
        nonestimable: &nonestimable,
        use_t,
        df_r,
    };
    let mut tables = run_tables(
        &margins,
        comparison_keys(&cells, !is_contrast_active),
        opts,
        pwcompare,
        &levels,
        marks_omitted,
    )?;
    let r_cmd = if pwcompare {
        "pwcompare"
    } else if is_contrast_active {
        "contrast"
    } else {
        "margins"
    };
    let title = margins_title(
        &covariates,
        &|v: &str| factor_names.iter().any(|f| f == v),
        &at_points,
        &ml_terms,
        &items
            .iter()
            .filter_map(|it| it.deriv.as_ref().map(|(v, _)| v.as_str()))
            .collect::<Vec<_>>(),
        r_cmd,
        opts,
    );
    let predict_exprs = outcome_expressions(opts, &outs)?;
    let expression = match (&opts.expression, predict_exprs.as_slice()) {
        (Some(text), _) | (None, [text]) => text.clone(),
        _ => "predict()".to_string(),
    };
    // Black-box StataNow/SE 19.5: mlogit names the outcome by its equation (`So_so`), mprobit by
    // the first 32 characters of the value label (`So so`), shortened to 17.
    let outcome_text = |oi: usize| -> String {
        if !is_mprobit && let Some(name) = eqnames.get(oi) {
            return (*name).to_string();
        }
        let out_val = outs[oi];
        session
            .dataset()
            .variable(&model.depvar)
            .and_then(|v| v.value_label_name.as_deref())
            .and_then(|vl| session.dataset().value_labels().get(vl))
            .filter(|_| out_val.fract() == 0.0)
            .and_then(|m| m.get(&(out_val as i32)))
            .map(|text| {
                let text: Vec<char> = text.chars().take(32).collect();
                match text.as_slice() {
                    [head @ .., last] if head.len() >= 17 => {
                        head[..15].iter().chain(&['~', *last]).collect()
                    }
                    short => short.iter().collect(),
                }
            })
            .unwrap_or_else(|| fmt_g(out_val))
    };
    let predict_labels: Vec<String> = target_preds
        .iter()
        .filter(|_| function.is_none())
        .map(|&(oi, is_xb)| match (is_xb, is_mprobit) {
            (true, true) => format!("Linear prediction, {}={}", model.depvar, outcome_text(oi)),
            (true, false) => format!("Linear prediction, {}=={}", model.depvar, outcome_text(oi)),
            (false, _) => format!("Pr({}=={})", model.depvar, outcome_text(oi)),
        })
        .collect();

    let (r_at, atstats) = build_at_matrix_and_stats(
        &model.design,
        &covariates,
        &factors,
        &at_points,
        &at_opt_indices,
        &at_envs_by_group,
        &smp.over_groups,
        at_active,
        opts,
    );
    let mut scalars = BTreeMap::new();
    insert_run_counts(
        &mut scalars,
        opts,
        &model.cmd,
        [smp.over_groups.len(), ml_terms.len()],
        &pred_is_xb,
        |i| target_preds[i].1,
    );
    scalars.insert("numeric".to_string(), StataScalar::from_f64(0.0));
    scalars.insert("N".to_string(), StataScalar::Float(smp.n_obs as f64));
    if let Some(d) = df_r {
        scalars.insert("df_r".to_string(), StataScalar::from_f64(d));
    }
    if let Some(ns) = smp.n_sub {
        scalars.insert("N_sub".to_string(), StataScalar::Float(ns as f64));
    }
    let k_at = if at_active { opts.at.len().max(1) } else { 0 };
    scalars.insert("k_at".to_string(), StataScalar::Float(k_at as f64));

    let mut macros = BTreeMap::new();
    macros.insert("cmdline".to_string(), format!("margins {}", rest.trim()));
    macros.insert("title".to_string(), title.clone());
    macros.insert("emptycells".to_string(), opts.emptycells().to_string());
    macros.insert("expression".to_string(), expression.clone());
    insert_prediction_macros(&mut macros, &predict_labels, &predict_exprs);
    macros.insert("est_cmd".to_string(), model.cmd.clone());
    macros.insert("est_depvar".to_string(), model.depvar.clone());
    for name in ["vce", "vcetype"] {
        if let Some(value) = e.get_macro(name) {
            macros.insert(format!("model_{name}"), value.to_string());
        }
    }
    if !opts.nose {
        macros.insert("vce".to_string(), "delta".to_string());
        macros.insert("vcetype".to_string(), "Delta-method".to_string());
    }
    if !opts.over.is_empty() {
        for name in ["over", "by"] {
            macros.insert(name.to_string(), opts.over.join(" "));
        }
    }
    for (i, words) in atstats.iter().enumerate() {
        macros.insert(format!("atstats{}", i + 1), words.clone());
    }
    insert_derivative_macros(&mut macros, opts, &derivatives);
    let mut r = crate::session::ReturnStore::default();
    (r.scalars, r.macros) = (scalars.into(), macros);
    r.set_matrix("Jacobian", jac_mat);
    r.set_matrix("_N", n_mat);
    if at_active {
        r.set_matrix("at", r_at.clone());
    }
    let is_factor =
        |term: &DydxTerm| matches!(term, DydxTerm::Factor { levels, .. } if levels.len() > 1);
    let results = RunResults {
        opts,
        model,
        margins,
        tables: &mut tables,
        rows: &smp.rows,
        posted_sample: smp.posted_sample,
        is_balanced: pwcompare
            && is_balanced(
                (&smp.observed, &smp.obs_weights),
                &cells,
                &smp.over_groups,
                is_one_row,
            ),
        contrasts: contrast_l_matrix.map(|l_matrix| (contrast_wald_groups, l_matrix)),
        has_operators: contrast_operators,
        r,
        has_factor_derivative: deriv_terms.iter().any(is_factor),
        level,
    };
    results.publish(session)?;
    {
        let over_vars: Vec<String> = opts
            .over
            .iter()
            .filter(|v| !v.is_empty())
            .cloned()
            .collect();
        let run = MarginsSave {
            opts: opts.clone(),
            cmd: r_cmd,
            title,
            expression,
            predict_label: (predict_labels.len() == 1).then(|| predict_labels[0].clone()),
            pred_vlab_entries: if predict_labels.len() > 1 {
                predict_exprs
            } else {
                Vec::new()
            },
            columns: items,
            table: tables.table,
            pw: tables.pairs,
            r_at,
            covariates,
            factor_names,
            at_points,
            at_opt_indices,
            at_active,
            ml_terms,
            over_vars,
            over_groups: smp.over_groups,
            contrast_bases,
            use_t,
            df_r,
            level,
            limits_level: levels.saved,
        };
        finish_run(session, run)?;
    }
    Ok(())
}

/// The part of a stripe before its variable: `1b.` of `1b.g`, `0bn` of `0bnL.f`, `r3vs1.` of
/// `r3vs1.g`, `gw2.` of `gw2._at`, nothing of `L.x` and `_cons`.
fn stripe_level(part: &str) -> &str {
    let Some((operator, _)) = part.split_once('.') else {
        return "";
    };
    let marks = |c: char| c.is_ascii_digit() || "arvsbnoghjwpq".contains(c);
    let len = operator.len() - operator.trim_start_matches(marks).len();
    &part[..len + usize::from(len == operator.len())]
}

/// `g` of `1b.g`, `L.f` of `0bnL.f`, `_at` of `2._at`.
fn stripe_variable(part: &str) -> &str {
    &part[stripe_level(part).len()..]
}

/// Whether a stripe names one base level (`1b.g`), which is not the first level `1bn.g`.
fn is_base_stripe(name: &str) -> bool {
    let level = stripe_level(name);
    level.contains('b') && !level.contains("bn") && !name.contains('#')
}

/// Whether [`omitted_stripe`] has marked a part of `name`: `o.x`, `2o._at#1.g`, `2oL.g#1oL.h`.
fn is_marked_omitted(name: &str) -> bool {
    name.split('#').any(|part| {
        part.starts_with("o.") || stripe_level(part).trim_end_matches('.').ends_with('o')
    })
}

/// The `r(table)` stripe of a non-estimable margin (black-box Stata 19.5): every term is marked
/// omitted (`_cons` -> `o._cons`, `x` -> `o.x`, `0bn.g` -> `0bno.g`, `99L.f` -> `99oL.f`,
/// `2._at#1.g` -> `2o._at#1o.g`); the equation is kept.
fn omitted_stripe((eq, name): &(String, String)) -> (String, String) {
    let marked: Vec<String> = name
        .split('#')
        .map(|term| match term.split_once('.') {
            // The base level of a derivative keeps its `1b.g` or `0bL.f`.
            Some((level, _))
                if level
                    .trim_start_matches(|c: char| c.is_ascii_digit())
                    .strip_prefix('b')
                    .is_some_and(|rest| !rest.starts_with('n')) =>
            {
                term.to_string()
            }
            Some((level, var)) if level.starts_with(|c: char| c.is_ascii_digit()) => {
                if let Some(ts_pos) = level.find(['L', 'F', 'D', 'S']) {
                    format!("{}o{}.{var}", &level[..ts_pos], &level[ts_pos..])
                } else {
                    format!("{level}o.{var}")
                }
            }
            Some((level, var)) if level.starts_with(['L', 'F', 'D', 'S']) => {
                format!("o{level}.{var}")
            }
            _ => format!("o.{term}"),
        })
        .collect();
    (eq.clone(), marked.join("#"))
}

/// Blank the statistics of non-estimable margins in `r(table)`. Black-box Stata 19.5: a plain
/// run marks them omitted, like every margin that is exactly zero with a zero variance (the base
/// level of a derivative, `dyex(x) at(x=0)`: `o.x`).
fn mark_table(
    table: &mut StataMatrix,
    est: &[f64],
    v: &[f64],
    nonestimable: &[bool],
    marks_omitted: bool,
) {
    let m = est.len();
    for j in 0..m {
        if nonestimable[j] {
            for row in 0..table.rows.min(6) {
                table.values[row * m + j] = MatrixCell::Missing(StataMissing::Dot);
            }
        }
        if marks_omitted && (nonestimable[j] || (est[j] == 0.0 && v[j * m + j] == 0.0)) {
            table.col_stripes[j] = omitted_stripe(&table.col_stripes[j]);
        }
    }
}

/// One derivative of `dydx()`: its equation, its column name when the run has no other
/// dimension, its `MarginColumn::deriv`, and whether its name marks a base level (`1b.g`).
struct Derivative {
    eq: String,
    own: String,
    key: (String, Option<(i64, i64)>),
    is_base: bool,
}

/// Whether a `MarginColumn::deriv` contrasts the reference level of a factor with itself.
fn is_reference(deriv: &Option<(String, Option<(i64, i64)>)>) -> bool {
    matches!(deriv, Some((_, Some((level, base)))) if level == base)
}

/// The derivatives a run takes. Black-box Stata 19.5: a factor contributes the levels that
/// `dydx()` names and the base level of the model, if it has one (`ibn.g` has not). With one
/// level left (`dydx(1.g x)`, `dydx(2.g)` after `ibn.g`), the run is `continuous`: each level is
/// the derivative with respect to its indicator, also the base level, though that keeps its
/// `1b.g`. Otherwise the levels are compared with the base level, or with the first one. Under
/// `continuous`, a derivative factor cannot also be a margin term.
fn resolve_derivatives(
    opts: &mut MarginsOptions,
    terms: &[DydxTerm],
    ml_terms: &[MlTerm],
) -> Result<Vec<Derivative>, SessionError> {
    let one_level =
        |t: &DydxTerm| matches!(t, DydxTerm::Factor { levels, .. } if levels.len() == 1);
    let implied = !opts.continuous && terms.iter().any(one_level);
    opts.continuous |= implied;
    let mut out = Vec::new();
    for term in terms {
        match term {
            DydxTerm::Continuous(x) => {
                let name = format_dydx_continuous_stripe(plain_name(x));
                out.push(Derivative {
                    eq: name.clone(),
                    own: name,
                    key: (x.clone(), None),
                    is_base: false,
                });
            }
            DydxTerm::Factor { var, .. }
                if opts.continuous && ml_terms.iter().any(|t| t.vars.contains(var)) =>
            {
                return Err(SessionError::runtime(
                    322,
                    format!("{var} is both a margin term and a continuous derivative variable"),
                ));
            }
            DydxTerm::Factor { var, levels, base } => {
                let name =
                    |l: i64, mark: &str| format_factor_stripe_part(&format!("{l}{mark}"), var);
                let explicit = opts.continuous && !implied;
                let marked = match base {
                    _ if explicit => None,
                    None if opts.continuous && levels.len() == 1 => None,
                    _ => Some(base.unwrap_or(levels[0])),
                };
                for (li, &l) in levels.iter().enumerate() {
                    let is_base = marked == Some(l);
                    let eq = name(l, if is_base { "b" } else { "" });
                    let first = explicit && li == 0 && levels.len() > 1;
                    out.push(Derivative {
                        own: if first { name(l, "bn") } else { eq.clone() },
                        eq,
                        key: match marked {
                            Some(reference) if !opts.continuous => {
                                (var.clone(), Some((l, reference)))
                            }
                            _ => (format!("{l}.{var}"), None),
                        },
                        is_base,
                    });
                }
            }
        }
    }
    Ok(out)
}

/// `r(xvars)`.
fn derivative_names(derivatives: &[Derivative]) -> Vec<String> {
    derivatives.iter().map(|d| d.eq.clone()).collect()
}

fn insert_derivative_macros(
    macros: &mut BTreeMap<String, String>,
    opts: &MarginsOptions,
    derivatives: &[Derivative],
) {
    if let Some((kind, _)) = &opts.deriv {
        macros.insert("derivatives".to_string(), kind.label().to_string());
        macros.insert("xvars".to_string(), derivative_names(derivatives).join(" "));
        // Black-box Stata 19.5: also set when `dydx()` names no factor.
        if derivatives.iter().all(|d| d.key.1.is_none()) {
            macros.insert("continuous".to_string(), "continuous".to_string());
        }
    }
}

fn is_factor_level(v: f64) -> bool {
    v >= 0.0 && v.fract() == 0.0
}

/// Sorted distinct non-negative integer values of `var` over the margins sample.
fn observed_levels(observed: &ObsTable, var: &str) -> Vec<i64> {
    let value = observed.column(var);
    let slot = observed.slots[var];
    let outside = observed.levels_outside.range((slot, 0)..(slot + 1, 0));
    let mut levels: Vec<i64> = outside.map(|(_, level)| *level).collect();
    // Most levels are small numbers, which need no sorting.
    let mut is_seen = vec![false; 1 << 12];
    for level in (0..observed.len())
        .map(value)
        .filter(|v| is_factor_level(*v))
    {
        match is_seen.get_mut(level as usize) {
            Some(true) => {}
            seen => {
                levels.push(level as i64);
                seen.into_iter().for_each(|seen| *seen = true);
            }
        }
    }
    levels.sort_unstable();
    levels.dedup();
    levels
}

/// Fixed covariate values as Stata evaluates them: rounded to `float` precision.
fn float_env(env: &HashMap<String, Cov>) -> HashMap<String, Cov> {
    let round = |v: f64| f64::from(v as f32);
    env.iter()
        .map(|(k, cov)| {
            let cov = match cov {
                Cov::Value(v) => Cov::Value(round(*v)),
                Cov::Mix(ws) => Cov::Mix(ws.iter().map(|(l, w)| (*l, round(*w))).collect()),
                Cov::Balanced(ws) => Cov::Balanced(ws.clone()),
            };
            (k.clone(), cov)
        })
        .collect()
}

const DEFAULT_LEVEL_FALLBACK: f64 = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;

/// The `at()` words of point `pi`: one per covariate of `covariates`, as `r(atstats#)` and the
/// saved `_dta[atstats#]` print them. A fixed covariate is `value`, or `values` when its `at()`
/// option (`opt_of`: point -> option number) gives it more than one value.
fn at_point_words(
    at_points: &[AtPoint],
    opt_of: &[usize],
    pi: usize,
    covariates: &[String],
    is_factor: &dyn Fn(&str) -> bool,
    opts: &MarginsOptions,
) -> Vec<String> {
    let setting = |k: usize, var: &str| {
        at_points
            .get(k)
            .and_then(|p| p.iter().find(|(v, _)| v == var).map(|(_, s)| s))
    };
    covariates
        .iter()
        .map(|var| match setting(pi, var) {
            Some(AtSetting::Value(x)) => {
                let varies = (0..at_points.len()).any(|k| {
                    opt_of.get(k) == opt_of.get(pi)
                        && matches!(setting(k, var), Some(AtSetting::Value(y)) if y != x)
                });
                if varies { "values" } else { "value" }.to_string()
            }
            Some(AtSetting::Stat(st)) => stat_label(st),
            None if opts.asbalanced && is_factor(var) => "asbalanced".to_string(),
            None if opts.atmeans => "mean".to_string(),
            None => "asobserved".to_string(),
        })
        .collect()
}

/// The variable of an `r(xvars)` name: `g` of `3.g`, `1b.g`, and `c.g`, `L.g` of `1L.g`.
fn derivative_variable(name: &str) -> &str {
    let marked = name.trim_start_matches(|c: char| c.is_ascii_digit());
    if marked.len() == name.len() {
        return name.strip_prefix("c.").unwrap_or(name);
    }
    let marked = marked.strip_prefix('b').unwrap_or(marked);
    marked.strip_prefix('.').unwrap_or(marked)
}

/// `r(title)` / `_dta[title]` of a `margins` run. Black-box StataNow/SE 19.5: "Adjusted
/// predictions" and "Conditional marginal effects" need every covariate fixed by `at()`,
/// `atmeans`, or the margin term at every at-point; a discrete derivative variable counts as
/// fixed for its own column. With several margin terms (`grand` is one) only `at()` and `atmeans`
/// fix a covariate. With a discrete variable in the `dydx()` list only the discrete
/// ones are looked at. `over()` variables do not count as fixed.
fn margins_title(
    covariates: &[String],
    is_factor: &dyn Fn(&str) -> bool,
    at_points: &[AtPoint],
    ml_terms: &[MlTerm],
    derivs: &[&str],
    cmd: &str,
    opts: &MarginsOptions,
) -> String {
    let one_term = ml_terms
        .iter()
        .all(|t| !opts.grand && t.vars == ml_terms[0].vars);
    let term_fixes = |c: &String| ml_terms.first().is_some_and(|t| t.vars.contains(c));
    let discrete: Vec<Option<&str>> = derivs
        .iter()
        .map(|d| derivative_variable(d))
        .filter(|d| is_factor(d))
        .map(Some)
        .collect();
    let columns = if discrete.is_empty() {
        vec![None]
    } else {
        discrete
    };
    let all_fixed = !covariates.is_empty()
        && (0..at_points.len().max(1)).all(|pi| {
            let words = at_point_words(at_points, &[], pi, covariates, is_factor, opts);
            columns.iter().all(|dv| {
                covariates.iter().zip(&words).all(|(c, w)| {
                    w != "asobserved" || (one_term && (term_fixes(c) || *dv == Some(c)))
                })
            })
        });
    let base = match (derivs.is_empty(), all_fixed) {
        (false, true) => "Conditional marginal effects",
        (false, false) => "Average marginal effects",
        (true, true) => "Adjusted predictions",
        (true, false) => "Predictive margins",
    };
    match cmd {
        "contrast" => format!("Contrasts of {}", base.to_ascii_lowercase()),
        "pwcompare" => format!("Pairwise comparisons of {}", base.to_ascii_lowercase()),
        _ => base.to_string(),
    }
}

fn stat_label(stat: &AtStat) -> String {
    match stat {
        AtStat::Mean => "mean".to_string(),
        AtStat::Median => "median".to_string(),
        AtStat::Min => "min".to_string(),
        AtStat::Max => "max".to_string(),
        AtStat::Zero => "zero".to_string(),
        AtStat::AsObserved => "asobserved".to_string(),
        AtStat::Pctile(p) => format!("p{}", fmt_g(*p)),
    }
}

fn fmt_g(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

/// `r(table)` with arbitrary `(eq, name)` column stripes (`nose`: 1-row `b`-only matrix matching
/// black-box Stata 19.5).
fn results_table_stripes(
    stripes: &[(String, String)],
    b: &[f64],
    v: &[f64],
    use_t: bool,
    df_r: Option<f64>,
    level: f64,
    nose: bool,
) -> StataMatrix {
    if nose {
        return StataMatrix {
            rows: 1,
            cols: stripes.len(),
            row_stripes: vec![(String::new(), "b".to_string())],
            col_stripes: stripes.to_vec(),
            values: b.iter().map(|&x| MatrixCell::Finite(x)).collect(),
            notes: Default::default(),
        };
    }
    let names: Vec<String> = stripes.iter().map(|(_, n)| n.clone()).collect();
    let mut table = results_table(&names, b, v, use_t, df_r, level);
    table.col_stripes = stripes.to_vec();
    table
}

// =============================================================================================
// Tobit predict(...) helpers, mprobit quadrature derivatives, pwcompare/mcompare, mfx & dprobit
// =============================================================================================

fn is_tobit_predict_expr(s: &str) -> bool {
    let t = s.trim();
    (t.starts_with("pr(") || t.starts_with("p(") || t.starts_with("ystar(") || t.starts_with("e("))
        && t.ends_with(')')
}

fn parse_tobit_bound(raw: &str) -> Result<Option<f64>, SessionError> {
    let s = raw.trim();
    if s == "." || (s.starts_with('.') && s.len() == 2 && s.as_bytes()[1].is_ascii_lowercase()) {
        return Ok(None);
    }
    let val = s
        .parse::<f64>()
        .map_err(|_| SessionError::runtime(198, format!("invalid tobit bound `{s}`")))?;
    if !val.is_finite() {
        return Err(SessionError::runtime(
            198,
            format!("invalid tobit bound `{s}`"),
        ));
    }
    Ok(Some(val))
}

fn parse_tobit_predict_response(expr: &str, sigma: f64) -> Result<Response, SessionError> {
    let t = expr.trim();
    let (kind, inner) = if let Some(rest) = t
        .strip_prefix("pr(")
        .or_else(|| t.strip_prefix("p("))
        .and_then(|r| r.strip_suffix(')'))
    {
        ("pr", rest)
    } else if let Some(rest) = t.strip_prefix("ystar(").and_then(|r| r.strip_suffix(')')) {
        ("ystar", rest)
    } else if let Some(rest) = t.strip_prefix("e(").and_then(|r| r.strip_suffix(')')) {
        ("e", rest)
    } else {
        return Err(SessionError::runtime(
            198,
            format!("option {expr} not allowed"),
        ));
    };
    let (a_raw, b_raw) = inner.split_once(',').ok_or_else(|| {
        SessionError::runtime(198, format!("predict({expr}): two bounds required"))
    })?;
    let ll = parse_tobit_bound(a_raw)?;
    let ul = parse_tobit_bound(b_raw)?;
    if let (Some(a), Some(b)) = (ll, ul)
        && a >= b
    {
        return Err(SessionError::runtime(
            198,
            format!("predict({expr}): lower bound must be less than upper bound"),
        ));
    }
    Ok(match kind {
        "pr" => Response::TobitPr { ll, ul, sigma },
        "ystar" => Response::TobitYstar { ll, ul, sigma },
        _ => Response::TobitE { ll, ul, sigma },
    })
}

fn tobit_predict_label(resp: Response, depvar: &str, ll: Option<f64>, ul: Option<f64>) -> String {
    let dv = if depvar.is_empty() { "y" } else { depvar };
    let cond = match (ll, ul) {
        (Some(a), None) => Some(format!("{dv}>{}", fmt_g(a))),
        (None, Some(b)) => Some(format!("{dv}<{}", fmt_g(b))),
        (Some(a), Some(b)) => Some(format!("{}<{dv}<{}", fmt_g(a), fmt_g(b))),
        (None, None) => None,
    };
    match resp {
        Response::TobitPr { .. } => match cond {
            Some(c) => format!("Pr({c})"),
            None => format!("Pr({dv})"),
        },
        Response::TobitYstar { .. } => match cond {
            Some(c) => format!("E({dv}*|{c})"),
            None => format!("E({dv}*)"),
        },
        Response::TobitE { .. } => match cond {
            Some(c) => format!("E({dv}|{c})"),
            None => format!("E({dv})"),
        },
        _ => "Linear prediction".to_string(),
    }
}

/// Exact analytical probability `P_a(eta)`, gradient `dP_a/d(eta)`, and optional Hessian
/// `d^2P_a/(d(eta_j) d(eta_m))` for multinomial probit under Gauss-Hermite quadrature.
fn mprobit_prob_grad_hess(
    etas: &[f64],
    a: usize,
    scale: f64,
    gh_z: &[f64],
    gh_w: &[f64],
    need_hess: bool,
) -> (f64, Vec<f64>, Vec<f64>) {
    let n_out = etas.len();
    let norm = std_normal();
    let ea = etas[a];
    let mut prob = 0.0_f64;
    let mut grad = vec![0.0_f64; n_out];
    let mut hess = if need_hess {
        vec![0.0_f64; n_out * n_out]
    } else {
        Vec::new()
    };
    let mut u = vec![0.0_f64; n_out];
    let mut cdf = vec![1.0_f64; n_out];
    let mut pdf = vec![0.0_f64; n_out];
    let scale2 = scale * scale;
    for (&z, &wq) in gh_z.iter().zip(gh_w.iter()) {
        let mut prod = wq;
        for (j, &ej) in etas.iter().enumerate() {
            if j != a {
                let uj = z + scale * (ea - ej);
                u[j] = uj;
                let cj = norm.cdf(uj);
                cdf[j] = cj;
                pdf[j] = norm.pdf(uj);
                prod *= cj;
            }
        }
        prob += prod;
        // Compute leave-one-out products directly so extreme tail nodes never divide by 0.
        for j in 0..n_out {
            if j == a {
                continue;
            }
            let mut prod_wo_j = wq;
            for (m, &cm) in cdf.iter().enumerate() {
                if m != a && m != j {
                    prod_wo_j *= cm;
                }
            }
            let gj = -scale * pdf[j] * prod_wo_j;
            grad[j] += gj;
            grad[a] -= gj;
            if need_hess {
                let hjj = -scale2 * u[j] * pdf[j] * prod_wo_j;
                hess[j * n_out + j] += hjj;
                for m in (j + 1)..n_out {
                    if m == a {
                        continue;
                    }
                    let mut prod_wo_jm = wq;
                    for (r, &cr) in cdf.iter().enumerate() {
                        if r != a && r != j && r != m {
                            prod_wo_jm *= cr;
                        }
                    }
                    let hjm = scale2 * pdf[j] * pdf[m] * prod_wo_jm;
                    hess[j * n_out + m] += hjm;
                    hess[m * n_out + j] += hjm;
                }
            }
        }
    }
    if need_hess {
        // Shift invariance: every row/col of `hess` sums to 0.
        for j in 0..n_out {
            if j == a {
                continue;
            }
            let mut row_sum = 0.0_f64;
            for m in 0..n_out {
                if m != a {
                    row_sum += hess[j * n_out + m];
                }
            }
            hess[j * n_out + a] = -row_sum;
            hess[a * n_out + j] = -row_sum;
        }
        let mut diag_a = 0.0_f64;
        for j in 0..n_out {
            if j != a {
                diag_a -= hess[a * n_out + j];
            }
        }
        hess[a * n_out + a] = diag_a;
    }
    (prob, grad, hess)
}

/// Apply Bonferroni / Sidak / Scheffe multiple-comparison adjustments in place to a 9-row
/// `r(table)` or `r(table_vs)` matrix.
#[allow(clippy::too_many_arguments)]
fn apply_mcompare_grouped(
    table: &mut StataMatrix,
    keys: &[(String, usize, Option<String>, usize)],
    active_mask: &[bool],
    method: McompareMethod,
    adjustall: bool,
    use_t: bool,
    df_r: Option<f64>,
    level: f64,
    nose: bool,
) {
    if nose || table.rows < 9 || method == McompareMethod::NoAdjust {
        return;
    }
    let mut group_order: Vec<&(String, usize, Option<String>, usize)> = Vec::new();
    let mut group_cols: Vec<Vec<usize>> = Vec::new();
    if adjustall {
        group_cols.push((0..table.cols).collect());
    }
    for (j, key) in keys.iter().enumerate().filter(|_| !adjustall) {
        if let Some(pos) = group_order.iter().position(|k| *k == key) {
            group_cols[pos].push(j);
        } else {
            group_order.push(key);
            group_cols.push(vec![j]);
        }
    }
    for cols in &group_cols {
        let mut k_active = cols
            .iter()
            .filter(|&&j| active_mask.get(j).copied().unwrap_or(false))
            .count();
        if method == McompareMethod::Scheffe && adjustall {
            k_active = k_active.max(1);
        } else if method == McompareMethod::Scheffe {
            // Black-box Stata 19.5: when a term is split by prediction, its margins for the other
            // predictions count too, zero or not. A lone margin keeps its critical value.
            let (eq, term, var, _) = &keys[cols[0]];
            let whole = keys
                .iter()
                .filter(|k| (&k.0, &k.1, &k.2) == (eq, term, var));
            k_active += whole.count() - cols.len();
            k_active = k_active.max(usize::from(cols.len() == 1));
        }
        if k_active == 0 {
            // Black-box Stata 19.5: the p-value times no comparison is 0; there are no limits.
            let m = table.cols;
            for &j in cols {
                if matches!(table.values[3 * m + j], MatrixCell::Finite(_)) {
                    table.values[3 * m + j] = MatrixCell::Finite(0.0);
                }
                for row in [4, 5, 7] {
                    table.values[row * m + j] = MatrixCell::Missing(StataMissing::Dot);
                }
            }
            continue;
        }
        apply_mcompare_to_table_indices(
            table, cols, method, k_active, k_active, use_t, df_r, level, nose,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_mcompare_to_table_indices(
    table: &mut StataMatrix,
    col_indices: &[usize],
    method: McompareMethod,
    k_comp: usize,
    df_scheffe: usize,
    use_t: bool,
    df_r: Option<f64>,
    level: f64,
    nose: bool,
) {
    if nose || table.rows < 9 || method == McompareMethod::NoAdjust {
        return;
    }
    let m = table.cols;
    let k = k_comp.max(1) as f64;
    let df_s = df_scheffe.max(1) as f64;
    let alpha = 1.0 - level / 100.0;
    let df = if use_t { df_r } else { None };
    let crit = match method {
        McompareMethod::NoAdjust => return,
        McompareMethod::Bonferroni => {
            let a_half = (alpha / k) / 2.0;
            match df {
                Some(d) => {
                    crate::runtime::expr_ext::eval_inv_t_tail_pub(d, a_half).unwrap_or(f64::NAN)
                }
                None => std_normal().inverse_cdf(1.0 - a_half),
            }
        }
        McompareMethod::Sidak => {
            let a_adj = 1.0 - (1.0 - alpha).powf(1.0 / k);
            let a_half = a_adj / 2.0;
            match df {
                Some(d) => {
                    crate::runtime::expr_ext::eval_inv_t_tail_pub(d, a_half).unwrap_or(f64::NAN)
                }
                None => std_normal().inverse_cdf(1.0 - a_half),
            }
        }
        McompareMethod::Scheffe => match df {
            Some(d) if d.is_finite() && d > 0.0 => FisherSnedecor::new(df_s, d)
                .map(|f| (df_s * f.inverse_cdf(level / 100.0)).sqrt())
                .unwrap_or(f64::NAN),
            _ => ChiSquared::new(df_s)
                .map(|c| c.inverse_cdf(level / 100.0).sqrt())
                .unwrap_or(f64::NAN),
        },
    };
    for &j in col_indices {
        if crit.is_finite() {
            table.values[7 * m + j] = MatrixCell::Finite(crit);
        }
        let (MatrixCell::Finite(b), MatrixCell::Finite(se), MatrixCell::Finite(stat)) = (
            table.values[j],
            table.values[m + j],
            table.values[2 * m + j],
        ) else {
            continue;
        };
        if !(se > 0.0 && se.is_finite()) {
            continue;
        }
        let p_unadj = match table.values[3 * m + j] {
            MatrixCell::Finite(p) => p,
            _ => continue,
        };
        let p_adj = match method {
            McompareMethod::NoAdjust => p_unadj,
            McompareMethod::Bonferroni => (p_unadj * k).min(1.0),
            McompareMethod::Sidak => 1.0 - (1.0 - p_unadj).clamp(0.0, 1.0).powf(k),
            McompareMethod::Scheffe => match df {
                Some(d) if d.is_finite() && d > 0.0 => FisherSnedecor::new(df_s, d)
                    .map(|f| f.sf((stat * stat) / df_s))
                    .unwrap_or(f64::NAN),
                _ => ChiSquared::new(df_s)
                    .map(|c| c.sf(stat * stat))
                    .unwrap_or(f64::NAN),
            },
        };
        if p_adj.is_finite() {
            table.values[3 * m + j] = MatrixCell::Finite(p_adj);
        }
        if crit.is_finite() {
            table.values[4 * m + j] = MatrixCell::Finite(b - crit * se);
            table.values[5 * m + j] = MatrixCell::Finite(b + crit * se);
        }
    }
}

#[derive(Debug)]
struct PwcompareOutput {
    /// Compared column pairs `(a, b)` of `a - b`, in `r(b_vs)` order.
    pairs: Vec<(usize, usize)>,
    b_vs: StataMatrix,
    v_vs: StataMatrix,
    table_vs: StataMatrix,
    l_mat: StataMatrix,
    error_vs: StataMatrix,
}

/// The names of the comparisons `pairs` of one term. Black-box Stata 19.5: each factor of a crossed
/// comparison is `<a>vs<b>.<var>`, and `b` keeps its `bn` in the pair of levels that comes first
/// (`1vs1bn._at#1vs0bn.h`, `2vs1._at#0vs0.h`, `2vs1._at#1vs0bn.h`).
fn pwcompare_stripes(
    stripes: &[(String, String)],
    pairs: &[(usize, usize)],
) -> Vec<(String, String)> {
    // `0bnL.f` -> (`0`, `L.f`, true), `1o.g` -> (`1`, `.g`, false).
    let split = |part: &str| -> Option<(String, String, bool)> {
        let digits = part.len() - part.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let rest = part[digits..].trim_start_matches(['b', 'n', 'o']);
        let flags = &part[digits..part.len() - rest.len()];
        (digits > 0 && rest.contains('.')).then(|| {
            let level = part[..digits].to_string();
            (level, rest.to_string(), flags.starts_with("bn"))
        })
    };
    let mut first: Vec<Option<(String, String)>> = Vec::new();
    pairs
        .iter()
        .map(|&(a, b)| {
            let parts = stripes[a].1.split('#').zip(stripes[b].1.split('#'));
            let named: Vec<String> = parts
                .enumerate()
                .map(|(k, (pa, pb))| match (split(pa), split(pb)) {
                    (Some((la, var, _)), Some((lb, vb, bn))) if var == vb => {
                        if first.len() <= k {
                            first.resize(k + 1, None);
                        }
                        let levels = (la, lb);
                        let is_first = *first[k].get_or_insert_with(|| levels.clone()) == levels;
                        let mark = if bn && is_first && pairs.len() > 1 {
                            "bn"
                        } else {
                            ""
                        };
                        format!("{}vs{}{mark}{var}", levels.0, levels.1)
                    }
                    _ if pa == pb => pa.to_string(),
                    _ => format!("{pa}_vs_{pb}"),
                })
                .collect();
            (stripes[a].0.clone(), named.join("#"))
        })
        .collect()
}

/// Confidence levels of one run. Black-box Stata 19.5: `level()` reaches only the tables a run
/// displays; the others keep `c(level)`.
struct TableLevels {
    /// `r(table)`.
    table: f64,
    /// `r(table)` under `mcompare()`.
    adjusted: f64,
    /// The printed table of margins or contrasts.
    shown: f64,
    /// `r(table_vs)`.
    pairs: f64,
    /// `r(groups#)`.
    groups: f64,
    /// The limits in the `saving()` dataset.
    saved: f64,
}

impl TableLevels {
    /// `contrasts`: some term has an operator (`r.g`, `atcontrast(r)`) on every dimension it
    /// contrasts, so none is only tested jointly.
    fn new(
        opts: &MarginsOptions,
        contrast: bool,
        pwcompare: bool,
        contrasts: bool,
        level: f64,
        c_level: f64,
    ) -> Self {
        let pick = |uses_level: bool| if uses_level { level } else { c_level };
        let shown = opts.contrast.clone().unwrap_or_default();
        let [pvalues, limits, both] = shown.effects;
        let [groups, margins] = opts.pwcompare_margins;
        let margins = margins || opts.coeflegend;
        let (plain, adjusted) = match () {
            () if pwcompare => (margins, margins),
            () if !contrast => (true, true),
            () if shown.noeffects => (false, false),
            () if pvalues || shown.nowald => (true, true),
            () if limits || both => (true, false),
            () => (contrasts, false),
        };
        let pairs = opts.pwcompare_effects.contains(&true) || !(groups || margins);
        Self {
            table: pick(plain),
            shown: level,
            adjusted: pick(adjusted),
            pairs: pick(pairs),
            groups: pick(groups),
            saved: pick(!contrast || contrasts),
        }
    }
}

/// The margins behind `r(table)`.
struct Margins<'a> {
    grid: Option<&'a PlainGrid>,
    stripes: &'a [(String, String)],
    est: &'a [f64],
    v: &'a [f64],
    nonestimable: &'a [bool],
    use_t: bool,
    df_r: Option<f64>,
}

/// The `mcompare()` method a run reports, from the group of each comparison. Black-box Stata 19.5:
/// without two comparisons in one group it is `noadjust`.
fn method_in_effect<K: Ord>(
    method: McompareMethod,
    adjustall: bool,
    mut groups: impl Iterator<Item = K>,
) -> McompareMethod {
    let mut seen = BTreeSet::new();
    if adjustall || groups.any(|group| !seen.insert(group)) {
        method
    } else {
        McompareMethod::NoAdjust
    }
}

/// The tables of one run, for `r()` and to print.
struct RunTables {
    /// `r(table)`.
    table: StataMatrix,
    /// The same with the limits at the `level()` of the run.
    shown: StataMatrix,
    /// The `mcompare()` method in effect.
    method: McompareMethod,
    /// The names of the margins that are empty cells.
    empty: BTreeSet<String>,
    /// Which margins are comparisons.
    compared: Vec<bool>,
    pairs: Option<PwcompareOutput>,
    /// The letters of the margins, unless there are too many groups, and the number of groups of
    /// each term.
    groups: Option<(Option<Vec<String>>, Vec<usize>)>,
    /// What `r()` says about `mcompare()`.
    macros: BTreeMap<String, String>,
}

/// What `mcompare()` adjusts together: the equation, the term, the variable of the derivative, and
/// the prediction.
type ComparisonKey = (String, usize, Option<String>, usize);

fn comparison_keys(cells: &[MarginCell<'_>], split_by_pred: bool) -> Vec<ComparisonKey> {
    let several_terms = cells.iter().any(|c| c.term != cells[0].term);
    let split = several_terms && split_by_pred;
    let key = |c: &MarginCell<'_>| {
        let var = c.deriv.as_ref();
        let var = var.map(|(k, _)| k.rsplit('.').next().unwrap_or(k).to_string());
        let prediction = if split { c.pred } else { 0 };
        (c.stripe.0.clone(), c.term, var, prediction)
    };
    cells.iter().map(key).collect()
}

/// `r(table)` adjusted by `mcompare()`, and the pairwise comparisons.
fn run_tables(
    margins: &Margins<'_>,
    mut keys: Vec<ComparisonKey>,
    opts: &MarginsOptions,
    pwcompare: bool,
    levels: &TableLevels,
    marks_omitted: bool,
) -> Result<RunTables, SessionError> {
    let method = opts.mcompare.unwrap_or(McompareMethod::NoAdjust);
    let Margins {
        grid,
        stripes,
        est,
        v,
        nonestimable,
        use_t,
        df_r,
    } = *margins;
    let adjustall = opts.mcompare_adjustall;
    let pairs = pwcompare.then(|| {
        let keys: Vec<_> = keys.iter().map(|key| (key.0.clone(), key.1)).collect();
        let mut out = build_pwcompare_outputs(
            stripes,
            &keys,
            est,
            v,
            nonestimable,
            method,
            adjustall,
            use_t,
            df_r,
            levels.pairs,
            opts.nose,
        )?;
        if let Some(grid) = grid {
            out.l_mat = grid.widen(out.l_mat);
        }
        Ok::<_, SessionError>(out)
    });
    let pairs = pairs.transpose()?;
    // Black-box Stata 19.5: every margin of a group counts for the reported method.
    let reported = match &pairs {
        Some(out) => {
            let groups = out.pairs.iter().map(|&(first, _)| &keys[first]);
            method_in_effect(method, adjustall, groups)
        }
        None => method_in_effect(method, adjustall, keys.iter()),
    };
    let mut macros = BTreeMap::new();
    let mut name = |suffix: &str, method: McompareMethod| {
        let is_adjusted = method != McompareMethod::NoAdjust;
        macros.insert(format!("mcmethod{suffix}"), method.as_stata_name().into());
        if (pwcompare || is_adjusted) && !(opts.nose && suffix == "_vs") {
            macros.insert(format!("mctitle{suffix}"), method.title().into());
        }
        if adjustall && pwcompare == suffix.starts_with('_') {
            macros.insert(format!("mcadjustall{suffix}"), "adjustall".into());
        }
    };
    if pwcompare {
        name("", McompareMethod::NoAdjust);
        name("_vs", reported);
    } else {
        name("", reported);
    }

    let m = est.len();
    let table_at = |level: f64| {
        let mut table = results_table_stripes(stripes, est, v, use_t, df_r, level, opts.nose);
        mark_table(&mut table, est, v, nonestimable, marks_omitted);
        table
    };
    let (mut table, mut shown) = (table_at(levels.table), table_at(levels.shown));
    // In a run that reports `noadjust`, each margin is a comparison of its own.
    if reported == McompareMethod::NoAdjust {
        keys = (0..m).map(|j| (String::new(), j, None, 0)).collect();
    }
    // Black-box Stata 19.5: a margin named as omitted or as a base level (`3o.g#1o.h`, `1b.g`) is
    // no comparison. Scheffe's method goes by the variance: a margin without one is no comparison.
    let is_compared = |j: usize| match reported {
        McompareMethod::NoAdjust => true,
        McompareMethod::Scheffe => !nonestimable[j] && (est[j] != 0.0 || v[j * m + j] != 0.0),
        _ => {
            let (eq, name) = &table.col_stripes[j];
            let mut parts = name.split('#');
            let omitted = |part: &str| part.starts_with("o.") || stripe_level(part).contains('o');
            !(parts.any(omitted) || eq.is_empty() && is_base_stripe(name))
        }
    };
    let compared: Vec<bool> = (0..m).map(is_compared).collect();
    if !pwcompare {
        for (table, level) in [(&mut table, levels.adjusted), (&mut shown, levels.shown)] {
            apply_mcompare_grouped(
                table, &keys, &compared, method, adjustall, use_t, df_r, level, opts.nose,
            );
        }
    }
    let mut tables = RunTables {
        table,
        shown,
        method: reported,
        empty: BTreeSet::new(),
        compared,
        pairs,
        groups: None,
        macros,
    };
    tables.groups = tables.group_letters(levels.groups);
    Ok(tables)
}

#[allow(clippy::too_many_arguments)]
fn build_pwcompare_outputs(
    stripes: &[(String, String)],
    group_keys: &[(String, usize)],
    est: &[f64],
    v: &[f64],
    nonestimable: &[bool],
    method: McompareMethod,
    adjustall: bool,
    use_t: bool,
    df_r: Option<f64>,
    level: f64,
    nose: bool,
) -> Result<PwcompareOutput, SessionError> {
    let m = stripes.len();
    // Stata partitions `margins, pwcompare` strictly by `(equation, term_idx)` so crossed
    // `over()`, `at()`, and `_predict` (ologit/mlogit/mprobit) dimensions are compared jointly
    // within each marginlist term, adjusting per term unless `adjustall` is given.
    // Family size for Bonferroni/Sidak is ALL `G*(G-1)/2` pairs in the term (even when a cell is
    // empty/non-estimable), while Scheffe df is `(n_estimable_cells_in_term - 1)`, without the cells that are exactly zero.
    let mut group_order: Vec<(String, usize)> = Vec::new();
    let mut group_members: Vec<Vec<usize>> = Vec::new();
    for (idx, key) in group_keys.iter().enumerate() {
        if let Some(pos) = group_order.iter().position(|k| k == key) {
            group_members[pos].push(idx);
        } else {
            group_order.push(key.clone());
            group_members.push(vec![idx]);
        }
    }
    let sizes = group_members.iter().map(Vec::len);
    check_column_count(sizes.map(|g| g * g.saturating_sub(1) / 2).sum())?;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut group_spans: Vec<(usize, usize, usize)> = Vec::new();
    for members in &group_members {
        let g = members.len();
        if g < 2 {
            continue;
        }
        let start = pairs.len();
        for a in 0..g {
            for b in (a + 1)..g {
                pairs.push((members[b], members[a]));
            }
        }
        let n_est_cells = members
            .iter()
            .filter(|&&idx| !nonestimable[idx] && (est[idx] != 0.0 || v[idx * m + idx] != 0.0))
            .count();
        group_spans.push((start, pairs.len(), n_est_cells.saturating_sub(1).max(1)));
    }
    let k = pairs.len();
    let mut vs_stripes = Vec::with_capacity(k);
    let mut b_vs_vals = Vec::with_capacity(k);
    let mut vs_nonest = Vec::with_capacity(k);
    let mut l_vals = vec![0.0_f64; k * m];
    for &(start, end, _) in &group_spans {
        vs_stripes.extend(pwcompare_stripes(stripes, &pairs[start..end]));
    }
    for (pi, &(j, i)) in pairs.iter().enumerate() {
        let bad = nonestimable[j] || nonestimable[i];
        vs_nonest.push(bad);
        b_vs_vals.push(if bad { 0.0 } else { est[j] - est[i] });
        if !bad {
            l_vals[pi * m + j] = 1.0;
            l_vals[pi * m + i] = -1.0;
        }
    }
    let mut v_vs_vals = vec![0.0_f64; k * k];
    if !nose {
        for r in 0..k {
            if vs_nonest[r] {
                continue;
            }
            let (jr, ir) = pairs[r];
            for c in 0..=r {
                if vs_nonest[c] {
                    continue;
                }
                let (jc, ic) = pairs[c];
                let cov = v[jr * m + jc] - v[jr * m + ic] - v[ir * m + jc] + v[ir * m + ic];
                v_vs_vals[r * k + c] = cov;
                v_vs_vals[c * k + r] = cov;
            }
        }
    }
    let mut table_vs = results_table_stripes(
        &vs_stripes,
        &b_vs_vals,
        &v_vs_vals,
        use_t,
        df_r,
        level,
        nose,
    );
    let mark_rows = if nose { 1 } else { 6 };
    for (pi, &bad) in vs_nonest.iter().enumerate() {
        if bad {
            for row in 0..mark_rows {
                table_vs.values[row * k + pi] = MatrixCell::Missing(StataMissing::Dot);
            }
        }
    }
    if adjustall {
        let all_cols: Vec<usize> = (0..k).collect();
        apply_mcompare_to_table_indices(
            &mut table_vs,
            &all_cols,
            method,
            k.max(1),
            1, // Scheffe's method takes no `adjustall`.
            use_t,
            df_r,
            level,
            nose,
        );
    } else {
        for (start, end, df_group) in group_spans {
            let cols: Vec<usize> = (start..end).collect();
            let k_total_group = (end - start).max(1);
            apply_mcompare_to_table_indices(
                &mut table_vs,
                &cols,
                method,
                k_total_group,
                df_group.max(1),
                use_t,
                df_r,
                level,
                nose,
            );
        }
    }
    let b_vs = StataMatrix {
        rows: 1,
        cols: k,
        row_stripes: vec![(String::new(), "r1".to_string())],
        col_stripes: vs_stripes.clone(),
        values: b_vs_vals.iter().map(|&x| MatrixCell::Finite(x)).collect(),
        notes: Default::default(),
    };
    let v_vs = StataMatrix {
        rows: k,
        cols: k,
        row_stripes: vs_stripes.clone(),
        col_stripes: vs_stripes.clone(),
        values: v_vs_vals.iter().map(|&x| MatrixCell::Finite(x)).collect(),
        notes: Default::default(),
    };
    let l_mat = StataMatrix {
        rows: k,
        cols: m,
        row_stripes: vs_stripes,
        col_stripes: stripes.to_vec(),
        values: l_vals.iter().map(|&x| MatrixCell::Finite(x)).collect(),
        notes: Default::default(),
    };
    let error_vs = StataMatrix {
        rows: 1,
        cols: k,
        row_stripes: vec![(String::new(), "r1".to_string())],
        col_stripes: (1..=k).map(|j| (String::new(), format!("c{j}"))).collect(),
        values: vs_nonest
            .iter()
            .map(|&bad| MatrixCell::Finite(if bad { ESTIMABILITY_ERROR } else { 0.0 }))
            .collect(),
        notes: Default::default(),
    };
    Ok(PwcompareOutput {
        pairs,
        b_vs,
        v_vs,
        table_vs,
        l_mat,
        error_vs,
    })
}

/// Parsed ordered-model (`oprobit` / `ologit`) context for legacy `mfx`.
struct OrderedMfxCtx {
    is_logit: bool,
    cats: Vec<f64>,
    cuts: Vec<f64>,
    outcome_idx: usize,
    is_xb: bool,
    use_offset: bool,
}

impl OrderedMfxCtx {
    fn cdf(&self, z: f64) -> f64 {
        if z == f64::INFINITY {
            1.0
        } else if z == f64::NEG_INFINITY {
            0.0
        } else if self.is_logit {
            1.0 / (1.0 + (-z).exp())
        } else {
            std_normal().cdf(z)
        }
    }

    fn pdf(&self, z: f64) -> f64 {
        if !z.is_finite() {
            0.0
        } else if self.is_logit {
            let p = self.cdf(z);
            p * (1.0 - p)
        } else {
            std_normal().pdf(z)
        }
    }

    fn dpdf(&self, z: f64) -> f64 {
        if !z.is_finite() {
            0.0
        } else if self.is_logit {
            let p = self.cdf(z);
            p * (1.0 - p) * (1.0 - 2.0 * p)
        } else {
            -z * std_normal().pdf(z)
        }
    }

    /// Evaluate `(y, g1 = dy/deta, g2 = d^2y/deta^2)` at linear predictor `eta`.
    fn eval(&self, eta: f64) -> (f64, f64, f64) {
        if self.is_xb {
            return (eta, 1.0, 0.0);
        }
        let n_cut = self.cuts.len();
        let j = self.outcome_idx;
        let a_hi = if j < n_cut {
            self.cuts[j] - eta
        } else {
            f64::INFINITY
        };
        let a_lo = if j > 0 {
            self.cuts[j - 1] - eta
        } else {
            f64::NEG_INFINITY
        };
        let y = self.cdf(a_hi) - self.cdf(a_lo);
        let g1 = self.pdf(a_lo) - self.pdf(a_hi);
        let g2 = self.dpdf(a_hi) - self.dpdf(a_lo);
        (y, g1, g2)
    }

    /// Add `scale * dP_j(eta)/d(cut_m)` into `grad[k_reg..]`.
    fn add_y_cut_grad(&self, eta: f64, scale: f64, k_reg: usize, grad: &mut [f64]) {
        if self.is_xb {
            return;
        }
        let n_cut = self.cuts.len();
        let j = self.outcome_idx;
        if j < n_cut {
            grad[k_reg + j] += scale * self.pdf(self.cuts[j] - eta);
        }
        if j > 0 {
            grad[k_reg + j - 1] -= scale * self.pdf(self.cuts[j - 1] - eta);
        }
    }

    /// Add `scale * d(P_j'(eta) * eta_dx)/d(cut_m)` into `grad[k_reg..]`.
    fn add_slope_cut_grad(
        &self,
        eta: f64,
        eta_dx: f64,
        scale: f64,
        k_reg: usize,
        grad: &mut [f64],
    ) {
        if self.is_xb {
            return;
        }
        let n_cut = self.cuts.len();
        let j = self.outcome_idx;
        if j < n_cut {
            grad[k_reg + j] -= scale * self.dpdf(self.cuts[j] - eta) * eta_dx;
        }
        if j > 0 {
            grad[k_reg + j - 1] += scale * self.dpdf(self.cuts[j - 1] - eta) * eta_dx;
        }
    }
}

fn parse_ordered_mfx_predict(
    pred_opt: Option<&str>,
    cats: &[f64],
) -> Result<(usize, bool, bool), SessionError> {
    let raw = pred_opt.map(str::trim).unwrap_or("");
    if raw.is_empty() {
        return Ok((0, false, true));
    }
    let opts = parse_options(raw)?;
    let mut saw_p = false;
    let mut saw_xb = false;
    let mut nooffset = false;
    let mut out_spec: Option<String> = None;
    for opt in opts {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "p" | "pr" => {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        format!("mfx: option predict({raw}) not allowed"),
                    ));
                }
                saw_p = true;
            }
            "xb" => {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        format!("mfx: option predict({raw}) not allowed"),
                    ));
                }
                saw_xb = true;
            }
            _ if name.len() >= 5 && "nooffset".starts_with(&name) => {
                if opt.arg.is_some() {
                    return Err(SessionError::runtime(
                        198,
                        format!("mfx: option predict({raw}) not allowed"),
                    ));
                }
                nooffset = true;
            }
            _ if !name.is_empty() && "outcome".starts_with(&name) => {
                let Some(arg) = opt.arg else {
                    return Err(SessionError::runtime(
                        198,
                        format!("mfx: option predict({raw}) not allowed"),
                    ));
                };
                out_spec = Some(arg);
            }
            _ => {
                return Err(SessionError::runtime(
                    198,
                    format!("mfx: option predict({raw}) not allowed"),
                ));
            }
        }
    }
    if saw_xb && (saw_p || out_spec.is_some()) {
        return Err(SessionError::runtime(
            198,
            format!("mfx: option predict({raw}) not allowed"),
        ));
    }
    if saw_xb {
        return Ok((0, true, !nooffset));
    }
    let idx = if let Some(ref os) = out_spec {
        let mut s = os.trim();
        if let Some(inner) = s
            .strip_prefix("`\"")
            .and_then(|t| t.strip_suffix("\"'"))
            .or_else(|| s.strip_prefix('"').and_then(|t| t.strip_suffix('"')))
        {
            s = inner.trim();
        }
        if s.is_empty() {
            0
        } else if let Some(num) = s.strip_prefix('#') {
            let num_t = num.trim();
            if num_t.is_empty() || !num_t.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SessionError::runtime(
                    111,
                    format!("outcome({os}) not found"),
                ));
            }
            num_t
                .parse::<usize>()
                .ok()
                .and_then(|k| k.checked_sub(1))
                .filter(|&k| k < cats.len())
                .ok_or_else(|| SessionError::runtime(111, format!("outcome({os}) not found")))?
        } else {
            let val: f64 = s
                .parse()
                .map_err(|_| SessionError::runtime(111, format!("outcome({os}) not found")))?;
            cats.iter()
                .position(|&c| (c - val).abs() < 1e-9)
                .ok_or_else(|| SessionError::runtime(111, format!("outcome({os}) not found")))?
        }
    } else {
        0
    };
    Ok((idx, false, !nooffset))
}

/// Execute legacy `mfx [compute|replay] [, dydx|eyex|dyex|eydx at(...) nodiscrete nose predict(...)
/// force level(#) varlist(...)]`, computing marginal effects at covariate means (or `at()`) and
/// appending `e(Xmfx_*)` into the active `e()` store without overwriting `e(b)` / `e(V)` / `e(cmd)`.
pub fn exec_mfx(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let main_trimmed = main_raw.trim();
    let (sub_raw, qual_raw) = {
        let mut parts = main_trimmed.splitn(2, char::is_whitespace);
        let first = parts.next().unwrap_or("");
        let tail = parts.next().unwrap_or("").trim();
        let fl = first.to_ascii_lowercase();
        if fl.is_empty() {
            (String::new(), "")
        } else if fl == "if" || fl == "in" {
            (String::new(), main_trimmed)
        } else if "compute".starts_with(&fl) || "replay".starts_with(&fl) {
            (fl, tail)
        } else {
            return Err(SessionError::runtime(
                198,
                format!("mfx: invalid subcommand `{first}`"),
            ));
        }
    };
    let is_replay = !sub_raw.is_empty() && "replay".starts_with(&sub_raw);
    let (rem_main, if_expr, in_range) = crate::commands::extract_if_in(qual_raw)?;
    if !rem_main.trim().is_empty() {
        return Err(SessionError::runtime(
            198,
            format!("mfx: unexpected `{rem_main}`"),
        ));
    }
    let mut deriv_kind = DerivKind::Dydx;
    let mut discrete = true;
    let mut nose = false;
    let mut nowght = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut at_raw: Option<String> = None;
    let mut pred_opt: Option<String> = None;
    let mut varlist_opt: Option<Vec<String>> = None;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref().map(str::trim).unwrap_or("");
        if crate::estimation::result::is_level_option(&l) {
            level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
        } else if l == "dydx" {
            deriv_kind = DerivKind::Dydx;
        } else if l == "eyex" {
            deriv_kind = DerivKind::Eyex;
        } else if l == "dyex" {
            deriv_kind = DerivKind::Dyex;
        } else if l == "eydx" {
            deriv_kind = DerivKind::Eydx;
        } else if l.len() >= 5 && "nodiscrete".starts_with(&l) {
            discrete = false;
        } else if l == "nose" {
            nose = true;
        } else if l == "nowght" || l == "noweight" || l == "noweights" {
            nowght = true;
        } else if l == "at" {
            at_raw = Some(arg.to_string());
        } else if l.len() >= 2 && "predict".starts_with(&l) {
            pred_opt = Some(arg.to_string());
        } else if l.len() >= 3 && "varlist".starts_with(&l) {
            varlist_opt = Some(arg.split_whitespace().map(str::to_string).collect());
        } else if matches!(
            l.as_str(),
            "force" | "noesample" | "nonlinear" | "linear" | "tracelvl" | "diagnostics"
        ) {
            // Accepted compatibility options.
        } else {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.raw_name),
            ));
        }
    }

    session.materialize_deferred_esample();
    let mut model = session
        .active_estimation()
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    if let Some(live) = session.e_sample()
        && live.len() == session.dataset().n_obs()
    {
        model.esample = live.to_vec();
    }
    let e = session.e_returns().clone();
    let e_cmd = e.get_macro("cmd").unwrap_or(model.cmd.as_str()).to_string();
    if is_replay {
        if e.get_macro("Xmfx_cmd") != Some("mfx") {
            return Err(SessionError::runtime(301, "mfx results not found"));
        }
        session.write_output_line(&format!("Marginal effects after {e_cmd}"));
        return Ok(());
    }
    if e_cmd == "meglm" {
        if e.get_macro("cmd2") != Some("melogit") {
            let label = e.get_macro("cmd2").unwrap_or("meglm");
            return Err(SessionError::not_implemented(format!("mfx after {label}")));
        }
        // Black-box Stata 19.5: `mfx` fails with r(119) when `melogit` has random effects,
        // whereas fixed-effects-only `melogit` (`e(k_r) == 0`) runs normally.
        let has_re = e.get_scalar("k_r").and_then(scalar_f64).unwrap_or(0.0) > 0.0;
        if has_re {
            return Err(SessionError::runtime(
                119,
                "mfx is not supported after melogit; use margins instead",
            ));
        }
    }
    if e_cmd == "xtmelogit" {
        return Err(SessionError::runtime(
            459,
            "mfx is not supported after xtmelogit; use margins instead",
        ));
    }
    if e_cmd == "fracreg" && e.get_macro("estimator") == Some("hetprobit") {
        return Err(SessionError::not_implemented(
            "mfx after fracreg probit with het()",
        ));
    }
    if e_cmd == "xtgee"
        && e.get_macro("denom")
            .is_some_and(|d| !d.trim().is_empty() && d.trim() != "1")
    {
        return Err(SessionError::not_implemented(
            "mfx after xtgee with binomial denominator",
        ));
    }
    let is_ordered = matches!(e_cmd.as_str(), "oprobit" | "ologit");
    if matches!(
        e_cmd.as_str(),
        "xtnbreg" | "xtpoisson" | "xtivreg" | "etregress" | "weibull" | "ereg"
    ) || (!is_ordered && !supports_standalone_margins(&e_cmd, model.prediction_link))
    {
        return Err(SessionError::not_implemented(format!("mfx after {e_cmd}")));
    }
    if e_cmd == "clogit"
        && matches!(
            pred_opt
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            None | Some("" | "pc1")
        )
    {
        return Err(SessionError::runtime(
            119,
            "default predict() is unsuitable for marginal-effect calculation",
        ));
    }
    let mut design = model.design.clone();
    let ordered_ctx: Option<OrderedMfxCtx> = if is_ordered {
        let cat_mat = e
            .get_matrix("cat")
            .ok_or_else(|| SessionError::runtime(322, "e(cat) not found for ordered model"))?;
        let cats: Vec<f64> = cat_mat
            .values
            .iter()
            .filter_map(|c| match c {
                MatrixCell::Finite(v) => Some(*v),
                _ => None,
            })
            .collect();
        let n_cat = cats.len();
        let n_cut = n_cat.saturating_sub(1);
        let p_total = model.b.len();
        if design.columns.len() == p_total && p_total >= n_cut {
            design.columns.truncate(p_total - n_cut);
            design.aliases = None;
        }
        let k_reg = design.columns.len();
        if k_reg + n_cut != p_total || n_cat < 2 {
            return Err(SessionError::runtime(
                459,
                "ordered model e(b) layout does not match design + cutpoints",
            ));
        }
        let (outcome_idx, is_xb, use_offset) =
            parse_ordered_mfx_predict(pred_opt.as_deref(), &cats)?;
        Some(OrderedMfxCtx {
            is_logit: e_cmd == "ologit",
            cats,
            cuts: model.b[k_reg..p_total].to_vec(),
            outcome_idx,
            is_xb,
            use_offset,
        })
    } else {
        None
    };
    if matches!(
        e_cmd.as_str(),
        "nbreg"
            | "tobit"
            | "heckprobit"
            | "mixed"
            | "xtmixed"
            | "xtlogit"
            | "xtprobit"
            | "meglm"
            | "xtmelogit"
            | "ivprobit"
    ) || (e_cmd == "xtreg" && e.get_macro("model") == Some("ml"))
    {
        let eq1_len = if matches!(e_cmd.as_str(), "mixed" | "xtmixed")
            && let Some(kr) = e.get_scalar("k_r").and_then(scalar_f64)
            && kr >= 0.0
            && (kr.round() as usize) < design.columns.len()
        {
            design.columns.len() - (kr.round() as usize)
        } else if matches!(e_cmd.as_str(), "meglm" | "xtmelogit")
            && let Some(ka) = e.get_scalar("k_aux").and_then(scalar_f64)
            && ka >= 0.0
            && (ka.round() as usize) < design.columns.len()
        {
            design.columns.len() - (ka.round() as usize)
        } else {
            let first_eq = design
                .columns
                .first()
                .map(|c| c.stripe.0.clone())
                .unwrap_or_default();
            design
                .columns
                .iter()
                .take_while(|c| {
                    c.stripe.0 == first_eq
                        && !c.stripe.0.starts_with('/')
                        && !c.stripe.1.starts_with('/')
                })
                .count()
        };
        if eq1_len < design.columns.len() {
            design.columns.truncate(eq1_len);
            design.aliases = None;
        }
    }
    // Black-box Stata 19.5: legacy `mfx` rejects models containing factor variables with r(119).
    if design.columns.iter().any(|c| {
        c.components
            .iter()
            .any(|comp| matches!(comp, FittedComponent::FactorLevel { .. }))
    }) {
        return Err(SessionError::runtime(
            119,
            "mfx does not support factor variables; use margins instead",
        ));
    }
    let p_eq1 = design.columns.len();
    let p_total = model.b.len();
    if p_eq1 == 0 || p_eq1 > p_total {
        return Err(SessionError::runtime(
            459,
            "estimation design does not match e(b)",
        ));
    }
    let tobit_sigma: Option<f64> = if e_cmd == "tobit" && p_eq1 < p_total {
        let var_e = model.b[p_eq1];
        (var_e.is_finite() && var_e > 0.0).then(|| var_e.sqrt())
    } else {
        None
    };
    let xt_re_sigma_u: Option<f64> =
        if matches!(e_cmd.as_str(), "xtlogit" | "xtprobit") && p_eq1 < p_total {
            let lnsig2u = model.b[p_eq1];
            lnsig2u.is_finite().then(|| (0.5 * lnsig2u).exp())
        } else {
            None
        };
    let link_response = if ordered_ctx.is_some() {
        Response::Linear
    } else {
        match model.prediction_link {
            PredictionLink::Linear => Response::Linear,
            PredictionLink::Probit => Response::Probit,
            PredictionLink::Logistic => Response::Logistic,
            PredictionLink::PoissonExp => Response::PoissonExp,
            PredictionLink::Unsupported => {
                return Err(SessionError::not_implemented(format!("mfx after {e_cmd}")));
            }
        }
    };
    let mfx_n_quad: usize = e
        .get_scalar("n_quad")
        .and_then(scalar_f64)
        .map_or(12, |q| (q.round() as usize).max(2));
    let (response, use_offset) = if let Some(ref octx) = ordered_ctx {
        (Response::Linear, octx.use_offset)
    } else {
        match (e_cmd.as_str(), pred_opt.as_deref()) {
            // Black-box Stata 19.5: `mfx` after `xtlogit, re` / `xtprobit, re` defaults to `xb`
            // (unlike `margins`, which defaults to `pr`).
            ("xtlogit" | "xtprobit", None | Some("" | "xb")) => (Response::Linear, true),
            ("xtlogit", Some("pr" | "p")) => {
                let sigma_u = xt_re_sigma_u.ok_or_else(|| {
                    SessionError::runtime(459, "xtlogit random-effects parameter missing in e(b)")
                })?;
                (
                    Response::ReLogitPr {
                        sigma_u,
                        anc_kind: ReAncKind::LogVar,
                        n_quad: mfx_n_quad,
                    },
                    true,
                )
            }
            ("xtlogit", Some("pu0")) => (Response::Logistic, true),
            ("xtprobit", Some("pr" | "p")) => {
                let sigma_u = xt_re_sigma_u.ok_or_else(|| {
                    SessionError::runtime(459, "xtprobit random-effects parameter missing in e(b)")
                })?;
                (
                    Response::ReProbitPr {
                        sigma_u,
                        n_quad: mfx_n_quad,
                    },
                    true,
                )
            }
            ("xtprobit", Some("pu0")) => (Response::Probit, true),
            ("xtgee", Some("mu")) => (link_response, true),
            ("xtgee", Some("rate")) => (link_response, false),
            ("fracreg", Some("cm")) => (link_response, true),
            ("meglm", Some("mu" | "pr" | "p")) => (Response::Logistic, true),
            (_, None) | (_, Some("")) => (link_response, true),
            (_, Some("xb")) => (Response::Linear, true),
            ("logit" | "logistic" | "probit", Some("pr" | "p")) => (link_response, true),
            ("clogit", Some("pu0")) => (Response::Logistic, true),
            ("heckprobit", Some("pmarg")) => (Response::Probit, true),
            ("poisson" | "ppmlhdfe" | "nbreg", Some("n")) => (Response::PoissonExp, true),
            ("poisson" | "ppmlhdfe" | "nbreg", Some("ir")) => (Response::PoissonExp, false),
            ("tobit", Some(expr)) if is_tobit_predict_expr(expr) => {
                let sigma = tobit_sigma.ok_or_else(|| {
                    SessionError::runtime(459, "tobit variance parameter missing in e(b)")
                })?;
                (parse_tobit_predict_response(expr, sigma)?, true)
            }
            ("ivprobit", Some(raw_pred)) => {
                let ws: Vec<&str> = raw_pred.split_whitespace().collect();
                let is_pr_tok = |t: &str| matches!(t, "pr" | "p");
                let is_twostep = e.get_macro("method") == Some("twostep");
                if ws.len() == 1 && is_pr_tok(ws[0]) {
                    if is_twostep {
                        return Err(SessionError::runtime(
                            198,
                            "mfx: option predict(pr) not allowed",
                        ));
                    }
                    return Err(SessionError::not_implemented(
                        "mfx, predict(pr) after ivprobit",
                    ));
                }
                if ws.len() == 2 && (is_pr_tok(ws[0]) || is_pr_tok(ws[1])) {
                    let modifier = if is_pr_tok(ws[0]) { ws[1] } else { ws[0] };
                    if modifier == "asf" {
                        if is_twostep {
                            return Err(SessionError::runtime(
                                198,
                                "mfx: option predict(pr) not allowed",
                            ));
                        }
                        return Err(SessionError::not_implemented(
                            "mfx, predict(pr asf) after ivprobit",
                        ));
                    }
                    if modifier == "fixedasf"
                        || (modifier.len() >= 3 && "structural".starts_with(modifier))
                    {
                        if is_twostep {
                            return Err(SessionError::runtime(
                                198,
                                "mfx: option predict(pr) not allowed",
                            ));
                        }
                        (Response::Probit, true)
                    } else {
                        return Err(SessionError::runtime(
                            198,
                            format!("mfx: option predict({raw_pred}) not allowed"),
                        ));
                    }
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("mfx: option predict({raw_pred}) not allowed"),
                    ));
                }
            }
            ("glm", Some("mu")) => (link_response, true),
            (_, Some(other)) => {
                return Err(SessionError::runtime(
                    198,
                    format!("mfx: option predict({other}) not allowed"),
                ));
            }
        }
    };
    let anc_idx: Option<usize> = if matches!(
        e_cmd.as_str(),
        "tobit" | "xtlogit" | "xtprobit" | "meglm" | "xtmelogit"
    ) && p_eq1 < p_total
    {
        Some(p_eq1)
    } else {
        None
    };

    // Sample rows and estimation weights.
    let if_in =
        crate::commands::eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let wtype_str = e.get_macro("wtype").unwrap_or("").trim().to_string();
    let weight_ast = if nowght || wtype_str.is_empty() {
        None
    } else {
        let wexp = e.get_macro("wexp").unwrap_or("").trim();
        let rhs = wexp.strip_prefix('=').unwrap_or(wexp).trim();
        if rhs.is_empty() {
            None
        } else {
            Some(crate::runtime::expr::parse_expr(rhs)?)
        }
    };
    let est_offset = if use_offset {
        parse_model_offset(&e)
    } else {
        None
    };

    // Only include covariates referenced by non-omitted design columns (collinear/omitted columns
    // are dropped from `e(Xmfx_*)`, matching Stata `mfx`).
    let mut covariates: Vec<String> = Vec::new();
    for col in &design.columns {
        if col.is_omitted {
            continue;
        }
        for comp in &col.components {
            if let FittedComponent::Continuous { var, .. } = comp
                && !covariates.contains(var)
            {
                covariates.push(var.clone());
            }
        }
    }
    let mut rows = Vec::new();
    let mut obs_weights = Vec::new();
    let mut obs_offsets = Vec::new();
    for row in if_in.rows_marked(&model.esample) {
        let w = match &weight_ast {
            Some(ast) => match crate::runtime::expr::eval_expr(ast, session, Some(row))? {
                crate::dataset::StataValue::Numeric(StataNum::Finite(v)) if v > 0.0 => v,
                _ => continue,
            },
            None => 1.0,
        };
        let off = match &est_offset {
            Some((ov, is_log)) => match session
                .dataset()
                .variable(ov)
                .and_then(|v| v.data().get_num(row))
            {
                Some(StataNum::Finite(v)) if !*is_log || v > 0.0 => {
                    if *is_log {
                        v.ln()
                    } else {
                        v
                    }
                }
                _ => continue,
            },
            None => 0.0,
        };
        let all_ok = covariates.iter().all(|vn| {
            matches!(
                session
                    .dataset()
                    .variable(vn)
                    .and_then(|v| v.data().get_num(row)),
                Some(StataNum::Finite(_))
            )
        });
        if all_ok {
            rows.push(row);
            obs_weights.push(w);
            obs_offsets.push(off);
        }
    }
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let wsum: f64 = obs_weights.iter().sum();
    let off_mean: f64 = obs_offsets
        .iter()
        .zip(&obs_weights)
        .map(|(o, w)| o * w)
        .sum::<f64>()
        / wsum;

    // Evaluation point X: supports `at(matname)`, positional numlist `at(v1 v2 ...)`, or
    // `at([mean|median|zero] [,] var = # ...)` with optional spaces around `=`.
    let mut base_stat = AtStat::Mean;
    let mut at_overrides: HashMap<String, f64> = HashMap::new();
    if let Some(ref at_s) = at_raw {
        let trimmed = at_s.trim();
        if !trimmed.is_empty() {
            if !trimmed.contains('=')
                && !trimmed.contains(',')
                && !trimmed.contains(char::is_whitespace)
                && let Some(mat) = session.matrix(trimmed).cloned()
            {
                let vals: Vec<f64> = mat
                    .values
                    .iter()
                    .map(|c| match c {
                        MatrixCell::Finite(v) => *v,
                        MatrixCell::Missing(_) => f64::NAN,
                    })
                    .collect();
                if vals.len() != covariates.len() {
                    return Err(SessionError::runtime(
                        503,
                        "mfx: at() matrix length does not match model covariates",
                    ));
                }
                for (vn, &v) in covariates.iter().zip(&vals) {
                    if v.is_finite() {
                        at_overrides.insert(vn.clone(), v);
                    }
                }
            } else {
                // Normalize spaces around `=` so `x = 1` parses identically to `x=1`.
                let mut norm_s = String::with_capacity(trimmed.len());
                let chars: Vec<char> = trimmed.chars().collect();
                let mut ci = 0usize;
                while ci < chars.len() {
                    if chars[ci] == '=' {
                        while norm_s.ends_with(char::is_whitespace) {
                            norm_s.pop();
                        }
                        norm_s.push('=');
                        ci += 1;
                        while ci < chars.len() && chars[ci].is_whitespace() {
                            ci += 1;
                        }
                    } else {
                        norm_s.push(chars[ci]);
                        ci += 1;
                    }
                }
                let raw_toks: Vec<&str> = norm_s
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .collect();
                if raw_toks.is_empty() {
                    // empty at() -> default mean
                } else {
                    let first_lc = raw_toks[0].to_ascii_lowercase();
                    let start_idx = if first_lc == "median" {
                        base_stat = AtStat::Median;
                        1
                    } else if first_lc == "mean" {
                        base_stat = AtStat::Mean;
                        1
                    } else if first_lc == "zero" {
                        base_stat = AtStat::Zero;
                        1
                    } else {
                        0
                    };
                    let rem = &raw_toks[start_idx..];
                    if !rem.is_empty() && start_idx == 0 && rem.iter().all(|t| !t.contains('=')) {
                        // Positional numlist: `at(0.5 1 0)`.
                        let mut nums = Vec::with_capacity(rem.len());
                        for t in rem {
                            match crate::runtime::expr::eval_scalar_expr(session, t)? {
                                StataScalar::Float(num) if num.is_finite() => nums.push(num),
                                _ => {
                                    return Err(SessionError::runtime(
                                        198,
                                        format!("mfx: invalid at() element `{t}`"),
                                    ));
                                }
                            }
                        }
                        if nums.len() != covariates.len() {
                            return Err(SessionError::runtime(
                                503,
                                "mfx: at() numlist length does not match model covariates",
                            ));
                        }
                        for (vn, num) in covariates.iter().zip(nums) {
                            at_overrides.insert(vn.clone(), num);
                        }
                    } else {
                        for t in rem {
                            let Some((vn, val_s)) = t.split_once('=') else {
                                return Err(SessionError::runtime(
                                    198,
                                    format!("mfx: invalid at() specification `{t}`"),
                                ));
                            };
                            let vn_t = vn.trim();
                            if !covariates.iter().any(|c| c == vn_t) {
                                return Err(SessionError::runtime(
                                    198,
                                    format!("mfx: variable `{vn_t}` not found in model"),
                                ));
                            }
                            match crate::runtime::expr::eval_scalar_expr(session, val_s.trim())? {
                                StataScalar::Float(num) if num.is_finite() => {
                                    at_overrides.insert(vn_t.to_string(), num);
                                }
                                _ => {
                                    return Err(SessionError::runtime(
                                        198,
                                        format!("mfx: invalid at() value `{val_s}`"),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut x_point: HashMap<String, f64> = HashMap::new();
    let mut is_dummy_var: HashMap<String, bool> = HashMap::new();
    for vn in &covariates {
        let col = session.dataset().variable(vn).expect("checked");
        // Black-box Stata 19.5: `mfx` detects 0/1 dummy covariates whenever every non-missing
        // value in `e(sample)` is 0 or 1 (so both `mfx if d == 1` and `keep if d == 1; mfx` still
        // treat `d` as a discrete dummy).
        let mut has_any = false;
        let mut only01 = true;
        crate::commands::for_each_row_of_mask(&model.esample, |r| {
            if let Some(StataNum::Finite(v)) = col.data().get_num(r) {
                has_any = true;
                if (v - 0.0).abs() >= 1e-12 && (v - 1.0).abs() >= 1e-12 {
                    only01 = false;
                }
            }
        });
        is_dummy_var.insert(vn.clone(), only01 && has_any);
        let mut vals = Vec::with_capacity(rows.len());
        for &r in &rows {
            if let Some(StataNum::Finite(v)) = col.data().get_num(r) {
                vals.push(v);
            }
        }
        let xval = if let Some(&ov) = at_overrides.get(vn) {
            ov
        } else {
            match base_stat {
                AtStat::Zero => 0.0,
                AtStat::Median => {
                    let mut pairs: Vec<(f64, f64)> = vals
                        .iter()
                        .copied()
                        .zip(obs_weights.iter().copied())
                        .collect();
                    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let target = wsum * 0.5;
                    let mut cum = 0.0_f64;
                    let mut med = pairs.last().map_or(f64::NAN, |p| p.0);
                    for (idx, &(x, w)) in pairs.iter().enumerate() {
                        cum += w;
                        if cum > target {
                            med = x;
                            break;
                        }
                        if cum == target {
                            let next = pairs.get(idx + 1).map_or(x, |q| q.0);
                            med = 0.5 * (x + next);
                            break;
                        }
                    }
                    med
                }
                _ => {
                    vals.iter()
                        .zip(&obs_weights)
                        .map(|(v, w)| v * w)
                        .sum::<f64>()
                        / wsum
                }
            }
        };
        x_point.insert(vn.clone(), xval);
    }

    // Validate optional `varlist()` filter; Stata always posts all model covariates in
    // `e(Xmfx_*)` matrices and puts missing `.` in columns excluded by `varlist()`.
    if let Some(ref vl) = varlist_opt {
        for v in vl {
            if !covariates.contains(v) {
                return Err(SessionError::runtime(
                    102,
                    format!("variable {v} not found in model"),
                ));
            }
        }
    }

    let b = &model.b[..p_eq1];
    let empty_fixed: HashMap<String, Cov> = HashMap::new();
    let env_x = Env {
        observed: &x_point,
        fixed: &empty_fixed,
    };
    let c_x = active_only(&design, env_x.raw_columns(&design));
    let eta_x = dot(&c_x, b) + off_mean;
    let (y_x, g1_x, g2_x) = if let Some(ref octx) = ordered_ctx {
        octx.eval(eta_x)
    } else {
        (response.g(eta_x), response.g1(eta_x), response.g2(eta_x))
    };

    let k = covariates.len();
    let mut fx_vals = Vec::with_capacity(k);
    let mut se_vals = Vec::with_capacity(k);
    let mut x_vals = Vec::with_capacity(k);
    let mut dummy_flags = Vec::with_capacity(k);
    let mut selected_flags = Vec::with_capacity(k);
    for vn in &covariates {
        let xv = x_point[vn];
        x_vals.push(xv);
        let is_selected = varlist_opt
            .as_ref()
            .is_none_or(|vl| vl.iter().any(|s| s == vn));
        selected_flags.push(is_selected);
        let is_raw_dum = is_dummy_var.get(vn).copied().unwrap_or(false);
        let is_dum = discrete && is_raw_dum;
        let use_discrete = is_dum && deriv_kind == DerivKind::Dydx;
        // Black-box Stata 19.5: `e(Xmfx_dummy)` records 0/1 dummy indicators across all covariates
        // for ordered models (even under `nodiscrete`, `dyex`/`eydx`/`eyex`, or `varlist()`).
        let dummy_flag = if ordered_ctx.is_some() {
            usize::from(is_raw_dum)
        } else {
            usize::from(use_discrete && is_selected)
        };
        dummy_flags.push(dummy_flag);
        if !is_selected {
            fx_vals.push(f64::NAN);
            se_vals.push(f64::NAN);
            continue;
        }

        let (val, grad) = if use_discrete {
            let mut x1 = x_point.clone();
            x1.insert(vn.clone(), 1.0);
            let mut x0 = x_point.clone();
            x0.insert(vn.clone(), 0.0);
            let c1 = active_only(
                &design,
                Env {
                    observed: &x1,
                    fixed: &empty_fixed,
                }
                .raw_columns(&design),
            );
            let c0 = active_only(
                &design,
                Env {
                    observed: &x0,
                    fixed: &empty_fixed,
                }
                .raw_columns(&design),
            );
            let eta1 = dot(&c1, b) + off_mean;
            let eta0 = dot(&c0, b) + off_mean;
            let (y1, d1, _) = if let Some(ref octx) = ordered_ctx {
                octx.eval(eta1)
            } else {
                (response.g(eta1), response.g1(eta1), 0.0)
            };
            let (y0, d0, _) = if let Some(ref octx) = ordered_ctx {
                octx.eval(eta0)
            } else {
                (response.g(eta0), response.g1(eta0), 0.0)
            };
            let mut g = vec![0.0_f64; p_total];
            for j in 0..p_eq1 {
                g[j] = d1 * c1[j] - d0 * c0[j];
            }
            if let Some(ref octx) = ordered_ctx {
                octx.add_y_cut_grad(eta1, 1.0, p_eq1, &mut g);
                octx.add_y_cut_grad(eta0, -1.0, p_eq1, &mut g);
            } else if let Some(anc) = anc_idx
                && response.has_ancillary_deriv()
            {
                g[anc] = response.g_anc(eta1) - response.g_anc(eta0);
            }
            (y1 - y0, g)
        } else {
            let d = env_x.derivatives(&design, vn);
            let eta_dx = dot(&d, b);
            let slope = g1_x * eta_dx;
            let mut g = vec![0.0_f64; p_total];
            match deriv_kind {
                DerivKind::Dydx => {
                    for j in 0..p_eq1 {
                        g[j] = g2_x * eta_dx * c_x[j] + g1_x * d[j];
                    }
                    if let Some(ref octx) = ordered_ctx {
                        octx.add_slope_cut_grad(eta_x, eta_dx, 1.0, p_eq1, &mut g);
                    } else if let Some(anc) = anc_idx
                        && response.has_ancillary_deriv()
                    {
                        g[anc] = response.g1_anc(eta_x) * eta_dx;
                    }
                    (slope, g)
                }
                DerivKind::Dyex => {
                    for j in 0..p_eq1 {
                        g[j] = (g2_x * eta_dx * c_x[j] + g1_x * d[j]) * xv;
                    }
                    if let Some(ref octx) = ordered_ctx {
                        octx.add_slope_cut_grad(eta_x, eta_dx, xv, p_eq1, &mut g);
                    } else if let Some(anc) = anc_idx
                        && response.has_ancillary_deriv()
                    {
                        g[anc] = response.g1_anc(eta_x) * eta_dx * xv;
                    }
                    (slope * xv, g)
                }
                DerivKind::Eydx | DerivKind::Eyex => {
                    let scale = if deriv_kind == DerivKind::Eyex {
                        xv
                    } else {
                        1.0
                    };
                    for j in 0..p_eq1 {
                        let dslope = g2_x * eta_dx * c_x[j] + g1_x * d[j];
                        let dyhat = g1_x * c_x[j];
                        g[j] = scale * (dslope * y_x - slope * dyhat) / (y_x * y_x);
                    }
                    if let Some(ref octx) = ordered_ctx {
                        octx.add_slope_cut_grad(eta_x, eta_dx, scale / y_x, p_eq1, &mut g);
                        octx.add_y_cut_grad(eta_x, -scale * slope / (y_x * y_x), p_eq1, &mut g);
                    } else if let Some(anc) = anc_idx
                        && response.has_ancillary_deriv()
                    {
                        let dslope = response.g1_anc(eta_x) * eta_dx;
                        let dyhat = response.g_anc(eta_x);
                        g[anc] = scale * (dslope * y_x - slope * dyhat) / (y_x * y_x);
                    }
                    (scale * slope / y_x, g)
                }
            }
        };
        let mut var = 0.0_f64;
        if !nose {
            for r in 0..p_total {
                let gr = grad[r];
                if gr == 0.0 {
                    continue;
                }
                for (c, &gc) in grad.iter().enumerate().take(p_total) {
                    var += gr * model.v[r * p_total + c] * gc;
                }
            }
        }
        fx_vals.push(val);
        se_vals.push(var.max(0.0).sqrt());
    }

    let type_str = match deriv_kind {
        DerivKind::Dydx => "dydx",
        DerivKind::Eyex => "eyex",
        DerivKind::Dyex => "dyex",
        DerivKind::Eydx => "eydx",
    };
    let col_stripes: Vec<(String, String)> = covariates
        .iter()
        .map(|v| (String::new(), v.clone()))
        .collect();
    let row_stripe = vec![(String::new(), "r1".to_string())];
    let mat_fx = StataMatrix {
        rows: 1,
        cols: k,
        row_stripes: row_stripe.clone(),
        col_stripes: col_stripes.clone(),
        values: fx_vals
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
        notes: Default::default(),
    };
    let mat_se = StataMatrix {
        rows: 1,
        cols: k,
        row_stripes: row_stripe.clone(),
        col_stripes: col_stripes.clone(),
        values: se_vals
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    MatrixCell::Finite(v)
                } else {
                    MatrixCell::Missing(StataMissing::Dot)
                }
            })
            .collect(),
        notes: Default::default(),
    };
    let mat_x = StataMatrix {
        rows: 1,
        cols: k,
        row_stripes: row_stripe,
        col_stripes,
        values: x_vals.iter().map(|&v| MatrixCell::Finite(v)).collect(),
        notes: Default::default(),
    };

    let model_depvar = e
        .get_macro("depvar")
        .map(str::to_string)
        .unwrap_or_else(|| model.depvar.clone());
    let label_p = if let Some(ref octx) = ordered_ctx {
        if octx.is_xb {
            "Linear prediction (cutpoints excluded)".to_string()
        } else {
            format!("Pr({model_depvar}=={})", fmt_g(octx.cats[octx.outcome_idx]))
        }
    } else {
        match response {
            Response::Linear if e_cmd == "ivprobit" => {
                if pred_opt
                    .as_deref()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("xb"))
                {
                    "Linear prediction".to_string()
                } else {
                    "Fitted values".to_string()
                }
            }
            Response::Probit if e_cmd == "ivprobit" => {
                if pred_opt
                    .as_deref()
                    .is_some_and(|s| s.to_ascii_lowercase().contains("fixedasf"))
                {
                    "Fixed structural function probabilities".to_string()
                } else {
                    "Average structural function probabilities".to_string()
                }
            }
            Response::Linear
            | Response::HetProbitXb
            | Response::Eq1Linear
            | Response::Eq2Linear
            | Response::HeckmanYcond
            | Response::HeckmanYexpected
            | Response::HeckmanMills
            | Response::Treated { .. }
            | Response::ZeroInflated { .. }
            | Response::SurvivalTime { .. } => "Linear prediction".to_string(),
            Response::HetProbitCm => format!("Conditional mean of {model_depvar}"),
            Response::HetProbitSigma => "Sigma".to_string(),
            Response::Probit | Response::Logistic if e_cmd == "fracreg" => {
                format!("Conditional mean of {model_depvar}")
            }
            Response::Probit
            | Response::Logistic
            | Response::IvprobitAsf
            | Response::BvnProb { .. }
            | Response::BvnCond { .. }
            | Response::Eq1Probit
            | Response::Eq2Probit => {
                format!("Pr({model_depvar})")
            }
            Response::RandomMean | Response::ReLogitPr { .. } | Response::ReProbitPr { .. } => {
                format!("Pr({model_depvar}=1)")
            }
            Response::PoissonExp | Response::ShiftedExp { .. } => {
                "Predicted number of events".to_string()
            }
            Response::TobitPr { ll, ul, .. }
            | Response::TobitYstar { ll, ul, .. }
            | Response::TobitE { ll, ul, .. } => {
                tobit_predict_label(response, &model_depvar, ll, ul)
            }
        }
    };
    let dummy_macro = dummy_flags
        .iter()
        .map(|f| format!(" {f}"))
        .collect::<String>();
    let vars_macro = selected_flags
        .iter()
        .map(|&s| if s { "1" } else { "0" })
        .collect::<Vec<_>>()
        .join(" ");

    // Append `e(Xmfx_*)` into live `e()` without destroying model `e(b)`, `e(V)`, `e(cmd)`,
    // clearing stale `Xmfx_*` matrices from any prior `mfx` invocation.
    {
        let er = session.e_returns_mut();
        for old_k in [
            "Xmfx_dydx",
            "Xmfx_se_dydx",
            "Xmfx_eyex",
            "Xmfx_se_eyex",
            "Xmfx_dyex",
            "Xmfx_se_dyex",
            "Xmfx_eydx",
            "Xmfx_se_eydx",
        ] {
            er.matrices.remove(old_k);
        }
        er.set_scalar("Xmfx_y".to_string(), StataScalar::from_f64(y_x));
        er.set_macro("Xmfx_cmd".to_string(), "mfx".to_string());
        er.set_macro("Xmfx_type".to_string(), type_str.to_string());
        er.set_macro(
            "Xmfx_discrete".to_string(),
            if discrete && (ordered_ctx.is_none() || deriv_kind == DerivKind::Dydx) {
                "discrete"
            } else {
                "nodiscrete"
            }
            .to_string(),
        );
        er.set_macro("Xmfx_method".to_string(), "linear".to_string());
        er.set_macro("Xmfx_label_p".to_string(), label_p.clone());
        er.set_macro("Xmfx_dummy".to_string(), dummy_macro);
        er.set_macro("Xmfx_variables".to_string(), vars_macro);
        er.set_matrix(format!("Xmfx_{type_str}"), mat_fx);
        if !nose {
            er.set_matrix(format!("Xmfx_se_{type_str}"), mat_se);
        }
        er.set_matrix("Xmfx_X".to_string(), mat_x);
    }

    if session.output_enabled() {
        let z_crit = std_normal().inverse_cdf(1.0 - (1.0 - level / 100.0) / 2.0);
        session.write_output_line("");
        session.write_output_line(&format!("Marginal effects after {e_cmd}"));
        session.write_output_line(&format!("      y  = {label_p} (predict)"));
        session.write_output_line(&format!("         = {y_x:.8}"));
        session.write_output_line(
            "------------------------------------------------------------------------------",
        );
        session.write_output_line(&format!(
            "{:<12} | {:>10} {:>10} {:>7} {:>6}   [{:>2.0}% Conf. Interval] {:>9}",
            "variable", type_str, "Std. err.", "z", "P>|z|", level, "X"
        ));
        session.write_output_line(
            "-------------+----------------------------------------------------------------",
        );
        for i in 0..k {
            if !selected_flags[i] {
                continue;
            }
            let fv = fx_vals[i];
            let sv = se_vals[i];
            let zv = if sv > 0.0 { fv / sv } else { f64::NAN };
            let pv = if zv.is_finite() {
                2.0 * std_normal().cdf(-zv.abs())
            } else {
                f64::NAN
            };
            let lo = fv - z_crit * sv;
            let hi = fv + z_crit * sv;
            let mark = if dummy_flags[i] == 1 { "*" } else { " " };
            session.write_output_line(&format!(
                "{:<11}{mark} | {:>10.6} {:>10.6} {:>7.2} {:>6.3}   {:>9.5} {:>9.5} {:>9.5}",
                covariates[i], fv, sv, zv, pv, lo, hi, x_vals[i]
            ));
        }
        session.write_output_line(
            "------------------------------------------------------------------------------",
        );
    }
    session.r_returns_mut().clear();
    Ok(())
}

/// Execute legacy `dprobit depvar [indepvars] [if] [in] [weight] [, at(matname) classic ...]`:
/// fits `probit` and reports/posts marginal effects `e(dfdx)`, `e(se_dfdx)`, `e(mns)`, `e(pbar)`,
/// `e(xbar)`, `e(offbar)`, `e(dummy)` with `e(cmd) = "dprobit"`, and supports replay with
/// `level()`, `classic`, and `at()`.
pub fn exec_dprobit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    if main_raw.trim().is_empty() {
        if session.e_returns().get_macro("cmd") != Some("dprobit") {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        let mut at_mat_name: Option<String> = None;
        let mut classic = false;
        let mut level = crate::runtime::ado_spine::confidence_level(session);
        for opt in parse_options(opts_raw)? {
            let l = opt.name.to_ascii_lowercase();
            if l == "at" {
                let name = opt.arg.as_deref().map(str::trim).unwrap_or("");
                if name.is_empty() {
                    return Err(SessionError::runtime(198, "at() requires a matrix name"));
                }
                at_mat_name = Some(name.to_string());
            } else if l.len() >= 3 && "classic".starts_with(&l) {
                classic = true;
            } else if crate::estimation::result::is_level_option(&l) {
                level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
            } else {
                return Err(SessionError::runtime(
                    198,
                    format!("option {} not allowed", opt.raw_name),
                ));
            }
        }
        return compute_and_post_dprobit_effects(session, at_mat_name.as_deref(), classic, level);
    }
    let mut at_mat_name: Option<String> = None;
    let mut classic = false;
    let mut used_legacy_cluster_opt = false;
    let mut level = crate::runtime::ado_spine::confidence_level(session);
    let mut pass_opts: Vec<String> = Vec::new();
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "at" {
            let name = opt.arg.as_deref().map(str::trim).unwrap_or("");
            if name.is_empty() {
                return Err(SessionError::runtime(198, "at() requires a matrix name"));
            }
            at_mat_name = Some(name.to_string());
        } else if l.len() >= 3 && "classic".starts_with(&l) {
            classic = true;
        } else if l.len() >= 5 && "noconstant".starts_with(&l) {
            return Err(SessionError::runtime(
                399,
                "noconstant is not allowed with dprobit",
            ));
        } else {
            if l.len() >= 2 && "cluster".starts_with(&l) {
                used_legacy_cluster_opt = true;
            }
            if crate::estimation::result::is_level_option(&l) {
                level = crate::estimation::result::parse_level_option(opt.arg.as_deref())?;
            }
            match opt.arg {
                Some(ref a) => pass_opts.push(format!("{}({a})", opt.raw_name)),
                None => pass_opts.push(opt.raw_name.clone()),
            }
        }
    }
    // Black-box Stata 19.5: legacy `dprobit` rejects factor-variable operators (`i.`, `#`, `c.`),
    // `[aw]`/`[iw]` weights with r(101) (even when placed after `if`/`in`, while bare `[w=...]`
    // defaults to `fweight`), a single-variable (depvar-only) varlist with r(102), and a missing
    // `at()` matrix with r(111) before running `probit` (preserving prior `e()`).
    let (main_no_wt, weight_spec) = crate::estimation::sample::extract_weight_clause_with_default(
        main_raw.trim(),
        crate::estimation::sample::WeightKind::Frequency,
    )?;
    let (varlist_no_wt, _, _) = crate::commands::extract_if_in(&main_no_wt)?;
    if let Some(ref w) = weight_spec
        && matches!(
            w.kind,
            crate::estimation::sample::WeightKind::Analytic
                | crate::estimation::sample::WeightKind::Importance
        )
    {
        return Err(SessionError::runtime(
            101,
            format!("{} not allowed", w.kind.stata_name()),
        ));
    }
    if varlist_no_wt
        .split_whitespace()
        .any(|t| t.contains('#') || t.contains('.'))
    {
        return Err(SessionError::runtime(
            101,
            "factor-variable operators not allowed with dprobit",
        ));
    }
    if varlist_no_wt.split_whitespace().count() < 2
        && let Ok(expanded_vars) =
            crate::commands::resolve_varlist(session.dataset(), &varlist_no_wt, false)
        && expanded_vars.len() < 2
    {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if let Some(ref mname) = at_mat_name
        && session.matrix(mname).is_none()
    {
        return Err(SessionError::runtime(
            111,
            format!("matrix {mname} not found"),
        ));
    }
    let probit_rest = if pass_opts.is_empty() {
        main_raw.trim().to_string()
    } else {
        format!("{}, {}", main_raw.trim(), pass_opts.join(" "))
    };
    let prev_out = session.output_enabled();
    session.set_output_enabled(false);
    let fit_res = crate::estimation::probit::exec_probit(session, &probit_rest);
    session.set_output_enabled(prev_out);
    fit_res?;

    session.materialize_deferred_esample();
    let mut model = session
        .active_estimation()
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    if let Some(live) = session.e_sample()
        && live.len() == session.dataset().n_obs()
    {
        model.esample = live.to_vec();
    }
    let e = session.e_returns().clone();
    let design = model.design.clone();
    let p = model.b.len();
    if design.columns.len() != p {
        return Err(SessionError::runtime(
            459,
            "probit design does not match e(b)",
        ));
    }
    let wtype_str = e.get_macro("wtype").unwrap_or("").trim().to_string();
    let weight_ast = if wtype_str.is_empty() {
        None
    } else {
        let wexp = e.get_macro("wexp").unwrap_or("").trim();
        let rhs = wexp.strip_prefix('=').unwrap_or(wexp).trim();
        if rhs.is_empty() {
            None
        } else {
            Some(crate::runtime::expr::parse_expr(rhs)?)
        }
    };
    let est_offset = parse_model_offset(&e);
    let depvar = model.depvar.clone();

    // Compute sample weighted means for each design column and depvar, and the unweighted
    // e(sample) mean for offset (black-box Stata 19.5 `dprobit` `e(offbar)` is unweighted
    // even under `[pw]` and `[fw]`).
    let mut rows = Vec::new();
    let mut weights = Vec::new();
    let mut y_wsum = 0.0_f64;
    let mut off_sum = 0.0_f64;
    for (row, &in_s) in model.esample.iter().enumerate() {
        if !in_s {
            continue;
        }
        let w = match &weight_ast {
            Some(ast) => match crate::runtime::expr::eval_expr(ast, session, Some(row))? {
                crate::dataset::StataValue::Numeric(StataNum::Finite(v)) if v > 0.0 => v,
                _ => continue,
            },
            None => 1.0,
        };
        let yv = match session
            .dataset()
            .variable(&depvar)
            .and_then(|v| v.data().get_num(row))
        {
            Some(StataNum::Finite(v)) => {
                if v != 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            _ => continue,
        };
        let off = match &est_offset {
            Some((ov, is_log)) => match session
                .dataset()
                .variable(ov)
                .and_then(|v| v.data().get_num(row))
            {
                Some(StataNum::Finite(v)) if !*is_log || v > 0.0 => {
                    if *is_log {
                        v.ln()
                    } else {
                        v
                    }
                }
                _ => continue,
            },
            None => 0.0,
        };
        rows.push(row);
        weights.push(w);
        y_wsum += w * yv;
        off_sum += off;
    }
    if rows.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let wsum: f64 = weights.iter().sum();
    let pbar = y_wsum / wsum;
    let offbar = off_sum / (rows.len() as f64);

    // Evaluate each column's mean and binary-dummy indicator over e(sample).
    let covariates = referenced_vars(&design);
    let mut col_means = vec![0.0_f64; p];
    let mut col_has0 = vec![false; p];
    let mut col_has1 = vec![false; p];
    let mut col_only01 = vec![true; p];
    let empty_fixed: HashMap<String, Cov> = HashMap::new();
    for (&r, &w) in rows.iter().zip(&weights) {
        let mut obs = HashMap::with_capacity(covariates.len());
        for vn in &covariates {
            if let Some(StataNum::Finite(v)) = session
                .dataset()
                .variable(vn)
                .and_then(|var| var.data().get_num(r))
            {
                obs.insert(vn.clone(), v);
            }
        }
        let c = active_only(
            &design,
            Env {
                observed: &obs,
                fixed: &empty_fixed,
            }
            .raw_columns(&design),
        );
        for j in 0..p {
            let v = c[j];
            col_means[j] += w * v;
            if (v - 0.0).abs() < 1e-12 {
                col_has0[j] = true;
            } else if (v - 1.0).abs() < 1e-12 {
                col_has1[j] = true;
            } else {
                col_only01[j] = false;
            }
        }
    }
    for m_val in &mut col_means {
        *m_val /= wsum;
    }

    // Active (non-omitted) indices exclude collinear and perfect-prediction dropped columns.
    // Black-box Stata 19.5: legacy `dprobit` drops omitted columns from `e(b)` and `e(V)` and
    // strips the `depvar:` equation prefix so `e(b)`, `e(V)`, and `e(mns)` share identical
    // unprefixed active column stripes.
    let active_all: Vec<usize> = (0..p).filter(|&j| !design.columns[j].is_omitted).collect();
    let k_act = active_all.len();
    let act_stripes: Vec<(String, String)> = active_all
        .iter()
        .map(|&j| (String::new(), model.stripes[j].1.clone()))
        .collect();
    let b_act: Vec<f64> = active_all.iter().map(|&j| model.b[j]).collect();
    let mut v_act = vec![0.0_f64; k_act * k_act];
    for (ri, &r) in active_all.iter().enumerate() {
        for (ci, &c) in active_all.iter().enumerate() {
            v_act[ri * k_act + ci] = model.v[r * p + c];
        }
    }
    let mns_act: Vec<f64> = active_all.iter().map(|&j| col_means[j]).collect();
    let xbar = dot(&mns_act, &b_act) + offbar;

    let mut dummy_flags: Vec<usize> = Vec::with_capacity(k_act);
    for &j in &active_all {
        let is_cons = matches!(
            design.columns[j].components.as_slice(),
            [FittedComponent::Constant]
        );
        let is_01_dummy = !is_cons && col_only01[j] && col_has0[j] && col_has1[j];
        dummy_flags.push(usize::from(is_01_dummy));
    }
    let dummy_str = dummy_flags
        .iter()
        .map(|d| format!(" {d}"))
        .collect::<String>();

    let row_stripe = vec![(String::new(), "r1".to_string())];
    let mat_b = StataMatrix {
        rows: 1,
        cols: k_act,
        row_stripes: vec![(String::new(), "y1".to_string())],
        col_stripes: act_stripes.clone(),
        values: b_act.iter().map(|&v| MatrixCell::Finite(v)).collect(),
        notes: Default::default(),
    };
    let mat_v = StataMatrix {
        rows: k_act,
        cols: k_act,
        row_stripes: act_stripes.clone(),
        col_stripes: act_stripes.clone(),
        values: v_act.iter().map(|&v| MatrixCell::Finite(v)).collect(),
        notes: Default::default(),
    };
    let mat_mns = StataMatrix {
        rows: 1,
        cols: k_act,
        row_stripes: row_stripe,
        col_stripes: act_stripes.clone(),
        values: mns_act.iter().map(|&v| MatrixCell::Finite(v)).collect(),
        notes: Default::default(),
    };

    // Black-box Stata 19.5: `dprobit` posts only its own compact `e()` return set (no `e(rc)`,
    // `e(rank)`, `e(ic)`, `e(k*)`, `e(noconstant)`, `e(consonly)`, `e(converged)`, `e(p)`,
    // `e(ml_method)`, `e(opt)`, `e(technique)`, `e(which)`, `e(V_modelbased)`, `e(gradient)`,
    // `e(ilog)`, or `e(Cns)` inherited from internal `probit`), posts `e(at) = normal(eta_at)`
    // when `at()` is specified, rescales `[pw]` log-pseudolikelihoods to sum-to-`N` weights, and
    // posts `e(vce) = "robust"` for legacy `cluster(var)` (vs `"cluster"` for `vce(cluster var)`).
    const DPROBIT_SCALARS: &[&str] = &[
        "N", "N_cdf", "N_cds", "N_clust", "at", "chi2", "df_m", "ll", "ll_0", "r2_p", "pbar",
        "xbar", "offbar",
    ];
    const DPROBIT_MACROS: &[&str] = &[
        "cmd",
        "cmdline",
        "depvar",
        "title",
        "chi2type",
        "crittype",
        "vce",
        "vcetype",
        "clustvar",
        "offset",
        "wtype",
        "wexp",
        "predict",
        "estat_cmd",
        "properties",
        "dummy",
    ];
    const DPROBIT_MATRICES: &[&str] = &["b", "V", "dfdx", "se_dfdx", "mns", "rules"];

    {
        let er = session.e_returns_mut();
        er.set_macro("cmd".to_string(), "dprobit".to_string());
        er.set_macro(
            "cmdline".to_string(),
            format!("dprobit {}", rest.trim()).trim().to_string(),
        );
        er.set_macro("dummy".to_string(), dummy_str);
        if used_legacy_cluster_opt {
            er.set_macro("vce".to_string(), "robust".to_string());
        }
        if wtype_str == "pweight" && wsum > 0.0 {
            let pw_scale = (rows.len() as f64) / wsum;
            for key in ["ll", "ll_0"] {
                if let Some(StataScalar::Float(v)) = er.get_scalar(key).cloned() {
                    er.set_scalar(key.to_string(), StataScalar::from_f64(v * pw_scale));
                }
            }
        }
        er.set_scalar("pbar".to_string(), StataScalar::from_f64(pbar));
        er.set_scalar("xbar".to_string(), StataScalar::from_f64(xbar));
        er.set_scalar("offbar".to_string(), StataScalar::from_f64(offbar));
        er.set_matrix("b", mat_b);
        er.set_matrix("V", mat_v);
        er.set_matrix("mns", mat_mns);
        er.scalars.retain_names(|k| DPROBIT_SCALARS.contains(&k));
        er.scalar_order
            .retain(|k| DPROBIT_SCALARS.contains(&k.as_str()));
        er.macros
            .retain(|k, _| DPROBIT_MACROS.contains(&k.as_str()));
        er.matrices
            .retain(|k, _| DPROBIT_MATRICES.contains(&k.as_str()));
    }
    {
        let mut act_design = design;
        act_design.columns = active_all
            .iter()
            .map(|&j| {
                let mut col = act_design.columns[j].clone();
                col.stripe.0.clear();
                col
            })
            .collect();
        let synced_er = session.e_returns().clone();
        model.cmd = "dprobit".to_string();
        model.b = b_act;
        model.v = v_act;
        model.stripes = act_stripes;
        model.design = act_design;
        model.scalars = synced_er.scalars.into();
        model.macros = synced_er.macros;
        model.extra_matrices = synced_er
            .matrices
            .into_iter()
            .filter(|(k, _)| k != "b" && k != "V")
            .collect();
        session.set_active_estimation(Some(model));
    }

    compute_and_post_dprobit_effects(session, at_mat_name.as_deref(), classic, level)
}

/// Shared marginal-effect computation, posting, and display for initial `dprobit` and
/// `dprobit [, at(matname) classic level(#)]` replay. Reads `e(b)`, `e(V)`, `e(mns)`, `e(dummy)`,
/// `e(offbar)`, `e(pbar)`, and `e(xbar)` so `at()` validation errors preserve the active `dprobit`
/// base state cleanly and replay works even after `estimates restore`.
fn compute_and_post_dprobit_effects(
    session: &mut StataSession,
    at_mat_name: Option<&str>,
    classic: bool,
    level: f64,
) -> Result<(), SessionError> {
    let e = session.e_returns().clone();
    let b_mat = e
        .get_matrix("b")
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let v_mat = e
        .get_matrix("V")
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let mns_mat = e
        .get_matrix("mns")
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let p = b_mat.cols;
    if v_mat.rows != p || v_mat.cols != p || mns_mat.cols != p {
        return Err(SessionError::runtime(
            503,
            "dprobit matrices are not conformable",
        ));
    }
    let cell_to_f64 = |c: &MatrixCell| match c {
        MatrixCell::Finite(v) => *v,
        MatrixCell::Missing(_) => f64::NAN,
    };
    let b_vals: Vec<f64> = b_mat.values.iter().map(cell_to_f64).collect();
    let v_vals: Vec<f64> = v_mat.values.iter().map(cell_to_f64).collect();
    let col_means: Vec<f64> = mns_mat.values.iter().map(cell_to_f64).collect();
    let stripes = b_mat.col_stripes.clone();
    let offbar = match e.get_scalar("offbar") {
        Some(StataScalar::Float(v)) => *v,
        _ => 0.0,
    };
    let pbar = match e.get_scalar("pbar") {
        Some(StataScalar::Float(v)) => *v,
        _ => f64::NAN,
    };
    let xbar = match e.get_scalar("xbar") {
        Some(StataScalar::Float(v)) => *v,
        _ => dot(&col_means, &b_vals) + offbar,
    };
    let depvar = e.get_macro("depvar").unwrap_or("").to_string();
    let dummy_tokens: Vec<bool> = e
        .get_macro("dummy")
        .unwrap_or("")
        .split_whitespace()
        .map(|t| t == "1")
        .collect();
    let cons_idx = stripes.iter().rposition(|(_, n)| n == "_cons");
    let non_cons_indices: Vec<usize> = (0..p).filter(|&j| Some(j) != cons_idx).collect();

    let mut eval_point = col_means;
    if let Some(mname) = at_mat_name {
        let mat = session
            .matrix(mname)
            .ok_or_else(|| SessionError::runtime(111, format!("matrix {mname} not found")))?
            .clone();
        if mat.rows != 1 || (mat.cols != p && mat.cols != non_cons_indices.len()) {
            return Err(SessionError::runtime(
                503,
                "at() matrix length does not match model covariates",
            ));
        }
        let vals: Vec<f64> = mat.values.iter().map(cell_to_f64).collect();
        if vals.len() == p {
            if let Some(ci) = cons_idx {
                let vc = vals[ci];
                if !vc.is_finite() || (vc - 1.0).abs() > 1e-12 {
                    return Err(SessionError::runtime(
                        598,
                        "constant term in at() must equal 1",
                    ));
                }
            }
            eval_point = vals;
        } else {
            for (&j, &v) in non_cons_indices.iter().zip(&vals) {
                eval_point[j] = v;
            }
        }
    }

    // With `classic`, all columns (including dummies) use continuous derivatives and `_cons` is
    // included as the last column of `e(dfdx)` / `e(se_dfdx)`.
    let target_indices: Vec<usize> = if classic {
        (0..p).collect()
    } else {
        non_cons_indices
    };
    if target_indices.is_empty() {
        return Err(SessionError::runtime(111, "no variables remain in model"));
    }

    let eta_at = dot(&eval_point, &b_vals) + offbar;
    let norm = std_normal();
    let phi_at = if eta_at.is_finite() {
        norm.pdf(eta_at)
    } else {
        f64::NAN
    };

    let mut is_dummy_col = vec![false; p];
    for (j, slot) in is_dummy_col.iter_mut().enumerate() {
        let is_01 = dummy_tokens.get(j).copied().unwrap_or(false) && Some(j) != cons_idx;
        *slot = !classic && is_01;
    }

    let k = target_indices.len();
    let mut dfdx_vals = Vec::with_capacity(k);
    let mut se_dfdx_vals = Vec::with_capacity(k);
    let mut dfdx_stripes = Vec::with_capacity(k);
    for &j in &target_indices {
        dfdx_stripes.push((String::new(), stripes[j].1.clone()));
        let mut grad = vec![0.0_f64; p];
        let val = if is_dummy_col[j] {
            let mut x1 = eval_point.clone();
            let mut x0 = eval_point.clone();
            x1[j] = 1.0;
            x0[j] = 0.0;
            let eta1 = dot(&x1, &b_vals) + offbar;
            let eta0 = dot(&x0, &b_vals) + offbar;
            if eta1.is_finite() && eta0.is_finite() {
                let p1 = norm.pdf(eta1);
                let p0 = norm.pdf(eta0);
                for c in 0..p {
                    grad[c] = p1 * x1[c] - p0 * x0[c];
                }
                if eta_at.is_finite() {
                    norm.cdf(eta1) - norm.cdf(eta0)
                } else {
                    f64::NAN
                }
            } else {
                grad.fill(f64::NAN);
                f64::NAN
            }
        } else if eta_at.is_finite() {
            let bj = b_vals[j];
            for c in 0..p {
                let delta = if c == j { 1.0 } else { 0.0 };
                grad[c] = phi_at * (delta - eta_at * bj * eval_point[c]);
            }
            phi_at * bj
        } else {
            grad.fill(f64::NAN);
            f64::NAN
        };
        let se = if grad.iter().all(|g| g.is_finite()) {
            let mut var = 0.0_f64;
            for r in 0..p {
                let gr = grad[r];
                if gr == 0.0 {
                    continue;
                }
                for (c, &gc) in grad.iter().enumerate().take(p) {
                    var += gr * v_vals[r * p + c] * gc;
                }
            }
            if var.is_finite() {
                var.max(0.0).sqrt()
            } else {
                f64::NAN
            }
        } else {
            f64::NAN
        };
        dfdx_vals.push(val);
        se_dfdx_vals.push(se);
    }

    let f64_to_cell = |v: f64| {
        if v.is_finite() {
            MatrixCell::Finite(v)
        } else {
            MatrixCell::Missing(StataMissing::Dot)
        }
    };
    let row_stripe = vec![(String::new(), "r1".to_string())];
    let mat_dfdx = StataMatrix {
        rows: 1,
        cols: k,
        row_stripes: row_stripe.clone(),
        col_stripes: dfdx_stripes.clone(),
        values: dfdx_vals.iter().copied().map(f64_to_cell).collect(),
        notes: Default::default(),
    };
    let mat_se_dfdx = StataMatrix {
        rows: 1,
        cols: k,
        row_stripes: row_stripe,
        col_stripes: dfdx_stripes.clone(),
        values: se_dfdx_vals.iter().copied().map(f64_to_cell).collect(),
        notes: Default::default(),
    };

    {
        let er = session.e_returns_mut();
        if at_mat_name.is_some() {
            let at_prob = if eta_at.is_finite() {
                norm.cdf(eta_at)
            } else {
                f64::NAN
            };
            er.set_scalar("at".to_string(), StataScalar::from_f64(at_prob));
        }
        er.set_matrix("dfdx", mat_dfdx);
        er.set_matrix("se_dfdx", mat_se_dfdx);
    }
    if let Some(mut active) = session.active_estimation().cloned() {
        let synced_er = session.e_returns().clone();
        active.scalars = synced_er.scalars.into();
        active.macros = synced_er.macros;
        active.extra_matrices = synced_er
            .matrices
            .into_iter()
            .filter(|(k, _)| k != "b" && k != "V")
            .collect();
        session.set_active_estimation(Some(active));
    }

    if session.output_enabled() {
        let z_crit = norm.inverse_cdf(1.0 - (1.0 - level / 100.0) / 2.0);
        session.write_output_line("");
        session.write_output_line("Probit regression, reporting marginal effects");
        session.write_output_line(
            "------------------------------------------------------------------------------",
        );
        session.write_output_line(&format!(
            "{:<12} | {:>10} {:>10} {:>7} {:>6}   {:>9}   [{:>2.0}% Conf. Interval]",
            depvar, "dF/dx", "Std. err.", "z", "P>|z|", "x-bar", level
        ));
        session.write_output_line(
            "-------------+----------------------------------------------------------------",
        );
        for (i, &j) in target_indices.iter().enumerate() {
            let fv = dfdx_vals[i];
            let sv = se_dfdx_vals[i];
            let zv = if sv.is_finite() && sv > 0.0 {
                b_vals[j] / v_vals[j * p + j].max(0.0).sqrt()
            } else {
                f64::NAN
            };
            let pv = if zv.is_finite() {
                2.0 * norm.cdf(-zv.abs())
            } else {
                f64::NAN
            };
            let lo = fv - z_crit * sv;
            let hi = fv + z_crit * sv;
            let mark = if is_dummy_col[j] { "*" } else { " " };
            session.write_output_line(&format!(
                "{:<11}{mark} | {:>10.6} {:>10.6} {:>7.2} {:>6.3}   {:>9.5}   {:>9.5} {:>9.5}",
                dfdx_stripes[i].1, fv, sv, zv, pv, eval_point[j], lo, hi
            ));
        }
        session.write_output_line(
            "------------------------------------------------------------------------------",
        );
        session.write_output_line(&format!("   obs. P | {:>10.7}", pbar));
        session.write_output_line(&format!("  pred. P | {:>10.7}  (at x-bar)", norm.cdf(xbar)));
    }
    Ok(())
}

/// Whether `outreg2` options request `tstat`, `ci`, `pval`/`pvalue`, or `stats(...)`, in which
/// case SSC `outreg2` after `dprobit` uses the underlying probit z-statistic (`se_eff = |dfdx/z|`)
/// rather than the default `e(se_dfdx)`.
fn outreg2_uses_probit_z(rest: &str) -> bool {
    let (_, opts_raw) = split_options(rest);
    let Ok(opts) = parse_options(opts_raw) else {
        return false;
    };
    opts.iter().any(|opt| {
        let l = opt.name.to_ascii_lowercase();
        matches!(
            l.as_str(),
            "tstat" | "pval" | "pvalue" | "ci" | "stats" | "stat"
        )
    })
}

/// Build the `(b, V)` projection (`e(dfdx)` and effective diagonal variance, dropping `_cons`)
/// that Stata's `outreg2` reports for `dprobit` estimation results.
fn build_dprobit_outreg2_bv(
    er: &crate::session::ReturnStore,
    use_probit_z: bool,
) -> Option<(StataMatrix, StataMatrix)> {
    if !er
        .get_macro("cmd")
        .is_some_and(|c| c.eq_ignore_ascii_case("dprobit"))
    {
        return None;
    }
    let dfdx = er.get_matrix("dfdx")?;
    let se_dfdx = er.get_matrix("se_dfdx")?;
    let orig_b = er.get_matrix("b");
    let orig_v = er.get_matrix("V");
    let mut keep_cols = Vec::with_capacity(dfdx.cols);
    for (j, (_, name)) in dfdx.col_stripes.iter().enumerate() {
        if name != "_cons" {
            keep_cols.push(j);
        }
    }
    let m = keep_cols.len();
    let col_stripes: Vec<(String, String)> = keep_cols
        .iter()
        .map(|&j| dfdx.col_stripes[j].clone())
        .collect();
    let b_vals: Vec<MatrixCell> = keep_cols
        .iter()
        .map(|&j| {
            dfdx.values
                .get(j)
                .copied()
                .unwrap_or(MatrixCell::Finite(0.0))
        })
        .collect();
    let mut v_vals = vec![MatrixCell::Finite(0.0); m * m];
    for (idx, &j) in keep_cols.iter().enumerate() {
        let se_eff = if use_probit_z
            && let Some(MatrixCell::Finite(df_val)) = dfdx.values.get(j)
            && df_val.is_finite()
            && let (Some(bm), Some(vm)) = (orig_b, orig_v)
            && let Some(pj) = bm
                .col_stripes
                .iter()
                .position(|(_, nm)| nm == &dfdx.col_stripes[j].1)
            && let (Some(MatrixCell::Finite(bp)), Some(MatrixCell::Finite(vp))) =
                (bm.values.get(pj), vm.values.get(pj * vm.cols + pj))
            && *vp > 0.0
            && bp.is_finite()
            && vp.is_finite()
        {
            let zp = bp / vp.sqrt();
            if zp.is_finite() && zp.abs() > 0.0 {
                Some((df_val / zp).abs())
            } else {
                None
            }
        } else {
            None
        };
        let se = se_eff.or_else(|| match se_dfdx.values.get(j) {
            Some(MatrixCell::Finite(s)) if s.is_finite() => Some(*s),
            _ => None,
        });
        if let Some(s) = se {
            v_vals[idx * m + idx] = MatrixCell::Finite(s * s);
        }
    }
    let b_mat = StataMatrix {
        rows: 1,
        cols: m,
        row_stripes: vec![(String::new(), "y1".to_string())],
        col_stripes: col_stripes.clone(),
        values: b_vals,
        notes: Default::default(),
    };
    let v_mat = StataMatrix {
        rows: m,
        cols: m,
        row_stripes: col_stripes.clone(),
        col_stripes,
        values: v_vals,
        notes: Default::default(),
    };
    Some((b_mat, v_mat))
}

/// Temporarily project `e(dfdx)` / effective `e(V)` onto `e(b)` / `e(V)` for any active or stored
/// `dprobit` result while `outreg2` runs, unconditionally restoring the original probit `e(b)` /
/// `e(V)` on exit.
pub fn with_dprobit_outreg2_view<F, R>(session: &mut StataSession, rest: &str, f: F) -> R
where
    F: FnOnce(&mut StataSession) -> R,
{
    let use_probit_z = outreg2_uses_probit_z(rest);
    let active_saved =
        build_dprobit_outreg2_bv(session.e_returns(), use_probit_z).map(|(b_view, v_view)| {
            let er = session.e_returns_mut();
            let orig_b = er.get_matrix("b").cloned();
            let orig_v = er.get_matrix("V").cloned();
            er.set_matrix("b", b_view);
            er.set_matrix("V", v_view);
            (orig_b, orig_v)
        });

    let mut stored_saved: Vec<(String, Option<StataMatrix>, Option<StataMatrix>)> = Vec::new();
    for (name, slot) in session.stored_estimates_mut().iter_mut() {
        if let Some((b_view, v_view)) = build_dprobit_outreg2_bv(&slot.e_returns, use_probit_z) {
            let orig_b = slot.e_returns.get_matrix("b").cloned();
            let orig_v = slot.e_returns.get_matrix("V").cloned();
            slot.e_returns.set_matrix("b", b_view);
            slot.e_returns.set_matrix("V", v_view);
            stored_saved.push((name.clone(), orig_b, orig_v));
        }
    }

    let result = f(session);

    if let Some((orig_b, orig_v)) = active_saved {
        let er = session.e_returns_mut();
        if let Some(b) = orig_b {
            er.set_matrix("b", b);
        }
        if let Some(v) = orig_v {
            er.set_matrix("V", v);
        }
    }
    for (name, orig_b, orig_v) in stored_saved {
        if let Some(slot) = session.stored_estimates_mut().get_mut(&name) {
            if let Some(b) = orig_b {
                slot.e_returns.set_matrix("b", b);
            }
            if let Some(v) = orig_v {
                slot.e_returns.set_matrix("V", v);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic generator for designs, environments and rows.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: u64) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from((self.0 >> 33) % n).unwrap()
        }

        fn pick<T: Copy>(&mut self, from: &[T]) -> T {
            from[self.below(from.len() as u64)]
        }
    }

    /// Bit patterns, with every NaN alike (its payload depends on operand order alone).
    fn bits(values: &[f64]) -> Vec<u64> {
        let canonical = |v: &f64| if v.is_nan() { f64::NAN } else { *v };
        values.iter().map(|v| canonical(v).to_bits()).collect()
    }

    /// Every name shape `Env` resolves: plain, time-series operated, a level treated as a
    /// covariate (`1.g`), and one that is neither observed nor fixed.
    const VARS: [&str; 7] = ["x", "z", "g", "h", "L.x", "1.g", "absent"];
    const VALUES: [f64; 12] = [
        0.0,
        -0.0,
        1.0,
        2.0,
        3.0,
        -1.0,
        0.1,
        1.7e-300,
        -2.5e200,
        1e19,
        f64::INFINITY,
        f64::NAN,
    ];

    fn random_design(rng: &mut Lcg) -> FittedDesignSpec {
        let columns = (0..1 + rng.below(12))
            .map(|_| FittedColumnSpec {
                stripe: (String::new(), "c".to_string()),
                components: (0..rng.below(5))
                    .map(|_| match rng.below(5) {
                        0 => FittedComponent::Constant,
                        1 | 2 => FittedComponent::Continuous {
                            var: rng.pick(&VARS).to_string(),
                            omitted_tag: false,
                        },
                        _ => FittedComponent::FactorLevel {
                            var: rng.pick(&VARS).to_string(),
                            level: rng.pick(&[-1, 0, 1, 2, 3, i64::MAX]),
                            tag: LevelTag::Normal,
                        },
                    })
                    .collect(),
                is_base: false,
                is_omitted: rng.below(4) == 0,
                is_duplicate: false,
                is_empty: false,
                drops_predicted_obs: false,
                perfect_pred_kept_value: 0.0,
            })
            .collect();
        FittedDesignSpec {
            equation: String::new(),
            columns,
            factor_levels: BTreeMap::new(),
            include_constant: false,
            aliases: None,
            alias_snapshot: None,
        }
    }

    fn random_env(rng: &mut Lcg) -> HashMap<String, Cov> {
        let mut fixed = HashMap::new();
        for var in VARS {
            let weights = vec![(1, 0.25), (2, rng.pick(&VALUES)), (3, 1.0 / 3.0)];
            let cov = match rng.below(8) {
                0 | 1 => Cov::Value(rng.pick(&VALUES)),
                2 => Cov::Mix(weights),
                3 => Cov::Balanced(weights),
                _ => continue,
            };
            fixed.insert(var.to_string(), cov);
        }
        fixed
    }

    #[test]
    fn design_plan_matches_the_environment_bit_for_bit() {
        let mut rng = Lcg(279);
        let names: Vec<String> = ["x", "g", "z", "h", "L.x", "g"].map(String::from).to_vec();
        for _ in 0..4000 {
            let design = random_design(&mut rng);
            let fixed = random_env(&mut rng);
            let mut table = ObsTable::new(&names);
            assert_eq!(table.width(), 5);
            for _ in 0..4 {
                let row: Vec<f64> = (0..5).map(|_| rng.pick(&VALUES)).collect();
                table.push(&row);
            }
            let x = rng.pick(&["x", "g", "1.g", "2.h", "L.x", "absent"]);
            let mut plan = DesignPlan::new(&design, &table, &fixed, Some(x), &MovedLags::default());
            let mut without_x =
                DesignPlan::new(&design, &table, &fixed, None, &MovedLags::default());
            // Reload the first row last: nothing may leak from one observation to the next.
            for idx in [0, 1, 2, 3, 0] {
                let observed: HashMap<String, f64> = names
                    .iter()
                    .map(|n| (n.clone(), table.column(n)(idx)))
                    .collect();
                let env = Env {
                    observed: &observed,
                    fixed: &fixed,
                };
                plan.load(table.row(idx));
                without_x.load(table.row(idx));
                let raw = env.raw_columns(&design);
                assert_eq!(bits(&plan.raw), bits(&raw), "{design:?} {fixed:?}");
                assert_eq!(bits(&without_x.raw), bits(&raw), "{design:?} {fixed:?}");
                assert_eq!(bits(&plan.active), bits(&active_only(&design, raw)));
                assert_eq!(
                    bits(&plan.deriv),
                    bits(&env.derivatives(&design, x)),
                    "d/d{x} {design:?} {fixed:?}"
                );
                assert_eq!(bits(&[plan.x]), bits(&[env.value(x)]), "{x} {fixed:?}");
            }
        }
    }

    #[test]
    fn response_jet_matches_the_separate_derivatives() {
        let (ll, ul, sigma) = (Some(0.0), Some(4.0), 1.3);
        let (sigma_u, n_quad) = (0.8, 7);
        let responses = [
            Response::Linear,
            Response::Logistic,
            Response::Probit,
            Response::PoissonExp,
            Response::TobitPr { ll, ul, sigma },
            Response::TobitYstar { ll, ul, sigma },
            Response::TobitE { ll, ul, sigma },
            Response::ReLogitPr {
                sigma_u,
                anc_kind: ReAncKind::LogVar,
                n_quad,
            },
            Response::ReProbitPr { sigma_u, n_quad },
        ];
        for (i, response) in responses.into_iter().enumerate() {
            for z in [-800.0, -37.5, -1.25, -0.0, 0.0, 0.3, 2.0, 40.0, 800.0] {
                let (g, g1, g2) = response.jet(z);
                assert_eq!(
                    bits(&[g, g1, g2]),
                    bits(&[response.g(z), response.g1(z), response.g2(z)]),
                    "response {i} at {z}"
                );
            }
        }
    }
}
