//! `zinb` and `zip`: zero-inflated negative binomial and Poisson regression.
//!
//! An observation is zero for sure with probability `F(z*g)` (`logit`, or `probit`), and else comes
//! from the mean-dispersion negative binomial model of `nbreg`, or from the model of `poisson`.
//! Every rule named "black-box" was measured on Stata 19.5 with synthetic data. The parts that
//! `cloglog` shares (options, optimizer, `e()`) are here too.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::vmath;
use statrs::function::gamma::{gamma_lr, gamma_ur, ln_gamma};

use crate::commands::{extract_if_in, resolve_varlist, resolve_varlist_repeats, split_options};
use crate::dataset::StataDataset;
use crate::estimation::count_censored::{
    build_offset_vec, compute_vce, resolve_ml_vce, try_replay_cmd, validate_ml_vce, wald_model_test,
};
use crate::estimation::count_rows::{Column, Counts, MeanDispersion};
use crate::estimation::design_rows::{DesignRows, no_products};
use crate::estimation::factor::{
    BaseSpec, ExpandedDesignMatrix, FactorAtom, FittedColumnSpec, FittedComponent,
    FittedDesignSpec, InteractionTerm, LevelTag, ParsedTermList, expand_design_matrix,
    expand_design_matrix_with_bases, expand_plain_wildcards, parse_factor_varlist,
};
use crate::estimation::heavy_math::{aux_column_spec, combine_designs, norm_cdf, norm_pdf};
use crate::estimation::ml_common::{
    MlDerivs, MlFit, MlProblem, ModelData, ModelDataSpec, VceSpec, abbrev, build_model_data,
    chi2_tail, cluster_groups, effective_n, embed, gather_x, mat_vec, parse_iterate, parse_vce,
    put, put_macros, put_weight_macros, row_matrix, screen_collinear, sym_eigen,
    sym_invsym_pivoted, validate_syntax_if_in_weight,
};
use crate::estimation::ordered_products::Cells;
use crate::estimation::result::{
    DEFAULT_CONFIDENCE_LEVEL, DisplayOptions, EstimationResult, FeKeyAtom, PredictionLink,
    parse_level_option,
};
use crate::estimation::row_blocks::{
    Block, ROWS, add_index, add_up, in_row_order, needs_scores, weigh,
};
use crate::estimation::sample::{
    SampleIndexMap, WeightKind, WeightSpec, extract_weight_clause_with_default,
};
use crate::runtime::ado_loader::{OptionToken, split_option_tokens};
use crate::runtime::expr_ext::{DisplayFormat, parse_display_format};
use crate::session::{CancelToken, MatrixCell, SessionError, StataMatrix, StataSession};

/// Length of `e(ilog)`.
const LOGGED: usize = 20;

/// Options that change only what is printed, which a replay takes too: the shortest spelling of
/// each, and whether it needs an argument. Those without one may follow a `no`.
const DISPLAYED: [(&str, usize, bool); 20] = [
    ("allbaselevels", 7, false),
    ("baselevels", 4, false),
    ("cformat", 7, true),
    ("ci", 2, false),
    ("cnsreport", 4, false),
    ("coeflegend", 5, false),
    ("eform", 2, false),
    ("emptycells", 5, false),
    ("fvlabel", 5, false),
    ("fvwrap", 6, true),
    ("fvwrapon", 8, true),
    ("irr", 3, false),
    ("level", 1, true),
    ("lstretch", 8, false),
    ("omitted", 4, false),
    ("pformat", 7, true),
    ("pvalues", 2, false),
    ("selegend", 8, false),
    ("sformat", 7, true),
    ("vsquish", 7, false),
];

/// All other options.
const OPTIONS: [(&str, usize, bool); 33] = [
    ("asis", 4, false),
    ("cluster", 2, true),
    ("collinear", 3, false),
    ("constant", 3, false),
    ("constraints", 5, true),
    ("difficult", 3, false),
    ("dots", 4, false),
    ("exposure", 3, true),
    ("forcevuong", 10, false),
    ("from", 4, true),
    ("gradient", 4, false),
    ("gtolerance", 4, true),
    ("hessian", 4, false),
    ("inflate", 3, true),
    ("iterate", 4, true),
    ("log", 2, false),
    ("ltolerance", 4, true),
    ("nrtolerance", 5, true),
    ("nrtolerance", 5, false),
    ("offset", 3, true),
    ("probit", 6, false),
    ("qtolerance", 4, true),
    ("robust", 1, false),
    ("score", 2, true),
    ("shownrtolerance", 6, false),
    ("showstep", 8, false),
    ("showtolerance", 7, false),
    ("technique", 4, true),
    ("tolerance", 3, true),
    ("trace", 2, false),
    ("vce", 3, true),
    ("vuong", 5, false),
    ("zip", 3, false),
];

/// Whether an option of the tables belongs to another command than `command`.
fn is_foreign(option: &str, command: &str) -> bool {
    match option {
        "asis" | "eform" | "score" => command != "cloglog",
        "exposure" | "forcevuong" | "inflate" | "irr" | "probit" | "vuong" => command == "cloglog",
        "zip" => command != "zinb",
        _ => false,
    }
}

/// Stata's largest number.
const LARGEST: f64 = f64::MAX / 2.0;

/// Probability of a sure zero at index `zeta`.
pub(crate) fn inflation(probit: bool, zeta: f64) -> f64 {
    if probit {
        norm_cdf(zeta)
    } else {
        1.0 / (1.0 + (-zeta).exp())
    }
}

/// `P(Y = k)` of a Poisson variable. Black-box: for a `k > 0`, the limits are those of `poissonp()`.
pub(crate) fn poisson_exactly(k: u64, mu: f64) -> Option<f64> {
    if k == 0 {
        return mu.is_finite().then(|| (-mu).exp());
    }
    let y = k as f64;
    let known = (1e-10..=1e8).contains(&mu) && y <= 1e9;
    known.then(|| (y * mu.ln() - mu - ln_gamma(y + 1.0)).exp())
}

/// `P(lo <= Y <= hi)` of a Poisson variable, without an upper limit if `hi` is `None`. Black-box:
/// the difference of two `poisson()`, or `poissontail()`, with their limits.
pub(crate) fn poisson_between(lo: u64, hi: Option<u64>, mu: f64) -> Option<f64> {
    let known = (1e-10..9007199254740991.0).contains(&mu);
    known.then(|| match (lo, hi) {
        (0, Some(hi)) => gamma_ur(hi as f64 + 1.0, mu),
        (_, Some(hi)) => gamma_ur(hi as f64 + 1.0, mu) - gamma_ur(lo as f64, mu),
        (0, None) => 1.0,
        (_, None) => gamma_lr(lo as f64, mu),
    })
}

/// Log likelihood of a row, its first and its second derivatives with respect to the count index,
/// the inflation index and `ln(alpha)`.
type Observation = (f64, [f64; 3], [[f64; 3]; 3]);

/// The columns of a block for the numbers of an [`Observation`]: the log likelihood, the first
/// derivatives, and the second ones on and above the diagonal.
const TERMS: usize = 10;

/// Puts those numbers of row `k` into `terms` that it has space for.
fn put_observation(terms: &mut [Column], k: usize, (ll, d, dd): Observation) {
    let [[ee, ez, et], [_, zz, zt], [_, _, tt]] = dd;
    let row = [ll, d[0], d[1], d[2], ee, ez, et, zz, zt, tt];
    terms.iter_mut().zip(row).for_each(|(term, v)| term[k] = v);
}

struct ZinbMl<'a> {
    /// The regressors of the count and of the inflation equation.
    x: DesignRows<'a>,
    z: DesignRows<'a>,
    px: usize,
    pz: usize,
    /// The model has no parameter `ln(alpha)`: the zero-inflated Poisson model.
    zip: bool,
    /// The model has no inflation equation at all, not even one without parameters.
    count_only: bool,
    probit: bool,
    counts: &'a Counts<'a>,
    w: &'a [f64],
    off: &'a [f64],
    off2: &'a [f64],
    /// The rows that the likelihood does not cover, in order.
    left_out: &'a [usize],
}

/// The parameters of the count model and what all rows share there.
enum CountModel<'a> {
    Poisson,
    MeanDispersion(MeanDispersion<'a>),
}

/// `ln_gamma(1.0)`, which is not exactly 0.
fn ln_gamma_of_1() -> f64 {
    ln_gamma(1.0)
}

/// Rows of a model with a logit inflation equation, far from its limits: the numbers of
/// [`ZinbMl::mixture`]. `count` has those of the count model. The result tells the rows where the
/// second derivatives of a zero outcome are lost.
struct LogitRows<'a> {
    y: &'a [f64],
    zeta: &'a Column,
    count: &'a [Column; 6],
    terms: &'a mut [Column],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for LogitRows<'_> {
    type Output = [bool; ROWS];

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> Self::Output {
        let Self {
            y,
            zeta,
            count: [count, c_e, c_t, c_ee, c_et, c_tt],
            terms,
        } = self;
        let n = y.len();
        let mut odd = [false; ROWS];
        let (mut grown, mut shrunk) = (*zeta, zeta.map(|zeta| -zeta));
        vmath::exp(&mut grown[..n]);
        vmath::exp(&mut shrunk[..n]);
        // `ln(1-F)`
        let mut ln_other = [0.0; ROWS];
        for k in 0..n {
            ln_other[k] = if zeta[k] > 0.0 { shrunk[k] } else { grown[k] };
        }
        vmath::ln_1p(&mut ln_other[..n]);
        for k in 0..n {
            ln_other[k] = if zeta[k] > 0.0 {
                -zeta[k] - ln_other[k]
            } else {
                -ln_other[k]
            };
        }
        // `F`, its density and the derivative of that.
        let [mut sure, mut f, mut df] = [[0.0; ROWS]; 3];
        for k in 0..n {
            sure[k] = 1.0 / (1.0 + shrunk[k]);
            f[k] = sure[k] * (1.0 / (1.0 + grown[k]));
            df[k] = f[k] * (1.0 - 2.0 * sure[k]);
        }
        for k in 0..n {
            terms[0][k] = count[k] + ln_other[k];
        }
        if let [_, d_e, d_z, d_t, ee, ez, et, zz, zt, tt] = &mut *terms {
            for k in 0..n {
                (d_e[k], d_z[k], d_t[k]) = (c_e[k], -sure[k], c_t[k]);
                (ee[k], ez[k], et[k]) = (c_ee[k], 0.0, c_et[k]);
                (zz[k], zt[k], tt[k]) = (-f[k], 0.0, c_tt[k]);
            }
        }

        // The zero outcomes.
        let (mut zeros, mut m) = ([0_u16; ROWS], 0);
        for (k, &y) in y.iter().enumerate() {
            zeros[m] = k as u16;
            m += usize::from(y == 0.0);
        }
        let zeros = &zeros[..m];
        let ln_gamma_of_1 = ln_gamma_of_1();
        let [mut zero, mut both, mut all] = [[0.0; ROWS]; 3];
        for (j, &k) in zeros.iter().enumerate() {
            let k = usize::from(k);
            zero[j] = count[k] + ln_gamma_of_1;
            both[j] = ln_other[k] + zero[j];
        }
        vmath::exp(&mut both[..m]);
        for (j, &k) in zeros.iter().enumerate() {
            all[j] = sure[usize::from(k)] + both[j];
        }
        let mut ll = all;
        vmath::ln(&mut ll[..m]);
        for (&k, ll) in zeros.iter().zip(ll) {
            terms[0][usize::from(k)] = ll;
        }
        if let [_, d_e, d_z, d_t, ee, ez, et, zz, zt, tt] = terms {
            vmath::exp(&mut zero[..m]);
            for (j, &k) in zeros.iter().enumerate() {
                let k = usize::from(k);
                odd[k] = 1.0 + grown[k] == 1.0 && 1.0 - zero[j] == 1.0;
                let mixed = ZeroOutcome {
                    zero: zero[j],
                    both: both[j],
                    all: all[j],
                    f: f[k],
                    df: df[k],
                };
                let count = [c_e[k], c_t[k], c_ee[k], c_et[k], c_tt[k]];
                let [e, z, t] = mixed.first(count);
                (d_e[k], d_z[k], d_t[k]) = (e, z, t);
                [[ee[k], ez[k], et[k]], [_, zz[k], zt[k]], [_, _, tt[k]]] = mixed.second(count);
            }
        }
        odd
    }
}

/// A zero outcome, which has two ways to be one.
#[derive(Clone, Copy)]
struct ZeroOutcome {
    /// Probability of a zero in the count model, times that of an outcome from there, and the
    /// probability of a zero of either kind.
    zero: f64,
    both: f64,
    all: f64,
    /// Density of the inflation index, and its derivative.
    f: f64,
    df: f64,
}

impl ZeroOutcome {
    /// First derivatives of the log likelihood, given those of the count model.
    #[inline(always)]
    fn first(self, [c_e, c_t, ..]: [f64; 5]) -> [f64; 3] {
        let own = self.both / self.all;
        // Black-box: `1 - zero` is exactly 0 for a row that is zero for sure either way, unlike
        // `-expm1(count)`; `direction` depends on it.
        [
            own * c_e,
            self.f * ((1.0 - self.zero) / self.all),
            own * c_t,
        ]
    }

    /// Second derivatives, given all of the count model.
    #[inline(always)]
    fn second(self, [c_e, c_t, c_ee, c_et, c_tt]: [f64; 5]) -> [[f64; 3]; 3] {
        let Self {
            zero, all, f, df, ..
        } = self;
        let own = self.both / all;
        let (rest, both) = ((1.0 - zero) / all, own * (1.0 - own));
        let g_z = f * rest;
        let cross = -(f / all) * (zero / all);
        [
            [
                own * c_ee + both * c_e * c_e,
                cross * c_e,
                own * c_et + both * c_e * c_t,
            ],
            [cross * c_e, df * rest - g_z * g_z, cross * c_t],
            [
                own * c_et + both * c_e * c_t,
                cross * c_t,
                own * c_tt + both * c_t * c_t,
            ],
        ]
    }
}

impl ZinbMl<'_> {
    /// `ln(alpha)` in the parameters `b`, if the model has it.
    fn theta(&self, b: &[f64]) -> Option<f64> {
        let theta = *b.get(self.px + self.pz)?;
        // Black-box: beyond these limits `ln(alpha)` changes nothing, not even the derivatives.
        Some(if self.count_only {
            theta
        } else {
            theta.clamp(-18.0, 18.0)
        })
    }

    /// The count model at `theta`, with derivatives or without.
    fn count_model(&self, theta: Option<f64>, derivs: bool) -> CountModel<'_> {
        match theta {
            Some(theta) => CountModel::MeanDispersion(self.counts.mean_dispersion(theta, derivs)),
            None => CountModel::Poisson,
        }
    }

    /// Calls `take` with the numbers of every block of rows at `b`, in row order: the log likelihood
    /// of each row, times its weight, and if a block has [`TERMS`] the derivatives, the second ones
    /// times minus the weight. All are 0 for a row that is left out.
    fn for_each_block<const K: usize>(
        &self,
        b: &[f64],
        weighted: bool,
        take: impl FnMut(Range<usize>, &Block<K>),
    ) {
        let theta = self.theta(b);
        let model = self.count_model(theta, K > 1);
        let compute = |rows: Range<usize>, terms: &mut Block<K>| {
            self.block(b, theta, &model, rows.clone(), terms);
            if weighted {
                weigh(&self.w[rows.clone()], 3, terms);
            }
            let from = self.left_out.partition_point(|&i| i < rows.start);
            for &i in self.left_out[from..].iter().take_while(|&&i| i < rows.end) {
                terms.iter_mut().for_each(|v| v[i - rows.start] = 0.0);
            }
            rows.len()
        };
        in_row_order(self.w.len(), self.x.threads(), compute, take);
    }

    /// The numbers of [`Self::observation`] for each of the `rows`.
    fn block<const K: usize>(
        &self,
        b: &[f64],
        theta: Option<f64>,
        model: &CountModel<'_>,
        rows: Range<usize>,
        terms: &mut Block<K>,
    ) {
        let n = rows.len();
        let index = |x: &DesignRows<'_>, b: &[f64], off: &[f64]| {
            let mut index = [no_products(); ROWS];
            x.add_dots(rows.clone(), b, &mut index[..n]);
            let off = off[rows.clone()].iter();
            index.iter_mut().zip(off).for_each(|(sum, off)| *sum += off);
            index
        };
        let eta = index(&self.x, &b[..self.px], self.off);
        let zeta = index(&self.z, &b[self.px..][..self.pz], self.off2);
        let mut count = [[0.0; ROWS]; 6];
        let numbers = if K > 1 { 6 } else { 1 };
        match model {
            CountModel::MeanDispersion(model) => {
                model.rows(rows.clone(), &eta, &mut count[..numbers]);
            }
            CountModel::Poisson => {
                let [ll, d_eta, _, d2_eta, _, _] = &mut count;
                let mut mu = [0.0; ROWS];
                self.counts.poisson(rows.clone(), &eta, &mut mu, ll);
                let y = &self.counts.y[rows.clone()];
                for (k, y) in y.iter().enumerate().take(if K > 1 { n } else { 0 }) {
                    (d_eta[k], d2_eta[k]) = (y - mu[k], -mu[k]);
                }
            }
        }
        let y = &self.counts.y[rows];
        let count_at = |k: usize| count.each_ref().map(|v| v[k]);
        if self.count_only || self.probit {
            for (k, &y) in y.iter().enumerate() {
                let row = self.mixture(y, eta[k], zeta[k], theta, || count_at(k));
                put_observation(terms, k, row);
            }
            return;
        }
        let odd = Arch::new().dispatch(LogitRows {
            y,
            zeta: &zeta,
            count: &count,
            terms: &mut terms[..],
        });
        // Far from all limits of `mixture`: no exponential, and no product of them, overflows, and
        // no sum with 1 loses the other number.
        let ln_alpha = theta.unwrap_or(0.0);
        for (k, &y) in y.iter().enumerate() {
            let inside = (eta[k].abs() < 300.0)
                & (zeta[k].abs() < 700.0)
                & ((eta[k] + ln_alpha > -36.0) | (y == 0.0) | self.zip);
            if !inside || odd[k] {
                let row = self.mixture(y, eta[k], zeta[k], theta, || count_at(k));
                put_observation(terms, k, row);
            }
        }
    }

    /// A row with outcome `y` at its count index `eta`, its inflation index `zeta` and `theta`,
    /// `ln(alpha)` within its limits. `count` has the numbers of the count model: the log likelihood
    /// and its derivatives, in the order of `nb2_obs_derivs`.
    fn mixture(
        &self,
        y: f64,
        eta: f64,
        zeta: f64,
        theta: Option<f64>,
        count: impl Fn() -> [f64; 6],
    ) -> Observation {
        let missing = (f64::NEG_INFINITY, [0.0; 3], [[0.0; 3]; 3]);
        // Black-box: Stata has no likelihood where the mean overflows.
        if eta > 709.0 {
            return missing;
        }
        let mu = eta.exp();
        let [count, c_e, c_t, c_ee, c_et, c_tt] = count();
        if self.count_only {
            let second = [[c_ee, 0.0, c_et], [0.0; 3], [c_et, 0.0, c_tt]];
            return (count, [c_e, 0.0, c_t], second);
        }
        // Black-box: nor where its product with `alpha` does, or where that product is lost in
        // `1 + alpha*mu` and the outcome is not zero.
        let alpha = theta.map(f64::exp);
        let lost = |alpha: f64| alpha * mu > LARGEST || (y > 0.0 && 1.0 + alpha * mu == 1.0);
        if alpha.is_some_and(lost) {
            return missing;
        }
        // Without the rounding error of `ln(0!)`: a mean of 0 makes a zero outcome certain.
        let count = match y {
            0.0 => count + ln_gamma_of_1(),
            _ => count,
        };
        // Black-box: `exp()` of the index overflows there, and so does `exp(-zeta)` for a zero
        // outcome. Stata has no likelihood at such a point.
        if !self.probit && (zeta > 709.0 || (zeta < -709.0 && y == 0.0)) {
            return missing;
        }
        let sure = inflation(self.probit, zeta);
        // `ln(1-F)`, `-ln(1-F)'`, the density and its derivative.
        let (ln_other, hazard, f, df) = if self.probit {
            // Black-box: `1-F` is exactly 0 from an index of 8.3 on, and then a positive outcome
            // has no likelihood either.
            let (f, other) = (norm_pdf(zeta), 1.0 - sure);
            if other == 0.0 && y > 0.0 {
                return missing;
            }
            (other.ln(), f / other, f, -zeta * f)
        } else {
            let f = sure * inflation(false, -zeta);
            let ln_other = if zeta > 0.0 {
                -zeta - (-zeta).exp().ln_1p()
            } else {
                -zeta.exp().ln_1p()
            };
            (ln_other, sure, f, f * (1.0 - 2.0 * sure))
        };
        if y > 0.0 {
            let slope = if self.probit {
                hazard * (hazard - zeta)
            } else {
                f
            };
            let second = [[c_ee, 0.0, c_et], [0.0, -slope, 0.0], [c_et, 0.0, c_tt]];
            return (count + ln_other, [c_e, -hazard, c_t], second);
        }
        let zero = count.exp();
        let both = (ln_other + count).exp();
        let all = sure + both;
        // Black-box: the second derivatives for a zero outcome overflow much earlier. They are also
        // missing where both ways to a zero are so unlikely that `1 - (1-F)*(1-zero)` is exactly 0,
        // or, with `probit`, the square of their sum.
        let steep = match alpha {
            Some(alpha) => mu / alpha * mu > LARGEST,
            None => ln_other.exp() * mu * mu > f64::MAX,
        };
        let lost = if self.probit {
            all * all == 0.0
        } else {
            1.0 + zeta.exp() == 1.0 && 1.0 - zero == 1.0
        };
        let mixed = ZeroOutcome {
            zero,
            both,
            all,
            f,
            df,
        };
        let count = [c_e, c_t, c_ee, c_et, c_tt];
        let second = if steep || lost {
            [[f64::NAN; 3]; 3]
        } else {
            mixed.second(count)
        };
        (all.ln(), mixed.first(count), second)
    }

    fn scores(&self, b: &[f64]) -> Vec<f64> {
        let n = self.w.len();
        let mut out = Vec::with_capacity((n - self.left_out.len()) * self.dim());
        let mut left_out = self.left_out.iter().peekable();
        self.for_each_block(b, false, |rows, terms: &Block<TERMS>| {
            for (k, i) in rows.enumerate() {
                if left_out.next_if_eq(&&i).is_some() {
                    continue;
                }
                let (d_eta, d_zeta, d_theta) = (terms[1][k], terms[2][k], terms[3][k]);
                out.extend(self.x.row(i).iter().map(|x| d_eta * x));
                out.extend(self.z.row(i).iter().map(|z| d_zeta * z));
                out.extend((!self.zip).then_some(d_theta));
            }
        });
        out
    }
}

impl MlProblem for ZinbMl<'_> {
    fn dim(&self) -> usize {
        self.px + self.pz + usize::from(!self.zip)
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        let mut ll = 0.0;
        self.for_each_block(b, true, |rows, [terms]: &Block<1>| {
            add_up(&mut ll, &terms[..rows.len()]);
        });
        if ll.is_finite() {
            ll
        } else {
            f64::NEG_INFINITY
        }
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let p = self.dim();
        let (x, z, px, own) = (&self.x, &self.z, self.px, self.px + self.pz);
        let (mut ll, mut grad, mut neg_h) = (0.0, vec![0.0; p], vec![0.0; p * p]);
        let mut xx = x.block_products(x, Cells::All);
        let mut xz = x.block_products(z, Cells::All);
        let mut zx = z.block_products(x, Cells::All);
        let mut zz = z.block_products(z, Cells::All);
        // The cells of `ln(alpha)`.
        let mut last = vec![0.0; own + 1];
        self.for_each_block(b, true, |rows, terms: &Block<TERMS>| {
            let [l, d_e, d_z, d_t, ee, ez, et, zz_, zt, tt] =
                terms.each_ref().map(|v| &v[..rows.len()]);
            add_up(&mut ll, l);
            add_index(x, px, &rows, d_e, &mut grad[..px]);
            xx.add(rows.start, ee, &mut neg_h, p);
            if self.pz > 0 {
                add_index(z, self.pz, &rows, d_z, &mut grad[px..own]);
                xz.add(rows.start, ez, &mut neg_h[px..], p);
                zx.add(rows.start, ez, &mut neg_h[px * p..], p);
                zz.add(rows.start, zz_, &mut neg_h[px * p + px..], p);
            }
            if !self.zip {
                add_up(&mut grad[own], d_t);
                add_index(x, px, &rows, et, &mut last[..px]);
                add_index(z, self.pz, &rows, zt, &mut last[px..own]);
                add_up(&mut last[own], tt);
            }
        });
        xx.finish(&mut neg_h, p);
        if self.pz > 0 {
            xz.finish(&mut neg_h[px..], p);
            zx.finish(&mut neg_h[px * p..], p);
            zz.finish(&mut neg_h[px * p + px..], p);
        }
        if !self.zip {
            for (a, &cell) in last.iter().enumerate() {
                (neg_h[a * p + own], neg_h[own * p + a]) = (cell, cell);
            }
        }
        // Black-box: `ln(alpha)` changes nothing below its limit. The slope that is left there is no
        // larger than Stata's rounding errors if it points further down, and never keeps a fit from
        // converging.
        if !self.zip && !self.count_only && b[p - 1] < -18.0 {
            grad[p - 1] = grad[p - 1].max(0.0);
        }
        MlDerivs { ll, grad, neg_h }
    }
}

/// When the optimizer stops: `tolerance()`, `ltolerance()`, `nrtolerance()`, `gtolerance()`,
/// `iterate()`.
#[derive(Clone, Copy)]
pub(crate) struct Stop {
    pub(crate) tol: f64,
    pub(crate) ltol: f64,
    pub(crate) nrtol: f64,
    pub(crate) gtol: f64,
    pub(crate) iterate: usize,
    /// `difficult`: another direction where the likelihood is not concave.
    pub(crate) hybrid: bool,
    /// Black-box (`cloglog, asis`): a perfect fit has converged, though it has no curvature, and so
    /// has a model without any slope.
    pub(crate) perfect: bool,
}

/// The defaults of `ml`.
pub(crate) const DEFAULT_STOP: Stop = Stop {
    tol: 1e-6,
    ltol: 1e-7,
    nrtol: 1e-5,
    gtol: f64::INFINITY,
    iterate: 300,
    hybrid: false,
    perfect: false,
};

/// A step of the optimizer and its slope.
struct Step {
    along: Vec<f64>,
    slope: f64,
    /// The full step is a good guess, unlike that of a direction alone.
    newton: bool,
}

/// The steps from `at`, to take one after the other, and whether the likelihood is concave there.
///
/// Black-box: elsewhere the diagonal `d` of the negative Hessian grows by `1.1*|d|`, then by
/// `2.2*|d|` of the new one, and so on until the matrix is positive definite. A parameter without
/// any curvature stays where it is, and a fit where that is true of all never converges. With
/// `difficult` the first step is Newton's along the eigenvectors of positive curvature, and the
/// second one is the gradient along those where it is negative or less than `1e-7` of the largest
/// one.
fn steps(at: &MlDerivs, p: usize, hybrid: bool) -> (Vec<Step>, bool) {
    let (mut h, mut factor) = (at.neg_h.clone(), 1.1);
    let curved = (0..p).filter(|a| h[a * (p + 1)] != 0.0).count();
    let step = |along: Vec<f64>, newton| {
        let slope = along.iter().zip(&at.grad).map(|(s, g)| s * g).sum();
        Step {
            along,
            slope,
            newton,
        }
    };
    let (mut inverse, mut rank) = sym_invsym_pivoted(&h, p);
    if hybrid && rank < curved {
        let (values, vectors) = sym_eigen(&h, p);
        let flat = 1e-7 * values.iter().fold(0.0, |most: f64, v| most.max(v.abs()));
        let (mut newton, mut gradient) = (vec![0.0; p], vec![0.0; p]);
        for (k, &value) in values.iter().enumerate() {
            let vector = (0..p).map(|a| vectors[a * p + k]);
            let along: f64 = vector.clone().zip(&at.grad).map(|(v, g)| v * g).sum();
            let (out, length) = if value > flat {
                (&mut newton, along / value)
            } else {
                (&mut gradient, along)
            };
            out.iter_mut()
                .zip(vector)
                .for_each(|(out, v)| *out += length * v);
        }
        return (vec![step(newton, true), step(gradient, false)], false);
    }
    let concave = rank == curved && curved > 0;
    while rank < curved && factor < 1e14 {
        (0..p).for_each(|a| h[a * (p + 1)] += factor * h[a * (p + 1)].abs());
        factor *= 2.0;
        (inverse, rank) = sym_invsym_pivoted(&h, p);
    }
    let along = mat_vec(&inverse, &at.grad, p);
    (vec![step(along, concave)], concave)
}

/// Newton's method the way Stata's `ml` runs it, and the log likelihood of every step
/// (`e(ilog)`); see `maximize_nbreg` for the rules where the likelihood is concave.
///
/// Black-box: the length of any other step starts where its slope promises 1% of the log
/// likelihood (after two iterations at most a tenth of the last relative gain, but at least
/// `1e-8`), and doubles for as long as that helps, or halves until it does.
pub(crate) fn maximize(
    prob: &impl MlProblem,
    mut b: Vec<f64>,
    stop: Stop,
    cancel: &CancelToken,
) -> Result<(MlFit, Vec<f64>), SessionError> {
    let p = b.len();
    let mut cur = prob.derivs(&b);
    let overflow = |at: &MlDerivs| at.neg_h.iter().any(|h| h.is_nan());
    if !cur.ll.is_finite() || overflow(&cur) {
        return Err(SessionError::runtime(1400, "initial values not feasible"));
    }
    let mut log = vec![cur.ll; usize::from(p > 0)];
    let (mut converged, mut iterations) = (p == 0, 0);
    let mut next = steps(&cur, p, stop.hybrid).0;
    while iterations < stop.iterate && !converged {
        cancel.check()?;
        let share = match log[..] {
            [_, .., before, now] if log.len() > 2 => 0.1 * (now - before).max(0.0) / before.abs(),
            _ => 0.01,
        };
        let change = |to: &[f64]| {
            let changes = b
                .iter()
                .zip(to)
                .map(|(b, c)| (c - b).abs() / (b.abs() + 1.0));
            changes.fold(0.0, f64::max)
        };
        let (mut moved, mut best) = (None, cur.ll);
        for (i, step) in next.iter().enumerate() {
            let from = moved.as_ref().unwrap_or(&b).clone();
            let at = |scale: f64| -> Vec<f64> {
                let pairs = from.iter().zip(&step.along);
                pairs.map(|(b, s)| b + scale * s).collect()
            };
            // Black-box: no step may lower the likelihood. In a tiny one, though, a loss in the
            // last digits is only rounding.
            let value = |scale: f64| {
                let to = at(scale);
                let rounding = if change(&to) < 1e-6 { 1e-13 } else { 0.0 };
                let ll = prob.loglik(&to);
                (ll, ll < best - rounding * best.abs())
            };
            let long =
                Some(share.clamp(1e-8, 0.01) * cur.ll.abs() / step.slope).filter(|s| s.is_finite());
            let (mut scale, mut more) = match long.unwrap_or(0.0) {
                _ if step.newton => (1.0, 0.125),
                long => (long, long),
            };
            let (mut ll, shorter) = value(scale);
            let mut lower = shorter;
            // Black-box: the second search of `difficult` gives up after ten lengths, the first
            // one after sixty. The estimates then stay where they are.
            let shortest = scale * 0.5_f64.powi(if i > 0 { 9 } else { 59 });
            while lower && scale > shortest {
                scale /= 2.0;
                (ll, lower) = value(scale);
            }
            while !shorter && more > 0.0 {
                let further = prob.loglik(&at(scale + more));
                // A gain in the last digits is only rounding.
                if further <= ll + 1e-15 * ll.abs() {
                    break;
                }
                ll = further;
                scale += more;
                more *= 2.0;
            }
            if !lower {
                (moved, best) = (Some(at(scale)), ll);
            }
        }
        iterations += 1;
        let Some(moved) = moved else {
            // No step helps, now or later.
            let left = (stop.iterate - iterations + 1).min(LOGGED);
            log.extend(vec![cur.ll; left]);
            iterations = stop.iterate;
            break;
        };
        let change = change(&moved);
        let last = cur.ll;
        b = moved;
        cur = prob.derivs(&b);
        // Black-box: no shorter step is tried then, and nothing is posted.
        if overflow(&cur) {
            let text = "the second derivatives overflow at the point the last step reached";
            return Err(SessionError::runtime(430, text));
        }
        log.push(cur.ll);
        let gain = (cur.ll - last) / (last.abs() + 1.0);
        let concave;
        (next, concave) = steps(&cur, p, stop.hybrid);
        let flat = |(g, b): (&f64, &f64)| (g * b).abs() <= stop.gtol;
        let perfect = cur.ll == 0.0 || cur.grad.iter().all(|g| *g == 0.0);
        converged = stop.perfect && perfect
            || concave
                && next[0].slope < stop.nrtol
                && (change <= stop.tol || gain.abs() <= stop.ltol)
                && cur.grad.iter().zip(&b).all(flat);
    }
    let fit = MlFit {
        b,
        derivs: cur,
        converged,
        iterations,
    };
    // Black-box: `e(ilog)` keeps the last steps.
    log.drain(..log.len().saturating_sub(LOGGED));
    log.resize(LOGGED, 0.0);
    Ok((fit, log))
}

/// Coefficients from which `poisson` starts without a constant, for the Poisson model `prob`.
///
/// Black-box (`iterate(0)`): a regression of `y/mean(y)` less the offset, and then one step of
/// Newton's method if the likelihood is better there.
fn poisson_start(prob: &ZinbMl<'_>) -> Vec<f64> {
    let (p, y) = (prob.px, prob.counts.y);
    let total: f64 = y.iter().zip(prob.w).map(|(y, w)| y * w).sum();
    let mean = total / prob.w.iter().sum::<f64>();
    let (mut squares, mut products) = (vec![0.0; p * p], vec![0.0; p]);
    (prob.x).add_products(prob.w, &prob.x, Cells::All, &mut squares, p);
    for (i, y) in y.iter().enumerate() {
        let outcome = y / mean - prob.off[i];
        prob.x.add_row(i, prob.w[i], outcome, &mut products);
    }
    let first = mat_vec(&sym_invsym_pivoted(&squares, p).0, &products, p);
    let at = prob.derivs(&first);
    let step = mat_vec(&sym_invsym_pivoted(&at.neg_h, p).0, &at.grad, p);
    let second: Vec<f64> = first.iter().zip(&step).map(|(b, step)| b + step).collect();
    if prob.loglik(&second) > at.ll {
        second
    } else {
        first
    }
}

/// The factor levels among the components of a column.
fn factor_levels(column: &FittedColumnSpec) -> impl Iterator<Item = (&str, i64, LevelTag)> {
    column.components.iter().filter_map(|c| match c {
        FittedComponent::FactorLevel { var, level, tag } => Some((var.as_str(), *level, *tag)),
        _ => None,
    })
}

/// The variable of a component.
pub(crate) fn variable(component: &FittedComponent) -> Option<&str> {
    match component {
        FittedComponent::Continuous { var, .. } | FittedComponent::FactorLevel { var, .. } => {
            Some(var)
        }
        FittedComponent::Constant => None,
    }
}

/// The sorted list of the variables in a column.
fn variables(column: &FittedColumnSpec) -> Vec<String> {
    let vars = column.components.iter().filter_map(variable);
    let mut vars: Vec<String> = vars.map(str::to_string).collect();
    vars.sort_unstable();
    vars
}

/// Give the levels in a column the tags that `tag_of` chooses, and the column its new name.
fn retag(column: &mut FittedColumnSpec, tag_of: impl Fn(&str, i64, LevelTag) -> LevelTag) {
    for component in &mut column.components {
        if let FittedComponent::FactorLevel { var, level, tag } = component {
            *tag = match tag_of(var, *level, *tag) {
                LevelTag::Normal if column.is_omitted => LevelTag::Omitted,
                tag => tag,
            };
        }
    }
    column.stripe.1 = FittedColumnSpec::format_stripe_term(&column.components, column.is_omitted);
}

/// The base that `ib#.`, `ib(last).`, `ibn.`, `1b.` or `1bn.` names.
fn base_in(atom: &FactorAtom) -> Option<BaseSpec> {
    match atom {
        FactorAtom::SingleLevel {
            base: true, level, ..
        } => Some(BaseSpec::Level(*level)),
        FactorAtom::SingleLevel {
            base_none: true, ..
        } => Some(BaseSpec::None),
        FactorAtom::Factor { base, .. } if *base != BaseSpec::Default => Some(*base),
        _ => None,
    }
}

/// The base that the terms name for the variable. There is only one (see `check_terms`).
pub(crate) fn named_base(terms: &[InteractionTerm], var: &str) -> Option<BaseSpec> {
    let mut atoms = terms.iter().flat_map(|term| &term.atoms);
    atoms.find_map(|atom| base_in(atom).filter(|_| atom.var_name() == var))
}

/// The single levels of each variable that are main effects.
pub(crate) fn main_levels(terms: &ParsedTermList) -> BTreeMap<&str, BTreeSet<i64>> {
    let mut levels = BTreeMap::<&str, BTreeSet<i64>>::new();
    for InteractionTerm { atoms, .. } in &terms.terms {
        if let [FactorAtom::SingleLevel { var, level, .. }] = &atoms[..] {
            levels.entry(var).or_default().insert(*level);
        }
    }
    levels
}

/// Whether the variable has a main effect.
fn has_main(terms: &ParsedTermList, var: &str) -> bool {
    let mut terms = terms.terms.iter();
    terms.any(|term| term.atoms.len() == 1 && term.atoms[0].var_name() == var)
}

/// The terms with a mark (`1b.f`) for each `ib1.f` that means a single level.
///
/// Black-box: that is so for main effects beside `1.f`, and if level 1 is the only one in the
/// sample. In the second case there is a main effect, it also is the mark in interactions without a
/// factor of several levels, and `i.f` is the same. The mark `1bn.f` says nothing if no term has
/// another level of `f`.
fn as_marks(terms: &ParsedTermList, in_sample: &BTreeMap<String, Vec<i64>>) -> ParsedTermList {
    let mains = main_levels(terms);
    let mut out = terms.clone();
    let open = lone_open(terms);
    for InteractionTerm { atoms, .. } in &mut out.terms {
        let several = |atom: &FactorAtom| {
            matches!(atom, FactorAtom::Factor { var, .. }
                if in_sample.get(var).is_some_and(|levels| levels.len() > 1))
        };
        let crossed = atoms.len() > 1 && atoms.iter().any(several);
        let of = atoms.clone();
        for atom in atoms.iter_mut() {
            let (var, base) = match atom {
                FactorAtom::SingleLevel { var, base_none, .. } => {
                    *base_none &= !open.contains(var);
                    continue;
                }
                FactorAtom::Factor { var, base, .. } => (var.clone(), *base),
                FactorAtom::Continuous { .. } => continue,
            };
            let level = match base {
                BaseSpec::Level(level) => Some(level),
                BaseSpec::Default => match named_base(&terms.terms, &var) {
                    Some(BaseSpec::Level(level)) => Some(level),
                    _ => None,
                },
                _ => None,
            };
            let Some(level) = level else {
                continue;
            };
            let main = mains.get(var.as_str());
            let only = in_sample
                .get(&var)
                .is_some_and(|levels| levels[..] == [level])
                && has_main(terms, &var)
                && main.is_none_or(|levels| *levels == BTreeSet::from([level]));
            let listed = base != BaseSpec::Default
                && of.len() == 1
                && main.is_some_and(|levels| *levels == BTreeSet::from([level]));
            if listed || only && !crossed {
                // `i.f` is no mark beside a written one (`i.f#1b.g`).
                let marked =
                    |atom: &FactorAtom| matches!(atom, FactorAtom::SingleLevel { base: true, .. });
                let mark = base != BaseSpec::Default || !of.iter().any(marked);
                *atom = single_level(var, level, mark);
            }
        }
    }
    out
}

/// Refuse interactions of the same variables that write a factor in different forms.
///
/// Stata reads those by codes of its own (`i.f#1.g 2.f#i.g` is `0.f#1.g 2.f#0.g`), so that its
/// columns are not the ones that the terms name. Lists of levels are fine, also with the marks that
/// `fvexpand` writes (`0b.f#0b.g 0b.f#1.g`), and so is `1.f#i.g 2.f#i.g`, but not with the variables
/// in another order. A mark is refused beside a base like `ib(last).` in one term as well.
fn refuse_mixed_forms(name: &str, terms: &ParsedTermList) -> Result<(), SessionError> {
    let base = |atom: &FactorAtom| match atom {
        FactorAtom::Factor { base, .. } => Some(*base),
        _ => None,
    };
    // The variables of a term, and how it writes its factors.
    let forms = |term: &InteractionTerm| {
        let atoms = term.atoms.iter();
        let mut vars: Vec<_> = atoms
            .map(|atom| (atom.is_factor(), atom.var_name().to_string()))
            .collect();
        vars.sort_unstable();
        let factors = term.atoms.iter().filter(|atom| atom.is_factor());
        let factors: Vec<_> = factors
            .map(|atom| (atom.var_name().to_string(), base(atom)))
            .collect();
        let mut sorted = factors.clone();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        (vars, factors, sorted)
    };
    let refused = |text: String| {
        let text = format!("{name} does not support {text}");
        Err(SessionError::runtime(199, text))
    };
    for (i, term) in terms.terms.iter().enumerate() {
        let (vars, factors, sorted) = forms(term);
        let mixed = |other: &InteractionTerm| {
            let other = forms(other);
            let usual = |(_, base): &(String, _)| *base == Some(BaseSpec::Default);
            let turned = factors != other.1 && !factors.iter().all(usual);
            vars.len() > 1 && vars == other.0 && (sorted != other.2 || turned)
        };
        if terms.terms[..i].iter().any(mixed) {
            let vars: Vec<&str> = term.atoms.iter().map(FactorAtom::var_name).collect();
            let vars = vars.join("#");
            return refused(format!("{vars} twice with different levels or bases"));
        }
        let mark = |atom: &FactorAtom| base(atom).is_none() && base_in(atom).is_some();
        let relative = |atom: &FactorAtom| base(atom).is_some_and(is_relative);
        if term.atoms.iter().any(mark) && term.atoms.iter().any(relative) {
            return refused("a marked level beside a base like ib(last). in one term".to_string());
        }
    }
    Ok(())
}

/// Refuse the lists for which `poisson` and `logit` choose other columns here than in Stata.
///
/// Black-box: `zip` and `cloglog` start from those commands. For `cloglog` a lone mark like `1b.f`
/// is an indicator, and so is `2.f` beside `ib2.f`. Both leave out other cells where an interaction
/// is the first term of a factor whose base is not in the sample, stands alone in this term
/// (`0.f#i.g`), or is named and the only level. Beside `1.f`, both estimate the cells of an `i.f`
/// that is crossed with such a base, and without a constant `cloglog` estimates the base too
/// (`ib2.f` where all are 2).
pub(crate) fn refuse_other_forms(
    name: &str,
    terms: &ParsedTermList,
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    design: &FittedDesignSpec,
) -> Result<(), SessionError> {
    refuse_mixed_forms(name, terms)?;
    let in_sample = &design.factor_levels;
    let (cloglog, shapes) = (name == "cloglog", shapes_of(terms));
    let base_of = |var: &str| match named_base(&terms.terms, var) {
        Some(BaseSpec::Level(level)) => Some(level),
        _ => fvset_level(dataset, var),
    };
    let only_base = |var: &str| {
        base_of(var).is_some_and(|base| in_sample.get(var).is_some_and(|all| *all == [base]))
    };
    let crossed = |var: &str| {
        let own = |atom: &FactorAtom| atom.is_factor() && atom.var_name() == var;
        let full = |atom: &FactorAtom| own(atom) && matches!(atom, FactorAtom::Factor { .. });
        let mut terms = terms.terms.iter().filter(|term| term.atoms.len() > 1);
        terms.any(|InteractionTerm { atoms, .. }| {
            let single = atoms.iter().any(|atom| only_base(atom.var_name()));
            cloglog && atoms.iter().any(full) || single && atoms.iter().any(own)
        })
    };
    let listed = |atom: &FactorAtom| match atom {
        FactorAtom::SingleLevel { var, level, .. } => in_list(&shapes, var, *level),
        _ => false,
    };
    for term in &terms.terms {
        let alone = term.atoms.len() == 1;
        let mut atoms = term.atoms.iter();
        let several = atoms.any(|a| listed(a) || matches!(a, FactorAtom::Factor { .. }));
        for atom in &term.atoms {
            let var = atom.var_name();
            let (named, base) = (named_base(&terms.terms, var), base_of(var));
            let is_level =
                |base: i64| matches!(atom, FactorAtom::SingleLevel { level, .. } if *level == base);
            let other = match atom {
                FactorAtom::SingleLevel { .. } if crossed(var) => true,
                FactorAtom::SingleLevel { .. } if base_in(atom).is_some() => {
                    (cloglog || !alone) && !listed(atom)
                }
                FactorAtom::SingleLevel { .. } => {
                    base.is_some_and(is_level) && (cloglog || named.is_none())
                        || named.is_some_and(is_relative)
                }
                _ => cloglog && !design.include_constant && only_base(var),
            };
            let first = || {
                let levels = &in_sample[var];
                let usual = base.or_else(|| usual_base(dataset, sample, var, levels));
                let unlike = |base: i64| {
                    !levels.contains(&base) || is_level(base) && several && !listed(atom)
                };
                levels.len() == 1 && (base.is_some() || listed(atom)) || usual.is_some_and(unlike)
            };
            if other || !alone && atom.is_factor() && crossed_first(terms, var) && first() {
                let text = format!("{name} does not support {var} in these forms");
                return Err(SessionError::runtime(199, text));
            }
        }
    }
    Ok(())
}

/// Omit the collinear columns in these rows and return the others.
pub(crate) fn screen_by_size(
    design: &mut ExpandedDesignMatrix,
    rows: &[usize],
    w: &[f64],
) -> Vec<usize> {
    screen_collinear(design, rows, w, false)
}

/// The indicator `1.f`, or the mark `1b.f`.
fn single_level(var: String, level: i64, base: bool) -> FactorAtom {
    FactorAtom::SingleLevel {
        var,
        level,
        base,
        base_none: false,
        omitted: base,
    }
}

/// The variables with a mark like `1bn.f` and no other level in any term.
fn lone_open(terms: &ParsedTermList) -> BTreeSet<String> {
    let mut open = BTreeSet::new();
    let mut levels = BTreeMap::<&str, BTreeSet<Option<i64>>>::new();
    for atom in terms.terms.iter().flat_map(|term| &term.atoms) {
        let level = match atom {
            FactorAtom::SingleLevel { level, .. } => Some(*level),
            _ => None,
        };
        levels.entry(atom.var_name()).or_default().insert(level);
        if matches!(
            atom,
            FactorAtom::SingleLevel {
                base_none: true,
                ..
            }
        ) {
            open.insert(atom.var_name().to_string());
        }
    }
    open.retain(|var| levels[var.as_str()].len() == 1);
    open
}

/// The terms with `0.f` for `ib(first).f` where level 0 is the only one in the sample, and `fvset`
/// names another level as the base.
///
/// Black-box: if there is a main effect, the other level is the base then (`0o.f=0 2b.f=0`).
fn as_level(
    terms: &ParsedTermList,
    dataset: &StataDataset,
    in_sample: &BTreeMap<String, Vec<i64>>,
) -> ParsedTermList {
    let mut out = terms.clone();
    for atom in out.terms.iter_mut().flat_map(|term| &mut term.atoms) {
        let FactorAtom::Factor { var, base, .. } = atom else {
            continue;
        };
        if let [level] = in_sample[var.as_str()][..]
            && is_relative(*base)
            && fvset_level(dataset, var).is_some_and(|base| base != level)
            && has_main(terms, var)
        {
            *atom = single_level(var.clone(), level, false);
        }
    }
    out
}

/// Whether the base is the first, the last or the most frequent level.
fn is_relative(base: BaseSpec) -> bool {
    matches!(base, BaseSpec::First | BaseSpec::Last | BaseSpec::Freq)
}

/// The terms with one for each level of a factor (`0.f#i.g 1b.f#i.g`) that has other levels in its
/// interactions than in the sample.
///
/// Black-box: beside main effects of single levels, a factor with a base that `ib#.`, `#b.` or
/// `fvset base #` names has those levels in its interactions. The base is there as well if it is in
/// the sample, or if the factor has a main effect before its interactions.
fn with_listed(
    terms: &ParsedTermList,
    dataset: &StataDataset,
    in_sample: &BTreeMap<String, Vec<i64>>,
) -> ParsedTermList {
    let mut all = BTreeMap::<&str, (i64, BTreeSet<i64>)>::new();
    for (var, mut levels) in main_levels(terms) {
        let base = match named_base(&terms.terms, var) {
            Some(BaseSpec::Level(level)) => Some(level),
            Some(_) => None,
            None => fvset_level(dataset, var),
        };
        if let Some(base) = base {
            if in_sample[var].contains(&base) || !crossed_first(terms, var) {
                levels.insert(base);
            }
            if levels.iter().any(|level| !in_sample[var].contains(level)) {
                levels.extend(&in_sample[var]);
                all.insert(var, (base, levels));
            }
        }
    }
    let mut out = Vec::new();
    for term in &terms.terms {
        let mut cells = vec![term.clone()];
        for (i, atom) in term.atoms.iter().enumerate() {
            let FactorAtom::Factor { var, .. } = atom else {
                continue;
            };
            let Some((base, levels)) = all.get(var.as_str()) else {
                continue;
            };
            if term.atoms.len() == 1 {
                continue;
            }
            let at = |cell: &InteractionTerm, level: i64| {
                let mut cell = cell.clone();
                cell.atoms[i] = single_level(var.clone(), level, level == *base);
                cell
            };
            let cell = |cell: InteractionTerm| levels.iter().map(move |&level| at(&cell, level));
            cells = cells.into_iter().flat_map(cell).collect();
        }
        out.extend(cells);
    }
    ParsedTermList { terms: out }
}

/// The single levels of each variable in the terms of each shape, which is the list of its variables.
/// Without any, all levels are there.
type Shapes = BTreeMap<(String, Vec<String>), BTreeSet<i64>>;

fn shapes_of(terms: &ParsedTermList) -> Shapes {
    let mut shapes = Shapes::new();
    for InteractionTerm { atoms, .. } in &terms.terms {
        let mut vars: Vec<String> = atoms.iter().map(|a| a.var_name().to_string()).collect();
        vars.sort_unstable();
        for atom in atoms {
            let key = (atom.var_name().to_string(), vars.clone());
            let levels = shapes.entry(key).or_default();
            if let FactorAtom::SingleLevel { level, .. } = atom {
                levels.insert(*level);
            }
        }
    }
    shapes
}

/// Whether the level is one of several that stand beside the same other variables.
fn in_list(shapes: &Shapes, var: &str, level: i64) -> bool {
    let mut own = shapes.iter().filter(|((of, _), _)| of == var);
    own.any(|(_, levels)| levels.len() > 1 && levels.contains(&level))
}

/// Whether no term has another level of the variable beside the same other variables.
fn is_lone(shapes: &Shapes, var: &str, level: i64) -> bool {
    let mut own = shapes.iter().filter(|((of, _), _)| of == var);
    !own.any(|(_, levels)| levels.is_empty()) && !in_list(shapes, var, level)
}

/// Whether the first term with the variable is an interaction.
fn crossed_first(terms: &ParsedTermList, var: &str) -> bool {
    let has = |term: &&InteractionTerm| term.atoms.iter().any(|atom| atom.var_name() == var);
    terms
        .terms
        .iter()
        .find(has)
        .is_some_and(|term| term.atoms.len() > 1)
}

/// Whether two terms cross the variable with different levels of the same other ones.
fn crossed_twice(terms: &ParsedTermList, var: &str) -> bool {
    let level = |atom: &FactorAtom| match atom {
        FactorAtom::SingleLevel { level, .. } => Some(*level),
        _ => None,
    };
    let others = |term: &InteractionTerm| -> BTreeMap<String, Option<i64>> {
        let others = term.atoms.iter().filter(|atom| atom.var_name() != var);
        others
            .map(|atom| (atom.var_name().to_string(), level(atom)))
            .collect()
    };
    let with_var = |term: &&InteractionTerm| term.atoms.iter().any(|a| a.var_name() == var);
    let crossed: Vec<_> = terms.terms.iter().filter(with_var).map(others).collect();
    crossed
        .iter()
        .any(|a| crossed.iter().any(|b| a != b && a.keys().eq(b.keys())))
}

/// The terms with these variables.
fn crossing<'a>(
    terms: &'a ParsedTermList,
    vars: &'a [String],
) -> impl Iterator<Item = &'a InteractionTerm> {
    terms.terms.iter().filter(|InteractionTerm { atoms, .. }| {
        atoms.len() == vars.len() && atoms.iter().all(|a| vars.iter().any(|v| v == a.var_name()))
    })
}

/// Whether a term with these variables names the level as the base: as a mark, or with `ib#.` and
/// without any marks.
fn names(terms: &ParsedTermList, vars: &[String], var: &str, level: i64, mark: bool) -> bool {
    crossing(terms, vars).any(|term| {
        let own = |atom: &FactorAtom| {
            atom.var_name() == var
                && base_in(atom) == Some(BaseSpec::Level(level))
                && matches!(atom, FactorAtom::SingleLevel { .. }) == mark
        };
        let marked = |atom| matches!(atom, &FactorAtom::SingleLevel { base: true, .. });
        term.atoms.iter().any(own) && (mark || !term.atoms.iter().any(marked))
    })
}

/// Whether one of the terms has the cell, as single levels and named bases.
fn gives(terms: &[InteractionTerm], cell: &BTreeMap<String, i64>) -> bool {
    terms.iter().any(|term| {
        term.atoms.len() == cell.len()
            && term.atoms.iter().all(|atom| match atom {
                FactorAtom::SingleLevel { var, level, .. } => cell.get(var) == Some(level),
                FactorAtom::Factor { var, .. } => {
                    let level = cell.get(var).map(|level| BaseSpec::Level(*level));
                    level.is_some() && base_in(atom) == level
                }
                FactorAtom::Continuous { .. } => false,
            })
    })
}

/// Whether a term with these variables lists the level.
fn lists(terms: &ParsedTermList, vars: &[String], var: &str, level: i64) -> bool {
    let mut atoms = crossing(terms, vars).flat_map(|term| &term.atoms);
    atoms.any(|atom| {
        matches!(atom, FactorAtom::SingleLevel { var: of, level: l, .. }
            if of == var && *l == level)
    })
}

/// The most frequent one of these levels, with weights, and the lowest of several.
fn most_frequent(
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    var: &str,
    among: &BTreeSet<i64>,
) -> Result<Option<i64>, SessionError> {
    let term = InteractionTerm::new(vec![FactorAtom::Factor {
        var: var.to_string(),
        base: BaseSpec::None,
        omitted: false,
    }]);
    let terms = ParsedTermList { terms: vec![term] };
    let design = expand_design_matrix(dataset, sample, &terms, "", false)?;
    let count = |level: i64| {
        let mut columns = design.spec.columns.iter().zip(&design.full_columns);
        let own = columns.find(|(column, _)| factor_levels(column).any(|l| l.1 == level));
        own.map_or(0.0, |(_, values)| match sample.weights() {
            Some(w) => values.iter().zip(w).map(|(value, w)| value * w).sum(),
            None => values.iter().sum::<f64>(),
        })
    };
    let levels = among.iter().rev().copied();
    Ok(levels.max_by(|a, b| count(*a).total_cmp(&count(*b))))
}

/// The level that `fvset base #` names.
fn fvset_level(dataset: &StataDataset, var: &str) -> Option<i64> {
    dataset.characteristic(var, "_fv_base")?.parse().ok()
}

/// The base of `i.f`, if it is among the levels in the sample.
fn usual_base(
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    var: &str,
    levels: &[i64],
) -> Option<i64> {
    let base = match dataset.characteristic(var, "_fv_base") {
        Some("none") => None,
        Some("last") => levels.last().copied(),
        Some("frequent" | "freq") => {
            let levels = levels.iter().copied().collect();
            most_frequent(dataset, sample, var, &levels).ok().flatten()
        }
        None | Some("default" | "first") => levels.first().copied(),
        Some(_) => fvset_level(dataset, var),
    };
    base.filter(|base| levels.contains(base))
}

/// The terms of an equation, with their lone base marks taken out.
struct PlainTerms {
    terms: ParsedTermList,
    /// The levels that had a lone mark.
    lone: BTreeSet<(String, i64)>,
    /// Those that are the base beside main effects of other levels (`2.f 1b.f#c.x`).
    bases: BTreeSet<(String, i64)>,
    /// The interactions of nothing but marked levels.
    marked: Vec<BTreeMap<String, i64>>,
    /// Those that an earlier term has without its marks.
    spared: Vec<BTreeMap<String, i64>>,
    /// The bases that are named for a factor, but make none (see `new`).
    named: BTreeMap<String, Option<i64>>,
    /// The factors with a base that `fvset` names for the main effect, but not for interactions.
    open: BTreeSet<String>,
    /// Those whose base is omitted in terms with a continuous variable, but only after the screen.
    late: BTreeSet<String>,
}

impl PlainTerms {
    /// Black-box, in `nbreg` too: a mark like `1b.f` is lone if no term has another level of the
    /// variable beside other variables that stand with this one as well. It then does not make a
    /// base: `1b.f` alone is estimated. The base that `fvset base #` or a later term names is there
    /// beside any other level (`1b.f=0` in `2.f ib1.f#c.x`).
    ///
    /// A factor that stands in interactions only has no base either if the one that `fvset` names is
    /// not in the sample, or if the one that is named is all there is.
    fn new(
        terms: &ParsedTermList,
        dataset: &StataDataset,
        sample: &SampleIndexMap,
        in_sample: &BTreeMap<String, Vec<i64>>,
    ) -> Result<Self, SessionError> {
        let mut terms = as_marks(&as_level(terms, dataset, in_sample), in_sample);
        // `1bn.f#i.g 2.f#i.g` has the base that `fvset` names if level 0 is in the sample.
        let shapes = shapes_of(&terms);
        for InteractionTerm { atoms, .. } in &mut terms.terms {
            let crossed = atoms.len() > 1;
            for atom in atoms {
                if let FactorAtom::SingleLevel { var, base_none, .. } = atom
                    && *base_none
                    && crossed
                    && let Some(levels) = in_sample.get(var)
                    && let Some(base) = usual_base(dataset, sample, var, levels)
                    && levels.first() != Some(&base)
                    && in_list(&shapes, var, base)
                    && !levels
                        .first()
                        .is_some_and(|first| in_list(&shapes, var, *first))
                {
                    *base_none = false;
                }
            }
        }
        let written = &terms.terms;
        let terms = &with_listed(&terms, dataset, in_sample);
        let shapes = shapes_of(terms);
        let listed = |var: &str| {
            let mut shapes = shapes.iter().filter(|((of, _), _)| of == var);
            shapes.any(|(_, levels)| levels.len() > 1)
        };
        let mut plain = Self {
            terms: terms.clone(),
            lone: BTreeSet::new(),
            bases: BTreeSet::new(),
            marked: Vec::new(),
            spared: Vec::new(),
            named: BTreeMap::new(),
            open: BTreeSet::new(),
            late: BTreeSet::new(),
        };
        let set = |var: &str| fvset_level(dataset, var);
        for (at, InteractionTerm { atoms, .. }) in plain.terms.terms.iter_mut().enumerate() {
            let marks = atoms.iter().map(|atom| match atom {
                FactorAtom::SingleLevel {
                    var, level, base, ..
                } if *base => Some((var.clone(), *level)),
                FactorAtom::Factor {
                    var,
                    base: BaseSpec::Level(level),
                    ..
                } => Some((var.clone(), *level)),
                _ => None,
            });
            let marks: Option<BTreeMap<_, _>> = marks.collect();
            let crossed = atoms.len() > 1;
            let continuous = !atoms.iter().all(FactorAtom::is_factor);
            // Black-box: the first term with a cell decides: `1.f#1.g 1b.f#1b.g` is estimated.
            if let Some(cell) = marks.filter(|_| crossed) {
                if gives(&terms.terms[..at], &cell) && !plain.marked.contains(&cell) {
                    plain.spared.push(cell);
                } else {
                    plain.marked.push(cell);
                }
            }
            for atom in atoms {
                if let FactorAtom::SingleLevel {
                    var,
                    level,
                    base,
                    omitted,
                    ..
                } = atom
                    && *base
                    && is_lone(&shapes, var, *level)
                {
                    plain.lone.insert((var.clone(), *level));
                    (*base, *omitted) = (false, false);
                }
                // Beside one level that stands alone, `ib(last).f` is like `i.f`, and the base that
                // `fvset` names is like a mark. Beside several, it is the last one of them.
                if let FactorAtom::Factor { var, base, .. } = atom
                    && let Some(alone) = shapes.get(&(var.clone(), vec![var.clone()]))
                {
                    let end = match base {
                        BaseSpec::First => alone.first().copied(),
                        BaseSpec::Last => alone.last().copied(),
                        BaseSpec::Freq => most_frequent(dataset, sample, var, alone)?,
                        _ => None,
                    };
                    let relative = is_relative(*base);
                    if alone.len() > 1 {
                        *base = end.map_or(*base, BaseSpec::Level);
                    } else if alone.len() == 1 {
                        if relative {
                            *base = BaseSpec::Default;
                            if set(var).is_some() {
                                let vars = if continuous {
                                    &mut plain.late
                                } else {
                                    &mut plain.open
                                };
                                vars.insert(var.clone());
                            }
                        }
                        let named = named_base(&terms.terms, var).is_some_and(|b| !is_relative(b));
                        let own = set(var).filter(|_| crossed && !named);
                        let own = own.filter(|level| alone.contains(level));
                        if let Some(level) = own.filter(|_| *base == BaseSpec::Default) {
                            *base = BaseSpec::Level(level);
                        }
                    }
                }
                if let FactorAtom::Factor { var, base, .. } = atom
                    && !shapes.contains_key(&(var.clone(), vec![var.clone()]))
                    && !listed(var)
                {
                    let level = match named_base(&terms.terms, var) {
                        Some(BaseSpec::Level(level)) => Some(level),
                        Some(_) => None,
                        None => set(var),
                    };
                    let levels = in_sample.get(var).map_or(&[][..], Vec::as_slice);
                    if let Some(level) = level
                        && (levels.len() == 1 || !levels.contains(&level))
                    {
                        let only = levels.contains(&level).then_some(level);
                        plain.named.insert(var.clone(), only);
                        *base = BaseSpec::None;
                    }
                }
            }
        }
        // Listed levels (`0.g#1.f 1.g#1.f`) have no base either if one of them is all there is.
        let unmarked = |atom: &FactorAtom| {
            matches!(
                atom,
                FactorAtom::SingleLevel { base: false, .. }
                    | FactorAtom::Factor {
                        base: BaseSpec::Default | BaseSpec::None,
                        ..
                    }
            )
        };
        let atoms = plain.terms.terms.iter().flat_map(|term| &term.atoms);
        let baseless: BTreeSet<String> = in_sample
            .iter()
            .filter(|(var, levels)| {
                levels.len() == 1
                    && listed(var)
                    && set(var).is_none()
                    && !shapes.contains_key(&((*var).clone(), vec![(*var).clone()]))
                    && atoms.clone().all(|a| a.var_name() != *var || unmarked(a))
            })
            .map(|(var, _)| var.clone())
            .collect();
        for atom in plain.terms.terms.iter_mut().flat_map(|t| &mut t.atoms) {
            if let FactorAtom::SingleLevel { var, base_none, .. } = atom {
                *base_none |= baseless.contains(var);
            }
        }
        // Black-box: a mark of a factor that has no base says nothing.
        for atom in plain.terms.terms.iter_mut().flat_map(|t| &mut t.atoms) {
            if let FactorAtom::SingleLevel {
                var, base, omitted, ..
            } = atom
                && plain.named.contains_key(var)
            {
                (*base, *omitted) = (false, false);
            }
        }
        // A repeated term counts once (`1b.f 1.f` too, now). A variable that is no factor has an
        // omitted column for each.
        let mut seen = Vec::new();
        plain.terms.terms.retain(|term| {
            let variable = matches!(&term.atoms[..], [FactorAtom::Continuous { .. }]);
            let new = variable || !seen.contains(term);
            seen.push(term.clone());
            new
        });
        for ((var, _), levels) in shapes.iter().filter(|((_, vars), _)| vars.len() == 1) {
            let terms = &mut plain.terms.terms;
            let own = |term: &InteractionTerm| matches!(&term.atoms[..], [FactorAtom::SingleLevel { var: of, .. }] if of == var);
            let Some(start) = terms.iter().position(own).filter(|_| !levels.is_empty()) else {
                continue;
            };
            let base = |atom: &FactorAtom| match base_in(atom)? {
                BaseSpec::Level(level) if atom.var_name() == var => Some(level),
                _ => None,
            };
            let mut named = terms[start..].iter().flat_map(|term| &term.atoms);
            let mut later = written.iter().skip_while(|term| !own(term));
            let named = named.find_map(base).or_else(|| {
                let other = |atom: &FactorAtom| base(atom).filter(|level| !levels.contains(level));
                later.find_map(|term| term.atoms.iter().find_map(other))
            });
            // A lone mark of one of these levels is the base if a term crosses it with a factor.
            let marked = terms.iter().any(|term| {
                let mark = |atom: &FactorAtom| {
                    matches!(atom, FactorAtom::SingleLevel { var: of, level, .. }
                        if of == var
                            && levels.contains(level)
                            && plain.lone.contains(&(of.clone(), *level)))
                };
                let factor = |atom: &FactorAtom| {
                    matches!(atom, FactorAtom::Factor { .. })
                        && in_sample
                            .get(atom.var_name())
                            .is_some_and(|levels| levels.len() > 1)
                };
                term.atoms.iter().any(mark) && term.atoms.iter().any(factor)
            });
            let other = written.iter().flat_map(|term| &term.atoms).any(|atom| {
                let mark = matches!(atom, FactorAtom::SingleLevel { .. });
                atom.var_name() == var
                    && match base_in(atom) {
                        Some(BaseSpec::Level(_)) => !mark,
                        Some(BaseSpec::None) => true,
                        base => base.is_some() && levels.len() > 1,
                    }
            });
            let mark = named.map(|level| (var.clone(), level));
            let mark = mark.filter(|mark| plain.lone.contains(mark) && !levels.contains(&mark.1));
            plain.bases.extend(mark);
            let Some(level) = named
                .or_else(|| set(var).filter(|_| !marked && !other))
                .filter(|base| !levels.contains(base))
            else {
                continue;
            };
            insert_base(terms, var, level);
        }
        Ok(plain)
    }
}

/// Insert `level` as the base of the variable among its main effects of single levels.
fn insert_base(terms: &mut Vec<InteractionTerm>, var: &str, level: i64) {
    let own = |term: &InteractionTerm| match &term.atoms[..] {
        [FactorAtom::SingleLevel { var: of, level, .. }] if of == var => Some(*level),
        _ => None,
    };
    let above = terms.iter().position(|term| own(term) > Some(level));
    let last = terms.iter().rposition(|term| own(term).is_some());
    let place = above.or(last.map(|last| last + 1)).unwrap_or(0);
    let base = single_level(var.to_string(), level, true);
    terms.insert(place, InteractionTerm::new(vec![base]));
}

/// The factors that stand in an interaction first, and for which `ib#.` or `#b.` names a level that
/// is not in the sample. A mark in a list of levels (`0b.f#i.g 1.f#i.g`) does not count.
///
/// Black-box: the main effect of that level (`ib0.f#i.g 0.f`) makes it a base like any other.
fn absent_bases(terms: &ParsedTermList, in_sample: &BTreeMap<String, Vec<i64>>) -> Vec<String> {
    let main = |var: &str, base: i64| {
        terms.terms.iter().any(|term| {
            matches!(&term.atoms[..], [FactorAtom::SingleLevel { var: of, level, .. }]
                if of == var && *level == base)
        })
    };
    let shapes = shapes_of(terms);
    let mut first = BTreeMap::new();
    let mut absent = Vec::new();
    for InteractionTerm { atoms, .. } in &terms.terms {
        for atom in atoms {
            let var = atom.var_name();
            let crossed = *first.entry(var).or_insert(atoms.len() > 1);
            if let Some(BaseSpec::Level(level)) = base_in(atom)
                && crossed
                && !in_sample[var].contains(&level)
                && !main(var, level)
                && !(matches!(atom, FactorAtom::SingleLevel { .. }) && in_list(&shapes, var, level))
            {
                absent.push(var.to_string());
            }
        }
    }
    absent
}

/// The terms with the bases that are meant for factors with one level in the sample.
///
/// Black-box: the only level is no first, last or most frequent one, so that `ib(last).f` is `i.f`
/// there, unless there are main effects of several levels. If `fvset` names a level, it is `ibn.f`
/// in a model without a main effect of the factor. If `fvset` names the only level, that is the base
/// in place of an absent one where an interaction comes before the main effect (`1.f#c.x ib0.f`).
fn with_only_level(
    terms: &ParsedTermList,
    dataset: &StataDataset,
    in_sample: &BTreeMap<String, Vec<i64>>,
) -> ParsedTermList {
    let mains = main_levels(terms);
    let mut own = terms.clone();
    for atom in own.terms.iter_mut().flat_map(|term| &mut term.atoms) {
        let FactorAtom::Factor { var, base, .. } = atom else {
            continue;
        };
        let Some([only]) = in_sample.get(var).map(Vec::as_slice) else {
            continue;
        };
        let several = mains.get(var.as_str()).is_some_and(|own| own.len() > 1);
        let set = fvset_level(dataset, var);
        if is_relative(*base) {
            if set.is_none() && !several {
                *base = BaseSpec::Default;
            } else if set.is_some() && !has_main(terms, var) {
                *base = BaseSpec::None;
            }
        } else if matches!(base, BaseSpec::Level(level) if level != only)
            && set == Some(*only)
            && has_main(terms, var)
            && !mains.contains_key(var.as_str())
            && crossed_first(terms, var)
        {
            *base = BaseSpec::Default;
        }
    }
    own
}

/// The columns of an equation that are estimated.
///
/// Black-box: an `ib#.` with a level that is not in the sample leaves the factor without a base for
/// the search for collinear columns. What the model with the default base omits is omitted as well.
fn estimated_columns(
    design: &mut ExpandedDesignMatrix,
    terms: &ParsedTermList,
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    w: &[f64],
) -> Result<Vec<usize>, SessionError> {
    let in_sample = design.spec.factor_levels.clone();
    let (equation, constant) = (
        design.spec.columns[0].stripe.0.clone(),
        design.spec.include_constant,
    );
    refuse_mixed_forms("zinb", terms)?;
    let own = with_only_level(terms, dataset, &in_sample);
    if own != *terms {
        *design = expand_design_matrix_with_bases(dataset, sample, &own, &equation, constant)?;
    }
    let terms = &own;
    let absent = absent_bases(terms, &in_sample);
    if absent.is_empty() {
        return columns_with_bases(design, terms, dataset, sample, w);
    }
    let terms = &with_listed(terms, dataset, &in_sample);
    let with = |several: BaseSpec| {
        let mut terms = terms.clone();
        for atom in terms.terms.iter_mut().flat_map(|term| &mut term.atoms) {
            if let FactorAtom::SingleLevel {
                var, base, omitted, ..
            } = atom
                && absent.contains(var)
            {
                (*base, *omitted) = (false, false);
            } else if let FactorAtom::Factor { var, base, .. } = atom
                && absent.contains(var)
            {
                let set = fvset_level(dataset, var);
                *base = match in_sample[var].as_slice() {
                    levels if set.is_some_and(|base| !levels.contains(&base)) => BaseSpec::Default,
                    [_] => BaseSpec::None,
                    _ => several,
                };
            }
        }
        terms
    };
    let (based, open) = (with(BaseSpec::Default), with(BaseSpec::None));
    let mut other = expand_design_matrix_with_bases(dataset, sample, &based, &equation, constant)?;
    columns_with_bases(&mut other, &based, dataset, sample, w)?;
    *design = expand_design_matrix_with_bases(dataset, sample, &open, &equation, constant)?;
    let mut kept = columns_with_bases(design, &open, dataset, sample, w)?;
    let shapes: BTreeSet<_> = design.spec.columns.iter().map(variables).collect();
    let mut listed = BTreeMap::<_, BTreeSet<i64>>::new();
    for column in &design.spec.columns {
        for (var, level, _) in factor_levels(column) {
            let key = (var.to_string(), variables(column));
            listed.entry(key).or_default().insert(level);
        }
    }
    let parts = |column: &FittedColumnSpec| -> Vec<(Option<String>, Option<i64>)> {
        let parts = column.components.iter().map(|part| match part {
            FittedComponent::FactorLevel { var, level, .. } => (Some(var.clone()), Some(*level)),
            other => (variable(other).map(str::to_string), None),
        });
        parts.collect()
    };
    for (c, column) in design.spec.columns.iter_mut().enumerate() {
        let own = parts(column);
        let Some(other) = other.spec.columns.iter().find(|other| parts(other) == own) else {
            continue;
        };
        // `1b.f#1.h` stays, unless `1.h` or another level of `h` is there as well.
        let free: Vec<&str> = factor_levels(other)
            .filter(|(var, _, tag)| {
                let key = (var.to_string(), variables(other));
                let factor = |atom: &FactorAtom| {
                    matches!(atom, FactorAtom::Factor { .. })
                        && atom.var_name() == *var
                        && in_sample[*var].len() > 1
                };
                let mut atoms = terms.terms.iter().flat_map(|term| &term.atoms);
                *tag != LevelTag::Base && listed[&key].len() == 1 && !atoms.any(factor)
            })
            .map(|(var, ..)| var)
            .filter(|var| !absent.iter().any(|of| of == var))
            .collect();
        let lower = |shape: &Vec<String>| {
            shape.len() < own.len()
                && shape
                    .iter()
                    .all(|var| own.iter().any(|(of, _)| of.as_ref() == Some(var)))
                && free.iter().all(|var| shape.iter().any(|of| of == var))
        };
        let alone = !free.is_empty() && !shapes.iter().any(lower);
        if other.is_omitted && !column.is_omitted && !alone {
            column.mark_omitted();
            kept.retain(|k| *k != c);
        }
        retag(column, |var, _, tag| {
            let mut own = factor_levels(other).filter(|l| l.0 == var);
            own.next().map_or(tag, |own| own.2)
        });
    }
    Ok(kept)
}

/// The columns that are estimated if every base that `ib#.` names is in the sample.
///
/// Black-box, in `nbreg` too: a lone mark does make a base where the indicator of the level and an
/// interaction of it with several levels of another factor are both there (`1b.f##i.g`). After the
/// collinear columns, the interactions of nothing but bases are omitted, for which a variable has
/// its default base unless another one is declared among several levels (`0.f#i.g`), and those of
/// nothing but marked levels. The only level in the sample is no default base. A level that
/// `fvset base` names is omitted when it stands alone.
fn columns_with_bases(
    design: &mut ExpandedDesignMatrix,
    terms: &ParsedTermList,
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    w: &[f64],
) -> Result<Vec<usize>, SessionError> {
    // Black-box: a mark like `1bn.f` alone cancels the level that `fvset` names as the base, except
    // for interactions of nothing but bases.
    let open = lone_open(terms);
    let open = open
        .iter()
        .filter_map(|var| Some((var, fvset_level(dataset, var)?)));
    let open: BTreeMap<&String, i64> = open.collect();
    let mut own = Cow::Borrowed(dataset);
    for var in open.keys() {
        own.to_mut().set_characteristic(*var, "_fv_base", "none");
    }
    let levels = &design.spec.factor_levels;
    let plain = PlainTerms::new(terms, &own, sample, levels)?;
    for (var, levels) in levels {
        if let Some(BaseSpec::Level(base)) = named_base(&plain.terms.terms, var)
            && levels.contains(&base)
            && fvset_level(dataset, var).is_some_and(|set| set != base)
        {
            own.to_mut().remove_characteristic(var, "_fv_base");
        }
    }
    let dataset = &*own;
    if plain.terms != *terms {
        let (equation, constant) = (
            &design.spec.columns[0].stripe.0,
            design.spec.include_constant,
        );
        *design =
            expand_design_matrix_with_bases(dataset, sample, &plain.terms, equation, constant)?;
    }
    // Black-box: a base that `fvset` names, but that is not in the sample, has no columns in the
    // interactions if one of them comes before the main effect, unless that is of single levels.
    let mains = main_levels(terms);
    // Nor has the first, last or most frequent one of several such levels.
    let mut absent: Vec<(String, i64)> = design
        .spec
        .factor_levels
        .iter()
        .filter(|(var, _)| !mains.contains_key(var.as_str()) && crossed_first(terms, var))
        .filter_map(|(var, levels)| {
            let base = fvset_level(dataset, var)?;
            (!levels.contains(&base)).then(|| (var.clone(), base))
        })
        .collect();
    let single = |column: &&FittedColumnSpec| column.components.len() == 1;
    for column in design.spec.columns.iter().filter(single) {
        let numbered = |var: &str| match named_base(&terms.terms, var) {
            Some(base) => !is_relative(base),
            None => fvset_level(dataset, var).is_some(),
        };
        let unnamed = factor_levels(column).filter(|(var, level, tag)| {
            *tag == LevelTag::Base
                && mains.get(var).is_some_and(|levels| levels.len() > 1)
                && !design.spec.factor_levels[*var].contains(level)
                && !numbered(var)
        });
        absent.extend(unnamed.map(|(var, level, _)| (var.to_string(), level)));
    }
    for (var, base) in absent {
        for c in (0..design.spec.columns.len()).rev() {
            let column = &design.spec.columns[c];
            if column.components.len() > 1
                && factor_levels(column).any(|(of, level, _)| of == var && level == base)
                && !lists(terms, &variables(column), &var, base)
            {
                design.spec.columns.remove(c);
                design.full_columns.remove(c);
            }
        }
    }
    let lone = &plain.lone;
    let columns = design.spec.columns.clone();
    let mut shapes = BTreeMap::<_, BTreeSet<i64>>::new();
    let mut partners = BTreeMap::<_, BTreeSet<i64>>::new();
    for column in &columns {
        let shape = variables(column);
        for (var, level, _) in factor_levels(column) {
            let key = (var, shape.clone());
            shapes.entry(key).or_default().insert(level);
            for (other, its_level, _) in factor_levels(column).filter(|(other, ..)| *other != var) {
                let key = (var, level, shape.clone(), other);
                partners.entry(key).or_default().insert(its_level);
            }
        }
    }
    let several = |var: &str, shape: Vec<String>| shapes[&(var, shape)].len() > 1;
    let chosen = |var: &str| dataset.characteristic(var, "_fv_base").unwrap_or("first");
    let named = |var: &str, level: i64| {
        chosen(var) == level.to_string()
            && named_base(&plain.terms.terms, var) != Some(BaseSpec::None)
    };
    let pinned = |var: &str, level: i64| match named_base(&terms.terms, var) {
        Some(base) => base == BaseSpec::Level(level),
        None => named(var, level),
    };
    let mut late = Vec::new();
    // Black-box: `2b.h#1.f` is there beside `1.f` if the term has no other level of `h`.
    for (c, column) in columns.iter().enumerate() {
        let of = variables(column);
        let lone_base = |(var, _, tag): &(&str, i64, LevelTag)| {
            *tag == LevelTag::Base && !several(var, of.clone())
        };
        let factors = factor_levels(column).count();
        let is_late = column.is_omitted
            && !(column.is_empty || column.is_duplicate)
            && factors < column.components.len()
            && factor_levels(column)
                .any(|(var, _, tag)| tag == LevelTag::Base && plain.late.contains(var));
        // The cell of nothing but bases is screened as well if a factor has no other level, unless
        // the bases of the others are named by number.
        let only = factor_levels(column)
            .any(|level| design.spec.factor_levels[level.0][..] == [level.1] && lone_base(&level));
        let by_number =
            |level: (&str, i64, LevelTag)| lone_base(&level) || pinned(level.0, level.1);
        let only = only && !factor_levels(column).all(by_number);
        let by_choice = column.is_base && !only || column.is_empty || column.is_duplicate;
        let alone = factor_levels(column).any(|level| lone_base(&level));
        if !is_late && (!column.is_omitted || by_choice || !alone) {
            continue;
        }
        let at_base = |var: &str| {
            factor_levels(column).any(|l| l.0 == var && l.2 == LevelTag::Base && !lone_base(&l))
        };
        let lower = columns.iter().map(variables).any(|other| {
            other.len() < of.len()
                && other.iter().all(|var| of.contains(var))
                && of.iter().all(|var| other.contains(var) || at_base(var))
        });
        if is_late {
            late.push(c);
        } else if lower {
            continue;
        }
        let cell = column
            .components
            .iter()
            .filter_map(|component| match component {
                FittedComponent::Continuous { var, .. } => Some(FactorAtom::Continuous {
                    var: var.clone(),
                    explicit_c: true,
                    omitted: false,
                }),
                FittedComponent::FactorLevel { var, level, .. } => Some(FactorAtom::SingleLevel {
                    var: var.clone(),
                    level: *level,
                    base: false,
                    base_none: false,
                    omitted: false,
                }),
                FittedComponent::Constant => None,
            });
        let cell = ParsedTermList {
            terms: vec![InteractionTerm::new(cell.collect())],
        };
        let mut cell = expand_design_matrix(dataset, sample, &cell, &column.stripe.0, false)?;
        design.full_columns[c] = cell.full_columns.swap_remove(0);
        let own = &mut design.spec.columns[c];
        *own = cell.spec.columns.swap_remove(0);
        retag(own, |var, _, tag| {
            let mut own = factor_levels(column).filter(|l| l.0 == var && l.2 == LevelTag::Base);
            own.next().map_or(tag, |base| base.2)
        });
    }
    let mut bases = lone.clone();
    bases.retain(|(var, level)| {
        let indicator = shapes.get(&(var.as_str(), vec![var.clone()]));
        let mut crossed = partners
            .iter()
            .filter(|((of, at, ..), _)| of == var && at == level);
        indicator.is_some_and(|levels| levels.contains(level))
            && crossed.any(|(_, levels)| levels.len() > 1)
    });
    bases.extend(plain.bases.iter().cloned());

    let mut unscreened = Vec::new();
    let mut after = Vec::new();
    // Black-box: the interaction of nothing but bases is left out before the screen if the only
    // level of one factor is its base, and `ib#.` or `fvset base #` names those of the others. So
    // is the one of a mark and named bases (`1b.f#ib0.g`).
    let only = |var: &str, level: i64| plain.named.get(var) == Some(&Some(level));
    let in_sample = design.spec.factor_levels.clone();
    for column in &mut design.spec.columns {
        let shape = variables(column);
        let cell: BTreeMap<String, i64> = factor_levels(column)
            .map(|(var, level, _)| (var.to_string(), level))
            .collect();
        // Where the level stands alone in the term (`1.f#ib2.g ib1.f#c.x`), only after the screen.
        let only = |var: &String, level: i64| {
            let named = |mark| names(terms, &shape, var, level, mark);
            only(var, level) && (!lists(terms, &shape, var, level) || named(true) || named(false))
        };
        let by_sample = cell.iter().any(|(var, level)| only(var, *level))
            && cell.iter().all(|(var, level)| {
                only(var, *level) || several(var, shape.clone()) && pinned(var, *level)
            });
        // `0.f#1b.g 1.f#1.g` too, but not `i.f#1b.g`.
        let beside_list = || {
            let mark = |var: &String, level: i64| {
                lone.contains(&(var.clone(), level))
                    && !several(var, shape.clone())
                    && names(terms, &shape, var, level, true)
            };
            let usual = |var: &String, level: i64| {
                usual_base(dataset, sample, var, &in_sample[var]) == Some(level)
            };
            let chosen = |var: &String, level: i64| {
                if !lists(terms, &shape, var, level) {
                    return names(terms, &shape, var, level, false);
                }
                let one = mains.get(var.as_str()).is_some_and(|own| own.len() == 1);
                named_base(&terms.terms, var).map_or(
                    usual(var, level) && !one && in_sample[var].len() > 1,
                    |base| base == BaseSpec::Level(level),
                ) && several(var, shape.clone())
            };
            let mut all = cell.iter();
            !plain.spared.contains(&cell)
                && cell.iter().any(|(var, level)| mark(var, *level))
                && cell.iter().any(|(var, level)| chosen(var, *level))
                && all.all(|(var, level)| {
                    let open = !lists(terms, &shape, var, *level)
                        && named_base(&terms.terms, var).is_none();
                    mark(var, *level) || chosen(var, *level) || open && usual(var, *level)
                })
        };
        if cell.len() == 1 || cell.len() != column.components.len() {
            continue;
        }
        if by_sample || plain.marked.contains(&cell) {
            column.mark_omitted();
        } else if beside_list() {
            // After the screen if the marked level is the only one in the sample, unless the others
            // are named by number.
            let single = |var: &String| in_sample[var].len() == 1;
            let by_number = |(var, level): (&String, &i64)| single(var) || pinned(var, *level);
            if cell.keys().any(single) && !cell.iter().all(by_number) {
                after.push(cell);
            } else {
                column.mark_omitted();
            }
        }
    }
    for (c, column) in design.spec.columns.iter_mut().enumerate() {
        if let [FittedComponent::FactorLevel { var, level, .. }] = &column.components[..]
            && (!column.is_omitted || column.is_empty)
        {
            let key = (var.clone(), *level);
            if bases.contains(&key) || named(var, *level) && !several(var, vec![var.clone()]) {
                (column.is_base, column.is_omitted) = (true, true);
                retag(column, |_, _, _| LevelTag::Base);
            } else if lone.contains(&key) && !column.is_omitted {
                column.is_omitted = true;
                unscreened.push(c);
            }
        }
    }
    let all_rows: Vec<usize> = (0..design.n_rows).collect();
    let mut kept = screen_by_size(design, &all_rows, w);
    for c in late {
        design.spec.columns[c].mark_omitted();
        kept.retain(|k| *k != c);
    }
    // Black-box: a level with a lone mark is not screened, even if it is the only one.
    for c in unscreened {
        design.spec.columns[c].is_omitted = false;
        kept.push(c);
    }
    kept.sort_unstable();

    let written = shapes_of(terms);
    let mut declared = BTreeMap::<&str, Option<i64>>::new();
    for (var, levels) in &mains {
        // Black-box: beside main effects of single levels, the base is the one among them, if any.
        let mut tags = columns.iter().filter(|column| column.components.len() == 1);
        let base = tags.find_map(|column| {
            let own = |(of, level, tag)| (of == *var && tag == LevelTag::Base).then_some(level);
            factor_levels(column).find_map(own)
        });
        let marked = || {
            bases
                .iter()
                .find(|(of, _)| of == var)
                .map(|(_, level)| *level)
        };
        let base = base.or_else(marked);
        if base.is_some() || levels.len() == 1 {
            declared.insert(var, base);
        }
    }
    for atom in plain.terms.terms.iter().flat_map(|term| &term.atoms) {
        let var = atom.var_name();
        match atom {
            FactorAtom::Factor { base, .. } if *base != BaseSpec::Default => {
                let mut tags = columns.iter().flat_map(factor_levels);
                let base = tags.find(|(of, _, tag)| *of == var && *tag == LevelTag::Base);
                declared.insert(var, base.map(|(_, level, _)| level));
            }
            // Black-box: a lone mark `1bn.f` says nothing here.
            FactorAtom::SingleLevel {
                level, base_none, ..
            } if *base_none => {
                if !is_lone(&written, var, *level) {
                    declared.insert(var, None);
                }
            }
            FactorAtom::SingleLevel { level, base, .. } if *base => {
                declared.insert(var, Some(*level));
            }
            _ => {}
        }
    }
    declared.extend(plain.named.iter().map(|(var, base)| (var.as_str(), *base)));
    declared.extend(plain.open.iter().map(|var| (var.as_str(), None)));
    declared.extend(open.iter().map(|(var, level)| (var.as_str(), Some(*level))));
    // Black-box: a lone mark does count if two terms cross the variable with different levels of the
    // same ones (`1bn.f#0.g 1bn.f#1.g`).
    let lone_open = lone_open(terms);
    let twice = lone_open.iter().filter(|var| crossed_twice(terms, var));
    declared.extend(twice.map(|var| (var.as_str(), None)));
    let levels = design.spec.factor_levels.clone();
    let mut frequent = Vec::new();
    for var in levels.keys().filter(|var| chosen(var).starts_with("freq")) {
        let all = levels[var].iter().copied().collect();
        frequent.push((var, most_frequent(dataset, sample, var, &all)?));
    }
    let at_base = |var: &str, level: i64| {
        let key = (var.to_string(), level);
        let default = match chosen(var) {
            "first" => levels[var].first() == Some(&level),
            "last" => levels[var].last() == Some(&level),
            "freq" | "frequent" => frequent
                .iter()
                .any(|(of, l)| *of == var && *l == Some(level)),
            set => set == level.to_string(),
        };
        match declared.get(var) {
            Some(declared) => *declared == Some(level),
            None if bases.contains(&key) || named(var, level) => true,
            None => default && levels[var].len() > 1,
        }
    };
    for (c, column) in design.spec.columns.iter_mut().enumerate() {
        let own = &columns[c];
        let varied = |(var, _, tag)| tag == LevelTag::Base && several(var, variables(own));
        let cell: BTreeMap<_, _> = factor_levels(own)
            .map(|(var, level, _)| (var.to_string(), level))
            .collect();
        let all_base = cell.len() > 1
            && cell.iter().all(|(var, level)| at_base(var, *level))
            && factor_levels(own).any(varied);
        if !column.is_omitted
            && cell.len() == own.components.len()
            && (all_base || plain.marked.contains(&cell) || after.contains(&cell))
        {
            column.mark_omitted();
            kept.retain(|k| *k != c);
        }
        retag(column, |var, level, tag| {
            let key = (var.to_string(), level);
            match tag {
                _ if bases.contains(&key) => LevelTag::Base,
                LevelTag::Base if lone.contains(&key) && !named(var, level) => LevelTag::Normal,
                tag => tag,
            }
        });
    }
    Ok(kept)
}

/// The different lists of variables of the terms with this variable, in their order.
fn crossed_with(terms: &ParsedTermList, var: &str) -> Vec<Vec<String>> {
    let mut lists = Vec::new();
    for InteractionTerm { atoms, .. } in &terms.terms {
        let mut vars: Vec<String> = atoms.iter().map(|a| a.var_name().to_string()).collect();
        vars.sort_unstable();
        if vars.iter().any(|of| of == var) && !lists.contains(&vars) {
            lists.push(vars);
        }
    }
    lists
}

/// Stata's return code where the count equation says that the variable has no base, and
/// `inflate()` gives it one. `first` tells whether that is the first level in each equation.
///
/// Black-box: the first term with the variable in `inflate()` decides about 198. It may not be a
/// main effect. If the base is the first level, a term of the count equation has to cross the same
/// variables. After that, Stata stops with r(950), its own failure, except for these models:
///
/// - The base is the first level, and there are interactions only.
/// - Each equation has one term with the variable, and both cross the same variables.
/// - `inflate()` has one term, and the count equation only lists other levels. With one level in
///   all its terms, it may also be the base if one of them crosses the variables of that term.
fn baseless_count(
    (x, z): (&ParsedTermList, &ParsedTermList),
    var: &str,
    base: i64,
    first: (bool, bool),
) -> Option<i32> {
    let (own, other) = (crossed_with(x, var), crossed_with(z, var));
    let main = vec![var.to_string()];
    let lead = other.first()?;
    let same = own.contains(lead);
    if *lead == main || (first.1 && !same) {
        return Some(198);
    }
    let shapes = shapes_of(x);
    let lists: BTreeSet<_> = shapes.iter().filter(|((of, _), _)| of == var).collect();
    let lists: BTreeSet<_> = lists.into_iter().map(|(_, levels)| levels).collect();
    let whole = lists.iter().any(|levels| levels.is_empty());
    let listed = |level: i64| lists.iter().any(|levels| levels.contains(&level));
    let lone = lists.len() == 1 && lists.iter().all(|levels| levels.len() == 1);
    let one = other.len() == 1;
    let fits = if lists.len() > 1 && !whole {
        one && !listed(base)
    } else if first.1 {
        let within = own.iter().all(|vars| other.contains(vars));
        let crossed = !own.contains(&main) && (first.0 || within);
        !other.contains(&main) && (lone || crossed)
    } else {
        let matched = if lone { same } else { own == other };
        one && (matched || !whole && !listed(base))
    };
    (!fits).then_some(950)
}

/// The same for a base in the count equation and none in `inflate()`.
///
/// Black-box: that is refused, unless the count equation has a term with the same variables for
/// each term of `inflate()`, and these are interactions.
fn baseless_inflate((x, z): (&ParsedTermList, &ParsedTermList), var: &str) -> Option<i32> {
    let (own, other) = (crossed_with(z, var), crossed_with(x, var));
    let fits = own.iter().all(|vars| other.contains(vars)) && !has_main(z, var);
    (!fits).then_some(198)
}

/// Give both equations the same base levels. Returns the columns of `inflate()` that are omitted
/// for it, or the variable that has different bases and Stata's return code.
///
/// Black-box: the base in one equation is the base in the other one as well. Its column is then
/// omitted in `inflate()`, but only renamed in the count equation. A variable without a base gets
/// a `bn` at the level that comes first, if there is another one.
fn join_bases(
    dataset: &StataDataset,
    sample: &SampleIndexMap,
    x: (&mut FittedDesignSpec, &ParsedTermList),
    z: (&mut FittedDesignSpec, &ParsedTermList),
) -> Result<Vec<usize>, (String, i32)> {
    let without = |atom: &FactorAtom| {
        let set = || dataset.characteristic(atom.var_name(), "_fv_base") == Some("none");
        match atom {
            FactorAtom::Factor { base, .. } => match base {
                BaseSpec::None => true,
                base => *base == BaseSpec::Default && set(),
            },
            FactorAtom::SingleLevel { base_none, .. } => *base_none || set(),
            FactorAtom::Continuous { .. } => false,
        }
    };
    let usual_base = |spec: &FittedDesignSpec, var: &str| {
        usual_base(dataset, sample, var, spec.factor_levels.get(var)?)
    };
    let bases = |(spec, terms): (&FittedDesignSpec, &ParsedTermList)| {
        let mut bases = BTreeMap::new();
        let shapes = shapes_of(terms);
        // Black-box: `1bn.f#i.g 2.f#i.g` is like `ibn.f#i.g` if level 1 is the first one in the
        // sample. If the list has the base of `i.f` instead, that is the base, and else it says
        // nothing. A single level only counts for `fvset base none`.
        let lists = |var: &str, level: Option<i64>, least: usize| {
            let mut own = shapes.iter().filter(|((of, _), _)| of == var);
            level.is_some_and(|level| own.any(|(_, l)| l.len() >= least && l.contains(&level)))
        };
        let from_first = |var: &str| {
            let first = spec
                .factor_levels
                .get(var)
                .and_then(|levels| levels.first());
            let none = dataset.characteristic(var, "_fv_base") == Some("none");
            lists(var, first.copied(), if none { 1 } else { 2 })
        };
        for InteractionTerm { atoms, .. } in &terms.terms {
            for atom in atoms.iter().filter(|atom| without(atom)) {
                let var = atom.var_name();
                if atoms.len() == 1 || matches!(atom, FactorAtom::Factor { .. }) || from_first(var)
                {
                    bases.insert(var.to_string(), None);
                } else if let base = usual_base(spec, var)
                    && lists(var, base, 2)
                {
                    bases.insert(var.to_string(), base);
                }
            }
        }
        for (var, level, tag) in spec.columns.iter().flat_map(factor_levels) {
            if tag == LevelTag::Base {
                bases.insert(var.to_string(), Some(level));
            }
        }
        bases
    };
    let (mut joined, other) = (bases((&*x.0, x.1)), bases((&*z.0, z.1)));
    // Black-box: `ib9.f#i.g` without level 9 in the sample still counts as one with a base, which
    // is the one of `i.f`.
    let implied = |(spec, terms): (&FittedDesignSpec, &ParsedTermList), var: &str| {
        let levels = spec.factor_levels.get(var)?;
        let mut atoms = terms.terms.iter().flat_map(|term| &term.atoms);
        let absent = atoms.any(|atom| {
            matches!(atom, FactorAtom::Factor { var: of, base: BaseSpec::Level(level), .. }
                if of == var && !levels.contains(level))
        });
        usual_base(spec, var).filter(|_| absent && levels.len() > 1)
    };
    let vars: BTreeSet<String> = joined.keys().chain(other.keys()).cloned().collect();
    for var in vars {
        let (own, theirs) = (joined.get(&var).copied(), other.get(&var).copied());
        let rc = match (own, theirs) {
            (Some(Some(own)), Some(Some(theirs))) => (own != theirs).then_some(198),
            (Some(None), Some(Some(_)) | None) => {
                let base = theirs.flatten().or_else(|| implied((&*z.0, z.1), &var));
                let first = |spec: &FittedDesignSpec| {
                    let levels = spec.columns.iter().flat_map(factor_levels);
                    levels.filter(|l| l.0 == var).map(|l| l.1).min()
                };
                let first = (first(x.0), first(z.0));
                base.and_then(|base| {
                    let first = (first.0 == Some(base), first.1 == Some(base));
                    baseless_count((x.1, z.1), &var, base, first)
                })
            }
            (Some(Some(_)) | None, Some(None)) => {
                let base = own.flatten().or_else(|| implied((&*x.0, x.1), &var));
                base.and_then(|_| baseless_inflate((x.1, z.1), &var))
            }
            _ => None,
        };
        if let Some(rc) = rc {
            return Err((var, rc));
        }
        joined.insert(var, own.flatten().or(theirs.flatten()));
    }
    let mut levels = BTreeMap::<String, Vec<i64>>::new();
    for column in x.0.columns.iter().chain(&z.0.columns) {
        for (var, level, _) in factor_levels(column) {
            levels.entry(var.to_string()).or_default().push(level);
        }
    }
    let tag_of = |var: &str, level, _| match joined.get(var) {
        Some(&Some(base)) if level == base => LevelTag::Base,
        Some(Some(_)) => LevelTag::Normal,
        _ if level == levels[var][0] && levels[var].iter().any(|l| *l != level) => {
            LevelTag::BaseNone
        }
        _ => LevelTag::Normal,
    };
    // Black-box: an interaction has the order of variables of the first term that crosses them, if
    // the same ones are factors there.
    let sorted = |mut vars: Vec<(String, bool)>| {
        vars.sort_unstable();
        vars
    };
    let mut orders = BTreeMap::<Vec<(String, bool)>, Vec<&str>>::new();
    for term in x.1.terms.iter().chain(&z.1.terms) {
        let order: Vec<&str> = term.atoms.iter().map(FactorAtom::var_name).collect();
        let kind = |atom: &FactorAtom| (atom.var_name().to_string(), atom.is_factor());
        let kinds = sorted(term.atoms.iter().map(kind).collect());
        orders.entry(kinds).or_insert(order);
    }
    for column in x.0.columns.iter_mut().chain(&mut z.0.columns) {
        let factor = |c: &FittedComponent| matches!(c, FittedComponent::FactorLevel { .. });
        let kind = |c: &FittedComponent| Some((variable(c)?.to_string(), factor(c)));
        let kinds = sorted(column.components.iter().filter_map(kind).collect());
        if let Some(order) = orders.get(&kinds) {
            column.components.sort_by_key(|component| {
                let continuous = matches!(component, FittedComponent::Continuous { .. });
                let place = order.iter().position(|v| Some(*v) == variable(component));
                (continuous, place)
            });
        }
        retag(column, tag_of);
    }
    let mut omitted = Vec::new();
    for (c, column) in z.0.columns.iter_mut().enumerate() {
        let alone = column.components.len() == 1 && !column.is_omitted;
        if alone && factor_levels(column).any(|(.., tag)| tag == LevelTag::Base) {
            (column.is_base, column.is_omitted) = (true, true);
            omitted.push(c);
        }
    }
    Ok(omitted)
}

/// `main` for the rows where `more` holds as well. Black-box: rows without a positive exposure
/// leave the sample.
pub(crate) fn with_condition(main: &str, more: &str) -> Result<String, SessionError> {
    let (body, weight) = extract_weight_clause_with_default(main, WeightKind::Frequency)?;
    let (vars, cond, _) = extract_if_in(&body)?;
    let vars = vars.trim();
    let rest = body.trim().strip_prefix(vars).unwrap_or_default();
    let mut out = match (cond, rest.split_once("if")) {
        (Some(cond), Some((range, tail))) => {
            let tail = tail.replacen(&cond, &format!("({cond}) & {more} "), 1);
            format!("{vars}{range}if {tail}")
        }
        _ => format!("{vars} if {more} {rest}"),
    };
    if let Some(WeightSpec { kind, expr }) = weight {
        out.push_str(&format!(" [{}={expr}]", kind.stata_name()));
    }
    Ok(out)
}

/// Where the first time-series operator of a list starts: `L.`, `iL.`, `cS0.`, `L(1/2).`.
fn time_series_at(raw: &str) -> Option<usize> {
    raw.match_indices('.').find_map(|(dot, _)| {
        let before = &raw[..dot];
        let before = match before.strip_suffix(')') {
            Some(list) => &list[..list.rfind('(')?],
            None => before,
        };
        let word = before.rsplit(|c: char| !c.is_alphanumeric()).next()?;
        let operator = word.contains(|c: char| "lfds".contains(c.to_ascii_lowercase()));
        operator.then_some(before.len() - word.len())
    })
}

/// Refuse time-series operators, two base levels for one variable, and factor variables below
/// version 11.
///
/// Black-box: the variables are read from the left, so what is wrong first is reported. The first
/// time-series operator ends that, whatever comes after it (`cL0.(x nosuch)`); of the term or the
/// parentheses that it stands in, only the variables are looked up. Two ways to name the base
/// (`ib(first).f ib0.f`) are refused even if they mean the same level.
fn check_terms(session: &StataSession, raw: &str) -> Result<(), SessionError> {
    let dataset = session.dataset();
    let check = |list: &str, whole: bool| {
        let mut bases = BTreeMap::new();
        let terms = parse_factor_varlist(list)?.terms;
        for atom in terms.iter().flat_map(|term| &term.atoms) {
            let vars = resolve_varlist(dataset, atom.var_name(), false)?;
            let text = |var: &String| {
                let own = dataset.variable(var);
                own.is_some_and(|own| own.storage_type().is_string())
            };
            if atom.is_factor() && vars.iter().any(text) {
                let text = format!("{}: string variables may not be used", vars.join(" "));
                return Err(SessionError::runtime(109, text));
            }
            if let Some(base) = base_in(atom)
                && *bases.entry(vars.clone()).or_insert(base) != base
                && whole
            {
                let text = format!("inconsistent base levels for {}", vars.join(" "));
                return Err(SessionError::runtime(198, text));
            }
        }
        Ok(terms)
    };
    if let Some(at) = time_series_at(raw) {
        if raw.matches('(').count() != raw.matches(')').count() {
            return Err(SessionError::runtime(198, "unbalanced parentheses"));
        }
        // Where the term or the open parenthesis with the operator starts.
        let (mut start, mut depth) = (0, 0_usize);
        for (i, c) in raw[..at].char_indices() {
            match c {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                c if c.is_whitespace() && depth == 0 => start = i + c.len_utf8(),
                _ => {}
            }
        }
        let own = raw[start..at].split(|c: char| c.is_whitespace() || c == '#');
        let own = own.map(|part| part.trim_matches('('));
        let own: Vec<&str> = own.filter(|part| !part.ends_with('.')).collect();
        for (list, whole) in [(&raw[..start], true), (&own.join(" "), false)] {
            if !list.trim().is_empty() {
                check(&expand_plain_wildcards(dataset, list)?, whole)?;
            }
        }
        // A difference of a factor (`iD.f`, `i.D.f`, `1S2.f`) has a return code of its own.
        let stop = |c: char| c.is_whitespace() || "(#".contains(c);
        let from = raw[..at].rfind(stop).map_or(0, |i| i + 1);
        let word = raw[at..].split(['.', '(']).next().unwrap_or("");
        let of_factor = raw[from..].starts_with(|c: char| "iI".contains(c) || c.is_ascii_digit());
        let rc = match of_factor && word.contains(['d', 's', 'D', 'S']) {
            true => 198,
            false => 101,
        };
        return Err(SessionError::runtime(
            rc,
            "time-series operators not allowed",
        ));
    }
    // Some lists can be read only after their wildcards are expanded.
    if parse_factor_varlist(raw).is_ok() {
        check(raw, true)?;
    }
    let terms = check(&expand_plain_wildcards(dataset, raw)?, true)?;
    let factor = |atom: &FactorAtom| {
        atom.is_factor() || matches!(atom, FactorAtom::Continuous { omitted: true, .. })
    };
    if session.version_num() < 11.0 {
        if terms.iter().any(|term| term.atoms.iter().any(factor)) {
            return Err(SessionError::runtime(101, "factor variables not allowed"));
        }
        if terms.iter().any(|term| term.atoms.len() > 1) {
            return Err(SessionError::runtime(198, "interactions not allowed"));
        }
    }
    Ok(())
}

/// The one variable an option names; nothing between its parentheses means no option.
fn one_variable(session: &StataSession, raw: &str) -> Result<Option<String>, SessionError> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    if raw.contains('.') && raw != "." {
        return Err(SessionError::runtime(
            101,
            "factor-variable and time-series operators not allowed",
        ));
    }
    let in_varlist = |c: char| c.is_alphanumeric() || "_*?~-() ".contains(c);
    if !raw.chars().all(in_varlist) || raw.starts_with(|c: char| c == '-' || c.is_ascii_digit()) {
        return Err(SessionError::syntax(format!("{raw} invalid name")));
    }
    let mut vars = resolve_varlist_repeats(session.dataset(), raw)?;
    if vars.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    Ok(vars.pop())
}

/// Refuse a `technique()` with any method but Newton's.
fn check_technique(command: &str, raw: &str) -> Result<(), SessionError> {
    let raw = raw.to_ascii_lowercase();
    let invalid = |rc| SessionError::runtime(rc, format!("technique({raw}) invalid"));
    let number = |w: &&str| w.starts_with(|c: char| c.is_ascii_digit() || "+-.".contains(c));
    let mut words = raw.split_whitespace().peekable();
    while let Some(method) = words.next() {
        if !matches!(method, "nr" | "bhhh" | "dfp" | "bfgs") {
            return Err(invalid(if number(&method) { 7 } else { 198 }));
        }
        // Black-box: a method may have a number of steps, which is an integer.
        if let Some(steps) = words.next_if(number) {
            match steps.parse::<i64>() {
                Ok(0..) => {}
                Ok(_) => return Err(invalid(125)),
                Err(_) => return Err(invalid(7)),
            }
        }
    }
    // Any other method than `nr`.
    if raw.contains(['b', 'd']) {
        return Err(SessionError::not_implemented(format!(
            "{command} with technique({raw})"
        )));
    }
    Ok(())
}

/// The number `raw` stands for, also with an exponent `d`. `inf` and `nan` are names in Stata.
pub(crate) fn typed_number(raw: &str) -> Option<f64> {
    let named = raw.contains(['n', 'N']);
    let number = raw.replace(['d', 'D'], "e").parse().ok();
    number.filter(|_| !named)
}

/// The number in option `name`, `None` for a -1, which means that the option is not given.
///
/// Black-box: another negative number is `r(125)`, a missing value `r(127)`, all else `r(198)`.
pub(crate) fn number(name: &str, raw: &str) -> Result<Option<f64>, SessionError> {
    let missing = raw
        .strip_prefix('.')
        .is_some_and(|letter| letter.len() < 2 && letter.chars().all(|c| c.is_ascii_lowercase()));
    let rc = match typed_number(raw) {
        Some(-1.0) => return Ok(None),
        Some(f64::INFINITY) => 127,
        // The largest number of Stata.
        Some(v) if v.abs() > f64::MAX / 2.0 => 198,
        Some(v) if v < 0.0 => 125,
        Some(v) => return Ok(Some(v)),
        None if missing => 127,
        None => 198,
    };
    Err(SessionError::runtime(rc, format!("{name}({raw}) invalid")))
}

/// An option, and whether it stands without a `no` in front.
type Given = (&'static str, bool);

/// Black-box: an option is refused the second time, and beside its `no` form, with a few
/// exceptions. The callers compare the values of `vce()` and `nrtolerance()`.
fn once(seen: &mut Vec<Given>, given: Given) -> Result<(), SessionError> {
    let (name, on) = given;
    let clash = |&(other, was): &Given| match (other == name, was, on) {
        (true, true, true) => !["cnsreport", "level", "vce"].contains(&name),
        (true, false, false) => ![
            "allbaselevels",
            "baselevels",
            "coeflegend",
            "emptycells",
            "fvlabel",
            "log",
            "lstretch",
            "omitted",
            "selegend",
            "vsquish",
        ]
        .contains(&name),
        (true, ..) => !["coeflegend", "nrtolerance", "selegend", "vsquish"].contains(&name),
        (false, true, true) => name.ends_with("legend") && other.ends_with("legend"),
        (false, false, false) => [name, other].iter().all(|n| ["ci", "pvalues"].contains(n)),
        (false, true, false) => (other, name) == ("allbaselevels", "baselevels"),
        (false, false, true) => (name, other) == ("allbaselevels", "baselevels"),
    };
    let reports = || seen.iter().filter(|other| **other == ("cnsreport", true));
    if seen.iter().any(clash) || (name == "cnsreport" && reports().count() > 1) {
        return Err(SessionError::option_not_allowed(name));
    }
    seen.push(given);
    Ok(())
}

/// What `cloglog`, `zinb` or `zip` is asked to do.
pub(crate) struct Command<'a> {
    name: &'static str,
    /// All that is typed after the name, and the part of it before the options.
    typed: &'a str,
    pub(crate) main: &'a str,
    seen: Vec<Given>,
    pub(crate) offset: Option<String>,
    exposure: Option<String>,
    inflate: Option<String>,
    pub(crate) vce: Option<VceSpec>,
    /// The variable of `cluster()`.
    pub(crate) cluster: Option<String>,
    pub(crate) stop: Stop,
    /// `iterate()` is given: it is no error if the fit does not converge.
    limited: bool,
    level: f64,
    display: DisplayOptions,
}

impl<'a> Command<'a> {
    pub(crate) fn has(&self, option: &'static str) -> bool {
        self.seen.contains(&(option, true))
    }

    pub(crate) fn has_constant(&self) -> bool {
        !self.seen.contains(&("constant", false))
    }

    /// The sample of `main`, which is the command without its options, and its variables.
    pub(crate) fn model_data(
        &self,
        session: &mut StataSession,
        main: &str,
        extra_numeric: &[String],
    ) -> Result<ModelData, SessionError> {
        let spec = ModelDataSpec {
            eq_is_depvar: true,
            include_constant: self.has_constant(),
            extra_numeric,
            extra_any: self.cluster.as_slice(),
            allowed_weights: &[
                WeightKind::Frequency,
                WeightKind::Probability,
                WeightKind::Importance,
            ],
            deferred_weights: &[],
            has_depvar: true,
        };
        build_model_data(session, main, &spec)
    }

    /// Read the command, or show the last estimates again (`None`) if it has only options.
    pub(crate) fn read(
        session: &mut StataSession,
        name: &'static str,
        typed: &'a str,
    ) -> Result<Option<Self>, SessionError> {
        let (main, options) = split_options(typed);
        let replay = main.trim().is_empty();
        let last = || session.active_estimation().map(|est| est.cmd.as_str());
        if replay && last() != Some(name) {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        let (body, weight) = extract_weight_clause_with_default(main, WeightKind::Frequency)?;
        if !replay {
            let (vars, cond, range) = extract_if_in(&body)?;
            if vars.trim().is_empty() {
                return Err(SessionError::runtime(100, "varlist required"));
            }
            // Black-box: the condition, the range and the weight are read before the variables.
            let weight = weight.as_ref();
            validate_syntax_if_in_weight(session, cond.as_deref(), range.as_ref(), weight)?;
            // Only `cloglog` takes time-series operators; `logit` checks those lists.
            if name != "cloglog" || time_series_at(&vars).is_none() {
                check_terms(session, &vars)?;
            }
        }
        let command = Self {
            name,
            typed,
            main,
            seen: Vec::new(),
            offset: None,
            exposure: None,
            inflate: None,
            vce: None,
            cluster: None,
            stop: Stop {
                perfect: name == "cloglog",
                ..DEFAULT_STOP
            },
            limited: false,
            level: DEFAULT_CONFIDENCE_LEVEL,
            display: DisplayOptions::default(),
        };
        let command = command.with_options(session, options, replay)?;
        if replay {
            try_replay_cmd(session, name, main, command.level, command.display)?;
            return Ok(None);
        }
        Ok(Some(command))
    }

    fn with_options(
        mut self,
        session: &StataSession,
        options: &str,
        replay: bool,
    ) -> Result<Self, SessionError> {
        let command = self.name;
        let (mut vce_given, mut levels) = (None::<(String, VceSpec)>, Vec::new());
        let deferred = |what: &str| SessionError::not_implemented(format!("{command} with {what}"));
        let refused = |name: &str| SessionError::option_not_allowed(name);
        let (mut seen, mut nrtol, mut qtol) = (Vec::new(), None, None);
        for OptionToken { name, arg, .. } in split_option_tokens(options) {
            let arg = arg.as_deref().map(str::trim);
            let (plain, on) = match name.strip_prefix("no") {
                Some(plain) if arg.is_none() => (plain, false),
                _ => (name.as_str(), true),
            };
            let named = |(full, min, takes): &&(&str, usize, bool)| {
                let own = !is_foreign(full, command);
                own && *takes == arg.is_some() && abbrev(plain, full, *min)
            };
            let other = || OPTIONS.iter().find(named).filter(|_| !replay);
            let known = DISPLAYED.iter().find(named).or_else(other);
            let &(option, _, takes) = known.ok_or_else(|| refused(&name))?;
            if on && !takes && ["ci", "nrtolerance", "pvalues"].contains(&option) {
                return Err(refused(&name));
            }
            once(&mut seen, (option, on))?;
            // Black-box: nothing between the parentheses means no option.
            let value = arg.filter(|arg| !arg.is_empty());
            let variable = || one_variable(session, value.unwrap_or_default());
            let number = || number(&name, value.unwrap_or_default());
            match option {
                "eform" | "irr" => self.display.eform = on,
                "level" => {
                    // Black-box: `cloglog` takes only one level.
                    let zero_inflated = usize::from(command != "cloglog");
                    if levels.len() > zero_inflated * (1 + usize::from(value.is_none())) {
                        return Err(refused(&name));
                    }
                    levels.push(value.map(|_| parse_level_option(value)).transpose()?);
                }
                "fvwrap" | "fvwrapon" | "cformat" | "pformat" | "sformat" => {
                    let Some(value) = value else { continue };
                    let lines = |n: f64| n.fract() == 0.0 && (0.0..2_147_483_648.0).contains(&n);
                    let on = abbrev(value, "word", 2) || abbrev(value, "width", 2);
                    let format = parse_display_format(value);
                    let text = |format| matches!(format, DisplayFormat::Str { .. });
                    let (rc, valid) = match option {
                        "fvwrap" => (198, typed_number(value).is_some_and(lines)),
                        "fvwrapon" => (198, on && value.chars().all(|c| c.is_ascii_lowercase())),
                        _ => (7, format.is_some_and(|format| !text(format))),
                    };
                    if !valid {
                        let text = format!("{name}({value}) invalid");
                        return Err(SessionError::runtime(rc, text));
                    }
                }
                "inflate" => self.inflate = arg.map(str::to_string),
                "difficult" => self.stop.hybrid = on,
                "exposure" => self.exposure = variable()?,
                "offset" => self.offset = variable()?,
                "vuong" if on => {
                    let text = "Vuong test is not appropriate for testing zero-inflation";
                    return Err(SessionError::runtime(498, text));
                }
                "vce" => {
                    let Some(value) = value else { continue };
                    let mut words = value.split_whitespace();
                    let cluster = words.next().is_some_and(|word| abbrev(word, "cluster", 2));
                    // Black-box: one name, in full or abbreviated.
                    if cluster
                        && (words.count() > 1 || value.contains(['*', '?', '~', '(', '-', ',']))
                    {
                        return Err(SessionError::syntax(format!("vce({value}) invalid")));
                    }
                    let vce = parse_vce(value)?;
                    // Black-box: the same text may come again.
                    let (text, _) = vce_given.get_or_insert((value.to_string(), vce));
                    if text != value {
                        return Err(refused("vce()"));
                    }
                }
                "cluster" => self.cluster = variable()?,
                "iterate" => match value.and_then(typed_number) {
                    Some(-1.0) => {}
                    Some(v) if v < 0.0 && v.fract() == 0.0 => drop(number()?),
                    Some(v) if v > f64::from(i32::MAX) => return Err(refused("iterate()")),
                    _ => (self.stop.iterate, self.limited) = (parse_iterate(value)?, true),
                },
                "tolerance" => self.stop.tol = number()?.unwrap_or(DEFAULT_STOP.tol),
                "ltolerance" => self.stop.ltol = number()?.unwrap_or(DEFAULT_STOP.ltol),
                "nrtolerance" if on => nrtol = number()?,
                "gtolerance" => self.stop.gtol = number()?.unwrap_or(DEFAULT_STOP.gtol),
                // Only another `technique()` uses it.
                "qtolerance" => qtol = number()?,
                "technique" => check_technique(command, value.unwrap_or("nr"))?,
                "forcevuong" | "collinear" if on => return Err(deferred(option)),
                "from" | "constraints" | "score" if value.is_some() => {
                    return Err(deferred(option));
                }
                // The rest changes only what is printed.
                _ => {}
            }
        }
        self.stop.nrtol = match nrtol {
            _ if !seen.contains(&("nrtolerance", false)) => nrtol.unwrap_or(DEFAULT_STOP.nrtol),
            None if qtol.is_none() => f64::INFINITY,
            _ => return Err(refused("nonrtolerance")),
        };

        // Black-box: of two levels, a replay takes the first one, also where nothing is between its
        // parentheses, and an estimation the last one.
        let level = if replay {
            levels.first().copied().flatten()
        } else {
            levels.into_iter().flatten().next_back()
        };
        self.level = level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
        self.seen = seen;
        if replay {
            return Ok(self);
        }
        if command != "cloglog" && self.inflate.as_ref().is_none_or(String::is_empty) {
            return Err(SessionError::syntax("option inflate() required"));
        }
        // Black-box: this variable is looked up when all options are known.
        if let Some((_, VceSpec::Cluster(var))) = &mut vce_given {
            *var = one_variable(session, var)?.unwrap_or_default();
        }
        if self.exposure.is_some() && self.offset.is_some() {
            return Err(SessionError::syntax(
                "options exposure() and offset() may not be combined",
            ));
        }
        // Black-box: `cluster()` gives way to `vce(oim)`, and may repeat `vce(cluster)`. In any case the
        // rows without a cluster leave the sample.
        let robust = self.has("robust");
        self.vce = match (vce_given.map(|(_, vce)| vce), self.cluster.clone()) {
            (Some(_), _) if robust => return Err(refused("robust")),
            // Black-box: `cloglog` looks for a variable without a name then.
            (Some(VceSpec::Oim), Some(_)) if command == "cloglog" => {
                return Err(SessionError::runtime(111, "variable not found"));
            }
            (Some(VceSpec::Cluster(var)), Some(other)) if var != other => {
                return Err(SessionError::runtime(100, "varlist required"));
            }
            (Some(vce @ (VceSpec::Oim | VceSpec::Cluster(_))), _) | (Some(vce), None) => Some(vce),
            (Some(_), Some(_)) => return Err(refused("cluster()")),
            (None, Some(var)) => Some(VceSpec::Cluster(var)),
            (None, None) => robust.then_some(VceSpec::Robust),
        };
        self.vce.as_ref().map_or(Ok(()), validate_ml_vce)?;
        Ok(self)
    }
}

/// The rows that the likelihood covers.
///
/// Black-box: `vce(cluster)` leaves out the rows without a cluster only when the model is fitted.
/// They still choose the columns, and they count for the model without regressors and in the
/// numbers of zeros.
pub(crate) fn clustered_rows(
    session: &StataSession,
    vce: &VceSpec,
    sample: &SampleIndexMap,
) -> Result<Vec<usize>, SessionError> {
    let mut fitted: Vec<usize> = (0..sample.n_kept()).collect();
    if let VceSpec::Cluster(var) = vce {
        let unknown = || SessionError::runtime(111, format!("variable {var} not found"));
        let codes = session.dataset().variable(var).ok_or_else(unknown)?.data();
        let rows = sample.kept_rows();
        fitted.retain(|&i| {
            let code = codes.get(rows[i]);
            code.is_some_and(|code| FeKeyAtom::from_stata_value(&code).is_some())
        });
        if fitted.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
    }
    Ok(fitted)
}

/// A model that is ready for `e()`.
pub(crate) struct Fitted<'a> {
    pub(crate) command: &'a Command<'a>,
    pub(crate) data: &'a ModelData,
    pub(crate) vce: &'a VceSpec,
    /// The rows of the sample that the likelihood covers.
    pub(crate) rows: &'a [usize],
    pub(crate) design: FittedDesignSpec,
    /// The column of the design for each parameter.
    pub(crate) columns: Vec<usize>,
    pub(crate) fit: MlFit,
    pub(crate) log: Vec<f64>,
    pub(crate) scores: Vec<f64>,
    /// The log likelihood without regressors.
    pub(crate) ll_0: Option<f64>,
    /// What only this command posts.
    pub(crate) scalars: Vec<(&'static str, f64)>,
    pub(crate) macros: Vec<(&'static str, String)>,
}

impl Fitted<'_> {
    pub(crate) fn post(self, session: &mut StataSession) -> Result<(), SessionError> {
        let Self {
            command,
            data,
            vce,
            design,
            columns,
            fit,
            ll_0,
            ..
        } = self;
        let binary = command.name == "cloglog";
        let robust = matches!(vce, VceSpec::Robust | VceSpec::Cluster(_));
        let w_kind = data.weight.as_ref().map(|w| w.kind);
        let (p, k_total) = (columns.len(), design.columns.len());
        let n_eff = effective_n(&data.w, self.rows, w_kind);
        let clusters = match vce {
            VceSpec::Cluster(cv) => Some(cluster_groups(session, cv, &data.sample, self.rows)?),
            _ => None,
        };
        let clusters = clusters.as_ref().map(|(ids, g)| (ids.as_slice(), *g));
        // Black-box: a parameter whose pivot is not positive has no variance.
        let mut info = fit.derivs.neg_h.clone();
        let (inverse, _) = sym_invsym_pivoted(&info, p);
        for a in (0..p).filter(|a| inverse[a * (p + 1)] == 0.0) {
            for b in 0..p {
                (info[a * p + b], info[b * p + a]) = (0.0, 0.0);
            }
        }
        let w: Vec<f64> = self.rows.iter().map(|&i| data.w[i]).collect();
        let scores = &self.scores;
        let variance =
            |vce: &VceSpec| compute_vce(&info, scores, &w, w_kind, vce, clusters, n_eff, p);
        let (v_act, rank) = variance(vce)?;

        let (b_full, v_full) = embed(&fit.b, &v_act, &columns, k_total);
        let stripes: Vec<(String, String)> =
            design.columns.iter().map(|c| c.stripe.clone()).collect();
        let (model_based, full) = variance(&VceSpec::Oim)?;
        let (gradient, model_based) = embed(&fit.derivs.grad, &model_based, &columns, k_total);
        let mut gradient = row_matrix(&gradient);
        gradient.col_stripes = stripes.clone();
        let mut extra_matrices = BTreeMap::from([
            ("ilog".to_string(), row_matrix(&self.log)),
            ("gradient".to_string(), gradient),
        ]);
        if robust {
            let cells = model_based.into_iter().map(MatrixCell::Finite).collect();
            let (rows, columns) = (stripes.clone(), stripes.clone());
            let matrix = StataMatrix::new(k_total, k_total, rows, columns, cells);
            extra_matrices.insert("V_modelbased".to_string(), matrix);
        }
        let equations: Vec<&str> = stripes.iter().map(|(eq, _)| eq.as_str()).collect();
        let equations: Vec<&[&str]> = equations.chunk_by(|a, b| a == b).collect();
        let kx = equations.first().map_or(0, |first| first.len());
        let tested: Vec<usize> = columns
            .into_iter()
            .filter(|&c| c < kx && design.columns[c].components != [FittedComponent::Constant])
            .collect();
        let ll = fit.derivs.ll;
        // Black-box: the likelihood-ratio test counts all parameters but one.
        let (chi2, p_val, chi2type) = match ll_0 {
            Some(ll_0) if !robust => {
                let lr = 2.0 * (ll - ll_0);
                (lr, chi2_tail(rank as f64 - 1.0, lr), "LR")
            }
            // Black-box: there is no test if a regressor has no variance, or if the rank is less than
            // that of the model-based variance.
            _ => match wald_model_test(&b_full, &v_full, k_total, &tested, p, None) {
                (chi2, df, p) if rank == full && df == tested.len() as f64 => (chi2, p, "Wald"),
                _ => (f64::NAN, f64::NAN, "Wald"),
            },
        };
        let include_constant = command.has_constant();
        // Black-box: a regressor without coefficient and variance does not count, nor does a base.
        let counted = |&&c: &&usize| {
            let components = &design.columns[c].components;
            let bases =
                factor_levels(&design.columns[c]).filter(|(.., tag)| *tag == LevelTag::Base);
            (b_full[c] != 0.0 || v_full[c * (k_total + 1)] != 0.0)
                && bases.count() < components.len()
        };
        let of = |flag: bool| f64::from(u8::from(flag));
        let df_m = match binary {
            true if robust && rank == 0 => 0.0,
            true => rank as f64 - of(include_constant),
            false => tested.iter().filter(counted).count() as f64,
        };

        // Black-box: without `iterate()` a fit that does not converge is posted, and `r(430)` follows.
        let failed = !fit.converged && !command.limited;
        let mut scalars = BTreeMap::new();
        for (name, value) in [
            ("rank", rank as f64),
            ("N", n_eff),
            // Black-box: it is -1 for a model without any parameters.
            ("ic", fit.iterations as f64 - of(p == 0)),
            ("k", k_total as f64),
            ("k_eq", equations.len() as f64),
            ("k_dv", 1.0),
            ("converged", of(fit.converged)),
            ("rc", if failed { 430.0 } else { 0.0 }),
            ("ll", ll),
            ("k_eq_model", 1.0),
            ("df_m", df_m),
        ]
        .into_iter()
        .chain(self.scalars)
        {
            put(&mut scalars, name, value);
        }
        let constant_only = include_constant && kx == 1;
        if session.version_num() >= 11.0 {
            put(&mut scalars, "k_autoCns", (k_total - p) as f64);
            put(&mut scalars, "noconstant", of(!include_constant));
            put(&mut scalars, "consonly", of(constant_only));
        }
        // Black-box: there is no Wald test, not even a missing one, without regressors.
        if !(robust && constant_only) {
            put(&mut scalars, "chi2", chi2);
            put(&mut scalars, "p", p_val);
        }
        if let Some(ll_0) = ll_0 {
            put(&mut scalars, "ll_0", ll_0);
        }
        if let Some((_, g)) = clusters {
            put(&mut scalars, "N_clust", g as f64);
        }
        let mut macros = BTreeMap::new();
        let cmdline = format!("{} {}", command.name, command.typed.trim());
        let criterion = ["log likelihood", "log pseudolikelihood"][usize::from(robust)];
        let singular = ["m-marquardt", "hybrid"][usize::from(command.stop.hybrid)];
        put_macros(
            &mut macros,
            &[
                ("cmd", command.name),
                ("cmdline", &cmdline),
                ("depvar", &data.depvar),
                ("vce", vce.stata_name()),
                ("chi2type", chi2type),
                ("crittype", criterion),
                ("deriv_useminbound", "off"),
                ("ml_method", "e2"),
                ("singularHmethod", singular),
                ("technique", "nr"),
                ("opt", "moptimize"),
                ("which", "max"),
                ("properties", "b V"),
            ],
        );
        let own = self.macros.into_iter();
        macros.extend(own.map(|(name, text)| (name.to_string(), text)));
        // Black-box: `r(430)` comes before the command line is posted.
        if failed {
            macros.remove("cmdline");
        }
        // Black-box: `ml` was another optimizer then.
        if session.version_num() < 11.0 {
            put_macros(&mut macros, &[("ml_method", "d2"), ("opt", "ml")]);
            for name in ["deriv_useminbound", "singularHmethod", "which"] {
                macros.remove(name);
            }
            if let Some(gradient) = extra_matrices.get_mut("gradient") {
                let equations = gradient.col_stripes.iter_mut();
                equations.for_each(|(eq, _)| eq.clear());
            }
        }
        let vcetype = match vce {
            _ if robust => Some("Robust"),
            VceSpec::Opg => Some("OPG"),
            _ => None,
        };
        macros.extend(vcetype.map(|t| ("vcetype".to_string(), t.to_string())));
        if let VceSpec::Cluster(var) = vce {
            macros.insert("clustvar".to_string(), var.clone());
        }
        put_weight_macros(&mut macros, data.weight.as_ref());
        let mut esample = vec![false; data.sample.original_n_obs()];
        let rows = data.sample.kept_rows();
        self.rows.iter().for_each(|&i| esample[rows[i]] = true);
        let res = EstimationResult {
            cmd: command.name.to_string(),
            depvar: data.depvar.clone(),
            title: macros.get("title").cloned().unwrap_or_default(),
            stripes,
            b: b_full,
            v: v_full,
            scalars,
            macros,
            extra_matrices,
            esample,
            design,
            absorbed_fe: Vec::new(),
            absorbed_constant_shift: 0.0,
            prediction_link: match binary {
                true => PredictionLink::Unsupported,
                false => PredictionLink::PoissonExp,
            },
            use_t_dist: false,
            areg_sample_signature: None,
            ml_model: None,
            anova_state: None,
        };
        res.publish_owned_with_display(session, command.level, command.display)?;
        if failed {
            return Err(SessionError::runtime(430, "convergence not achieved"));
        }
        Ok(())
    }
}

/// Execute `zinb` or `zip depvar [indepvars] [if] [in] [weight], inflate(varlist[, offset(var)
/// noconstant]) [options]`.
pub fn exec_zero_inflated(
    session: &mut StataSession,
    name: &'static str,
    rest: &str,
) -> Result<(), SessionError> {
    let Some(command) = Command::read(session, name, rest)? else {
        return Ok(());
    };
    let (include_constant, probit) = (command.has_constant(), command.has("probit"));
    let (exposure, offset) = (&command.exposure, &command.offset);
    let refused = |name: &str| SessionError::option_not_allowed(name);
    let poisson = name == "zip";
    let (z_raw, z_opts) = split_options(command.inflate.as_deref().unwrap_or_default());
    let (mut z_seen, mut z_offset) = (Vec::new(), None);
    for OptionToken { name, arg, .. } in split_option_tokens(z_opts) {
        let given = match arg {
            None if abbrev(&name, "noconstant", 5) => ("constant", false),
            None if abbrev(&name, "constant", 3) => ("constant", true),
            Some(_) if abbrev(&name, "offset", 3) => ("offset", true),
            _ => return Err(refused(&name)),
        };
        once(&mut z_seen, given)?;
        if let Some(var) = arg {
            z_offset = one_variable(session, &var)?;
        }
    }
    let z_constant = !z_seen.contains(&("constant", false));
    let mut z_terms: Vec<&str> = z_raw.split_whitespace().collect();
    if let Some(i) = z_terms.iter().position(|t| *t == "_cons") {
        z_terms.remove(i);
    }
    let too_few = || SessionError::runtime(102, "too few variables specified");
    if z_terms.is_empty() && !z_constant {
        return Err(too_few());
    }
    check_terms(session, &z_terms.join(" "))?;
    let parsed_z = parse_factor_varlist(&expand_plain_wildcards(
        session.dataset(),
        &z_terms.join(" "),
    )?)?;
    let mut extra_num = parsed_z.referenced_variables();
    extra_num.extend([exposure, offset, &z_offset].into_iter().flatten().cloned());
    let main = match exposure {
        Some(var) => with_condition(command.main, &format!("{var} > 0"))?,
        None => command.main.to_string(),
    };
    let mut data = command.model_data(session, &main, &extra_num)?;
    let columns = data.expanded.spec.n_cols();
    if columns == 0 {
        // Black-box: `poisson` has a return code of its own.
        return Err(match poisson {
            true => SessionError::runtime(100, "varlist required"),
            false => too_few(),
        });
    }
    let w_kind = data.weight.as_ref().map(|w| w.kind);
    // Black-box: a regressor needs a second row, even with a frequency weight of 2.
    let regressors = columns > usize::from(include_constant) || !z_terms.is_empty();
    if data.sample.n_kept() == 1 && regressors && w_kind != Some(WeightKind::Importance) {
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    // Black-box: a single row is refused if its weight is 1, but not without a weight.
    if w_kind.is_some() && data.w == [1.0] {
        return Err(SessionError::runtime(459, "one observation with weight 1"));
    }
    if matches!(data.depvar.as_str(), "inflate" | "lnalpha") {
        return Err(SessionError::runtime(
            110,
            format!("{} already defined", data.depvar),
        ));
    }
    if data.y.iter().any(|&y| y < 0.0) || data.y.iter().all(|&y| y == 0.0) {
        return Err(SessionError::runtime(
            459,
            format!("{} must be nonnegative and not all zero", data.depvar),
        ));
    }
    let vce = resolve_ml_vce(command.vce.clone(), w_kind)?;

    let mut z_exp = expand_design_matrix(
        session.dataset(),
        &data.sample,
        &parsed_z,
        "inflate",
        z_constant,
    )?;
    let (off, offset1) = build_offset_vec(
        session,
        &data.sample,
        offset.as_deref(),
        exposure.as_deref(),
    )?;
    let (off2, offset2) = build_offset_vec(session, &data.sample, z_offset.as_deref(), None)?;
    let n = data.sample.n_kept();
    let all_rows: Vec<usize> = (0..n).collect();
    let fitted = clustered_rows(session, &vce, &data.sample)?;
    let mut later = fitted.iter().peekable();
    let left_out = (0..n).filter(|i| later.next_if_eq(&i).is_none());
    let left_out: Vec<usize> = left_out.collect();
    let (dataset, sample) = (session.dataset(), &data.sample);
    let (x_exp, x_terms) = (&mut data.expanded, &data.parsed_rhs);
    // Black-box: `zip` takes the columns that `poisson` estimates, also where a base is marked.
    let estimated = |exp: &mut ExpandedDesignMatrix, terms: &ParsedTermList| {
        if !poisson {
            return estimated_columns(exp, terms, dataset, sample, &data.w);
        }
        refuse_other_forms(name, terms, dataset, sample, &exp.spec)?;
        Ok(screen_by_size(exp, &all_rows, &data.w))
    };
    let kept_x = estimated(x_exp, x_terms)?;
    let null_z = estimated(&mut z_exp, &parsed_z)?;
    let kx = data.expanded.spec.n_cols();
    let omitted = join_bases(
        dataset,
        sample,
        (&mut data.expanded.spec, &data.parsed_rhs),
        (&mut z_exp.spec, &parsed_z),
    );
    let x = gather_x(&data.expanded, &all_rows, &kept_x);
    let px = kept_x.len();
    let threads = session.processors();
    let count_rows = || DesignRows::of(&x, n, px, threads);
    let cancel = session.cancel_token().clone();
    let counts = Counts::new(&data.y, threads);
    let none = vec![0.0; n];
    // The Poisson model that option `zip` of `zinb` compares with.
    let compared = |zip: bool| zip && !poisson;
    let model = |x, px, z: Vec<f64>, pz, zip| ZinbMl {
        x,
        z: DesignRows::of(z, n, pz, threads),
        px,
        pz,
        zip,
        count_only: false,
        // Black-box: the Poisson model of option `zip` is always a logit one, with a constant and
        // without an offset.
        probit: probit && !compared(zip),
        counts: &counts,
        w: &data.w,
        off: &off,
        off2: if compared(zip) { &none } else { &off2 },
        left_out: &[],
    };

    // Black-box (`iterate(0)`): a model without regressors comes first. It starts at the log of
    // the mean outcome less the mean offset (without weights) and zeros, and its estimates start
    // the full model. With `noconstant`, `poisson` and `nbreg` do that. The Poisson model of option
    // `zip` starts at the constant of `poisson` for the rows where `exp(offset)` does not overflow,
    // and so does command `zip`, but it ignores an `exposure()`.
    let total: f64 = data.y.iter().zip(&data.w).map(|(y, w)| y * w).sum();
    let first = |zip: bool| {
        if zip && !(poisson && exposure.is_some()) {
            let rows = off.iter().zip(&data.w).filter(|(o, _)| **o <= 709.0);
            let exposures = rows.map(|(o, w)| w * o.exp());
            return (total / exposures.sum::<f64>()).ln();
        }
        let mean = total / data.w.iter().sum::<f64>();
        match zip {
            true => mean.ln(),
            false => mean.ln() - off.iter().sum::<f64>() / n as f64,
        }
    };
    let fit_model = |zip: bool, z_exp: &ExpandedDesignMatrix, null_z: &[usize], stop: Stop| {
        let extra = usize::from(!zip);
        let mut b = vec![0.0; px + null_z.len() + extra];
        let mut ll_0 = None;
        if include_constant {
            let z = gather_x(z_exp, &all_rows, null_z);
            let mut b0 = vec![0.0; 1 + null_z.len() + extra];
            b0[0] = first(zip);
            if zip && !b0[0].is_finite() {
                return Err(SessionError::runtime(504, "matrix has missing values"));
            }
            let ones = DesignRows::owned(vec![1.0; n], n, 1).with_threads(threads);
            let null = model(ones, 1, z, null_z.len(), zip);
            let (null, _) = maximize(&null, b0, stop, &cancel)?;
            b[px - 1..].copy_from_slice(&null.b);
            ll_0 = Some(null.derivs.ll);
        } else {
            let counts = |zip| ZinbMl {
                count_only: true,
                ..model(count_rows(), px, Vec::new(), 0, zip)
            };
            let mut start = poisson_start(&counts(true));
            for zip in [true, false].into_iter().take(1 + extra) {
                start.resize(px + usize::from(!zip), 0.0);
                start = maximize(&counts(zip), start, DEFAULT_STOP, &cancel)?.0.b;
            }
            b[..px].copy_from_slice(&start[..px]);
            b[px + null_z.len()..].copy_from_slice(&start[px..]);
        }
        // Black-box: only now do the base levels of one equation matter in the other one.
        let omitted = omitted.as_ref().map_err(|(var, rc)| {
            let text = format!("the equations have different base levels of {var}");
            SessionError::runtime(*rc, text)
        })?;
        let kept = |k: &usize| !omitted.contains(&null_z[*k]);
        for k in (0..null_z.len()).rev().filter(|k| !kept(k)) {
            b.remove(px + k);
        }
        let kept_z: Vec<usize> = (0..null_z.len()).filter(kept).map(|k| null_z[k]).collect();
        let z = gather_x(z_exp, &all_rows, &kept_z);
        let full = ZinbMl {
            left_out: &left_out,
            ..model(count_rows(), px, z, kept_z.len(), zip)
        };
        let (fit, log) = maximize(&full, b, stop, &cancel)?;
        Ok::<_, SessionError>((full, kept_z, fit, log, ll_0))
    };
    // Black-box: the model of option `zip` comes first, and its errors are final, but it need not
    // converge.
    let robust = matches!(vce, VceSpec::Robust | VceSpec::Cluster(_));
    let mut ll_cp = None;
    if command.has("zip") && !robust {
        let (dataset, sample) = (session.dataset(), &data.sample);
        let mut own = expand_design_matrix(dataset, sample, &parsed_z, "inflate", true)?;
        let kept = estimated_columns(&mut own, &parsed_z, dataset, sample, &data.w)?;
        let stop = Stop {
            iterate: 300,
            ..command.stop
        };
        ll_cp = Some(fit_model(true, &own, &kept, stop)?.2.derivs.ll);
    }
    let (prob, kept_z, fit, log, ll_0) = fit_model(poisson, &z_exp, &null_z, command.stop)?;
    let scores = match needs_scores(&vce) {
        true => prob.scores(&fit.b),
        false => Vec::new(),
    };

    let aux = match poisson {
        true => Vec::new(),
        false if session.version_num() < 15.0 => vec![aux_column_spec("lnalpha", "_cons")],
        false => vec![aux_column_spec("/", "lnalpha")],
    };
    let design = combine_designs(&data.depvar, &[&data.expanded.spec, &z_exp.spec], aux);
    let mut columns = kept_x;
    columns.extend(kept_z.iter().map(|&c| kx + c));
    columns.extend((!poisson).then(|| design.columns.len() - 1));
    let zeros = data.y.iter().zip(&data.w).filter(|(y, _)| **y == 0.0);
    let n_zero: f64 = match w_kind {
        Some(WeightKind::Frequency) => zeros.map(|(_, w)| w).sum(),
        _ => zeros.count() as f64,
    };
    let mut scalars = vec![
        ("N_zero", n_zero),
        // Black-box: also the columns that only the full model omits.
        ("df_c", null_z.len() as f64),
    ];
    let (title, user) = match (poisson, probit) {
        (false, false) => ("Zero-inflated negative binomial regression", "zinb_llf"),
        (false, true) => ("Zero-inflated negative binomial regression", "zinb_plf"),
        (true, false) => ("Zero-inflated Poisson regression", "zip_llf"),
        (true, true) => ("Zero-inflated Poisson regression", "zip_plf"),
    };
    let mut macros = vec![
        ("predict", "zip_p".to_string()),
        (
            "inflate",
            ["logit", "probit"][usize::from(probit)].to_string(),
        ),
        ("title", title.to_string()),
        ("user", user.to_string()),
    ];
    if !poisson {
        scalars.push(("k_aux", 1.0));
        macros.push(("diparm1", r#"lnalpha, exp label("alpha")"#.to_string()));
    }
    if let Some(ll_cp) = ll_cp {
        let chi2_cp = (2.0 * (fit.derivs.ll - ll_cp)).abs();
        scalars.extend([("ll_cp", ll_cp), ("chi2_cp", chi2_cp)]);
        macros.push(("chi2_cpt", "LR".to_string()));
    }
    for (name, value) in [("offset1", offset1), ("offset2", offset2)] {
        macros.extend(value.map(|value| (name, value)));
    }
    let fitted = Fitted {
        command: &command,
        data: &data,
        vce: &vce,
        rows: &fitted,
        design,
        columns,
        fit,
        log,
        scores,
        ll_0,
        scalars,
        macros,
    };
    fitted.post(session)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimation::count_rows::nb2_obs_derivs;

    #[test]
    fn mixed_forms_are_refused() {
        let check = |list: &str| refuse_mixed_forms("zinb", &parse_factor_varlist(list).unwrap());
        for list in [
            "0.f#1.g 0.f#2.g",
            "0b.f#0b.g 0b.f#1.g 1.f#0b.g 1.f#1.g",
            "1.f#i.g 2.f#i.g",
            "i.f##i.g i.g#i.f",
            "i.f##c.x i.f#c.z c.x#c.z",
            "ib1.f##i.g ib1.f#i.h",
            "ib(last).f#i.g",
        ] {
            assert!(check(list).is_ok(), "{list}");
        }
        for list in [
            "i.f#1.g 2.f#i.g",
            "i.f#0.g i.f#i.g",
            "ib1.f#i.g ib2.f#i.g",
            "0.f##1.g ib0.f##1.g",
            "1.f#1.g 1.g#2.f",
            "ib1.f#i.g i.g#ib1.f",
            "1.f#c.x i.f#c.x",
            "1b.f#ib(last).g",
        ] {
            assert_eq!(check(list).unwrap_err().rc(), 199, "{list}");
        }
    }

    /// The forms that `zip` and `cloglog` refuse leave the earlier estimates alone.
    #[test]
    fn other_forms_are_refused() {
        let mut session = crate::session::StataSession::new(".");
        let data = "set obs 90\ngen t = _n\ntsset t\ngen f = mod(_n, 3)\ngen g = mod(_n, 2)\n\
                    gen x = sin(_n)\ngen y = mod(_n, 4)\ngen yes = y > 1\nregress y x\n";
        session.run_script(data).unwrap();
        for command in [
            "cloglog yes 1b.f",
            "cloglog yes L.x 1b.f",
            "cloglog yes 2.f ib2.f",
            "cloglog yes 1.f i.f#i.g",
            "cloglog yes ib2.f##c.x if f == 2, noconstant",
            "zip y 1b.f#i.g, inflate(x)",
            "zip y 0.f#i.g, inflate(x)",
            "zip y x, inflate(1.g ib(last).g)",
            "zip y 1.f ib1.g##i.f if g == 1, inflate(x)",
        ] {
            let error = session.run_script(command).unwrap_err();
            assert_eq!(error.rc(), 199, "{command}: {error}");
            assert_eq!(session.active_estimation().unwrap().cmd, "regress");
        }
    }

    /// Black-box (`from()`, `iterate(0)`): `ln(alpha)` counts from -18 to 18, and the largest
    /// count index of a zero outcome is 345.545, 354.545 and 363.545 for -30, 0 and 30.
    /// The model `(y, eta) (zeta)` with an own index in every row.
    struct Rows {
        y: Vec<f64>,
        eta: Vec<f64>,
        zeta: Vec<f64>,
    }

    impl Rows {
        /// The numbers of every row, from blocks and one by one.
        fn both(&self, [zip, count_only, probit]: [bool; 3], theta: f64) -> [Vec<[f64; TERMS]>; 2] {
            let n = self.y.len();
            let ones = vec![1.0; n];
            let prob = ZinbMl {
                x: DesignRows::all(&[], n, 0),
                z: DesignRows::all(&[], n, 0),
                px: 0,
                pz: 0,
                zip,
                count_only,
                probit,
                counts: &Counts::new(&self.y, 1),
                w: &ones,
                off: &self.eta,
                off2: &self.zeta,
                left_out: &[],
            };
            let b = &[theta][usize::from(zip)..];
            let limited = prob.theta(b);
            let mut blocks = Vec::new();
            prob.for_each_block(b, false, |rows, terms: &Block<TERMS>| {
                blocks.extend(rows.enumerate().map(|(k, _)| terms.map(|v| v[k])));
            });
            let mut ll = Vec::new();
            prob.for_each_block(b, true, |rows, [terms]: &Block<1>| {
                ll.extend_from_slice(&terms[..rows.len()]);
            });
            for (ll, row) in ll.iter().zip(&blocks) {
                assert_eq!(ll.to_bits(), row[0].to_bits());
            }
            let row = |i: usize| {
                let (y, eta) = (self.y[i], self.eta[i]);
                let count = || match limited {
                    Some(theta) => nb2_obs_derivs(y, eta, theta).into(),
                    None => {
                        let mu = eta.exp();
                        [y * eta - mu - ln_gamma(y + 1.0), y - mu, 0.0, -mu, 0.0, 0.0]
                    }
                };
                let mut row = [[0.0; ROWS]; TERMS];
                let found = prob.mixture(y, eta, self.zeta[i], limited, count);
                put_observation(&mut row, 0, found);
                row.map(|v| v[0])
            };
            [blocks, (0..n).map(row).collect()]
        }
    }

    #[test]
    fn blocks_have_the_bits_of_single_rows() {
        let part = |i: usize, by: f64| (i as f64 * by).fract();
        for (eta, zeta) in [(2.0, 2.0), (30.0, 40.0), (400.0, 60.0), (720.0, 800.0)] {
            let rows = Rows {
                y: (0..1_500)
                    .map(|i| (6.0 * part(i, 0.618) - 2.0).max(0.0).floor())
                    .collect(),
                eta: (0..1_500)
                    .map(|i| eta * (2.0 * part(i, 0.7549) - 1.0))
                    .collect(),
                zeta: (0..1_500)
                    .map(|i| zeta * (2.0 * part(i, 0.5698) - 1.0))
                    .collect(),
            };
            for kind in 0..8 {
                let kind = [kind & 1 > 0, kind & 2 > 0, kind & 4 > 0];
                for theta in [-40.0, -20.0, -10.0, -1.0, 0.0, 3.0, 25.0] {
                    let [blocks, single] = rows.both(kind, theta);
                    for (i, (new, old)) in blocks.iter().zip(&single).enumerate() {
                        for (new, old) in new.iter().zip(old) {
                            assert!(
                                new.to_bits() == old.to_bits() || (new.is_nan() && old.is_nan()),
                                "{new:?} instead of {old:?}: {kind:?}, {theta}, y {}, {}, {}",
                                rows.y[i],
                                rows.eta[i],
                                rows.zeta[i],
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ln_alpha_has_limits() {
        for y in [0.0, 3.0] {
            let at = |eta: f64, theta| {
                let rows = Rows {
                    y: vec![y],
                    eta: vec![eta],
                    zeta: vec![-1.0],
                };
                rows.both([false; 3], theta)[0][0]
            };
            assert_eq!(at(0.5, -18.0), at(0.5, -30.0));
            assert_eq!(at(0.5, 18.0), at(0.5, 40.0));
            assert_ne!(at(0.5, 17.0), at(0.5, 18.0));
            for (theta, most) in [(-30.0, 345.545), (0.0, 354.545), (30.0, 363.545)] {
                let steep = |eta| at(eta, theta)[4].is_nan();
                assert!(!steep(most - 0.01));
                assert_eq!(steep(most + 0.01), y == 0.0);
            }
        }
    }
}
