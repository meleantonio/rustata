//! Pure-Rust binary MLE (`probit` and `logit`), black-box verified against StataNow/SE 19.5.
//!
//! - Shared Newton-Raphson engine with analytic score and Hessian starting from the constant-only
//!   model (iteration 0), step halving on log-likelihood decrease, Stata `ml` forward stepping
//!   (`1 + 1/8 + 1/4 + ...`), and Stata convergence (`ltolerance(1e-7)` or `tolerance(1e-6)`,
//!   together with `nrtolerance(1e-5)`), followed by uncounted polishing steps on well-identified
//!   optima. Flat / singular Hessians under `asis` are generalized-inverted cleanly rather than
//!   aborting with `_rc = 430`.
//! - Unified Stata 19.5 separation + collinearity pre-screen (`e(rules)` codes `1`, `2`, `3`, `4`,
//!   evaluating regressor separation in IEEE 754 `float` precision, screening factor base levels
//!   and continuous quasi-complete separation, then two-pass Gram-Schmidt collinearity).
//! - Supports `offset(varname)` (`e(offset)`, Wald `e(chi2)`, missing `e(ll_0)`/`e(r2_p)`),
//!   `asis`, `noconstant`, `iterate(#)`, `level(#)`, `or` (`logit`), `vce(oim|robust|cluster var)`,
//!   `[fw|pw|iw]` weights (`[aw]` -> `_rc = 101`), factor variables, and time-series operators.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use rustata_mata::linalg::{QuadScoreInfo, QuadSum};
use rustata_mata::vmath;
use statrs::distribution::{ContinuousCDF, Normal};

use crate::commands::{extract_if_in, split_options};
use crate::dataset::StataNum;
use crate::dataset::ts_ops::{canonical_term, materialize_ts_columns, with_ts_columns};
use crate::estimation::design_rows::{
    DesignRows, NonzeroRows, TASK_ROWS, balanced_ranges, likelihood_threads,
};
use crate::estimation::factor::{
    ExpandedDesignMatrix, FittedColumnSpec, FittedComponent, LevelTag, expand_design_matrix,
};
use crate::estimation::fixreg_bridge::{extract_numeric_vec, scale_invariant_rank_row_major};
use crate::estimation::ml_common::{
    Bread, MlDerivs, MlFit, MlProblem, abbrev, chi2_tail, cluster_groups, effective_n, invert_sym,
    mat_vec, sandwich_rows, screen_collinear_with_threads, sym_invsym_pivoted, symmetrize, wald,
};
use crate::estimation::ml_constraints::{Restricted, is_constraints};
use crate::estimation::product_factor::{
    Decisions, Drift, SparseInverse, doubt, reject_blocks, settle, settled,
};
use crate::estimation::result::{EstimationResult, PredictionLink, replay_table};
use crate::estimation::sample::{
    SampleIndexMap, SampleRoleSpec, WeightKind, build_estimation_sample,
    extract_weight_clause_with_default,
};
use crate::estimation::selection_multi::MlTolerances;
use crate::parallel::for_each_task;
use crate::runtime::ado_loader::split_option_tokens;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinaryLink {
    Probit,
    Logit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BinaryVce {
    Oim,
    Robust,
    Cluster(String),
    Jackknife(crate::estimation::ml_common::JackknifeOpts),
}

fn std_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("standard normal")
}

/// Complementary error function `erfc(x)` to full IEEE 754 `f64` precision (`< 1e-15` relative
/// error across `[-26, 26]`), via Cody (1969) rational Chebyshev approximations.
#[allow(clippy::excessive_precision)]
fn erfc_f64(x: f64) -> f64 {
    let [factor, a, b] = erfc_parts(x);
    let res = a.exp() * b.exp() * factor;
    if x >= -0.46875 { res } else { 2.0 - res }
}

/// `erfc(|x|)` as `[factor, a, b]` of `e^a * e^b * factor`; for `|x| <= 0.46875` `erfc(x)`.
#[inline]
#[allow(clippy::excessive_precision)]
fn erfc_parts(x: f64) -> [f64; 3] {
    const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
    let y = x.abs();
    if y <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e00,
            1.138_641_541_510_501_6e02,
            3.774_852_376_853_020_2e02,
            3.209_377_589_138_469_5e03,
            1.857_777_061_846_031_5e-01,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e01,
            2.440_246_379_344_441_7e02,
            1.282_616_526_077_372_3e03,
            2.844_236_833_439_170_6e03,
        ];
        let xsq = y * y;
        let mut xnum = A[4] * xsq;
        let mut xden = xsq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * xsq;
            xden = (xden + B[i]) * xsq;
        }
        let erf_x = x * (xnum + A[3]) / (xden + B[3]);
        [1.0 - erf_x, 0.0, 0.0]
    } else if y <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-01,
            8.883_149_794_388_375_9e00,
            6.611_919_063_714_163_0e01,
            2.986_351_381_974_001_3e02,
            8.819_522_212_417_690_9e02,
            1.712_047_612_634_070_6e03,
            2.051_078_377_826_071_4e03,
            1.230_339_354_797_997_3e03,
            2.153_115_354_744_038_5e-08,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e01,
            1.176_939_508_913_125_0e02,
            5.371_811_018_620_098_6e02,
            1.621_389_574_566_690_2e03,
            3.290_799_235_733_459_6e03,
            4.362_619_090_143_247_1e03,
            3.439_367_674_143_721_6e03,
            1.230_339_354_803_749_4e03,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        [(xnum + C[7]) / (xden + D[7]), -ysq * ysq, -del]
    } else if y < 26.543 {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-01,
            3.603_448_999_498_044_4e-01,
            1.257_817_261_112_292_5e-01,
            1.608_378_514_874_227_7e-02,
            6.587_491_615_298_378_0e-04,
            1.631_538_713_730_209_8e-02,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822_4e00,
            1.872_952_849_923_460_5e00,
            5.279_051_029_514_284_1e-01,
            6.051_834_131_244_131_9e-02,
            2.335_204_976_268_691_9e-03,
        ];
        let xsq = 1.0 / (y * y);
        let mut xnum = P[5] * xsq;
        let mut xden = xsq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * xsq;
            xden = (xden + Q[i]) * xsq;
        }
        let r = xsq * (xnum + P[4]) / (xden + Q[4]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        [(INV_SQRT_PI - r) / y, -ysq * ysq, -del]
    } else {
        [0.0; 3]
    }
}

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

fn std_normal_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// `erfc(|z| / sqrt(2))`, the tail term shared by [`ln_cdf_from`] and [`mills_from`] (unused, and
/// not evaluated, below `z = -30` where both switch to asymptotic expansions).
fn normal_tail(z: f64) -> f64 {
    if z > -30.0 {
        erfc_f64(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
    } else {
        0.0
    }
}

/// `ln Phi(z)` accurate to full `f64` precision in both upper and lower tails, given
/// `tail == normal_tail(z)`.
fn ln_cdf_from(z: f64, tail: f64) -> f64 {
    if z > 0.0 {
        (-0.5 * tail).ln_1p()
    } else if z > -30.0 {
        (0.5 * tail).ln()
    } else {
        // Asymptotic expansion: Phi(z) ~ phi(z)/(-z) * (1 - 1/z^2 + 3/z^4).
        let z2 = z * z;
        -0.5 * z2 - 0.5 * (2.0 * std::f64::consts::PI).ln() - (-z).ln()
            + (1.0 - 1.0 / z2 + 3.0 / (z2 * z2)).ln()
    }
}

/// Equation-level score `d lnL / d xb` of one observation: `phi(xb)/Phi(xb)` when the outcome
/// is positive, `-phi(xb)/Phi(-xb)` otherwise (`predict ..., score`).
pub(crate) fn probit_score(positive: bool, xb: f64) -> f64 {
    let q = if positive { 1.0 } else { -1.0 };
    q * mills(q * xb)
}

/// Inverse Mills ratio `phi(z) / Phi(z)`.
fn mills(z: f64) -> f64 {
    mills_from(z, normal_tail(z))
}

/// [`mills`] given `tail == normal_tail(z)`.
fn mills_from(z: f64, tail: f64) -> f64 {
    mills_with(z, tail, std_normal_pdf(z))
}

/// [`mills_from`] given `pdf == std_normal_pdf(z)`.
fn mills_with(z: f64, tail: f64, pdf: f64) -> f64 {
    if z > -30.0 {
        if pdf == 0.0 {
            0.0
        } else if z >= 0.0 {
            pdf / (1.0 - 0.5 * tail)
        } else {
            pdf / (0.5 * tail)
        }
    } else {
        let inv_z2 = 1.0 / (z * z);
        -z / (1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2 - 15.0 * inv_z2 * inv_z2 * inv_z2)
    }
}

impl BinaryLink {
    fn cmd(self) -> &'static str {
        match self {
            Self::Probit => "probit",
            Self::Logit => "logit",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Probit => "Probit regression",
            Self::Logit => "Logistic regression",
        }
    }

    fn predict_cmd(self) -> &'static str {
        match self {
            Self::Probit => "probit_p",
            Self::Logit => "logit_p",
        }
    }

    fn estat_cmd(self) -> &'static str {
        match self {
            Self::Probit => "probit_estat",
            Self::Logit => "logit_estat",
        }
    }

    fn prediction_link(self) -> PredictionLink {
        match self {
            Self::Probit => PredictionLink::Probit,
            Self::Logit => PredictionLink::Logistic,
        }
    }

    fn null_intercept(self, pbar: f64) -> f64 {
        match self {
            Self::Probit => std_normal().inverse_cdf(pbar),
            Self::Logit => (pbar / (1.0 - pbar)).ln(),
        }
    }

    /// Signed linear-predictor threshold above which Stata 19.5 treats an observation as
    /// completely determined (`q * eta > cutoff`, verified black-box: `6.0` for `probit`, `18.0`
    /// for `logit`): `ln_prob`, score, and Hessian weight clamp to `0`, and `e(N_cds)`/`e(N_cdf)`
    /// count the observation.
    fn det_cutoff(self) -> f64 {
        match self {
            Self::Probit => 6.0,
            Self::Logit => 18.0,
        }
    }

    fn is_completely_determined(self, y: bool, eta: f64) -> bool {
        let q = if y { 1.0 } else { -1.0 };
        q * eta > self.det_cutoff()
    }

    /// The one transcendental that [`Self::ln_prob_from`] and [`Self::score_and_weight_from`]
    /// share at the signed predictor `z = q * eta`: `exp(-|z|)` for `logit`, `erfc(|z| / sqrt(2))`
    /// for `probit`. Not evaluated for completely determined observations.
    fn tail(self, z: f64) -> f64 {
        if z > self.det_cutoff() {
            return 0.0;
        }
        match self {
            Self::Probit => normal_tail(z),
            Self::Logit => (-z.abs()).exp(),
        }
    }

    /// `ln P` at `z = q * eta`, given `tail == self.tail(z)`: the rule for one row, which the tests
    /// compare with [`Self::tails_and_ln_probs`].
    #[cfg(test)]
    fn ln_prob_from(self, z: f64, tail: f64) -> f64 {
        if z > self.det_cutoff() {
            return 0.0;
        }
        match self {
            Self::Probit => ln_cdf_from(z, tail),
            Self::Logit => {
                if z >= 0.0 {
                    -(tail.ln_1p())
                } else {
                    z - tail.ln_1p()
                }
            }
        }
    }

    /// [`Self::tail`] and [`Self::ln_prob_from`] of each `z`.
    fn tails_and_ln_probs(self, z: &[f64], tail: &mut [f64], ln_prob: &mut [f64]) {
        let determined = |z: f64| z > self.det_cutoff();
        if matches!(self, Self::Probit) {
            let tails = z.chunks(ROW_BLOCK).zip(tail.chunks_mut(ROW_BLOCK));
            for ((z, tail), ln_prob) in tails.zip(ln_prob.chunks_mut(ROW_BLOCK)) {
                probit_tails_and_ln_probs(z, tail, ln_prob, determined);
            }
            return;
        }
        for (tail, &z) in tail.iter_mut().zip(z) {
            *tail = if determined(z) { -1.0 } else { -z.abs() };
        }
        vmath::exp(tail);
        ln_prob.copy_from_slice(tail);
        vmath::ln_1p(ln_prob);
        for ((&z, tail), ln_prob) in z.iter().zip(tail).zip(ln_prob) {
            (*tail, *ln_prob) = if determined(z) {
                (0.0, 0.0)
            } else if z >= 0.0 {
                (*tail, -*ln_prob)
            } else {
                (*tail, z - *ln_prob)
            };
        }
    }

    /// Per-observation first derivative `d ln P / d eta` and negative second derivative
    /// `-d^2 ln P / d eta^2 >= 0`, accurate in extreme tails, at `z = q * eta` given
    /// `tail == self.tail(z)`.
    fn score_and_weight_from(self, y: bool, z: f64, tail: f64) -> (f64, f64) {
        let pdf = if matches!(self, Self::Probit) {
            std_normal_pdf(z)
        } else {
            0.0
        };
        self.score_and_weight_with(y, z, tail, pdf)
    }

    /// [`Self::score_and_weight_from`] given `pdf == std_normal_pdf(z)`, which `logit` ignores.
    #[inline]
    fn score_and_weight_with(self, y: bool, z: f64, tail: f64, pdf: f64) -> (f64, f64) {
        let q = if y { 1.0 } else { -1.0 };
        if z > self.det_cutoff() {
            return (0.0, 0.0);
        }
        match self {
            Self::Probit => {
                if z > -30.0 {
                    let m = mills_with(z, tail, pdf);
                    let lambda = q * m;
                    let d = (m * (m + z)).max(0.0);
                    (lambda, d)
                } else {
                    let inv_z2 = 1.0 / (z * z);
                    let denom =
                        1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2 - 15.0 * inv_z2 * inv_z2 * inv_z2;
                    let m = -z / denom;
                    let d = (1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2) / (denom * denom);
                    (q * m, d.max(0.0))
                }
            }
            Self::Logit => {
                let (p_hit, p_miss) = if z >= 0.0 {
                    (1.0 / (1.0 + tail), tail / (1.0 + tail))
                } else {
                    (tail / (1.0 + tail), 1.0 / (1.0 + tail))
                };
                (q * p_miss, p_hit * p_miss)
            }
        }
    }

    /// Turns each `z` and `tail` into the two numbers of [`Self::score_and_weight_from`].
    fn scores_and_weights(self, y: &[bool], z: &mut [f64], tail: &mut [f64]) {
        let mut pdf = [0.0; ROW_BLOCK];
        let tails = z.chunks_mut(ROW_BLOCK).zip(tail.chunks_mut(ROW_BLOCK));
        for ((z, tail), y) in tails.zip(y.chunks(ROW_BLOCK)) {
            let pdf = &mut pdf[..z.len()];
            if matches!(self, Self::Probit) {
                pdf.iter_mut()
                    .zip(&*z)
                    .for_each(|(p, &z)| *p = -0.5 * z * z);
                vmath::exp(pdf);
                pdf.iter_mut().for_each(|p| *p *= INV_SQRT_2PI);
            }
            for (((z, tail), &y), &pdf) in z.iter_mut().zip(tail).zip(y).zip(&*pdf) {
                (*z, *tail) = self.score_and_weight_with(y, *z, *tail, pdf);
            }
        }
    }
}

/// [`BinaryLink::tail`] and [`BinaryLink::ln_prob_from`] of up to [`ROW_BLOCK`] rows of `probit`.
fn probit_tails_and_ln_probs(
    z: &[f64],
    tail: &mut [f64],
    ln_prob: &mut [f64],
    determined: impl Fn(f64) -> bool,
) {
    let (mut first, mut second) = ([0.0; ROW_BLOCK], [0.0; ROW_BLOCK]);
    let (a, b) = (&mut first[..z.len()], &mut second[..z.len()]);
    for (((&z, tail), a), b) in z.iter().zip(&mut *tail).zip(&mut *a).zip(&mut *b) {
        [*tail, *a, *b] = if z > -30.0 && !determined(z) {
            erfc_parts(z.abs() * std::f64::consts::FRAC_1_SQRT_2)
        } else {
            [0.0; 3]
        };
    }
    vmath::exp(a);
    vmath::exp(b);
    for ((tail, a), b) in tail.iter_mut().zip(&*a).zip(&*b) {
        *tail *= a * b;
    }
    // [`ln_cdf_from`], with the arguments of each of its two logarithms side by side.
    let (mut above, mut below) = (0, 0);
    for (&z, &tail) in z.iter().zip(&*tail) {
        if z > 0.0 {
            a[above] = -0.5 * tail;
            above += 1;
        } else {
            b[below] = 0.5 * tail;
            below += 1;
        }
    }
    vmath::ln_1p(&mut a[..above]);
    vmath::ln(&mut b[..below]);
    let (mut above, mut below) = (a.iter(), b.iter());
    for ((&z, &tail), ln_prob) in z.iter().zip(&*tail).zip(ln_prob) {
        let side = if z > 0.0 { &mut above } else { &mut below };
        let ln = *side.next().expect("one logarithm for each row");
        *ln_prob = if determined(z) {
            0.0
        } else if z > -30.0 {
            ln
        } else {
            ln_cdf_from(z, tail)
        };
    }
}

struct Derivs {
    ll: f64,
    grad: Vec<f64>,
    /// Negative Hessian (`p x p`, row-major).
    neg_h: Vec<f64>,
}

/// Rows per block when transposing design columns and when handing score/weight pairs to the dense
/// SIMD accumulator.
const ROW_BLOCK: usize = 1024;

/// `n x p` regressor block in the layout the likelihood passes stream over.
///
/// Indicator-heavy designs (`i.year i.region ...`) keep only a handful of nonzero entries per row,
/// so they are stored row-compressed. Every skipped entry is exactly `+0.0`; with finite weights it
/// would only have added `+/-0` to a compensated sum, which leaves `(sum, comp)` bit-identical.
struct RowDesign {
    n: usize,
    p: usize,
    rows: RowStorage,
}

enum RowStorage {
    /// Row-major with rows padded by zeros to `stride` (see [`QuadScoreInfo::stride`]). Only used
    /// when every entry is finite.
    Dense {
        x: Vec<f64>,
        stride: usize,
    },
    Sparse(NonzeroRows),
}

impl RowDesign {
    /// Gather `columns[c][rows[k]]` as entry `(k, c)`.
    fn new(columns: &[&[f64]], rows: &[usize], threads: usize) -> Self {
        let (n, p) = (rows.len(), columns.len());
        // Whole rows if at least half of the entries would be stored.
        let most = (n * p).saturating_sub(1) / 2;
        let storage = NonzeroRows::gather(columns, rows, most, threads)
            .map(RowStorage::Sparse)
            .or_else(|| Self::dense(columns, rows, threads))
            .or_else(|| {
                NonzeroRows::gather(columns, rows, usize::MAX, threads).map(RowStorage::Sparse)
            });
        let rows = storage.expect("the last form takes any number of entries");
        Self { n, p, rows }
    }

    /// [`RowStorage::Dense`], or `None` if an entry is not finite.
    fn dense(columns: &[&[f64]], rows: &[usize], threads: usize) -> Option<RowStorage> {
        let stride = QuadScoreInfo::stride(columns.len());
        let mut x = vec![0.0; rows.len() * stride];
        let mut finite = vec![true; rows.len().div_ceil(TASK_ROWS)];
        let tasks = x.chunks_mut(TASK_ROWS * stride).zip(rows.chunks(TASK_ROWS));
        let tasks = tasks.zip(&mut finite).collect();
        for_each_task(threads, tasks, |((x, rows), finite)| {
            for (rows, block) in rows.chunks(ROW_BLOCK).zip(x.chunks_mut(ROW_BLOCK * stride)) {
                for (c, col) in columns.iter().enumerate() {
                    for (row, &r) in block.chunks_exact_mut(stride).zip(rows) {
                        row[c] = col[r];
                        *finite &= col[r].is_finite();
                    }
                }
            }
        });
        let finite = finite.iter().all(|&finite| finite);
        finite.then_some(RowStorage::Dense { x, stride })
    }

    /// Visit the stored `(column, value)` entries of row `i` in ascending column order.
    #[inline]
    fn for_each_in_row(&self, i: usize, mut f: impl FnMut(usize, f64)) {
        match &self.rows {
            RowStorage::Dense { x, stride } => {
                for (c, &v) in x[i * stride..i * stride + self.p].iter().enumerate() {
                    f(c, v);
                }
            }
            RowStorage::Sparse(x) => {
                let (cols, vals) = x.row(i);
                for (&c, &v) in cols.iter().zip(vals) {
                    f(c as usize, v);
                }
            }
        }
    }

    /// Left-to-right `sum_j x_ij b_j` over the stored entries.
    #[inline]
    fn row_dot(&self, i: usize, b: &[f64]) -> f64 {
        match &self.rows {
            RowStorage::Dense { x, stride } => x[i * stride..i * stride + self.p]
                .iter()
                .zip(b)
                .map(|(a, c)| a * c)
                .sum::<f64>(),
            RowStorage::Sparse(x) => {
                let (cols, vals) = x.row(i);
                cols.iter()
                    .zip(vals)
                    .map(|(&c, a)| a * b[c as usize])
                    .sum::<f64>()
            }
        }
    }

    /// Row `i` with its absent entries spelled out.
    fn full_row(&self, i: usize) -> Vec<f64> {
        let mut row = vec![0.0; self.p];
        self.for_each_in_row(i, |c, v| row[c] = v);
        row
    }

    /// Column vectors of the block (for the jackknife replicate screens).
    fn to_columns(&self) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.n]; self.p];
        (0..self.n).for_each(|i| self.for_each_in_row(i, |c, v| out[c][i] = v));
        out
    }

    /// `sum_i w_i x_ij` per column, each accumulated in ascending row order.
    fn weighted_col_sums(&self, w: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.p];
        for (i, &wi) in w.iter().enumerate() {
            self.for_each_in_row(i, |c, v| out[c] += wi * v);
        }
        out
    }
}

struct BinaryData<'a> {
    link: BinaryLink,
    x: &'a RowDesign,
    y: &'a [bool],
    w: &'a [f64],
    off: &'a [f64],
    p: usize,
    /// Threads for the passes over the rows ([`likelihood_threads`]). They share out rows where
    /// each row stands for itself, and whole cells where rows are added up, so that every sum
    /// takes the rows in their order.
    threads: usize,
}

/// One log-likelihood pass, keeping what [`BinaryData::derivs`] needs at the same coefficients.
#[derive(Default)]
struct LikelihoodPass {
    ll: f64,
    /// `z_i = q_i * eta_i` (zero-weight rows hold anything, no pass reads them).
    z: Vec<f64>,
    /// [`BinaryLink::tail`] at `z_i`.
    tail: Vec<f64>,
    /// The terms of `ll` if several threads compute them.
    terms: Vec<f64>,
}

/// Compensated gradient and lower-triangle negative Hessian of a [`RowStorage::Sparse`] design.
struct SparseScoreInfo {
    grad: Vec<QuadSum>,
    /// Packed lower triangle: cell `(a, c)`, `c <= a`, at `a (a + 1) / 2 + c`.
    info: Vec<QuadSum>,
}

/// The cells of the columns `a` of [`SparseScoreInfo`] that one thread adds up.
struct SparseScoreInfoPart<'a> {
    a: Range<usize>,
    grad: &'a mut [QuadSum],
    info: &'a mut [QuadSum],
}

impl SparseScoreInfoPart<'_> {
    /// Add `gi * x_a` to every gradient cell and `(hi * x_a) * x_c` to every `(a, c <= a)` cell.
    #[inline]
    fn add_row(&mut self, cols: &[u32], vals: &[f64], gi: f64, hi: f64) {
        let first = self.a.start;
        for (k, (&a, &va)) in cols.iter().zip(vals).enumerate() {
            let a = a as usize;
            if a < first {
                continue;
            }
            if a >= self.a.end {
                break;
            }
            self.grad[a - first].add(gi * va);
            let wdx = hi * va;
            if wdx != 0.0 {
                let base = a * (a + 1) / 2 - first * (first + 1) / 2;
                let row = &mut self.info[base..=base + a];
                for (&c, &vc) in cols[..=k].iter().zip(&vals[..=k]) {
                    row[c as usize].add(wdx * vc);
                }
            }
        }
    }
}

impl SparseScoreInfo {
    fn new(p: usize) -> Self {
        Self {
            grad: vec![QuadSum::default(); p],
            info: vec![QuadSum::default(); p * (p + 1) / 2],
        }
    }

    /// The cells of the columns `ranges`, which cover `0..p` one after the other.
    fn parts(&mut self, ranges: Vec<Range<usize>>) -> Vec<SparseScoreInfoPart<'_>> {
        let (mut grad_left, mut info_left) = (&mut self.grad[..], &mut self.info[..]);
        let mut parts = Vec::with_capacity(ranges.len());
        for a in ranges {
            let cells = a.end * (a.end + 1) / 2 - a.start * (a.start + 1) / 2;
            let (grad, info);
            (grad, grad_left) = grad_left.split_at_mut(a.len());
            (info, info_left) = info_left.split_at_mut(cells);
            parts.push(SparseScoreInfoPart { a, grad, info });
        }
        parts
    }

    fn finish(self) -> (Vec<f64>, Vec<f64>) {
        let p = self.grad.len();
        let mut neg_h = vec![0.0; p * p];
        let mut cells = self.info.into_iter();
        for a in 0..p {
            for (c, cell) in cells.by_ref().take(a + 1).enumerate() {
                neg_h[a * p + c] = cell.value();
                neg_h[c * p + a] = cell.value();
            }
        }
        (self.grad.into_iter().map(QuadSum::value).collect(), neg_h)
    }
}

impl BinaryData<'_> {
    fn n(&self) -> usize {
        self.y.len()
    }

    /// `eta_i = sum_j x_ij b_j + off_i` as a function of the row, each summed left to right.
    #[inline]
    fn eta<'s>(&'s self, b: &'s [f64]) -> impl Fn(usize) -> f64 + 's {
        // Absent entries only drop out of the sum while no coefficient turns `0 * b_j` into NaN.
        let finite = b.iter().all(|v| v.is_finite());
        move |i| {
            let xb = if finite {
                self.x.row_dot(i, b)
            } else {
                let row = self.x.full_row(i);
                row.iter().zip(b).map(|(a, c)| a * c).sum::<f64>()
            };
            xb + self.off[i]
        }
    }

    /// Log likelihood at `b` (Neumaier-compensated), leaving `z` / `tail` in `pass`.
    fn evaluate(&self, b: &[f64], pass: &mut LikelihoodPass) -> f64 {
        let n = self.n();
        pass.z.resize(n, 0.0);
        pass.tail.resize(n, 0.0);
        let eta = self.eta(b);
        // The rows from `start` on. The term 0.0 of a zero-weight row does not change the sum.
        let rows = |start: usize, z: &mut [f64], tail: &mut [f64], terms: &mut [f64]| {
            let w = &self.w[start..start + z.len()];
            for (k, (z, &wi)) in z.iter_mut().zip(w).enumerate() {
                let i = start + k;
                if wi != 0.0 {
                    let q = if self.y[i] { 1.0 } else { -1.0 };
                    *z = q * eta(i);
                }
            }
            let blocks = z.chunks(ROW_BLOCK).zip(tail.chunks_mut(ROW_BLOCK));
            for ((z, tail), terms) in blocks.zip(terms.chunks_mut(ROW_BLOCK)) {
                self.link.tails_and_ln_probs(z, tail, terms);
            }
            for (term, &wi) in terms.iter_mut().zip(w) {
                *term = if wi == 0.0 { 0.0 } else { wi * *term };
            }
        };
        let mut ll = QuadSum::default();
        if self.threads > 1 {
            pass.terms.resize(n, 0.0);
            let z = pass.z.chunks_mut(TASK_ROWS);
            let passes = z.zip(pass.tail.chunks_mut(TASK_ROWS));
            let tasks = passes.zip(pass.terms.chunks_mut(TASK_ROWS)).enumerate();
            for_each_task(
                self.threads,
                tasks.collect(),
                |(task, ((z, tail), terms))| {
                    rows(task * TASK_ROWS, z, tail, terms);
                },
            );
            pass.terms.iter().for_each(|&term| ll.add(term));
        } else {
            let mut terms = [0.0; ROW_BLOCK];
            let blocks = pass.z.chunks_mut(ROW_BLOCK);
            for (block, (z, tail)) in blocks.zip(pass.tail.chunks_mut(ROW_BLOCK)).enumerate() {
                let terms = &mut terms[..z.len()];
                rows(block * ROW_BLOCK, z, tail, terms);
                terms.iter().for_each(|&term| ll.add(term));
            }
        }
        pass.ll = ll.value();
        pass.ll
    }

    /// Turns `z` and `tail` of `pass` into the weights `g_i` of the score and `h_i` of the
    /// information, and calls `add(part, rows, g, h)` until each of the `parts` has had all rows
    /// in their order. `rows` is where `g` and `h` lie in the data.
    fn add_weighted_rows<P: Send>(
        &self,
        pass: &mut LikelihoodPass,
        mut parts: Vec<P>,
        add: impl Fn(&mut P, Range<usize>, &[f64], &[f64]) + Sync,
    ) {
        let weigh = |start: usize, z: &mut [f64], tail: &mut [f64]| {
            let rows = start..start + z.len();
            self.link.scores_and_weights(&self.y[rows.clone()], z, tail);
            for ((z, tail), &w) in z.iter_mut().zip(tail).zip(&self.w[rows]) {
                (*z, *tail) = if w == 0.0 {
                    (0.0, 0.0)
                } else {
                    (w * *z, w * *tail)
                };
            }
        };
        if self.threads > 1 {
            let z = pass.z.chunks_mut(TASK_ROWS);
            let tasks = z.zip(pass.tail.chunks_mut(TASK_ROWS)).enumerate();
            for_each_task(self.threads, tasks.collect(), |(task, (z, tail))| {
                weigh(task * TASK_ROWS, z, tail);
            });
            let (g, h) = (&pass.z[..], &pass.tail[..]);
            for_each_task(self.threads, parts, |mut part| {
                add(&mut part, 0..g.len(), g, h)
            });
            return;
        }
        let blocks = pass.z.chunks_mut(ROW_BLOCK);
        for (block, (z, tail)) in blocks.zip(pass.tail.chunks_mut(ROW_BLOCK)).enumerate() {
            let start = block * ROW_BLOCK;
            weigh(start, z, tail);
            for part in &mut parts {
                add(part, start..start + z.len(), z, tail);
            }
        }
    }

    /// Gradient and negative Hessian at the coefficients of `pass`, whose rows it uses up.
    fn derivs(&self, pass: &mut LikelihoodPass) -> Derivs {
        let p = self.p;
        let ll = pass.ll;
        let (grad, neg_h) = match &self.x.rows {
            RowStorage::Dense { x, stride } => {
                let mut acc = QuadScoreInfo::new(p);
                let ranges = balanced_ranges(&acc.row_costs(), self.threads);
                self.add_weighted_rows(pass, acc.parts(ranges), |part, rows, g, h| {
                    part.add_rows(&x[rows.start * stride..rows.end * stride], g, h);
                });
                acc.finish()
            }
            RowStorage::Sparse(x) => {
                let mut acc = SparseScoreInfo::new(p);
                // A stored entry adds to the gradient and to the cells of the entries up to it.
                let ranges = x.shares(p, self.threads, |at, _| at + 2);
                let all_cols: Vec<u32> = (0..p as u32).collect();
                self.add_weighted_rows(pass, acc.parts(ranges), |part, rows, g, h| {
                    for ((i, &gi), &hi) in rows.zip(g).zip(h) {
                        if self.w[i] == 0.0 {
                            continue;
                        }
                        if x.finite_times(gi) && x.finite_times(hi) {
                            let (cols, vals) = x.row(i);
                            part.add_row(cols, vals, gi, hi);
                        } else {
                            // `inf * 0` poisons the cells of absent entries too: spell the row out.
                            part.add_row(&all_cols, &x.full_row(i, p), gi, hi);
                        }
                    }
                });
                acc.finish()
            }
        };
        Derivs { ll, grad, neg_h }
    }

    /// The scores `lambda_i x_i` of the rows, without weights.
    fn scores(&self, b: &[f64]) -> DesignRows<'static> {
        let (n, p) = (self.n(), self.p);
        let eta = self.eta(b);
        let mut lambda = vec![0.0; n];
        let tasks = lambda.chunks_mut(TASK_ROWS).enumerate().collect();
        for_each_task(self.threads, tasks, |(task, lambda)| {
            for (k, lambda) in lambda.iter_mut().enumerate() {
                let i = task * TASK_ROWS + k;
                let q = if self.y[i] { 1.0 } else { -1.0 };
                let z = q * eta(i);
                let tail = self.link.tail(z);
                *lambda = self.link.score_and_weight_from(self.y[i], z, tail).0;
            }
        });
        match &self.x.rows {
            // With fewer columns `weighted_xtx` rounds as the loop over whole rows does.
            RowStorage::Sparse(x) if p >= 8 => {
                DesignRows::nonzero(x.scaled(&lambda, 1, p), n, p, self.threads)
            }
            _ => {
                let mut out = vec![0.0; n * p];
                for (i, &lambda) in lambda.iter().enumerate() {
                    let row = &mut out[i * p..(i + 1) * p];
                    row.fill(lambda * 0.0);
                    self.x.for_each_in_row(i, |a, v| row[a] = lambda * v);
                }
                DesignRows::owned(out, n, p)
            }
        }
    }

    /// Weighted column squared norms `sum_i w_i x_{ij}^2`, used for scale-invariant flat-Hessian
    /// detection under `asis` separation.
    fn col_norm2(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.p];
        for (i, &wi) in self.w.iter().enumerate() {
            if wi != 0.0 {
                self.x.for_each_in_row(i, |a, v| out[a] += wi * v * v);
            }
        }
        out
    }
}

/// Compensated matrix-vector product `A * v` (`n x n` row-major) using Neumaier summation,
/// matching Stata Mata's quad-precision dot product on Newton steps.
fn mat_vec_comp(a: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut s = QuadSum::default();
        for j in 0..n {
            s.add(a[i * n + j] * v[j]);
        }
        out[i] = s.value();
    }
    out
}

/// Symmetric PSD generalized inverse via largest-diagonal pivot sweep dividing the pivot row
/// before updating the Schur complement (`div_first`, no `sqrt` equilibration noise), matching
/// Stata's `invsym()` rounding on both full-rank and rank-deficient binary MLE Hessians.
fn invsym_sweep_div_first(a: &[f64], n: usize) -> (Vec<f64>, usize) {
    const ABS_TOL: f64 = 1e-19;
    const REL_TOL: f64 = 1e-9;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut m = a.to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (m[i * n + j] + m[j * n + i]);
            m[i * n + j] = avg;
            m[j * n + i] = avg;
        }
    }
    let orig: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    let mut swept = vec![false; n];
    let mut row_k = vec![0.0; n];
    let mut rank = 0usize;
    for _ in 0..n {
        let mut best_k: Option<usize> = None;
        let mut best_d = 0.0f64;
        for k in 0..n {
            if swept[k] {
                continue;
            }
            let o = orig[k];
            let d = m[k * n + k];
            if o.is_finite()
                && d.is_finite()
                && o > ABS_TOL
                && d > ABS_TOL
                && d > REL_TOL * o
                && d > best_d
            {
                best_d = d;
                best_k = Some(k);
            }
        }
        let Some(k) = best_k else {
            break;
        };
        let d = m[k * n + k];
        swept[k] = true;
        rank += 1;
        for j in 0..n {
            if j != k {
                m[k * n + j] /= d;
            }
        }
        row_k.copy_from_slice(&m[k * n..(k + 1) * n]);
        for (i, row) in m.chunks_exact_mut(n).enumerate() {
            let aik = row[k];
            if i == k || aik == 0.0 {
                continue;
            }
            for (cell, v) in row.iter_mut().zip(&row_k) {
                *cell -= aik * v;
            }
            row[k] = aik / d;
        }
        m[k * n + k] = -1.0 / d;
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        if !swept[i] {
            continue;
        }
        for j in 0..n {
            if swept[j] {
                out[i * n + j] = -m[i * n + j];
            }
        }
    }
    (out, rank)
}

/// Whether the curvature `d` of a regressor has not vanished relative to its squared norm.
fn is_active(d: f64, col_norm2: f64) -> bool {
    d.is_finite() && d > 1e-19 && d > 1e-13 * col_norm2.max(f64::MIN_POSITIVE)
}

/// Invert `neg_h` for OIM covariance or a Newton step, zeroing flat directions whose curvature
/// has vanished relative to the regressor's weighted squared norm (`H_jj <= 1e-13 * sum w x_j^2`,
/// scale-invariant), using Stata's unscaled largest-diagonal pivot sweep [`invsym_sweep_div_first`].
/// Returns `(inv, rank, active_len)`.
fn invert_neg_h(neg_h: &[f64], col_norm2: &[f64], p: usize) -> (Vec<f64>, usize, usize) {
    if p == 0 {
        return (Vec::new(), 0, 0);
    }
    let active: Vec<usize> = (0..p)
        .filter(|&j| is_active(neg_h[j * p + j], col_norm2[j]))
        .collect();
    let m = active.len();
    if m == 0 {
        return (vec![0.0; p * p], 0, 0);
    }
    let mut sub = vec![0.0; m * m];
    for (a, &ra) in active.iter().enumerate() {
        for (c, &cc) in active.iter().enumerate() {
            sub[a * m + c] = neg_h[ra * p + cc];
        }
    }
    let (sub_inv, rank) = invsym_sweep_div_first(&sub, m);
    let mut out = vec![0.0; p * p];
    for (a, &ra) in active.iter().enumerate() {
        for (c, &cc) in active.iter().enumerate() {
            out[ra * p + cc] = sub_inv[a * m + c];
        }
    }
    (out, rank, m)
}

/// The inverse of an information matrix, as [`invert_neg_h`] finds it.
enum StepInverse {
    Cells {
        cells: Vec<f64>,
        rank: usize,
        active: usize,
    },
    /// With hundreds of dummies; all columns count.
    Blocks(SparseInverse),
}

impl StepInverse {
    fn of(neg_h: &[f64], col_norm2: &[f64], p: usize) -> Self {
        // Clearly more than what [`is_active`] wants, and than the rounding of probabilities near one.
        let is_clear = |j: usize| is_active(1e-2 * neg_h[j * p + j], col_norm2[j]);
        if let Some(blocks) = SparseInverse::of(neg_h, p) {
            if (0..p).all(is_clear) {
                return Self::Blocks(blocks);
            }
            doubt();
        }
        let (cells, rank, active) = invert_neg_h(neg_h, col_norm2, p);
        Self::Cells {
            cells,
            rank,
            active,
        }
    }

    /// The rank and the number of regressors that are not flat, of `p`.
    fn ranks(&self, p: usize) -> (usize, usize) {
        match self {
            Self::Cells { rank, active, .. } => (*rank, *active),
            Self::Blocks(_) => (p, p),
        }
    }
}

impl From<StepInverse> for Bread {
    fn from(inverse: StepInverse) -> Self {
        match inverse {
            StepInverse::Cells { cells, .. } => cells.into(),
            StepInverse::Blocks(blocks) => blocks.into(),
        }
    }
}

struct FitOutcome {
    b: Vec<f64>,
    derivs: Derivs,
    /// The inverse at `b`, if a step needed it.
    inverse: Option<StepInverse>,
    converged: bool,
    iterations: usize,
    ilog: Vec<f64>,
}

impl From<MlFit> for FitOutcome {
    fn from(fit: MlFit) -> Self {
        let MlDerivs { ll, grad, neg_h } = fit.derivs;
        Self {
            b: fit.b,
            derivs: Derivs { ll, grad, neg_h },
            inverse: None,
            converged: fit.converged,
            iterations: fit.iterations,
            ilog: Vec::new(),
        }
    }
}

/// For a fit with constraints.
impl MlProblem for BinaryData<'_> {
    fn dim(&self) -> usize {
        self.p
    }

    fn has_probabilities(&self) -> bool {
        true
    }

    fn loglik(&self, b: &[f64]) -> f64 {
        self.evaluate(b, &mut LikelihoodPass::default())
    }

    fn derivs(&self, b: &[f64]) -> MlDerivs {
        let mut pass = LikelihoodPass::default();
        self.evaluate(b, &mut pass);
        let Derivs { ll, grad, neg_h } = BinaryData::derivs(self, &mut pass);
        MlDerivs { ll, grad, neg_h }
    }
}

/// The coefficients and the log likelihood of `probit, asis` for other commands to start from.
/// With `constant` the last column is the constant.
pub(crate) fn probit_as_is(
    columns: &[&[f64]],
    constant: bool,
    [w, off]: [&[f64]; 2],
    y: &[bool],
    tolerances: &MlTolerances,
    cancel: &crate::session::CancelToken,
) -> Result<(Vec<f64>, f64), SessionError> {
    let (link, p) = (BinaryLink::Probit, columns.len());
    let rows: Vec<usize> = (0..y.len()).collect();
    let x = RowDesign::new(columns, &rows, 1);
    let data = BinaryData {
        link,
        x: &x,
        y,
        w,
        off,
        p,
        threads: 1,
    };
    let total: f64 = w.iter().sum();
    let positive: f64 = w.iter().zip(y).filter(|(_, y)| **y).map(|(w, _)| w).sum();
    let mut b0 = vec![0.0; p];
    if constant && positive > 0.0 && positive < total {
        let mean_off = w.iter().zip(off).map(|(w, off)| w * off).sum::<f64>() / total;
        b0[p - 1] = link.null_intercept(positive / total) - mean_off;
    }
    let fit = newton_raphson(&data, b0, 300, tolerances, cancel)?;
    Ok((fit.b, fit.derivs.ll))
}

fn newton_raphson(
    data: &BinaryData<'_>,
    b0: Vec<f64>,
    max_iter: usize,
    tolerances: &MlTolerances,
    cancel: &crate::session::CancelToken,
) -> Result<FitOutcome, SessionError> {
    let mut decisions = Decisions::default();
    tolerances.reject_blocks_if_tight();
    let p = data.p;
    let mut drift = Drift::new(true);
    let mut b = b0;
    // `accepted` always holds the pass at the coefficients the next `derivs` call needs.
    let mut accepted = LikelihoodPass::default();
    let mut trial_pass = LikelihoodPass::default();
    data.evaluate(&b, &mut accepted);
    let mut cur = data.derivs(&mut accepted);
    let mut ilog = vec![cur.ll];
    if p == 0 {
        return Ok(FitOutcome {
            b,
            derivs: cur,
            inverse: None,
            converged: true,
            iterations: 0,
            ilog,
        });
    }
    let col_norm2 = data.col_norm2();
    let sum_w: f64 = data.w.iter().sum();
    let mut converged = false;
    let mut iterations = 0usize;
    // That of `cur`.
    let mut inverse = None;
    for it in 1..=max_iter {
        cancel.check()?;
        let grad_inf = cur.grad.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
        let inv = inverse.get_or_insert_with(|| StepInverse::of(&cur.neg_h, &col_norm2, p));
        let (h_rank, h_active) = inv.ranks(p);
        if h_active == 0 && grad_inf <= 1e-12 {
            iterations = it;
            ilog.push(cur.ll);
            converged = true;
            break;
        }
        let (mut step, inv) = match &*inv {
            StepInverse::Blocks(blocks) => (blocks.times(&cur.grad), None),
            StepInverse::Cells { .. } if h_rank == 0 => (cur.grad.clone(), None),
            StepInverse::Cells { cells, .. } => (mat_vec_comp(cells, &cur.grad, p), Some(cells)),
        };
        // An overshooting step can leave a direction where the curvature vanishes but the score does
        // not. The coefficients then also move along it, by one standardized unit of the regressor.
        let flat = |inv: &[f64]| (0..p).filter(|j| inv[j * p + j] == 0.0).collect::<Vec<_>>();
        for (inv, j) in (inv.iter()).flat_map(|inv| flat(inv).into_iter().map(move |j| (inv, j))) {
            let mut along = mat_vec(inv, &cur.neg_h[j * p..(j + 1) * p], p);
            along.iter_mut().for_each(|a| *a = -*a);
            along[j] = 1.0;
            let score: f64 = along.iter().zip(&cur.grad).map(|(a, g)| a * g).sum();
            if score.abs() >= 1e-8 * (sum_w * col_norm2[j]).sqrt() && score != 0.0 {
                let unit = score.signum() * (sum_w / col_norm2[j]).sqrt();
                step.iter_mut()
                    .zip(&along)
                    .for_each(|(s, a)| *s += unit * a);
            }
        }
        let slope: f64 = step.iter().zip(&cur.grad).map(|(a, c)| a * c).sum();
        if !(slope > 0.0 && step.iter().all(|s| s.is_finite())) {
            if h_rank == h_active && grad_inf <= 1e-12 {
                iterations = it;
                ilog.push(cur.ll);
                converged = true;
                break;
            }
            step = (0..p)
                .map(|j| cur.grad[j] / cur.neg_h[j * p + j].abs().max(1e-8))
                .collect();
        }
        let mut scale = 1.0;
        let mut b_new: Vec<f64>;
        let mut ll_new;
        let mut halvings = 0usize;
        loop {
            b_new = b.iter().zip(&step).map(|(x, s)| x + scale * s).collect();
            ll_new = data.evaluate(&b_new, &mut accepted);
            if ll_new.is_finite()
                && decisions.is_no_loss(ll_new, cur.ll, 1e-12 * cur.ll.abs().max(1.0))
            {
                break;
            }
            halvings += 1;
            if halvings > 60 {
                break;
            }
            scale *= 0.5;
        }
        if halvings == 0 && ll_new.is_finite() {
            // Forward stepping (observed black-box against Stata 19.5 `ml`): after an improving
            // full Newton step, extend it by increments 1/8, 1/4, 1/2, 1, ... while the
            // log likelihood keeps strictly increasing, keeping the last improvement.
            let mut increment = 0.125;
            let mut best_scale = 1.0;
            for _ in 0..100 {
                let trial_scale = best_scale + increment;
                let trial: Vec<f64> = b
                    .iter()
                    .zip(&step)
                    .map(|(x, s)| x + trial_scale * s)
                    .collect();
                let ll_trial = data.evaluate(&trial, &mut trial_pass);
                if !(ll_trial.is_finite() && decisions.is_gain(ll_trial, ll_new)) {
                    break;
                }
                best_scale = trial_scale;
                b_new = trial;
                ll_new = ll_trial;
                std::mem::swap(&mut accepted, &mut trial_pass);
                increment *= 2.0;
            }
            scale = best_scale;
        }
        let next = data.derivs(&mut accepted);
        drift.step((&b, &cur.neg_h), (&b_new, &next.neg_h), scale);
        iterations = it;
        let gain = (next.ll - cur.ll).max(0.0) / (cur.ll.abs() + 1.0);
        let change = b_new
            .iter()
            .zip(&b)
            .map(|(n, o)| (n - o).abs() / (o.abs() + 1.0))
            .fold(0.0, f64::max);
        let is_small = decisions.is_at_most(gain, tolerances.likelihood)
            || decisions.is_at_most(change, tolerances.coefficients);
        let inv_next = StepInverse::of(&next.neg_h, &col_norm2, p);
        let (rank_next, active_next) = inv_next.ranks(p);
        let next_grad_inf = next.grad.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
        // Black-box Stata 19.5 `moptimize`:
        // - `active_next == 0` (all curvature vanished): converge once `|g|_inf < 1e-8`.
        // - `rank_next < active_next` (off-diagonally singular positive-diagonal Hessian block,
        //   e.g. quasi-complete hyperplane separation or rotated `u1=x+d, u2=x-d`): non-concave,
        //   never declares convergence (`r(430)` at `max_iter`).
        // - `rank_next == active_next` (non-singular active block, including `0 < active_next < p`
        //   with zero-diagonal completely determined regressors): converge when `g' H_inv g < 1e-5`
        //   and every inactive (zero-diagonal) coordinate satisfies `|g_j| < 1e-8`.
        let nrtol = if active_next == 0 {
            next_grad_inf < 1e-8
        } else if rank_next < active_next {
            false
        } else {
            let inactive_ok = active_next == p
                || (0..p).all(|j| {
                    is_active(next.neg_h[j * p + j], col_norm2[j]) || next.grad[j].abs() < 1e-8
                });
            if !inactive_ok {
                false
            } else {
                let g = &next.grad;
                let v = match &inv_next {
                    StepInverse::Cells { cells, .. } => mat_vec(cells, g, p),
                    StepInverse::Blocks(blocks) => blocks.times(g),
                };
                let q = g.iter().zip(&v).map(|(a, c)| a * c).sum::<f64>();
                q.is_finite() && decisions.is_below(q.abs(), tolerances.scaled_gradient)
            }
        };
        b = b_new;
        cur = next;
        inverse = Some(inv_next);
        ilog.push(cur.ll);
        converged = is_small && nrtol;
        settled()?;
        if converged {
            break;
        }
    }
    Ok(FitOutcome {
        b,
        derivs: cur,
        inverse,
        converged,
        iterations,
        ilog,
    })
}

/// Fit a binary outcome to the `px` columns of `x` (row by row, the constant last if there is one)
/// just as `logit, asis` and `probit, asis` do, and return the coefficients and the log likelihood.
///
/// Black-box: models with panel effects start where these stop. That matters if a coefficient has no
/// maximum, and holds even where these do not converge.
pub(crate) fn fit_pooled(
    link: BinaryLink,
    (x, px, constant): (&[f64], usize, bool),
    y: &[f64],
    (w, off): (&[f64], &[f64]),
    threads: usize,
    cancel: &crate::session::CancelToken,
) -> Result<(Vec<f64>, f64), SessionError> {
    let column = |j| x.iter().skip(j).step_by(px).copied().collect();
    let columns: Vec<Vec<f64>> = (0..px).map(column).collect();
    let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let rows: Vec<usize> = (0..y.len()).collect();
    let y: Vec<bool> = y.iter().map(|y| *y != 0.0).collect();
    let data = BinaryData {
        link,
        x: &RowDesign::new(&columns, &rows, threads),
        y: &y,
        w,
        off,
        p: px,
        threads,
    };
    let mut start = vec![0.0; px];
    if constant {
        let total: f64 = w.iter().sum();
        let ones: f64 = w.iter().zip(&y).filter(|(_, y)| **y).map(|(w, _)| w).sum();
        let shift = w.iter().zip(off).map(|(w, off)| w * off).sum::<f64>() / total;
        start[px - 1] = link.null_intercept(ones / total) - shift;
    }
    let fit = newton_raphson(&data, start, 300, &MlTolerances::DEFAULT, cancel)?;
    Ok((fit.b, fit.derivs.ll))
}

fn is_binary_replicate_full_rank(
    col_vecs: &[Vec<f64>],
    w_rep: &[f64],
    cons_pos: Option<usize>,
    p: usize,
) -> bool {
    let n = w_rep.len();
    if let Some(cpos) = cons_pos {
        let slopes: Vec<usize> = (0..p).filter(|&a| a != cpos).collect();
        let m = slopes.len();
        if m == 0 {
            return true;
        }
        let w_sum: f64 = w_rep.iter().copied().sum();
        if !(w_sum > 0.0 && w_sum.is_finite()) {
            return false;
        }
        let mut means = vec![0.0; m];
        for (s, &a) in slopes.iter().enumerate() {
            let col = &col_vecs[a];
            let mut acc = 0.0;
            for i in 0..n {
                let wi = w_rep[i];
                if wi != 0.0 {
                    acc += wi * col[i];
                }
            }
            means[s] = acc / w_sum;
        }
        let mut gram = vec![0.0; m * m];
        for i in 0..n {
            let wi = w_rep[i];
            if wi == 0.0 {
                continue;
            }
            for r in 0..m {
                let dr = col_vecs[slopes[r]][i] - means[r];
                let wdr = wi * dr;
                for c in 0..=r {
                    gram[r * m + c] += wdr * (col_vecs[slopes[c]][i] - means[c]);
                }
            }
        }
        for r in 0..m {
            let d = gram[r * m + r];
            if !d.is_finite() || d <= 0.0 {
                return false;
            }
            for c in 0..r {
                gram[c * m + r] = gram[r * m + c];
            }
        }
        invert_sym(&gram, m).is_some()
    } else {
        if p == 0 {
            return true;
        }
        let mut gram = vec![0.0; p * p];
        for i in 0..n {
            let wi = w_rep[i];
            if wi == 0.0 {
                continue;
            }
            for r in 0..p {
                let wr = wi * col_vecs[r][i];
                for c in 0..=r {
                    gram[r * p + c] += wr * col_vecs[c][i];
                }
            }
        }
        for r in 0..p {
            let d = gram[r * p + r];
            if !d.is_finite() || d <= 0.0 {
                return false;
            }
            for c in 0..r {
                gram[c * p + r] = gram[r * p + c];
            }
        }
        invert_sym(&gram, p).is_some()
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_binary_replicate(
    link: BinaryLink,
    x: &RowDesign,
    y: &[bool],
    w_rep: &[f64],
    off: &[f64],
    col_vecs: &[Vec<f64>],
    p: usize,
    cons_pos: Option<usize>,
    base_screen_cols: &[Vec<f64>],
    full_omitted: &[bool],
    asis: bool,
    iterate_specified: bool,
    max_iter: usize,
    is_fweight: bool,
    check_subsample: bool,
    cancel: &crate::session::CancelToken,
) -> Result<Option<Vec<f64>>, SessionError> {
    let n = y.len();
    if check_subsample {
        let mut rep_alive = vec![false; n];
        let mut n_alive = 0usize;
        let mut any_pos = false;
        let mut any_neg = false;
        let mut w_alive_sum = 0.0;
        for i in 0..n {
            let alive_i = w_rep[i] > 0.0;
            rep_alive[i] = alive_i;
            if alive_i {
                n_alive += 1;
                w_alive_sum += w_rep[i];
                if y[i] {
                    any_pos = true;
                } else {
                    any_neg = true;
                }
            }
        }
        if n_alive < 2 || (!asis && (!any_pos || !any_neg)) || (is_fweight && w_alive_sum < 2.0) {
            return Ok(None);
        }
        if !asis {
            for (a, col) in col_vecs.iter().enumerate() {
                if Some(a) == cons_pos {
                    continue;
                }
                if matches!(
                    screen_column_float32(col, y, &rep_alive),
                    Err(_) | Ok(Some(_))
                ) {
                    return Ok(None);
                }
            }
            for base_col in base_screen_cols {
                if matches!(
                    screen_column_float32(base_col, y, &rep_alive),
                    Err(_) | Ok(Some(_))
                ) {
                    return Ok(None);
                }
            }
        }
        if !is_binary_replicate_full_rank(col_vecs, w_rep, cons_pos, p) {
            return Ok(None);
        }
    }

    let rep_data = BinaryData {
        link,
        x,
        y,
        w: w_rep,
        off,
        p,
        threads: 1,
    };
    // Black-box Stata 19.5: `jackknife` always fits each replicate fresh from Stata's null
    // intercept start `b0` (eliminating warm-start drift along quasi-separation rays).
    let mut b0 = vec![0.0; p];
    if let Some(cpos) = cons_pos {
        let sw_r: f64 = w_rep.iter().copied().sum();
        let sy_r: f64 = w_rep
            .iter()
            .zip(y)
            .filter(|(_, yi)| **yi)
            .map(|(wi, _)| wi)
            .sum();
        if sw_r > 0.0 && sy_r > 0.0 && sy_r < sw_r {
            let mean_off_r = w_rep.iter().zip(off).map(|(wi, oi)| wi * oi).sum::<f64>() / sw_r;
            b0[cpos] = link.null_intercept(sy_r / sw_r) - mean_off_r;
        }
    }
    let rep_fit = newton_raphson(&rep_data, b0, max_iter, &MlTolerances::DEFAULT, cancel)?;
    if (!iterate_specified && !rep_fit.converged) || !rep_fit.b.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    // Black-box Stata 19.5: `jackknife` drops a replicate into `e(N_misreps)` whenever any
    // parameter's zero-estimate / zero-variance omitted signature `(b_j == 0 && V_oim[j,j] == 0)`
    // differs from the full-sample fit's signature (`full_omitted[j]`).
    if p > 0 {
        let rep_col_norm2 = rep_data.col_norm2();
        let (v_oim_rep, _, _) = invert_neg_h(&rep_fit.derivs.neg_h, &rep_col_norm2, p);
        if (0..p).any(|j| (rep_fit.b[j] == 0.0 && v_oim_rep[j * p + j] == 0.0) != full_omitted[j]) {
            return Ok(None);
        }
    }
    Ok(Some(rep_fit.b))
}

/// Check whether a nested inner jackknife chain `[head, rest...]` succeeds (`rc == 0`) on a
/// replicate subsample given by `w_sub`. Short-circuits as soon as accumulated valid inner
/// replicate count and weight satisfy Stata's minimum (`1` for `[pw]` without `mse`, else `2`).
#[allow(clippy::too_many_arguments)]
fn binary_inner_chain_feasible(
    session: &StataSession,
    inner_chain: &[crate::estimation::ml_common::JackknifeOpts],
    link: BinaryLink,
    x: &RowDesign,
    y: &[bool],
    w_sub: &[f64],
    off: &[f64],
    col_vecs: &[Vec<f64>],
    p: usize,
    cons_pos: Option<usize>,
    base_screen_cols: &[Vec<f64>],
    full_omitted: &[bool],
    asis: bool,
    iterate_specified: bool,
    max_iter: usize,
    weight_kind: Option<WeightKind>,
    alive_orig: &[usize],
    cancel: &crate::session::CancelToken,
) -> Result<bool, SessionError> {
    let Some((head, rest)) = inner_chain.split_first() else {
        return Ok(true);
    };
    let n = y.len();
    let is_fweight = weight_kind == Some(WeightKind::Frequency);
    let scale_pw_iw = matches!(
        weight_kind,
        Some(WeightKind::Probability | WeightKind::Importance)
    );
    let allow_single = weight_kind == Some(WeightKind::Probability) && !head.mse;
    let min_valid_count = if allow_single { 1usize } else { 2usize };
    let min_valid_m = if allow_single { 1.0 } else { 2.0 };
    let active: Vec<usize> = (0..n).filter(|&i| w_sub[i] > 0.0).collect();
    let mut w_next = vec![0.0f64; n];

    if !head.cluster.is_empty() {
        let sub_orig: Vec<usize> = active.iter().map(|&i| alive_orig[i]).collect();
        let Ok((ids, g_count)) =
            crate::estimation::ml_common::multi_cluster_groups(session, &head.cluster, &sub_orig)
        else {
            return Ok(false);
        };
        if g_count < 3 {
            return Ok(false);
        }
        let cluster_fw = if is_fweight {
            let w_active: Vec<f64> = active.iter().map(|&i| w_sub[i]).collect();
            let Ok(cfw) =
                crate::estimation::ml_common::validate_cluster_fweights(&ids, g_count, &w_active)
            else {
                return Ok(false);
            };
            Some(cfw)
        } else {
            None
        };
        let rep_scale = if scale_pw_iw && g_count >= 2 {
            (g_count as f64) / ((g_count - 1) as f64)
        } else {
            1.0
        };
        let mut valid_count = 0usize;
        let mut valid_m_sum = 0.0f64;
        for g in 0..g_count {
            cancel.check()?;
            let m_g = cluster_fw.as_ref().map_or(1.0, |cfw| cfw[g]);
            w_next.copy_from_slice(w_sub);
            for (k, &pos) in active.iter().enumerate() {
                if ids[k] == g {
                    w_next[pos] = if is_fweight {
                        (w_sub[pos] - 1.0).max(0.0)
                    } else {
                        0.0
                    };
                } else if scale_pw_iw {
                    w_next[pos] = w_sub[pos] * rep_scale;
                }
            }
            let check_sub = w_next.iter().any(|&wi| wi <= 0.0);
            if solve_binary_replicate(
                link,
                x,
                y,
                &w_next,
                off,
                col_vecs,
                p,
                cons_pos,
                base_screen_cols,
                full_omitted,
                asis,
                iterate_specified,
                max_iter,
                is_fweight,
                check_sub,
                cancel,
            )?
            .is_none()
            {
                continue;
            }
            if !rest.is_empty()
                && !binary_inner_chain_feasible(
                    session,
                    rest,
                    link,
                    x,
                    y,
                    &w_next,
                    off,
                    col_vecs,
                    p,
                    cons_pos,
                    base_screen_cols,
                    full_omitted,
                    asis,
                    iterate_specified,
                    max_iter,
                    weight_kind,
                    alive_orig,
                    cancel,
                )?
            {
                continue;
            }
            valid_count += 1;
            valid_m_sum += m_g;
            if valid_count >= min_valid_count && valid_m_sum >= min_valid_m {
                return Ok(true);
            }
        }
        Ok(false)
    } else {
        let rep_scale = if scale_pw_iw && active.len() >= 2 {
            (active.len() as f64) / ((active.len() - 1) as f64)
        } else {
            1.0
        };
        let mut valid_count = 0usize;
        let mut valid_m_sum = 0.0f64;
        for &pos in &active {
            cancel.check()?;
            let m_r = if is_fweight { w_sub[pos] } else { 1.0 };
            w_next.copy_from_slice(w_sub);
            if scale_pw_iw {
                for &ap in &active {
                    w_next[ap] = if ap == pos {
                        0.0
                    } else {
                        w_sub[ap] * rep_scale
                    };
                }
            } else {
                w_next[pos] = if is_fweight {
                    (w_sub[pos] - 1.0).max(0.0)
                } else {
                    0.0
                };
            }
            let check_sub = w_next.iter().any(|&wi| wi <= 0.0);
            if solve_binary_replicate(
                link,
                x,
                y,
                &w_next,
                off,
                col_vecs,
                p,
                cons_pos,
                base_screen_cols,
                full_omitted,
                asis,
                iterate_specified,
                max_iter,
                is_fweight,
                check_sub,
                cancel,
            )?
            .is_none()
            {
                continue;
            }
            if !rest.is_empty()
                && !binary_inner_chain_feasible(
                    session,
                    rest,
                    link,
                    x,
                    y,
                    &w_next,
                    off,
                    col_vecs,
                    p,
                    cons_pos,
                    base_screen_cols,
                    full_omitted,
                    asis,
                    iterate_specified,
                    max_iter,
                    weight_kind,
                    alive_orig,
                    cancel,
                )?
            {
                continue;
            }
            valid_count += 1;
            valid_m_sum += m_r;
            if valid_count >= min_valid_count && valid_m_sum >= min_valid_m {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_binary_jackknife(
    session: &StataSession,
    jk: &crate::estimation::ml_common::JackknifeOpts,
    inner_chain: &[crate::estimation::ml_common::JackknifeOpts],
    link: BinaryLink,
    x: &RowDesign,
    y: &[bool],
    w: &[f64],
    off: &[f64],
    p: usize,
    b_full: &[f64],
    full_omitted: &[bool],
    cons_pos: Option<usize>,
    base_screen_cols: &[Vec<f64>],
    asis: bool,
    iterate_specified: bool,
    max_iter: usize,
    weight_kind: Option<WeightKind>,
    sample: &SampleIndexMap,
    alive_idx: &[usize],
    cancel: &crate::session::CancelToken,
) -> Result<
    (crate::estimation::ml_common::JackknifeSummary, Option<f64>),
    crate::estimation::ml_common::JackknifeError,
> {
    use crate::estimation::ml_common::JackknifeError;

    let n = y.len();
    let is_fweight = weight_kind == Some(WeightKind::Frequency);
    let kept = sample.kept_rows();
    let alive_orig: Vec<usize> = alive_idx.iter().map(|&i| kept[i]).collect();

    let (cl_ids_opt, cluster_fw_opt, n_attempted, n_clust) = if !jk.cluster.is_empty() {
        let (ids, g) =
            crate::estimation::ml_common::multi_cluster_groups(session, &jk.cluster, &alive_orig)
                .map_err(JackknifeError::PreRep)?;
        if g < 3 {
            return Err(JackknifeError::PreRep(SessionError::runtime(
                459,
                "insufficient number of clusters",
            )));
        }
        let cluster_fw = if is_fweight {
            Some(
                crate::estimation::ml_common::validate_cluster_fweights(&ids, g, w)
                    .map_err(JackknifeError::PreRep)?,
            )
        } else {
            None
        };
        (Some(ids), cluster_fw, g, Some(g as f64))
    } else {
        (None, None, n, None)
    };

    let col_vecs = x.to_columns();

    let mut reps: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n_attempted);
    let mut w_rep = vec![0.0; n];
    let scale_pw_iw = matches!(
        weight_kind,
        Some(WeightKind::Probability | WeightKind::Importance)
    );
    let pw_iw_scale = if scale_pw_iw && n_attempted >= 2 {
        (n_attempted as f64) / ((n_attempted - 1) as f64)
    } else {
        1.0
    };

    for r in 0..n_attempted {
        cancel.check().map_err(JackknifeError::PostRep)?;
        let (m_r, row_dropped) = if let Some(cl_ids) = &cl_ids_opt {
            if let Some(cfw) = &cluster_fw_opt {
                let fw_g = cfw[r];
                for i in 0..n {
                    w_rep[i] = if cl_ids[i] == r { w[i] - 1.0 } else { w[i] };
                }
                (fw_g, fw_g <= 1.0)
            } else {
                for i in 0..n {
                    w_rep[i] = if cl_ids[i] == r {
                        0.0
                    } else if scale_pw_iw {
                        w[i] * pw_iw_scale
                    } else {
                        w[i]
                    };
                }
                (1.0, true)
            }
        } else if is_fweight {
            w_rep.copy_from_slice(w);
            w_rep[r] -= 1.0;
            (w[r], w_rep[r] <= 0.0)
        } else {
            if scale_pw_iw {
                for i in 0..n {
                    w_rep[i] = if i == r { 0.0 } else { w[i] * pw_iw_scale };
                }
            } else {
                w_rep.copy_from_slice(w);
                w_rep[r] = 0.0;
            }
            (1.0, true)
        };

        let Some(b_r) = solve_binary_replicate(
            link,
            x,
            y,
            &w_rep,
            off,
            &col_vecs,
            p,
            cons_pos,
            base_screen_cols,
            full_omitted,
            asis,
            iterate_specified,
            max_iter,
            is_fweight,
            row_dropped,
            cancel,
        )
        .map_err(JackknifeError::PostRep)?
        else {
            continue;
        };

        if !inner_chain.is_empty()
            && !binary_inner_chain_feasible(
                session,
                inner_chain,
                link,
                x,
                y,
                &w_rep,
                off,
                &col_vecs,
                p,
                cons_pos,
                base_screen_cols,
                full_omitted,
                asis,
                iterate_specified,
                max_iter,
                weight_kind,
                &alive_orig,
                cancel,
            )
            .map_err(JackknifeError::PostRep)?
        {
            continue;
        }
        reps.push((b_r, m_r));
    }

    let allow_single_rep = weight_kind == Some(WeightKind::Probability) && !jk.mse;
    let mut summary = crate::estimation::ml_common::aggregate_jackknife(
        b_full,
        &reps,
        n_attempted,
        jk.mse,
        allow_single_rep,
    )
    .map_err(JackknifeError::PostRep)?;
    crate::estimation::ml_common::apply_jackknife_weight_adjustment(
        &mut summary,
        b_full,
        n_attempted,
        weight_kind,
        jk.mse,
    );
    Ok((summary, n_clust))
}

/// Separation outcome of one regressor column in IEEE 754 `float` (`f32`) precision, matching
/// Stata 19.5 `logit`/`probit` perfect-prediction screening (rules `1`, `2`, `3`, or `_rc = 2000`):
///
/// - `max0 < min1 || max1 < min0`: strict complete separation -> `_rc = 2000`.
/// - `max0 == min1 == v` (not constant): `x < v => y = 0` and `x > v => y = 1`, `x == v` mixed.
///   - Both sides present -> code `2`: `[2, v, -1, n_lo + n_hi]`.
///   - Only `x > v` -> code `1`: `[1, v, 1, n_hi]`.
///   - Only `x < v` -> code `1`: `[1, v, 0, n_lo]`.
/// - `max1 == min0 == v` (not constant): `x < v => y = 1` and `x > v => y = 0`, `x == v` mixed.
///   - Both sides present -> code `3`: `[3, v, -1, n_lo + n_hi]`.
///   - Only `x > v` -> code `1`: `[1, v, 0, n_hi]`.
///   - Only `x < v` -> code `1`: `[1, v, 1, n_lo]`.
/// - Constant in `f32` (`min0 == max0 == min1 == max1`), or values exceeding `f32::MAX`, or
///   overlapping open intervals: not separated (left to the collinearity step).
pub(crate) fn screen_column_float32(
    col: &[f64],
    y_bin: &[bool],
    alive: &[bool],
) -> Result<Option<(f64, [f64; 4])>, SessionError> {
    let (mut min0, mut max0, mut min1, mut max1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for (i, &raw) in col.iter().enumerate() {
        if !alive[i] {
            continue;
        }
        let xf = (raw as f32) as f64;
        // Ranges only widen, so once each outcome's range reaches strictly inside the other's no
        // rule can fire, and the remaining rows (finite or not) cannot change the `None` result.
        if !xf.is_finite() || (max0 > min1 && max1 > min0) {
            return Ok(None);
        }
        if y_bin[i] {
            if xf < min1 {
                min1 = xf;
            }
            if xf > max1 {
                max1 = xf;
            }
        } else {
            if xf < min0 {
                min0 = xf;
            }
            if xf > max0 {
                max0 = xf;
            }
        }
    }
    if min0 > max0 || min1 > max1 {
        return Ok(None);
    }
    if max0 < min1 || max1 < min0 {
        return Err(SessionError::runtime(
            2000,
            "outcome predicts data perfectly",
        ));
    }
    let (v, positive_dir) = if max0 == min1 {
        if min0 == max0 && max1 == min1 {
            return Ok(None);
        }
        (max0, true)
    } else if max1 == min0 {
        if min1 == max1 && max0 == min0 {
            return Ok(None);
        }
        (max1, false)
    } else {
        return Ok(None);
    };
    let mut n_lo = 0usize;
    let mut n_hi = 0usize;
    for (i, &raw) in col.iter().enumerate() {
        if !alive[i] {
            continue;
        }
        let xf = (raw as f32) as f64;
        if xf < v {
            n_lo += 1;
        } else if xf > v {
            n_hi += 1;
        }
    }
    let rule = if positive_dir {
        if n_lo > 0 && n_hi > 0 {
            [2.0, v, -1.0, (n_lo + n_hi) as f64]
        } else if n_hi > 0 {
            [1.0, v, 1.0, n_hi as f64]
        } else {
            [1.0, v, 0.0, n_lo as f64]
        }
    } else if n_lo > 0 && n_hi > 0 {
        [3.0, v, -1.0, (n_lo + n_hi) as f64]
    } else if n_hi > 0 {
        [1.0, v, 0.0, n_hi as f64]
    } else {
        [1.0, v, 1.0, n_lo as f64]
    };
    Ok(Some((v, rule)))
}

/// Format a column stripe for `e(rules)` rownames, matching Stata 19.5 by stripping omission
/// markers (`o.` / `co.` / `#o.`) while preserving base markers (`b.` / `bn.`).
fn format_rule_stripe(col: &FittedColumnSpec) -> String {
    let unomitted: Vec<FittedComponent> = col
        .components
        .iter()
        .map(|comp| match comp {
            FittedComponent::Continuous { var, .. } => FittedComponent::Continuous {
                var: var.clone(),
                omitted_tag: false,
            },
            FittedComponent::FactorLevel { var, level, tag } => FittedComponent::FactorLevel {
                var: var.clone(),
                level: *level,
                tag: if *tag == LevelTag::Omitted {
                    LevelTag::Normal
                } else {
                    *tag
                },
            },
            FittedComponent::Constant => FittedComponent::Constant,
        })
        .collect();
    FittedColumnSpec::format_stripe_term(&unomitted, false)
}

/// Materialize column values for omitted columns (`is_base` or `is_omitted` — including factor
/// base levels `1b.g`, partial-base interactions `1b.ga#2o.gb`, continuous-by-base interactions
/// `1b.ga#co.x`, explicit `o.` terms, and collinearity-omitted terms), so perfect-prediction
/// screening matches Stata 19.5 on both full fits and jackknife replicates.
pub(crate) fn build_omitted_screen_cols(
    session: &StataSession,
    sample: &SampleIndexMap,
    expanded: &ExpandedDesignMatrix,
    screen_indices: &[usize],
) -> HashMap<usize, Vec<f64>> {
    let ds = session.dataset();
    screen_indices
        .iter()
        .copied()
        .filter(|&i| {
            let c = &expanded.spec.columns[i];
            c.is_base || c.is_omitted
        })
        .map(|i| {
            let comps = &expanded.spec.columns[i].components;
            let data: Vec<_> = comps
                .iter()
                .map(|comp| match comp {
                    FittedComponent::FactorLevel { var, .. }
                    | FittedComponent::Continuous { var, .. } => {
                        ds.variable(var).map(|v| v.data())
                    }
                    FittedComponent::Constant => None,
                })
                .collect();
            let vals: Vec<f64> = sample
                .kept_rows()
                .iter()
                .map(|&orig_row| {
                    if comps.is_empty() {
                        return 0.0;
                    }
                    let mut prod = 1.0;
                    for (comp, data) in comps.iter().zip(&data) {
                        match comp {
                            FittedComponent::FactorLevel { level, .. } => {
                                let matches_lvl = data
                                    .and_then(|v| v.get_num(orig_row))
                                    .is_some_and(|n| {
                                        matches!(n, StataNum::Finite(f) if (f - (*level as f64)).abs() == 0.0)
                                    });
                                if !matches_lvl {
                                    prod = 0.0;
                                    break;
                                }
                            }
                            FittedComponent::Continuous { .. } => {
                                let val = data
                                    .and_then(|v| v.get_num(orig_row))
                                    .and_then(|n| match n {
                                        StataNum::Finite(f) => Some(f),
                                        _ => None,
                                    });
                                match val {
                                    Some(f) => prod *= f,
                                    None => {
                                        prod = 0.0;
                                        break;
                                    }
                                }
                            }
                            FittedComponent::Constant => {}
                        }
                    }
                    prod
                })
                .collect();
            (i, vals)
        })
        .collect()
}

/// Iteratively screen regressors (including factor base levels, partial-base / continuous-by-base
/// interactions, and explicit `o.` terms) for perfect prediction in `f32` precision (`e(rules)`
/// codes `1`, `2`, `3`), recording rules in detection order and dropping perfectly predicted
/// observations. Constant columns are left to the post-separation collinearity screen (code `4`).
fn screen_perfect_predictors(
    session: &StataSession,
    sample: &SampleIndexMap,
    expanded: &mut ExpandedDesignMatrix,
    cons_idx: Option<usize>,
    y_bin: &[bool],
    alive: &mut [bool],
    rules_rows: &mut Vec<(String, [f64; 4])>,
) -> Result<(), SessionError> {
    let screen_indices: Vec<usize> = (0..expanded.spec.n_cols())
        .filter(|&i| {
            if Some(i) == cons_idx {
                return false;
            }
            let c = &expanded.spec.columns[i];
            !c.is_empty && !c.is_duplicate
        })
        .collect();
    let omitted_screen_cols = build_omitted_screen_cols(session, sample, expanded, &screen_indices);
    let mut dropped_screen_cols: HashSet<usize> = HashSet::new();

    loop {
        let mut changed = false;
        for &idx in &screen_indices {
            if dropped_screen_cols.contains(&idx) {
                continue;
            }
            let col: &[f64] = omitted_screen_cols
                .get(&idx)
                .map_or_else(|| expanded.full_columns[idx].as_slice(), Vec::as_slice);
            if let Some((kept_val, rule)) = screen_column_float32(col, y_bin, alive)? {
                let pre_stripe = format_rule_stripe(&expanded.spec.columns[idx]);
                rules_rows.push((pre_stripe, rule));
                expanded.spec.mark_perfect_pred_omitted(idx, kept_val);
                for (i, is_alive) in alive.iter_mut().enumerate() {
                    if *is_alive && ((col[i] as f32) as f64) != kept_val {
                        *is_alive = false;
                    }
                }
                dropped_screen_cols.insert(idx);
                changed = true;
            }
        }
        if !changed {
            return Ok(());
        }
    }
}

/// Parse a simple single-variable factor stripe `<digits><flags>.<var>` (ignoring interactions).
fn split_simple_factor_stripe(s: &str) -> Option<(&str, &str, &str)> {
    if s.contains('#') {
        return None;
    }
    let (lhs, var) = s.split_once('.')?;
    if var.is_empty() {
        return None;
    }
    let digits_end = lhs
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(lhs.len());
    if digits_end == 0 {
        return None;
    }
    Some((&lhs[..digits_end], &lhs[digits_end..], var))
}

/// Canonicalize `e(rules)` factor rownames to match Stata 19.5's matrix-stripe formatter: when
/// two or more rows refer to levels of the same factor variable and none carries a `b.` / `bn.`
/// marker, Stata tags the first plain `<lvl>.<var>` row with `bn.` (`<lvl>bn.<var>`).
fn canonicalize_rules_rownames(rules_rows: &mut [(String, [f64; 4])]) {
    // Map factor variable name -> (count, has_base_marker, first_plain_row_idx).
    let mut stats: HashMap<String, (usize, bool, Option<usize>)> = HashMap::new();
    for (idx, (name, _)) in rules_rows.iter().enumerate() {
        if let Some((_, flags, var)) = split_simple_factor_stripe(name) {
            let entry = stats.entry(var.to_string()).or_insert((0, false, None));
            entry.0 += 1;
            if flags.contains('b') {
                entry.1 = true;
            } else if flags.is_empty() && entry.2.is_none() {
                entry.2 = Some(idx);
            }
        }
    }
    for (count, has_base, first_plain) in stats.into_values() {
        if count >= 2
            && !has_base
            && let Some(idx) = first_plain
            && let Some((lvl, _, var)) = split_simple_factor_stripe(&rules_rows[idx].0)
        {
            rules_rows[idx].0 = format!("{lvl}bn.{var}");
        }
    }
}

/// Execute `probit depvar [indepvars] [if] [in] [weight] [, noconstant offset() asis vce() iterate(#)]`.
pub fn exec_probit(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    settle(session, |session| {
        crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
            with_ts_columns(session, true, |session| {
                exec_binary_mle(session, rest, BinaryLink::Probit, false)
            })
        })
    })
}

/// Execute `logit depvar [indepvars] [if] [in] [weight] [, noconstant offset() asis vce() iterate(#) or]`.
pub(crate) fn exec_logit_mle(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    settle(session, |session| {
        crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
            with_ts_columns(session, true, |session| {
                exec_binary_mle(session, rest, BinaryLink::Logit, false)
            })
        })
    })
}

/// Execute `logistic depvar [indepvars] [if] [in] [weight] [, coef noconstant offset() asis vce() iterate(#)]`.
pub(crate) fn exec_logistic_mle(
    session: &mut StataSession,
    rest: &str,
) -> Result<(), SessionError> {
    settle(session, |session| {
        crate::estimation::fixreg_bridge::with_interrupt_rollback(session, |session| {
            with_ts_columns(session, true, |session| {
                exec_binary_mle(session, rest, BinaryLink::Logit, true)
            })
        })
    })
}

#[allow(clippy::too_many_lines)]
fn exec_binary_mle(
    session: &mut StataSession,
    rest: &str,
    link: BinaryLink,
    is_logistic: bool,
) -> Result<(), SessionError> {
    let cmd = if is_logistic { "logistic" } else { link.cmd() };
    let (main_raw, opts_raw) = split_options(rest);
    if let Some(done) = replay_table(session, cmd, main_raw, opts_raw) {
        return done;
    }
    let mut raw_vces: Vec<String> = Vec::new();
    let mut saw_robust = false;
    let mut cluster_opt: Option<String> = None;
    let mut empty_cluster_count = 0usize;
    let mut saw_cluster_after_empty = false;
    let mut noconstant = false;
    let mut asis = false;
    let mut offset_raw: Option<String> = None;
    let mut constraints = None;
    let mut max_iter = session
        .set_options()
        .get("maxiter")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(300);
    let mut iterate_specified = false;
    let mut level = crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL;
    let mut display = crate::estimation::result::DisplayOptions::default();
    if is_logistic {
        display.eform = true;
    }

    for opt in split_option_tokens(opts_raw) {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if lower == "vce" {
            let a = arg.ok_or_else(|| SessionError::syntax("vce() requires an argument"))?;
            raw_vces.push(a.trim().to_string());
        } else if abbrev(&lower, "robust", 1) && arg.is_none() {
            if saw_robust {
                return Err(SessionError::syntax(
                    "multiple vce specifications not allowed",
                ));
            }
            saw_robust = true;
        } else if abbrev(&lower, "cluster", 2) {
            let Some(raw_arg) = arg else {
                return Err(SessionError::syntax("cluster() requires one variable"));
            };
            let var = raw_arg.trim().to_string();
            if var.is_empty() {
                // Black-box Stata 19.5: `cluster(cvar) cluster()` is always `r(198)`; without
                // `vce(jackknife)`, `cluster() cluster()` and `cluster() cluster(cvar)` are also
                // `r(198)` (checked after parsing all options).
                if cluster_opt.is_some() {
                    return Err(SessionError::syntax(
                        "multiple vce specifications not allowed",
                    ));
                }
                empty_cluster_count += 1;
                continue;
            }
            if cluster_opt.is_some() {
                return Err(SessionError::syntax(
                    "multiple vce specifications not allowed",
                ));
            }
            if empty_cluster_count > 0 {
                saw_cluster_after_empty = true;
            }
            cluster_opt = Some(var);
        } else if abbrev(&lower, "noconstant", 6) && arg.is_none() {
            noconstant = true;
        } else if abbrev(&lower, "offset", 3) && arg.is_some() {
            let var = arg.unwrap_or("").trim();
            if var.is_empty() || var.split_whitespace().count() != 1 {
                return Err(SessionError::syntax("offset() requires one variable"));
            }
            if offset_raw.is_some() {
                return Err(SessionError::syntax(
                    "multiple offset() specifications not allowed",
                ));
            }
            offset_raw = Some(var.to_string());
        } else if abbrev(&lower, "iterate", 4) {
            let raw = arg.unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| SessionError::syntax(format!("iterate({raw}) invalid")))?;
            if v < 0.0 || v.fract() != 0.0 {
                return Err(SessionError::syntax(format!("iterate({raw}) invalid")));
            }
            max_iter = v as usize;
            iterate_specified = true;
        } else if lower == "asis" && arg.is_none() {
            asis = true;
        } else if is_constraints(&lower, arg, &mut constraints)? {
        } else if crate::estimation::result::is_level_option(&lower) {
            level = crate::estimation::result::parse_level_option(arg)?;
        } else if matches!(lower.as_str(), "nolo" | "nolog" | "lo" | "log") && arg.is_none() {
        } else if arg.is_none()
            && (abbrev(&lower, "difficult", 3)
                || abbrev(&lower, "trace", 2)
                || abbrev(&lower, "gradient", 4)
                || abbrev(&lower, "hessian", 4)
                || abbrev(&lower, "showtolerance", 7)
                || lower == "showstep")
        {
            // The likelihood is concave, so `difficult` changes no step. The others only show steps.
        } else if abbrev(&lower, "technique", 4) && arg.is_some_and(|a| a.trim() == "nr") {
        } else if link == BinaryLink::Logit && lower == "or" && arg.is_none() {
            display.eform = true;
        } else if is_logistic && abbrev(&lower, "coef", 4) && arg.is_none() {
            display.eform = false;
        } else if (lower == "nocoef" || lower == "notable") && arg.is_none() {
            // Black-box Stata 19.5: `nocoef` and `notable` take no abbreviation (`nocoe`,
            // `notab` are `r(198)`); both suppress the coefficient table and its `r()`, except that
            // `logistic` ignores them.
            display.notable = !is_logistic;
        } else if abbrev(&lower, "noheader", 4) && arg.is_none() && !is_logistic {
            display.noheader = true;
        } else if crate::estimation::result::is_table_option(&lower, arg.is_some()) {
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let vce_refs: Vec<&str> = raw_vces.iter().map(String::as_str).collect();
    let leading_empty_vce = raw_vces.first().is_some_and(String::is_empty);
    let logistic_peeled_leading_empty = is_logistic && leading_empty_vce;
    let vce_kind = if is_logistic {
        crate::estimation::ml_common::VceCmdKind::Logistic
    } else {
        crate::estimation::ml_common::VceCmdKind::ProbitOrLogit
    };
    let mut deferred_vce_err: Option<SessionError> = None;
    let peeled = match crate::estimation::ml_common::peel_vce_layers(&vce_refs, vce_kind, cmd) {
        Ok(v) => v,
        Err(ve) => {
            if leading_empty_vce && !ve.clear_e {
                deferred_vce_err = Some(ve.err);
                crate::estimation::ml_common::ParsedLayerVce::Default
            } else {
                if ve.clear_e {
                    session.clear_estimation();
                }
                return Err(ve.err);
            }
        }
    };
    let mut deferred_binary_vce_conflict: Option<Option<String>> = None;
    let mut vce_opt: Option<BinaryVce> = match peeled {
        crate::estimation::ml_common::ParsedLayerVce::Default => None,
        crate::estimation::ml_common::ParsedLayerVce::ExplicitModel => Some(BinaryVce::Oim),
        crate::estimation::ml_common::ParsedLayerVce::Robust => Some(BinaryVce::Robust),
        crate::estimation::ml_common::ParsedLayerVce::Cluster(cv) => Some(BinaryVce::Cluster(cv)),
        crate::estimation::ml_common::ParsedLayerVce::DeferredBinaryVceConflict(cl) => {
            deferred_binary_vce_conflict = Some(cl);
            None
        }
        crate::estimation::ml_common::ParsedLayerVce::Jackknife(jk) => {
            Some(BinaryVce::Jackknife(jk))
        }
        crate::estimation::ml_common::ParsedLayerVce::Hc2
        | crate::estimation::ml_common::ParsedLayerVce::Hc3
        | crate::estimation::ml_common::ParsedLayerVce::ClusterHc(_) => {
            unreachable!("hc2/hc3 not returned for binary MLE")
        }
    };
    let max_empty_vce_with_opt = if is_logistic { 2 } else { 1 };
    if vce_opt.is_none()
        && deferred_binary_vce_conflict.is_none()
        && (saw_robust || cluster_opt.is_some())
        && raw_vces.len() > max_empty_vce_with_opt
    {
        let err = SessionError::syntax("multiple vce specifications not allowed");
        if leading_empty_vce {
            deferred_vce_err.get_or_insert(err);
        } else {
            return Err(err);
        }
    }
    if saw_robust && (vce_opt.is_some() || deferred_binary_vce_conflict.is_some()) {
        let err = SessionError::syntax("multiple vce specifications not allowed");
        if leading_empty_vce {
            deferred_vce_err.get_or_insert(err);
        } else {
            return Err(err);
        }
    }
    if let Some(var) = &cluster_opt {
        if deferred_binary_vce_conflict.is_some() {
            let err = SessionError::syntax("multiple vce specifications not allowed");
            if leading_empty_vce {
                deferred_vce_err.get_or_insert(err);
            } else {
                return Err(err);
            }
        }
        match &mut vce_opt {
            Some(BinaryVce::Jackknife(jk)) => {
                if saw_robust {
                    return Err(SessionError::syntax(
                        "multiple vce specifications not allowed",
                    ));
                }
                jk.standalone_cluster = Some(var.clone());
            }
            Some(_) => {
                let err = SessionError::syntax("multiple vce specifications not allowed");
                if leading_empty_vce {
                    deferred_vce_err.get_or_insert(err);
                } else {
                    return Err(err);
                }
            }
            None => {}
        }
    }
    if let Some(BinaryVce::Jackknife(jk)) = &mut vce_opt {
        // Black-box Stata 19.5: `jackknife` consumes only the first `cluster()` option and
        // forwards the remainder to `probit`/`logit`/`logistic`, which rejects two or more
        // remaining `cluster()` options (`cluster() cluster() cluster(...)` -> `r(198)`, deferred
        // until after outer varlist/sample checks and clearing `e()`).
        if empty_cluster_count >= 3 || (empty_cluster_count >= 2 && saw_cluster_after_empty) {
            jk.deferred_base_err
                .get_or_insert((198, "multiple vce specifications not allowed".to_string()));
        }
    } else if empty_cluster_count > 1 || saw_cluster_after_empty {
        let err = SessionError::syntax("multiple vce specifications not allowed");
        if leading_empty_vce {
            deferred_vce_err.get_or_insert(err);
        } else {
            return Err(err);
        }
    }
    let cluster_from_vce = matches!(vce_opt, Some(BinaryVce::Cluster(_)));
    let mut vce = if let Some(v) = vce_opt {
        Some(v)
    } else if let Some(c) = cluster_opt {
        Some(BinaryVce::Cluster(c))
    } else if saw_robust {
        Some(BinaryVce::Robust)
    } else {
        None
    };

    let (body_no_weight, weight) =
        extract_weight_clause_with_default(main_raw, WeightKind::Frequency)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body_no_weight)?;
    let varlist = varlist_raw.trim();
    if varlist.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let is_jackknife = matches!(vce, Some(BinaryVce::Jackknife(_)));
    // Black-box Stata 19.5 pre-`_vce_parse` `syntax` order:
    // 1. `if`/`in`/`[weight=exp]` parsing/existence/type (`r(111)`/`r(109)`/`r(198)`),
    // 2. Full-varlist left-to-right wildcard/range expansion, TS materialization, existence
    //    (`r(111)`), categorical factor string check (`r(109)`), and operated string `depvar`
    //    check under `vce(jackknife)` (`r(109)`),
    // 3. Non-jackknife `[aw]` rejection (`r(101)`),
    // 4. `offset()` existence (`r(111)`) and non-jackknife numeric type (`r(109)`),
    // 5. Non-jackknife deferred `vce()` conflicts and `[pw]` + `vce(oim)` (`r(198)`),
    // 6. `_fv_check_depvar` (`dep_check`): before `outer_sample` under `vce(jackknife)`, and
    //    after `marksample` (`if 0` / string markout -> `r(2000)`) on direct fits (`o.` clears `e()`).
    crate::estimation::ml_common::validate_syntax_if_in_weight(
        session,
        if_expr.as_deref(),
        in_range.as_ref(),
        weight.as_ref(),
    )?;
    let parsed_vl = crate::estimation::ml_common::parse_and_validate_varlist_ltr(
        session,
        varlist,
        is_jackknife,
    )?;
    let dep_check = crate::estimation::ml_common::extract_depvar_from_term(
        &parsed_vl.dep_term,
        is_jackknife,
        !is_jackknife,
    );
    let parsed_rhs = parsed_vl.rhs;
    let varlist_vars = parsed_vl.all_vars;
    // `logit` and `probit` allowed analytic weights up to version 9.
    let is_aweight = matches!(weight.as_ref().map(|w| w.kind), Some(WeightKind::Analytic));
    if !is_jackknife && is_aweight && (is_logistic || session.version_num() > 9.0) {
        return Err(SessionError::runtime(101, "aweight not allowed"));
    }
    let offset_var = offset_raw.map(|raw| {
        canonical_term(&crate::estimation::factor::resolve_term_abbrevs(
            session.dataset(),
            &raw,
        ))
    });
    if let Some(ov) = &offset_var {
        materialize_ts_columns(session, std::slice::from_ref(ov))?;
        if session.dataset().variable(ov).is_none() {
            return Err(SessionError::runtime(
                111,
                format!("variable {ov} not found"),
            ));
        }
        if !is_jackknife
            && session
                .dataset()
                .variable(ov)
                .is_some_and(|v| !v.storage_type().is_numeric())
        {
            return Err(SessionError::type_mismatch(format!(
                "variable {ov} is string; numeric variable required"
            )));
        }
    }
    if !is_jackknife {
        if let Some(err) = deferred_vce_err {
            return Err(err);
        }
        if deferred_binary_vce_conflict.is_some()
            && matches!(
                weight.as_ref().map(|w| w.kind),
                Some(WeightKind::Probability)
            )
        {
            return Err(SessionError::syntax(
                "multiple vce specifications not allowed",
            ));
        }
        if matches!(
            weight.as_ref().map(|w| w.kind),
            Some(WeightKind::Probability)
        ) {
            match &vce {
                None => vce = Some(BinaryVce::Robust),
                Some(BinaryVce::Oim) => {
                    return Err(SessionError::runtime(
                        198,
                        "pweight not allowed with vce(oim)",
                    ));
                }
                _ => {}
            }
        }
    }
    let mut required_numeric_vars = varlist_vars;
    if let Some(ov) = &offset_var {
        required_numeric_vars.push(ov.clone());
    }
    let varlist_has_string = required_numeric_vars.iter().any(|name| {
        session
            .dataset()
            .variable(name)
            .is_some_and(|v| !v.storage_type().is_numeric())
    });
    let sample_numeric_vars: Vec<String> = if varlist_has_string {
        required_numeric_vars
            .iter()
            .filter(|name| {
                session
                    .dataset()
                    .variable(name)
                    .is_some_and(|v| v.storage_type().is_numeric())
            })
            .cloned()
            .collect()
    } else {
        required_numeric_vars.clone()
    };
    let (mut vce, sample, depvar, depvar_omitted) = if is_jackknife {
        let (depvar, _) = dep_check?;
        let Some(BinaryVce::Jackknife(jk)) = vce else {
            unreachable!("checked is_jackknife");
        };
        let mut chain = jk.into_chain();
        let mut forwarded_sc: Option<Vec<String>> =
            if let Some(raw_sc) = chain[0].standalone_cluster.take() {
                let tokens: Vec<String> = raw_sc.split_whitespace().map(str::to_string).collect();
                Some(crate::estimation::ml_common::expand_jackknife_clusters(
                    session.dataset(),
                    &tokens,
                )?)
            } else {
                None
            };
        let outer_vars = forwarded_sc.clone().unwrap_or_default();
        // Black-box Stata 19.5 under `vce(jackknife)`: build the outer sample (including any
        // expanded outer `cluster(...)` variables, marking out string cluster/varlist/offset
        // variables without `strok` -> `r(2000)` preserving `e()`) BEFORE `[aw]` (`r(101)`), inner
        // `vce(jackknife, cluster(...))` lookup/consistency, `vce(cluster ...)` resolution,
        // deferred base-command option errors (`r(198)`), and `[pw]` + explicit `vce(oim)` (`r(198)`).
        let mut sample = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr: if_expr.clone(),
                in_range: in_range.clone(),
                required_numeric_vars: sample_numeric_vars.clone(),
                required_any_type_vars: outer_vars.clone(),
                weight: weight.clone(),
            },
        )?;
        let outer_has_string = outer_vars.iter().any(|name| {
            session
                .dataset()
                .variable(name)
                .is_some_and(|v| !v.storage_type().is_numeric())
        });
        if sample.n_kept() == 0 || outer_has_string || varlist_has_string {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        if matches!(weight.as_ref().map(|w| w.kind), Some(WeightKind::Analytic)) {
            session.clear_estimation();
            return Err(SessionError::runtime(101, "aweight not allowed"));
        }
        let mut all_any = outer_vars;
        let orig_any_len = all_any.len();
        let leaf_idx = chain.len() - 1;
        for (idx, layer) in chain.iter_mut().enumerate() {
            let is_leaf = idx == leaf_idx;
            let layer_sc = if is_leaf {
                if layer.vce_cluster.is_none() && layer.base_cluster.is_none() {
                    if let Some(sc_vars) = forwarded_sc.take() {
                        if layer.base_vce != crate::estimation::ml_common::JackknifeBaseVce::Default
                        {
                            layer.deferred_base_err.get_or_insert((
                                198,
                                "multiple vce specifications not allowed".to_string(),
                            ));
                            None
                        } else {
                            layer.base_cluster = Some(String::new());
                            layer.base_cluster_from_vce = false;
                            Some(sc_vars)
                        }
                    } else {
                        None
                    }
                } else {
                    forwarded_sc.take()
                }
            } else if layer.vce_cluster.is_some() || layer.base_cluster.is_some() {
                forwarded_sc.clone()
            } else {
                None
            };
            if let Err((e, clear_e)) = crate::estimation::ml_common::finalize_jackknife_clusters(
                session.dataset(),
                layer,
                layer_sc,
                198,
                103,
            ) {
                if clear_e || idx > 0 {
                    session.clear_estimation();
                }
                return Err(e);
            }
            if !is_leaf {
                // Non-leaf layer's base command is the next jackknife layer, not base binary MLE.
                layer.base_cluster = None;
            }
            if let Some((rc, msg)) = layer.deferred_base_err.take() {
                session.clear_estimation();
                return Err(SessionError::runtime(rc, msg));
            }
            if matches!(
                weight.as_ref().map(|w| w.kind),
                Some(WeightKind::Probability)
            ) && layer.base_vce == crate::estimation::ml_common::JackknifeBaseVce::ExplicitModel
            {
                session.clear_estimation();
                return Err(SessionError::runtime(
                    198,
                    "pweight not allowed with vce(oim)",
                ));
            }
            if is_leaf
                && let Some(bc) = &layer.base_cluster
                && !all_any.contains(bc)
            {
                all_any.push(bc.clone());
            }
        }
        if all_any.len() > orig_any_len {
            sample = build_estimation_sample(
                session,
                &SampleRoleSpec {
                    if_expr,
                    in_range,
                    required_numeric_vars: sample_numeric_vars,
                    required_any_type_vars: all_any,
                    weight: weight.clone(),
                },
            )?;
            if sample.n_kept() == 0 {
                session.clear_estimation();
                return Err(SessionError::runtime(2000, "no observations"));
            }
        }
        let jk = crate::estimation::ml_common::JackknifeOpts::from_chain(chain);
        (BinaryVce::Jackknife(jk), sample, depvar, false)
    } else {
        if let Some(Some(raw_cl)) = &deferred_binary_vce_conflict {
            let _ =
                crate::estimation::ml_common::resolve_vce_cluster_var(session.dataset(), raw_cl)?;
        }
        let vce = match vce.unwrap_or(BinaryVce::Oim) {
            BinaryVce::Cluster(cv) => {
                if cluster_from_vce {
                    BinaryVce::Cluster(crate::estimation::ml_common::resolve_vce_cluster_var(
                        session.dataset(),
                        &cv,
                    )?)
                } else {
                    let tokens: Vec<String> = cv.split_whitespace().map(str::to_string).collect();
                    let expanded = crate::estimation::ml_common::expand_jackknife_clusters(
                        session.dataset(),
                        &tokens,
                    )?;
                    if expanded.len() != 1 {
                        return Err(SessionError::runtime(103, "too many variables specified"));
                    }
                    BinaryVce::Cluster(expanded.into_iter().next().expect("checked len == 1"))
                }
            }
            other => other,
        };
        let required_any_type_vars = match &vce {
            BinaryVce::Cluster(cv) => vec![cv.clone()],
            _ => Vec::new(),
        };
        let sample = build_estimation_sample(
            session,
            &SampleRoleSpec {
                if_expr,
                in_range,
                required_numeric_vars: sample_numeric_vars,
                required_any_type_vars,
                weight: weight.clone(),
            },
        )?;
        if sample.n_kept() == 0 || varlist_has_string {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        if sample.n_kept() < 2 && sample.weight_kind() != Some(WeightKind::Importance) {
            return Err(SessionError::runtime(2001, "insufficient observations"));
        }
        let (depvar, depvar_omitted) = dep_check?;
        (vce, sample, depvar, depvar_omitted)
    };
    let n_kept = sample.n_kept();
    if n_kept < 2 && sample.weight_kind() != Some(WeightKind::Importance) {
        if is_jackknife {
            session.clear_estimation();
        }
        return Err(SessionError::runtime(2001, "insufficient observations"));
    }
    let y_raw = extract_numeric_vec(session.dataset(), &depvar, sample.kept_rows())?;
    let y_bin: Vec<bool> = y_raw.iter().map(|&v| v != 0.0).collect();
    if !asis && (y_bin.iter().all(|&v| v) || y_bin.iter().all(|&v| !v)) {
        session.clear_estimation();
        return Err(SessionError::runtime(2000, "outcome does not vary"));
    }
    if depvar_omitted && asis {
        session.clear_estimation();
        return Err(SessionError::runtime(
            101,
            format!("omit operator not allowed on dependent variable `{depvar}`"),
        ));
    }
    if n_kept == 1
        && asis
        && sample.weight_kind() == Some(WeightKind::Importance)
        && sample
            .weights()
            .is_some_and(|ws| (ws[0] - 1.0).abs() == 0.0)
    {
        session.clear_estimation();
        return Err(SessionError::runtime(
            459,
            "insufficient observations for importance weight",
        ));
    }
    let off_kept: Vec<f64> = match &offset_var {
        Some(ov) => extract_numeric_vec(session.dataset(), ov, sample.kept_rows())?,
        None => vec![0.0; n_kept],
    };
    let mut expanded = expand_design_matrix(
        session.dataset(),
        &sample,
        &parsed_rhs,
        &depvar,
        !noconstant,
    )?;
    let cons_idx = (!noconstant).then(|| expanded.spec.n_cols() - 1);
    let mut weights_kept: Vec<f64> = sample
        .weights()
        .map_or_else(|| vec![1.0; n_kept], <[f64]>::to_vec);

    // Black-box Stata 19.5: under `vce(jackknife)`, Stata pre-marks regressors collinear on the
    // full pre-separation `e(sample)` (`0..n_kept`) as `o.` before invoking `probit`/`logit` (so
    // those pre-collinear columns do NOT emit code-4 `e(rules)` rows, while any active column
    // that becomes collinear AFTER separation drops rows still emits a code-4 `e(rules)` row).
    if is_jackknife {
        let all_idx: Vec<usize> = (0..n_kept).collect();
        let _ = screen_collinear_with_threads(
            &mut expanded,
            &all_idx,
            &weights_kept,
            false,
            session.processors(),
        );
    }

    // Perfect-prediction screen (float32 precision, rules 1/2/3, including factor base levels),
    // bypassed by `asis`.
    let mut alive = vec![true; n_kept];
    let mut rules_rows: Vec<(String, [f64; 4])> = Vec::new();
    if !asis {
        screen_perfect_predictors(
            session,
            &sample,
            &mut expanded,
            cons_idx,
            &y_bin,
            &mut alive,
            &mut rules_rows,
        )
        .inspect_err(|_| session.clear_estimation())?;
    }
    let any_sep_dropped = alive.iter().any(|&a| !a);
    let alive_idx: Vec<usize> = (0..n_kept).filter(|&i| alive[i]).collect();
    if alive_idx.len() < 2 && !(asis && sample.weight_kind() == Some(WeightKind::Importance)) {
        if any_sep_dropped || is_jackknife || deferred_binary_vce_conflict.is_some() {
            session.clear_estimation();
        }
        return Err(SessionError::runtime(2000, "no observations"));
    }
    if !asis && (alive_idx.iter().all(|&i| y_bin[i]) || alive_idx.iter().all(|&i| !y_bin[i])) {
        if any_sep_dropped || is_jackknife || deferred_binary_vce_conflict.is_some() {
            session.clear_estimation();
        }
        return Err(SessionError::runtime(2000, "outcome does not vary"));
    }
    if depvar_omitted {
        session.clear_estimation();
        return Err(SessionError::runtime(
            101,
            format!("omit operator not allowed on dependent variable `{depvar}`"),
        ));
    }
    if deferred_binary_vce_conflict.is_some() {
        session.clear_estimation();
        return Err(SessionError::syntax(
            "multiple vce specifications not allowed",
        ));
    }

    if is_aweight {
        let sum: f64 = alive_idx.iter().map(|&i| weights_kept[i]).sum();
        let scale = alive_idx.len() as f64 / sum;
        weights_kept.iter_mut().for_each(|w| *w *= scale);
    }

    // Two-pass weighted Gram-Schmidt collinearity screen (constant first, relative tolerance
    // `COLLINEAR_TOL`) on the rows kept by the separation screen. Every newly collinear active
    // column appends an `e(rules)` code-4 row after the separation rows, in column order.
    let pre_collin: Vec<(usize, String)> = expanded
        .spec
        .active_col_indices()
        .into_iter()
        .filter(|&i| Some(i) != cons_idx)
        .map(|i| (i, expanded.spec.columns[i].stripe.1.clone()))
        .collect();
    let solver_cols = screen_collinear_with_threads(
        &mut expanded,
        &alive_idx,
        &weights_kept,
        false,
        session.processors(),
    );
    for (i, stripe) in pre_collin {
        if expanded.spec.columns[i].is_omitted {
            rules_rows.push((stripe, [4.0, 0.0, 0.0, 0.0]));
        }
    }

    let p = solver_cols.len();
    let n = alive_idx.len();
    let columns: Vec<&[f64]> = solver_cols
        .iter()
        .map(|&c| expanded.full_columns[c].as_slice())
        .collect();
    let threads = likelihood_threads(n, session);
    let x = RowDesign::new(&columns, &alive_idx, threads);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    let mut off = Vec::with_capacity(n);
    for &i in &alive_idx {
        y.push(y_bin[i]);
        w.push(weights_kept[i]);
        off.push(off_kept[i]);
    }
    let data = BinaryData {
        link,
        x: &x,
        y: &y,
        w: &w,
        off: &off,
        p,
        threads,
    };

    // Constant-only model (iteration 0 start values and ll_0). Under `asis` with a constant
    // outcome (`sy == 0` or `sy == sw`), start from `b0 = 0` and omit `e(ll_0)` (`has_ll0 = false`).
    let sw: f64 = w.iter().sum();
    let sy: f64 = w
        .iter()
        .zip(&y)
        .filter(|(_, yi)| **yi)
        .map(|(wi, _)| wi)
        .sum();
    let y_varies = sy > 0.0 && sy < sw;
    let ll_0 = if y_varies {
        let pbar = sy / sw;
        sy * pbar.ln() + (sw - sy) * (1.0 - pbar).ln()
    } else {
        f64::NAN
    };
    let mut b0 = vec![0.0; p];
    let cons_pos = cons_idx.and_then(|c| solver_cols.iter().position(|&s| s == c));
    if let Some(pos) = cons_pos
        && y_varies
    {
        let pbar = sy / sw;
        let mean_off = if offset_var.is_some() {
            w.iter().zip(&off).map(|(wi, oi)| wi * oi).sum::<f64>() / sw
        } else {
            0.0
        };
        b0[pos] = link.null_intercept(pbar) - mean_off;
    }
    let cancel = session.cancel_token().clone();
    let names = expanded.spec.stripes();
    let restricted = Restricted::read(session, cmd, constraints.as_deref(), &names, &solver_cols)?;
    if restricted.is_some() && is_jackknife {
        let form = format!("{cmd}, constraints() with vce(jackknife)");
        return Err(SessionError::not_implemented(form));
    }
    if is_jackknife {
        reject_blocks();
    }
    let mut fit = match &restricted {
        Some(r) => FitOutcome::from(r.maximize(&data, &b0, true, max_iter, &cancel)?),
        None => newton_raphson(&data, b0, max_iter, &MlTolerances::DEFAULT, &cancel)?,
    };
    let ll = fit.derivs.ll;
    let col_norm2 = data.col_norm2();
    let (v_oim, oim_rank): (Bread, usize) = match (&restricted, fit.inverse.take()) {
        (Some(r), _) => (r.inverse(&fit.derivs.neg_h)?.into(), p),
        (None, Some(inverse)) => {
            let (rank, _) = inverse.ranks(p);
            (inverse.into(), rank)
        }
        (None, None) => {
            let (inverse, rank, _) = invert_neg_h(&fit.derivs.neg_h, &col_norm2, p);
            (inverse.into(), rank)
        }
    };
    let n_eff = effective_n(&weights_kept, &alive_idx, sample.weight_kind());
    let mut is_jackknife = is_jackknife;
    let mut deferred_pre_rep_err: Option<SessionError> = None;
    let mut pre_rep_post_logit = logistic_peeled_leading_empty;
    let nonconverged_430 = !fit.converged && !iterate_specified;
    let (v_solver, n_clust, jk_extra) = match &vce {
        BinaryVce::Oim => {
            if nonconverged_430 {
                deferred_pre_rep_err = Some(SessionError::runtime(430, "convergence not achieved"));
            }
            (v_oim.to_vec(), None, None)
        }
        BinaryVce::Robust => {
            if nonconverged_430 {
                deferred_pre_rep_err = Some(SessionError::runtime(430, "convergence not achieved"));
            }
            let scores = data.scores(&fit.b);
            (
                sandwich_rows(&v_oim, p, &scores, &w, sample.weight_kind(), None, n_eff),
                None,
                None,
            )
        }
        BinaryVce::Cluster(cv) => {
            if nonconverged_430 {
                deferred_pre_rep_err = Some(SessionError::runtime(430, "convergence not achieved"));
            }
            let scores = data.scores(&fit.b);
            let (ids, g) = cluster_groups(session, cv, &sample, &alive_idx)?;
            (
                sandwich_rows(
                    &v_oim,
                    p,
                    &scores,
                    &w,
                    sample.weight_kind(),
                    Some((&ids, g)),
                    n_eff,
                ),
                Some(g as f64),
                None,
            )
        }
        BinaryVce::Jackknife(jk) => {
            let chain = jk.clone().into_chain();
            let leaf_jk = chain.last().expect("non-empty jackknife chain");
            let (v_mb_solver, base_vce, base_n_clust) = if let Some(bc) = &leaf_jk.base_cluster {
                let scores = data.scores(&fit.b);
                let (bc_ids, bc_g) = cluster_groups(session, bc, &sample, &alive_idx)?;
                (
                    sandwich_rows(
                        &v_oim,
                        p,
                        &scores,
                        &w,
                        sample.weight_kind(),
                        Some((&bc_ids, bc_g)),
                        n_eff,
                    ),
                    BinaryVce::Cluster(bc.clone()),
                    Some(bc_g as f64),
                )
            } else if leaf_jk.base_vce == crate::estimation::ml_common::JackknifeBaseVce::Robust
                || sample.weight_kind() == Some(WeightKind::Probability)
            {
                let scores = data.scores(&fit.b);
                (
                    sandwich_rows(&v_oim, p, &scores, &w, sample.weight_kind(), None, n_eff),
                    BinaryVce::Robust,
                    None,
                )
            } else {
                (v_oim.to_vec(), BinaryVce::Oim, None)
            };
            if nonconverged_430 {
                vce = base_vce;
                is_jackknife = false;
                display.notable = true;
                display.noheader = true;
                pre_rep_post_logit = logistic_peeled_leading_empty
                    || chain.iter().any(|l| l.base_logistic_peeled_empty);
                deferred_pre_rep_err = Some(SessionError::runtime(430, "convergence not achieved"));
                (v_mb_solver, base_n_clust, None)
            } else {
                let extra_screen_cols: Vec<Vec<f64>> = if !asis {
                    let solver_set: HashSet<usize> = solver_cols.iter().copied().collect();
                    let extra_indices: Vec<usize> = (0..expanded.spec.n_cols())
                        .filter(|&i| {
                            if Some(i) == cons_idx || solver_set.contains(&i) {
                                return false;
                            }
                            let c = &expanded.spec.columns[i];
                            !c.is_empty && !c.is_duplicate && !c.drops_predicted_obs
                        })
                        .collect();
                    let full_extra_map =
                        build_omitted_screen_cols(session, &sample, &expanded, &extra_indices);
                    extra_indices
                        .into_iter()
                        .filter_map(|idx| {
                            let full_col = full_extra_map.get(&idx)?;
                            let alive_col: Vec<f64> =
                                alive_idx.iter().map(|&i| full_col[i]).collect();
                            alive_col.iter().any(|&v| v != 0.0).then_some(alive_col)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let full_omitted: Vec<bool> = (0..p)
                    .map(|j| fit.b[j] == 0.0 && v_oim[j * p + j] == 0.0)
                    .collect();
                let peeled_flags: Vec<bool> =
                    chain.iter().map(|l| l.base_logistic_peeled_empty).collect();
                let mut cur_v = v_mb_solver;
                let mut cur_v_mb: Option<Vec<f64>> = None;
                let mut cur_sum: Option<crate::estimation::ml_common::JackknifeSummary> = None;
                let mut cur_nc = base_n_clust;
                let mut prev_idx: Option<usize> = None;
                for idx in (0..chain.len()).rev() {
                    let layer = &chain[idx];
                    let inner_chain = &chain[idx + 1..];
                    let layer_res = compute_binary_jackknife(
                        session,
                        layer,
                        inner_chain,
                        link,
                        &x,
                        &y,
                        &w,
                        &off,
                        p,
                        &fit.b,
                        &full_omitted,
                        cons_pos,
                        &extra_screen_cols,
                        asis,
                        iterate_specified,
                        max_iter,
                        sample.weight_kind(),
                        &sample,
                        &alive_idx,
                        &cancel,
                    );
                    match layer_res {
                        Ok((sum_new, nc_new)) => {
                            cur_v_mb = Some(cur_v);
                            cur_v = sum_new.v.clone();
                            cur_sum = Some(sum_new);
                            cur_nc = nc_new.or(cur_nc);
                            prev_idx = Some(idx);
                        }
                        Err(crate::estimation::ml_common::JackknifeError::PreRep(e)) => {
                            display.notable = true;
                            display.noheader = true;
                            pre_rep_post_logit = logistic_peeled_leading_empty
                                || peeled_flags[..idx].iter().any(|&f| f);
                            deferred_pre_rep_err = Some(e);
                            break;
                        }
                        Err(crate::estimation::ml_common::JackknifeError::PostRep(e)) => {
                            session.clear_estimation();
                            return Err(e);
                        }
                    }
                }
                if deferred_pre_rep_err.is_some() {
                    if let (Some(pidx), Some(prev_sum), Some(prev_v_mb)) =
                        (prev_idx, cur_sum, cur_v_mb)
                    {
                        vce = BinaryVce::Jackknife(
                            crate::estimation::ml_common::JackknifeOpts::from_chain(
                                chain[pidx..].to_vec(),
                            ),
                        );
                        (cur_v, cur_nc, Some((prev_sum, prev_v_mb)))
                    } else {
                        vce = base_vce;
                        is_jackknife = false;
                        (cur_v, base_n_clust, None)
                    }
                } else {
                    let final_sum = cur_sum.expect("non-empty jackknife chain succeeded");
                    let final_v_mb = cur_v_mb.expect("non-empty jackknife chain has base V");
                    (cur_v, cur_nc, Some((final_sum, final_v_mb)))
                }
            }
        }
    };

    // Embed into the full stripe layout.
    let k_total = expanded.spec.n_cols();
    let mut b_full = vec![0.0; k_total];
    let mut v_full = vec![0.0; k_total * k_total];
    for (a, &ca) in solver_cols.iter().enumerate() {
        b_full[ca] = fit.b[a];
        for (c, &cc) in solver_cols.iter().enumerate() {
            v_full[ca * k_total + cc] = v_solver[a * p + c];
        }
    }
    symmetrize(&mut v_full, k_total);

    let slopes: Vec<usize> = (0..p).filter(|&a| Some(a) != cons_pos).collect();
    let rank = if p == 0 {
        0
    } else if vce == BinaryVce::Oim {
        oim_rank
    } else if is_jackknife {
        sym_invsym_pivoted(&v_solver, p).1
    } else {
        scale_invariant_rank_row_major(&v_solver, p)
    };
    let has_ll0 = !noconstant && offset_var.is_none() && y_varies;
    let use_lr = vce == BinaryVce::Oim && has_ll0;
    let chi2type = if use_lr { "LR" } else { "Wald" };
    let (chi2, f_stat, df_m, p_val) = if let Some((jk_summary, _)) = &jk_extra {
        if slopes.is_empty() {
            (f64::NAN, f64::NAN, 0.0, f64::NAN)
        } else {
            let m = slopes.len();
            let v_ref = &v_solver;
            let v_sub: Vec<f64> = slopes
                .iter()
                .flat_map(|&r| slopes.iter().map(move |&c| v_ref[r * p + c]))
                .collect();
            let sub_rank = sym_invsym_pivoted(&v_sub, m).1;
            if sub_rank < m || jk_summary.df_r <= 0.0 {
                (f64::NAN, f64::NAN, sub_rank as f64, f64::NAN)
            } else {
                let (w_stat, w_rank) = wald(&fit.b, &v_solver, p, &slopes);
                if w_rank < m {
                    (f64::NAN, f64::NAN, w_rank as f64, f64::NAN)
                } else {
                    let f = w_stat / (m as f64);
                    let pv = crate::estimation::ml_common::f_tail(m as f64, jk_summary.df_r, f);
                    (f64::NAN, f, m as f64, pv)
                }
            }
        }
    } else if use_lr {
        let df = if rank < p {
            (rank as isize - isize::from(cons_pos.is_some())) as f64
        } else {
            slopes.len() as f64
        };
        let stat = 2.0 * (ll - ll_0);
        (stat, f64::NAN, df, chi2_tail(df, stat))
    } else if rank < p || slopes.is_empty() {
        let df = rank.saturating_sub(usize::from(cons_pos.is_some())) as f64;
        (f64::NAN, f64::NAN, df, f64::NAN)
    } else {
        let (w_stat, w_rank) = wald(&fit.b, &v_solver, p, &slopes);
        if w_rank < slopes.len() {
            (f64::NAN, f64::NAN, w_rank as f64, f64::NAN)
        } else {
            (
                w_stat,
                f64::NAN,
                w_rank as f64,
                chi2_tail(w_rank as f64, w_stat),
            )
        }
    };

    // Completely determined outcomes: `q * eta > cutoff` (`6.0` for probit, `18.0` for logit).
    // Black-box Stata 19.5: frequency weights count `w[i]` per observation; `[pw]`/`[iw]` count 1.
    let (mut n_cdf, mut n_cds) = (0.0f64, 0.0f64);
    let count_fw = sample.weight_kind() == Some(WeightKind::Frequency);
    let eta_at = data.eta(&fit.b);
    let mut is_close = false;
    for (i, &yi) in y.iter().enumerate().take(n) {
        let eta = eta_at(i);
        is_close |= (eta.abs() - link.det_cutoff()).abs() < 1e-6;
        if link.is_completely_determined(yi, eta) {
            let inc = if count_fw { w[i] } else { 1.0 };
            if yi {
                n_cds += inc;
            } else {
                n_cdf += inc;
            }
        }
    }
    if is_close {
        doubt();
    }

    let mut scalars = BTreeMap::new();
    let mut put = |k: &str, v: f64| {
        scalars.insert(
            k.to_string(),
            if v.is_finite() {
                StataScalar::from_f64(v)
            } else {
                StataScalar::Missing(StataMissing::Dot)
            },
        );
    };
    put("N", n_eff);
    put("rank", rank as f64);
    put("k", k_total as f64);
    put("k_eq", 1.0);
    put("k_dv", 1.0);
    put("k_eq_model", 1.0);
    put("k_autoCns", (k_total - solver_cols.len()) as f64);
    put("noconstant", if noconstant { 1.0 } else { 0.0 });
    put("consonly", if slopes.is_empty() { 1.0 } else { 0.0 });
    put("converged", if fit.converged { 1.0 } else { 0.0 });
    put("ic", fit.iterations as f64);
    put("rc", if nonconverged_430 { 430.0 } else { 0.0 });
    put("ll", ll);
    put("df_m", df_m);
    if let Some((jk_summary, _)) = &jk_extra {
        put("F", f_stat);
        put("df_r", jk_summary.df_r);
        put("N_reps", jk_summary.n_reps as f64);
        put("N_misreps", jk_summary.n_misreps as f64);
    } else {
        put("chi2", chi2);
    }
    put("p", p_val);
    put("N_cdf", n_cdf);
    put("N_cds", n_cds);
    if has_ll0 {
        put("ll_0", ll_0);
        put("r2_p", 1.0 - ll / ll_0);
    }
    if let Some(g) = n_clust {
        put("N_clust", g);
    }

    let crittype = if matches!(vce, BinaryVce::Robust | BinaryVce::Cluster(_))
        || matches!(
            &vce,
            BinaryVce::Jackknife(jk) if {
                let leaf = jk.leaf();
                leaf.base_cluster.is_some()
                    || leaf.base_vce == crate::estimation::ml_common::JackknifeBaseVce::Robust
            }
        )
        || sample.weight_kind() == Some(WeightKind::Probability)
    {
        "log pseudolikelihood"
    } else {
        "log likelihood"
    };
    let post_cmd = if deferred_pre_rep_err.is_some() && pre_rep_post_logit {
        "logit"
    } else {
        cmd
    };
    let mut macros = BTreeMap::new();
    for (k, v) in [
        ("cmd", post_cmd),
        ("predict", link.predict_cmd()),
        ("properties", "b V"),
        ("title", link.title()),
        ("opt", "moptimize"),
        ("ml_method", "d2"),
        ("technique", "nr"),
        ("which", "max"),
        ("crittype", crittype),
        ("estat_cmd", link.estat_cmd()),
    ] {
        macros.insert(k.to_string(), v.to_string());
    }
    if !is_jackknife {
        macros.insert("chi2type".to_string(), chi2type.to_string());
    }
    macros.insert("depvar".to_string(), depvar.clone());
    macros.insert("cmdline".to_string(), format!("{cmd} {}", rest.trim()));
    if let Some(ov) = &offset_var {
        macros.insert("offset".to_string(), ov.clone());
    }
    match &vce {
        BinaryVce::Oim => {
            macros.insert("vce".to_string(), "oim".to_string());
        }
        BinaryVce::Robust => {
            macros.insert("vce".to_string(), "robust".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
        }
        BinaryVce::Cluster(cv) => {
            macros.insert("vce".to_string(), "cluster".to_string());
            macros.insert("vcetype".to_string(), "Robust".to_string());
            macros.insert("clustvar".to_string(), cv.clone());
        }
        BinaryVce::Jackknife(jk) => {
            macros.insert("vce".to_string(), "jackknife".to_string());
            macros.insert(
                "vcetype".to_string(),
                if jk.mse { "Jknife *" } else { "Jackknife" }.to_string(),
            );
            macros.insert("prefix".to_string(), "jackknife".to_string());
            if jk.any_mse() {
                macros.insert("mse".to_string(), "mse".to_string());
            }
            if !jk.cluster.is_empty() {
                macros.insert("clustvar".to_string(), jk.cluster.join(" "));
            }
        }
    }
    if let Some(wt) = &weight {
        macros.insert("wtype".to_string(), wt.kind.stata_name().to_string());
        macros.insert("wexp".to_string(), wt.stata_wexp());
    }

    canonicalize_rules_rownames(&mut rules_rows);
    let c_stripes: Vec<(String, String)> =
        (1..=4).map(|i| (String::new(), format!("c{i}"))).collect();
    let rules = if rules_rows.is_empty() {
        StataMatrix::new(
            1,
            4,
            vec![(String::new(), "r1".to_string())],
            c_stripes,
            vec![MatrixCell::Finite(0.0); 4],
        )
    } else {
        let rows = rules_rows.len();
        StataMatrix::new(
            rows,
            4,
            rules_rows
                .iter()
                .map(|(n, _)| (String::new(), n.clone()))
                .collect(),
            c_stripes,
            rules_rows
                .iter()
                .flat_map(|(_, v)| v.iter().map(|&x| MatrixCell::Finite(x)))
                .collect(),
        )
    };
    let mut extra_matrices = BTreeMap::new();
    extra_matrices.insert("rules".to_string(), rules);
    let stripes = expanded.spec.stripes();
    // `e(gradient)`: 1 x k_total final log-likelihood gradient (0 on omitted/base columns).
    let mut grad_full = vec![0.0; k_total];
    for (a, &ca) in solver_cols.iter().enumerate() {
        grad_full[ca] = fit.derivs.grad[a];
    }
    extra_matrices.insert(
        "gradient".to_string(),
        StataMatrix::new(
            1,
            k_total,
            vec![(String::new(), "r1".to_string())],
            stripes.clone(),
            grad_full.into_iter().map(MatrixCell::Finite).collect(),
        ),
    );
    // `e(ilog)`: 1 x 20 iteration log-likelihood history (last 20 entries, zero-padded).
    let mut ilog_vals = vec![0.0; 20];
    let ilog_slice = if fit.ilog.len() > 20 {
        &fit.ilog[fit.ilog.len() - 20..]
    } else {
        fit.ilog.as_slice()
    };
    for (j, &val) in ilog_slice.iter().enumerate() {
        ilog_vals[j] = if val.is_finite() { val } else { 0.0 };
    }
    if !fit.ilog.is_empty() {
        extra_matrices.insert(
            "ilog".to_string(),
            StataMatrix::new(
                1,
                20,
                vec![(String::new(), "r1".to_string())],
                (1..=20).map(|i| (String::new(), format!("c{i}"))).collect(),
                ilog_vals.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
    }
    // `e(mns)`: 1 x k_total weighted means of active design columns (empty equation stripes).
    let mut mns_full = vec![0.0; k_total];
    if sw > 0.0 {
        for (total, &ca) in x.weighted_col_sums(&w).into_iter().zip(&solver_cols) {
            mns_full[ca] = total / sw;
        }
    }
    extra_matrices.insert(
        "mns".to_string(),
        StataMatrix::new(
            1,
            k_total,
            vec![(String::new(), "r1".to_string())],
            stripes
                .iter()
                .map(|(_, c)| (String::new(), c.clone()))
                .collect(),
            mns_full.into_iter().map(MatrixCell::Finite).collect(),
        ),
    );
    // `e(Cns)`: auto-constraint matrix when any column is omitted/base (`k_autoCns > 0`).
    let solver_set: HashSet<usize> = solver_cols.iter().copied().collect();
    let omitted_cols: Vec<usize> = (0..k_total).filter(|c| !solver_set.contains(c)).collect();
    if !omitted_cols.is_empty() {
        let n_cns = omitted_cols.len();
        let cns_cols = k_total + 1;
        let mut cns_vals = vec![0.0; n_cns * cns_cols];
        for (r, &col_idx) in omitted_cols.iter().enumerate() {
            cns_vals[r * cns_cols + col_idx] = 1.0;
        }
        let mut cns_col_stripes = stripes.clone();
        cns_col_stripes.push(("_Cns".to_string(), "_r".to_string()));
        extra_matrices.insert(
            "Cns".to_string(),
            StataMatrix::new(
                n_cns,
                cns_cols,
                (1..=n_cns)
                    .map(|i| (String::new(), format!("r{i}")))
                    .collect(),
                cns_col_stripes,
                cns_vals.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
    }
    // Black-box Stata 19.5:
    // - A robust / cluster fit posts `e(V_modelbased) = v_oim`.
    // - A jackknife fit posts the base-model `e(V)` as `e(V_modelbased)` (`v_oim` for unweighted,
    //   `[fw]`, `[iw]`, robust sandwich for `[pw]`) plus `e(b_jk)` (pseudovalue mean).
    if let Some((jk_summary, v_mb_solver)) = jk_extra {
        let mut vmb = vec![0.0; k_total * k_total];
        let mut b_jk_full = vec![0.0; k_total];
        for (a, &ca) in solver_cols.iter().enumerate() {
            b_jk_full[ca] = jk_summary.b_jk[a];
            for (c, &cc) in solver_cols.iter().enumerate() {
                vmb[ca * k_total + cc] = v_mb_solver[a * p + c];
            }
        }
        symmetrize(&mut vmb, k_total);
        extra_matrices.insert(
            "V_modelbased".to_string(),
            StataMatrix::new(
                k_total,
                k_total,
                stripes.clone(),
                stripes.clone(),
                vmb.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
        extra_matrices.insert(
            "b_jk".to_string(),
            StataMatrix::new(
                1,
                k_total,
                vec![(String::new(), "y1".to_string())],
                stripes,
                b_jk_full.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
    } else if vce != BinaryVce::Oim {
        let mut vmb = vec![0.0; k_total * k_total];
        for (a, &ca) in solver_cols.iter().enumerate() {
            for (c, &cc) in solver_cols.iter().enumerate() {
                vmb[ca * k_total + cc] = v_oim[a * p + c];
            }
        }
        symmetrize(&mut vmb, k_total);
        extra_matrices.insert(
            "V_modelbased".to_string(),
            StataMatrix::new(
                k_total,
                k_total,
                stripes.clone(),
                stripes,
                vmb.into_iter().map(MatrixCell::Finite).collect(),
            ),
        );
    }

    let dropped: Vec<usize> = (0..n_kept).filter(|&i| !alive[i]).collect();
    let solver_map = sample.project_solver_drops(&dropped)?;
    let mut result = EstimationResult {
        cmd: post_cmd.to_string(),
        depvar,
        title: link.title().to_string(),
        stripes: expanded.spec.stripes(),
        b: b_full,
        v: v_full,
        scalars,
        macros,
        extra_matrices,
        esample: solver_map.esample_mask(),
        design: expanded.spec,
        absorbed_fe: Vec::new(),
        absorbed_constant_shift: 0.0,
        prediction_link: link.prediction_link(),
        use_t_dist: is_jackknife,
        areg_sample_signature: None,
        ml_model: None,
        anova_state: None,
    };
    if let Some(restricted) = restricted {
        restricted.post(session, &mut result, (&fit.b, &v_solver), &slopes);
    }
    let pub_res = result.publish_with_display(session, level, display);
    if let Some(e) = deferred_pre_rep_err {
        return Err(e);
    }
    pub_res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ln_cdf(z: f64) -> f64 {
        ln_cdf_from(z, normal_tail(z))
    }

    /// Textbook per-row form of the likelihood pass: every transcendental evaluated on its own and
    /// every cell of every row visited, over a plain row-major `n x p` design.
    struct ReferenceData<'a> {
        link: BinaryLink,
        x: &'a [f64],
        y: &'a [bool],
        w: &'a [f64],
        off: &'a [f64],
        p: usize,
    }

    impl ReferenceData<'_> {
        fn ln_prob(&self, z: f64) -> f64 {
            if z > self.link.det_cutoff() {
                return 0.0;
            }
            match self.link {
                BinaryLink::Probit if z > 0.0 => {
                    (-0.5 * erfc_f64(z * std::f64::consts::FRAC_1_SQRT_2)).ln_1p()
                }
                BinaryLink::Probit if z > -30.0 => {
                    (0.5 * erfc_f64(-z * std::f64::consts::FRAC_1_SQRT_2)).ln()
                }
                BinaryLink::Probit => {
                    let z2 = z * z;
                    -0.5 * z2 - 0.5 * (2.0 * std::f64::consts::PI).ln() - (-z).ln()
                        + (1.0 - 1.0 / z2 + 3.0 / (z2 * z2)).ln()
                }
                BinaryLink::Logit if z >= 0.0 => -((-z).exp().ln_1p()),
                BinaryLink::Logit => z - z.exp().ln_1p(),
            }
        }

        fn score_and_weight(&self, q: f64, z: f64) -> (f64, f64) {
            if z > self.link.det_cutoff() {
                return (0.0, 0.0);
            }
            match self.link {
                BinaryLink::Probit if z > -30.0 => {
                    let pdf = std_normal_pdf(z);
                    let cdf = if z >= 0.0 {
                        1.0 - 0.5 * erfc_f64(z * std::f64::consts::FRAC_1_SQRT_2)
                    } else {
                        0.5 * erfc_f64(-z * std::f64::consts::FRAC_1_SQRT_2)
                    };
                    let m = if pdf == 0.0 { 0.0 } else { pdf / cdf };
                    (q * m, (m * (m + z)).max(0.0))
                }
                BinaryLink::Probit => {
                    let inv_z2 = 1.0 / (z * z);
                    let denom =
                        1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2 - 15.0 * inv_z2 * inv_z2 * inv_z2;
                    let d = (1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2) / (denom * denom);
                    (q * (-z / denom), d.max(0.0))
                }
                BinaryLink::Logit if z >= 0.0 => {
                    let e = (-z).exp();
                    let (hit, miss) = (1.0 / (1.0 + e), e / (1.0 + e));
                    (q * miss, hit * miss)
                }
                BinaryLink::Logit => {
                    let e = z.exp();
                    let (hit, miss) = (e / (1.0 + e), 1.0 / (1.0 + e));
                    (q * miss, hit * miss)
                }
            }
        }

        fn derivs(&self, b: &[f64]) -> Derivs {
            let p = self.p;
            let mut ll = QuadSum::default();
            let mut grad = vec![QuadSum::default(); p];
            let mut info = vec![QuadSum::default(); p * p];
            for i in 0..self.y.len() {
                let wi = self.w[i];
                if wi == 0.0 {
                    continue;
                }
                let xi = &self.x[i * p..(i + 1) * p];
                let eta = xi.iter().zip(b).map(|(a, c)| a * c).sum::<f64>() + self.off[i];
                let q = if self.y[i] { 1.0 } else { -1.0 };
                ll.add(wi * self.ln_prob(q * eta));
                let (lambda, d) = self.score_and_weight(q, q * eta);
                for a in 0..p {
                    grad[a].add(wi * lambda * xi[a]);
                    let wdx = wi * d * xi[a];
                    if wdx != 0.0 {
                        for c in 0..=a {
                            info[a * p + c].add(wdx * xi[c]);
                        }
                    }
                }
            }
            let neg_h = (0..p * p)
                .map(|k| info[(k / p).max(k % p) * p + (k / p).min(k % p)].value())
                .collect();
            Derivs {
                ll: ll.value(),
                grad: grad.into_iter().map(QuadSum::value).collect(),
                neg_h,
            }
        }
    }

    /// `to_bits()` with every NaN mapped to one pattern (NaN sign/payload is unspecified).
    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter()
            .map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() })
            .collect()
    }

    /// Deterministic values in `[0, 1)`.
    fn uniforms(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// `n x p` columns: `_cons`, one continuous column, then alternating indicator and
    /// indicator-by-continuous columns whose share of nonzero rows is `density`.
    fn design(n: usize, p: usize, density: f64, seed: u64) -> Vec<Vec<f64>> {
        let mut u = uniforms(seed);
        let mut cell = |c: usize| match c {
            0 => 1.0,
            1 => 4.0 * u() - 2.0,
            _ if u() >= density => 0.0,
            _ if c.is_multiple_of(2) => 1.0,
            _ => 3.0 * u() - 1.0,
        };
        (0..p).map(|c| (0..n).map(|_| cell(c)).collect()).collect()
    }

    fn row_design(columns: &[Vec<f64>], threads: usize) -> RowDesign {
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let rows: Vec<usize> = (0..columns[0].len()).collect();
        RowDesign::new(&refs, &rows, threads)
    }

    fn assert_matches_reference(
        link: BinaryLink,
        columns: &[Vec<f64>],
        w: &[f64],
        off: &[f64],
        b: &[f64],
        what: &str,
    ) {
        let (n, p) = (w.len(), columns.len());
        let mut u = uniforms(99);
        let y: Vec<bool> = (0..n).map(|_| u() < 0.45).collect();
        let x: Vec<f64> = (0..n * p).map(|k| columns[k % p][k / p]).collect();
        let reference_data = ReferenceData {
            link,
            x: &x,
            y: &y,
            w,
            off,
            p,
        };
        let reference = reference_data.derivs(b);
        let [design, threaded] = [1, 3].map(|threads| row_design(columns, threads));
        let on = |x, threads| BinaryData {
            link,
            x,
            y: &y,
            w,
            off,
            p,
            threads,
        };
        let data = on(&design, 1);
        for data in [on(&design, 1), on(&threaded, 3), on(&threaded, 64)] {
            let what = format!("{what} threads={}", data.threads);
            let mut pass = LikelihoodPass::default();
            // A stale pass from other coefficients must not leak into the next one.
            data.evaluate(&vec![0.25; p], &mut pass);
            let ll = data.evaluate(b, &mut pass);
            let got = data.derivs(&mut pass);
            assert_eq!(bits(&[ll, got.ll]), bits(&[reference.ll; 2]), "{what} ll");
            assert_eq!(bits(&got.grad), bits(&reference.grad), "{what} grad");
            assert_eq!(bits(&got.neg_h), bits(&reference.neg_h), "{what} neg_h");

            let scores = data.scores(b);
            for i in (0..n).step_by(n / 100) {
                // `+ 0.0`: where the score is negative, a zero of `x` may give either zero.
                let row: Vec<f64> = scores.row(i).iter().map(|s| s + 0.0).collect();
                let eta = x[i * p..(i + 1) * p].iter().zip(b).map(|(a, c)| a * c);
                let eta = eta.sum::<f64>() + off[i];
                let q = if y[i] { 1.0 } else { -1.0 };
                let (lambda, _) = reference_data.score_and_weight(q, q * eta);
                let expected = x[i * p..(i + 1) * p].iter().map(|x| lambda * x + 0.0);
                let expected: Vec<f64> = expected.collect();
                assert_eq!(bits(&row), bits(&expected), "{what} score of row {i}");
            }
        }

        let norm2: Vec<f64> = columns
            .iter()
            .map(|c| {
                let kept = c.iter().zip(w).filter(|(_, wi)| **wi != 0.0);
                kept.fold(0.0, |s, (v, wi)| s + wi * v * v)
            })
            .collect();
        assert_eq!(bits(&data.col_norm2()), bits(&norm2), "{what} norm2");
        let sums: Vec<f64> = columns
            .iter()
            .map(|c| c.iter().zip(w).fold(0.0, |s, (v, wi)| s + wi * v))
            .collect();
        assert_eq!(bits(&design.weighted_col_sums(w)), bits(&sums), "{what}");
        let unpacked = design.to_columns().concat();
        assert_eq!(bits(&unpacked), bits(&columns.concat()), "{what} columns");
    }

    #[test]
    fn blocks_of_rows_have_the_bits_of_single_rows() {
        let borders = [
            0.0, 0.66, -0.67, 1.5, 5.65, 6.0, 6.01, 18.0, 18.01, -5.66, -29.99, -30.0, -41.0,
            -800.0,
        ];
        let many = (0..3 * ROW_BLOCK + 7).map(|i| (i as f64 * 0.37).sin() * 21.0);
        let z: Vec<f64> = borders.into_iter().chain([f64::NAN]).chain(many).collect();
        let y: Vec<bool> = (0..z.len()).map(|i| i % 3 == 0).collect();
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        for link in [BinaryLink::Logit, BinaryLink::Probit] {
            let (mut tail, mut ln_prob) = (vec![9.0; z.len()], vec![9.0; z.len()]);
            link.tails_and_ln_probs(&z, &mut tail, &mut ln_prob);
            let (mut score, mut weight) = (z.clone(), tail.clone());
            link.scores_and_weights(&y, &mut score, &mut weight);
            for (i, &zi) in z.iter().enumerate() {
                let one = link.tail(zi);
                assert!(same(tail[i], one), "tail at {zi}");
                assert!(same(ln_prob[i], link.ln_prob_from(zi, one)), "ln P at {zi}");
                let (s, w) = link.score_and_weight_from(y[i], zi, one);
                assert!(same(score[i], s) && same(weight[i], w), "score at {zi}");
            }
        }
    }

    #[test]
    fn likelihood_pass_is_bit_identical_to_the_textbook_loop() {
        // Three blocks of rows; three tasks.
        let (few, many) = (2_500, 2 * TASK_ROWS + 900);
        for (n, p, density, sparse) in [
            (few, 1, 1.0, false),
            (few, 3, 1.0, false),
            (few, 4, 1.0, false),
            (few, 5, 0.9, false),
            (few, 13, 0.9, false),
            (few, 6, 0.05, true),
            (few, 13, 0.1, true),
            (few, 41, 0.04, true),
            (many, 3, 1.0, false),
            (many, 9, 0.1, true),
        ] {
            let columns = design(n, p, density, 7 + p as u64);
            let is_sparse = matches!(row_design(&columns, 1).rows, RowStorage::Sparse(_));
            assert_eq!(is_sparse, sparse, "p={p} density={density}");
            let mut u = uniforms(5);
            let unit = vec![1.0; n];
            let zero = vec![0.0; n];
            let weights: Vec<f64> = (0..n)
                .map(|i| if i % 11 == 3 { 0.0 } else { u() * 3.0 })
                .collect();
            let offsets: Vec<f64> = (0..n).map(|_| u() - 0.5).collect();
            // The scales reach completely determined rows and both asymptotic tails.
            for scale in [0.0, 0.3, 4.0, 60.0] {
                let b: Vec<f64> = (0..p).map(|_| scale * (u() - 0.5)).collect();
                for link in [BinaryLink::Logit, BinaryLink::Probit] {
                    let what = format!("{link:?} n={n} p={p} density={density} scale={scale}");
                    assert_matches_reference(link, &columns, &unit, &zero, &b, &what);
                    assert_matches_reference(link, &columns, &weights, &offsets, &b, &what);
                }
            }
        }
    }

    #[test]
    fn likelihood_pass_matches_the_textbook_loop_on_extreme_inputs() {
        let n = 300;
        let (unit, zero) = (vec![1.0; n], vec![0.0; n]);
        for link in [BinaryLink::Logit, BinaryLink::Probit] {
            for density in [0.05, 0.95] {
                let mut columns = design(n, 9, density, 3);
                // Non-finite coefficients and scores must reach absent entries too (column 1 is
                // nonzero in every row, columns 4 and 5 are mostly absent in the sparse design).
                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e308] {
                    for at in [1, 4, 5] {
                        let mut b = vec![0.1; 9];
                        b[at] = bad;
                        assert_matches_reference(link, &columns, &unit, &zero, &b, "bad b");
                    }
                }
                // `w d x_a` and `(w d x_a) x_c` overflow although every input is finite.
                for i in (0..n).step_by(7) {
                    columns[4][i] = 1e200;
                    columns[5][i] = -0.0;
                }
                let mut b = vec![0.1; 9];
                b[4] = 0.0;
                assert_matches_reference(link, &columns, &unit, &zero, &b, "x overflow");
                let huge = vec![1e150; n];
                assert_matches_reference(link, &columns, &huge, &zero, &b, "w overflow");
            }
        }
    }

    #[test]
    fn separation_screen_early_exit_agrees_with_the_full_scan() {
        let y = [false, true, false, true, false, true];
        let alive = [true; 6];
        let screen = |col: &[f64], alive: &[bool]| screen_column_float32(col, &y, alive);
        let touching = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let rule = Some((0.0, [1.0, 0.0, 1.0, 2.0]));
        assert_eq!(screen(&touching, &alive).unwrap(), rule);
        // Overlap established by the last row only, and a non-finite value after the overlap.
        let last = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        assert_eq!(screen(&last, &alive).unwrap(), None);
        let non_finite = [0.0, 0.0, 1.0, 1.0, 0.0, f64::INFINITY];
        assert_eq!(screen(&non_finite, &alive).unwrap(), None);
        // A dropped row does not count towards the overlap.
        let col = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        assert_eq!(screen(&col, &alive).unwrap(), None);
        let dropped = [true, true, false, true, true, true];
        assert_eq!(screen(&col, &dropped).unwrap(), rule);
        let separated = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        assert_eq!(screen(&separated, &alive).unwrap_err().rc(), 2000);
    }

    #[test]
    fn mills_ratio_is_continuous_across_tail_switch() {
        let a = mills(-29.999);
        let b = mills(-30.001);
        assert!((a - b).abs() / a < 1e-3);
        assert!((ln_cdf(-29.999) - ln_cdf(-30.001)).abs() < 0.1);
    }

    #[test]
    fn float32_separation_screen_handles_shifted_and_quasi_complete() {
        // Shifted 1e8 + u (u in [0, 1]) is constant in float32 -> NOT separated (left to code 4).
        let col: Vec<f64> = (0..20).map(|i| 1e8 + (i as f64) / 20.0).collect();
        let y: Vec<bool> = (0..20).map(|i| i >= 10).collect();
        let alive = vec![true; 20];
        assert_eq!(screen_column_float32(&col, &y, &alive).unwrap(), None);

        // Quasi-complete continuous separation: x < 15 => 0, x > 15 => 1, x == 15 mixed -> code 2.
        let qcol = [10.0, 12.0, 15.0, 15.0, 18.0, 20.0];
        let qy = [false, false, false, true, true, true];
        let qalive = [true; 6];
        assert_eq!(
            screen_column_float32(&qcol, &qy, &qalive).unwrap(),
            Some((15.0, [2.0, 15.0, -1.0, 4.0]))
        );
        // Reversed direction -> code 3.
        let qy_rev = [true, true, false, true, false, false];
        assert_eq!(
            screen_column_float32(&qcol, &qy_rev, &qalive).unwrap(),
            Some((15.0, [3.0, 15.0, -1.0, 4.0]))
        );
    }

    #[test]
    fn erfc_and_ln_cdf_tail_precision() {
        assert!((erfc_f64(0.0) - 1.0).abs() < 1e-15);
        assert!((erfc_f64(1.0) - 0.157_299_207_050_285_13).abs() < 1e-15);
        assert!((erfc_f64(4.5) - 1.966_160_441_542_893_5e-10).abs() < 1e-24);
        assert!((erfc_f64(-1.0) - (2.0 - 0.157_299_207_050_285_13)).abs() < 1e-15);
        let lp6 = ln_cdf(6.0);
        // ln(1 - normal(-6)) = ln(1 - 9.86587645037698e-10)
        assert!((lp6 - (-9.865_876_455_243_75e-10)).abs() < 1e-21);
    }

    #[test]
    fn rules_rownames_canonicalize_bn_marker() {
        let mut r1 = vec![
            ("5.g".to_string(), [1.0, 0.0, 1.0, 5.0]),
            ("xd_3e6".to_string(), [2.0, 0.0, -1.0, 10.0]),
            ("2.g".to_string(), [4.0, 0.0, 0.0, 0.0]),
            ("4.g".to_string(), [4.0, 0.0, 0.0, 0.0]),
        ];
        canonicalize_rules_rownames(&mut r1);
        let names1: Vec<&str> = r1.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(names1, vec!["5bn.g", "xd_3e6", "2.g", "4.g"]);

        // Presence of a base level `1b.g` suppresses `bn.` on remaining levels.
        let mut r2 = vec![
            ("1b.g".to_string(), [1.0, 0.0, 1.0, 5.0]),
            ("5.g".to_string(), [1.0, 0.0, 1.0, 5.0]),
        ];
        canonicalize_rules_rownames(&mut r2);
        let names2: Vec<&str> = r2.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(names2, vec!["1b.g", "5.g"]);

        // Single level of a factor does not get `bn.`.
        let mut r3 = vec![
            ("5.g".to_string(), [1.0, 0.0, 1.0, 5.0]),
            ("xd_1e8".to_string(), [4.0, 0.0, 0.0, 0.0]),
        ];
        canonicalize_rules_rownames(&mut r3);
        let names3: Vec<&str> = r3.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(names3, vec!["5.g", "xd_1e8"]);
    }
}
