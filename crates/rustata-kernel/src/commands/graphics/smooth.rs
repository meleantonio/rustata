//! Smoothers and density estimators behind `lowess`, `lpoly`, `kdensity`, and the twoway
//! `lowess` / `lpoly` / `lpolyci` / `kdensity` / `qfit` / `qfitci` plot types.
//!
//! Every rule below was established by black-box differential runs of Stata 19.5
//! (`crates/rustata-stata-test/tests/graphics_parity/graphics_w2_parity.rs`):
//!
//! - **lowess** (running-line smoother): `bwidth()` outside `(0, 1)` (including `0`, `1`,
//!   negative, or missing) defaults to `0.8`. The sample is sorted on `x`; with
//!   `k = floor((N * bwidth - 0.5) / 2)`, fewer than 3 observations, constant `x`, or `k == 0`
//!   without `mean` leave every smooth missing (skipping `adjust` and `logit`). Otherwise the
//!   window of observation `i` is `i-k ..= i+k`, truncated at both ends;
//!   `delta = 1.0001 * max(x[hi] - x[i], x[i] - x[lo])` and the tricube weights are
//!   `(1 - (|x_j - x_i| / delta)^3)^3` (all 1 under `noweight`). The smooth is the weighted
//!   least-squares line through the window evaluated at `x_i` (missing when all `x` in the
//!   window are tied; the weighted mean under `mean`). `adjust` rescales finite smooths by
//!   `mean(y) / mean(smooth)` (turning all missing when `mean(smooth) == 0`); `logit` replaces
//!   in-sample values `< 1e-4` with `1/N` and values `> 1 - 1e-4` (or missing) with `1 - 1/N`
//!   before `ln(s / (1 - s))`.
//! - **lpoly** (local polynomial of degree `p`): the estimate at `x0` is the intercept of the
//!   kernel-weighted least-squares fit on unscaled `(x - x0)^j`, `j = 0..=p`, solved with
//!   Stata's `invsym()` forcing column `0` (intercept) first and then pivoting dynamically by
//!   largest current diagonal (`rel_tol = 1e-9`, `abs_tol = 1e-19`). The default (rule-of-thumb)
//!   bandwidth uses odd degree `q = p` (or `p + 1` for even `p`) and an unscaled global
//!   polynomial pilot of degree `q + 3` solved via Stata's default `invsym(X'X)` (no forced
//!   order): with residual sum of squares `RSS`, `(q+1)`-th derivative `m`, and `[a, b]` the
//!   sample range trimmed by 5% at each end,
//!   `h^(2q+3) = C^(2q+3) * (RSS / N) * (b - a) / (N * integral_a^b m(x)^2 dx)`, where `C` is
//!   a kernel- and degree-specific constant ([`ROT_CONSTANTS`], measured to 12 digits). The
//!   pointwise standard error (`se()`, `lpolyci`) uses `invsym()` on both the main and degree
//!   `p + 2` pilot systems for `sigma2(x0) * [(X'WX)^-1 X'W^2X (X'WX)^-1]_00` with
//!   `sigma2(x0) = sum w* e^2 / (tr W* - tr[(X*'W*X*)^-1 X*'W*^2X*])` at `pwidth()` (default
//!   1.5 times the rule-of-thumb bandwidth, missing when ROT cannot be formed).
//! - **kdensity**: `f(x) = sum w_i K((x - x_i) / h) / ((sum w_i) h)` with default bandwidth
//!   `0.9 m / N_eff^(1/5)`, `m = min(sd, IQR / 1.349)` for every kernel (weighted SD/IQR under
//!   `[aw]`/`[fw]`).

use crate::commands::data_glue::{detail_percentile, weighted_percentile};
use crate::dataset::sort_numbers;
use crate::session::column_summary::compensated_sum;
use statrs::distribution::{ContinuousCDF, Normal};

mod lanes;

/// Kernel functions shared by `kdensity` and `lpoly` (Stata's definitions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kernel {
    Epanechnikov,
    Gaussian,
    Biweight,
    Epan2,
    Cosine,
    Parzen,
    Rectangle,
    Triangle,
}

/// Rule-of-thumb constants `C` of `lpoly`'s default bandwidth by odd pilot degree
/// (`1, 3, 5, 7, 9`) and kernel (in [`Kernel::index`] order), measured from Stata 19.5.
const ROT_CONSTANTS: [[f64; 8]; 5] = [
    [
        0.768_811_945_198,
        0.776_393_239_823,
        2.036_168_422_183,
        1.719_309_262_126,
        4.261_325_461_636,
        2.679_241_025_642,
        1.368_148_490_491,
        1.888_765_298_670,
    ],
    [
        1.451_098_365_438,
        1.160_536_496_366,
        3.633_357_215_001,
        3.245_668_826_172,
        7.465_910_256_468,
        4.354_113_262_701,
        2.849_598_716_698,
        3.420_486_711_723,
    ],
    [
        2.119_707_526_570,
        1.450_801_513_318,
        5.158_207_981_451,
        4.742_308_006_139,
        10.516_178_558_278,
        5.908_520_000_493,
        4.338_920_614_564,
        4.917_653_569_722,
    ],
    [
        2.784_928_997_608,
        1.714_766_057_292,
        6.659_696_773_542,
        6.232_578_887_294,
        13.525_654_077_979,
        7.422_676_088_716,
        5.832_847_955_137,
        6.407_784_356_105,
    ],
    [
        3.449_496_897_887,
        1.983_868_577_460,
        8.151_302_698_361,
        7.722_948_664_210,
        16.533_245_925_497,
        8.920_663_725_821,
        7.331_365_543_073,
        7.897_851_158_520,
    ],
];

/// Highest `lpoly` degree with a measured rule-of-thumb constant.
pub(super) const LPOLY_MAX_DEGREE: usize = 9;

impl Kernel {
    /// `kernel()` word (`epanechnikov` and its abbreviations, `epan2`, `biweight`, ...).
    pub(super) fn parse(word: &str) -> Option<Self> {
        let w = word.trim().to_ascii_lowercase();
        Some(match w.as_str() {
            "epan2" => Self::Epan2,
            s if s.len() >= 2 && "epanechnikov".starts_with(s) => Self::Epanechnikov,
            s if s.len() >= 2 && "biweight".starts_with(s) => Self::Biweight,
            s if s.len() >= 3 && "cosine".starts_with(s) => Self::Cosine,
            s if s.len() >= 3 && "gaussian".starts_with(s) => Self::Gaussian,
            s if s.len() >= 3 && "parzen".starts_with(s) => Self::Parzen,
            s if s.len() >= 3 && "rectangle".starts_with(s) => Self::Rectangle,
            s if s.len() >= 3 && "triangle".starts_with(s) => Self::Triangle,
            _ => return None,
        })
    }

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Epanechnikov => "epanechnikov",
            Self::Gaussian => "gaussian",
            Self::Biweight => "biweight",
            Self::Epan2 => "epan2",
            Self::Cosine => "cosine",
            Self::Parzen => "parzen",
            Self::Rectangle => "rectangle",
            Self::Triangle => "triangle",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Epanechnikov => 0,
            Self::Gaussian => 1,
            Self::Biweight => 2,
            Self::Epan2 => 3,
            Self::Cosine => 4,
            Self::Parzen => 5,
            Self::Rectangle => 6,
            Self::Triangle => 7,
        }
    }

    /// Compact support radius `r` where `K(z) == 0` for `|z| > r`, or `None` for Gaussian.
    pub(super) fn support_radius(self) -> Option<f64> {
        match self {
            Self::Epanechnikov => Some(5.0f64.sqrt()),
            Self::Gaussian => None,
            Self::Cosine => Some(0.5),
            Self::Biweight | Self::Epan2 | Self::Parzen | Self::Rectangle | Self::Triangle => {
                Some(1.0)
            }
        }
    }

    /// `K(z)`.
    #[inline(always)]
    pub(super) fn eval(self, z: f64) -> f64 {
        let a = z.abs();
        match self {
            Self::Epanechnikov => {
                let s5 = 5f64.sqrt();
                if a < s5 {
                    0.75 * (1.0 - 0.2 * z * z) / s5
                } else {
                    0.0
                }
            }
            Self::Gaussian => (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt(),
            Self::Biweight => {
                if a < 1.0 {
                    let t = 1.0 - z * z;
                    15.0 / 16.0 * t * t
                } else {
                    0.0
                }
            }
            Self::Epan2 => {
                if a < 1.0 {
                    0.75 * (1.0 - z * z)
                } else {
                    0.0
                }
            }
            Self::Cosine => {
                if a < 0.5 {
                    1.0 + (2.0 * std::f64::consts::PI * z).cos()
                } else {
                    0.0
                }
            }
            Self::Parzen => {
                if a <= 0.5 {
                    4.0 / 3.0 - 8.0 * z * z + 8.0 * a * a * a
                } else if a <= 1.0 {
                    let t = 1.0 - a;
                    8.0 * t * t * t / 3.0
                } else {
                    0.0
                }
            }
            Self::Rectangle => {
                // Black-box Stata 19.5 (both `kdensity` and `lpoly`): `|z| < 1` with a 5e-9
                // boundary guard (`1 - 4.99e-9` -> 0, `1 - 5.0e-9` -> 0.5) so floating-point
                // grid endpoints `min(x) - h` / `max(x) + h` never spuriously enter the kernel.
                if a <= 1.0 - 5e-9 { 0.5 } else { 0.0 }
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

// =============================================================================================
// Dense least squares (Householder QR)
// =============================================================================================

/// `v'c` for each of the `columns` (as long as `v`), added up from the first row to the last. Four
/// at a time: an addition waits only for the one before it in the same sum.
fn products(v: &[f64], columns: &[&[f64]]) -> Vec<f64> {
    let mut all = Vec::with_capacity(columns.len());
    for four in columns.chunks(4) {
        let column = |i: usize| &four.get(i).copied().unwrap_or(v)[..v.len()];
        let (a, b, c, d) = (column(0), column(1), column(2), column(3));
        let mut sums = [-0.0; 4];
        for (i, x) in v.iter().enumerate() {
            sums[0] += x * a[i];
            sums[1] += x * b[i];
            sums[2] += x * c[i];
            sums[3] += x * d[i];
        }
        all.extend_from_slice(&sums[..four.len()]);
    }
    all
}

/// A least-squares fit of `y` on the columns of a design (Householder QR).
#[derive(Debug, Clone)]
pub(super) struct LeastSquares {
    pub(super) beta: Vec<f64>,
    pub(super) rss: f64,
    /// Upper-triangular `R` (row-major `k x k`).
    r: Vec<f64>,
    k: usize,
}

impl LeastSquares {
    /// The fit of `y` on the columns `x`, each as long as `y`. `None` when they are rank deficient
    /// or there are fewer rows than columns.
    fn fit(mut x: Vec<Vec<f64>>, mut y: Vec<f64>) -> Option<Self> {
        let k = x.len();
        if k == 0 || y.len() < k {
            return None;
        }
        let norm_of = |column: &[f64]| products(column, &[column])[0].sqrt();
        let scale = x.iter().map(|c| norm_of(c)).fold(0.0, f64::max);
        let mut v = Vec::with_capacity(y.len());
        for j in 0..k {
            let norm = norm_of(&x[j][j..]);
            if norm.is_nan() || norm <= 1e-12 * scale.max(f64::MIN_POSITIVE) {
                return None;
            }
            let alpha = if x[j][j] > 0.0 { -norm } else { norm };
            v.clear();
            v.extend_from_slice(&x[j][j..]);
            v[0] -= alpha;
            let mut rest: Vec<&mut [f64]> = (x.iter_mut().skip(j).chain([&mut y]))
                .map(|column| &mut column[j..])
                .collect();
            let mut with: Vec<&[f64]> = vec![&v];
            with.extend(rest.iter().map(|column| &**column));
            let dots = products(&v, &with);
            if dots[0] > 0.0 {
                for (column, dot) in rest.iter_mut().zip(&dots[1..]) {
                    let f = 2.0 * dot / dots[0];
                    for (c, vi) in column.iter_mut().zip(&v) {
                        *c -= f * vi;
                    }
                }
            }
        }
        let mut r = vec![0.0; k * k];
        for i in 0..k {
            for j in i..k {
                r[i * k + j] = x[j][i];
            }
        }
        let mut beta = vec![0.0; k];
        for i in (0..k).rev() {
            let mut s = y[i];
            for j in i + 1..k {
                s -= r[i * k + j] * beta[j];
            }
            beta[i] = s / r[i * k + i];
        }
        let rss = y[k..].iter().map(|v| v * v).sum();
        Some(Self { beta, rss, r, k })
    }

    /// `z' (X'X)^-1 z` (`|| R^-T z ||^2`).
    pub(super) fn quad_form(&self, z: &[f64]) -> f64 {
        let k = self.k;
        let mut v = vec![0.0; k];
        for i in 0..k {
            let s = z[i] - (0..i).map(|j| self.r[j * k + i] * v[j]).sum::<f64>();
            v[i] = s / self.r[i * k + i];
        }
        v.iter().map(|t| t * t).sum()
    }
}

/// Stata's `invsym()` relative pivot tolerance (black-box Stata 19.5).
const INVSYM_REL_TOL: f64 = 1e-9;
/// Stata's `invsym()` absolute pivot floor (black-box Stata 19.5).
const INVSYM_ABS_TOL: f64 = 1e-19;

/// Generalized inverse of the symmetric `k x k` matrix `m` (row-major) following Mata/Stata
/// `invsym(A [, order])`: sweeps every 0-based column in `order` first, then dynamically picks
/// the unswept column with the strictly largest current diagonal (ties to the lowest index).
/// A column whose current pivot is below `1e-19` or not above `1e-9` times its original
/// diagonal is dropped and its row and column of the result are zero.
fn invsym_stata(m: &[f64], k: usize, order: &[usize]) -> Vec<f64> {
    let mut a = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let v = m[i * k + j];
            a[i * k + j] = v;
            a[j * k + i] = v;
        }
    }
    let orig: Vec<f64> = (0..k).map(|p| a[p * k + p]).collect();
    let mut swept = vec![false; k];
    let mut dropped = vec![false; k];
    let mut forced: Vec<usize> = order.iter().copied().rev().collect();
    loop {
        let candidate = loop {
            if let Some(p) = forced.pop() {
                if p < k && !swept[p] && !dropped[p] {
                    break Some(p);
                }
                continue;
            }
            let mut best: Option<usize> = None;
            for p in 0..k {
                if swept[p] || dropped[p] {
                    continue;
                }
                if best.is_none_or(|b| a[p * k + p] > a[b * k + b]) {
                    best = Some(p);
                }
            }
            break best;
        };
        let Some(p) = candidate else { break };
        let d = a[p * k + p];
        if !(d.is_finite() && d >= INVSYM_ABS_TOL && d > INVSYM_REL_TOL * orig[p]) {
            dropped[p] = true;
            continue;
        }
        let col: Vec<f64> = (0..k).map(|i| a[i * k + p]).collect();
        for i in 0..k {
            if i == p {
                continue;
            }
            for j in 0..=i {
                if j == p {
                    continue;
                }
                let v = a[i * k + j] - col[i] * (col[j] / d);
                a[i * k + j] = v;
                a[j * k + i] = v;
            }
        }
        for i in 0..k {
            if i == p {
                continue;
            }
            let v = col[i] / d;
            a[i * k + p] = v;
            a[p * k + i] = v;
        }
        a[p * k + p] = -1.0 / d;
        swept[p] = true;
    }
    let mut out = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            if swept[i] && swept[j] {
                let (r, c) = if i >= j { (i, j) } else { (j, i) };
                out[i * k + j] = -a[r * k + c];
            }
        }
    }
    out
}

/// Cluster-robust HC2 / HC3 variant (`vce(hc2 clustvar)` / `vce(hc3 clustvar)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ClusterHc {
    Hc2,
    Hc3,
}

/// Cholesky factor `L` (`L L' = A`, lower-triangular, row-major `k x k`) of a symmetric
/// positive-definite small matrix; `None` if not positive definite.
fn cholesky_lower(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[i * k + j];
            for p in 0..j {
                s -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                if !(s > 0.0 && s.is_finite()) {
                    return None;
                }
                l[i * k + j] = s.sqrt();
            } else {
                l[i * k + j] = s / l[j * k + j];
            }
        }
    }
    Some(l)
}

/// Symmetric Jacobi eigendecomposition of a small `k x k` matrix `a` (row-major): returns
/// `(eigenvalues, eigenvectors_row_major)` with `A = U diag(vals) U'`.
fn sym_eigen_jacobi(a: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut u = vec![0.0f64; k * k];
    for i in 0..k {
        u[i * k + i] = 1.0;
    }
    if k <= 1 {
        return ((0..k).map(|i| m[i * k + i]).collect(), u);
    }
    for _ in 0..200 {
        let (mut p, mut q, mut mx) = (0usize, 1usize, 0.0f64);
        for i in 0..k {
            for j in (i + 1)..k {
                let v = m[i * k + j].abs();
                if v > mx {
                    mx = v;
                    p = i;
                    q = j;
                }
            }
        }
        if mx < 1e-15 {
            break;
        }
        let diff = m[q * k + q] - m[p * k + p];
        let mpq = m[p * k + q];
        let t = if mpq.abs() < 1e-30 * diff.abs() {
            mpq / diff
        } else {
            let phi = diff / (2.0 * mpq);
            let denom = phi.abs() + (phi * phi + 1.0).sqrt();
            if phi < 0.0 { -1.0 / denom } else { 1.0 / denom }
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let tau = s / (1.0 + c);
        let h = t * mpq;
        m[p * k + p] -= h;
        m[q * k + q] += h;
        m[p * k + q] = 0.0;
        m[q * k + p] = 0.0;
        for r in 0..k {
            if r != p && r != q {
                let g = m[r * k + p];
                let hr = m[r * k + q];
                let np = g - s * (hr + g * tau);
                let nq = hr + s * (g - hr * tau);
                m[r * k + p] = np;
                m[p * k + r] = np;
                m[r * k + q] = nq;
                m[q * k + r] = nq;
            }
        }
        for r in 0..k {
            let g = u[r * k + p];
            let hr = u[r * k + q];
            u[r * k + p] = g - s * (hr + g * tau);
            u[r * k + q] = hr + s * (g - hr * tau);
        }
    }
    ((0..k).map(|i| m[i * k + i]).collect(), u)
}

/// Bell-McCaffrey / Hansen cluster-level HC2 or HC3 variance matrix `V` (row-major `k x k`)
/// and cluster count `G` for OLS with design rows `x` (`n x k`), residuals `resid` (`n`),
/// and 0-based dense cluster IDs `clusters` (`0..G`).
///
/// Uses the exact rank-`k` identity `Q_g' (I - Q_g Q_g')^{-p} e_g = (I_k - Q_g' Q_g)^{-p} Q_g' e_g`
/// (`Q_g = X_g L` with `L L' = (X'X)^{-1}`), which reduces each cluster's `n_g x n_g` adjustment
/// to a `k x k` eigendecomposition (`k <= 3`).
pub(super) fn cluster_hc_vce(
    x: &[Vec<f64>],
    resid: &[f64],
    clusters: &[usize],
    n_clusters: usize,
    kind: ClusterHc,
) -> Option<Vec<f64>> {
    let n = x.len();
    let k = x.first().map_or(0, Vec::len);
    if n == 0 || k == 0 || n_clusters == 0 {
        return None;
    }
    let mut xtx = vec![0.0f64; k * k];
    for row in x {
        for i in 0..k {
            for j in 0..k {
                xtx[i * k + j] += row[i] * row[j];
            }
        }
    }
    let xtx_inv = invsym_stata(&xtx, k, &[]);
    let l = cholesky_lower(&xtx_inv, k)?;
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_clusters];
    for (idx, &g) in clusters.iter().enumerate() {
        groups[g].push(idx);
    }
    let power = match kind {
        ClusterHc::Hc2 => -0.5,
        ClusterHc::Hc3 => -1.0,
    };
    let mut v = vec![0.0f64; k * k];
    for idxs in &groups {
        if idxs.is_empty() {
            continue;
        }
        let mut xtx_g = vec![0.0f64; k * k];
        let mut xte_g = vec![0.0f64; k];
        for &idx in idxs {
            let row = &x[idx];
            let e = resid[idx];
            for i in 0..k {
                xte_g[i] += row[i] * e;
                for j in 0..k {
                    xtx_g[i * k + j] += row[i] * row[j];
                }
            }
        }
        // B_g = L' (X_g' X_g) L
        let mut lt = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                lt[i * k + j] = l[j * k + i];
            }
        }
        let bg = mat_mul(&mat_mul(&lt, &xtx_g, k), &l, k);
        let (lams, u) = sym_eigen_jacobi(&bg, k);
        // tmp = U' L' (X_g' e_g)
        let mut lt_xte = vec![0.0f64; k];
        for i in 0..k {
            for j in 0..k {
                lt_xte[i] += lt[i * k + j] * xte_g[j];
            }
        }
        let mut scaled = vec![0.0f64; k];
        for j in 0..k {
            let one_minus = 1.0 - lams[j];
            if one_minus > 1e-12 {
                let mut proj = 0.0;
                for i in 0..k {
                    proj += u[i * k + j] * lt_xte[i];
                }
                scaled[j] = proj * one_minus.powf(power);
            }
        }
        // w_g = L U scaled = (X'X)^-1 score_g
        let mut u_scaled = vec![0.0f64; k];
        for i in 0..k {
            for j in 0..k {
                u_scaled[i] += u[i * k + j] * scaled[j];
            }
        }
        let mut wg = vec![0.0f64; k];
        for i in 0..k {
            for j in 0..k {
                wg[i] += l[i * k + j] * u_scaled[j];
            }
        }
        for i in 0..k {
            for j in 0..k {
                v[i * k + j] += wg[i] * wg[j];
            }
        }
    }
    Some(v)
}

// =============================================================================================
// Global polynomial fits (`qfit`, `qfitci`)
// =============================================================================================

/// An OLS polynomial fit `y = b0 + b1 x + ... + bd x^d` (computed on the rescaled
/// `u = (x - center) / scale` for conditioning).
#[derive(Debug, Clone)]
pub(super) struct PolyFit {
    ls: LeastSquares,
    /// Powers of `u` in the design (`0` = constant).
    powers: Vec<usize>,
    center: f64,
    scale: f64,
    /// Residual degrees of freedom.
    pub(super) df: f64,
    /// Residual variance `RSS / df` (NaN without residual degrees of freedom).
    pub(super) s2: f64,
}

impl PolyFit {
    /// Fit of degree `degree` (dropping the highest powers, as `regress` omits collinear
    /// terms, while the design is rank deficient); `None` for an empty sample.
    pub(super) fn new(sample: &[(f64, f64)], degree: usize, constant: bool) -> Option<Self> {
        if sample.is_empty() {
            return None;
        }
        let lo = sample.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let hi = sample.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let center = if constant { (lo + hi) / 2.0 } else { 0.0 };
        let half = if constant {
            (hi - lo) / 2.0
        } else {
            lo.abs().max(hi.abs())
        };
        let scale = if half > 0.0 && half.is_finite() {
            half
        } else {
            1.0
        };
        let mut top = degree;
        loop {
            let powers: Vec<usize> = (usize::from(!constant)..=top).collect();
            if powers.is_empty() {
                return None;
            }
            let us = sample.iter().map(|p| (p.0 - center) / scale);
            let columns = powers.iter().map(|&p| match p {
                0 => vec![1.0; sample.len()],
                1 => us.clone().collect(),
                2 => us.clone().map(|u| u * u).collect(),
                _ => us.clone().map(|u| u.powi(p as i32)).collect(),
            });
            let ys = sample.iter().map(|p| p.1).collect();
            if let Some(ls) = LeastSquares::fit(columns.collect(), ys) {
                let df = sample.len() as f64 - powers.len() as f64;
                let s2 = if df > 0.0 { ls.rss / df } else { f64::NAN };
                return Some(Self {
                    ls,
                    powers,
                    center,
                    scale,
                    df,
                    s2,
                });
            }
            if top == 0 {
                return None;
            }
            top -= 1;
        }
    }

    pub(super) fn design(&self, x: f64) -> Vec<f64> {
        let u = (x - self.center) / self.scale;
        self.powers.iter().map(|&p| u.powi(p as i32)).collect()
    }

    pub(super) fn predict(&self, x: f64) -> f64 {
        self.design(x)
            .iter()
            .zip(&self.ls.beta)
            .map(|(a, b)| a * b)
            .sum()
    }

    /// Standard error of the prediction at `x` (`stdp`).
    pub(super) fn stdp(&self, x: f64) -> f64 {
        (self.s2 * self.ls.quad_form(&self.design(x))).sqrt()
    }
}

/// Two-sided Student-t critical value at `level` on `df` degrees of freedom.
pub(super) fn t_critical(level: f64, df: f64) -> f64 {
    crate::estimation::postest::invttail(df, (1.0 - level / 100.0) / 2.0)
}

/// Two-sided standard normal critical value at `level`.
pub(super) fn z_critical(level: f64) -> f64 {
    Normal::new(0.0, 1.0).map_or(f64::NAN, |n| {
        n.inverse_cdf(1.0 - (1.0 - level / 100.0) / 2.0)
    })
}

// =============================================================================================
// lowess
// =============================================================================================

/// `lowess` options that change the smooth.
#[derive(Debug, Clone, Copy)]
pub(super) struct LowessOptions {
    pub(super) bwidth: f64,
    pub(super) mean: bool,
    pub(super) noweight: bool,
    pub(super) logit: bool,
    pub(super) adjust: bool,
}

impl Default for LowessOptions {
    fn default() -> Self {
        Self {
            bwidth: 0.8,
            mean: false,
            noweight: false,
            logit: false,
            adjust: false,
        }
    }
}

/// Normalize `lowess`'s `bwidth()` argument (black-box Stata 19.5): values outside the open
/// interval `(0, 1)` (including `0`, `1`, negative, or missing) silently default to `0.8`.
pub(super) fn normalize_lowess_bwidth(bw: f64) -> f64 {
    if bw.is_finite() && bw > 0.0 && bw < 1.0 {
        bw
    } else {
        0.8
    }
}

/// The lowess smooth of `points` (sorted on x), one value per point (`NaN` = missing).
pub(super) fn lowess(points: &[(f64, f64)], opts: LowessOptions, threads: usize) -> Vec<f64> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    let bw = normalize_lowess_bwidth(opts.bwidth);
    let k = ((n as f64 * bw - 0.5) / 2.0).floor().max(0.0) as usize;
    // Black-box Stata 19.5: N < 3, constant x, or k == 0 without `mean` leave every smooth
    // missing and skip both `adjust` and `logit`.
    if n < 3 || points[0].0 == points[n - 1].0 || (!opts.mean && k == 0) {
        return vec![f64::NAN; n];
    }
    let lines = lanes::RunningLines {
        points,
        half: k,
        mean: opts.mean,
        noweight: opts.noweight,
    };
    let mut out = lines.all(threads);
    if opts.adjust {
        let my_all = points.iter().map(|p| p.1).sum::<f64>() / n as f64;
        let (sum_s, count_s) = out.iter().fold((0.0, 0usize), |(s, c), &v| {
            if v.is_finite() {
                (s + v, c + 1)
            } else {
                (s, c)
            }
        });
        let ms = if count_s > 0 {
            sum_s / count_s as f64
        } else {
            0.0
        };
        let factor = if count_s > 0 && ms != 0.0 {
            my_all / ms
        } else {
            f64::NAN
        };
        for v in &mut out {
            if v.is_finite() {
                *v *= factor;
            }
        }
    }
    if opts.logit {
        // Black-box Stata 19.5: replace smooth < 1e-4 with 1/N and smooth > 1 - 1e-4 (which
        // also matches in-sample missing values under Stata's ordering `. > 0.9999`) with
        // 1 - 1/N before applying ln(s / (1 - s)).
        let lo = 1.0 / n as f64;
        let hi = 1.0 - lo;
        for v in &mut out {
            let s = if v.is_finite() && *v < 1e-4 {
                lo
            } else if !v.is_finite() || *v > 1.0 - 1e-4 {
                hi
            } else {
                *v
            };
            *v = (s / (1.0 - s)).ln();
        }
    }
    out
}

// =============================================================================================
// lpoly
// =============================================================================================

/// The odd degree whose rule-of-thumb bandwidth an `lpoly` of `degree` uses.
const fn rot_degree(degree: usize) -> usize {
    if degree.is_multiple_of(2) {
        degree + 1
    } else {
        degree
    }
}

/// Weighted `lpoly` rule-of-thumb bandwidth for `(x, y, w)` rows (`w = 1` unweighted,
/// `w = f_i` for `[fweight]`, `w = a_i * N / sum(a_i)` for `[aweight]`, so `N_eff = sum(w)`
/// across all three regimes — black-box verified to 12 digits against Stata 19.5).
///
/// Fits an unscaled global polynomial `1, x, ..., x^(q+3)` via Mata `invsym(X'WX)` (no forced
/// column order), so small-`N` and tied-`x` samples drop collinear lower powers rather than
/// failing.
pub(super) fn lpoly_rot_bandwidth_weighted(
    sample: &[(f64, f64, f64)],
    degree: usize,
    kernel: Kernel,
) -> Option<f64> {
    if sample.len() < 2 {
        return None;
    }
    let q = rot_degree(degree);
    let constant = ROT_CONSTANTS.get((q - 1) / 2)?[kernel.index()];
    let d = q + 3;
    let k = d + 1;
    let mut m = vec![0.0f64; k * k];
    let mut rhs = vec![0.0f64; k];
    let mut powers = vec![0.0f64; k];
    let mut n_eff = 0.0f64;
    for &(x, y, w) in sample {
        if !(w.is_finite() && w > 0.0) {
            continue;
        }
        n_eff += w;
        let mut p = 1.0;
        for slot in &mut powers {
            *slot = p;
            p *= x;
        }
        for i in 0..k {
            let wp = w * powers[i];
            rhs[i] += wp * y;
            for j in 0..k {
                m[i * k + j] += wp * powers[j];
            }
        }
    }
    if !(n_eff > 0.0 && n_eff.is_finite()) {
        return None;
    }
    let inv = invsym_stata(&m, k, &[]);
    let beta: Vec<f64> = (0..k)
        .map(|i| (0..k).map(|j| inv[i * k + j] * rhs[j]).sum())
        .collect();
    let mut rss = 0.0f64;
    for &(x, y, w) in sample {
        if !(w.is_finite() && w > 0.0) {
            continue;
        }
        let mut fit = 0.0;
        let mut p = 1.0;
        for &b in &beta {
            fit += b * p;
            p *= x;
        }
        let e = y - fit;
        rss += w * e * e;
    }
    let order = q + 1;
    let mut deriv = vec![0.0f64; k - order];
    for (p, &b) in beta.iter().enumerate().skip(order) {
        let falling: f64 = ((p - order + 1)..=p).map(|v| v as f64).product();
        deriv[p - order] = b * falling;
    }
    let lo = sample.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let hi = sample.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let range = hi - lo;
    if !(range > 0.0 && range.is_finite()) {
        return None;
    }
    let (a, b) = (lo + 0.05 * range, hi - 0.05 * range);
    let mut sq = vec![0.0f64; 2 * deriv.len() - 1];
    for (i, &ci) in deriv.iter().enumerate() {
        for (j, &cj) in deriv.iter().enumerate() {
            sq[i + j] += ci * cj;
        }
    }
    let integral: f64 = sq
        .iter()
        .enumerate()
        .map(|(idx, &c)| {
            let e = (idx + 1) as i32;
            c * (b.powi(e) - a.powi(e)) / f64::from(e)
        })
        .sum();
    let ratio = (rss / n_eff) * (b - a) / (n_eff * integral);
    if !ratio.is_finite() || ratio <= 0.0 {
        return None;
    }
    let e = 1.0 / (2 * q + 3) as f64;
    let h = constant * ratio.powf(e);
    (h.is_finite() && h > 0.0).then_some(h)
}

/// Kernel-weighted local polynomial normal equations at `x0` on the unscaled `t = x - x0`:
/// `(X'WX, X'W^2X, X'Wy, weights)` over the observations with positive weight.
struct LocalSystem {
    a: Vec<f64>,
    b2: Vec<f64>,
    rhs: Vec<f64>,
    /// `(t, y, w1)` of the observations with positive weight (`w1 = wi * K((x - x0)/h)`).
    rows: Vec<(f64, f64, f64)>,
    k: usize,
}

fn local_system_weighted(
    sample: &[(f64, f64, f64)],
    x0: f64,
    h: f64,
    degree: usize,
    kernel: Kernel,
) -> LocalSystem {
    let k = degree + 1;
    let mut a = vec![0.0; k * k];
    let mut b2 = vec![0.0; k * k];
    let mut rhs = vec![0.0; k];
    let mut rows = Vec::new();
    let mut powers = vec![0.0; k];
    for &(x, y, wi) in sample {
        if !(wi.is_finite() && wi > 0.0) {
            continue;
        }
        let z = (x - x0) / h;
        let kv = kernel.eval(z);
        if kv <= 0.0 {
            continue;
        }
        // Black-box Stata 19.5 (verified to 12 digits for both `[fweight]` and normalized
        // `[aweight]`): `X'WX` uses `w1 = wi * K` and `X'W^2X` uses `w2 = wi * K^2`.
        let w1 = wi * kv;
        let w2 = w1 * kv;
        let t = x - x0;
        let mut p = 1.0;
        for slot in &mut powers {
            *slot = p;
            p *= t;
        }
        for i in 0..k {
            rhs[i] += w1 * powers[i] * y;
            for j in 0..k {
                a[i * k + j] += w1 * powers[i] * powers[j];
                b2[i * k + j] += w2 * powers[i] * powers[j];
            }
        }
        rows.push((t, y, w1));
    }
    LocalSystem {
        a,
        b2,
        rhs,
        rows,
        k,
    }
}

fn mat_mul(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k * k];
    for i in 0..k {
        for l in 0..k {
            let av = a[i * k + l];
            if av != 0.0 {
                for j in 0..k {
                    out[i * k + j] += av * b[l * k + j];
                }
            }
        }
    }
    out
}

/// The unweighted local polynomial estimate at `x0`.
#[cfg(test)]
pub(super) fn lpoly_at(
    sample: &[(f64, f64)],
    x0: f64,
    h: f64,
    degree: usize,
    kernel: Kernel,
) -> Option<f64> {
    let weighted: Vec<(f64, f64, f64)> = sample.iter().map(|&(x, y)| (x, y, 1.0)).collect();
    lpoly_at_weighted(&weighted, x0, h, degree, kernel)
}

/// The weighted local polynomial estimate at `x0`: the intercept of the kernel-weighted
/// polynomial fit in unscaled `t = x - x0`. Black-box Stata 19.5: when `h` is missing,
/// `rectangle` gives missing while the other kernels evaluate to `0`; otherwise fewer than two
/// observations in the window (by row count, even under `[fweight]`) is missing, and
/// rank-deficient windows use Stata's `invsym(X'WX, 1)` (sweeping the intercept column first,
/// then dynamically pivoting on the largest current diagonal).
pub(super) fn lpoly_at_weighted(
    sample: &[(f64, f64, f64)],
    x0: f64,
    h: f64,
    degree: usize,
    kernel: Kernel,
) -> Option<f64> {
    if !(h.is_finite() && h > 0.0) {
        return (kernel != Kernel::Rectangle).then_some(0.0);
    }
    let sys = local_system_weighted(sample, x0, h, degree, kernel);
    if sys.rows.len() < 2 {
        return None;
    }
    let inv = invsym_stata(&sys.a, sys.k, &[0]);
    let v: f64 = (0..sys.k).map(|j| inv[j] * sys.rhs[j]).sum();
    v.is_finite().then_some(v)
}

/// The estimates of [`lpoly_at_weighted`] at `xs` and, with the bandwidth of the pilot fits, the
/// standard errors of [`lpoly_se_at_weighted`].
pub(super) fn lpoly_at_all(
    sample: &[(f64, f64, f64)],
    xs: &[f64],
    (h, pilot): (f64, Option<f64>),
    degree: usize,
    kernel: Kernel,
    threads: usize,
) -> Vec<lanes::Local> {
    let fits = lanes::LocalPolynomials {
        sample,
        h,
        pilot,
        degree,
        kernel,
    };
    let mut all = fits.all(xs, threads);
    if kernel == Kernel::Gaussian || h.is_nan() {
        let has_faint = |x| {
            is_faint(sample, x, h, degree)
                || pilot.is_some_and(|pilot| is_faint(sample, x, pilot, degree + 2))
        };
        for (fit, &x) in all.iter_mut().zip(xs).filter(|&(_, &x)| has_faint(x)) {
            *fit = fits.of_counted(x, None);
        }
    }
    all
}

/// A point of `lpoly` with its own bandwidth and, after `var()`, the variance of `y` around it.
pub(super) struct LocalPoint {
    pub(super) x: f64,
    pub(super) h: f64,
    pub(super) variance: Option<f64>,
}

/// [`lpoly_at_all`] at points with a bandwidth each. Black-box Stata 19.5: a given variance takes
/// the place of that of the pilot fit.
pub(super) fn lpoly_at_points(
    sample: &[(f64, f64, f64)],
    points: &[LocalPoint],
    pilot: Option<f64>,
    degree: usize,
    kernel: Kernel,
    threads: usize,
) -> Vec<lanes::Local> {
    let fits = lanes::LocalPolynomials {
        sample,
        h: f64::NAN,
        pilot,
        degree,
        kernel,
    };
    fits.all_with_widths(points, threads)
}

/// The default pilot bandwidth of the standard errors: 1.5 times the rule-of-thumb bandwidth
/// of `degree` and `kernel` whatever `bwidth()` says (black-box Stata 19.5: `None` / missing
/// when the rule of thumb is not identified).
pub(super) fn default_pilot_width(rule_of_thumb: f64) -> f64 {
    1.5 * rule_of_thumb
}

/// The variance of the estimate at `x0` for a variance 1 of `y` (`None` where the window has fewer
/// than 2 rows).
fn lpoly_sandwich(
    sample: &[(f64, f64, f64)],
    x0: f64,
    h: f64,
    degree: usize,
    kernel: Kernel,
) -> Option<f64> {
    let main = local_system_weighted(sample, x0, h, degree, kernel);
    if main.rows.len() < 2 {
        return None;
    }
    let ainv = invsym_stata(&main.a, main.k, &[0]);
    let sandwich = mat_mul(&mat_mul(&ainv, &main.b2, main.k), &ainv, main.k)[0];
    (sandwich.is_finite() && sandwich >= 0.0).then_some(sandwich)
}

/// The rows that count around `x0`. Black-box Stata 19.5: the weight times the kernel is above 1e-14,
/// which matters far from most rows with `gaussian`.
fn counted(sample: &[(f64, f64, f64)], x0: f64, h: f64, kernel: Kernel) -> Vec<(f64, f64, f64)> {
    let counts = |&&(x, _, w): &&(f64, f64, f64)| w * kernel.eval((x - x0) / h) > 1e-14;
    sample.iter().filter(counts).copied().collect()
}

/// Whether too few rows have much weight around `x0` to settle a polynomial of `degree` with
/// `gaussian`, so that the faint rows matter.
fn is_faint(sample: &[(f64, f64, f64)], x0: f64, h: f64, degree: usize) -> bool {
    let mut places: Vec<f64> = Vec::new();
    for &(x, _, w) in sample {
        let z = (x - x0) / h;
        // A cheap test first, with `ln(w) <= w`.
        let is_heavy = z * z < 2.0 * (4.0 + w.max(1.0)) && w * Kernel::Gaussian.eval(z) > 0.01;
        if is_heavy && !places.contains(&x) {
            places.push(x);
            if places.len() > degree + 1 {
                return false;
            }
        }
    }
    true
}

/// The weighted pointwise standard error of the local polynomial estimate at `x0` (`None` where
/// the bandwidths are missing, either window has fewer than 2 rows, or the local variance is
/// non-positive/non-finite). Both the main fit and the degree `p + 2` pilot fit use
/// [`invsym_stata`] forcing column `0` first so rank-deficient main or pilot windows still
/// yield Stata's generalized-inverse standard errors.
pub(super) fn lpoly_se_at_weighted(
    sample: &[(f64, f64, f64)],
    x0: f64,
    h: f64,
    pwidth: f64,
    degree: usize,
    kernel: Kernel,
) -> Option<f64> {
    if !(h.is_finite() && h > 0.0 && pwidth.is_finite() && pwidth > 0.0) {
        return None;
    }
    let sandwich = lpoly_sandwich(sample, x0, h, degree, kernel)?;
    let var = pilot_variance(sample, x0, pwidth, degree, kernel)? * sandwich;
    (var.is_finite() && var >= 0.0).then(|| var.sqrt())
}

/// The variance of `y` around `x0` after the pilot fit.
fn pilot_variance(
    sample: &[(f64, f64, f64)],
    x0: f64,
    pwidth: f64,
    degree: usize,
    kernel: Kernel,
) -> Option<f64> {
    let pilot = local_system_weighted(sample, x0, pwidth, degree + 2, kernel);
    if pilot.rows.len() < 2 {
        return None;
    }
    let pinv = invsym_stata(&pilot.a, pilot.k, &[0]);
    let beta: Vec<f64> = (0..pilot.k)
        .map(|i| {
            (0..pilot.k)
                .map(|j| pinv[i * pilot.k + j] * pilot.rhs[j])
                .sum()
        })
        .collect();
    let mut num = 0.0;
    let mut trace_w = 0.0;
    for &(t, y, w) in &pilot.rows {
        let mut fit = 0.0;
        let mut p = 1.0;
        for b in &beta {
            fit += b * p;
            p *= t;
        }
        num += w * (y - fit) * (y - fit);
        trace_w += w;
    }
    let tr: f64 = {
        let m = mat_mul(&pinv, &pilot.b2, pilot.k);
        (0..pilot.k).map(|i| m[i * pilot.k + i]).sum()
    };
    let denom = trace_w - tr;
    if !(denom > 0.0 && denom.is_finite()) {
        return None;
    }
    Some(num / denom)
}

// =============================================================================================
// kdensity
// =============================================================================================

/// `kdensity`'s default bandwidth `0.9 m / n^(1/5)` (`m = min(sd, IQR / 1.349)`, the standard
/// deviation alone when the IQR is 0) of a non-empty sample.
pub(super) fn kdensity_default_bandwidth(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sort_numbers(&mut sorted);
    let n = sorted.len() as f64;
    let mean = compensated_sum(sorted.iter().copied()) / n;
    let var = sorted.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    let iqr = detail_percentile(&sorted, 75.0) - detail_percentile(&sorted, 25.0);
    let sd = if var.is_finite() { var.sqrt() } else { 0.0 };
    let m = if iqr > 0.0 { sd.min(iqr / 1.349) } else { sd };
    0.9 * m / n.powf(0.2)
}

/// Weighted `kdensity` default bandwidth for `[aw]` (`is_fweight = false`) or `[fw]`
/// (`is_fweight = true`) from `(x, weight)` pairs with positive weights.
pub(super) fn kdensity_default_bandwidth_weighted(pairs: &[(f64, f64)], is_fweight: bool) -> f64 {
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let sum_w = compensated_sum(sorted.iter().map(|p| p.1));
    let n_eff = if is_fweight {
        sum_w
    } else {
        sorted.len() as f64
    };
    let mean = compensated_sum(sorted.iter().map(|&(x, w)| w * x)) / sum_w;
    let w_sq: f64 = sorted
        .iter()
        .map(|&(x, w)| w * (x - mean) * (x - mean))
        .sum();
    let var = if is_fweight {
        w_sq / (n_eff - 1.0)
    } else {
        (n_eff / (n_eff - 1.0)) * (w_sq / sum_w)
    };
    let iqr = weighted_percentile(&sorted, sum_w, 75.0) - weighted_percentile(&sorted, sum_w, 25.0);
    let sd = if var.is_finite() { var.sqrt() } else { 0.0 };
    let m = if iqr > 0.0 { sd.min(iqr / 1.349) } else { sd };
    0.9 * m / n_eff.powf(0.2)
}

/// The kernel density of `values` at each of `xs` with bandwidth `h` (0 for a zero bandwidth), as
/// `twoway kdensity` adds it up: over the values as they stand in the data.
pub(super) fn kdensity_in_data_order(
    values: &[f64],
    xs: &[f64],
    h: f64,
    kernel: Kernel,
    threads: usize,
) -> Vec<f64> {
    if h.is_nan() || h <= 0.0 || values.is_empty() {
        return vec![0.0; xs.len()];
    }
    let sums = lanes::KernelSums {
        rows: values,
        h,
        distance: lanes::Distance::Over(h),
        kernel,
    };
    let denom = values.len() as f64 * h;
    let sums = sums.all(xs, threads).into_iter();
    sums.map(|sum| sum / denom).collect()
}

/// Evaluate `kdensity` across `xs`, with binary-search compact-support windowing for non-Gaussian
/// kernels.
pub(super) fn kdensity_eval_grid(
    values: &[f64],
    xs: &[f64],
    h: f64,
    kernel: Kernel,
    threads: usize,
) -> Vec<f64> {
    kdensity_of_rows(values.to_vec(), values.len() as f64, xs, h, kernel, threads)
}

/// Evaluate weighted `kdensity` across `xs`, with binary-search compact-support windowing for
/// non-Gaussian kernels.
pub(super) fn kdensity_eval_grid_weighted(
    pairs: &[(f64, f64)],
    sum_w: f64,
    xs: &[f64],
    h: f64,
    kernel: Kernel,
    threads: usize,
) -> Vec<f64> {
    let rows: Vec<[f64; 2]> = pairs.iter().map(|&(v, w)| [v, w]).collect();
    kdensity_of_rows(rows, sum_w, xs, h, kernel, threads)
}

fn kdensity_of_rows<R: lanes::Weighted>(
    mut rows: Vec<R>,
    sum_w: f64,
    xs: &[f64],
    h: f64,
    kernel: Kernel,
    threads: usize,
) -> Vec<f64> {
    if h.is_nan() || h <= 0.0 || rows.is_empty() || sum_w.is_nan() || sum_w <= 0.0 {
        return vec![0.0; xs.len()];
    }
    if kernel.support_radius().is_some() {
        rows.sort_by(|a, b| a.place().total_cmp(&b.place()));
    }
    let sums = lanes::KernelSums {
        rows: &rows,
        h,
        distance: lanes::Distance::Times(1.0 / h),
        kernel,
    };
    let denom = sum_w * h;
    let sums = sums.all(xs, threads).into_iter();
    sums.map(|sum| sum / denom).collect()
}

/// Sample mean and standard deviation (the `normal` overlay of `kdensity`).
pub(super) fn mean_sd_weighted(pairs: &[(f64, f64)], is_fweight: bool) -> (f64, f64) {
    let sum_w: f64 = pairs.iter().map(|p| p.1).sum();
    let n_eff = if is_fweight {
        sum_w
    } else {
        pairs.len() as f64
    };
    let mean = pairs.iter().map(|&(v, w)| w * v).sum::<f64>() / sum_w;
    let w_sq: f64 = pairs
        .iter()
        .map(|&(v, w)| w * (v - mean) * (v - mean))
        .sum();
    let var = if is_fweight {
        w_sq / (n_eff - 1.0)
    } else {
        (n_eff / (n_eff - 1.0)) * (w_sq / sum_w)
    };
    (mean, var.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_are_added_from_the_first_row_to_the_last() {
        for rows in [0, 1, 2, 7, 100] {
            let column = |j: usize| -> Vec<f64> {
                let number = |i: usize| ((i * 7919 + j * 104_729) as f64).sin() * 1e3 / 7.0;
                (0..rows).map(number).collect()
            };
            let v = column(0);
            for count in 0..=9 {
                let columns: Vec<Vec<f64>> = (1..=count).map(column).collect();
                let columns: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
                let alone = |c: &&[f64]| v.iter().zip(*c).map(|(a, b)| a * b).sum::<f64>();
                let alone: Vec<u64> = columns.iter().map(|c| alone(c).to_bits()).collect();
                let together = products(&v, &columns);
                let together: Vec<u64> = together.iter().map(|x| x.to_bits()).collect();
                assert_eq!(together, alone, "{rows} rows, {count} columns");
            }
        }
    }

    /// Black-box Stata 19.5 (`lpoly y x, at() kernel(rectangle)` on `x = 1..10`,
    /// `y = 3 sin(x) + x / 2`): one-point windows are missing; two points at degree 2 / 3 fit
    /// `a + b t^2` / `a + b t^3`.
    #[test]
    fn lpoly_windows_follow_the_stata_rank_rules() {
        let sample: Vec<(f64, f64)> = (1..=10)
            .map(|i| {
                let x = f64::from(i);
                (x, 3.0 * x.sin() + x / 2.0)
            })
            .collect();
        let rect = Kernel::Rectangle;
        assert_eq!(lpoly_at(&sample, 3.0, 0.5, 0, rect), None);
        assert_eq!(lpoly_at(&sample, 10.5, 0.6, 1, rect), None);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12 * (1.0 + b.abs());
        assert!(close(
            lpoly_at(&sample, 10.5, 1.6, 2, rect).unwrap(),
            3.071_884_318_782_718
        ));
        assert!(close(
            lpoly_at(&sample, 10.5, 1.6, 3, rect).unwrap(),
            3.276_843_637_009_068
        ));
        assert!(close(
            lpoly_at(&sample, 1.0, 1.2, 2, rect).unwrap(),
            3.024_412_954_423_689
        ));
    }

    #[test]
    fn kernels_integrate_to_one() {
        for k in [
            Kernel::Epanechnikov,
            Kernel::Gaussian,
            Kernel::Biweight,
            Kernel::Epan2,
            Kernel::Cosine,
            Kernel::Parzen,
            Kernel::Rectangle,
            Kernel::Triangle,
        ] {
            let steps = 200_000;
            let (lo, hi) = (-8.0, 8.0);
            let h = (hi - lo) / f64::from(steps);
            let total: f64 = (0..steps)
                .map(|i| k.eval(lo + (f64::from(i) + 0.5) * h) * h)
                .sum();
            assert!((total - 1.0).abs() < 1e-4, "{}: {total}", k.name());
            assert_eq!(Kernel::parse(k.name()), Some(k));
        }
        assert_eq!(Kernel::parse("epan"), Some(Kernel::Epanechnikov));
        assert_eq!(Kernel::parse("gau"), Some(Kernel::Gaussian));
        assert_eq!(Kernel::parse("nosuch"), None);
    }

    #[test]
    fn least_squares_recovers_an_exact_polynomial() {
        let sample: Vec<(f64, f64)> = (0..12)
            .map(|i| {
                let x = f64::from(i) * 0.7 - 2.0;
                (x, 1.5 - 2.0 * x + 0.25 * x * x)
            })
            .collect();
        let fit = PolyFit::new(&sample, 2, true).unwrap();
        // The residual sum of squares over its 12 - 3 degrees of freedom.
        assert!(fit.s2 < 1e-20 / 9.0);
        assert!((fit.predict(3.0) - (1.5 - 6.0 + 2.25)).abs() < 1e-12);
        // A rank-deficient quadratic (two distinct x) falls back to the line.
        let two = [(1.0, 1.0), (1.0, 2.0), (2.0, 3.0), (2.0, 4.0)];
        let fit = PolyFit::new(&two, 2, true).unwrap();
        assert!((fit.predict(1.5) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn lowess_window_and_options() {
        // A straight line is reproduced exactly.
        let line: Vec<(f64, f64)> = (1..=9)
            .map(|i| (f64::from(i), 2.0 * f64::from(i)))
            .collect();
        for (v, p) in lowess(&line, LowessOptions::default(), 1).iter().zip(&line) {
            assert!((v - p.1).abs() < 1e-12);
        }
    }
}
