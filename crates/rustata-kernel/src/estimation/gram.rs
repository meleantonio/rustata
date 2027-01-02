//! Shared streaming centered Gram + condition-guarded chunked TSQR engine.
//!
//! Replaces full-`N` double-reorthogonalized MGS collinearity sweeps and dense `N × K` Householder
//! QR copies across `regress`, `ml_common::screen_collinear` (12 nonlinear/IV/survival estimators),
//! `areg`, `xtreg`, `rreg`, and `iv.rs` canonical correlations.
//!
//! ## Numerical & Determinism Invariants
//! 1. **Single-pass shift-invariant Gram:** [`stream_centered_gram`] anchors each column at a
//!    representative pivot row (the highest-weight positive row, tie-broken deterministically by
//!    smallest index, with a bounded one-pass cancellation retry if an outlier pivot still cancels)
//!    and accumulates fixed-[`CHUNK_SIZE`] centered cross-products via L1 direct SYRK (`p <= 24`)
//!    or `faer` upper-triangular SYRK (`p > 24`), merging chunks in a deterministic pairwise binary
//!    tree using weighted Chan/Pébay updates. Results are shift-invariant even on `x + 1e12` /
//!    `x + 1e15` and bit-identical across `threads = 1, 2, 4, 8`.
//! 2. **Strict condition & boundary guards:** Before accepting any Gram/Cholesky solution, we check
//!    the unit-column-scaled condition number `kappa_inf(R_scaled) <= GRAM_MAX_COND`, absence of
//!    overflow/underflow, pivot-tie margin, and distance from the collinearity tolerance boundary.
//!    Any ill-conditioned or boundary-adjacent design automatically upgrades to the factor of more
//!    exact cross products ([`exact_factor`]) or, where even they are not exact enough, to
//!    cache-resident [`chunked_tsqr_factor`] (at both `threads == 1` and `threads > 1`), which reduces
//!    `[sqrt(W) X_c | sqrt(W) y_c]` to a tiny `(r × (m+1))` Householder `R_all` factor and runs
//!    exact double-reorthogonalized MGS / QR directly on `R_all` (orthogonal invariance preserves
//!    all inner products and residual norms to Householder backward stability).
//! 3. **Zero global Rayon pool escape & WASM cleanliness:** All parallel loops run strictly inside
//!    [`crate::parallel::try_run_in_pool`] with genuine serial fallback (`RLIMIT_NPROC=1` safe)
//!    and `#[cfg(not(target_arch = "wasm32"))]` guards.

#[cfg(target_arch = "x86_64")]
use std::collections::HashMap;
use std::sync::OnceLock;

use faer::{Mat, MatRef};
use fixreg_core::sweeps::Waiting;
use rustata_mata::dense;
pub(crate) use rustata_mata::vectors::add_scaled;

use crate::estimation::design_column::{DesignColumn, for_each_listed, write_centered};
use crate::estimation::product_factor::{
    ExactFactor, MIN_LISTED, ONLY_COMBINATIONS, exact_factor, mostly_zero, no_weight_is_negative,
    stands_in,
};
use crate::parallel::{CHUNK_SIZE, for_each_task};
#[cfg(not(target_arch = "wasm32"))]
use crate::parallel::{PARALLEL_OLS_ROW_THRESHOLD, try_run_in_pool};
use crate::session::{CancelToken, SessionError};

/// Maximum unit-scaled condition number `kappa_inf(R_scaled)` for trusting the Gram/Cholesky fast
/// path (`eps * kappa^2 <= ~5.5e-13`, ensuring `rtol = 1e-12` parity against Householder QR while
/// keeping well-conditioned designs including correlated covariates on the single-pass fast path).
pub(crate) const GRAM_MAX_COND: f64 = 50.0;

/// From this many regressors on, [`is_mostly_dummies`] is worth a look.
const EXACT_FIRST_MIN_WIDTH: usize = 64;

/// Minimum row count for taking the Gram/Cholesky fast path in [`solve_ols_pivoted`]. Below this
/// threshold the entire centered `[X_c | y_c]` block fits in L1 cache and direct Householder QR
/// runs in a few microseconds with full 16-digit orthogonal accuracy.
const GRAM_MIN_ROWS_FAST_PATH: usize = 256;

/// Minimum `RSS / TSS` share (`R^2 <= 0.95`) required to accept `RSS = TSS - ||c||^2` directly
/// from Gram without running a zero-alloc residual pass (avoids cancellation on near-exact fits).
pub(crate) const GRAM_RSS_MIN_SHARE: f64 = 0.05;

/// How `regress` and `rreg` look for collinear regressors.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum RegressScreen {
    /// The largest sum of squares left first.
    BySize,
    /// In the order of `screen_class`: any term has a factor-variable operator (`c.` alone, `L.` and
    /// `D.` do not count).
    ByClass,
    /// None of them is, in a screen without the constant.
    Passed,
}

impl RegressScreen {
    /// Largest share of its norm that an omitted regressor has left. Black-box Stata 19.5: `1e-9` of
    /// the sum of squares, but `1e-8` with a factor-variable operator, whatever the `vce()`.
    pub(crate) fn tol(self) -> f64 {
        match self {
            Self::ByClass => 1e-4,
            Self::BySize => 1e-9_f64.sqrt(),
            Self::Passed => 1e-7,
        }
    }
}

/// Target L2-resident tile row count inside each `CHUNK_SIZE` chunk for wide `faer` SYRK.
const GRAM_TILE_MAX_ROWS: usize = 2_048;

/// Maximum column width `p` that uses the L1-resident direct streaming SYRK kernel instead of
/// `faer::tri_matmul`. Avoids `gemm-f64`'s 128 MiB L3 packing allocation, `/sys/` cache probing,
/// and AVX-512/SSE2 upper-register transition stalls on downstream scalar MLE/IRLS loops while
/// delivering L1-bandwidth-saturated throughput on typical econometric designs (`p <= 24`).
const SMALL_SYRK_MAX_P: usize = 24;

/// L1-resident tile row count for [`accumulate_syrk_upper_direct`] (`256 * 24 * 8 B = 48 KiB`).
const SMALL_SYRK_TILE_ROWS: usize = 256;

/// Clear dirty upper YMM/ZMM vector state after `faer` / `pulp` AVX2/AVX-512 kernels return
/// to scalar SSE floating-point loops. Without `vzeroupper`, x86_64 CPUs can incur ~1.9x
/// AVX-to-SSE transition stalls in subsequent scalar Newton/IRLS loops.
#[inline]
pub(crate) fn clear_upper_avx_state() {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx") {
            #[target_feature(enable = "avx")]
            unsafe fn zeroupper() {
                std::arch::x86_64::_mm256_zeroupper();
            }
            // SAFETY: Runtime `avx` CPU feature support was verified above; `vzeroupper` only
            // zeroes the upper bits of caller-saved YMM/ZMM registers and cannot fault.
            unsafe { zeroupper() };
        }
    }
}

/// Deterministic tree reduction fan-in for chunked TSQR `R_b` blocks.
const TSQR_TREE_FANIN: usize = 32;

/// Shifted single-pass centered Gram summary over `p` columns.
#[derive(Debug, Clone)]
pub(crate) struct CenteredGram {
    pub(crate) w_sum: f64,
    /// Anchor value per column (from the highest-weight positive pivot row, refined on cancellation;
    /// subtracts large offsets like `1e12` before summing so `shifted_means` keeps full 53-bit precision).
    pub(crate) pivots: Vec<f64>,
    /// Weighted means of `(col[j] - pivots[j])`.
    pub(crate) shifted_means: Vec<f64>,
    /// Exact weighted means `pivots[j] + shifted_means[j]`.
    pub(crate) means: Vec<f64>,
    /// Maximum `|col[j][i] - pivots[j]|` over positive-weight rows (detects extreme-scale underflow).
    pub(crate) max_abs_dev: Vec<f64>,
    /// Symmetric `p × p` centered cross-product `Z_c' W Z_c` (row-major `p * p`).
    pub(crate) gram: Vec<f64>,
}

/// Uncentered Gram summary over `p` columns.
#[derive(Debug, Clone)]
pub(crate) struct UncenteredGram {
    /// Maximum `|col[j][i]|` over positive-weight rows.
    pub(crate) max_abs: Vec<f64>,
    /// Symmetric `p × p` uncentered cross-product `Z' W Z` (row-major `p * p`).
    pub(crate) gram: Vec<f64>,
}

/// Result of [`solve_ols_pivoted`].
#[derive(Debug, Clone)]
pub(crate) struct OlsPivotedSolution {
    /// Kept candidate slots (into the input `x_cols` slice), sorted ascending.
    pub(crate) kept_slots: Vec<usize>,
    /// Full column indices of collinearly dropped candidates (from `candidates`).
    pub(crate) dropped_full_indices: Vec<usize>,
    /// Solved coefficients aligned with `kept_slots` (slopes if `centered`, all kept if uncentered).
    pub(crate) b: Vec<f64>,
    /// Inverse Gram matrix `(X_c' W X_c)^{-1}` (if `centered`) or `(X' W X)^{-1}` (if uncentered)
    /// aligned with `kept_slots`.
    pub(crate) xtx_inv: Mat<f64>,
    /// Weighted column means for all input `x_cols` (populated when `centered`, empty otherwise).
    pub(crate) x_means: Vec<f64>,
    /// Global column pivots used for centering (populated when `centered`, empty otherwise).
    pub(crate) x_pivots: Vec<f64>,
    /// Shifted weighted means `mean(x_cols[j] - x_pivots[j])` (populated when `centered`).
    pub(crate) x_shifted_means: Vec<f64>,
    /// Weighted `y` mean (populated when `centered`, `0.0` otherwise).
    pub(crate) y_mean: f64,
    /// Global `y` pivot used for centering (populated when `centered`, `0.0` otherwise).
    pub(crate) y_pivot: f64,
    /// Shifted weighted `y` mean (populated when `centered`, `0.0` otherwise).
    pub(crate) y_shifted_mean: f64,
    /// Centered weighted squared norms `sum w_i (x_{ij} - x_bar_j)^2` for all `x_cols` (when
    /// `centered`), allowing `e(beta)` SDs in O(1) without rescanning the dataset.
    pub(crate) x_centered_sq_norms: Vec<f64>,
    /// Total sum of squares (`y_c' W y_c` when `centered`, `y' W y` when uncentered).
    pub(crate) tss: f64,
    /// Exact Gram residual sum of squares when well-conditioned and `rss >= 0.05 * tss`; `None`
    /// when caller should compute exact `rss` via a zero-alloc residual pass.
    pub(crate) rss_gram: Option<f64>,
    /// Diagnostic flag indicating whether the automatic TSQR fallback executed.
    #[allow(dead_code)]
    pub(crate) used_tsqr_fallback: bool,
}

/// Result of [`screen_collinear_sequential`].
#[derive(Debug, Clone)]
pub(crate) struct SequentialScreenResult {
    /// Kept indices into the input `x_cols` slice (in ascending input order).
    pub(crate) kept_slots: Vec<usize>,
    /// Whether the intercept (`_cons` / `implicit_constant`) itself had positive weighted norm.
    pub(crate) keep_constant: bool,
    /// Diagnostic flag indicating whether the automatic TSQR fallback executed.
    #[allow(dead_code)]
    pub(crate) used_tsqr_fallback: bool,
}

#[derive(Clone)]
struct ChunkChanState {
    w_sum: f64,
    mu: Vec<f64>,
    max_abs: Vec<f64>,
    s: Vec<f64>,
}

impl ChunkChanState {
    fn empty(p: usize) -> Self {
        Self {
            w_sum: 0.0,
            mu: vec![0.0; p],
            max_abs: vec![0.0; p],
            s: vec![0.0; p * p],
        }
    }

    fn merge(mut a: Self, b: Self, p: usize) -> Self {
        if b.w_sum == 0.0 {
            return a;
        }
        if a.w_sum == 0.0 {
            return b;
        }
        let w_tot = a.w_sum + b.w_sum;
        let a_dom = a.w_sum >= b.w_sum;
        let (scale, ratio) = if a_dom {
            let ratio_b = b.w_sum / w_tot;
            (a.w_sum * ratio_b, ratio_b)
        } else {
            let ratio_a = a.w_sum / w_tot;
            (b.w_sum * ratio_a, ratio_a)
        };
        let mut delta = vec![0.0f64; p];
        for (j, slot) in delta.iter_mut().enumerate().take(p) {
            let d = b.mu[j] - a.mu[j];
            *slot = d;
            if a_dom {
                a.mu[j] += d * ratio;
            } else {
                a.mu[j] = b.mu[j] - d * ratio;
            }
            if b.max_abs[j] > a.max_abs[j] {
                a.max_abs[j] = b.max_abs[j];
            }
        }
        for i in 0..p {
            let di = delta[i] * scale;
            let row = i * p;
            for (j, &dj) in delta.iter().enumerate().take(p).skip(i) {
                let v = a.s[row + j] + b.s[row + j] + di * dj;
                a.s[row + j] = v;
                a.s[j * p + i] = v;
            }
        }
        a.w_sum = w_tot;
        a
    }
}

#[inline]
fn accumulate_syrk_upper_direct(
    cols_buf: &[f64],
    stride: usize,
    tlen: usize,
    p: usize,
    s: &mut [f64],
) {
    for a in 0..p {
        let ca = &cols_buf[a * stride..a * stride + tlen];
        let row = a * p;
        let mut b = a;
        while b + 4 <= p {
            let cb0 = &cols_buf[b * stride..b * stride + tlen];
            let cb1 = &cols_buf[(b + 1) * stride..(b + 1) * stride + tlen];
            let cb2 = &cols_buf[(b + 2) * stride..(b + 2) * stride + tlen];
            let cb3 = &cols_buf[(b + 3) * stride..(b + 3) * stride + tlen];
            let mut acc0 = 0.0f64;
            let mut acc1 = 0.0f64;
            let mut acc2 = 0.0f64;
            let mut acc3 = 0.0f64;
            for i in 0..tlen {
                let va = ca[i];
                acc0 += va * cb0[i];
                acc1 += va * cb1[i];
                acc2 += va * cb2[i];
                acc3 += va * cb3[i];
            }
            s[row + b] += acc0;
            s[row + b + 1] += acc1;
            s[row + b + 2] += acc2;
            s[row + b + 3] += acc3;
            b += 4;
        }
        while b < p {
            let cb = &cols_buf[b * stride..b * stride + tlen];
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut s3 = 0.0f64;
            let mut i = 0usize;
            while i + 4 <= tlen {
                s0 += ca[i] * cb[i];
                s1 += ca[i + 1] * cb[i + 1];
                s2 += ca[i + 2] * cb[i + 2];
                s3 += ca[i + 3] * cb[i + 3];
                i += 4;
            }
            while i < tlen {
                s0 += ca[i] * cb[i];
                i += 1;
            }
            s[row + b] += (s0 + s1) + (s2 + s3);
            b += 1;
        }
    }
}

/// `s += tile' * tile` on the upper triangle.
pub(crate) fn add_cross_products(s: &mut Mat<f64>, tile: MatRef<'_, f64>) {
    dense::add_cross_products(s.as_mut(), tile);
}

/// The one value that a column has on the rows `lo..hi`, if there is only one.
#[cfg(target_arch = "x86_64")]
fn constant_on<'a, C: DesignColumn<'a>>(column: C, lo: usize, hi: usize) -> Option<f64> {
    if let Some((rows, _)) = column.listed(lo, hi) {
        return rows.is_empty().then_some(0.0);
    }
    let values = &column.whole()[lo..hi];
    let first = values[0].to_bits();
    values
        .chunks(64)
        .all(|part| part.iter().fold(0, |c, v| c | (v.to_bits() ^ first)) == 0)
        .then_some(values[0])
}

/// Adds the cross products of the centered, unweighted rows `lo..hi`, tile by tile, to the upper
/// triangle of `s`. False if the design is narrow or this processor has no kernel for it.
///
/// A dummy that no row of a block has is a constant column there, and most dummies of a wide design
/// are. Equal columns have equal products, so a block multiplies each constant once and adds the
/// result for all its columns. The bits are those of the full product: the x86-64 kernels of `faer`
/// sum every entry on its own, row after row, and add the sum to `s` after every 512 rows of a tile.
#[cfg(target_arch = "x86_64")]
fn add_centered_products<'a, C: DesignColumn<'a>>(
    s: &mut Mat<f64>,
    cols: &[C],
    pivots: &[f64],
    mu: &[f64],
    lo: usize,
    hi: usize,
) -> bool {
    const GEMM_DEPTH: usize = 512;
    let p = cols.len();
    if p < 40 || !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        return false;
    }
    let tile_rows = tile_rows_for_width(p);
    let mut buffer = Mat::<f64>::zeros(GEMM_DEPTH.min(hi - lo), p);
    let mut gathered = vec![0.0f64; p];
    let tiles = (lo..hi).step_by(tile_rows);
    let blocks = tiles.flat_map(|t| {
        let end = (t + tile_rows).min(hi);
        (t..end)
            .step_by(GEMM_DEPTH)
            .map(move |b| b..(b + GEMM_DEPTH).min(end))
    });
    for block in blocks {
        // The class of every column, and the columns of every class.
        let mut constants: HashMap<u64, usize> = HashMap::new();
        let mut place = Vec::with_capacity(p);
        let mut classes: Vec<Vec<usize>> = Vec::new();
        for (j, col) in cols.iter().enumerate() {
            let next = classes.len();
            let class = if let Some(value) = constant_on(*col, block.start, block.end) {
                let centered = (value - pivots[j]) - mu[j];
                *constants.entry(centered.to_bits()).or_insert(next)
            } else {
                next
            };
            if class == next {
                classes.push(Vec::new());
            }
            classes[class].push(j);
            place.push(class);
        }
        // Adding from class to class costs about a tenth of multiplying.
        let q = classes.len();
        let shared = q * 10 <= p * 9;
        if !shared {
            classes = (0..p).map(|j| vec![j]).collect();
        }
        for (u, class) in classes.iter().enumerate() {
            let j = class[0];
            let dst = &mut buffer.col_as_slice_mut(u)[..block.len()];
            write_centered(cols[j], block.start, pivots[j], mu[j], dst);
        }
        let tile = buffer.as_ref().submatrix(0, 0, block.len(), classes.len());
        if !shared {
            add_cross_products(s, tile);
            continue;
        }
        let mut products = Mat::<f64>::zeros(q, q);
        add_cross_products(&mut products, tile);
        clear_upper_avx_state();
        for (v, class) in classes.iter().enumerate() {
            let last = class[class.len() - 1];
            let below = products.col_as_slice(v);
            for (g, &u) in gathered[..=last].iter_mut().zip(&place) {
                *g = if u <= v { below[u] } else { products[(v, u)] };
            }
            for &j in class {
                let dst = &mut s.col_as_slice_mut(j)[..=j];
                for (d, &g) in dst.iter_mut().zip(&gathered) {
                    *d += g;
                }
            }
        }
    }
    true
}

#[cfg(not(target_arch = "x86_64"))]
fn add_centered_products<'a, C: DesignColumn<'a>>(
    _: &mut Mat<f64>,
    _: &[C],
    _: &[f64],
    _: &[f64],
    _: usize,
    _: usize,
) -> bool {
    false
}

#[inline]
fn tile_rows_for_width(p: usize) -> usize {
    if p == 0 {
        return GRAM_TILE_MAX_ROWS;
    }
    (262_144 / p).clamp(64, GRAM_TILE_MAX_ROWS)
}

#[inline]
fn row_index(rows: Option<&[usize]>, pos: usize) -> usize {
    match rows {
        None => pos,
        Some(r) => r[pos],
    }
}

fn compute_chan_chunk<'a, C: DesignColumn<'a>>(
    cols: &[C],
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
    pivots: &[f64],
    lo: usize,
    hi: usize,
) -> ChunkChanState {
    let p = cols.len();
    let len = hi - lo;
    if len == 0 || p == 0 {
        return ChunkChanState::empty(p);
    }

    let cols: Vec<C> = cols.iter().map(|c| c.within(lo, hi)).collect();
    // Values of columns that are not stored.
    let mut buffer = Vec::new();

    // 1. Compute chunk weight sum and shifted sums over `lo..hi`.
    let mut w_sum = 0.0f64;
    let mut sums = vec![0.0f64; p];
    let mut max_abs = vec![0.0f64; p];

    // A column that is a list of rows, with the pivot 0, needs only those rows: adding the zeros of
    // the others changes nothing, because the sums start at `+0` and never become `-0`.
    match (rows, weights) {
        (None, None) => {
            w_sum = len as f64;
            for j in 0..p {
                let p0 = pivots[j];
                if p0 == 0.0
                    && let Some((rows, values)) = cols[j].listed(lo, hi)
                {
                    let mut lanes = [0.0f64; 4];
                    for_each_listed(rows, values, |row, d| {
                        let i = row - lo;
                        lanes[if i < len / 4 * 4 { i % 4 } else { 0 }] += d;
                        max_abs[j] = max_abs[j].max(d.abs());
                    });
                    sums[j] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
                    continue;
                }
                let slice = cols[j].part(lo, hi, &mut buffer);
                let mut lanes = [0.0f64; 4];
                let mut largest = [0.0f64; 4];
                let (fours, rest) = slice.as_chunks::<4>();
                for four in fours {
                    for k in 0..4 {
                        let d = four[k] - p0;
                        lanes[k] += d;
                        largest[k] = larger(largest[k], d.abs());
                    }
                }
                for v in rest {
                    let d = v - p0;
                    lanes[0] += d;
                    largest[0] = larger(largest[0], d.abs());
                }
                sums[j] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
                max_abs[j] = largest.into_iter().fold(0.0, larger);
            }
        }
        (None, Some(ws)) => {
            let wslice = &ws[lo..hi];
            for &wi in wslice {
                w_sum += wi;
            }
            if w_sum == 0.0 {
                return ChunkChanState::empty(p);
            }
            for j in 0..p {
                let p0 = pivots[j];
                if p0 == 0.0
                    && w_sum.is_finite()
                    && let Some((rows, values)) = cols[j].listed(lo, hi)
                {
                    for_each_listed(rows, values, |row, d| {
                        if ws[row] != 0.0 {
                            sums[j] += ws[row] * d;
                            max_abs[j] = max_abs[j].max(d.abs());
                        }
                    });
                    continue;
                }
                let slice = cols[j].part(lo, hi, &mut buffer);
                let mut acc = 0.0f64;
                let mut ma = 0.0f64;
                for i in 0..len {
                    let wi = wslice[i];
                    if wi != 0.0 {
                        let d = slice[i] - p0;
                        acc += wi * d;
                        ma = ma.max(d.abs());
                    }
                }
                sums[j] = acc;
                max_abs[j] = ma;
            }
        }
        (Some(ridx), None) => {
            w_sum = len as f64;
            let rslice = &ridx[lo..hi];
            for j in 0..p {
                let col = cols[j].whole();
                let p0 = pivots[j];
                let mut acc = 0.0f64;
                let mut ma = 0.0f64;
                for &idx in rslice {
                    let d = col[idx] - p0;
                    acc += d;
                    ma = ma.max(d.abs());
                }
                sums[j] = acc;
                max_abs[j] = ma;
            }
        }
        (Some(ridx), Some(ws)) => {
            let rslice = &ridx[lo..hi];
            for &idx in rslice {
                w_sum += ws[idx];
            }
            if w_sum == 0.0 {
                return ChunkChanState::empty(p);
            }
            for j in 0..p {
                let col = cols[j].whole();
                let p0 = pivots[j];
                let mut acc = 0.0f64;
                let mut ma = 0.0f64;
                for &idx in rslice {
                    let wi = ws[idx];
                    if wi != 0.0 {
                        let d = col[idx] - p0;
                        acc += wi * d;
                        ma = ma.max(d.abs());
                    }
                }
                sums[j] = acc;
                max_abs[j] = ma;
            }
        }
    }

    // Divide directly by `w_sum` rather than multiplying by `1.0 / w_sum`, so subnormal/tiny
    // positive-weight chunks (e.g. `w = 1e-315`) never overflow `1.0 / w_sum` to `inf`.
    let mu: Vec<f64> = sums.iter().map(|&s| s / w_sum).collect();

    // 2. Accumulate chunk centered cross-product `S_b = Z_c' W Z_c`.
    let mut s = vec![0.0f64; p * p];
    if p == 1 {
        let p0 = pivots[0];
        let m0 = mu[0];
        let mut acc = 0.0f64;
        match (rows, weights) {
            (None, None) => {
                for &v in cols[0].part(lo, hi, &mut buffer) {
                    let d = (v - p0) - m0;
                    acc += d * d;
                }
            }
            (None, Some(ws)) => {
                let col = cols[0].part(lo, hi, &mut buffer);
                let wslice = &ws[lo..hi];
                for i in 0..len {
                    let wi = wslice[i];
                    if wi != 0.0 {
                        let d = (col[i] - p0) - m0;
                        acc += wi * d * d;
                    }
                }
            }
            (Some(ridx), None) => {
                let col = cols[0].whole();
                for &idx in &ridx[lo..hi] {
                    let d = (col[idx] - p0) - m0;
                    acc += d * d;
                }
            }
            (Some(ridx), Some(ws)) => {
                let col = cols[0].whole();
                for &idx in &ridx[lo..hi] {
                    let wi = ws[idx];
                    if wi != 0.0 {
                        let d = (col[idx] - p0) - m0;
                        acc += wi * d * d;
                    }
                }
            }
        }
        s[0] = acc;
        return ChunkChanState {
            w_sum,
            mu,
            max_abs,
            s,
        };
    }

    if p <= SMALL_SYRK_MAX_P {
        let tile_cap = SMALL_SYRK_TILE_ROWS.min(len);
        let mut tile_buf = vec![0.0f64; p * tile_cap];
        let mut sqrt_w_buf = if weights.is_some() {
            vec![0.0f64; tile_cap]
        } else {
            Vec::new()
        };
        let mut cursor = lo;
        while cursor < hi {
            let tlen = (hi - cursor).min(tile_cap);
            let t_hi = cursor + tlen;
            if let Some(ws) = weights {
                match rows {
                    None => {
                        for i in 0..tlen {
                            let wi = ws[cursor + i];
                            sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                        }
                    }
                    Some(ridx) => {
                        for i in 0..tlen {
                            let wi = ws[ridx[cursor + i]];
                            sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                        }
                    }
                }
                for j in 0..p {
                    let p0 = pivots[j];
                    let mj = mu[j];
                    let dst = &mut tile_buf[j * tile_cap..j * tile_cap + tlen];
                    match rows {
                        None => {
                            let src = cols[j].part(cursor, t_hi, &mut buffer);
                            for i in 0..tlen {
                                dst[i] = sqrt_w_buf[i] * ((src[i] - p0) - mj);
                            }
                        }
                        Some(ridx) => {
                            let src = cols[j].whole();
                            let rslice = &ridx[cursor..t_hi];
                            for i in 0..tlen {
                                dst[i] = sqrt_w_buf[i] * ((src[rslice[i]] - p0) - mj);
                            }
                        }
                    }
                }
            } else {
                for j in 0..p {
                    let p0 = pivots[j];
                    let mj = mu[j];
                    let dst = &mut tile_buf[j * tile_cap..j * tile_cap + tlen];
                    match rows {
                        None => {
                            write_centered(cols[j], cursor, p0, mj, dst);
                        }
                        Some(ridx) => {
                            let src = cols[j].whole();
                            let rslice = &ridx[cursor..t_hi];
                            for i in 0..tlen {
                                dst[i] = (src[rslice[i]] - p0) - mj;
                            }
                        }
                    }
                }
            }
            accumulate_syrk_upper_direct(&tile_buf, tile_cap, tlen, p, &mut s);
            cursor = t_hi;
        }
        for i in 0..p {
            for j in (i + 1)..p {
                s[j * p + i] = s[i * p + j];
            }
        }
        return ChunkChanState {
            w_sum,
            mu,
            max_abs,
            s,
        };
    }

    // L2-tiled `faer` upper-triangular SYRK (`tile' * tile`) for wide designs (`p > SMALL_SYRK_MAX_P`).
    let tile_cap = tile_rows_for_width(p).min(len);
    let mut tile = Mat::<f64>::zeros(tile_cap, p);
    let mut s_mat = Mat::<f64>::zeros(p, p);
    let mut sqrt_w_buf = if weights.is_some() {
        vec![0.0f64; tile_cap]
    } else {
        Vec::new()
    };

    let done = weights.is_none()
        && rows.is_none()
        && add_centered_products(&mut s_mat, &cols, pivots, &mu, lo, hi);
    let mut cursor = if done { hi } else { lo };
    while cursor < hi {
        let tlen = (hi - cursor).min(tile_cap);
        let t_hi = cursor + tlen;
        if let Some(ws) = weights {
            match rows {
                None => {
                    for i in 0..tlen {
                        let wi = ws[cursor + i];
                        sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                    }
                }
                Some(ridx) => {
                    for i in 0..tlen {
                        let wi = ws[ridx[cursor + i]];
                        sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                    }
                }
            }
            for j in 0..p {
                let p0 = pivots[j];
                let mj = mu[j];
                let dst = tile.col_as_slice_mut(j);
                match rows {
                    None => {
                        let src = cols[j].part(cursor, t_hi, &mut buffer);
                        for i in 0..tlen {
                            dst[i] = sqrt_w_buf[i] * ((src[i] - p0) - mj);
                        }
                    }
                    Some(ridx) => {
                        let src = cols[j].whole();
                        let rslice = &ridx[cursor..t_hi];
                        for i in 0..tlen {
                            dst[i] = sqrt_w_buf[i] * ((src[rslice[i]] - p0) - mj);
                        }
                    }
                }
            }
        } else {
            for j in 0..p {
                let p0 = pivots[j];
                let mj = mu[j];
                let dst = tile.col_as_slice_mut(j);
                match rows {
                    None => {
                        write_centered(cols[j], cursor, p0, mj, &mut dst[..tlen]);
                    }
                    Some(ridx) => {
                        let src = cols[j].whole();
                        let rslice = &ridx[cursor..t_hi];
                        for i in 0..tlen {
                            dst[i] = (src[rslice[i]] - p0) - mj;
                        }
                    }
                }
            }
        }

        add_cross_products(&mut s_mat, tile.as_ref().subrows(0, tlen));
        cursor = t_hi;
    }
    clear_upper_avx_state();

    for i in 0..p {
        for j in i..p {
            let v = s_mat[(i, j)];
            s[i * p + j] = v;
            s[j * p + i] = v;
        }
    }

    ChunkChanState {
        w_sum,
        mu,
        max_abs,
        s,
    }
}

/// Deterministic pairwise binary-tree reduction over fixed-chunk Chan summaries.
fn reduce_chan_tree(mut chunks: Vec<ChunkChanState>, p: usize) -> ChunkChanState {
    if chunks.is_empty() {
        return ChunkChanState::empty(p);
    }
    while chunks.len() > 1 {
        let mut next = Vec::with_capacity(chunks.len().div_ceil(2));
        let mut it = chunks.into_iter();
        while let Some(a) = it.next() {
            if let Some(b) = it.next() {
                next.push(ChunkChanState::merge(a, b, p));
            } else {
                next.push(a);
            }
        }
        chunks = next;
    }
    chunks.pop().expect("non-empty chunks")
}

fn stream_centered_gram_with_pivots<'a, C: DesignColumn<'a>>(
    cols: &[C],
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
    pivots: Vec<f64>,
    threads: usize,
    cancel: &CancelToken,
) -> Result<CenteredGram, SessionError> {
    let p = cols.len();
    let n_rows = match rows {
        Some(r) => r.len(),
        None => cols.first().map_or(0, |c| c.n_rows()),
    };
    let n_chunks = n_rows.div_ceil(CHUNK_SIZE);
    let run_serial = || -> Result<Vec<ChunkChanState>, SessionError> {
        let mut out = Vec::with_capacity(n_chunks);
        for chunk_idx in 0..n_chunks {
            if cancel.is_cancelled() {
                return Err(SessionError::interrupted());
            }
            let lo = chunk_idx * CHUNK_SIZE;
            let hi = (lo + CHUNK_SIZE).min(n_rows);
            out.push(compute_chan_chunk(cols, rows, weights, &pivots, lo, hi));
        }
        Ok(out)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let chunk_states = if threads > 1 && n_rows >= PARALLEL_OLS_ROW_THRESHOLD && n_chunks > 1 {
        use rayon::prelude::*;
        let par_opt = try_run_in_pool(threads, || {
            (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    if cancel.is_cancelled() {
                        return Err(SessionError::interrupted());
                    }
                    let lo = chunk_idx * CHUNK_SIZE;
                    let hi = (lo + CHUNK_SIZE).min(n_rows);
                    Ok(compute_chan_chunk(cols, rows, weights, &pivots, lo, hi))
                })
                .collect::<Result<Vec<ChunkChanState>, SessionError>>()
        });
        match par_opt {
            Some(res) => res?,
            None => run_serial()?,
        }
    } else {
        run_serial()?
    };

    #[cfg(target_arch = "wasm32")]
    let chunk_states = {
        let _ = threads;
        run_serial()?
    };

    if cancel.is_cancelled() {
        return Err(SessionError::interrupted());
    }

    let merged = reduce_chan_tree(chunk_states, p);
    let means: Vec<f64> = pivots
        .iter()
        .zip(&merged.mu)
        .map(|(&p0, &m)| p0 + m)
        .collect();
    Ok(CenteredGram {
        w_sum: merged.w_sum,
        pivots,
        shifted_means: merged.mu,
        means,
        max_abs_dev: merged.max_abs,
        gram: merged.s,
    })
}

/// Choose a deterministic representative pivot row: row 0 when unweighted, or the highest-weight
/// positive row (tie-broken by smallest position) when weighted so a tiny-weight extreme outlier at
/// row 0 never wipes out finite variation through pivot subtraction.
fn choose_centered_pivot_row(
    n_rows: usize,
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
) -> usize {
    let Some(ws) = weights else {
        return row_index(rows, 0);
    };
    let mut best_pos = 0usize;
    let mut best_w = 0.0f64;
    for pos in 0..n_rows {
        let wi = ws[row_index(rows, pos)];
        if wi > best_w {
            best_w = wi;
            best_pos = pos;
        }
    }
    row_index(rows, best_pos)
}

/// Single-pass shift-invariant streaming centered Gram accumulator (`Z_c' W Z_c`).
///
/// When `rows` is `Some(indices)`, `weights` is indexed by `indices[pos]` (matching
/// `ml_common::screen_collinear`); when `rows` is `None`, `weights` is indexed by `pos` in
/// `0..n_rows`.
pub(crate) fn stream_centered_gram<'a, C: DesignColumn<'a>>(
    cols: &[C],
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
    threads: usize,
    cancel: &CancelToken,
) -> Result<CenteredGram, SessionError> {
    let p = cols.len();
    let n_rows = match rows {
        Some(r) => r.len(),
        None => cols.first().map_or(0, |c| c.n_rows()),
    };
    if n_rows == 0 || p == 0 {
        return Ok(CenteredGram {
            w_sum: 0.0,
            pivots: vec![0.0; p],
            shifted_means: vec![0.0; p],
            means: vec![0.0; p],
            max_abs_dev: vec![0.0; p],
            gram: vec![0.0; p * p],
        });
    }

    let pivot_row = choose_centered_pivot_row(n_rows, rows, weights);
    let pivots: Vec<f64> = cols.iter().map(|c| c.at(pivot_row)).collect();
    let cg = stream_centered_gram_with_pivots(cols, rows, weights, pivots, threads, cancel)?;

    // Defense-in-depth: if any column's pivot was an extreme outlier that nearly canceled with its
    // shifted mean (`|shifted_mean| > 0.95 * |pivot|` while its apparent SD is tiny relative to
    // `|pivot|`), re-anchor at the recovered mean (or `0.0`) and stream once more so original-scale
    // variation is preserved with full 53-bit precision.
    if cg.w_sum > 0.0 && cg.w_sum.is_finite() {
        let mut need_retry = false;
        let mut refined_pivots = cg.pivots.clone();
        for (j, refined_pivot) in refined_pivots.iter_mut().enumerate() {
            let p0 = cg.pivots[j];
            let sm = cg.shifted_means[j];
            if p0 != 0.0 && p0.is_finite() && sm.is_finite() && sm.abs() > 0.95 * p0.abs() {
                let diag = cg.gram[j * p + j];
                let apparent_sd = if diag.is_finite() && diag >= 0.0 {
                    (diag / cg.w_sum).sqrt()
                } else {
                    0.0
                };
                if !diag.is_finite() || apparent_sd < 1e-2 * p0.abs() {
                    need_retry = true;
                    let m = cg.means[j];
                    *refined_pivot = if m.is_finite() { m } else { 0.0 };
                }
            }
        }
        if need_retry {
            return stream_centered_gram_with_pivots(
                cols,
                rows,
                weights,
                refined_pivots,
                threads,
                cancel,
            );
        }
    }

    Ok(cg)
}

/// The larger number, `a` if `b` is missing. Unlike `f64::max` it is a single instruction.
#[inline(always)]
fn larger(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// The largest `|x - from|`, or `start` if that is larger. NaN does not count.
///
/// Which number is the largest does not depend on the order, so eight searches run side by side.
#[inline]
pub(crate) fn largest_distance(values: &[f64], from: f64, start: f64) -> f64 {
    let mut largest = [start; 8];
    let (blocks, rest) = values.as_chunks::<8>();
    for block in blocks {
        for (largest, x) in largest.iter_mut().zip(block) {
            *largest = larger(*largest, (x - from).abs());
        }
    }
    let largest = largest.into_iter().fold(start, larger);
    rest.iter()
        .fold(largest, |most, x| larger(most, (x - from).abs()))
}

/// `out[i] = roots[i] * values[i]`, and the largest absolute value among those
/// whose root is not zero, or `start`.
#[inline]
fn weighted_copy(roots: &[f64], values: &[f64], out: &mut [f64], start: f64) -> f64 {
    let mut largest = [start; 8];
    let blocks = roots.chunks(8).zip(values.chunks(8));
    for ((roots, values), out) in blocks.zip(out.chunks_mut(8)) {
        let rows = roots.iter().zip(values).zip(out);
        for (largest, ((&root, &v), out)) in largest.iter_mut().zip(rows) {
            *largest = larger(*largest, if root != 0.0 { v.abs() } else { 0.0 });
            *out = root * v;
        }
    }
    largest.into_iter().fold(start, larger)
}

fn compute_uncentered_chunk<'a, C: DesignColumn<'a>>(
    cols: &[C],
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
    lo: usize,
    hi: usize,
) -> (Vec<f64>, Vec<f64>) {
    let p = cols.len();
    let len = hi - lo;
    let mut max_abs = vec![0.0f64; p];
    let mut s = vec![0.0f64; p * p];
    if len == 0 || p == 0 {
        return (max_abs, s);
    }
    let cols: Vec<C> = cols.iter().map(|c| c.within(lo, hi)).collect();
    let mut buffer = Vec::new();

    if p == 1 {
        let mut acc = 0.0f64;
        let mut ma = 0.0f64;
        match (rows, weights) {
            (None, None) => {
                for &v in cols[0].part(lo, hi, &mut buffer) {
                    ma = ma.max(v.abs());
                    acc += v * v;
                }
            }
            (None, Some(ws)) => {
                let col = cols[0].part(lo, hi, &mut buffer);
                let wslice = &ws[lo..hi];
                for i in 0..len {
                    let wi = wslice[i];
                    if wi != 0.0 {
                        let v = col[i];
                        ma = ma.max(v.abs());
                        acc += wi * v * v;
                    }
                }
            }
            (Some(ridx), None) => {
                let col = cols[0].whole();
                for &idx in &ridx[lo..hi] {
                    let v = col[idx];
                    ma = ma.max(v.abs());
                    acc += v * v;
                }
            }
            (Some(ridx), Some(ws)) => {
                let col = cols[0].whole();
                for &idx in &ridx[lo..hi] {
                    let wi = ws[idx];
                    if wi != 0.0 {
                        let v = col[idx];
                        ma = ma.max(v.abs());
                        acc += wi * v * v;
                    }
                }
            }
        }
        max_abs[0] = ma;
        s[0] = acc;
        return (max_abs, s);
    }

    if p <= SMALL_SYRK_MAX_P {
        let tile_cap = SMALL_SYRK_TILE_ROWS.min(len);
        let mut tile_buf = vec![0.0f64; p * tile_cap];
        let mut sqrt_w_buf = if weights.is_some() {
            vec![0.0f64; tile_cap]
        } else {
            Vec::new()
        };
        let mut cursor = lo;
        while cursor < hi {
            let tlen = (hi - cursor).min(tile_cap);
            let t_hi = cursor + tlen;
            if let Some(ws) = weights {
                match rows {
                    None => {
                        for i in 0..tlen {
                            let wi = ws[cursor + i];
                            sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                        }
                    }
                    Some(ridx) => {
                        for i in 0..tlen {
                            let wi = ws[ridx[cursor + i]];
                            sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                        }
                    }
                }
                for j in 0..p {
                    let dst = &mut tile_buf[j * tile_cap..j * tile_cap + tlen];
                    let mut ma = max_abs[j];
                    match rows {
                        None => {
                            let src = cols[j].part(cursor, t_hi, &mut buffer);
                            ma = weighted_copy(&sqrt_w_buf[..tlen], src, dst, ma);
                        }
                        Some(ridx) => {
                            let src = cols[j].whole();
                            let rslice = &ridx[cursor..t_hi];
                            for i in 0..tlen {
                                let sw = sqrt_w_buf[i];
                                let v = src[rslice[i]];
                                if sw != 0.0 {
                                    ma = ma.max(v.abs());
                                }
                                dst[i] = sw * v;
                            }
                        }
                    }
                    max_abs[j] = ma;
                }
            } else {
                for j in 0..p {
                    let dst = &mut tile_buf[j * tile_cap..j * tile_cap + tlen];
                    let mut ma = max_abs[j];
                    match rows {
                        None => {
                            let src = cols[j].part(cursor, t_hi, &mut buffer);
                            dst[..tlen].copy_from_slice(src);
                            ma = largest_distance(src, 0.0, ma);
                        }
                        Some(ridx) => {
                            let src = cols[j].whole();
                            let rslice = &ridx[cursor..t_hi];
                            for i in 0..tlen {
                                let v = src[rslice[i]];
                                ma = ma.max(v.abs());
                                dst[i] = v;
                            }
                        }
                    }
                    max_abs[j] = ma;
                }
            }
            accumulate_syrk_upper_direct(&tile_buf, tile_cap, tlen, p, &mut s);
            cursor = t_hi;
        }
        for i in 0..p {
            for j in (i + 1)..p {
                s[j * p + i] = s[i * p + j];
            }
        }
        return (max_abs, s);
    }

    let tile_cap = tile_rows_for_width(p).min(len);
    let mut tile = Mat::<f64>::zeros(tile_cap, p);
    let mut s_mat = Mat::<f64>::zeros(p, p);
    let mut sqrt_w_buf = if weights.is_some() {
        vec![0.0f64; tile_cap]
    } else {
        Vec::new()
    };

    let mut cursor = lo;
    while cursor < hi {
        let tlen = (hi - cursor).min(tile_cap);
        let t_hi = cursor + tlen;
        if let Some(ws) = weights {
            match rows {
                None => {
                    for i in 0..tlen {
                        let wi = ws[cursor + i];
                        sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                    }
                }
                Some(ridx) => {
                    for i in 0..tlen {
                        let wi = ws[ridx[cursor + i]];
                        sqrt_w_buf[i] = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                    }
                }
            }
            for j in 0..p {
                let dst = tile.col_as_slice_mut(j);
                let mut ma = max_abs[j];
                match rows {
                    None => {
                        let src = cols[j].part(cursor, t_hi, &mut buffer);
                        ma = weighted_copy(&sqrt_w_buf[..tlen], src, dst, ma);
                    }
                    Some(ridx) => {
                        let src = cols[j].whole();
                        let rslice = &ridx[cursor..t_hi];
                        for i in 0..tlen {
                            let sw = sqrt_w_buf[i];
                            let v = src[rslice[i]];
                            if sw != 0.0 {
                                ma = ma.max(v.abs());
                            }
                            dst[i] = sw * v;
                        }
                    }
                }
                max_abs[j] = ma;
            }
        } else {
            for j in 0..p {
                let dst = tile.col_as_slice_mut(j);
                let mut ma = max_abs[j];
                match rows {
                    None => {
                        let src = cols[j].part(cursor, t_hi, &mut buffer);
                        dst[..tlen].copy_from_slice(src);
                        ma = largest_distance(src, 0.0, ma);
                    }
                    Some(ridx) => {
                        let src = cols[j].whole();
                        let rslice = &ridx[cursor..t_hi];
                        for i in 0..tlen {
                            let v = src[rslice[i]];
                            ma = ma.max(v.abs());
                            dst[i] = v;
                        }
                    }
                }
                max_abs[j] = ma;
            }
        }

        let sub = tile.as_ref().subrows(0, tlen);
        add_cross_products(&mut s_mat, sub);
        cursor = t_hi;
    }
    clear_upper_avx_state();

    for i in 0..p {
        for j in i..p {
            let v = s_mat[(i, j)];
            s[i * p + j] = v;
            s[j * p + i] = v;
        }
    }
    (max_abs, s)
}

/// Deterministic pairwise tree sum over uncentered chunk Gram matrices.
fn reduce_uncentered_tree(mut chunks: Vec<(Vec<f64>, Vec<f64>)>, p: usize) -> UncenteredGram {
    if chunks.is_empty() {
        return UncenteredGram {
            max_abs: vec![0.0; p],
            gram: vec![0.0; p * p],
        };
    }
    while chunks.len() > 1 {
        let mut next = Vec::with_capacity(chunks.len().div_ceil(2));
        let mut it = chunks.into_iter();
        while let Some((mut ma_a, mut sa)) = it.next() {
            if let Some((ma_b, sb)) = it.next() {
                for j in 0..p {
                    if ma_b[j] > ma_a[j] {
                        ma_a[j] = ma_b[j];
                    }
                }
                for idx in 0..sa.len() {
                    sa[idx] += sb[idx];
                }
                next.push((ma_a, sa));
            } else {
                next.push((ma_a, sa));
            }
        }
        chunks = next;
    }
    let (max_abs, gram) = chunks.pop().expect("non-empty chunks");
    UncenteredGram { max_abs, gram }
}

/// Single-pass streaming uncentered Gram accumulator (`Z' W Z`).
pub(crate) fn stream_uncentered_gram<'a, C: DesignColumn<'a>>(
    cols: &[C],
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
    threads: usize,
    cancel: &CancelToken,
) -> Result<UncenteredGram, SessionError> {
    let p = cols.len();
    let n_rows = match rows {
        Some(r) => r.len(),
        None => cols.first().map_or(0, |c| c.n_rows()),
    };
    if n_rows == 0 || p == 0 {
        return Ok(UncenteredGram {
            max_abs: vec![0.0; p],
            gram: vec![0.0; p * p],
        });
    }

    type UncenteredChunk = (Vec<f64>, Vec<f64>);
    let n_chunks = n_rows.div_ceil(CHUNK_SIZE);
    let run_serial = || -> Result<Vec<UncenteredChunk>, SessionError> {
        let mut out = Vec::with_capacity(n_chunks);
        for chunk_idx in 0..n_chunks {
            if cancel.is_cancelled() {
                return Err(SessionError::interrupted());
            }
            let lo = chunk_idx * CHUNK_SIZE;
            let hi = (lo + CHUNK_SIZE).min(n_rows);
            out.push(compute_uncentered_chunk(cols, rows, weights, lo, hi));
        }
        Ok(out)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let chunk_states = if threads > 1 && n_rows >= PARALLEL_OLS_ROW_THRESHOLD && n_chunks > 1 {
        use rayon::prelude::*;
        let par_opt = try_run_in_pool(threads, || {
            (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    if cancel.is_cancelled() {
                        return Err(SessionError::interrupted());
                    }
                    let lo = chunk_idx * CHUNK_SIZE;
                    let hi = (lo + CHUNK_SIZE).min(n_rows);
                    Ok(compute_uncentered_chunk(cols, rows, weights, lo, hi))
                })
                .collect::<Result<Vec<UncenteredChunk>, SessionError>>()
        });
        match par_opt {
            Some(res) => res?,
            None => run_serial()?,
        }
    } else {
        run_serial()?
    };

    #[cfg(target_arch = "wasm32")]
    let chunk_states = {
        let _ = threads;
        run_serial()?
    };

    if cancel.is_cancelled() {
        return Err(SessionError::interrupted());
    }

    Ok(reduce_uncentered_tree(chunk_states, p))
}

#[derive(Clone, Copy)]
enum TsqrWeight<'a> {
    None,
    Weights(&'a [f64]),
    SqrtWeights(&'a [f64]),
}

/// Build a single TSQR block `A_chunk` (`len × p_total`) directly from borrowed slices (optionally
/// prepending an implicit constant `1.0` column when `include_ones` is true, and applying
/// `(col[i] - pivot[j]) - shifted_mean[j]` and weights) and return its upper triangular thin `R`
/// factor (`min(len, p_total) × p_total`).
#[allow(clippy::too_many_arguments)]
fn build_and_qr_chunk<'a, C: DesignColumn<'a>>(
    cols: &[C],
    include_ones: bool,
    rows: Option<&[usize]>,
    pivots: Option<&[f64]>,
    shifted_means: Option<&[f64]>,
    weight: TsqrWeight<'_>,
    lo: usize,
    hi: usize,
) -> Mat<f64> {
    let p_cols = cols.len();
    let offset = usize::from(include_ones);
    let p = offset + p_cols;
    let len = hi - lo;
    let mut block = Mat::<f64>::zeros(len, p);
    if include_ones {
        let dst = block.col_as_slice_mut(0);
        match (rows, weight) {
            (_, TsqrWeight::None) => dst.fill(1.0),
            (None, TsqrWeight::Weights(ws)) => {
                for (d, &wi) in dst.iter_mut().zip(&ws[lo..hi]) {
                    *d = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                }
            }
            (Some(ridx), TsqrWeight::Weights(ws)) => {
                for (d, &idx) in dst.iter_mut().zip(&ridx[lo..hi]) {
                    let wi = ws[idx];
                    *d = if wi > 0.0 { wi.sqrt() } else { 0.0 };
                }
            }
            (None, TsqrWeight::SqrtWeights(sws)) => {
                dst.copy_from_slice(&sws[lo..hi]);
            }
            (Some(ridx), TsqrWeight::SqrtWeights(sws)) => {
                for (d, &idx) in dst.iter_mut().zip(&ridx[lo..hi]) {
                    *d = sws[idx];
                }
            }
        }
    }
    let mut buffer = Vec::new();
    for j in 0..p_cols {
        let p0 = pivots.map_or(0.0, |ps| ps[j]);
        let mj = shifted_means.map_or(0.0, |ms| ms[j]);
        let dst = block.col_as_slice_mut(offset + j);
        match (rows, weight) {
            (None, TsqrWeight::None) => {
                let src = cols[j].part(lo, hi, &mut buffer);
                if pivots.is_some() {
                    for i in 0..len {
                        dst[i] = (src[i] - p0) - mj;
                    }
                } else {
                    dst.copy_from_slice(src);
                }
            }
            (None, TsqrWeight::Weights(ws)) => {
                let src = cols[j].part(lo, hi, &mut buffer);
                let wslice = &ws[lo..hi];
                if pivots.is_some() {
                    for i in 0..len {
                        let wi = wslice[i];
                        dst[i] = if wi > 0.0 {
                            wi.sqrt() * ((src[i] - p0) - mj)
                        } else {
                            0.0
                        };
                    }
                } else {
                    for i in 0..len {
                        let wi = wslice[i];
                        dst[i] = if wi > 0.0 { wi.sqrt() * src[i] } else { 0.0 };
                    }
                }
            }
            (None, TsqrWeight::SqrtWeights(sws)) => {
                let src = cols[j].part(lo, hi, &mut buffer);
                let swslice = &sws[lo..hi];
                if pivots.is_some() {
                    for i in 0..len {
                        dst[i] = swslice[i] * ((src[i] - p0) - mj);
                    }
                } else {
                    for i in 0..len {
                        dst[i] = swslice[i] * src[i];
                    }
                }
            }
            (Some(ridx), TsqrWeight::None) => {
                let col = cols[j].whole();
                let rslice = &ridx[lo..hi];
                if pivots.is_some() {
                    for i in 0..len {
                        dst[i] = (col[rslice[i]] - p0) - mj;
                    }
                } else {
                    for i in 0..len {
                        dst[i] = col[rslice[i]];
                    }
                }
            }
            (Some(ridx), TsqrWeight::Weights(ws)) => {
                let col = cols[j].whole();
                let rslice = &ridx[lo..hi];
                if pivots.is_some() {
                    for i in 0..len {
                        let idx = rslice[i];
                        let wi = ws[idx];
                        dst[i] = if wi > 0.0 {
                            wi.sqrt() * ((col[idx] - p0) - mj)
                        } else {
                            0.0
                        };
                    }
                } else {
                    for i in 0..len {
                        let idx = rslice[i];
                        let wi = ws[idx];
                        dst[i] = if wi > 0.0 { wi.sqrt() * col[idx] } else { 0.0 };
                    }
                }
            }
            (Some(ridx), TsqrWeight::SqrtWeights(sws)) => {
                let col = cols[j].whole();
                let rslice = &ridx[lo..hi];
                if pivots.is_some() {
                    for i in 0..len {
                        let idx = rslice[i];
                        dst[i] = sws[idx] * ((col[idx] - p0) - mj);
                    }
                } else {
                    for i in 0..len {
                        let idx = rslice[i];
                        dst[i] = sws[idx] * col[idx];
                    }
                }
            }
        }
    }
    if len <= p {
        block
    } else {
        let r = dense::qr_factor(block.as_ref());
        clear_upper_avx_state();
        r
    }
}

/// Reduce a list of `R_b` blocks (`<= p` rows each) in deterministic fixed fan-in groups to a
/// single `min(n_rows, p) × p` upper-triangular Householder `R_all` factor.
fn reduce_tsqr_tree(mut blocks: Vec<Mat<f64>>, p: usize) -> Mat<f64> {
    if blocks.is_empty() {
        return Mat::<f64>::zeros(0, p);
    }
    while blocks.len() > 1 {
        let mut next = Vec::with_capacity(blocks.len().div_ceil(TSQR_TREE_FANIN));
        let mut iter = blocks.into_iter();
        loop {
            let mut group = Vec::with_capacity(TSQR_TREE_FANIN);
            let mut total_rows = 0usize;
            for _ in 0..TSQR_TREE_FANIN {
                if let Some(m) = iter.next() {
                    total_rows += m.nrows();
                    group.push(m);
                } else {
                    break;
                }
            }
            if group.is_empty() {
                break;
            }
            if group.len() == 1 {
                next.push(group.pop().expect("single block"));
                continue;
            }
            let mut stacked = Mat::<f64>::zeros(total_rows, p);
            let mut cursor = 0usize;
            for b in &group {
                let nr = b.nrows();
                for j in 0..p {
                    let src = b.col_as_slice(j);
                    let dst = &mut stacked.col_as_slice_mut(j)[cursor..cursor + nr];
                    dst.copy_from_slice(src);
                }
                cursor += nr;
            }
            if total_rows <= p {
                next.push(stacked);
            } else {
                let r = dense::qr_factor(stacked.as_ref());
                clear_upper_avx_state();
                next.push(r);
            }
        }
        blocks = next;
    }
    blocks.pop().expect("single final R")
}

/// Cache-resident deterministic chunked TSQR factorization returning `R_all` (`min(n_rows, p) × p`)
/// with `R_all' R_all = A' A` to Householder backward stability.
///
/// Works identically at both `threads == 1` (serial cache-resident chunk loop) and `threads > 1`
/// (parallel chunk QR inside `try_run_in_pool` + deterministic tree reduction -> bit-identical).
pub(crate) fn chunked_tsqr_factor<'a, C: DesignColumn<'a>>(
    cols: &[C],
    rows: Option<&[usize]>,
    pivots: Option<&[f64]>,
    shifted_means: Option<&[f64]>,
    weights: Option<&[f64]>,
    threads: usize,
    cancel: &CancelToken,
) -> Result<Mat<f64>, SessionError> {
    let n_rows = match rows {
        Some(r) => r.len(),
        None => cols.first().map_or(0, |c| c.n_rows()),
    };
    let w = weights.map_or(TsqrWeight::None, TsqrWeight::Weights);
    chunked_tsqr_factor_inner(
        cols,
        false,
        n_rows,
        rows,
        pivots,
        shifted_means,
        w,
        threads,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn chunked_tsqr_factor_inner<'a, C: DesignColumn<'a>>(
    cols: &[C],
    include_ones: bool,
    n_rows: usize,
    rows: Option<&[usize]>,
    pivots: Option<&[f64]>,
    shifted_means: Option<&[f64]>,
    weight: TsqrWeight<'_>,
    threads: usize,
    cancel: &CancelToken,
) -> Result<Mat<f64>, SessionError> {
    let p = usize::from(include_ones) + cols.len();
    if n_rows == 0 || p == 0 {
        return Ok(Mat::<f64>::zeros(0, p));
    }

    let block_rows = CHUNK_SIZE.max(4 * p);
    let n_chunks = n_rows.div_ceil(block_rows);

    let run_serial = || -> Result<Vec<Mat<f64>>, SessionError> {
        let mut blocks = Vec::with_capacity(n_chunks);
        for chunk_idx in 0..n_chunks {
            if cancel.is_cancelled() {
                return Err(SessionError::interrupted());
            }
            let lo = chunk_idx * block_rows;
            let hi = (lo + block_rows).min(n_rows);
            blocks.push(build_and_qr_chunk(
                cols,
                include_ones,
                rows,
                pivots,
                shifted_means,
                weight,
                lo,
                hi,
            ));
        }
        Ok(blocks)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let blocks = if threads > 1 && n_chunks > 1 && n_rows >= PARALLEL_OLS_ROW_THRESHOLD {
        use rayon::prelude::*;
        let par_opt = try_run_in_pool(threads, || {
            (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    if cancel.is_cancelled() {
                        return Err(SessionError::interrupted());
                    }
                    let lo = chunk_idx * block_rows;
                    let hi = (lo + block_rows).min(n_rows);
                    Ok(build_and_qr_chunk(
                        cols,
                        include_ones,
                        rows,
                        pivots,
                        shifted_means,
                        weight,
                        lo,
                        hi,
                    ))
                })
                .collect::<Result<Vec<Mat<f64>>, SessionError>>()
        });
        match par_opt {
            Some(res) => res?,
            None => run_serial()?,
        }
    } else {
        run_serial()?
    };

    #[cfg(target_arch = "wasm32")]
    let blocks = {
        let _ = threads;
        run_serial()?
    };

    if cancel.is_cancelled() {
        return Err(SessionError::interrupted());
    }

    Ok(reduce_tsqr_tree(blocks, p))
}

/// Orthogonally compress `[ones?, cols...]` weighted by `sqrt_w` via a single cache-resident
/// chunked TSQR pass into tiny `r_rows`-length column vectors (`r_rows <= cols.len() + include_ones`)
/// plus unit `sqrt_w`. Any downstream inner-product / Gram-Schmidt / residual-norm query on the
/// compressed columns is mathematically identical to running on the full `N`-row vectors.
pub(crate) type TsqrProjectedColumns = (Option<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>);

pub(crate) fn project_columns_via_tsqr(
    cols: &[&[f64]],
    include_ones: bool,
    sqrt_w: &[f64],
    threads: usize,
    cancel: &CancelToken,
) -> Result<TsqrProjectedColumns, SessionError> {
    let n_rows = sqrt_w.len();
    let all_unit = sqrt_w.iter().all(|&sw| sw == 1.0);
    let weight = if all_unit {
        TsqrWeight::None
    } else {
        TsqrWeight::SqrtWeights(sqrt_w)
    };
    let r_all = chunked_tsqr_factor_inner(
        cols,
        include_ones,
        n_rows,
        None,
        None,
        None,
        weight,
        threads,
        cancel,
    )?;
    let nr = r_all.nrows();
    let offset = usize::from(include_ones);
    let ones_col = if include_ones {
        Some((0..nr).map(|i| r_all[(i, 0)]).collect())
    } else {
        None
    };
    let mut out_cols = Vec::with_capacity(cols.len());
    for j in 0..cols.len() {
        out_cols.push((0..nr).map(|i| r_all[(i, offset + j)]).collect());
    }
    Ok((ones_col, out_cols, vec![1.0; nr]))
}

/// Invert an upper-triangular `k × k` matrix `R` stored row-major (`r[i * k + j]` for `i <= j`).
/// Returns `None` if any diagonal entry is zero or non-finite.
pub(crate) fn invert_upper_triangular_row_major(r: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut inv = vec![0.0f64; k * k];
    // From the last row up: row `i` needs only the finished rows below it.
    for i in (0..k).rev() {
        let d_i = r[i * k + i];
        if d_i == 0.0 || !d_i.is_finite() {
            return None;
        }
        let (above, below) = inv.split_at_mut((i + 1) * k);
        let row_i = &mut above[i * k..];
        for (t, row_t) in (i + 1..k).zip(below.chunks_exact(k)) {
            add_scaled(&mut row_i[t..], r[i * k + t], &row_t[t..]);
        }
        for v in &mut row_i[i + 1..] {
            *v = -*v / d_i;
            if !v.is_finite() {
                return None;
            }
        }
        row_i[i] = 1.0 / d_i;
    }
    Some(inv)
}

/// Compute `||R_scaled||_inf * ||R_scaled^{-1}||_inf` where `R_scaled[:, j] = R[:, j] / col_norms[j]`.
fn scaled_upper_triangular_cond_inf(r: &[f64], col_norms: &[f64], k: usize) -> Option<f64> {
    if k == 0 {
        return Some(1.0);
    }
    let mut r_sc = vec![0.0f64; k * k];
    let mut norm_r = 0.0f64;
    for i in 0..k {
        let mut row_sum = 0.0f64;
        for j in i..k {
            let scale = col_norms[j];
            if scale <= 0.0 || !scale.is_finite() {
                return None;
            }
            let v = r[i * k + j] / scale;
            if !v.is_finite() {
                return None;
            }
            r_sc[i * k + j] = v;
            row_sum += v.abs();
        }
        norm_r = norm_r.max(row_sum);
    }
    let inv = invert_upper_triangular_row_major(&r_sc, k)?;
    let mut norm_inv = 0.0f64;
    for i in 0..k {
        let mut row_sum = 0.0f64;
        for j in i..k {
            row_sum += inv[i * k + j].abs();
        }
        norm_inv = norm_inv.max(row_sum);
    }
    let cond = norm_r * norm_inv;
    cond.is_finite().then_some(cond)
}

/// Attempt pivoted Cholesky collinearity screening + symmetric OLS solve on the tiny `m × m`
/// Gram matrix `G` (`g_aug` is `(m+1) × (m+1)` with `y` in the last row/column).
///
/// Returns `None` whenever ANY condition, boundary, near-tie, or scale guard trips so the caller
/// automatically falls back to [`chunked_tsqr_factor`].
#[allow(clippy::type_complexity)]
fn try_gram_ols_pivoted(
    candidates: &[usize],
    g_aug: &[f64],
    max_abs: &[f64],
    rel_norm_tol: f64,
    sequential: bool,
) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Mat<f64>, Option<f64>)> {
    let m = candidates.len();
    let p = m + 1;

    // Check finiteness of the full augmented Gram matrix and guard against extreme-scale underflow.
    if g_aug.iter().any(|v| !v.is_finite()) {
        return None;
    }
    for j in 0..p {
        let diag = g_aug[j * p + j];
        if diag < 0.0 || (diag == 0.0 && max_abs[j] > 0.0) {
            return None;
        }
    }
    let tss = g_aug[m * p + m];

    let mut dropped = Vec::new();
    let mut active: Vec<usize> = Vec::with_capacity(m);
    let mut orig_sq = vec![0.0f64; m];
    let mut orig_norm = vec![0.0f64; m];
    let mut rem_sq = vec![0.0f64; m];

    for j in 0..m {
        let d = g_aug[j * p + j];
        orig_sq[j] = d;
        rem_sq[j] = d;
        orig_norm[j] = d.sqrt();
        if d == 0.0 {
            dropped.push(candidates[j]);
        } else {
            active.push(j);
        }
    }

    let tol_sq = rel_norm_tol * rel_norm_tol;
    // Wide guard band around `tol_sq`: if any column's squared relative residual falls inside it,
    // upgrade to TSQR for full Householder precision!
    let guard_lo_sq = tol_sq * 1e-2;
    let guard_hi_sq = 1e-6;

    let mut piv_order: Vec<usize> = Vec::with_capacity(active.len());
    // Pivoted Cholesky factor `R` stored as rows `r_rows[k][slot]` for `k = 0..piv_order.len()`,
    // `slot = 0..m`.
    let mut r_rows: Vec<Vec<f64>> = Vec::with_capacity(active.len());
    let mut dots = vec![0.0f64; m];

    while !active.is_empty() {
        let mut live: Vec<(usize, f64)> = Vec::with_capacity(active.len());
        for &slot in &active {
            let rsq = rem_sq[slot];
            let osq = orig_sq[slot];
            if rsq < -1e-13 * osq {
                return None;
            }
            let rsq_clamped = rsq.max(0.0);
            let ratio_sq = rsq_clamped / osq;
            if ratio_sq >= guard_lo_sq && ratio_sq <= guard_hi_sq {
                // Near the collinearity boundary: defer to TSQR.
                return None;
            }
            if ratio_sq <= tol_sq {
                dropped.push(candidates[slot]);
            } else {
                live.push((slot, rsq_clamped.sqrt()));
            }
        }
        if live.is_empty() {
            break;
        }

        // Pivot selection: sequential left-to-right when RHS contains factor/interaction terms
        // (matching Stata `_rmcoll`), else max-norm pivoting with near-tie safety guard.
        let mut best_pos = 0usize;
        if !sequential {
            let max_rem = live.iter().map(|&(_, r)| r).fold(0.0f64, f64::max);
            for pos in 1..live.len() {
                let (slot_cur, rem_cur) = live[pos];
                let (slot_best, rem_best) = live[best_pos];
                let diff = (rem_cur - rem_best).abs();
                if diff <= 1e-6 * max_rem && diff > 0.0 {
                    // Near-tie in residual norms where Gram rounding could swap pivot order: let TSQR decide.
                    let rel_cur = rem_cur / orig_norm[slot_cur];
                    let rel_best = rem_best / orig_norm[slot_best];
                    if diff > 1e-12 * max_rem && (rel_cur - rel_best).abs() <= 1e-5 {
                        return None;
                    }
                }
                let near_tie = diff <= 1e-10 * max_rem;
                let better = if near_tie {
                    let rel_cur = rem_cur / orig_norm[slot_cur];
                    let rel_best = rem_best / orig_norm[slot_best];
                    if (rel_cur - rel_best).abs() <= 1e-10 {
                        candidates[slot_cur] < candidates[slot_best]
                    } else {
                        rel_cur > rel_best
                    }
                } else {
                    rem_cur > rem_best
                };
                if better {
                    best_pos = pos;
                }
            }
        }

        let (piv_slot, piv_norm) = live.remove(best_pos);
        if piv_norm <= 0.0 || !piv_norm.is_finite() {
            return None;
        }
        let inv_piv = 1.0 / piv_norm;
        let k = piv_order.len();
        let mut row_k = vec![0.0f64; m];
        row_k[piv_slot] = piv_norm;

        // `dots[slot]` = sum over the finished rows of `r[piv_slot] * r[slot]`.
        let from = if sequential { piv_slot } else { 0 };
        dots[from..].fill(0.0);
        for r_prev in &r_rows {
            add_scaled(&mut dots[from..], r_prev[piv_slot], &r_prev[from..]);
        }
        for &(slot, _) in &live {
            let r_kj = (g_aug[piv_slot * p + slot] - dots[slot]) * inv_piv;
            if !r_kj.is_finite() {
                return None;
            }
            row_k[slot] = r_kj;
            rem_sq[slot] -= r_kj * r_kj;
        }

        piv_order.push(piv_slot);
        r_rows.push(row_k);
        let _ = k;
        active = live.into_iter().map(|(s, _)| s).collect();
    }

    let r_s = piv_order.len();
    if r_s == 0 {
        let rss_gram = if tss.is_finite() && tss >= 0.0 {
            Some(tss)
        } else {
            None
        };
        return Some((
            Vec::new(),
            dropped,
            Vec::new(),
            Mat::<f64>::zeros(0, 0),
            rss_gram,
        ));
    }

    // Pack the pivoted upper-triangular `r_s × r_s` Cholesky factor `R`.
    let mut r_piv = vec![0.0f64; r_s * r_s];
    let mut piv_col_norms = Vec::with_capacity(r_s);
    for (j, &slot_j) in piv_order.iter().enumerate() {
        piv_col_norms.push(orig_norm[slot_j]);
        for i in 0..=j {
            r_piv[i * r_s + j] = r_rows[i][slot_j];
        }
    }

    // Condition-number guard on unit-column-scaled `R_scaled`.
    let cond = scaled_upper_triangular_cond_inf(&r_piv, &piv_col_norms, r_s)?;
    if cond > GRAM_MAX_COND {
        return None;
    }

    // Forward-substitute `R' c = g_y_piv` (where `g_y_piv[i] = G[piv_order[i], m]`).
    let mut c = vec![0.0f64; r_s];
    for i in 0..r_s {
        let mut sum = g_aug[piv_order[i] * p + m];
        for t in 0..i {
            sum -= r_piv[t * r_s + i] * c[t];
        }
        let val = sum / r_piv[i * r_s + i];
        if !val.is_finite() {
            return None;
        }
        c[i] = val;
    }

    // Back-substitute `R b_piv = c`.
    let mut b_piv = vec![0.0f64; r_s];
    for i in (0..r_s).rev() {
        let mut sum = c[i];
        for j in (i + 1)..r_s {
            sum -= r_piv[i * r_s + j] * b_piv[j];
        }
        let val = sum / r_piv[i * r_s + i];
        if !val.is_finite() {
            return None;
        }
        b_piv[i] = val;
    }

    // Compute `S_piv = R^{-1} (R^{-1})'`.
    let r_inv = invert_upper_triangular_row_major(&r_piv, r_s)?;

    // Map `piv_order` back to ascending `kept_slots` order.
    let mut order_pairs: Vec<(usize, usize)> = piv_order
        .iter()
        .enumerate()
        .map(|(piv_idx, &slot)| (slot, piv_idx))
        .collect();
    order_pairs.sort_unstable_by_key(|&(slot, _)| slot);

    let kept_slots: Vec<usize> = order_pairs.iter().map(|&(slot, _)| slot).collect();
    let b: Vec<f64> = order_pairs
        .iter()
        .map(|&(_, piv_idx)| b_piv[piv_idx])
        .collect();

    // Lower triangle of `S_piv`: `s_piv[a, b] = sum over t >= a of r_inv[a, t] * r_inv[b, t]`.
    let mut r_inv_t = vec![0.0f64; r_s * r_s];
    for (a, row) in r_inv.chunks_exact(r_s).enumerate() {
        for (t, &v) in row.iter().enumerate().skip(a) {
            r_inv_t[t * r_s + a] = v;
        }
    }
    let mut s_piv = vec![0.0f64; r_s * r_s];
    for (a, row) in s_piv.chunks_exact_mut(r_s).enumerate() {
        for col_t in r_inv_t.chunks_exact(r_s).skip(a) {
            add_scaled(&mut row[..=a], col_t[a], &col_t[..=a]);
        }
    }

    let mut xtx_inv = Mat::<f64>::zeros(r_s, r_s);
    for (out_a, &(_, pa)) in order_pairs.iter().enumerate() {
        for (out_b, &(_, pb)) in order_pairs.iter().enumerate().skip(out_a) {
            let acc = s_piv[pa.max(pb) * r_s + pa.min(pb)];
            if !acc.is_finite() {
                return None;
            }
            xtx_inv[(out_a, out_b)] = acc;
            xtx_inv[(out_b, out_a)] = acc;
        }
    }

    let c_norm2: f64 = c.iter().map(|&v| v * v).sum();
    let rss_raw = (tss - c_norm2).max(0.0);
    let rss_gram = if tss > 0.0 && rss_raw.is_finite() && rss_raw >= GRAM_RSS_MIN_SHARE * tss {
        Some(rss_raw)
    } else {
        None
    };

    Some((kept_slots, dropped, b, xtx_inv, rss_gram))
}

/// Exact column-pivoted double-reorthogonalized MGS on a tiny `r_rows × m` matrix `r_mat`
/// (e.g. `R_all[:, 0..m]` from [`chunked_tsqr_factor`]), matching `ols_direct.rs` pivot/tiebreak
/// rules identically.
pub(crate) fn pivoted_mgs_on_small_matrix(
    r_mat: &Mat<f64>,
    candidates: &[usize],
    rel_norm_tol: f64,
) -> (Vec<usize>, Vec<usize>) {
    let nr = r_mat.nrows();
    let m = candidates.len();
    let mut kept_slots = Vec::with_capacity(m);
    let mut dropped = Vec::new();
    let mut remaining: Vec<(usize, usize, Vec<f64>, f64)> = Vec::with_capacity(m);

    for (slot, &idx) in candidates.iter().enumerate() {
        let mut col = Vec::with_capacity(nr);
        for i in 0..nr {
            col.push(r_mat[(i, slot)]);
        }
        let base_norm = small_l2_norm(&col);
        if base_norm == 0.0 || !base_norm.is_finite() {
            dropped.push(idx);
        } else {
            remaining.push((slot, idx, col, base_norm));
        }
    }

    while !remaining.is_empty() {
        let mut live = Vec::with_capacity(remaining.len());
        for (slot, idx, vec_w, base_norm) in remaining {
            let rem_norm = small_l2_norm(&vec_w);
            if rem_norm <= rel_norm_tol * base_norm {
                dropped.push(idx);
            } else {
                live.push((slot, idx, vec_w, base_norm, rem_norm));
            }
        }
        if live.is_empty() {
            break;
        }
        let max_rem = live.iter().map(|(_, _, _, _, r)| *r).fold(0.0f64, f64::max);
        let mut best_pos = 0usize;
        for pos in 1..live.len() {
            let (_, idx_cur, _, orig_cur, rem_cur) = &live[pos];
            let (_, idx_best, _, orig_best, rem_best) = &live[best_pos];
            let near_tie = (*rem_cur - *rem_best).abs() <= 1e-10 * max_rem;
            let better = if near_tie {
                let rel_cur = rem_cur / orig_cur;
                let rel_best = rem_best / orig_best;
                if (rel_cur - rel_best).abs() <= 1e-10 {
                    idx_cur < idx_best
                } else {
                    rel_cur > rel_best
                }
            } else {
                rem_cur > rem_best
            };
            if better {
                best_pos = pos;
            }
        }
        let (piv_slot, _, mut piv_vec, _, piv_norm) = live.remove(best_pos);
        let inv = 1.0 / piv_norm;
        for u in &mut piv_vec {
            *u *= inv;
        }
        kept_slots.push(piv_slot);
        remaining = live
            .into_iter()
            .map(|(slot, idx, mut vec_w, base_norm, _)| {
                for _ in 0..2 {
                    let dot: f64 = piv_vec.iter().zip(&vec_w).map(|(&a, &b)| a * b).sum();
                    for (u, &qi) in vec_w.iter_mut().zip(&piv_vec) {
                        *u -= dot * qi;
                    }
                }
                (slot, idx, vec_w, base_norm)
            })
            .collect();
    }

    kept_slots.sort_unstable();
    (kept_slots, dropped)
}

#[inline]
fn small_l2_norm(v: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    for &x in v {
        let ax = x.abs();
        if ax > 0.0 {
            if scale < ax {
                let r = scale / ax;
                ssq = 1.0 + ssq * r * r;
                scale = ax;
            } else {
                let r = ax / scale;
                ssq += r * r;
            }
        }
    }
    scale * ssq.sqrt()
}

/// Solve small `(r_rows × k)` least squares `min_b ||R[:, kept] b - R[:, y_col]||_2` and return
/// `(b, (R_kept' R_kept)^{-1})`.
fn solve_small_tsqr_lstsq(
    r_all: &Mat<f64>,
    kept_slots: &[usize],
    y_col: usize,
) -> (Vec<f64>, Mat<f64>) {
    let nr = r_all.nrows();
    let k = kept_slots.len();
    if k == 0 {
        return (Vec::new(), Mat::<f64>::zeros(0, 0));
    }
    let a = Mat::<f64>::from_fn(nr, k, |i, j| r_all[(i, kept_slots[j])]);
    let y = Mat::<f64>::from_fn(nr, 1, |i, _| r_all[(i, y_col)]);
    let (sol, thin_r) = dense::least_squares(a.as_ref(), y.as_ref());
    let b: Vec<f64> = (0..k).map(|j| sol[(j, 0)]).collect();
    let xtx_inv = if k == 1 {
        let r00 = thin_r[(0, 0)];
        let mut m = Mat::<f64>::zeros(1, 1);
        if r00 != 0.0 && r00.is_finite() {
            let inv = 1.0 / r00;
            m[(0, 0)] = inv * inv;
        }
        m
    } else {
        dense::inverse_of_cross_product(thin_r.as_ref())
    };
    clear_upper_avx_state();
    (b, xtx_inv)
}

/// Extract the `mv × mv` principal sub-Gram matrix for `valid_slots`.
fn extract_sub_gram(gram: &[f64], p: usize, valid_slots: &[usize]) -> Vec<f64> {
    let mv = valid_slots.len();
    let mut sub = vec![0.0f64; mv * mv];
    for (a, &sa) in valid_slots.iter().enumerate() {
        for (b, &sb) in valid_slots.iter().enumerate() {
            sub[a * mv + b] = gram[sa * p + sb];
        }
    }
    sub
}

/// Extract the `(mv + 1) × (mv + 1)` augmented sub-Gram matrix for `valid_slots` + `y` (`m`).
fn extract_augmented_sub_gram(
    gram: &[f64],
    p: usize,
    valid_slots: &[usize],
    y_slot: usize,
) -> Vec<f64> {
    let mv = valid_slots.len();
    let sp = mv + 1;
    let mut sub = vec![0.0f64; sp * sp];
    for (a, &sa) in valid_slots.iter().enumerate() {
        for (b, &sb) in valid_slots.iter().enumerate() {
            sub[a * sp + b] = gram[sa * p + sb];
        }
        let gy = gram[sa * p + y_slot];
        sub[a * sp + mv] = gy;
        sub[mv * sp + a] = gy;
    }
    sub[mv * sp + mv] = gram[y_slot * p + y_slot];
    sub
}

/// Exact sequential (left-to-right) double-reorthogonalized MGS on a tiny `r_rows × m` matrix
/// `r_mat`, matching Stata `_rmcoll` collinearity screening for OLS with factor/interaction terms.
pub(crate) fn sequential_ols_mgs_on_small_matrix(
    r_mat: &Mat<f64>,
    candidates: &[usize],
    rel_norm_tol: f64,
) -> (Vec<usize>, Vec<usize>) {
    let nr = r_mat.nrows();
    let m = candidates.len();
    let mut kept_slots = Vec::with_capacity(m);
    let mut dropped = Vec::new();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    for (slot, &idx) in candidates.iter().enumerate() {
        let mut col: Vec<f64> = (0..nr).map(|i| r_mat[(i, slot)]).collect();
        let base_norm = small_l2_norm(&col);
        if base_norm == 0.0 || !base_norm.is_finite() {
            dropped.push(idx);
            continue;
        }
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = col.iter().zip(q).map(|(&a, &b)| a * b).sum();
                for (u, &qi) in col.iter_mut().zip(q) {
                    *u -= dot * qi;
                }
            }
        }
        let rem_norm = small_l2_norm(&col);
        if rem_norm <= rel_norm_tol * base_norm || !rem_norm.is_finite() {
            dropped.push(idx);
        } else {
            let inv = 1.0 / rem_norm;
            for u in &mut col {
                *u *= inv;
            }
            // `r_mat` is upper triangular as a rule: the zeros below its diagonal change no sum.
            col.truncate(col.iter().rposition(|&u| u != 0.0).map_or(0, |i| i + 1));
            basis.push(col);
            kept_slots.push(slot);
        }
    }
    (kept_slots, dropped)
}

/// The part of its square below which a regression omits a regressor, for [`exact_factor`].
fn omission_limit(screen: RegressScreen) -> f64 {
    if screen == RegressScreen::ByClass {
        screen.tol() * screen.tol()
    } else {
        // The factor leaves out what an omitted column has left. That must be nothing but rounding if
        // the column can take the place of another one.
        ONLY_COMBINATIONS
    }
}

/// Whether the design has so many dummies that its exact factor takes less time than plain products.
fn is_mostly_dummies<'a, C: DesignColumn<'a>>(cols: &[C], regressors: usize) -> bool {
    regressors >= EXACT_FIRST_MIN_WIDTH && mostly_zero(cols)
}

/// Whether it is likely that [`try_gram_ols_pivoted`] refuses the plain products of a design with many
/// dummies, judged by some of its rows.
///
/// In the browser the exact factor of such a design takes a fraction of the time of its plain products,
/// so it goes first then.
fn plain_products_look_useless<'a, C: DesignColumn<'a>>(
    aug_cols: &[C],
    candidates: &[usize],
    weights: Option<&[f64]>,
    centered: bool,
    tol: f64,
    cancel: &CancelToken,
) -> Result<bool, SessionError> {
    const PARTS: usize = 16;
    let n = aug_cols[0].n_rows();
    let rows = (n / 8).min(2_048) / PARTS;
    if rows < 32 || aug_cols.len() <= SMALL_SYRK_MAX_P || !mostly_zero(aug_cols) {
        return Ok(false);
    }
    let parts = || (0..PARTS).map(|part| part * (n / PARTS)..part * (n / PARTS) + rows);
    let mut buffer = Vec::new();
    let some: Vec<Vec<f64>> = (aug_cols.iter())
        .map(|column| {
            let mut some = Vec::with_capacity(PARTS * rows);
            parts().for_each(|part| {
                some.extend_from_slice(column.part(part.start, part.end, &mut buffer));
            });
            some
        })
        .collect();
    let some: Vec<&[f64]> = some.iter().map(Vec::as_slice).collect();
    let weights: Option<Vec<f64>> = weights.map(|weights| {
        let parts = parts().flat_map(|part| &weights[part]);
        parts.copied().collect()
    });
    let weights = weights.as_deref();
    let (gram, max_abs) = if centered {
        let products = stream_centered_gram(&some, None, weights, 1, cancel)?;
        (products.gram, products.max_abs_dev)
    } else {
        let products = stream_uncentered_gram(&some, None, weights, 1, cancel)?;
        (products.gram, products.max_abs)
    };
    Ok(try_gram_ols_pivoted(candidates, &gram, &max_abs, tol, true).is_none())
}

/// Whether [`try_gram_ols_pivoted`] certainly refuses the plain products of the `m` regressors in their
/// order: their condition is too large, but not so large that a regressor could seem to be a
/// combination of others.
fn plain_products_are_useless(factor: &ExactFactor, m: usize) -> bool {
    let Some(r) = factor.triangle() else {
        return false;
    };
    let kept = &factor.kept;
    let is_constant = |j: usize| factor.squares[j] == 0.0;
    if (0..m).filter(|&j| !is_constant(j)).ne(kept.iter().copied()) {
        return false;
    }
    let k = kept.len();
    let lengths: Vec<f64> = kept.iter().map(|&j| factor.squares[j].sqrt()).collect();
    let mut triangle = vec![0.0; k * k];
    for (a, &i) in kept.iter().enumerate() {
        for (b, &j) in kept.iter().enumerate().skip(a) {
            triangle[a * k + b] = r[(i, j)];
        }
    }
    // The rounding of plain products grows at most by the sum of these, to far below 1e-4.
    let Some(inverse) = invert_upper_triangular_row_major(&triangle, k) else {
        return false;
    };
    let growth: f64 = (inverse.chunks_exact(k.max(1)).zip(&lengths))
        .map(|(row, length)| row.iter().map(|v| v * v).sum::<f64>() * length * length)
        .sum();
    let mut left = (0..k).map(|a| (triangle[a * k + a] / lengths[a]).powi(2));
    growth < 1e6
        && left.all(|left| left > 1e-4)
        && scaled_upper_triangular_cond_inf(&triangle, &lengths, k)
            .is_some_and(|cond| cond > 1.1 * GRAM_MAX_COND)
}

/// The regression of the last column of `factor` on the others. Of regressors that are combinations of
/// each other, `screen` says which are omitted: those with the least left, or the later ones.
fn exact_solution(
    factor: ExactFactor,
    candidates: &[usize],
    centered: bool,
    screen: RegressScreen,
) -> Option<OlsPivotedSolution> {
    let m = candidates.len();
    let tol = screen.tol();
    let is_final = screen == RegressScreen::ByClass || factor.kept.len() == m;
    let inverse = is_final.then(|| factor.inverse_products());
    // Whatever is taken first, a regressor has at least that left which all others leave of it.
    let inverse = inverse.filter(|inverse| {
        screen == RegressScreen::ByClass
            || (0..m).all(|j| inverse[(j, j)] * factor.squares[j] * (2.0 * tol * tol) < 1.0)
    });
    let (kept_slots, b, xtx_inv) = if let Some(inverse) = inverse {
        (factor.kept.clone(), factor.coefficients(m), inverse)
    } else {
        let r = factor.triangle()?;
        let (kept, _) = pivoted_mgs_on_small_matrix(r, candidates, tol);
        let (b, inverse) = solve_small_tsqr_lstsq(r, &kept, m);
        if !factor.also_allows(&kept, &inverse) {
            return None;
        }
        (kept, b, inverse)
    };
    let of_x = |values: &[f64]| values[..if centered { m } else { 0 }].to_vec();
    let means = factor.means();
    let dropped = candidates.iter().enumerate();
    let dropped = dropped.filter(|(slot, _)| kept_slots.binary_search(slot).is_err());
    Some(OlsPivotedSolution {
        dropped_full_indices: dropped.map(|(_, &candidate)| candidate).collect(),
        b,
        xtx_inv,
        x_means: of_x(&means),
        x_pivots: of_x(&factor.pivots),
        x_shifted_means: of_x(&factor.shifted_means),
        y_mean: means[m],
        y_pivot: factor.pivots[m],
        y_shifted_mean: factor.shifted_means[m],
        x_centered_sq_norms: of_x(&factor.squares),
        tss: factor.squares[m],
        rss_gram: factor.rest(m).filter(|_| factor.is_double()),
        used_tsqr_fallback: true,
        kept_slots,
    })
}

/// Unified streaming OLS solver with pivoted collinearity screening, condition-guarded Gram fast
/// path, and automatic cache-resident chunked TSQR fallback (at both `threads == 1` and `threads > 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_ols_pivoted(
    candidates: &[usize],
    x_cols: &[&[f64]],
    y: &[f64],
    weights: Option<&[f64]>,
    centered: bool,
    threads: usize,
    cancel: &CancelToken,
) -> Result<OlsPivotedSolution, SessionError> {
    let screen = RegressScreen::BySize;
    solve_ols_ordered(
        candidates, x_cols, y, weights, centered, screen, threads, cancel,
    )
}

/// [`solve_ols_ordered`], where `class` gives the place of each column for
/// [`RegressScreen::ByClass`] (ties in list order).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_ols_by_class<'a, C: DesignColumn<'a>>(
    candidates: &[usize],
    x_cols: &[C],
    y: &'a [f64],
    weights: Option<&[f64]>,
    centered: bool,
    screen: RegressScreen,
    class: impl Fn(usize) -> usize,
    threads: usize,
    cancel: &CancelToken,
) -> Result<OlsPivotedSolution, SessionError> {
    let mut order: Vec<usize> = (0..x_cols.len()).collect();
    if screen == RegressScreen::ByClass {
        order.sort_by_key(|&slot| class(candidates[slot]));
    }
    if order.is_sorted() {
        return solve_ols_ordered(
            candidates, x_cols, y, weights, centered, screen, threads, cancel,
        );
    }
    let sorted: Vec<usize> = order.iter().map(|&slot| candidates[slot]).collect();
    let cols: Vec<C> = order.iter().map(|&slot| x_cols[slot]).collect();
    let sol = solve_ols_ordered(
        &sorted, &cols, y, weights, centered, screen, threads, cancel,
    )?;

    // Back to the slots of the caller.
    let mut kept: Vec<(usize, usize)> = (sol.kept_slots.iter().enumerate())
        .map(|(at, &slot)| (order[slot], at))
        .collect();
    kept.sort_unstable();
    let by_slot = |values: &[f64]| {
        let mut out = vec![0.0; values.len()];
        for (&slot, &value) in order.iter().zip(values) {
            out[slot] = value;
        }
        out
    };
    Ok(OlsPivotedSolution {
        kept_slots: kept.iter().map(|k| k.0).collect(),
        b: kept.iter().map(|k| sol.b[k.1]).collect(),
        xtx_inv: Mat::from_fn(kept.len(), kept.len(), |i, j| {
            sol.xtx_inv[(kept[i].1, kept[j].1)]
        }),
        x_means: by_slot(&sol.x_means),
        x_pivots: by_slot(&sol.x_pivots),
        x_shifted_means: by_slot(&sol.x_shifted_means),
        x_centered_sq_norms: by_slot(&sol.x_centered_sq_norms),
        ..sol
    })
}

/// Unified streaming OLS solver with max-norm pivoted collinearity screening
/// ([`RegressScreen::BySize`]) or left-to-right sequential screening (the others).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_ols_ordered<'a, C: DesignColumn<'a>>(
    candidates: &[usize],
    x_cols: &[C],
    y: &'a [f64],
    weights: Option<&[f64]>,
    centered: bool,
    screen: RegressScreen,
    threads: usize,
    cancel: &CancelToken,
) -> Result<OlsPivotedSolution, SessionError> {
    let (tol, sequential) = (screen.tol(), screen == RegressScreen::ByClass);
    let m = x_cols.len();
    debug_assert_eq!(candidates.len(), m);

    let mut aug_cols: Vec<C> = Vec::with_capacity(m + 1);
    aug_cols.extend_from_slice(x_cols);
    aug_cols.push(y.into());

    let limit = Some(omission_limit(screen));
    let exact_first = is_mostly_dummies(&aug_cols, m);
    let mut early = None;
    if !exact_first
        && sequential
        && stands_in()
        && no_weight_is_negative(weights)
        && plain_products_look_useless(&aug_cols, candidates, weights, centered, tol, cancel)?
    {
        early = exact_factor(
            &aug_cols, m, weights, centered, limit, None, threads, cancel,
        )?;
        if let Some(factor) = early.take_if(|factor| plain_products_are_useless(factor, m))
            && let Some(solution) = exact_solution(factor, candidates, centered, screen)
        {
            return Ok(solution);
        }
    }
    let mut exact = |plain: Option<&[f64]>| -> Result<Option<OlsPivotedSolution>, SessionError> {
        let factor = match early.take() {
            Some(factor) => Some(factor),
            None => exact_factor(
                &aug_cols, m, weights, centered, limit, plain, threads, cancel,
            )?,
        };
        Ok(factor.and_then(|factor| exact_solution(factor, candidates, centered, screen)))
    };
    if exact_first && let Some(solution) = exact(None)? {
        return Ok(solution);
    }

    if centered {
        let cg = stream_centered_gram(&aug_cols, None, weights, threads, cancel)?;
        let p = m + 1;
        let x_means = cg.means[..m].to_vec();
        let x_pivots = cg.pivots[..m].to_vec();
        let x_shifted_means = cg.shifted_means[..m].to_vec();
        let y_mean = cg.means[m];
        let y_pivot = cg.pivots[m];
        let y_shifted_mean = cg.shifted_means[m];
        let x_centered_sq_norms: Vec<f64> = (0..m).map(|j| cg.gram[j * p + j]).collect();
        let tss = cg.gram[m * p + m];

        // Match Stata's cross-product overflow/underflow omission rule: any candidate whose plain
        // centered weighted sum of squares is `0.0` or non-finite (`~|x| >= 1e154` or `<= 1e-162`)
        // is omitted before both the Gram fast path and the overflow-safe TSQR fallback.
        let valid_slots: Vec<usize> = (0..m)
            .filter(|&j| {
                let d = cg.gram[j * p + j];
                d.is_finite() && d > 0.0
            })
            .collect();
        if valid_slots.is_empty() {
            return Ok(OlsPivotedSolution {
                kept_slots: Vec::new(),
                dropped_full_indices: candidates.to_vec(),
                b: Vec::new(),
                xtx_inv: Mat::<f64>::zeros(0, 0),
                x_means,
                x_pivots,
                x_shifted_means,
                y_mean,
                y_pivot,
                y_shifted_mean,
                x_centered_sq_norms,
                tss,
                rss_gram: (tss.is_finite() && tss >= 0.0).then_some(tss),
                used_tsqr_fallback: false,
            });
        }

        let n_rows = y.len();
        if valid_slots.len() == m {
            if n_rows >= GRAM_MIN_ROWS_FAST_PATH
                && let Some((kept_slots, dropped, b, xtx_inv, rss_gram)) =
                    try_gram_ols_pivoted(candidates, &cg.gram, &cg.max_abs_dev, tol, sequential)
            {
                return Ok(OlsPivotedSolution {
                    kept_slots,
                    dropped_full_indices: dropped,
                    b,
                    xtx_inv,
                    x_means,
                    x_pivots,
                    x_shifted_means,
                    y_mean,
                    y_pivot,
                    y_shifted_mean,
                    x_centered_sq_norms,
                    tss,
                    rss_gram,
                    used_tsqr_fallback: false,
                });
            }

            if !exact_first && let Some(solution) = exact(Some(&cg.gram))? {
                return Ok(solution);
            }

            // Automatic TSQR fallback (ill-conditioned or near collinearity boundary).
            let r_all = chunked_tsqr_factor(
                &aug_cols,
                None,
                Some(&cg.pivots),
                Some(&cg.shifted_means),
                weights,
                threads,
                cancel,
            )?;
            let (kept_slots, dropped) = if sequential {
                sequential_ols_mgs_on_small_matrix(&r_all, candidates, tol)
            } else {
                pivoted_mgs_on_small_matrix(&r_all, candidates, tol)
            };
            let (b, xtx_inv) = solve_small_tsqr_lstsq(&r_all, &kept_slots, m);
            return Ok(OlsPivotedSolution {
                kept_slots,
                dropped_full_indices: dropped,
                b,
                xtx_inv,
                x_means,
                x_pivots,
                x_shifted_means,
                y_mean,
                y_pivot,
                y_shifted_mean,
                x_centered_sq_norms,
                tss,
                rss_gram: None,
                used_tsqr_fallback: true,
            });
        }

        // Compact to the finite-positive-norm candidate subset so dropped overflow/underflow
        // columns never contaminate cross-terms or sneak back through overflow-safe TSQR.
        let mv = valid_slots.len();
        let sub_candidates: Vec<usize> = valid_slots.iter().map(|&j| candidates[j]).collect();
        let sub_gram = extract_augmented_sub_gram(&cg.gram, p, &valid_slots, m);
        let mut sub_max_abs: Vec<f64> = valid_slots.iter().map(|&j| cg.max_abs_dev[j]).collect();
        sub_max_abs.push(cg.max_abs_dev[m]);

        if n_rows >= GRAM_MIN_ROWS_FAST_PATH
            && let Some((sub_kept, _sub_dropped, b, xtx_inv, rss_gram)) =
                try_gram_ols_pivoted(&sub_candidates, &sub_gram, &sub_max_abs, tol, sequential)
        {
            let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
            let dropped: Vec<usize> = (0..m)
                .filter(|j| !kept_slots.contains(j))
                .map(|j| candidates[j])
                .collect();
            return Ok(OlsPivotedSolution {
                kept_slots,
                dropped_full_indices: dropped,
                b,
                xtx_inv,
                x_means,
                x_pivots,
                x_shifted_means,
                y_mean,
                y_pivot,
                y_shifted_mean,
                x_centered_sq_norms,
                tss,
                rss_gram,
                used_tsqr_fallback: false,
            });
        }

        if !exact_first && let Some(solution) = exact(Some(&cg.gram))? {
            return Ok(solution);
        }

        let mut sub_aug_cols: Vec<C> = Vec::with_capacity(mv + 1);
        let mut sub_pivots: Vec<f64> = Vec::with_capacity(mv + 1);
        let mut sub_shifted: Vec<f64> = Vec::with_capacity(mv + 1);
        for &j in &valid_slots {
            sub_aug_cols.push(x_cols[j]);
            sub_pivots.push(cg.pivots[j]);
            sub_shifted.push(cg.shifted_means[j]);
        }
        sub_aug_cols.push(y.into());
        sub_pivots.push(cg.pivots[m]);
        sub_shifted.push(cg.shifted_means[m]);

        let r_all = chunked_tsqr_factor(
            &sub_aug_cols,
            None,
            Some(&sub_pivots),
            Some(&sub_shifted),
            weights,
            threads,
            cancel,
        )?;
        let (sub_kept, _sub_dropped) = if sequential {
            sequential_ols_mgs_on_small_matrix(&r_all, &sub_candidates, tol)
        } else {
            pivoted_mgs_on_small_matrix(&r_all, &sub_candidates, tol)
        };
        let (b, xtx_inv) = solve_small_tsqr_lstsq(&r_all, &sub_kept, mv);
        let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
        let dropped: Vec<usize> = (0..m)
            .filter(|j| !kept_slots.contains(j))
            .map(|j| candidates[j])
            .collect();
        Ok(OlsPivotedSolution {
            kept_slots,
            dropped_full_indices: dropped,
            b,
            xtx_inv,
            x_means,
            x_pivots,
            x_shifted_means,
            y_mean,
            y_pivot,
            y_shifted_mean,
            x_centered_sq_norms,
            tss,
            rss_gram: None,
            used_tsqr_fallback: true,
        })
    } else {
        let ug = stream_uncentered_gram(&aug_cols, None, weights, threads, cancel)?;
        let p = m + 1;
        let tss = ug.gram[m * p + m];

        let valid_slots: Vec<usize> = (0..m)
            .filter(|&j| {
                let d = ug.gram[j * p + j];
                d.is_finite() && d > 0.0
            })
            .collect();
        if valid_slots.is_empty() {
            return Ok(OlsPivotedSolution {
                kept_slots: Vec::new(),
                dropped_full_indices: candidates.to_vec(),
                b: Vec::new(),
                xtx_inv: Mat::<f64>::zeros(0, 0),
                x_means: Vec::new(),
                x_pivots: Vec::new(),
                x_shifted_means: Vec::new(),
                y_mean: 0.0,
                y_pivot: 0.0,
                y_shifted_mean: 0.0,
                x_centered_sq_norms: Vec::new(),
                tss,
                rss_gram: (tss.is_finite() && tss >= 0.0).then_some(tss),
                used_tsqr_fallback: false,
            });
        }

        let n_rows = y.len();
        if valid_slots.len() == m {
            if n_rows >= GRAM_MIN_ROWS_FAST_PATH
                && let Some((kept_slots, dropped, b, xtx_inv, rss_gram)) =
                    try_gram_ols_pivoted(candidates, &ug.gram, &ug.max_abs, tol, sequential)
            {
                return Ok(OlsPivotedSolution {
                    kept_slots,
                    dropped_full_indices: dropped,
                    b,
                    xtx_inv,
                    x_means: Vec::new(),
                    x_pivots: Vec::new(),
                    x_shifted_means: Vec::new(),
                    y_mean: 0.0,
                    y_pivot: 0.0,
                    y_shifted_mean: 0.0,
                    x_centered_sq_norms: Vec::new(),
                    tss,
                    rss_gram,
                    used_tsqr_fallback: false,
                });
            }

            if !exact_first && let Some(solution) = exact(Some(&ug.gram))? {
                return Ok(solution);
            }

            let r_all = chunked_tsqr_factor(&aug_cols, None, None, None, weights, threads, cancel)?;
            let (kept_slots, dropped) = if sequential {
                sequential_ols_mgs_on_small_matrix(&r_all, candidates, tol)
            } else {
                pivoted_mgs_on_small_matrix(&r_all, candidates, tol)
            };
            let (b, xtx_inv) = solve_small_tsqr_lstsq(&r_all, &kept_slots, m);
            return Ok(OlsPivotedSolution {
                kept_slots,
                dropped_full_indices: dropped,
                b,
                xtx_inv,
                x_means: Vec::new(),
                x_pivots: Vec::new(),
                x_shifted_means: Vec::new(),
                y_mean: 0.0,
                y_pivot: 0.0,
                y_shifted_mean: 0.0,
                x_centered_sq_norms: Vec::new(),
                tss,
                rss_gram: None,
                used_tsqr_fallback: true,
            });
        }

        let mv = valid_slots.len();
        let sub_candidates: Vec<usize> = valid_slots.iter().map(|&j| candidates[j]).collect();
        let sub_gram = extract_augmented_sub_gram(&ug.gram, p, &valid_slots, m);
        let mut sub_max_abs: Vec<f64> = valid_slots.iter().map(|&j| ug.max_abs[j]).collect();
        sub_max_abs.push(ug.max_abs[m]);

        if n_rows >= GRAM_MIN_ROWS_FAST_PATH
            && let Some((sub_kept, _sub_dropped, b, xtx_inv, rss_gram)) =
                try_gram_ols_pivoted(&sub_candidates, &sub_gram, &sub_max_abs, tol, sequential)
        {
            let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
            let dropped: Vec<usize> = (0..m)
                .filter(|j| !kept_slots.contains(j))
                .map(|j| candidates[j])
                .collect();
            return Ok(OlsPivotedSolution {
                kept_slots,
                dropped_full_indices: dropped,
                b,
                xtx_inv,
                x_means: Vec::new(),
                x_pivots: Vec::new(),
                x_shifted_means: Vec::new(),
                y_mean: 0.0,
                y_pivot: 0.0,
                y_shifted_mean: 0.0,
                x_centered_sq_norms: Vec::new(),
                tss,
                rss_gram,
                used_tsqr_fallback: false,
            });
        }

        if !exact_first && let Some(solution) = exact(Some(&ug.gram))? {
            return Ok(solution);
        }

        let mut sub_aug_cols: Vec<C> = Vec::with_capacity(mv + 1);
        for &j in &valid_slots {
            sub_aug_cols.push(x_cols[j]);
        }
        sub_aug_cols.push(y.into());

        let r_all = chunked_tsqr_factor(&sub_aug_cols, None, None, None, weights, threads, cancel)?;
        let (sub_kept, _sub_dropped) = if sequential {
            sequential_ols_mgs_on_small_matrix(&r_all, &sub_candidates, tol)
        } else {
            pivoted_mgs_on_small_matrix(&r_all, &sub_candidates, tol)
        };
        let (b, xtx_inv) = solve_small_tsqr_lstsq(&r_all, &sub_kept, mv);
        let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
        let dropped: Vec<usize> = (0..m)
            .filter(|j| !kept_slots.contains(j))
            .map(|j| candidates[j])
            .collect();
        Ok(OlsPivotedSolution {
            kept_slots,
            dropped_full_indices: dropped,
            b,
            xtx_inv,
            x_means: Vec::new(),
            x_pivots: Vec::new(),
            x_shifted_means: Vec::new(),
            y_mean: 0.0,
            y_pivot: 0.0,
            y_shifted_mean: 0.0,
            x_centered_sq_norms: Vec::new(),
            tss,
            rss_gram: None,
            used_tsqr_fallback: true,
        })
    }
}

/// Attempt sequential (varlist-order) Cholesky collinearity screen on `m × m` Gram `g_eff` with
/// original raw squared norms `orig_sq[j]` (`||x_j||_w^2`) and squared-norm tolerance `sq_tol`
/// (e.g. `ml_common::COLLINEAR_TOL = 1e-9` or `xtreg::WITHIN_COLLINEAR_TOL`).
///
/// Returns `None` whenever any column falls near the tolerance boundary, or the kept basis is
/// ill-conditioned and [`screen_is_certain`] cannot show that this changes nothing, so the caller
/// automatically upgrades to Chunked TSQR. `reach` is what that function needs. A caller that goes on
/// to compute with the products passes `None`, because then the condition matters.
fn try_gram_sequential_screen(
    g_eff: &[f64],
    orig_sq: &[f64],
    max_abs: &[f64],
    reach: Option<&[f64]>,
    m: usize,
    sq_tol: f64,
) -> Option<Vec<usize>> {
    if g_eff.iter().any(|v| !v.is_finite()) || orig_sq.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let guard_lo = sq_tol * 1e-2;
    let guard_hi = sq_tol * 1e2;

    let mut kept_slots: Vec<usize> = Vec::with_capacity(m);
    let mut r_rows: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut kept_col_norms: Vec<f64> = Vec::with_capacity(m);
    let mut omitted: Vec<OmittedColumn> = Vec::new();
    // Whether rounding could matter, so that only a proof helps.
    let mut in_doubt = false;

    for j in 0..m {
        let osq = orig_sq[j];
        let g_jj = g_eff[j * m + j];
        if g_jj < 0.0 || (osq == 0.0 && max_abs[j] > 0.0) {
            return None;
        }
        if osq <= 0.0 {
            continue;
        }

        // Compute projections onto previously kept Cholesky rows.
        let mut proj_col = Vec::with_capacity(r_rows.len());
        let mut proj_sq_sum = 0.0f64;
        for (k, &slot_k) in kept_slots.iter().enumerate() {
            let mut dot_prev = 0.0f64;
            for t in 0..k {
                dot_prev += r_rows[t][k] * proj_col[t];
            }
            let r_kj = (g_eff[slot_k * m + j] - dot_prev) / r_rows[k][k];
            if !r_kj.is_finite() {
                return None;
            }
            proj_col.push(r_kj);
            proj_sq_sum += r_kj * r_kj;
        }

        let rem_sq = g_jj - proj_sq_sum;
        in_doubt |= rem_sq < -1e-13 * osq;
        let rem_sq_clamped = rem_sq.max(0.0);
        let ratio = rem_sq_clamped / osq;

        // Guard band around `sq_tol`: let TSQR decide with full un-squared Householder precision.
        if ratio >= guard_lo && ratio <= guard_hi {
            return None;
        }

        if ratio > sq_tol {
            // Also check relative residual against `g_jj` (within-centered norm): if `g_jj` itself
            // was nearly cancelled by previously kept slopes (`rem_sq / g_jj < 1e-6`), future
            // projections may lose accuracy.
            in_doubt |= g_jj > 0.0 && rem_sq_clamped < 1e-6 * g_jj;
            let diag = rem_sq_clamped.sqrt();
            if diag <= 0.0 || !diag.is_finite() {
                return None;
            }
            let new_k = kept_slots.len();
            // Store `R` compactly over kept columns only (`r_rows[t]` has length `kept_slots.len()`).
            for (t, &val) in proj_col.iter().enumerate() {
                r_rows[t].push(val);
            }
            let mut new_row = vec![0.0f64; new_k + 1];
            new_row[new_k] = diag;
            r_rows.push(new_row);
            kept_slots.push(j);
            kept_col_norms.push(g_jj.sqrt());
        } else {
            omitted.push(OmittedColumn {
                projections: proj_col,
                rest: rem_sq_clamped,
                limit: sq_tol * osq,
                reach: reach.map_or(0.0, |reach| reach[j]),
            });
        }
    }

    // Condition check on kept basis (against `g_eff` diagonal norms so scaling is unit-invariant).
    let k = kept_slots.len();
    let mut r_flat = vec![0.0f64; k * k];
    for i in 0..k {
        for j in i..k {
            r_flat[i * k + j] = r_rows[i][j];
        }
    }
    let well_conditioned = || {
        k < 2
            || scaled_upper_triangular_cond_inf(&r_flat, &kept_col_norms, k)
                .is_some_and(|cond| cond <= GRAM_MAX_COND)
    };
    if in_doubt || !well_conditioned() {
        let kept_reach: Vec<f64> = kept_slots
            .iter()
            .map(|&slot| reach?.get(slot).copied())
            .collect::<Option<_>>()?;
        // One column alone is added up row by row in a whole chunk, with more rounding.
        if m < 2 || !screen_is_certain(&r_flat, &kept_reach, &omitted) {
            return None;
        }
    }

    Some(kept_slots)
}

/// A column that [`try_gram_sequential_screen`] omits.
struct OmittedColumn {
    /// The column on the orthonormal basis of the columns that were kept before it.
    projections: Vec<f64>,
    /// The square of what they leave of it.
    rest: f64,
    /// It is omitted up to here.
    limit: f64,
    /// Like `kept_reach` of [`screen_is_certain`].
    reach: f64,
}

/// Whether a screen of cross products omits the columns that the exact products omit, although they
/// are rounded.
///
/// `r` is the factor of the products `G` of the kept columns, in their order. An entry `(a, b)` of the
/// products is off by at most `e l_a l_b`, where `l` are the lengths in `kept_reach`. So `v'Gv` is off
/// by at most `e (sum |v_a| l_a)^2`, for every `v`. This decides both cases:
///
/// - As `v_a^2 <= (G^-1)_aa v'Gv`, that is at most the part `e (sum l_a (G^-1)_aa^(1/2))^2` of `v'Gv`.
///   What is left of a kept column is off by no larger part. The screen has kept only columns with at
///   least 100 times the limit left.
/// - The exact rest of an omitted column is the smallest `v'Gv` of the exact products with a factor 1
///   for the column. So it is at most that for the factors that the rounded products give.
fn screen_is_certain(r: &[f64], kept_reach: &[f64], omitted: &[OmittedColumn]) -> bool {
    let k = kept_reach.len();
    // At most 2048 products are added up one after the other, then the sums of the tiles and chunks;
    // the factorization and its inverse add a few times `k`.
    let e = (2_250.0 + 8.0 * k as f64) * f64::EPSILON;
    let Some(inverse) = invert_upper_triangular_row_major(r, k) else {
        return false;
    };
    let spread: f64 = (0..k)
        .map(|a| kept_reach[a] * small_l2_norm(&inverse[a * k + a..(a + 1) * k]))
        .sum();
    // Not true for a missing value either.
    let settled = e * spread * spread <= 0.01;
    if !settled {
        return false;
    }
    omitted.iter().all(|column| {
        let before = column.projections.len();
        let mut length = column.reach;
        for a in 0..before {
            let factor: f64 = (a..before)
                .map(|t| inverse[a * k + t] * column.projections[t])
                .sum();
            length += factor.abs() * kept_reach[a];
        }
        column.rest + e * length * length <= 0.5 * column.limit
    })
}

/// The `weights` with a zero for every row that is not one of `rows`: a pass over all rows then gives
/// what one over `rows` does. `None` if such a row has a value that times zero is not zero, or if `rows`
/// are not in order.
fn weights_in_all_rows<'a, C: DesignColumn<'a>>(
    x_cols: &[C],
    rows: &[usize],
    weights: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let n = x_cols.first()?.n_rows();
    if !rows.is_sorted_by(|a, b| a < b) {
        return None;
    }
    let mut all = vec![0.0; n];
    let mut counts = vec![false; n];
    for &row in rows {
        all[row] = weights.map_or(1.0, |w| w[row]);
        counts[row] = true;
    }
    let others: Vec<usize> = (0..n).filter(|&row| !counts[row]).collect();
    let is_finite = |column: &C| match column.listed(0, n) {
        Some((_, values)) => values.iter().all(|v| v.is_finite()),
        None => {
            let values = column.whole();
            others.iter().all(|&row| values[row].is_finite())
        }
    };
    x_cols.iter().all(is_finite).then_some(all)
}

/// The slots that [`screen_collinear_sequential`] keeps, from the exact factor of all its columns.
/// `None` if the factor does not say it.
fn screen_by_exact_factor(
    factor: ExactFactor,
    compare_against_centered: bool,
    sq_tol: f64,
) -> Option<Vec<usize>> {
    let mut orig_sq = factor.squares.clone();
    if !compare_against_centered {
        // The means are zero without a constant.
        for (square, mean) in orig_sq.iter_mut().zip(factor.means()) {
            *square += factor.weight * mean * mean;
        }
    }
    let left = factor.left();
    let mut left = factor.kept.iter().zip(&left);
    if left.all(|(&j, left)| *left > sq_tol * orig_sq[j]) {
        return Some(factor.kept);
    }
    // Some columns are little more than a constant. Without them, others can have more left. The factor
    // has no row for a column that it omits, so it does not say how much.
    let all = factor.kept.len() == orig_sq.len();
    let r = factor.triangle().filter(|_| all)?;
    Some(sequential_mgs_on_small_matrix(r, &orig_sq, sq_tol))
}

/// Exact sequential (varlist-order) double-reorthogonalized MGS on a tiny `r_rows × m` matrix
/// `r_mat` with original raw squared norms `orig_sq`, keeping columns where `norm2 > sq_tol * orig_sq`.
fn sequential_mgs_on_small_matrix(r_mat: &Mat<f64>, orig_sq: &[f64], sq_tol: f64) -> Vec<usize> {
    let nr = r_mat.nrows();
    let m = orig_sq.len();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut kept = Vec::with_capacity(m);
    for (j, &osq) in orig_sq.iter().enumerate() {
        if osq <= 0.0 || !osq.is_finite() {
            continue;
        }
        let mut v: Vec<f64> = (0..nr).map(|i| r_mat[(i, j)]).collect();
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = v.iter().zip(q).map(|(&a, &b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let norm = small_l2_norm(&v);
        let norm2 = norm * norm;
        if norm2 > sq_tol * osq {
            let inv = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
            kept.push(j);
        }
    }
    kept
}

/// Columns taken largest first: see [`sweep_largest_first`].
pub(crate) struct LargestFirst {
    /// The columns, in the order in which they were taken.
    pub(crate) order: Vec<usize>,
    /// Row-major triangle: column `order[q]` is the sum of `r[t * k + q]` times basis vector `t`.
    r: Vec<f64>,
    /// The smallest share of its own sum of squares that a column had left when it was taken.
    pub(crate) least_share: f64,
    /// Whether another column had as much left as one that was taken, up to rounding.
    pub(crate) tied: bool,
}

/// From this many columns on, a sweep of cross products brings them up to date for many pivots at once.
pub(crate) const MANY_COLUMNS: usize = 100;

/// Cross products of columns of which some were taken out, for [`sweep_largest_first`].
struct LeftOver {
    /// The `m x m` cross products. With `pivots` only the rows of columns that are still there will be
    /// right, once the pivots have been subtracted.
    gram: Vec<f64>,
    m: usize,
    /// The sums of squares that are left.
    squares: Vec<f64>,
    pivots: Option<Waiting>,
}

impl LeftOver {
    fn new(gram: Vec<f64>, m: usize, many: usize) -> Self {
        let squares = (0..m).map(|j| gram[j * m + j]).collect();
        let pivots = (m >= many).then(|| Waiting::new(m));
        Self {
            gram,
            m,
            squares,
            pivots,
        }
    }

    /// Takes the column `p` out of the columns `others`. Returns its share in each column: its cross
    /// products, divided by the root of what was left of it.
    fn take(&mut self, p: usize, others: &[usize]) -> Vec<f64> {
        let m = self.m;
        let root = self.squares[p].sqrt();
        let share = |row: &[f64]| -> Vec<f64> { row.iter().map(|v| v / root).collect() };
        let Some(pivots) = &mut self.pivots else {
            let row = share(&self.gram[p * m..(p + 1) * m]);
            for &j in others.iter().filter(|&&j| row[j] != 0.0) {
                add_scaled(&mut self.gram[j * m..(j + 1) * m], -row[j], &row);
                self.squares[j] = self.gram[j * m + j];
            }
            return row;
        };
        if pivots.is_full() {
            pivots.subtract_from_matrix(&mut self.gram, |_, _| ());
        }
        let mut row = self.gram[p * m..(p + 1) * m].to_vec();
        pivots.subtract_from_row(p, &mut row);
        let row = share(&row);
        let mut factors = vec![0.0; m];
        for &j in others.iter().filter(|&&j| row[j] != 0.0) {
            factors[j] = row[j];
            self.squares[j] += -row[j] * row[j];
        }
        pivots.push(&row, &factors);
        row
    }
}

/// The rows of a column that are not zero, with their values.
type Entries = Vec<(usize, f64)>;

/// The columns that [`sweep_largest_first`] took, for taking them out of the columns that are left.
struct Taken<'a> {
    cols: &'a [&'a [f64]],
    order: &'a [usize],
    rows: &'a [Vec<f64>],
    /// The triangle of `rows` by columns: what the rows before `q` have in column `order[q]`, for each
    /// `q`.
    above: Vec<f64>,
    is_finite: bool,
    /// For columns that are nearly empty, as dummies are.
    entries: Vec<OnceLock<Option<Entries>>>,
}

impl<'a> Taken<'a> {
    fn new(cols: &'a [&'a [f64]], order: &'a [usize], rows: &'a [Vec<f64>]) -> Self {
        let above: Vec<f64> = (order.iter().enumerate())
            .flat_map(|(q, &p)| rows[..q].iter().map(move |row| row[p]))
            .collect();
        Self {
            is_finite: above.iter().all(|r| r.is_finite()),
            above,
            entries: order.iter().map(|_| OnceLock::new()).collect(),
            cols,
            order,
            rows,
        }
    }

    /// The entries of column `order[q]`, unless they are many.
    fn entries(&self, q: usize) -> Option<&[(usize, f64)]> {
        let list = || {
            let column = self.cols[self.order[q]];
            let most = column.len() / 16;
            let filled = column.iter().copied().enumerate().filter(|e| e.1 != 0.0);
            let list: Entries = filled.take(most + 1).collect();
            (list.len() <= most).then_some(list)
        };
        self.entries[q].get_or_init(list).as_deref()
    }

    /// Turns shares of the basis into shares of the columns.
    fn solve(&self, b: &mut [f64]) {
        for q in (0..b.len()).rev() {
            b[q] /= self.rows[q][self.order[q]];
            let (before, by) = (&self.above[q * q.saturating_sub(1) / 2..][..q], b[q]);
            // A share of zero changes at most the sign of zeros, and those are left out below.
            if by != 0.0 || !self.is_finite {
                add_scaled(&mut b[..q], -by, before);
            }
        }
    }

    /// `rest -= b[q] * column order[q]`, one `q` after the other. None after a cancellation.
    fn subtract(&self, b: &[f64], rest: &mut [f64], cancel: &CancelToken) -> Option<()> {
        // Zero times `b` changes nothing, unless `b` is infinite or a cell is -0.0. No step makes a
        // -0.0 of another number.
        let is_minus_zero = |e: &f64| e.to_bits() == (-0.0f64).to_bits();
        let may_skip = b.iter().all(|b| b.is_finite()) && !rest.iter().any(is_minus_zero);
        for (at, e) in rest.chunks_mut(CHUNK_SIZE).enumerate() {
            if cancel.is_cancelled() {
                return None;
            }
            let from = at * CHUNK_SIZE;
            for (q, &b) in b.iter().enumerate().filter(|(_, b)| **b != 0.0) {
                if may_skip && let Some(entries) = self.entries(q) {
                    let first = entries.partition_point(|&(i, _)| i < from);
                    for &(i, x) in &entries[first..] {
                        let Some(e) = e.get_mut(i - from) else {
                            break;
                        };
                        *e += -b * x;
                    }
                } else {
                    add_scaled(e, -b, &self.cols[self.order[q]][from..from + e.len()]);
                }
            }
        }
        Some(())
    }

    /// What is left of column `j`, and the further shares of the rows in it. None if that is too
    /// little to take the column.
    fn clear(
        &self,
        j: usize,
        weights: Option<&[f64]>,
        least: f64,
        cancel: &CancelToken,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut rest = self.cols[j].to_vec();
        let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
        // Once by the cross products, and once more for what their rounding has left.
        let mut b: Vec<f64> = self.rows.iter().map(|row| row[j]).collect();
        self.solve(&mut b);
        self.subtract(&b, &mut rest, cancel)?;
        let ss = |(i, e): (usize, &f64)| weight(i) * e * e;
        if rest.iter().enumerate().map(ss).sum::<f64>() <= least {
            return None;
        }
        for (q, &p) in self.order.iter().enumerate() {
            let terms = self.cols[p].iter().zip(&rest).enumerate();
            b[q] = terms.map(|(i, (x, e))| weight(i) * x * e).sum();
            for (row, share) in self.rows[..q].iter().zip(0..) {
                b[q] -= row[p] * b[share];
            }
            b[q] /= self.rows[q][p];
        }
        let further = b.clone();
        self.solve(&mut b);
        self.subtract(&b, &mut rest, cancel)?;
        Some((rest, further))
    }
}

/// Takes the column with the largest sum of squares left, removes it from the others, and so on,
/// until at most `share` of the largest is left. Near ties go to the earlier column. The sum of
/// squares `constant` of a constant counts for the largest. Black-box Stata 19.5: if the constant
/// itself is too small beside the columns, the column taken last goes with it.
///
/// The cross products decide as long as more than a millionth of a column is left. What is left of
/// the others comes from the data.
pub(crate) fn sweep_largest_first(
    cols: &[&[f64]],
    weights: Option<&[f64]>,
    constant: f64,
    share: f64,
    threads: usize,
    cancel: &CancelToken,
) -> Result<LargestFirst, SessionError> {
    const SAFE_SHARE: f64 = 1e-6;
    let m = cols.len();
    let gram = stream_uncentered_gram(cols, None, weights, threads, cancel)?.gram;
    let mut products = LeftOver::new(gram, m, MANY_COLUMNS);
    let first = products.squares.clone();
    let least = share * first.iter().copied().fold(constant, f64::max);
    let mut tied = false;
    let mut largest = |left: &[f64]| {
        let mut pick = 0;
        for at in 1..left.len() {
            if left[at] > left[pick] * (1.0 + 1e-10) {
                pick = at;
            }
        }
        let near = left.iter().filter(|&&l| l > left[pick] * (1.0 - 1e-5));
        tied |= left[pick] > least && near.count() > 1;
        pick
    };
    let mut waiting: Vec<usize> = (0..m).collect();
    let mut order: Vec<usize> = Vec::new();
    // The rows of the triangle, by the number of the column.
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut least_share = 1.0f64;
    while !waiting.is_empty() {
        let left: Vec<f64> = waiting.iter().map(|&j| products.squares[j]).collect();
        let pick = largest(&left);
        let (p, d) = (waiting[pick], left[pick]);
        if d.is_nan() || d <= least.max(SAFE_SHARE * first[p]) {
            break;
        }
        waiting.remove(pick);
        order.push(p);
        rows.push(products.take(p, &waiting));
        least_share = least_share.min(d / first[p]);
    }

    let mut rest: Vec<Vec<f64>> = Vec::new();
    if !waiting.is_empty() {
        let taken = Taken::new(cols, &order, &rows);
        let clear = |j: usize| taken.clear(j, weights, least, cancel);
        let mut cleared: Vec<_> = waiting.iter().map(|&j| (j, None)).collect();
        for_each_task(threads, cleared.iter_mut().collect(), |(j, found)| {
            *found = clear(*j);
        });
        if cancel.is_cancelled() {
            return Err(SessionError::interrupted());
        }
        waiting.clear();
        for (j, found) in cleared {
            if let Some((left, further)) = found {
                for (row, more) in rows.iter_mut().zip(further) {
                    row[j] += more;
                }
                waiting.push(j);
                rest.push(left);
            }
        }
    }
    if !waiting.is_empty() {
        let slices: Vec<&[f64]> = rest.iter().map(Vec::as_slice).collect();
        let factor = chunked_tsqr_factor(&slices, None, None, None, weights, threads, cancel)?;
        let mut rest: Vec<Vec<f64>> = (0..rest.len())
            .map(|c| (0..factor.nrows()).map(|i| factor[(i, c)]).collect())
            .collect();
        let known = order.len();
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let remove = |v: &mut [f64], q: &[f64]| -> f64 {
            let part: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            add_scaled(v, -part, q);
            part
        };
        while !waiting.is_empty() {
            let left: Vec<f64> = rest.iter().map(|v| small_l2_norm(v).powi(2)).collect();
            let pick = largest(&left);
            if left[pick].is_nan() || left[pick] <= least {
                break;
            }
            let (p, mut v) = (waiting.remove(pick), rest.remove(pick));
            // Rounding leaves something of the basis in a column that lost most of its size.
            for (q, u) in basis.iter().enumerate() {
                rows[known + q][p] += remove(&mut v, u);
            }
            let norm = small_l2_norm(&v);
            for u in &mut v {
                *u /= norm;
            }
            let mut row = vec![0.0; m];
            row[p] = norm;
            for (&j, other) in waiting.iter().zip(&mut rest) {
                row[j] = remove(other, &v);
            }
            order.push(p);
            rows.push(row);
            basis.push(v);
            least_share = least_share.min(norm * norm / first[p]);
        }
    }
    if constant <= least {
        order.pop();
    }
    let k = order.len();
    let mut r = vec![0.0; k * k];
    for t in 0..k {
        for q in t..k {
            r[t * k + q] = rows[t][order[q]];
        }
    }
    Ok(LargestFirst {
        order,
        r,
        least_share,
        tied,
    })
}

impl LargestFirst {
    /// Turns the data columns, in the order of `self.order`, into the basis.
    pub(crate) fn to_basis(&self, cols: &mut [Vec<f64>]) {
        let k = cols.len();
        for q in 0..k {
            let (earlier, rest) = cols.split_at_mut(q);
            for (t, basis) in earlier.iter().enumerate() {
                add_scaled(&mut rest[0], -self.r[t * k + q], basis);
            }
            for u in &mut rest[0] {
                *u /= self.r[q * k + q];
            }
        }
    }

    /// The first rows of `m`, `width` wide, are coefficients of the basis. They become those of the
    /// data columns, which then stand in ascending order. The other rows stay.
    pub(crate) fn undo(&self, m: &mut [f64], width: usize) {
        let k = self.order.len();
        for q in (0..k).rev() {
            let (upper, later) = m.split_at_mut((q + 1) * width);
            let row = &mut upper[q * width..];
            for (t, solved) in (q + 1..k).zip(later.chunks_exact(width)) {
                add_scaled(row, -self.r[q * k + t], solved);
            }
            for u in row {
                *u /= self.r[q * k + q];
            }
        }
        let mut at: Vec<usize> = (0..k).collect();
        at.sort_unstable_by_key(|&q| self.order[q]);
        let solved = m[..k * width].to_vec();
        for (row, &q) in m.chunks_exact_mut(width).zip(&at) {
            row.copy_from_slice(&solved[q * width..(q + 1) * width]);
        }
    }

    /// The same for both sides of a covariance matrix.
    pub(crate) fn undo_covariance(&self, v: &mut [f64]) {
        let p = v.len().isqrt();
        for _ in 0..2 {
            self.undo(v, p);
            for a in 0..p {
                for b in 0..a {
                    v.swap(a * p + b, b * p + a);
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                let mean = 0.5 * (v[a * p + b] + v[b * p + a]);
                v[a * p + b] = mean;
                v[b * p + a] = mean;
            }
        }
    }
}

/// Sequential (varlist-order) collinearity screening matching `ml_common::screen_collinear`
/// (`has_constant = true` projects out `_cons` / `implicit_constant` first and compares centered
/// residual squared norm against raw uncentered squared norm `G_c[(j,j)] + w_sum * mean_j^2`,
/// unless `compare_against_centered = true`, as in `xtreg` within-panel screening).
#[allow(clippy::too_many_arguments)]
pub(crate) fn screen_collinear_sequential<'a, C: DesignColumn<'a>>(
    x_cols: &[C],
    n_rows_hint: usize,
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
    has_constant: bool,
    compare_against_centered: bool,
    sq_tol: f64,
    threads: usize,
    cancel: &CancelToken,
) -> Result<SequentialScreenResult, SessionError> {
    let m = x_cols.len();
    let n_rows = match rows {
        Some(r) => r.len(),
        None => x_cols.first().map_or(n_rows_hint, |c| c.n_rows()),
    };
    if n_rows == 0 {
        return Ok(SequentialScreenResult {
            kept_slots: Vec::new(),
            keep_constant: false,
            used_tsqr_fallback: false,
        });
    }
    if m == 0 {
        let w_sum: f64 = match (rows, weights) {
            (None, None) => n_rows as f64,
            (None, Some(ws)) => ws[..n_rows].iter().sum(),
            (Some(ridx), None) => ridx.len() as f64,
            (Some(ridx), Some(ws)) => ridx.iter().map(|&i| ws[i]).sum(),
        };
        return Ok(SequentialScreenResult {
            kept_slots: Vec::new(),
            keep_constant: has_constant && w_sum > 0.0,
            used_tsqr_fallback: false,
        });
    }

    let exact = |weights: Option<&[f64]>,
                 plain: Option<&[f64]>|
     -> Result<Option<SequentialScreenResult>, SessionError> {
        let limit = Some(sq_tol);
        let factor = exact_factor(
            x_cols,
            m,
            weights,
            has_constant,
            limit,
            plain,
            threads,
            cancel,
        )?;
        let kept = factor
            .and_then(|factor| screen_by_exact_factor(factor, compare_against_centered, sq_tol));
        Ok(kept.map(|kept_slots| SequentialScreenResult {
            kept_slots,
            keep_constant: has_constant,
            used_tsqr_fallback: false,
        }))
    };
    let exact_first = rows.is_none() && is_mostly_dummies(x_cols, m);
    if exact_first && let Some(screened) = exact(weights, None)? {
        return Ok(screened);
    }
    if let Some(rows) = rows
        && m >= MIN_LISTED
        && is_mostly_dummies(x_cols, m)
        && let Some(weights) = weights_in_all_rows(x_cols, rows, weights)
        && let Some(screened) = exact(Some(&weights), None)?
    {
        return Ok(screened);
    }

    if has_constant {
        let cg = stream_centered_gram(x_cols, rows, weights, threads, cancel)?;
        let keep_constant = cg.w_sum > 0.0;
        let orig_sq: Vec<f64> = (0..m)
            .map(|j| {
                let c_sq = cg.gram[j * m + j];
                if compare_against_centered {
                    c_sq
                } else {
                    c_sq + cg.w_sum * cg.means[j] * cg.means[j]
                }
            })
            .collect();
        // Omit candidates whose plain weighted sum of squares overflows (`!is_finite()`),
        // underflows to zero, or is subnormal (`!(1/d).is_finite()`) before both the Gram
        // screen and overflow-safe TSQR (prevents overflow/underflow resurrection and subnormal
        // inverse blowups; note Stata's own tiny-scale cutoff is relative at ~1e-12).
        let valid_slots: Vec<usize> = (0..m)
            .filter(|&j| {
                let d = orig_sq[j];
                d.is_finite() && d > 0.0 && (1.0 / d).is_finite()
            })
            .collect();
        // The length of a column and, with a hundredth, that of what was taken off its values: they
        // are rounded once when their mean is taken off, and added up over many rows after that.
        let reach: Vec<f64> = (0..m)
            .map(|j| {
                cg.gram[j * m + j].sqrt() + 0.01 * (cg.w_sum.sqrt() * cg.shifted_means[j]).abs()
            })
            .collect();
        if valid_slots.is_empty() {
            return Ok(SequentialScreenResult {
                kept_slots: Vec::new(),
                keep_constant,
                used_tsqr_fallback: false,
            });
        }
        if valid_slots.len() == m {
            if let Some(kept_slots) = try_gram_sequential_screen(
                &cg.gram,
                &orig_sq,
                &cg.max_abs_dev,
                Some(&reach),
                m,
                sq_tol,
            ) {
                return Ok(SequentialScreenResult {
                    kept_slots,
                    keep_constant,
                    used_tsqr_fallback: false,
                });
            }
        } else {
            let mv = valid_slots.len();
            let sub_gram = extract_sub_gram(&cg.gram, m, &valid_slots);
            let sub_orig_sq: Vec<f64> = valid_slots.iter().map(|&j| orig_sq[j]).collect();
            let sub_max_abs: Vec<f64> = valid_slots.iter().map(|&j| cg.max_abs_dev[j]).collect();
            let sub_reach: Vec<f64> = valid_slots.iter().map(|&j| reach[j]).collect();
            if let Some(sub_kept) = try_gram_sequential_screen(
                &sub_gram,
                &sub_orig_sq,
                &sub_max_abs,
                Some(&sub_reach),
                mv,
                sq_tol,
            ) {
                let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
                return Ok(SequentialScreenResult {
                    kept_slots,
                    keep_constant,
                    used_tsqr_fallback: false,
                });
            }
        }

        if rows.is_none()
            && !exact_first
            && let Some(screened) = exact(weights, Some(&cg.gram))?
        {
            return Ok(screened);
        }

        // TSQR fallback on valid centered columns (`(col - p0) - shifted_mean`) preserves 16-digit
        // precision on `x + 1e12` and `1e5 + _n` vs `1e7 + _n` while never resurrecting
        // overflow/underflow columns.
        let sub_cols: Vec<C> = valid_slots.iter().map(|&j| x_cols[j]).collect();
        let sub_pivots: Vec<f64> = valid_slots.iter().map(|&j| cg.pivots[j]).collect();
        let sub_shifted: Vec<f64> = valid_slots.iter().map(|&j| cg.shifted_means[j]).collect();
        let sub_orig_sq: Vec<f64> = valid_slots.iter().map(|&j| orig_sq[j]).collect();
        let r_all = chunked_tsqr_factor(
            &sub_cols,
            rows,
            Some(&sub_pivots),
            Some(&sub_shifted),
            weights,
            threads,
            cancel,
        )?;
        let sub_kept = sequential_mgs_on_small_matrix(&r_all, &sub_orig_sq, sq_tol);
        let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
        Ok(SequentialScreenResult {
            kept_slots,
            keep_constant,
            used_tsqr_fallback: true,
        })
    } else {
        let ug = stream_uncentered_gram(x_cols, rows, weights, threads, cancel)?;
        let orig_sq: Vec<f64> = (0..m).map(|j| ug.gram[j * m + j]).collect();
        let valid_slots: Vec<usize> = (0..m)
            .filter(|&j| {
                let d = orig_sq[j];
                d.is_finite() && d > 0.0 && (1.0 / d).is_finite()
            })
            .collect();
        if valid_slots.is_empty() {
            return Ok(SequentialScreenResult {
                kept_slots: Vec::new(),
                keep_constant: false,
                used_tsqr_fallback: false,
            });
        }
        let reach: Vec<f64> = orig_sq.iter().map(|square| square.sqrt()).collect();
        if valid_slots.len() == m {
            if let Some(kept_slots) =
                try_gram_sequential_screen(&ug.gram, &orig_sq, &ug.max_abs, Some(&reach), m, sq_tol)
            {
                return Ok(SequentialScreenResult {
                    kept_slots,
                    keep_constant: false,
                    used_tsqr_fallback: false,
                });
            }
        } else {
            let mv = valid_slots.len();
            let sub_gram = extract_sub_gram(&ug.gram, m, &valid_slots);
            let sub_orig_sq: Vec<f64> = valid_slots.iter().map(|&j| orig_sq[j]).collect();
            let sub_max_abs: Vec<f64> = valid_slots.iter().map(|&j| ug.max_abs[j]).collect();
            let sub_reach: Vec<f64> = valid_slots.iter().map(|&j| reach[j]).collect();
            if let Some(sub_kept) = try_gram_sequential_screen(
                &sub_gram,
                &sub_orig_sq,
                &sub_max_abs,
                Some(&sub_reach),
                mv,
                sq_tol,
            ) {
                let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
                return Ok(SequentialScreenResult {
                    kept_slots,
                    keep_constant: false,
                    used_tsqr_fallback: false,
                });
            }
        }
        if rows.is_none()
            && !exact_first
            && let Some(screened) = exact(weights, Some(&ug.gram))?
        {
            return Ok(screened);
        }
        let sub_cols: Vec<C> = valid_slots.iter().map(|&j| x_cols[j]).collect();
        let sub_orig_sq: Vec<f64> = valid_slots.iter().map(|&j| orig_sq[j]).collect();
        let r_all = chunked_tsqr_factor(&sub_cols, rows, None, None, weights, threads, cancel)?;
        let sub_kept = sequential_mgs_on_small_matrix(&r_all, &sub_orig_sq, sq_tol);
        let kept_slots: Vec<usize> = sub_kept.into_iter().map(|s| valid_slots[s]).collect();
        Ok(SequentialScreenResult {
            kept_slots,
            keep_constant: false,
            used_tsqr_fallback: true,
        })
    }
}

pub(crate) type WlsGramSolution = (Vec<f64>, Mat<f64>, Vec<f64>, f64, bool);

/// The regression of the last column of `factor` on all others.
fn exact_full_rank(factor: &ExactFactor, centered: bool) -> WlsGramSolution {
    let mut x_means = factor.means();
    let y_mean = x_means.pop().unwrap_or(0.0);
    if !centered {
        x_means.clear();
    }
    let b = factor.coefficients(factor.kept.len());
    let xtx_inv = factor.inverse_products();
    (b, xtx_inv, x_means, y_mean, true)
}

/// Full-rank (already screened) WLS + `(X' W X)^{-1}` via streaming Gram + Cholesky with automatic
/// condition-guarded chunked TSQR fallback. Used by `areg` and `rreg`.
pub(crate) fn solve_wls_gram_or_tsqr(
    x_cols: &[&[f64]],
    y: &[f64],
    weights: Option<&[f64]>,
    centered: bool,
    threads: usize,
    cancel: &CancelToken,
) -> Result<WlsGramSolution, SessionError> {
    let k = x_cols.len();
    if k == 0 {
        let y_mean = if centered {
            let cg = stream_centered_gram(&[y], None, weights, threads, cancel)?;
            cg.means[0]
        } else {
            0.0
        };
        return Ok((
            Vec::new(),
            Mat::<f64>::zeros(0, 0),
            Vec::new(),
            y_mean,
            false,
        ));
    }

    let mut aug_cols: Vec<&[f64]> = Vec::with_capacity(k + 1);
    aug_cols.extend_from_slice(x_cols);
    aug_cols.push(y);

    let exact = |plain: Option<&[f64]>| -> Result<Option<WlsGramSolution>, SessionError> {
        let factor = exact_factor(
            &aug_cols, k, weights, centered, None, plain, threads, cancel,
        )?;
        Ok(factor.map(|factor| exact_full_rank(&factor, centered)))
    };
    let exact_first = is_mostly_dummies(&aug_cols, k);
    if exact_first && let Some(solution) = exact(None)? {
        return Ok(solution);
    }
    let (g_aug, max_abs, x_means, y_mean, pivots, shifted_means) = if centered {
        let cg = stream_centered_gram(&aug_cols, None, weights, threads, cancel)?;
        (
            cg.gram,
            cg.max_abs_dev,
            cg.means[..k].to_vec(),
            cg.means[k],
            Some(cg.pivots),
            Some(cg.shifted_means),
        )
    } else {
        let ug = stream_uncentered_gram(&aug_cols, None, weights, threads, cancel)?;
        (ug.gram, ug.max_abs, Vec::new(), 0.0, None, None)
    };

    if let Some((b, xtx_inv)) = try_cholesky_full_rank(&g_aug, &max_abs, k) {
        return Ok((b, xtx_inv, x_means, y_mean, false));
    }

    if !exact_first && let Some(solution) = exact(Some(&g_aug))? {
        return Ok(solution);
    }
    let r_all = chunked_tsqr_factor(
        &aug_cols,
        None,
        pivots.as_deref(),
        shifted_means.as_deref(),
        weights,
        threads,
        cancel,
    )?;
    let all_slots: Vec<usize> = (0..k).collect();
    let (b, xtx_inv) = solve_small_tsqr_lstsq(&r_all, &all_slots, k);
    Ok((b, xtx_inv, x_means, y_mean, true))
}

pub(crate) fn invert_square_gauss_jordan(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| {
            m[x * n + col]
                .abs()
                .partial_cmp(&m[y * n + col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if !m[pivot * n + col].is_finite() || m[pivot * n + col].abs() < 1e-300 {
            return None;
        }
        if pivot != col {
            for j in 0..n {
                m.swap(pivot * n + j, col * n + j);
                inv.swap(pivot * n + j, col * n + j);
            }
        }
        let pv = m[col * n + col];
        for j in 0..n {
            m[col * n + j] /= pv;
            inv[col * n + j] /= pv;
        }
        for r in 0..n {
            if r != col {
                let f = m[r * n + col];
                if f != 0.0 {
                    for j in 0..n {
                        m[r * n + j] -= f * m[col * n + j];
                        inv[r * n + j] -= f * inv[col * n + j];
                    }
                }
            }
        }
    }
    if inv.iter().all(|v| v.is_finite()) {
        Some(inv)
    } else {
        None
    }
}

/// Full-rank WLS via streaming Gram + Gauss-Jordan normal-equation inverse when well-conditioned
/// (`cond <= GRAM_MAX_COND`), falling back to TSQR otherwise.
///
/// Preserves Stata `xtreg, fe`'s exact `invsym(X'X) * X'y` last-ULP rounding on cancellation-
/// sensitive large-offset panels (e.g. `1e8 + d * 2^-20`) where original-scale prediction
/// `y - (x'b + _cons)` amplifies 1-ULP slope differences into `RSS` and `F_f`.
pub(crate) fn solve_wls_gram_normal_eq_or_tsqr(
    x_cols: &[&[f64]],
    y: &[f64],
    weights: Option<&[f64]>,
    centered: bool,
    threads: usize,
    cancel: &CancelToken,
) -> Result<WlsGramSolution, SessionError> {
    let k = x_cols.len();
    if k == 0 {
        let y_mean = if centered {
            let cg = stream_centered_gram(&[y], None, weights, threads, cancel)?;
            cg.means[0]
        } else {
            0.0
        };
        return Ok((
            Vec::new(),
            Mat::<f64>::zeros(0, 0),
            Vec::new(),
            y_mean,
            false,
        ));
    }

    let mut aug_cols: Vec<&[f64]> = Vec::with_capacity(k + 1);
    aug_cols.extend_from_slice(x_cols);
    aug_cols.push(y);

    let exact = |plain: Option<&[f64]>| -> Result<Option<WlsGramSolution>, SessionError> {
        let factor = exact_factor(
            &aug_cols, k, weights, centered, None, plain, threads, cancel,
        )?;
        Ok(factor.map(|factor| exact_full_rank(&factor, centered)))
    };
    let exact_first = is_mostly_dummies(&aug_cols, k);
    if exact_first && let Some(solution) = exact(None)? {
        return Ok(solution);
    }
    let (g_aug, max_abs, x_means, y_mean, pivots, shifted_means) = if centered {
        let cg = stream_centered_gram(&aug_cols, None, weights, threads, cancel)?;
        (
            cg.gram,
            cg.max_abs_dev,
            cg.means[..k].to_vec(),
            cg.means[k],
            Some(cg.pivots),
            Some(cg.shifted_means),
        )
    } else {
        let ug = stream_uncentered_gram(&aug_cols, None, weights, threads, cancel)?;
        (ug.gram, ug.max_abs, Vec::new(), 0.0, None, None)
    };

    let p = k + 1;
    if g_aug.iter().all(|v| v.is_finite())
        && try_cholesky_upper_from_gram(&g_aug, p, &max_abs, k).is_some()
    {
        let mut xtx = vec![0.0f64; k * k];
        let mut xty = vec![0.0f64; k];
        for a in 0..k {
            xty[a] = g_aug[a * p + k];
            for b in 0..k {
                xtx[a * k + b] = g_aug[a * p + b];
            }
        }
        if let Some(inv_flat) = invert_square_gauss_jordan(&xtx, k) {
            let b: Vec<f64> = (0..k)
                .map(|a| (0..k).map(|c| inv_flat[a * k + c] * xty[c]).sum())
                .collect();
            if b.iter().all(|v| v.is_finite()) {
                let mut xtx_inv = Mat::<f64>::zeros(k, k);
                for a in 0..k {
                    for c in 0..k {
                        xtx_inv[(a, c)] = inv_flat[a * k + c];
                    }
                }
                return Ok((b, xtx_inv, x_means, y_mean, false));
            }
        }
    }

    if !exact_first && let Some(solution) = exact(Some(&g_aug))? {
        return Ok(solution);
    }
    let r_all = chunked_tsqr_factor(
        &aug_cols,
        None,
        pivots.as_deref(),
        shifted_means.as_deref(),
        weights,
        threads,
        cancel,
    )?;
    let all_slots: Vec<usize> = (0..k).collect();
    let (b, xtx_inv) = solve_small_tsqr_lstsq(&r_all, &all_slots, k);
    Ok((b, xtx_inv, x_means, y_mean, true))
}

/// `(X'WX)^-1`, the means of the regressors, and whether more than plain products were needed.
type InverseAndMeans = (Mat<f64>, Vec<f64>, bool);

/// Compute `(X' W X)^{-1}` only (without `y`) via streaming Gram + Cholesky with automatic
/// condition-guarded chunked TSQR fallback.
pub(crate) fn invert_gram_or_tsqr(
    x_cols: &[&[f64]],
    weights: Option<&[f64]>,
    centered: bool,
    threads: usize,
    cancel: &CancelToken,
) -> Result<InverseAndMeans, SessionError> {
    let k = x_cols.len();
    if k == 0 {
        return Ok((Mat::<f64>::zeros(0, 0), Vec::new(), false));
    }
    let exact = |plain: Option<&[f64]>| -> Result<Option<InverseAndMeans>, SessionError> {
        let factor = exact_factor(x_cols, k, weights, centered, None, plain, threads, cancel)?;
        Ok(factor.map(|factor| {
            let means = if centered { factor.means() } else { Vec::new() };
            (factor.inverse_products(), means, true)
        }))
    };
    let exact_first = is_mostly_dummies(x_cols, k);
    if exact_first && let Some(inverse) = exact(None)? {
        return Ok(inverse);
    }
    let (g, max_abs, x_means, pivots, shifted_means) = if centered {
        let cg = stream_centered_gram(x_cols, None, weights, threads, cancel)?;
        (
            cg.gram,
            cg.max_abs_dev,
            cg.means,
            Some(cg.pivots),
            Some(cg.shifted_means),
        )
    } else {
        let ug = stream_uncentered_gram(x_cols, None, weights, threads, cancel)?;
        (ug.gram, ug.max_abs, Vec::new(), None, None)
    };

    if let Some(inv) = try_cholesky_inverse_only(&g, &max_abs, k) {
        return Ok((inv, x_means, false));
    }

    if !exact_first && let Some(inverse) = exact(Some(&g))? {
        return Ok(inverse);
    }
    let r_all = chunked_tsqr_factor(
        x_cols,
        None,
        pivots.as_deref(),
        shifted_means.as_deref(),
        weights,
        threads,
        cancel,
    )?;
    let thin_r = if r_all.nrows() >= k {
        r_all.subrows(0, k).to_owned()
    } else {
        r_all
    };
    let inv = if k == 1 {
        let r00 = thin_r[(0, 0)];
        let mut m = Mat::<f64>::zeros(1, 1);
        if r00 != 0.0 && r00.is_finite() {
            let v = 1.0 / r00;
            m[(0, 0)] = v * v;
        }
        m
    } else {
        dense::inverse_of_cross_product(thin_r.as_ref())
    };
    clear_upper_avx_state();
    Ok((inv, x_means, true))
}

fn try_cholesky_upper_from_gram(
    g: &[f64],
    stride: usize,
    max_abs: &[f64],
    k: usize,
) -> Option<Vec<f64>> {
    if k == 0 {
        return Some(Vec::new());
    }
    let mut col_norms = Vec::with_capacity(k);
    for j in 0..k {
        let d = g[j * stride + j];
        if !d.is_finite() || d <= 0.0 || (d == 0.0 && max_abs[j] > 0.0) {
            return None;
        }
        col_norms.push(d.sqrt());
    }
    let mut r = vec![0.0f64; k * k];
    for i in 0..k {
        let mut diag = g[i * stride + i];
        for t in 0..i {
            let v = r[t * k + i];
            diag -= v * v;
        }
        if !diag.is_finite() || diag <= 1e-12 * g[i * stride + i] {
            return None;
        }
        let r_ii = diag.sqrt();
        r[i * k + i] = r_ii;
        let inv_rii = 1.0 / r_ii;
        for j in (i + 1)..k {
            let mut sum = g[i * stride + j];
            for t in 0..i {
                sum -= r[t * k + i] * r[t * k + j];
            }
            let val = sum * inv_rii;
            if !val.is_finite() {
                return None;
            }
            r[i * k + j] = val;
        }
    }
    let cond = scaled_upper_triangular_cond_inf(&r, &col_norms, k)?;
    if cond > GRAM_MAX_COND {
        return None;
    }
    Some(r)
}

fn try_cholesky_inverse_only(g: &[f64], max_abs: &[f64], k: usize) -> Option<Mat<f64>> {
    if g.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if k == 1 {
        let g00 = g[0];
        if !g00.is_finite() || g00 <= 0.0 || (g00 == 0.0 && max_abs[0] > 0.0) {
            return None;
        }
        let inv00 = 1.0 / g00;
        if !inv00.is_finite() {
            return None;
        }
        let mut inv = Mat::<f64>::zeros(1, 1);
        inv[(0, 0)] = inv00;
        return Some(inv);
    }
    let r = try_cholesky_upper_from_gram(g, k, max_abs, k)?;
    let r_inv = invert_upper_triangular_row_major(&r, k)?;
    let mut inv = Mat::<f64>::zeros(k, k);
    for a in 0..k {
        for b in a..k {
            let mut acc = 0.0f64;
            for t in b..k {
                acc += r_inv[a * k + t] * r_inv[b * k + t];
            }
            if !acc.is_finite() {
                return None;
            }
            inv[(a, b)] = acc;
            inv[(b, a)] = acc;
        }
    }
    Some(inv)
}

fn try_cholesky_full_rank(
    g_aug: &[f64],
    max_abs: &[f64],
    k: usize,
) -> Option<(Vec<f64>, Mat<f64>)> {
    let p = k + 1;
    if g_aug.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if k == 1 {
        let g00 = g_aug[0];
        let g01 = g_aug[1];
        if !g00.is_finite() || g00 <= 0.0 || (g00 == 0.0 && max_abs[0] > 0.0) {
            return None;
        }
        let inv00 = 1.0 / g00;
        let b0 = inv00 * g01;
        if !inv00.is_finite() || !b0.is_finite() {
            return None;
        }
        let mut xtx_inv = Mat::<f64>::zeros(1, 1);
        xtx_inv[(0, 0)] = inv00;
        return Some((vec![b0], xtx_inv));
    }
    let r = try_cholesky_upper_from_gram(g_aug, p, max_abs, k)?;
    let mut c = vec![0.0f64; k];
    for i in 0..k {
        let mut sum = g_aug[i * p + k];
        for t in 0..i {
            sum -= r[t * k + i] * c[t];
        }
        let val = sum / r[i * k + i];
        if !val.is_finite() {
            return None;
        }
        c[i] = val;
    }
    let mut b = vec![0.0f64; k];
    for i in (0..k).rev() {
        let mut sum = c[i];
        for j in (i + 1)..k {
            sum -= r[i * k + j] * b[j];
        }
        let val = sum / r[i * k + i];
        if !val.is_finite() {
            return None;
        }
        b[i] = val;
    }
    let r_inv = invert_upper_triangular_row_major(&r, k)?;
    let mut xtx_inv = Mat::<f64>::zeros(k, k);
    for a in 0..k {
        for b_idx in a..k {
            let mut acc = 0.0f64;
            for t in b_idx..k {
                acc += r_inv[a * k + t] * r_inv[b_idx * k + t];
            }
            if !acc.is_finite() {
                return None;
            }
            xtx_inv[(a, b_idx)] = acc;
            xtx_inv[(b_idx, a)] = acc;
        }
    }
    Some((b, xtx_inv))
}

/// Compute pooled centered regression `RSS / TSS` via streaming Gram + Cholesky with TSQR fallback
/// (replaces full-`N` MGS in `areg_aux_shares`).
pub(crate) fn pooled_centered_rss_share(
    y: &[f64],
    xs: &[&[f64]],
    weights: Option<&[f64]>,
    threads: usize,
    cancel: &CancelToken,
) -> Result<Option<(f64, f64)>, SessionError> {
    let m = xs.len();
    let mut aug: Vec<&[f64]> = Vec::with_capacity(m + 1);
    aug.extend_from_slice(xs);
    aug.push(y);

    let exact = |plain: Option<&[f64]>| -> Result<Option<(f64, f64)>, SessionError> {
        let factor = exact_factor(&aug, m, weights, true, Some(1e-18), plain, threads, cancel)?;
        Ok(factor.and_then(|factor| Some((factor.rest(m)?, factor.squares[m]))))
    };
    let exact_first = is_mostly_dummies(&aug, m);
    if exact_first && let Some(shares) = exact(None)? {
        return Ok(Some(shares));
    }
    let cg = stream_centered_gram(&aug, None, weights, threads, cancel)?;
    let p = m + 1;
    if !cg.w_sum.is_finite() || cg.w_sum <= 0.0 {
        return Ok(None);
    }
    let tss = cg.gram[m * p + m];
    if !tss.is_finite() || tss <= 0.0 {
        return Ok(None);
    }
    if m == 0 {
        return Ok(Some((tss, tss)));
    }

    // Extract the `m × m` centered X Gram block for sequential screening (`rel_norm > 1e-9`,
    // i.e. `sq_tol = 1e-18`, matching `areg_aux_shares`'s `norm > 1e-9 * original`).
    let mut gx = vec![0.0f64; m * m];
    let mut orig_sq = vec![0.0f64; m];
    for i in 0..m {
        orig_sq[i] = cg.gram[i * p + i];
        for j in 0..m {
            gx[i * m + j] = cg.gram[i * p + j];
        }
    }
    if let Some(kept_slots) =
        try_gram_sequential_screen(&gx, &orig_sq, &cg.max_abs_dev[..m], None, m, 1e-18)
    {
        let k = kept_slots.len();
        if k == 0 {
            return Ok(Some((tss, tss)));
        }
        let mut g_sub = vec![0.0f64; (k + 1) * (k + 1)];
        let mut sub_max = vec![0.0f64; k + 1];
        for (a, &sa) in kept_slots.iter().enumerate() {
            sub_max[a] = cg.max_abs_dev[sa];
            for (b, &sb) in kept_slots.iter().enumerate() {
                g_sub[a * (k + 1) + b] = cg.gram[sa * p + sb];
            }
            let gy = cg.gram[sa * p + m];
            g_sub[a * (k + 1) + k] = gy;
            g_sub[k * (k + 1) + a] = gy;
        }
        sub_max[k] = cg.max_abs_dev[m];
        g_sub[k * (k + 1) + k] = tss;

        if let Some((b_coef, _)) = try_cholesky_full_rank(&g_sub, &sub_max, k) {
            let mut explained = 0.0f64;
            for (a, &sa) in kept_slots.iter().enumerate() {
                explained += b_coef[a] * cg.gram[sa * p + m];
            }
            let rss_gram = (tss - explained).max(0.0);
            if rss_gram.is_finite() && rss_gram >= GRAM_RSS_MIN_SHARE * tss {
                return Ok(Some((rss_gram, tss)));
            }
        }
    }

    if !exact_first && let Some(shares) = exact(Some(&cg.gram))? {
        return Ok(Some(shares));
    }
    // TSQR fallback: Householder `R_all` preserves `||y_c - Q Q' y_c||_2^2` without cancellation!
    let r_all = chunked_tsqr_factor(
        &aug,
        None,
        Some(&cg.pivots),
        Some(&cg.shifted_means),
        weights,
        threads,
        cancel,
    )?;
    let nr = r_all.nrows();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    for j in 0..m {
        let mut v: Vec<f64> = (0..nr).map(|i| r_all[(i, j)]).collect();
        let original = small_l2_norm(&v);
        if original <= 0.0 || !original.is_finite() {
            continue;
        }
        for _ in 0..2 {
            for q in &basis {
                let c: f64 = v.iter().zip(q).map(|(&a, &b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= c * qi;
                }
            }
        }
        let norm = small_l2_norm(&v);
        if norm > 1e-9 * original {
            let inv = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
        }
    }
    let mut r_y: Vec<f64> = (0..nr).map(|i| r_all[(i, m)]).collect();
    for _ in 0..2 {
        for q in &basis {
            let c: f64 = r_y.iter().zip(q).map(|(&a, &b)| a * b).sum();
            for (ri, &qi) in r_y.iter_mut().zip(q) {
                *ri -= c * qi;
            }
        }
    }
    let rn = small_l2_norm(&r_y);
    Ok(Some((rn * rn, tss)))
}

/// Compute `C = Q_z' Q_y` (`r_z × ky`) and `n_zero_y` for Anderson / Cragg-Donald / Kleibergen-Paap
/// canonical correlations (`iv.rs`) using cache-resident chunked TSQR on `[exog | endog | inst]`
/// instead of full-`N` double-reorthogonalized MGS.
///
/// By orthogonal invariance of Householder `Q' Q = I`, running MGS on the tiny `(k_tot × k_tot)`
/// `R_all` factor produces identical orthonormal bases and squared canonical correlations `C' C`
/// in microseconds.
pub(crate) fn canonical_correlation_cross_matrix(
    exog: &[&[f64]],
    endog: &[&[f64]],
    inst: &[&[f64]],
    sqrt_w: &[f64],
    threads: usize,
    cancel: &CancelToken,
) -> Result<(Vec<f64>, usize, usize, usize), SessionError> {
    let k_ex = exog.len();
    let k_y = endog.len();
    let k_z = inst.len();
    let k_tot = k_ex + k_y + k_z;
    if k_y == 0 || k_z == 0 || sqrt_w.is_empty() {
        return Ok((Vec::new(), 0, 0, k_y));
    }

    let mut all_cols: Vec<&[f64]> = Vec::with_capacity(k_tot);
    all_cols.extend_from_slice(exog);
    all_cols.extend_from_slice(endog);
    all_cols.extend_from_slice(inst);

    let all_unit = sqrt_w.iter().all(|&sw| sw == 1.0);
    let weight = if all_unit {
        TsqrWeight::None
    } else {
        TsqrWeight::SqrtWeights(sqrt_w)
    };

    let r_all = chunked_tsqr_factor_inner(
        &all_cols,
        false,
        sqrt_w.len(),
        None,
        None,
        None,
        weight,
        threads,
        cancel,
    )?;
    let nr = r_all.nrows();

    let residualize_small = |col_idx: usize, basis: &[Vec<f64>]| -> Vec<f64> {
        let mut r: Vec<f64> = (0..nr).map(|i| r_all[(i, col_idx)]).collect();
        for _ in 0..2 {
            for q in basis {
                let dot: f64 = r.iter().zip(q).map(|(&a, &b)| a * b).sum();
                for (ri, &qi) in r.iter_mut().zip(q) {
                    *ri -= dot * qi;
                }
            }
        }
        r
    };

    // Orthonormal basis for `exog` (matching `gs_try_append` thresholds: `norm0 > 1e-12`,
    // `r_norm > 1e-11 * norm0`).
    let mut q_ex: Vec<Vec<f64>> = Vec::with_capacity(k_ex);
    for col_idx in 0..k_ex {
        let raw: Vec<f64> = (0..nr).map(|i| r_all[(i, col_idx)]).collect();
        let norm0 = small_l2_norm(&raw);
        if norm0 <= 1e-12 {
            continue;
        }
        let mut r = residualize_small(col_idx, &q_ex);
        let r_norm = small_l2_norm(&r);
        if r_norm <= 1e-11 * norm0 {
            continue;
        }
        let inv = 1.0 / r_norm;
        for ri in &mut r {
            *ri *= inv;
        }
        q_ex.push(r);
    }

    let mut q_y: Vec<Vec<f64>> = Vec::with_capacity(k_y);
    let mut n_zero_y = 0usize;
    for col_idx in k_ex..(k_ex + k_y) {
        let mut v = residualize_small(col_idx, &q_ex);
        for _ in 0..2 {
            for q in &q_y {
                let dot: f64 = v.iter().zip(q).map(|(&a, &b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let nrm = small_l2_norm(&v);
        if nrm <= 1e-12 {
            n_zero_y += 1;
            continue;
        }
        let inv = 1.0 / nrm;
        for vi in &mut v {
            *vi *= inv;
        }
        q_y.push(v);
    }

    let mut q_z: Vec<Vec<f64>> = Vec::with_capacity(k_z);
    for col_idx in (k_ex + k_y)..k_tot {
        let mut v = residualize_small(col_idx, &q_ex);
        for _ in 0..2 {
            for q in &q_z {
                let dot: f64 = v.iter().zip(q).map(|(&a, &b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let nrm = small_l2_norm(&v);
        if nrm > 1e-12 {
            let inv = 1.0 / nrm;
            for vi in &mut v {
                *vi *= inv;
            }
            q_z.push(v);
        }
    }

    let ky = q_y.len();
    let rz = q_z.len();
    let mut c_mat = vec![0.0f64; rz * ky];
    for i in 0..rz {
        for j in 0..ky {
            c_mat[i * ky + j] = q_z[i].iter().zip(&q_y[j]).map(|(&a, &b)| a * b).sum();
        }
    }
    Ok((c_mat, rz, ky, n_zero_y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::SolveLstsq;

    fn make_synthetic_data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut x1 = Vec::with_capacity(n);
        let mut x2 = Vec::with_capacity(n);
        let mut x3 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64;
            let a = ((i * 7 + 3) % 97) as f64 * 0.1 - 4.8;
            let b = ((i * 13 + 5) % 89) as f64 * 0.15 - 6.0;
            let c = ((i * 17 + 11) % 83) as f64 * 0.2 - 8.0 + 0.25 * a;
            let noise = (((i * 29 + 1) % 53) as f64 - 26.0) * 0.4;
            x1.push(a);
            x2.push(b);
            x3.push(c);
            y.push(1.5 + 2.25 * a - 0.75 * b + 0.4 * c + noise + 0.0 * t);
        }
        (x1, x2, x3, y)
    }

    #[test]
    fn largest_values_are_found_side_by_side() {
        let (x, _, _, _) = make_synthetic_data(61);
        for n in 0..x.len() {
            let mut x = x[..n].to_vec();
            for missing in [false, true] {
                if missing && n > 3 {
                    x[n / 2] = f64::NAN;
                    x[n - 1] = -0.0;
                }
                for (from, start) in [(0.0, 0.0), (0.7, 0.0), (0.0, 3.3), (0.0, 1e9)] {
                    let wanted = x.iter().fold(start, |a: f64, v| a.max((v - from).abs()));
                    assert_eq!(largest_distance(&x, from, start), wanted);
                }
                let roots: Vec<f64> = (0..n).map(|i| [0.0, 0.5, 2.0][i * i % 3]).collect();
                let used = |i: &usize| roots[*i] != 0.0;
                let wanted = (0..n).filter(used).fold(1.1, |a: f64, i| a.max(x[i].abs()));
                // More room than rows, as in the last tile.
                let mut out = vec![7.0; n + 5];
                assert_eq!(weighted_copy(&roots, &x, &mut out, 1.1), wanted);
                for (i, out) in out.iter().enumerate() {
                    let wanted = if i < n { roots[i] * x[i] } else { 7.0 };
                    assert!(out.to_bits() == wanted.to_bits() || out.is_nan() && wanted.is_nan());
                }
            }
        }
    }

    /// Blocks where many dummies are constant take a shorter way that must not change a bit.
    #[test]
    fn shared_products_have_the_bits_of_the_full_product() {
        for (rows, p, sorted) in [
            (1, 40, false),
            (2600, 1000, false),
            (512, 90, true),
            (5000, 200, true),
            (5000, 200, false),
            (3000, 45, true),
        ] {
            let column = |j: usize| -> Vec<f64> {
                let level = |i: usize| {
                    if sorted {
                        i * (p - 3) / rows
                    } else {
                        (i * 7919 + i / 3) % (p - 3)
                    }
                };
                match j {
                    0..3 => (0..rows)
                        .map(|i| ((i * 31 + j * 17) as f64 * 0.37).sin() * 1e3)
                        .collect(),
                    _ => (0..rows)
                        .map(|i| f64::from(u8::from(level(i) + 3 == j)))
                        .collect(),
                }
            };
            let cols: Vec<Vec<f64>> = (0..p).map(column).collect();
            let cols: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let pivots: Vec<f64> = cols.iter().map(|c| c[0]).collect();
            // Unequal means, but many columns share one.
            let mu: Vec<f64> = (0..p).map(|j| 1.0 / (300 + j % 7) as f64).collect();
            let start = Mat::<f64>::from_fn(p, p, |i, j| if i <= j { 0.1 * i as f64 } else { 0.0 });
            let mut got = start.clone();
            if !add_centered_products(&mut got, &cols, &pivots, &mu, 0, rows) {
                return;
            }
            let mut full = start;
            for lo in (0..rows).step_by(tile_rows_for_width(p)) {
                let len = (rows - lo).min(tile_rows_for_width(p));
                let tile = Mat::from_fn(len, p, |i, j| (cols[j][lo + i] - pivots[j]) - mu[j]);
                add_cross_products(&mut full, tile.as_ref());
            }
            for j in 0..p {
                for i in 0..=j {
                    let (got, full) = (got[(i, j)].to_bits(), full[(i, j)].to_bits());
                    assert_eq!(got, full, "{rows} x {p}, entry ({i}, {j})");
                }
            }
        }
    }

    /// The row-wise loops must give the bits of one dot product per entry.
    #[test]
    fn triangular_inverse_has_the_bits_of_the_dot_product_form() {
        let k = 37;
        let mut r = vec![0.0f64; k * k];
        for i in 0..k {
            for j in i..k {
                r[i * k + j] =
                    ((i * 13 + j * 7) as f64 * 0.61).sin() + f64::from(u8::from(i == j)) * 3.0;
            }
        }
        let inv = invert_upper_triangular_row_major(&r, k).expect("regular");
        let mut want = vec![0.0f64; k * k];
        for j in 0..k {
            want[j * k + j] = 1.0 / r[j * k + j];
            for i in (0..j).rev() {
                let sum = (i + 1..=j).fold(0.0, |s, t| s + r[i * k + t] * want[t * k + j]);
                want[i * k + j] = -sum / r[i * k + i];
            }
        }
        let bits = |m: &[f64]| m.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&inv), bits(&want));
        r[5 * k + 5] = 0.0;
        assert!(invert_upper_triangular_row_major(&r, k).is_none());
    }

    #[test]
    fn gram_fast_path_and_mt_bit_identity_on_shifted_design() {
        let n = 40_000;
        let (x1_raw, x2, x3, y) = make_synthetic_data(n);
        // Huge +1e12 constant shift on x1: shifted Chan Gram stays well-conditioned and exact!
        let x1_shifted: Vec<f64> = x1_raw.iter().map(|&v| v + 1e12).collect();
        let cancel = CancelToken::new();

        let sol_raw =
            solve_ols_pivoted(&[0, 1, 2], &[&x1_raw, &x2, &x3], &y, None, true, 1, &cancel)
                .expect("raw solve");
        assert!(
            !sol_raw.used_tsqr_fallback,
            "well-conditioned design must use Gram fast path"
        );
        assert!(sol_raw.rss_gram.is_some());

        let sol_1t = solve_ols_pivoted(
            &[0, 1, 2],
            &[&x1_shifted, &x2, &x3],
            &y,
            None,
            true,
            1,
            &cancel,
        )
        .expect("shifted 1t solve");
        let sol_4t = solve_ols_pivoted(
            &[0, 1, 2],
            &[&x1_shifted, &x2, &x3],
            &y,
            None,
            true,
            4,
            &cancel,
        )
        .expect("shifted 4t solve");

        assert!(
            !sol_1t.used_tsqr_fallback,
            "shifted well-conditioned design must stay on Gram fast path"
        );
        // Deterministic tree reduction -> bit-identical between 1t and 4t.
        assert_eq!(sol_1t.kept_slots, sol_4t.kept_slots);
        assert_eq!(sol_1t.b, sol_4t.b);
        assert_eq!(sol_1t.y_mean.to_bits(), sol_4t.y_mean.to_bits());
        assert_eq!(sol_1t.tss.to_bits(), sol_4t.tss.to_bits());

        // Verify shifted Gram matches full-matrix centered Householder QR on the exact same
        // `x1_shifted` input to `< 1e-12` (whereas raw `x1_raw + 1e12` quantizes `a` by `ulp(1e12)`).
        let p0 = x1_shifted[0];
        let mx1_s = x1_shifted.iter().map(|&v| v - p0).sum::<f64>() / n as f64;
        let mx2 = x2.iter().sum::<f64>() / n as f64;
        let mx3 = x3.iter().sum::<f64>() / n as f64;
        let my = y.iter().sum::<f64>() / n as f64;
        let a_ref = Mat::<f64>::from_fn(n, 3, |i, j| match j {
            0 => (x1_shifted[i] - p0) - mx1_s,
            1 => x2[i] - mx2,
            _ => x3[i] - mx3,
        });
        let y_ref = Mat::<f64>::from_fn(n, 1, |i, _| y[i] - my);
        let b_ref = a_ref.qr().solve_lstsq(&y_ref);
        for j in 0..3 {
            let err = (sol_1t.b[j] - b_ref[(j, 0)]).abs();
            assert!(
                err < 1e-12,
                "1e12 shift slope {j} drifted vs centered QR: {} vs {} (err={err})",
                sol_1t.b[j],
                b_ref[(j, 0)]
            );
        }
    }

    #[test]
    fn ill_conditioned_design_automatically_triggers_tsqr_fallback_1t_and_4t() {
        let n = 40_000;
        let (x1, _, x3, _) = make_synthetic_data(n);
        // Construct an ill-conditioned pair `x2 = x1 + 4e-5 * x3` (`kappa > 1e4 >> GRAM_MAX_COND`)
        // which is NOT collinear (`rem_norm / orig_norm ~ 7e-5 > 3.2e-5`), forcing TSQR fallback.
        let x2: Vec<f64> = x1.iter().zip(&x3).map(|(&a, &c)| a + 4e-5 * c).collect();
        let y: Vec<f64> = x1
            .iter()
            .zip(&x2)
            .enumerate()
            .map(|(i, (&a, &b))| 2.0 + 3.0 * a - 1.5 * b + ((i % 7) as f64 - 3.0) * 0.01)
            .collect();
        let cancel = CancelToken::new();

        let sol_1t = solve_ols_pivoted(&[0, 1], &[&x1, &x2], &y, None, true, 1, &cancel)
            .expect("ill-conditioned 1t");
        let sol_4t = solve_ols_pivoted(&[0, 1], &[&x1, &x2], &y, None, true, 4, &cancel)
            .expect("ill-conditioned 4t");

        assert!(
            sol_1t.used_tsqr_fallback,
            "ill-conditioned design must automatically fall back to TSQR at 1t"
        );
        assert!(
            sol_4t.used_tsqr_fallback,
            "ill-conditioned design must automatically fall back to TSQR at 4t"
        );
        assert_eq!(sol_1t.kept_slots, vec![0, 1]);
        assert_eq!(sol_1t.b, sol_4t.b);

        // Verify against full-matrix centered Householder QR to `< 1e-10`.
        let m1 = x1.iter().sum::<f64>() / n as f64;
        let m2 = x2.iter().sum::<f64>() / n as f64;
        let my = y.iter().sum::<f64>() / n as f64;
        let a_ref = Mat::<f64>::from_fn(n, 2, |i, j| if j == 0 { x1[i] - m1 } else { x2[i] - m2 });
        let y_ref = Mat::<f64>::from_fn(n, 1, |i, _| y[i] - my);
        let b_ref = a_ref.qr().solve_lstsq(&y_ref);
        assert!(
            (sol_1t.b[0] - b_ref[(0, 0)]).abs() < 1e-10,
            "b0 = {} vs ref {}",
            sol_1t.b[0],
            b_ref[(0, 0)]
        );
        assert!(
            (sol_1t.b[1] - b_ref[(1, 0)]).abs() < 1e-10,
            "b1 = {} vs ref {}",
            sol_1t.b[1],
            b_ref[(1, 0)]
        );
    }

    /// Regressors that differ by a ten-millionth: the coefficients on the basis become those on the
    /// columns, and the two scale limits take the small ones out.
    #[test]
    fn largest_first_sweep_of_nearly_equal_columns() {
        let n = 200;
        let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() * 1e3).collect();
        let c: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).cos()).collect();
        let near: Vec<f64> = a.iter().zip(&c).map(|(a, c)| a + 1e-4 * c).collect();
        let y: Vec<f64> = (near.iter().zip(&a))
            .map(|(near, a)| 3.0 * near - 2.0 * a)
            .collect();
        let sweep = |cols: &[&[f64]]| {
            sweep_largest_first(cols, None, n as f64, 1e-20, 1, &CancelToken::new()).unwrap()
        };

        let times = |k: f64| -> Vec<f64> { c.iter().map(|c| k * c).collect() };
        // `small` is `(near - a) / 100` and varies least.
        let small = times(1e-6);
        let columns = [&small, &a, &near];
        let found = sweep(&columns.map(Vec::as_slice));
        assert_eq!(found.order.len(), 2);
        assert!(!found.order.contains(&0));
        assert!(found.least_share > 2e-15 && found.least_share < 4e-14);
        let mut basis: Vec<Vec<f64>> = found.order.iter().map(|&j| columns[j].clone()).collect();
        found.to_basis(&mut basis);
        let dot = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(p, q)| p * q).sum::<f64>();
        assert!(dot(&basis[0], &basis[1]).abs() < 1e-8);
        let (mut b, mut left) = ([0.0; 2], y);
        for q in [0, 1, 0, 1] {
            let part = dot(&basis[q], &left) / dot(&basis[q], &basis[q]);
            add_scaled(&mut left, -part, &basis[q]);
            b[q] += part;
        }
        found.undo(&mut b, 1);
        assert!(
            (b[0] + 2.0).abs() < 1e-6 && (b[1] - 3.0).abs() < 1e-6,
            "{b:?}"
        );

        // Too small beside the constant, beside another column, and a constant that is too small.
        assert_eq!(sweep(&[&times(1e-11), &a]).order, [1]);
        assert_eq!(sweep(&[&c, &times(1e4), &a]).order, [1, 2]);
        let (large, larger): (Vec<f64>, Vec<f64>) = a.iter().map(|a| (a * 1e5, a * 1e8)).unzip();
        assert_eq!(sweep(&[&c, &large]).order, [1, 0]);
        assert_eq!(sweep(&[&larger, &times(1e4)]).order, [0]);
        assert_eq!(sweep(&[&larger]).order, [0; 0]);
    }

    /// Taking columns out one at a time and many at once gives the same bits.
    #[test]
    fn many_columns_at_once_leave_the_bits_of_one_at_a_time() {
        let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|v| v.to_bits()).collect() };
        let mut seed = 20_261_231u64;
        let mut below = |n: usize| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % n
        };
        for m in (1..30).chain([31, 32, 33, 64, 65, 100, 130, 170]) {
            // Dummies on even sizes, dense columns on odd ones. Some repeat, some are tiny or empty.
            let rows = 2 * m;
            let mut x = vec![0.0; rows * m];
            for j in 0..m {
                let (kind, one) = (below(8), below(j + 1));
                for i in 0..rows {
                    let dense = below(2001) as f64 / 700.0 - 1.4;
                    let fresh = [f64::from(below(9) == 0), dense][m % 2];
                    x[i * m + j] = match kind {
                        0 => 0.0,
                        1 => x[i * m + one],
                        2 => fresh * 1e-60,
                        _ => fresh,
                    };
                }
            }
            let mut gram = vec![0.0; m * m];
            for row in x.chunks_exact(m) {
                for (i, &v) in row.iter().enumerate() {
                    add_scaled(&mut gram[i * m..(i + 1) * m], v, row);
                }
            }
            let mut plain = LeftOver::new(gram.clone(), m, usize::MAX);
            let mut blocked = LeftOver::new(gram, m, 0);
            let mut waiting: Vec<usize> = (0..m).collect();
            while let Some(p) = (waiting.iter().copied())
                .max_by(|&a, &b| plain.squares[a].total_cmp(&plain.squares[b]))
                .filter(|&p| plain.squares[p] > 0.0)
            {
                waiting.retain(|&j| j != p);
                let (row, other) = (plain.take(p, &waiting), blocked.take(p, &waiting));
                assert_eq!(bits(&row), bits(&other), "{m} columns, column {p}");
                assert_eq!(bits(&plain.squares), bits(&blocked.squares), "{m}, {p}");
            }
        }
    }

    /// Without the zeros of nearly empty columns, what is left of a column has the bits of a loop over
    /// all rows.
    #[test]
    fn columns_are_cleared_as_by_a_loop_over_all_rows() {
        let plain = |taken: &Taken, j: usize, weights: Option<&[f64]>, least: f64| {
            let (cols, order, rows) = (taken.cols, taken.order, taken.rows);
            let mut rest = cols[j].to_vec();
            let weight = |i: usize| weights.map_or(1.0, |w| w[i]);
            let mut b: Vec<f64> = rows.iter().map(|row| row[j]).collect();
            let mut further = Vec::new();
            for again in [false, true] {
                if again {
                    let ss = |(i, e): (usize, &f64)| weight(i) * e * e;
                    if rest.iter().enumerate().map(ss).sum::<f64>() <= least {
                        return None;
                    }
                    for (q, &p) in order.iter().enumerate() {
                        let terms = cols[p].iter().zip(&rest).enumerate();
                        b[q] = terms.map(|(i, (x, e))| weight(i) * x * e).sum();
                        for t in 0..q {
                            b[q] -= rows[t][p] * b[t];
                        }
                        b[q] /= rows[q][p];
                    }
                    further.clone_from(&b);
                }
                for q in (0..order.len()).rev() {
                    b[q] /= rows[q][order[q]];
                    for t in 0..q {
                        b[t] -= rows[t][order[q]] * b[q];
                    }
                }
                for (&p, &b) in order.iter().zip(&b).filter(|(_, b)| **b != 0.0) {
                    add_scaled(&mut rest, -b, cols[p]);
                }
            }
            Some((rest, further))
        };
        let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|v| v.to_bits()).collect() };
        let (mut left, mut gone, mut listed) = (0, 0, 0);
        // More rows than one chunk has, and few.
        for (n, levels) in [(CHUNK_SIZE + 900, 120), (400, 100), (90, 7)] {
            for kind in 0..4 {
                // Dummies without the means of groups of five rows. With `i % levels`, those of the five
                // levels of a group add up to zero.
                let level = |i: usize| match kind {
                    0 | 2 => i % levels,
                    _ => i * 7 % (levels + 1),
                };
                let x = |i: usize, j: usize| f64::from(u8::from(level(i) == j));
                let mut columns: Vec<Vec<f64>> = (0..levels)
                    .map(|j| {
                        let mean = |i: usize| {
                            let group = i / 5 * 5..(i / 5 * 5 + 5).min(n);
                            group.clone().map(|i| x(i, j)).sum::<f64>() / group.len() as f64
                        };
                        (0..n).map(|i| x(i, j) - mean(i)).collect()
                    })
                    .collect();
                columns.push((0..n).map(|i| (i as f64 * 0.7).sin()).collect());
                let near = |i: usize| columns[levels][i] + 1e-5 * (i as f64 * 1.3).cos();
                columns.push((0..n).map(near).collect());
                if kind == 2 {
                    // A zero with the other sign: nothing may be left out.
                    for column in &mut columns {
                        column
                            .iter_mut()
                            .filter(|x| **x == 0.0)
                            .for_each(|x| *x = -0.0);
                    }
                }
                let w: Vec<f64> = (0..n).map(|i| 0.5 + (i % 3) as f64).collect();
                let weights = (kind == 3).then_some(&w[..]);
                let cols: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
                let m = cols.len();
                let cancel = CancelToken::new();
                let gram = stream_uncentered_gram(&cols, None, weights, 1, &cancel).unwrap();
                let mut products = LeftOver::new(gram.gram, m, usize::MAX);
                let first = products.squares.clone();
                let mut waiting: Vec<usize> = (0..m).collect();
                let (mut order, mut rows) = (Vec::new(), Vec::new());
                while let Some(p) = (waiting.iter().copied())
                    .max_by(|&a, &b| products.squares[a].total_cmp(&products.squares[b]))
                    .filter(|&p| products.squares[p] > 1e-6 * first[p])
                {
                    waiting.retain(|&j| j != p);
                    rows.push(products.take(p, &waiting));
                    order.push(p);
                }
                let taken = Taken::new(&cols, &order, &rows);
                for &j in &waiting {
                    for least in [1e-12, 0.0] {
                        let found = taken.clear(j, weights, least, &cancel);
                        let wanted = plain(&taken, j, weights, least);
                        assert_eq!(found.is_some(), wanted.is_some(), "{n} {kind} {j}");
                        let (Some(found), Some(wanted)) = (found, wanted) else {
                            gone += 1;
                            continue;
                        };
                        left += 1;
                        assert!(bits(&found.0) == bits(&wanted.0), "{n} {kind} {j}");
                        assert!(bits(&found.1) == bits(&wanted.1), "{n} {kind} {j}");
                    }
                }
                let lists = taken.entries.iter().filter_map(OnceLock::get);
                listed += lists.filter(|list| list.is_some()).count();
            }
        }
        assert!(
            left > 20 && gone > 20 && listed > 20,
            "{left} {gone} {listed}"
        );
    }

    #[test]
    fn sequential_screen_matches_collinear_tol_boundary_1e5_vs_1e7() {
        let n = 200;
        let x_keep: Vec<f64> = (1..=n).map(|i| 1e5 + i as f64).collect();
        let x_drop: Vec<f64> = (1..=n).map(|i| 1e7 + i as f64).collect();
        let cancel = CancelToken::new();

        let keep_res = screen_collinear_sequential(
            &[&x_keep[..]],
            n,
            None,
            None,
            true,
            false,
            1e-9,
            1,
            &cancel,
        )
        .expect("1e5+_n");
        assert_eq!(keep_res.kept_slots, vec![0], "1e5 + _n must be kept");

        let drop_res = screen_collinear_sequential(
            &[&x_drop[..]],
            n,
            None,
            None,
            true,
            false,
            1e-9,
            1,
            &cancel,
        )
        .expect("1e7+_n");
        assert!(
            drop_res.kept_slots.is_empty(),
            "1e7 + _n must be omitted at COLLINEAR_TOL = 1e-9"
        );
    }

    /// The columns that the QR keeps, without the cross products.
    fn screen_by_qr(
        cols: &[&[f64]],
        weights: Option<&[f64]>,
        has_constant: bool,
        tol: f64,
    ) -> Vec<usize> {
        let cancel = CancelToken::new();
        let (r, squares) = if has_constant {
            let cg = stream_centered_gram(cols, None, weights, 1, &cancel).expect("products");
            let (pivots, means) = (Some(&cg.pivots[..]), Some(&cg.shifted_means[..]));
            let r = chunked_tsqr_factor(cols, None, pivots, means, weights, 1, &cancel);
            let level = |j: usize| cg.w_sum * cg.means[j] * cg.means[j];
            let square = |j: usize| cg.gram[j * cols.len() + j] + level(j);
            (r, (0..cols.len()).map(square).collect::<Vec<f64>>())
        } else {
            let ug = stream_uncentered_gram(cols, None, weights, 1, &cancel).expect("products");
            let r = chunked_tsqr_factor(cols, None, None, None, weights, 1, &cancel);
            let square = |j: usize| ug.gram[j * cols.len() + j];
            (r, (0..cols.len()).map(square).collect())
        };
        sequential_mgs_on_small_matrix(&r.expect("QR"), &squares, tol)
    }

    /// Wherever the exact products give a factor, it leads to the same regression as the QR.
    #[test]
    fn exact_products_give_the_regression_of_the_qr() {
        // As every session does; otherwise a small QR waits for all processors.
        faer::set_global_parallelism(faer::Par::Seq);
        let cancel = CancelToken::new();
        let designs = std::env::var("SCREEN_DESIGNS").map_or(250, |n| n.parse().unwrap());
        let (mut taken, mut with_omitted, mut refused) = ([0, 0], [0, 0], [0, 0]);
        let mut with_rest = 0;
        for seed in 0..designs {
            let (stored, weights, label) = screened_design(seed);
            let n = stored[0].len();
            let y: Vec<f64> = (0..n)
                .map(|row| {
                    let signal: f64 = stored.iter().map(|column| column[row].min(9.0)).sum();
                    signal + ((row * 7_919) % 1_009) as f64 / 100.0
                })
                .collect();
            let mut cols: Vec<&[f64]> = stored.iter().map(Vec::as_slice).collect();
            cols.push(&y);
            let m = stored.len();
            let slots: Vec<usize> = (0..m).collect();
            for setting in 0..8 {
                let (centered, sequential) = (setting & 1 == 0, setting & 2 == 0);
                let screen = if sequential {
                    RegressScreen::ByClass
                } else {
                    RegressScreen::BySize
                };
                let weights = weights.as_deref().filter(|_| setting & 4 != 0);
                let label = format!("{label}, setting {setting}");
                let factor = |threads| {
                    let limit = Some(omission_limit(screen));
                    exact_factor(&cols, m, weights, centered, limit, None, threads, &cancel)
                        .expect("factor")
                };
                let (one, four) = (factor(1), factor(4));
                assert_eq!(one.is_some(), four.is_some(), "{label}");
                let (Some(factor), Some(factor_4)) = (one, four) else {
                    refused[usize::from(sequential)] += usize::from(n >= 256);
                    continue;
                };
                assert_eq!(factor.triangle(), factor_4.triangle(), "{label}");
                assert_eq!(factor.shifted_means, factor_4.shifted_means, "{label}");
                let squares = factor.squares.clone();
                let centers =
                    centered.then(|| (factor.pivots.clone(), factor.shifted_means.clone()));
                let Some(solution) = exact_solution(factor, &slots, centered, screen) else {
                    assert!(!sequential, "{label}");
                    refused[0] += 1;
                    continue;
                };
                let (pivots, means) = centers.unzip();
                let r = chunked_tsqr_factor(
                    &cols,
                    None,
                    pivots.as_deref(),
                    means.as_deref(),
                    weights,
                    1,
                    &cancel,
                )
                .expect("QR");
                let (kept, _) = if sequential {
                    sequential_ols_mgs_on_small_matrix(&r, &slots, screen.tol())
                } else {
                    pivoted_mgs_on_small_matrix(&r, &slots, screen.tol())
                };
                assert_eq!(solution.kept_slots, kept, "{label}");
                let (b, inverse) = solve_small_tsqr_lstsq(&r, &kept, m);
                // With every column scaled to length 1.
                let scale = |a: usize| (squares[kept[a]] / squares[m]).sqrt();
                let scaled = b.iter().enumerate().map(|(a, b)| b.abs() * scale(a));
                let largest = scaled.fold(1.0, f64::max);
                // What the QR loses grows with the square of the condition.
                let growth = (0..kept.len()).map(|a| inverse[(a, a)] * squares[kept[a]]);
                let limit = 1e-14 * growth.fold(1e3, f64::max).min(1e8);
                for a in 0..kept.len() {
                    let off = (solution.b[a] - b[a]).abs() * scale(a) / largest;
                    assert!(off < limit, "{label}: b[{a}] is off by {off:e}");
                    let off = (solution.xtx_inv[(a, a)] / inverse[(a, a)] - 1.0).abs();
                    assert!(off < limit, "{label}: variance {a} is off by {off:e}");
                }
                if let Some(rss) = solution.rss_gram {
                    let row = |i: usize| -> f64 {
                        let fitted = kept.iter().zip(&b).map(|(&j, b)| r[(i, j)] * b);
                        r[(i, m)] - fitted.sum::<f64>()
                    };
                    let left: f64 = (0..r.nrows()).map(|i| row(i) * row(i)).sum();
                    let off = (rss - left).abs() / squares[m];
                    assert!(off < limit, "{label}: the rest of y is off by {off:e}");
                    with_rest += 1;
                }
                taken[usize::from(sequential)] += 1;
                with_omitted[usize::from(sequential)] += usize::from(kept.len() < m);
            }
        }
        println!("by length, in order: {taken:?} taken, {with_omitted:?} omit, {refused:?} by QR");
        let few = designs as usize / 10;
        assert!(
            taken
                .into_iter()
                .chain(with_omitted)
                .chain([with_rest])
                .all(|count| count > few)
        );
    }

    /// Regressors as in papers: age and its powers, years, groups, trends of groups, sums of other
    /// columns, and columns that differ from such a sum by very little.
    fn screened_design(seed: u64) -> (Vec<Vec<f64>>, Option<Vec<f64>>, String) {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = [40, 300, 1_100, 5_000, 17_000][(uniform() * 5.0) as usize];
        let groups = 2 + (uniform() * 14.0) as usize;
        let first_year = [0.0, 1.0, 1990.0][(uniform() * 3.0) as usize];
        let years = 3 + (uniform() * 12.0) as usize;
        let group: Vec<usize> = (0..n)
            .map(|_| (uniform() * groups as f64) as usize)
            .collect();
        let year: Vec<f64> = (0..n)
            .map(|_| first_year + (uniform() * years as f64).floor())
            .collect();
        let age: Vec<f64> = (0..n).map(|_| 18.0 + (uniform() * 50.0).floor()).collect();
        let mut cols: Vec<Vec<f64>> = Vec::new();
        let mut label = format!("seed {seed}, {n} rows");
        for _ in 0..2 + (uniform() * 6.0) as usize {
            let kind = (uniform() * 9.0) as usize;
            label += &format!(" {kind}");
            match kind {
                0 => {
                    let powers = 1 + (uniform() * 4.0) as i32;
                    cols.extend((1..=powers).map(|p| age.iter().map(|a| a.powi(p)).collect()));
                }
                1 => cols.extend((1..groups).map(|g| {
                    let dummy = |&of: &usize| f64::from(u8::from(of == g));
                    group.iter().map(dummy).collect()
                })),
                2 => cols.push(year.clone()),
                3 => cols.extend((1..years).map(|y| {
                    let dummy = |&of: &f64| f64::from(u8::from(of == first_year + y as f64));
                    year.iter().map(dummy).collect()
                })),
                4 => cols.extend((1..groups).map(|g| {
                    let trend = |(&of, &y): (&usize, &f64)| if of == g { y } else { 0.0 };
                    group.iter().zip(&year).map(trend).collect()
                })),
                5 => {
                    let (level, size) = (10f64.powi((uniform() * 9.0) as i32), uniform());
                    cols.push((0..n).map(|_| level + size * uniform()).collect());
                }
                6 => {
                    // A first value far away from all others.
                    let mut column: Vec<f64> = (0..n).map(|_| uniform()).collect();
                    column[0] = 10f64.powi((uniform() * 6.0) as i32);
                    cols.push(column);
                }
                _ if cols.is_empty() => cols.push(age.clone()),
                kind => {
                    // A sum of columns, exact or with a rest around the limit.
                    let size = if kind == 7 {
                        0.0
                    } else {
                        10f64.powf(-8.0 * uniform())
                    };
                    let mut sum = vec![0.0; n];
                    for column in &cols {
                        let factor = 2.0 * uniform() - 1.0;
                        add_scaled(&mut sum, factor, column);
                    }
                    let length = small_l2_norm(&sum) / (n as f64).sqrt();
                    let rest = |v: &f64| v + size * length * (uniform() - 0.5);
                    cols.push(sum.iter().map(rest).collect());
                }
            }
        }
        let weights = match (uniform() * 4.0) as usize {
            0 => Some((0..n).map(|_| (uniform() * 60.0).floor()).collect()),
            1 => Some((0..n).map(|_| uniform() + 1e-3).collect()),
            _ => None,
        };
        (cols, weights, label)
    }

    /// The screen must keep what the QR keeps, whether or not it needs the QR.
    #[test]
    fn a_screen_without_qr_keeps_the_same_columns() {
        // As every session does; otherwise a small QR waits for all processors.
        faer::set_global_parallelism(faer::Par::Seq);
        let cancel = CancelToken::new();
        let designs = std::env::var("SCREEN_DESIGNS").map_or(250, |n| n.parse().expect("a number"));
        let (mut without_qr, mut by_plain_products, mut omitted) = (0, 0, 0);
        for seed in 0..designs {
            let (cols, weights, label) = screened_design(seed);
            let cols: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let weights = weights.as_deref();
            for (has_constant, tol) in [(true, 1e-9), (false, 1e-9), (true, 1e-8), (false, 1e-13)] {
                let screened = screen_collinear_sequential(
                    &cols,
                    0,
                    None,
                    weights,
                    has_constant,
                    false,
                    tol,
                    1,
                    &cancel,
                )
                .expect("screen");
                let by_qr = screen_by_qr(&cols, weights, has_constant, tol);
                assert_eq!(
                    screened.kept_slots, by_qr,
                    "{label}, {has_constant}, {tol:e}"
                );
                omitted += u64::from(by_qr.len() < cols.len());
                without_qr += u64::from(!screened.used_tsqr_fallback);
                let limit = Some(tol);
                let m = cols.len();
                let exact = exact_factor(&cols, m, weights, has_constant, limit, None, 1, &cancel);
                by_plain_products +=
                    u64::from(!screened.used_tsqr_fallback && exact.expect("factor").is_none());
            }
        }
        println!(
            "of {}: {without_qr} without the QR, {by_plain_products} that only the plain products \
             decide, {omitted} with omitted columns",
            4 * designs
        );
        assert!(without_qr > 2 * designs && by_plain_products > designs / 4 && omitted > designs);
    }

    /// In the browser the exact products of many dummies come before the plain ones, and those of a few
    /// dense columns not at all if the plain ones say that they are not exact enough.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_order_of_the_browser_gives_the_same_regression() {
        use crate::estimation::product_factor::{STANDS_IN, is_beyond_plain};
        faer::set_global_parallelism(faer::Par::Seq);
        let cancel = CancelToken::new();
        let designs = std::env::var("SCREEN_DESIGNS").map_or(60, |n| n.parse().expect("a number"));
        let (mut looks, mut certain, mut beyond, mut exact) = (0_u64, 0_u64, 0_u64, 0_u64);
        for seed in 0_u64..designs {
            let mut state = (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut uniform = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64
            };
            let n = 4_100 + (uniform() * 3_000.0) as usize;
            let mut level = |levels: usize, skew: f64| -> Vec<usize> {
                let draws = (0..n).map(|_| uniform().powf(skew) * levels as f64);
                draws.map(|v| v as usize).collect()
            };
            let (k, h) = (level(8 + seed as usize % 13, 1.0), level(12, 1.5));
            let (year, age) = (level(40, 1.0), level(60, 1.0));
            let x: Vec<f64> = (0..n).map(|_| uniform() * 6.0 - 3.0).collect();
            let u: Vec<f64> = (0..n).map(|_| uniform()).collect();
            let dummies = |of: &[usize], value: Option<&[f64]>| -> Vec<Vec<f64>> {
                let column = |level: usize| {
                    let cells = of.iter().enumerate();
                    let cells = cells.map(|(row, &own)| {
                        f64::from(u8::from(own == level)) * value.map_or(1.0, |v| v[row])
                    });
                    cells.collect()
                };
                (1..=*of.iter().max().expect("rows")).map(column).collect()
            };
            let powers = |of: &[usize], shift: f64, most: i32| -> Vec<Vec<f64>> {
                let power = |e| of.iter().map(|&v| (v as f64 + shift).powi(e)).collect();
                (1..=most).map(power).collect()
            };
            let mut cols = match seed % 6 {
                0 | 1 => [dummies(&k, None), vec![x.clone()], dummies(&k, Some(&x))].concat(),
                2 => [dummies(&k, None), vec![vec![2.0; n]]].concat(),
                3 => [powers(&year, 1980.0, 2), powers(&age, 18.0, 2)].concat(),
                4 => [powers(&age, 18.0, 1 + seed as i32 / 6 % 4), vec![x.clone()]].concat(),
                _ => {
                    let close: Vec<f64> = x.iter().zip(&u).map(|(x, u)| x + u / 30.0).collect();
                    vec![x.clone(), close, u.clone()]
                }
            };
            if seed % 6 < 3 {
                cols.extend(dummies(&h, None));
            }
            if seed % 5 == 4 {
                let again = cols[0].iter().zip(&cols[1]).map(|(a, b)| a - b).collect();
                cols.push(again);
            }
            let m = cols.len();
            cols.push(x.iter().zip(&u).map(|(x, u)| x / 3.0 + u).collect());
            let cols: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let slots: Vec<usize> = (0..m).collect();
            let whole: Vec<f64> = u.iter().map(|u: &f64| (u * 4.0).floor()).collect();
            for (centered, weights) in [
                (true, None),
                (false, None),
                (true, Some(&u[..])),
                (false, Some(&whole[..])),
            ] {
                let regress = |screen: RegressScreen, stands_in: bool| {
                    STANDS_IN.set(stands_in);
                    let y = cols[m];
                    let solution = solve_ols_ordered(
                        &slots,
                        &cols[..m],
                        y,
                        weights,
                        centered,
                        screen,
                        1,
                        &cancel,
                    )
                    .expect("solution");
                    STANDS_IN.set(false);
                    let mut numbers = solution.b.clone();
                    numbers.extend(solution.xtx_inv.col_iter().flat_map(|c| c.iter()));
                    numbers.extend([&solution.x_means[..], &solution.x_centered_sq_norms].concat());
                    numbers.extend([solution.y_mean, solution.tss]);
                    numbers.extend(solution.rss_gram);
                    let bits: Vec<u64> = numbers.iter().map(|v| v.to_bits()).collect();
                    (solution.kept_slots, solution.used_tsqr_fallback, bits)
                };
                for screen in [RegressScreen::ByClass, RegressScreen::BySize] {
                    let label = format!("seed {seed}, {centered}, {}", weights.is_some());
                    assert!(regress(screen, false) == regress(screen, true), "{label}");
                }
                let screen = RegressScreen::ByClass;
                let (tol, limit) = (screen.tol(), Some(omission_limit(screen)));
                let look =
                    plain_products_look_useless(&cols, &slots, weights, centered, tol, &cancel);
                looks += u64::from(look.expect("not cancelled"));
                let factor = exact_factor(&cols, m, weights, centered, limit, None, 1, &cancel)
                    .expect("sum");
                certain += u64::from(
                    factor
                        .as_ref()
                        .is_some_and(|factor| plain_products_are_useless(factor, m)),
                );
                let plain = if centered {
                    let products = stream_centered_gram(&cols, None, weights, 1, &cancel);
                    products.expect("sum").gram
                } else {
                    let products = stream_uncentered_gram(&cols, None, weights, 1, &cancel);
                    products.expect("sum").gram
                };
                if seed % 6 >= 3 {
                    beyond += u64::from(is_beyond_plain(&plain, m));
                    exact += u64::from(factor.is_some());
                }
            }
        }
        println!("{looks} look useless, {certain} are, {beyond} beyond plain sums, {exact} not");
        assert!(looks > designs / 2 && certain > designs / 4);
        assert!(beyond > designs / 4 && exact > designs / 4);
    }

    /// Around the conditions at which plain products are no longer exact enough: whatever is said to be
    /// certain without them must be what they say.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn what_is_certain_without_plain_products_is_true() {
        use crate::estimation::product_factor::is_beyond_plain;
        faer::set_global_parallelism(faer::Par::Seq);
        let cancel = CancelToken::new();
        let n = 3_000;
        let mut state = 11_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let [x, u, y] = [(); 3].map(|()| (0..n).map(|_| uniform()).collect::<Vec<f64>>());
        let (mut useless, mut refused, mut beyond, mut inexact) = (0, 0, 0, 0);
        // The condition grows in steps of 6% over more than two powers of ten.
        for step in 0..100 {
            let far = 1.06_f64.powi(step);
            // A slope in each of eight groups, whose values are far from zero.
            let mut cols = Vec::new();
            for group in 0..8 {
                let cell = |row: usize| f64::from(u8::from(row % 8 == group));
                if group > 0 {
                    cols.push((0..n).map(cell).collect::<Vec<f64>>());
                }
                cols.push((0..n).map(|row| cell(row) * (x[row] + far)).collect());
            }
            cols.push(y.clone());
            let cols: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
            let m = cols.len() - 1;
            let slots: Vec<usize> = (0..m).collect();
            let screen = RegressScreen::ByClass;
            let limit = Some(omission_limit(screen));
            for centered in [true, false] {
                let (gram, sizes) = if centered {
                    let products = stream_centered_gram(&cols, None, None, 1, &cancel);
                    let products = products.expect("sum");
                    (products.gram, products.max_abs_dev)
                } else {
                    let products = stream_uncentered_gram(&cols, None, None, 1, &cancel);
                    let products = products.expect("sum");
                    (products.gram, products.max_abs)
                };
                let is_refused =
                    try_gram_ols_pivoted(&slots, &gram, &sizes, screen.tol(), true).is_none();
                let factor = exact_factor(&cols, m, None, centered, limit, None, 1, &cancel);
                let is_useless = (factor.expect("sum").as_ref())
                    .is_some_and(|factor| plain_products_are_useless(factor, m));
                assert!(is_refused || !is_useless, "{far}, {centered}");
                refused += usize::from(is_refused);
                useless += usize::from(is_useless);
            }

            // Three dense columns, two of them close to each other.
            let near: Vec<f64> = x.iter().zip(&u).map(|(x, u)| x + u / far).collect();
            let cols = [&x[..], &near, &u, &y];
            let products = stream_centered_gram(&cols, None, None, 1, &cancel);
            let plain = products.expect("sum").gram;
            let factor = exact_factor(&cols, 3, None, true, limit, None, 1, &cancel);
            let is_inexact = factor.expect("sum").is_none();
            let is_beyond = is_beyond_plain(&plain, 3);
            assert!(is_inexact || !is_beyond, "{far}");
            inexact += usize::from(is_inexact);
            beyond += usize::from(is_beyond);
        }
        println!("{useless} of {refused} refused, {beyond} of {inexact} not exact enough");
        // The conditions reach from those that both accept to those where both are certain.
        assert!(useless >= 10 && useless < refused && refused < 190);
        assert!(beyond >= 10 && beyond < inexact && inexact < 95);
    }

    /// Regressors that have about as much left as the limit allows, before others that depend on
    /// whether they are kept, with so many dummies that the products are double-double.
    #[test]
    fn regressors_around_the_limit_are_those_of_the_qr() {
        faer::set_global_parallelism(faer::Par::Seq);
        let cancel = CancelToken::new();
        let n = 1_200;
        let mut state = 7_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut around_0 = || -> Vec<f64> { (0..n).map(|_| uniform() - 0.5).collect() };
        let [u, v, w, y] = [(); 4].map(|()| around_0());
        let sum = |a: &[f64], factor: f64, b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(a, b)| a + factor * b).collect()
        };
        let mut by_exact = 0;
        for groups in [12, 40] {
            let dummies: Vec<Vec<f64>> = (1..groups)
                .map(|g| {
                    (0..n)
                        .map(|i| f64::from(u8::from(i % groups == g)))
                        .collect()
                })
                .collect();
            for tol in [1e-9_f64, 1e-8] {
                for part in [0.2, 0.45, 0.55, 0.72, 0.95, 1.05, 1.5, 1.9, 2.2, 5.0] {
                    let size = (part * tol).sqrt();
                    let close = sum(&u, size, &v);
                    let level: Vec<f64> = u.iter().map(|u| 1e5 + u).collect();
                    let firsts = [
                        vec![u.clone(), close.clone()],
                        vec![u.clone(), close.clone(), sum(&close, 0.7 * size, &w)],
                        vec![level.clone(), close.clone(), sum(&u, -size, &v)],
                        vec![level, sum(&u, 0.6 * size, &v), sum(&u, -0.6 * size, &v)],
                    ];
                    for (kind, first) in firsts.iter().enumerate() {
                        let label = format!("{groups} groups, limit {tol:e} * {part}, kind {kind}");
                        let mut cols: Vec<&[f64]> =
                            first.iter().chain(&dummies).map(Vec::as_slice).collect();
                        for has_constant in [true, false] {
                            let screened = screen_collinear_sequential(
                                &cols,
                                n,
                                None,
                                None,
                                has_constant,
                                false,
                                tol,
                                1,
                                &cancel,
                            )
                            .expect("screen");
                            let by_qr = screen_by_qr(&cols, None, has_constant, tol);
                            assert_eq!(screened.kept_slots, by_qr, "{label}, {has_constant}");
                        }

                        let m = cols.len();
                        let slots: Vec<usize> = (0..m).collect();
                        cols.push(&y);
                        let screen = RegressScreen::ByClass;
                        let limit = Some(omission_limit(screen));
                        let factor = exact_factor(&cols, m, None, true, limit, None, 1, &cancel);
                        let Some(factor) = factor.expect("factor") else {
                            continue;
                        };
                        assert!(factor.is_double(), "{label}");
                        by_exact += 1;
                        let (pivots, means) = (factor.pivots.clone(), factor.shifted_means.clone());
                        let solution =
                            exact_solution(factor, &slots, true, screen).expect("in order");
                        let (pivots, means) = (Some(&pivots[..]), Some(&means[..]));
                        let r = chunked_tsqr_factor(&cols, None, pivots, means, None, 1, &cancel)
                            .expect("QR");
                        let (kept, _) =
                            sequential_ols_mgs_on_small_matrix(&r, &slots, screen.tol());
                        assert_eq!(solution.kept_slots, kept, "{label}");
                    }
                }
            }
        }
        assert!(by_exact > 30, "{by_exact}");
    }

    #[test]
    fn exact_fit_skips_gram_rss_shortcut() {
        let n = 1_000;
        let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
        let y: Vec<f64> = x.iter().map(|&v| 2.0 * v + 1.0).collect();
        let cancel = CancelToken::new();

        let sol = solve_ols_pivoted(&[0], &[&x], &y, None, true, 1, &cancel).expect("exact fit");
        assert!(!sol.used_tsqr_fallback);
        assert!(
            sol.rss_gram.is_none(),
            "exact fit (R^2 = 1.0) must not use Gram RSS subtraction"
        );
        assert!((sol.b[0] - 2.0).abs() < 1e-13);
    }

    #[test]
    fn all_zero_column_stays_on_gram_fast_path() {
        let n = 1_000;
        let x1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.13).sin()).collect();
        let zero: Vec<f64> = vec![0.0; n];
        let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.29).cos()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 1.5 + 2.0 * x1[i] - 0.7 * x2[i] + 0.5 * (i as f64 * 0.71).sin())
            .collect();
        let cancel = CancelToken::new();

        // Sequential collinearity screen (both centered / `has_constant = true` and uncentered /
        // `has_constant = false`) must omit the all-zero column without triggering TSQR fallback.
        let seq_c = screen_collinear_sequential(
            &[&x1[..], &zero[..], &x2[..]],
            n,
            None,
            None,
            true,
            false,
            1e-9,
            1,
            &cancel,
        )
        .expect("centered sequential screen");
        assert_eq!(seq_c.kept_slots, vec![0, 2]);
        assert!(
            !seq_c.used_tsqr_fallback,
            "centered sequential screen with an all-zero column must stay on Gram fast path"
        );

        let seq_u = screen_collinear_sequential(
            &[&x1[..], &zero[..], &x2[..]],
            n,
            None,
            None,
            false,
            false,
            1e-9,
            1,
            &cancel,
        )
        .expect("uncentered sequential screen");
        assert_eq!(seq_u.kept_slots, vec![0, 2]);
        assert!(
            !seq_u.used_tsqr_fallback,
            "uncentered sequential screen with an all-zero column must stay on Gram fast path"
        );

        // Pivoted OLS solver must likewise omit the all-zero column on the Gram fast path.
        let ols_c = solve_ols_pivoted(&[0, 1, 2], &[&x1, &zero, &x2], &y, None, true, 1, &cancel)
            .expect("centered OLS with zero col");
        assert_eq!(ols_c.kept_slots, vec![0, 2]);
        assert_eq!(ols_c.dropped_full_indices, vec![1]);
        assert!(!ols_c.used_tsqr_fallback);

        let ols_u = solve_ols_pivoted(&[0, 1, 2], &[&x1, &zero, &x2], &y, None, false, 1, &cancel)
            .expect("uncentered OLS with zero col");
        assert_eq!(ols_u.kept_slots, vec![0, 2]);
        assert_eq!(ols_u.dropped_full_indices, vec![1]);
        assert!(!ols_u.used_tsqr_fallback);
    }
}
