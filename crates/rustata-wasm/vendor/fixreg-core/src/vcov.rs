//! Variance building blocks with reghdfe 6.13.1 conventions (plan Phase 3.7), shared by OLS,
//! IV (Phase 5) and GLM (Phase 6).
//!
//! Everything here works on small dense K x K matrices (row-major) plus streaming "meat" kernels
//! over the rows. Meat kernels are deterministic for any thread count: rows (or rows sorted by
//! cluster) are split into fixed chunks of [`CHUNK`], or into a data-determined number of row
//! ranges ([`stream_sums`]), and partial sums are combined in order.

use std::ops::Range;

use rayon::prelude::*;

use crate::error::RfError;
use crate::factor::{self, Codes};
use crate::par::{self, CHUNK, Pool, dispatch_width};
use crate::stats::{Sums, add_rows};
use crate::sweeps::{Leaves, Order, Sweep, symmetrize};

/// Relative pivot tolerance of [`invsym`]: a pivot is zero when it is <= `INVSYM_TOL`*(its
/// original diagonal). Stata does not document the tolerance of Mata `invsym()`; plan sec. 3.2 fixes it.
pub(crate) const INVSYM_TOL: f64 = 1e-13;

/// Goodnight sweep of the k x k matrix `m` on pivot `p` with the value `d` (yields +A^-1 after
/// sweeping every pivot).
fn sweep(m: &mut [f64], k: usize, p: usize, d: f64) {
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 support on this CPU.
        unsafe { sweep_avx2(m, k, p, d) };
        return;
    }
    sweep_inner(m, k, p, d);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sweep_avx2(m: &mut [f64], k: usize, p: usize, d: f64) {
    sweep_inner(m, k, p, d);
}

#[inline(always)]
fn sweep_inner(m: &mut [f64], k: usize, p: usize, d: f64) {
    let pivot: Vec<f64> = m[p * k..(p + 1) * k].iter().map(|v| v / d).collect();
    for (i, row) in m.chunks_exact_mut(k).enumerate() {
        let b = row[p];
        if i == p {
            row.copy_from_slice(&pivot);
            row[p] = 1.0 / d;
        } else if b != 0.0 {
            for (x, v) in row.iter_mut().zip(&pivot) {
                *x -= b * v;
            }
            row[p] = -b / d;
        }
    }
}

/// From this size on [`Sweep`] is faster than one pass over the matrix per pivot.
const LARGE: usize = 200;

/// Mata `invsym(A, 1..k)`: generalized inverse of the symmetric k x k matrix `a` (row-major) by
/// sweeping the pivots in column order. A pivot <= `tol`*(original diagonal) (or <= 0) marks the
/// column as dropped: its row and column of the result are 0. Returns (inverse, dropped).
pub(crate) fn invsym(a: &[f64], k: usize, tol: f64) -> (Vec<f64>, Vec<bool>) {
    swept_inverse(a, k, tol, Order::Ascending, LARGE)
}

/// Stata `invsym(A)` without a fixed order: sweeps unvisited pivots in decreasing order of
/// remaining diagonal (first index on ties). A pivot `<= tol * orig_diag` (or `<= 0` or `NaN`)
/// is dropped and its row and column zeroed.
pub(crate) fn invsym_greedy(a: &[f64], k: usize, tol: f64) -> (Vec<f64>, Vec<bool>) {
    swept_inverse(a, k, tol, Order::LargestFirst, LARGE)
}

/// The pivot number `step`. `left` is the diagonal as it is now.
#[inline(always)]
fn next_pivot(order: Order, step: usize, visited: &mut [bool], left: impl Fn(usize) -> f64) -> usize {
    if order == Order::Ascending {
        return step;
    }
    let mut p = usize::MAX;
    for i in 0..visited.len() {
        if !visited[i] && (p == usize::MAX || left(i) > left(p)) {
            p = i;
        }
    }
    visited[p] = true;
    p
}

/// [`invsym`] and [`invsym_greedy`], from the size `large` on with many pivots in one pass.
fn swept_inverse(a: &[f64], k: usize, tol: f64, order: Order, large: usize) -> (Vec<f64>, Vec<bool>) {
    assert_eq!(a.len(), k * k);
    let mut m = a.to_vec();
    let mut visited = vec![false; k];
    let mut dropped = vec![false; k];
    let is_zero = |p: usize, d: f64| d.is_nan() || d <= tol * a[p * k + p] || d <= 0.0;
    if k >= large {
        let mut sweep = Sweep::new(&mut m, k, Leaves::Inverse, order);
        for step in 0..k {
            let p = next_pivot(order, step, &mut visited, |i| sweep.diagonal()[i]);
            dropped[p] = is_zero(p, sweep.diagonal()[p]);
            if dropped[p] {
                sweep.clear(p);
            } else {
                sweep.pivot(p);
            }
        }
        sweep.finish();
    } else {
        for step in 0..k {
            let p = next_pivot(order, step, &mut visited, |i| m[i * k + i]);
            let d = m[p * k + p];
            dropped[p] = is_zero(p, d);
            if dropped[p] {
                for j in 0..k {
                    m[p * k + j] = 0.0;
                    m[j * k + p] = 0.0;
                }
            } else {
                sweep(&mut m, k, p, d);
            }
        }
    }
    // Exact symmetry (the sweep is symmetric up to rounding).
    symmetrize(&mut m, k);
    (m, dropped)
}

/// reghdfe `reghdfe_extend_b_and_xx`: extends inv(X~'WX~) (k x k) with the constant via the
/// partitioned-inverse formula, using the regression-through-means constant:
/// `[[inv, -inv*xbar], [-xbar'inv, 1/n_c + xbar'inv*xbar]]` ((k+1)x(k+1), row-major).
/// `n_c` is N_obs for none/aw/pw and sum fw for fw (reghdfe `tmp_N`).
pub(crate) fn inv_ext(inv: &[f64], k: usize, means: &[f64], n_c: f64) -> Vec<f64> {
    let k1 = k + 1;
    let mut out = vec![0.0; k1 * k1];
    // side = -xbar'*inv (1xk)
    let side: Vec<f64> = (0..k).map(|j| -(0..k).map(|i| means[i] * inv[i * k + j]).sum::<f64>()).collect();
    let corner = 1.0 / n_c - side.iter().zip(means).map(|(s, m)| s * m).sum::<f64>();
    for i in 0..k {
        out[i * k1..i * k1 + k].copy_from_slice(&inv[i * k..(i + 1) * k]);
        out[i * k1 + k] = side[i];
        out[k * k1 + i] = side[i];
    }
    out[k * k1 + k] = corner;
    out
}

/// A*B for row-major square matrices of order k.
pub(crate) fn matmul(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k * k];
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 support on this CPU.
        unsafe { matmul_avx2(a, b, k, &mut out) };
        return out;
    }
    matmul_inner(a, b, k, &mut out);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matmul_avx2(a: &[f64], b: &[f64], k: usize, out: &mut [f64]) {
    matmul_inner(a, b, k, out);
}

/// Takes as many rows of B at a time as fit the L2 cache. Every cell adds its products in the
/// order of the rows of B.
#[inline(always)]
fn matmul_inner(a: &[f64], b: &[f64], k: usize, out: &mut [f64]) {
    let k = k.max(1);
    let step = (131_072 / (8 * k)).max(1);
    for (at, b) in b.chunks(step * k).enumerate() {
        for (out, a) in out.chunks_exact_mut(k).zip(a.chunks_exact(k)) {
            for (&x, b) in a[at * step..].iter().zip(b.chunks_exact(k)) {
                if x != 0.0 {
                    for (o, v) in out.iter_mut().zip(b) {
                        *o += x * v;
                    }
                }
            }
        }
    }
}

/// Sandwich D*M*D*scale (D symmetric), symmetrized: the two triangles of the product differ by
/// rounding, which near collinearity is enough for Stata to reject V as nonsymmetric.
pub(crate) fn sandwich(d: &[f64], meat: &[f64], k: usize, scale: f64) -> Vec<f64> {
    let mut v = matmul(&matmul(d, meat, k), d, k);
    for i in 0..k {
        for j in 0..i {
            let s = 0.5 * (v[i * k + j] + v[j * k + i]);
            v[i * k + j] = s;
            v[j * k + i] = s;
        }
    }
    v.iter_mut().for_each(|x| *x *= scale);
    v
}

/// Adds a*a^T*s into the m x m row-major accumulator (upper triangle only).
#[inline]
fn add_outer_upper(acc: &mut [f64], a: &[f64], s: f64, m: usize) {
    for i in 0..m {
        let ai = a[i] * s;
        if ai == 0.0 {
            continue;
        }
        let row = &mut acc[i * m..(i + 1) * m];
        for j in i..m {
            row[j] += ai * a[j];
        }
    }
}

fn mirror_upper(acc: &mut [f64], m: usize) {
    for i in 0..m {
        for j in 0..i {
            acc[i * m + j] = acc[j * m + i];
        }
    }
}

/// The design rows a_i (m values each) of a variance and their multipliers.
pub(crate) trait Rows: Sync {
    /// Fills `a` with the design row of row `i` and returns its multiplier.
    fn row(&self, i: usize, a: &mut [f64]) -> f64;

    /// The same for the rows `range`: their design rows side by side in `a`, the multipliers in `s`.
    fn rows(&self, range: Range<usize>, a: &mut [f64], s: &mut [f64]) {
        let m = a.len() / range.len().max(1);
        for ((i, a), s) in range.zip(a.chunks_exact_mut(m.max(1))).zip(s) {
            *s = self.row(i, a);
        }
    }
}

/// [`Rows`] of a function that fills one design row and returns its multiplier.
pub(crate) struct ByRow<F>(pub F);

impl<F: Fn(usize, &mut [f64]) -> f64 + Sync> Rows for ByRow<F> {
    fn row(&self, i: usize, a: &mut [f64]) -> f64 {
        self.0(i, a)
    }
}

/// [`Rows`] in another order: row `k` is the row `order[k]`.
struct Sorted<'a, R> {
    rows: &'a R,
    order: Option<&'a [u32]>,
}

impl<R: Rows> Rows for Sorted<'_, R> {
    fn row(&self, i: usize, a: &mut [f64]) -> f64 {
        self.rows.row(self.order.map_or(i, |order| order[i] as usize), a)
    }

    fn rows(&self, range: Range<usize>, a: &mut [f64], s: &mut [f64]) {
        let m = a.len() / range.len().max(1);
        match self.order {
            None => self.rows.rows(range, a, s),
            Some(order) => {
                for ((&i, a), s) in order[range].iter().zip(a.chunks_exact_mut(m.max(1))).zip(s) {
                    *s = self.rows.row(i as usize, a);
                }
            }
        }
    }
}

/// How many design rows are made at once.
const TILE: usize = 128;

/// Calls `f` with the design rows and multipliers of `range`, [`TILE`] rows at a time.
fn tiles(rows: &impl Rows, range: Range<usize>, m: usize, mut f: impl FnMut(Range<usize>, &[f64], &[f64])) {
    if m == 0 {
        return;
    }
    let (mut a, mut s) = (vec![0.0; TILE * m], [0.0; TILE]);
    for lo in range.clone().step_by(TILE) {
        let tile = lo..(lo + TILE).min(range.end);
        let (a, s) = (&mut a[..tile.len() * m], &mut s[..tile.len()]);
        rows.rows(tile.clone(), a, s);
        f(tile, a, s);
    }
}

/// Robust meat sum_i m_i*a_i a_i^T (m x m). `row(i, a)` fills the design row a_i (length m) of row i
/// and returns its multiplier m_i (reghdfe: e^2 unweighted, e^2*w for fw, (e*w_v)^2 for aw/pw).
pub(crate) fn robust_meat(n: usize, m: usize, pool: &Pool, row: impl Fn(usize, &mut [f64]) -> f64 + Sync) -> Vec<f64> {
    robust_meat_of(n, m, pool, &ByRow(row))
}

/// [`robust_meat`] of design rows that are made several at a time.
pub(crate) fn robust_meat_of(n: usize, m: usize, pool: &Pool, rows: &impl Rows) -> Vec<f64> {
    let mut acc = par::sum_chunks(pool, n, CHUNK, m * m, |range, acc| {
        tiles(rows, range, m, |_, a, s| dispatch_width!(m, true, add_rows(a, Sums::Outer, m, Some(s), acc)));
    });
    mirror_upper(&mut acc, m);
    acc
}

/// Rows grouped by `codes` (row order, values < g): `None` when the codes are already
/// non-decreasing in row order (contiguous segments), otherwise the rows listed group by group
/// (ascending row within a group): the stable counting sort of the cell structure, whose result
/// does not depend on the thread count.
pub(crate) fn group_rows(codes: &[u32], g: usize, pool: &Pool) -> Result<Option<Vec<u32>>, RfError> {
    if pool.install(|| codes.par_windows(2).all(|w| w[0] <= w[1])) {
        return Ok(None);
    }
    Ok(Some(crate::structure::scatter_by_code(codes, g, pool)?.1))
}

/// Cluster meat sum_g s_g s_g^T with s_g = sum_{i in g} score_i*a_i (m x m). The multipliers of `rows`
/// are the score_i (reghdfe: e_i*w_i with w = w_v, fw or 1). `codes` are row-order cluster codes < g.
///
/// Deterministic: positions in grouped order are split into fixed chunks; groups interior to a
/// chunk are accumulated locally, groups crossing chunk boundaries are stitched in chunk order.
pub(crate) fn cluster_meat(codes: &[u32], g: usize, m: usize, pool: &Pool, rows: &impl Rows) -> Result<Vec<f64>, RfError> {
    let n = codes.len();
    let perm = group_rows(codes, g, pool)?;
    let at = |pos: usize| -> usize { perm.as_ref().map_or(pos, |p| p[pos] as usize) };
    let sorted = Sorted { rows, order: perm.as_deref() };
    struct Part {
        local: Vec<f64>,
        first: (u32, Vec<f64>),
        last: Option<(u32, Vec<f64>)>,
    }
    let parts: Vec<Part> = par::map_chunks(pool, n, CHUNK, |_, range| {
        let mut local = vec![0.0; m * m];
        let mut cur_g = codes[at(range.start)];
        let first_g = cur_g;
        let mut first: Option<(u32, Vec<f64>)> = None;
        // The sums of the group at hand, then those of the groups that start in the tile.
        let mut sums = vec![0.0; (TILE + 1) * m];
        let mut groups = [0u32; TILE];
        tiles(&sorted, range, m, |tile, a, s| {
            let groups = &mut groups[..tile.len()];
            let mut open = 0;
            for (group, pos) in groups.iter_mut().zip(tile) {
                let gi = codes[at(pos)];
                open += u32::from(gi != cur_g);
                (cur_g, *group) = (gi, open);
            }
            let open = open as usize;
            dispatch_width!(m, true, add_rows(a, Sums::Groups(groups), m, Some(s), &mut sums));
            let mut done = &sums[..open * m];
            if open > 0 && first.is_none() {
                first = Some((first_g, done[..m].to_vec()));
                done = &done[m..];
            }
            if !done.is_empty() {
                dispatch_width!(m, false, add_rows(done, Sums::Outer, m, None, &mut local));
            }
            sums.copy_within(open * m..(open + 1) * m, 0);
            sums[m..(open + 1) * m].fill(0.0);
        });
        sums.truncate(m);
        match first {
            None => Part { local, first: (cur_g, sums), last: None },
            Some(f) => Part { local, first: f, last: Some((cur_g, sums)) },
        }
    });
    let mut acc_local = vec![0.0; m * m];
    let mut acc_bound = vec![0.0; m * m];
    let mut carry: Option<(u32, Vec<f64>)> = None;
    for p in parts {
        match &mut carry {
            Some((cg, cs)) if *cg == p.first.0 => {
                for (c, v) in cs.iter_mut().zip(&p.first.1) {
                    *c += v;
                }
            }
            _ => {
                if let Some((_, cs)) = carry.take() {
                    add_outer_upper(&mut acc_bound, &cs, 1.0, m);
                }
                carry = Some(p.first);
            }
        }
        if let Some(l) = p.last {
            if let Some((_, cs)) = carry.take() {
                add_outer_upper(&mut acc_bound, &cs, 1.0, m);
            }
            carry = Some(l);
        }
        for (a, v) in acc_local.iter_mut().zip(&p.local) {
            *a += v;
        }
    }
    if let Some((_, cs)) = carry {
        add_outer_upper(&mut acc_bound, &cs, 1.0, m);
    }
    for (a, v) in acc_local.iter_mut().zip(&acc_bound) {
        *a += v;
    }
    mirror_upper(&mut acc_local, m);
    Ok(acc_local)
}

/// Bytes of the per-task cluster sums of [`stream_sums`], all tasks together.
const STREAM_BYTES: usize = 32 << 20;
/// Fewest and most tasks of [`stream_sums`]: a subset is streamed only while the sums still
/// allow `STREAM_MIN_TASKS` tasks (each within L2 at 2 MB), otherwise it is grouped by cluster.
const STREAM_MIN_TASKS: usize = 16;
const STREAM_MAX_TASKS: usize = 64;

/// Cluster score sums s_c = sum_{i in c} score_i*a_i (g x m, row-major) of several cluster
/// dimensions (`codes` in row order, `g` levels each) in one pass over the rows. The rows are cut
/// into `tasks` fixed ranges, each summed in row order into its own sums, which are added in
/// task order: the result depends only on the data and `tasks`, never on the thread count.
fn stream_sums(dims: &[(&[u32], usize)], n: usize, m: usize, tasks: usize, pool: &Pool, rows: &impl Rows) -> Vec<Vec<f64>> {
    let mut offs = Vec::with_capacity(dims.len());
    let mut len = 0usize;
    for &(_, g) in dims {
        offs.push(len);
        len += g * m;
    }
    let parts: Vec<Vec<f64>> = pool.install(|| {
        (0..tasks)
            .into_par_iter()
            .map(|t| {
                let mut acc = vec![0.0; len];
                tiles(rows, t * n / tasks..(t + 1) * n / tasks, m, |tile, a, s| {
                    for (&(codes, g), &o) in dims.iter().zip(&offs) {
                        let what = Sums::Groups(&codes[tile.clone()]);
                        dispatch_width!(m, true, add_rows(a, what, m, Some(s), &mut acc[o..o + g * m]));
                    }
                });
                acc
            })
            .collect()
    });
    let mut parts = parts.into_iter();
    let mut sums = parts.next().unwrap_or_else(|| vec![0.0; len]);
    for p in parts {
        for (x, v) in sums.iter_mut().zip(&p) {
            *x += v;
        }
    }
    dims.iter().zip(&offs).map(|(&(_, g), &o)| sums[o..o + g * m].to_vec()).collect()
}

/// Score sums s_c (g x m, row-major) of one code vector by [`stream_sums`], with the task count
/// of [`multiway_meat`]'s streamed subsets; `None` when the sums do not fit the streaming budget
/// with `STREAM_MIN_TASKS` tasks (callers then group the rows by code).
pub(crate) fn stream_score_sums(codes: &[u32], g: usize, m: usize, pool: &Pool, row: &(impl Fn(usize, &mut [f64]) -> f64 + Sync)) -> Option<Vec<f64>> {
    let len = g.checked_mul(m)?;
    if len.checked_mul(8 * STREAM_MIN_TASKS)? > STREAM_BYTES {
        return None;
    }
    let n = codes.len();
    let tasks = (STREAM_BYTES / (8 * len).max(1)).clamp(1, STREAM_MAX_TASKS).min(n.div_ceil(CHUNK).max(1));
    stream_sums(&[(codes, g)], n, m, tasks, pool, &ByRow(row)).pop()
}

/// sum_c s_c s_c^T (m x m) of cluster sums `sums` (g x m, row-major), clusters in order.
fn meat_of_sums(sums: &[f64], m: usize) -> Vec<f64> {
    let mut meat = vec![0.0; m * m];
    if m > 0 {
        dispatch_width!(m, false, add_rows(sums, Sums::Outer, m, None, &mut meat));
    }
    mirror_upper(&mut meat, m);
    meat
}

/// One cluster dimension: kept-order codes with `g` levels.
pub(crate) struct ClusterCodes<'a> {
    pub codes: &'a [u32],
    pub g: usize,
}

/// Multiway cluster meat (reghdfe `reghdfe_vce_cluster`): sum over non-empty subsets S of the
/// dimensions, in order of |S| and then lexicographically, of (-1)^{|S|+1}*meat(intersect S), where the
/// intersection cluster is the [`factor::combine`] of its dimensions. `row_order[k]` is the kept
/// index of row k; `row` is as in [`cluster_meat`] (indexed by row).
pub(crate) fn multiway_meat(
    dims: &[ClusterCodes],
    row_order: &[u32],
    m: usize,
    pool: &Pool,
    row: impl Fn(usize, &mut [f64]) -> f64 + Sync,
) -> Result<Vec<f64>, RfError> {
    multiway_meat_of(dims, row_order, m, pool, &ByRow(row))
}

/// [`multiway_meat`] of design rows that are made several at a time.
pub(crate) fn multiway_meat_of(dims: &[ClusterCodes], row_order: &[u32], m: usize, pool: &Pool, rows: &impl Rows) -> Result<Vec<f64>, RfError> {
    multiway_meat_with(dims, row_order, m, pool, |_| 1.0, rows, STREAM_BYTES)
}

/// [`multiway_meat`] with every subset meat multiplied by `scale(G_S)`, G_S the number of
/// clusters of the subset's intersection (fixest `ssc(G.df = "conventional")`: G/(G-1)).
pub(crate) fn multiway_meat_scaled(
    dims: &[ClusterCodes],
    row_order: &[u32],
    m: usize,
    pool: &Pool,
    scale: impl Fn(usize) -> f64,
    row: impl Fn(usize, &mut [f64]) -> f64 + Sync,
) -> Result<Vec<f64>, RfError> {
    multiway_meat_with(dims, row_order, m, pool, scale, &ByRow(row), STREAM_BYTES)
}

/// [`multiway_meat_scaled`] with `stream_bytes` for the sums of the streamed subsets: subsets (in
/// order) join the one pass of [`stream_sums`] while all their sums fit `STREAM_MIN_TASKS` tasks
/// within it; the others are grouped by cluster ([`cluster_meat`]).
fn multiway_meat_with(
    dims: &[ClusterCodes],
    row_order: &[u32],
    m: usize,
    pool: &Pool,
    scale: impl Fn(usize) -> f64,
    rows: &impl Rows,
    stream_bytes: usize,
) -> Result<Vec<f64>, RfError> {
    let q = dims.len();
    let n = row_order.len();
    let owned: Vec<Codes> = if q > 1 { dims.iter().map(|d| Codes { codes: d.codes.to_vec(), n: d.g as u32 }).collect() } else { Vec::new() };
    // Every subset with its sign, row-order codes and number of clusters.
    let mut subs: Vec<(f64, Vec<u32>, usize)> = Vec::new();
    for size in 1..=q {
        let sign = if size % 2 == 1 { 1.0 } else { -1.0 };
        for subset in subsets(q, size) {
            let combined;
            let (kept_codes, g): (&[u32], usize) = if size == 1 {
                (dims[subset[0]].codes, dims[subset[0]].g)
            } else {
                let parts: Vec<&Codes> = subset.iter().map(|&d| &owned[d]).collect();
                combined = factor::combine(&parts, pool)?;
                (&combined.codes, combined.n as usize)
            };
            subs.push((sign, to_row_order(kept_codes, row_order, pool)?, g));
        }
    }
    drop(owned);
    let mut len = 0usize;
    let streamed: Vec<bool> = subs
        .iter()
        .map(|&(_, _, g)| {
            let fits = (len + g * m) * 8 * STREAM_MIN_TASKS <= stream_bytes;
            if fits {
                len += g * m;
            }
            fits
        })
        .collect();
    let tasks = (stream_bytes / (8 * len).max(1)).clamp(1, STREAM_MAX_TASKS).min(n.div_ceil(CHUNK).max(1));
    let stream_dims: Vec<(&[u32], usize)> = subs.iter().zip(&streamed).filter(|&(_, &s)| s).map(|((_, c, g), _)| (c.as_slice(), *g)).collect();
    let mut sums = if stream_dims.is_empty() { Vec::new() } else { stream_sums(&stream_dims, n, m, tasks, pool, rows) }.into_iter();
    let mut meat = vec![0.0; m * m];
    for ((sign, codes, g), s) in subs.iter().zip(&streamed) {
        let part = if *s { meat_of_sums(&sums.next().expect("one sum per streamed subset"), m) } else { cluster_meat(codes, *g, m, pool, rows)? };
        let f = sign * scale(*g);
        for (a, v) in meat.iter_mut().zip(&part) {
            *a += f * v;
        }
    }
    Ok(meat)
}

/// Kept-order values -> row order (`out[k] = v[row_order[k]]`).
pub(crate) fn to_row_order<T: Copy + Send + Sync>(v: &[T], row_order: &[u32], pool: &Pool) -> Result<Vec<T>, RfError> {
    let n = row_order.len();
    let mut out = par::alloc_uninit::<T>(n)?;
    if n <= CHUNK || pool.threads() <= 1 {
        for (o, &k) in out.iter_mut().zip(row_order) {
            o.write(v[k as usize]);
        }
    } else {
        pool.install(|| {
            out.par_chunks_mut(CHUNK).zip(row_order.par_chunks(CHUNK)).for_each(|(oc, rc)| {
                for (o, &k) in oc.iter_mut().zip(rc) {
                    o.write(v[k as usize]);
                }
            })
        });
    }
    // SAFETY: every slot of `0..n` was written from `row_order`.
    Ok(unsafe { par::assume_init(out) })
}

/// k-subsets of 0..q in lexicographic order (reghdfe `reghdfe_choose_n_k` enumerates the same set
/// in the same order).
fn subsets(q: usize, k: usize) -> Vec<Vec<usize>> {
    fn rec(start: usize, q: usize, k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        for i in start..q {
            cur.push(i);
            rec(i + 1, q, k, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    rec(0, q, k, &mut Vec::new(), &mut out);
    out
}

/// Symmetric eigendecomposition by cyclic Jacobi rotations (deterministic, high relative
/// accuracy; K is small). Returns (eigenvalues, eigenvectors as columns of a row-major k x k matrix).
pub(crate) fn sym_eigen(a: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    for _sweep in 0..100 {
        let off: f64 = (0..k).flat_map(|i| (0..k).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| m[i * k + j].powi(2)).sum();
        let total: f64 = m.iter().map(|x| x * x).sum();
        if off <= f64::EPSILON.powi(2) * total * 1e-4 || off == 0.0 {
            break;
        }
        for p in 0..k {
            for q in p + 1..k {
                let apq = m[p * k + q];
                if apq == 0.0 {
                    continue;
                }
                let app = m[p * k + p];
                let aqq = m[q * k + q];
                let theta = (aqq - app) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for r in 0..k {
                    let mrp = m[r * k + p];
                    let mrq = m[r * k + q];
                    m[r * k + p] = c * mrp - s * mrq;
                    m[r * k + q] = s * mrp + c * mrq;
                }
                for r in 0..k {
                    let mpr = m[p * k + r];
                    let mqr = m[q * k + r];
                    m[p * k + r] = c * mpr - s * mqr;
                    m[q * k + r] = s * mpr + c * mqr;
                }
                for r in 0..k {
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    ((0..k).map(|i| m[i * k + i]).collect(), v)
}

/// Clips negative eigenvalues: returns U*diag(max(lambda, 0))*U^T, or `None` when min lambda >= 0.
/// The result is exactly symmetric (the lower triangle is computed and mirrored, as Mata's
/// `quadcross(U', lambda, U')` in reghdfe): Stata rejects a V whose triangles differ in the last
/// bit as "nonsymmetric or highly singular" and posts zero standard errors.
fn clip_psd(v: &[f64], k: usize) -> Option<Vec<f64>> {
    let (lambda, u) = sym_eigen(v, k);
    if !lambda.iter().any(|&l| l < 0.0) {
        return None;
    }
    let mut out = vec![0.0; k * k];
    for (e, &l) in lambda.iter().enumerate() {
        if l <= 0.0 {
            continue;
        }
        for i in 0..k {
            let ui = u[i * k + e] * l;
            for j in 0..=i {
                out[i * k + j] += ui * u[j * k + e];
            }
        }
    }
    make_symmetric(&mut out, k);
    Some(out)
}

/// Mata `_makesymmetric`: copies the lower triangle of the k x k row-major matrix to the upper one.
pub(crate) fn make_symmetric(v: &mut [f64], k: usize) {
    for i in 0..k {
        for j in 0..i {
            v[j * k + i] = v[i * k + j];
        }
    }
}

/// reghdfe `reghdfe_fix_psd` (Cameron-Gelbach-Miller): if V (k x k, symmetric) has a negative
/// eigenvalue, replace it by U*diag(lambda^+)*U^T; with a reported constant (last row/column), the
/// regressor block is then replaced by the separately clipped original regressor block.
/// Callers pass V on reghdfe's standardized scale. Returns whether the fix was applied.
pub(crate) fn fix_psd(v: &mut [f64], k: usize, report_constant: bool) -> bool {
    for i in 0..k {
        for j in 0..i {
            let s = 0.5 * (v[i * k + j] + v[j * k + i]);
            v[i * k + j] = s;
            v[j * k + i] = s;
        }
    }
    let kb = if report_constant { k - 1 } else { k };
    let backup: Vec<f64> = (0..kb).flat_map(|i| (0..kb).map(move |j| (i, j))).map(|(i, j)| v[i * k + j]).collect();
    let Some(fixed) = clip_psd(v, k) else { return false };
    v.copy_from_slice(&fixed);
    if report_constant {
        let sub = clip_psd(&backup, kb).unwrap_or(backup);
        for i in 0..kb {
            for j in 0..kb {
                v[i * k + j] = sub[i * kb + j];
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_and_product_have_the_bits_of_their_definitions() {
        let bits = |m: &[f64]| -> Vec<u64> { m.iter().map(|v| if v.is_nan() { 1 } else { v.to_bits() }).collect() };
        for k in [1usize, 2, 5, 31, 150] {
            for special in [0.0, -0.0, f64::INFINITY] {
                let value = |i: usize| if i * 13 % 11 == 3 { special } else { ((i * 31 % 97) as f64 - 48.0) / 7.0 };
                let a: Vec<f64> = (0..k * k).map(value).collect();
                let b: Vec<f64> = (0..k * k).map(|i| value(i + 5)).collect();
                let mut product = vec![0.0; k * k];
                for (at, cell) in product.iter_mut().enumerate() {
                    for l in (0..k).filter(|l| a[at / k * k + l] != 0.0) {
                        *cell += a[at / k * k + l] * b[l * k + at % k];
                    }
                }
                assert_eq!(bits(&matmul(&a, &b, k)), bits(&product), "product {k} {special}");

                let (p, d) = (k / 2, 1.7);
                let mut swept = a.clone();
                for (at, cell) in swept.iter_mut().enumerate() {
                    let (i, j) = (at / k, at % k);
                    let (left, up) = (a[i * k + p], a[p * k + j] / d);
                    *cell = match (i == p, j == p) {
                        (true, true) => 1.0 / d,
                        (true, false) => up,
                        _ if left == 0.0 => *cell,
                        (false, true) => -left / d,
                        (false, false) => *cell - left * up,
                    };
                }
                let mut m = a.clone();
                sweep(&mut m, k, p, d);
                assert_eq!(bits(&m), bits(&swept), "sweep {k} {special}");
            }
        }
    }

    #[test]
    fn many_pivots_in_one_pass_have_the_bits_of_one_pass_per_pivot() {
        let bits = |m: &[f64]| -> Vec<u64> { m.iter().map(|v| if v.is_nan() { 1 } else { v.to_bits() }).collect() };
        for (case, (a, k)) in crate::sweeps::test_matrices(60, 230).into_iter().enumerate() {
            for order in [Order::Ascending, Order::LargestFirst] {
                for tol in [0.0, INVSYM_TOL, 1e-6] {
                    let (plain, plain_dropped) = swept_inverse(&a, k, tol, order, usize::MAX);
                    let (inverse, dropped) = swept_inverse(&a, k, tol, order, 0);
                    assert_eq!(dropped, plain_dropped, "case {case}, size {k}, {order:?}, {tol}");
                    assert!(bits(&inverse) == bits(&plain), "case {case}, size {k}, {order:?}, {tol}");
                }
            }
        }
    }

    #[test]
    fn invsym_inverts_and_drops_collinear() {
        let x = [[1.0, 2.0, 3.0], [0.5, -1.0, -0.5], [2.0, 0.3, 2.3], [1.0, 1.0, 2.0], [-1.0, 0.0, -1.0]];
        // column 2 = column 0 + column 1
        let k = 3;
        let mut a = vec![0.0; 9];
        for r in &x {
            for i in 0..k {
                for j in 0..k {
                    a[i * k + j] += r[i] * r[j];
                }
            }
        }
        let (inv, dropped) = invsym(&a, k, INVSYM_TOL);
        assert_eq!(dropped, vec![false, false, true]);
        // inverse of the leading 2x2 block
        let det = a[0] * a[4] - a[1] * a[3];
        assert!((inv[0] - a[4] / det).abs() < 1e-12);
        assert!((inv[1] + a[1] / det).abs() < 1e-12);
        assert!(inv[2] == 0.0 && inv[8] == 0.0);
    }

    #[test]
    fn jacobi_eigen_reconstructs() {
        let a = [4.0, 1.0, -2.0, 1.0, 2.0, 0.5, -2.0, 0.5, -3.0];
        let (l, u) = sym_eigen(&a, 3);
        for i in 0..3 {
            for j in 0..3 {
                let r: f64 = (0..3).map(|e| u[i * 3 + e] * l[e] * u[j * 3 + e]).sum();
                assert!((r - a[i * 3 + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn fix_psd_returns_an_exactly_symmetric_psd_matrix() {
        // Indefinite two-way clustered V's, with and without a reported constant: Stata rejects a
        // V whose two triangles differ in the last bit ("nonsymmetric or highly singular").
        let mut rng = crate::rng::SplitMix64::new(20261015);
        for trial in 0..400 {
            let k = 2 + trial % 5;
            let a: Vec<f64> = (0..k * k).map(|_| rng.next_f64() - 0.5).collect();
            let d: Vec<f64> = (0..k).map(|e| if e == 0 { -0.3 * rng.next_f64() } else { rng.next_f64() }).collect();
            let mut v: Vec<f64> = (0..k * k).map(|ij| (0..k).map(|e| a[(ij / k) * k + e] * d[e] * a[(ij % k) * k + e]).sum()).collect();
            make_symmetric(&mut v, k);
            let report_constant = trial % 2 == 1;
            assert!(fix_psd(&mut v, k, report_constant), "trial {trial}: V is indefinite");
            for i in 0..k {
                for j in 0..i {
                    assert_eq!(v[i * k + j].to_bits(), v[j * k + i].to_bits(), "trial {trial}: V[{i},{j}] != V[{j},{i}]");
                }
            }
            let scale = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let kb = if report_constant { k - 1 } else { k };
            let block: Vec<f64> = (0..kb * kb).map(|ij| v[(ij / kb) * k + ij % kb]).collect();
            let (lambda, _) = sym_eigen(&block, kb);
            assert!(lambda.iter().all(|&l| l >= -1e-12 * scale), "trial {trial}: regressor block not psd: {lambda:?}");
        }
    }

    #[test]
    fn cluster_meat_matches_bruteforce_for_any_threads() {
        let n = 40_000;
        let codes: Vec<u32> = (0..n).map(|i| ((i * 7919) % 337) as u32).collect();
        let row = |i: usize, a: &mut [f64]| {
            a[0] = (i as f64).sin();
            a[1] = 1.0;
            (i as f64 * 0.37).cos()
        };
        let mut s = vec![[0.0f64; 2]; 337];
        for i in 0..n {
            let mut a = [0.0; 2];
            let e = row(i, &mut a);
            s[codes[i] as usize][0] += e * a[0];
            s[codes[i] as usize][1] += e * a[1];
        }
        let brute: Vec<f64> = (0..4).map(|ij| s.iter().map(|v| v[ij / 2] * v[ij % 2]).sum()).collect();
        let run = |t| par::with_pool(t, |pool| cluster_meat(&codes, 337, 2, pool, &ByRow(row))).unwrap().unwrap();
        let a = run(1);
        assert_eq!(a, run(5));
        for (x, y) in a.iter().zip(&brute) {
            assert!((x - y).abs() < 1e-9 * y.abs().max(1.0));
        }
        let mut sorted = codes.clone();
        sorted.sort();
        let b = par::with_pool(3, |pool| cluster_meat(&sorted, 337, 2, pool, &ByRow(|i: usize, a: &mut [f64]| {
            a[0] = 1.0;
            a[1] = i as f64;
            1.0
        })))
        .unwrap()
        .unwrap();
        assert!(b[0] > 0.0);
    }

    #[test]
    fn multiway_meat_streamed_grouped_and_mixed_match_bruteforce_for_any_threads() {
        // Two dimensions in kept order, rows in reversed kept order: every split between the
        // streamed pass and the grouped path gives the inclusion-exclusion meat of the cluster
        // sums, bit-identical across thread counts.
        let n = 50_000;
        let (g0, g1, m) = (211usize, 97usize, 3usize);
        let d0: Vec<u32> = (0..n).map(|i| ((i * 7919) % g0) as u32).collect();
        let d1: Vec<u32> = (0..n).map(|i| ((i * 104_729) % g1) as u32).collect();
        let row_order: Vec<u32> = (0..n as u32).rev().collect();
        let row = |i: usize, a: &mut [f64]| {
            a[0] = (i as f64).sin();
            a[1] = 1.0;
            a[2] = (i as f64 * 0.01).cos();
            (i as f64 * 0.37).cos()
        };
        let brute_meat = |code: &dyn Fn(usize) -> usize, g: usize| -> Vec<f64> {
            let mut sums = vec![0.0; g * m];
            let mut a = vec![0.0; m];
            for i in 0..n {
                let e = row(i, &mut a);
                let c = code(row_order[i] as usize);
                for j in 0..m {
                    sums[c * m + j] += e * a[j];
                }
            }
            (0..m * m).map(|ij| sums.chunks_exact(m).map(|s| s[ij / m] * s[ij % m]).sum()).collect()
        };
        let (b0, b1) = (brute_meat(&|k| d0[k] as usize, g0), brute_meat(&|k| d1[k] as usize, g1));
        let b01 = brute_meat(&|k| d0[k] as usize * g1 + d1[k] as usize, g0 * g1);
        let brute: Vec<f64> = (0..m * m).map(|j| b0[j] + b1[j] - b01[j]).collect();
        let dims = [ClusterCodes { codes: &d0, g: g0 }, ClusterCodes { codes: &d1, g: g1 }];
        // Every subset streamed, only the two dimensions (not the intersection), none.
        for budget in [STREAM_BYTES, (g0 + g1) * m * 8 * STREAM_MIN_TASKS, 0] {
            let run = |t| par::with_pool(t, |pool| multiway_meat_with(&dims, &row_order, m, pool, |_| 1.0, &ByRow(row), budget)).unwrap().unwrap();
            let a = run(1);
            assert_eq!(a, run(4), "budget {budget}");
            for (x, y) in a.iter().zip(&brute) {
                assert!((x - y).abs() < 1e-9 * y.abs().max(1.0), "budget {budget}: {x} vs {y}");
            }
        }
    }
}
