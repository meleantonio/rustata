//! The loops of the dense matrix functions, over whole rows or columns.
//!
//! Every cell goes through the operations of the textbook loop in the same order, each rounded on
//! its own, so the results are the same to the last bit. Only the order of the cells differs: a
//! loop over neighbours in memory fills wide registers, and several steps at once go through a
//! large matrix less often.

use crate::error::MataResult;
use crate::value::{alloc_elements, alloc_filled};
use crate::wide::wide;

/// Sweeps that wait until all of them are carried out at once.
const SWEEPS: usize = 8;

/// `x[j] -= f y[j]`
#[inline(always)]
fn subtract(x: &mut [f64], f: f64, y: &[f64]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x -= f * y);
}

/// `x[j] -= f(p) row(p)[j]` for one `p` after the other.
#[inline(always)]
fn subtract_rows<'a>(
    x: &mut [f64],
    p: std::ops::Range<usize>,
    f: impl Fn(usize) -> f64,
    row: impl Fn(usize) -> &'a [f64],
) {
    // Several rows at once, so that `x` is read and written less often.
    let mut at = p.start;
    while at + 4 <= p.end {
        let (f0, f1, f2, f3) = (f(at), f(at + 1), f(at + 2), f(at + 3));
        let (y0, y1, y2, y3) = (row(at), row(at + 1), row(at + 2), row(at + 3));
        if at + 8 <= p.end {
            let (f4, f5, f6, f7) = (f(at + 4), f(at + 5), f(at + 6), f(at + 7));
            let (y4, y5, y6, y7) = (row(at + 4), row(at + 5), row(at + 6), row(at + 7));
            let first = y0.iter().zip(y1).zip(y2).zip(y3);
            let last = y4.iter().zip(y5).zip(y6).zip(y7);
            for ((x, (((y0, y1), y2), y3)), (((y4, y5), y6), y7)) in
                x.iter_mut().zip(first).zip(last)
            {
                let half = *x - f0 * y0 - f1 * y1 - f2 * y2 - f3 * y3;
                *x = half - f4 * y4 - f5 * y5 - f6 * y6 - f7 * y7;
            }
            at += 8;
        } else {
            for (x, (((y0, y1), y2), y3)) in x.iter_mut().zip(y0.iter().zip(y1).zip(y2).zip(y3)) {
                *x = *x - f0 * y0 - f1 * y1 - f2 * y2 - f3 * y3;
            }
            at += 4;
        }
    }
    for p in at..p.end {
        subtract(x, f(p), row(p));
    }
}

/// Sweeps the row and column `k` of a matrix of `n` rows and columns: with the pivot `d`, `a[i,j]`
/// turns into `a[i,j] - (a[i,k] / d) a[k,j]`, the rest of the row and the column `k` is divided by `d`,
/// and the pivot turns into `-1 / d`.
///
/// Rounding makes the result of a symmetric matrix a little asymmetric.
pub(crate) fn sweep_by_rows(m: &mut [f64], n: usize, k: usize) {
    let (above, rest) = m.split_at_mut(k * n);
    let (pivot, below) = rest.split_at_mut(n);
    let d = pivot[k];
    wide(
        #[inline(always)]
        || {
            for row in above.chunks_exact_mut(n).chain(below.chunks_exact_mut(n)) {
                let f = row[k] / d;
                if row[k] != 0.0 {
                    subtract(row, f, pivot);
                }
                row[k] = f;
            }
        },
    );
    pivot.iter_mut().for_each(|cell| *cell /= d);
    pivot[k] = -1.0 / d;
}

/// [`sweep_by_rows`] for one pivot after the other. `next` picks them by the diagonal after the sweeps
/// so far.
pub fn sweep_all_by_rows(m: &mut [f64], n: usize, next: &mut dyn FnMut(&[f64]) -> Option<usize>) {
    let mut diagonal: Vec<f64> = m.iter().step_by(n + 1).copied().collect();
    while let Some(k) = next(&diagonal) {
        sweep_by_rows(m, n, k);
        for (d, cell) in diagonal.iter_mut().zip(m.iter().step_by(n + 1)) {
            *d = *cell;
        }
    }
}

/// Sweeps the rows and columns of a symmetric matrix of `n` rows, of which `m` has the lower
/// triangle, and leaves the lower triangle of the result in `m`. `next` picks the pivots, each of them
/// once at most, by the diagonal after the sweeps so far.
///
/// The sweep of the pivot `k` with the diagonal `d` turns `a[i,j]` for `i >= j` into
/// `a[i,j] - a[i,k] (a[j,k] / d)`, `a[i,k]` into `a[i,k] / d`, and the pivot into `-1 / d`.
pub(crate) fn sweep_symmetric(
    m: &mut [f64],
    n: usize,
    next: impl FnMut(&[f64]) -> Option<usize>,
) -> MataResult<()> {
    match n {
        0..=8 => sweep_few::<8>(m, n, next),
        9..=16 => sweep_few::<16>(m, n, next),
        17..=32 => sweep_few::<32>(m, n, next),
        _ => return sweep_many(m, n, next),
    }
    Ok(())
}

/// [`sweep_symmetric`] of up to `N` rows, which are filled up to the size of whole registers.
fn sweep_few<const N: usize>(
    m: &mut [f64],
    n: usize,
    mut next: impl FnMut(&[f64]) -> Option<usize>,
) {
    wide(
        #[inline(always)]
        || {
            // Cells above the diagonal have no meaning.
            let mut rows = [[0.0; N]; N];
            for (row, from) in rows.iter_mut().zip(m.chunks_exact(n.max(1))) {
                row[..n].copy_from_slice(from);
            }
            let mut diagonal: [f64; N] = std::array::from_fn(|k| rows[k][k]);
            while let Some(k) = next(&diagonal[..n]) {
                let d = diagonal[k];
                let mut column = rows[k];
                for i in k + 1..n {
                    column[i] = rows[i][k];
                }
                let scaled = column.map(|c| c / d);
                for (diagonal, (c, e)) in diagonal.iter_mut().zip(column.iter().zip(&scaled)) {
                    *diagonal -= c * e;
                }
                diagonal[k] = -1.0 / d;
                for (row, c) in rows[..n].iter_mut().zip(&column) {
                    for j in 0..N {
                        row[j] -= c * scaled[j];
                    }
                }
                rows[k] = scaled;
                for i in k + 1..n {
                    rows[i][k] = scaled[i];
                }
            }
            for (k, (row, to)) in rows.iter().zip(m.chunks_exact_mut(n.max(1))).enumerate() {
                to.copy_from_slice(&row[..n]);
                to[k] = diagonal[k];
            }
        },
    );
}

/// [`sweep_symmetric`] of a large matrix.
fn sweep_many(
    m: &mut [f64],
    n: usize,
    mut next: impl FnMut(&[f64]) -> Option<usize>,
) -> MataResult<()> {
    let mut sweeps = Sweeps::new(m, n)?;
    wide(
        #[inline(always)]
        || {
            while let Some(k) = next(&sweeps.diagonal) {
                sweeps.add(k);
                if sweeps.waiting.len() == SWEEPS {
                    sweeps.carry_out();
                }
            }
            sweeps.carry_out();
        },
    );
    let Sweeps { m, diagonal, .. } = sweeps;
    m.iter_mut()
        .step_by(n + 1)
        .zip(diagonal)
        .for_each(|(cell, d)| *cell = d);
    Ok(())
}

/// A symmetric matrix and the sweeps that it still lacks.
struct Sweeps<'a> {
    n: usize,
    /// The matrix without the waiting sweeps. Only cells below the diagonal have a meaning.
    m: &'a mut [f64],
    /// The diagonal after all sweeps.
    diagonal: Vec<f64>,
    /// The pivots of the waiting sweeps. For each of them, `columns` has the pivot's column before
    /// the sweep, and `scaled` the same over the pivot.
    waiting: Vec<usize>,
    columns: Vec<f64>,
    scaled: Vec<f64>,
}

impl<'a> Sweeps<'a> {
    fn new(m: &'a mut [f64], n: usize) -> MataResult<Self> {
        let mut diagonal = alloc_elements(1, n)?;
        diagonal.extend(m.iter().step_by(n + 1));
        Ok(Self {
            n,
            m,
            diagonal,
            waiting: Vec::with_capacity(SWEEPS),
            columns: alloc_filled(SWEEPS, n, 0.0)?,
            scaled: alloc_filled(SWEEPS, n, 0.0)?,
        })
    }

    #[inline(always)]
    fn add(&mut self, k: usize) {
        let (n, d) = (self.n, self.diagonal[k]);
        let start = self.waiting.len() * n;
        let (earlier, column) = self.columns.split_at_mut(start);
        let column = &mut column[..n];
        column[..k].copy_from_slice(&self.m[k * n..][..k]);
        for (i, cell) in column.iter_mut().enumerate().skip(k + 1) {
            *cell = self.m[i * n + k];
        }
        let sweeps = earlier.chunks_exact(n).zip(self.scaled.chunks_exact(n));
        for ((c, e), &pivot) in sweeps.zip(&self.waiting) {
            sweep_column(column, k, (c, e), pivot);
        }
        let scaled = &mut self.scaled[start..][..n];
        for ((e, c), diagonal) in scaled.iter_mut().zip(&*column).zip(&mut self.diagonal) {
            *e = c / d;
            *diagonal -= c * *e;
        }
        self.diagonal[k] = -1.0 / d;
        self.waiting.push(k);
    }

    #[inline(always)]
    fn carry_out(&mut self) {
        let n = self.n;
        let count = self.waiting.len();
        let sweep = |p: usize| &self.scaled[p * n..][..n];
        for (i, row) in self.m.chunks_exact_mut(n).enumerate() {
            // Whole registers, also beyond the diagonal.
            let row = &mut row[..(i + 1).next_multiple_of(8).min(n)];
            let factor = |p: usize| self.columns[p * n + i];
            subtract_rows(row, 0..count, factor, sweep);
        }
        // The rows and columns of the pivots only take part in the sweeps after their own.
        for (p, &k) in self.waiting.iter().enumerate() {
            let (own, later) = self.scaled[p * n..].split_at_mut(n);
            let columns = self.columns[(p + 1) * n..].chunks_exact(n);
            let sweeps = columns.zip(later.chunks_exact(n));
            for ((c, e), &pivot) in sweeps.zip(&self.waiting[p + 1..]) {
                sweep_column(own, k, (c, e), pivot);
            }
            self.m[k * n..][..k].copy_from_slice(&own[..k]);
            for (i, cell) in own.iter().enumerate().skip(k + 1) {
                self.m[i * n + k] = *cell;
            }
        }
        self.waiting.clear();
    }
}

/// Carries out the sweep of `pivot`, with its column `c` and the same scaled `e`, in the column `k`.
#[inline(always)]
fn sweep_column(column: &mut [f64], k: usize, (c, e): (&[f64], &[f64]), pivot: usize) {
    let (above, below) = column.split_at_mut(k);
    subtract(above, c[k], e);
    subtract(&mut below[1..], e[k], &c[k + 1..]);
    column[pivot] = e[k];
}

/// Columns that are solved at once.
const SOLVED: usize = 64;

/// Solves `T X = B` for a lower triangular `T` of `n` rows, whose cells are `t(row, column)`. `x` has
/// the rows of `B`, of `cols` cells each, and then those of `X`. If `B` is the identity matrix, the
/// zeros of `X` above the diagonal are left alone.
pub(crate) fn solve_lower(
    x: &mut [f64],
    cols: usize,
    is_identity: bool,
    t: impl Fn(usize, usize) -> f64,
) {
    wide(
        #[inline(always)]
        || {
            for first in (0..cols).step_by(SOLVED) {
                let end = cols.min(first + SOLVED);
                for i in 0..x.len() / cols {
                    let end = if is_identity { end.min(i + 1) } else { end };
                    if first >= end {
                        continue;
                    }
                    let (solved, row) = x.split_at_mut(i * cols);
                    let row = &mut row[first..end];
                    // In the identity matrix, the rows before the first of these columns are zero.
                    let start = if is_identity { first } else { 0 };
                    let solved = |p: usize| &solved[p * cols + first..p * cols + end];
                    subtract_rows(row, start..i, |p| t(i, p), solved);
                    let d = t(i, i);
                    row.iter_mut().for_each(|x| *x /= d);
                }
            }
        },
    );
}

/// Solves `T X = B` as [`solve_lower`] does, for an upper triangular `T`. In each row, the products
/// with the solved rows are subtracted from the first to the last.
pub(crate) fn solve_upper(x: &mut [f64], cols: usize, t: impl Fn(usize, usize) -> f64) {
    wide(
        #[inline(always)]
        || {
            for first in (0..cols).step_by(SOLVED) {
                let end = cols.min(first + SOLVED);
                let n = x.len() / cols;
                for i in (0..n).rev() {
                    let (row, solved) = x.split_at_mut((i + 1) * cols);
                    let row = &mut row[i * cols..][first..end];
                    let solved = |p: usize| {
                        let start = (p - i - 1) * cols;
                        &solved[start + first..start + end]
                    };
                    subtract_rows(row, i + 1..n, |p| t(i, p), solved);
                    let d = t(i, i);
                    row.iter_mut().for_each(|x| *x /= d);
                }
            }
        },
    );
}

/// The transpose of a matrix with `cols` columns, by row.
pub(crate) fn transposed(from: &[f64], cols: usize, to: &mut [f64]) {
    const BLOCK: usize = 8;
    let rows = from.len().checked_div(cols).unwrap_or(0);
    for first in (0..rows).step_by(BLOCK) {
        for c in 0..cols {
            for r in first..rows.min(first + BLOCK) {
                to[c * rows + r] = from[r * cols + c];
            }
        }
    }
}

/// `sum v[t] c[t]` in `W` lanes: the first product starts the first lane, and the following ones go
/// round the lanes in blocks of eight. The products after the last block are added at the end.
#[inline(always)]
pub(crate) fn lanes_dot<const W: usize>(v: &[f64], c: &[f64]) -> f64 {
    let Some((first, v)) = v.split_first() else {
        return 0.0;
    };
    let (start, c) = (first * c[0], &c[1..=v.len()]);
    let ((v, v_rest), (c, c_rest)) = (v.as_chunks::<8>(), c.as_chunks::<8>());
    let mut sum = start;
    if !v.is_empty() {
        let mut lanes = [0.0; W];
        lanes[0] = start;
        for (v, c) in v.iter().zip(c) {
            for (v, c) in v.chunks_exact(W).zip(c.chunks_exact(W)) {
                for (lane, (v, c)) in lanes.iter_mut().zip(v.iter().zip(c)) {
                    *lane += v * c;
                }
            }
        }
        // Accumulators of two lanes each, added in pairs.
        let mut live = W;
        while live > 2 {
            for lane in 0..live / 2 {
                let (pair, lane_of_two) = (lane / 2 * 4, lane % 2);
                lanes[lane] = lanes[pair + lane_of_two] + lanes[pair + 2 + lane_of_two];
            }
            live /= 2;
        }
        sum = lanes[0] + lanes[1];
    }
    for (v, c) in v_rest.iter().zip(c_rest) {
        sum += v * c;
    }
    sum
}

/// The dot products of `v` with four columns, each in two lanes that take turns.
#[inline(always)]
fn four_dots(v: &[f64], columns: [&[f64]; 4]) -> [f64; 4] {
    let Some((first, v)) = v.split_first() else {
        return [0.0; 4];
    };
    let start = columns.map(|c| first * c[0]);
    let columns = columns.map(|c| &c[1..=v.len()]);
    let (pairs, rest) = v.as_chunks::<2>();
    let mut sums = start;
    if !pairs.is_empty() {
        let pairs_of = columns.map(|c| c.as_chunks::<2>().0);
        let pairs_of = pairs_of.map(|c| &c[..pairs.len()]);
        let mut lanes = [[0.0; 2]; 4];
        for (lanes, start) in lanes.iter_mut().zip(start) {
            lanes[0] = start;
        }
        for (t, v) in pairs.iter().enumerate() {
            for (lanes, c) in lanes.iter_mut().zip(&pairs_of) {
                for lane in 0..2 {
                    lanes[lane] += v[lane] * c[t][lane];
                }
            }
        }
        sums = lanes.map(|[a, b]| a + b);
    }
    if let [v] = rest {
        for (sum, c) in sums.iter_mut().zip(columns) {
            *sum += v * c[c.len() - 1];
        }
    }
    sums
}

/// Calls `f` for each of the `columns`, of `rows` cells each, with its cells and with the dot product
/// of `v` and those in `part`.
///
/// The dot products have the order of Stata's BLAS kernel (fitted black-box from `hqrdp()` outputs of
/// Stata 19.5): columns in full groups of four use one accumulator of two lanes over pairs. The one to
/// three columns after them (`single`, `pair`, or `pair + single`) run in blocks of eight over four
/// accumulators (single), two (first of a pair) or one (second of a pair).
#[inline(always)]
fn with_dots(
    columns: &mut [f64],
    rows: usize,
    part: std::ops::Range<usize>,
    v: &[f64],
    mut f: impl FnMut(&mut [f64], f64),
) {
    let mut fours = columns.chunks_exact_mut(4 * rows);
    for four in &mut fours {
        let column = |k: usize| &four[k * rows..][part.clone()];
        let dots = four_dots(v, [column(0), column(1), column(2), column(3)]);
        for (column, dot) in four.chunks_exact_mut(rows).zip(dots) {
            f(column, dot);
        }
    }
    let rest = fours.into_remainder();
    let count = rest.len() / rows;
    for (k, column) in rest.chunks_exact_mut(rows).enumerate() {
        let c = &column[part.clone()];
        let dot = match (count, k) {
            (1, _) | (_, 2) => lanes_dot::<8>(v, c),
            (_, 0) => lanes_dot::<4>(v, c),
            _ => lanes_dot::<2>(v, c),
        };
        f(column, dot);
    }
}

/// LAPACK `dlarf` from the left: `C = (I - tau v v') C`, where `columns` are the columns of `C`, of
/// `rows` cells each, and `v` belongs to the cells from `first` on.
pub(crate) fn reflect(columns: &mut [f64], rows: usize, first: usize, v: &[f64], tau: f64) {
    // `iladlr`: up to the last element that is not zero.
    let Some(last) = v.iter().rposition(|&x| x != 0.0) else {
        return;
    };
    if tau == 0.0 {
        return;
    }
    let v = &v[..=last];
    let part = first..first + v.len();
    // `iladlc`: up to the last column that is not zero in these rows.
    let is_zero = |c: &[f64]| c[part.clone()].iter().all(|&x| x == 0.0);
    let count = columns.chunks_exact(rows).rposition(|c| !is_zero(c));
    let columns = &mut columns[..count.map_or(0, |last| (last + 1) * rows)];
    wide(
        #[inline(always)]
        || {
            with_dots(columns, rows, part.clone(), v, |column, dot| {
                if dot != 0.0 {
                    subtract(&mut column[part.clone()], tau * dot, v);
                }
            });
        },
    );
}

/// [`reflect`] from the first row on, with every column and all of `v`. The product with the first
/// row, whose `v` is 1, is added last.
pub(crate) fn reflect_first_row_last(columns: &mut [f64], rows: usize, v: &[f64], tau: f64) {
    if tau == 0.0 {
        return;
    }
    wide(
        #[inline(always)]
        || {
            with_dots(columns, rows, 1..rows, &v[1..], |column, dot| {
                subtract(column, tau * (column[0] + dot), v);
            });
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(i: usize) -> f64 {
        ((i * i % 9973) as f64 * 0.377).sin() * 10f64.powi(i as i32 % 5 - 2)
    }

    #[track_caller]
    fn same_bits(old: &[f64], new: &[f64]) {
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(old), bits(new));
    }

    /// Grouped columns alternate pairs between two lanes after the first product (so the cancelling
    /// `1e16` terms meet only at the end), and a lone last column of fewer than nine rows sums in
    /// order.
    #[test]
    fn reflector_dots_follow_stata_lane_orders() {
        let v = [1e16, 1.0, -1e16, 1.0, 1.0];
        let ones = [1.0; 5];
        // lanes: (1e16 + 1 + 1) + (-1e16 + 1) == 0; in order: 1e16 + 1 - 1e16 + 1 + 1 == 2.
        assert_eq!(four_dots(&v, [&ones; 4]), [0.0; 4]);
        assert_eq!(lanes_dot::<2>(&v, &ones), 2.0);
        assert_eq!(lanes_dot::<8>(&v, &ones), 2.0);
        assert_eq!(lanes_dot::<8>(&[], &[]), 0.0);
        assert_eq!(four_dots(&[], [&[]; 4]), [0.0; 4]);
    }

    /// The products go round `W` lanes in blocks of `block`, and accumulators of two lanes are added
    /// in pairs.
    fn plain_dot(v: &[f64], c: &[f64], lanes: usize, block: usize) -> f64 {
        let p: Vec<f64> = v.iter().zip(c).map(|(v, c)| v * c).collect();
        let blocks = (p.len() - 1) / block * block;
        let mut sum = p[0];
        if blocks > 0 {
            let mut sums = vec![0.0; lanes];
            sums[0] = p[0];
            for t in 0..blocks {
                sums[t % lanes] += p[t + 1];
            }
            let two = |a: usize, b: usize| [sums[a] + sums[b], sums[a + 1] + sums[b + 1]];
            let [even, odd] = match lanes {
                2 => [sums[0], sums[1]],
                4 => two(0, 2),
                _ => {
                    let (a, b) = (two(0, 2), two(4, 6));
                    [a[0] + b[0], a[1] + b[1]]
                }
            };
            sum = even + odd;
        }
        p[blocks + 1..].iter().fold(sum, |sum, p| sum + p)
    }

    #[test]
    fn dots_match_the_plain_order() {
        for n in 1..60 {
            let v: Vec<f64> = (0..n).map(value).collect();
            let c: Vec<f64> = (0..4 * n).map(|i| value(i + 500)).collect();
            let columns = std::array::from_fn(|k| &c[k * n..][..n]);
            same_bits(
                &columns.map(|c| plain_dot(&v, c, 2, 2)),
                &four_dots(&v, columns),
            );
            for c in columns {
                same_bits(&[plain_dot(&v, c, 8, 8)], &[lanes_dot::<8>(&v, c)]);
                same_bits(&[plain_dot(&v, c, 4, 8)], &[lanes_dot::<4>(&v, c)]);
                same_bits(&[plain_dot(&v, c, 2, 8)], &[lanes_dot::<2>(&v, c)]);
            }
        }
    }

    /// One sweep after the other, one cell after the other.
    fn plain_sweep(m: &mut [f64], n: usize, k: usize) {
        let d = m[k * n + k];
        let column: Vec<f64> = (0..n).map(|i| m[i * n + k]).collect();
        for i in 0..n {
            for j in 0..=i {
                let v = match (i == k, j == k) {
                    (true, true) => -1.0 / d,
                    (true, false) => column[j] / d,
                    (false, true) => column[i] / d,
                    _ => m[i * n + j] - column[i] * (column[j] / d),
                };
                (m[i * n + j], m[j * n + i]) = (v, v);
            }
        }
    }

    #[test]
    fn sweeps_match_one_after_the_other() {
        for n in [1, 2, 7, 8, 9, 16, 17, 32, 33, 40, 75, 100] {
            let x: Vec<f64> = (0..3 * n * n).map(value).collect();
            let mut old = vec![0.0; n * n];
            for row in x.chunks_exact(n) {
                for i in 0..n {
                    for j in 0..n {
                        old[i * n + j] += row[i] * row[j];
                    }
                }
            }
            // Any order of the pivots, and some that are never swept.
            let step = [7, 11, 13].into_iter().find(|step| n % step != 0).unwrap();
            for count in [0, 1, n / 2, n - n / 9] {
                let (mut old, mut new) = (old.clone(), old.clone());
                let mut pivots = (0..count).map(|k| (k * step + 1) % n);
                let mut last = None;
                let next = |diagonal: &[f64]| {
                    if let Some(k) = last {
                        plain_sweep(&mut old, n, k);
                    }
                    let expected: Vec<f64> = old.iter().step_by(n + 1).copied().collect();
                    same_bits(&expected, diagonal);
                    last = pivots.next();
                    last
                };
                sweep_symmetric(&mut new, n, next).unwrap();
                for i in 0..n {
                    for j in 0..i {
                        new[j * n + i] = new[i * n + j];
                    }
                }
                same_bits(&old, &new);
            }
        }
    }

    #[test]
    fn a_sweep_by_rows_has_the_bits_of_one_cell_after_the_other() {
        for n in [1, 2, 3, 9, 21] {
            let mut new: Vec<f64> = (0..n * n).map(|k| value(k % n * (k / n) + 7)).collect();
            (0..n).for_each(|k| new[k * n + k] = 30.0 * n as f64);
            // A row without the first pivot.
            new[(n - 1) * n] *= f64::from(n == 1);
            let mut old = new.clone();
            for k in 0..n {
                let before = old.clone();
                let d = before[k * n + k];
                for i in (0..n).filter(|&i| i != k && before[i * n + k] != 0.0) {
                    let f = before[i * n + k] / d;
                    for j in (0..n).filter(|&j| j != k) {
                        old[i * n + j] -= f * old[k * n + j];
                    }
                }
                for i in (0..n).filter(|&i| i != k) {
                    old[i * n + k] /= d;
                    old[k * n + i] /= d;
                }
                old[k * n + k] = -1.0 / d;
                sweep_by_rows(&mut new, n, k);
                same_bits(&old, &new);
            }
        }
    }

    #[test]
    fn triangles_are_solved_like_one_column_after_the_other() {
        for (n, cols) in [
            (1, 1),
            (5, 3),
            (9, 0),
            (30, 9),
            (13, 70),
            (70, 70),
            (131, 131),
        ] {
            let t = |i: usize, j: usize| match i == j {
                true => 3.0 + value(i).abs(),
                false => value(i * 131 + j) / 50.0,
            };
            let mut start: Vec<f64> = (0..n * cols).map(|i| value(i + 77)).collect();
            for is_identity in [false, true] {
                if is_identity {
                    if n != cols {
                        continue;
                    }
                    start.fill(0.0);
                    start.iter_mut().step_by(n + 1).for_each(|cell| *cell = 1.0);
                }
                let (mut lower, mut upper) = (start.clone(), start.clone());
                for c in 0..cols {
                    for i in 0..n {
                        let products = (0..i).map(|p| t(i, p) * lower[p * cols + c]);
                        let left = products.fold(lower[i * cols + c], |x, product| x - product);
                        lower[i * cols + c] = left / t(i, i);
                    }
                    for i in (0..n).rev() {
                        let products = (i + 1..n).map(|p| t(i, p) * upper[p * cols + c]);
                        let left = products.fold(upper[i * cols + c], |x, product| x - product);
                        upper[i * cols + c] = left / t(i, i);
                    }
                }
                let mut new = start.clone();
                solve_lower(&mut new, cols, is_identity, t);
                same_bits(&lower, &new);
                let mut new = start.clone();
                solve_upper(&mut new, cols, t);
                same_bits(&upper, &new);
            }
        }
    }

    #[test]
    fn transposed_turns_rows_into_columns() {
        for (rows, cols) in [(0, 3), (3, 0), (1, 1), (9, 5), (20, 17)] {
            let from: Vec<f64> = (0..rows * cols).map(|i| i as f64).collect();
            let mut to = vec![0.0; rows * cols];
            transposed(&from, cols, &mut to);
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(to[c * rows + r], from[r * cols + c]);
                }
            }
        }
    }
}
