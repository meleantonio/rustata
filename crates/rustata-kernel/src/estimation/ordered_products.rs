//! Matrix products whose cells are the sums of a plain loop over the rows, bit for bit.
//!
//! `faer` adds with fused instructions and in blocks, so it rounds differently from the loops of the
//! estimators. Here every cell adds one rounded product after the other in the order of the rows.
//! Only the order of the cells changes: a group of cells that fits into the registers takes a block
//! of rows at once, so that a large matrix does not go through the cache for every row.

use std::ops::Range;

use faer::traits::pulp::{Arch, Simd, WithSimd};
use rustata_mata::ordered_products::RowRange;
pub(crate) use rustata_mata::ordered_products::{Cells, Table};

use crate::estimation::design_rows::balanced_ranges;
use crate::parallel::for_each_task;

/// With fewer columns than this, the plain loop is as fast.
pub(crate) const FEW_COLS: usize = 6;
/// If the other matrix has as many as this, the loop over those should be the inner one.
const MANY_COLS: usize = 12;

/// `out[a * stride + c] += (f_r x_ra) y_rc` for `r` in `0..rows`, one after the other.
#[derive(Clone, Copy)]
pub(crate) struct Products<'a, F> {
    pub(crate) rows: usize,
    pub(crate) x: Table<'a>,
    pub(crate) f: F,
    pub(crate) y: Table<'a>,
    pub(crate) cells: Cells,
}

impl<F: Fn(usize) -> f64 + Copy + Send + Sync> Products<'_, F> {
    pub(crate) fn add_to(self, out: &mut [f64], stride: usize, threads: usize) {
        let (x_cols, y_cols) = (self.x.cols(), self.y.cols());
        if self.rows == 0 || x_cols == 0 || y_cols == 0 {
            return;
        }
        if y_cols < FEW_COLS {
            if x_cols >= MANY_COLS && self.rows >= 32 && self.cells == Cells::All {
                return self.add_transpose(out, stride, threads);
            }
            // One loop for each number of columns, so that the compiler knows it.
            let arch = Arch::new();
            return match y_cols {
                1 => arch.dispatch(FewColumns::<_, 1>(self, out, stride)),
                2 => arch.dispatch(FewColumns::<_, 2>(self, out, stride)),
                3 => arch.dispatch(FewColumns::<_, 3>(self, out, stride)),
                4 => arch.dispatch(FewColumns::<_, 4>(self, out, stride)),
                _ => arch.dispatch(FewColumns::<_, { FEW_COLS - 1 }>(self, out, stride)),
            };
        }
        let cost = |a| self.cells.columns(a, y_cols).len() + 1;
        let cost: Vec<usize> = (0..x_cols).map(cost).collect();
        let ranges = balanced_ranges(&cost, self.parts(threads));
        let f = self.factors();
        let mut left = out;
        let mut tasks = Vec::with_capacity(ranges.len());
        for a in ranges {
            let (out, rest) = left.split_at_mut((a.len() * stride).min(left.len()));
            left = rest;
            tasks.push(RowRange {
                rows: self.rows,
                x: self.x,
                f: &f,
                y: self.y,
                cells: self.cells,
                a,
                out,
                stride,
                is_turned: false,
            });
        }
        for_each_task(threads, tasks, RowRange::add);
    }

    /// Into how many parts to split the work.
    fn parts(&self, threads: usize) -> usize {
        // About a millisecond of work, which is worth a second thread.
        let cells = self.x.cols().saturating_mul(self.y.cols());
        let few = self.rows.saturating_mul(cells) < 5_000_000;
        if few { 1 } else { threads }
    }

    fn factors(self) -> impl Fn(usize, &mut [f64]) + Sync {
        move |first, out| {
            out.iter_mut()
                .zip(first..)
                .for_each(|(out, r)| *out = (self.f)(r));
        }
    }

    /// Adds up all cells as those of `y' diag(f) x`.
    fn add_transpose(self, out: &mut [f64], stride: usize, threads: usize) {
        let (x_cols, y_cols) = (self.x.cols(), self.y.cols());
        let ranges = balanced_ranges(&vec![1; x_cols], self.parts(threads));
        let start = |range: &Range<usize>| -> Vec<f64> {
            let column = |c| range.clone().map(move |a| (a, c));
            let cells = (0..y_cols).flat_map(column);
            cells.map(|(a, c)| out[a * stride + c]).collect()
        };
        let mut sums: Vec<Vec<f64>> = ranges.iter().map(start).collect();
        let f = self.factors();
        let tasks = ranges.iter().zip(&mut sums).map(|(range, sums)| RowRange {
            rows: self.rows,
            x: self.y,
            f: &f,
            y: self.x.part(range.clone()),
            cells: Cells::All,
            a: 0..y_cols,
            out: sums,
            stride: range.len(),
            is_turned: true,
        });
        for_each_task(threads, tasks.collect(), RowRange::add);
        for (range, sums) in ranges.into_iter().zip(sums) {
            for (c, sums) in sums.chunks_exact(range.len()).enumerate() {
                for (a, sum) in range.clone().zip(sums) {
                    out[a * stride + c] = *sum;
                }
            }
        }
    }
}

/// `a b` of an `n x m` matrix and an `m x p` matrix, both row by row. Every cell adds up its `m`
/// products in their order, like a loop over them.
pub(crate) fn matrix_product(a: &[f64], b: &[f64], [n, m, p]: [usize; 3]) -> Vec<f64> {
    let mut out = vec![0.0; n * p];
    // For a few numbers the plain loop is the fastest.
    if n.saturating_mul(m).saturating_mul(p) < 256 {
        for (i, row) in out.chunks_exact_mut(p.max(1)).enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                for k in 0..m {
                    *cell += a[i * m + k] * b[k * p + j];
                }
            }
        }
        return out;
    }
    let products = Products {
        rows: m,
        x: Table::transposed(a, n, m),
        f: |_| 1.0,
        y: Table::rows(b, p),
        cells: Cells::All,
    };
    products.add_to(&mut out, p, 1);
    out
}

/// All rows of a product with `C` columns.
struct FewColumns<'a, F, const C: usize>(Products<'a, F>, &'a mut [f64], usize);

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl<F: Fn(usize) -> f64, const C: usize> WithSimd for FewColumns<'_, F, C> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self(
            Products {
                rows,
                x,
                f,
                y,
                cells,
            },
            out,
            stride,
        ) = self;
        // Also the cells that nobody asks for, which only fill the vectors.
        let row = |out: &[f64]| *out.first_chunk::<C>().expect("a cell for each column");
        let mut sums: Vec<[f64; C]> = out.chunks(stride).take(x.cols()).map(row).collect();
        let (mut x_row, mut y_row) = (vec![0.0; x.cols()], [0.0; C]);
        for r in 0..rows {
            let (f, x) = (f(r), x.at(r, &mut x_row));
            let y: &[f64; C] = y.at(r, &mut y_row).first_chunk().expect("a whole row");
            for (sums, x) in sums.iter_mut().zip(x) {
                let fx = f * x;
                sums.iter_mut().zip(y).for_each(|(sum, y)| *sum += fx * y);
            }
        }
        for (a, (out, sums)) in out.chunks_mut(stride).zip(sums).enumerate() {
            let columns = cells.columns(a, C);
            out[columns.clone()].copy_from_slice(&sums[columns]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_of_matrices_has_the_bits_of_the_plain_loop() {
        let value = |i: usize| match i % 11 {
            0 => 0.0,
            5 => -0.0,
            k => ((i * i % 9973) as f64 * 0.377).sin() * 10f64.powi(k as i32 - 5),
        };
        let shapes = [
            [1, 1, 1],
            [3, 3, 3],
            [1, 40, 1],
            [40, 1, 7],
            [14, 33, 4],
            [7, 0, 2],
            [61, 47, 53],
            [200, 130, 9],
        ];
        for [n, m, p] in shapes {
            let a: Vec<f64> = (0..n * m).map(value).collect();
            let mut b: Vec<f64> = (0..m * p).map(|i| value(7 * i + 3)).collect();
            for special in [None, Some(f64::NAN), Some(f64::INFINITY)] {
                if let (Some(special), Some(cell)) = (special, b.last_mut()) {
                    *cell = special;
                }
                let cell = |i: usize, j: usize| {
                    (0..m).fold(0.0, |sum, k| sum + a[i * m + k] * b[k * p + j])
                };
                let old = (0..n).flat_map(|i| (0..p).map(move |j| (i, j)));
                // A matrix keeps of a cell that is not finite only that it is missing.
                let bits = |cell: f64| cell.is_finite().then(|| cell.to_bits());
                let old: Vec<_> = old.map(|(i, j)| bits(cell(i, j))).collect();
                let new = matrix_product(&a, &b, [n, m, p]);
                let new: Vec<_> = new.into_iter().map(bits).collect();
                assert!(new == old, "{n} x {m} x {p}, {special:?}");
            }
        }
    }

    #[test]
    fn every_cell_has_the_bits_of_the_plain_loop() {
        let value = |i: usize| ((i * i % 9973) as f64 * 0.377).sin() * 10f64.powi(i as i32 % 7 - 3);
        // Few columns, fewer and more rows than a block, all widths of the groups of cells, work for
        // two threads.
        let shapes = [
            (1, 1, 1),
            (40, 3, 5),
            (40, 5, 3),
            (5, 3, 8),
            (32, 7, 15),
            (70, 12, 90),
            (1500, 60, 61),
            // Few columns on the right.
            (70, 14, 1),
            (12_000, 90, 5),
        ];
        for (rows, x_cols, y_cols) in shapes {
            let x: Vec<f64> = (0..rows * x_cols).map(value).collect();
            let y: Vec<f64> = (0..rows * y_cols).map(|i| value(3 * i + 1)).collect();
            let turned: Vec<f64> = (0..x_cols)
                .flat_map(|a| x.iter().skip(a).step_by(x_cols).copied())
                .collect();
            let stride = y_cols + 2;
            let start: Vec<f64> = (0..x_cols * stride).map(value).collect();
            for cells in [Cells::All, Cells::Lower, Cells::Upper] {
                let mut old = start.clone();
                for r in 0..rows {
                    for a in 0..x_cols {
                        for c in cells.columns(a, y_cols) {
                            old[a * stride + c] += value(r) * x[r * x_cols + a] * y[r * y_cols + c];
                        }
                    }
                }
                let tables = [
                    Table::rows(&x, x_cols),
                    Table::transposed(&turned, x_cols, rows),
                ];
                for (x, threads) in tables.into_iter().zip([1, 3]) {
                    let mut new = start.clone();
                    let products = Products {
                        rows,
                        x,
                        f: value,
                        y: Table::rows(&y, y_cols),
                        cells,
                    };
                    products.add_to(&mut new, stride, threads);
                    let same = old
                        .iter()
                        .zip(&new)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same, "{rows} rows, {x_cols} x {y_cols} cells, {cells:?}");
                }
            }
        }
    }
}
