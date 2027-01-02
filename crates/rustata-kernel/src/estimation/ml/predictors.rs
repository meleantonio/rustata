//! The linear predictors `offset + x b` of the equations. The products are added to the offset from
//! left to right, which decides about the last bits.

use std::sync::{Arc, Mutex, PoisonError};

use faer::traits::pulp::{Arch, Simd, WithSimd};

use super::rows::{
    BLOCK, SampleRows, TASK, are_many, double_column, in_blocks, set_column, set_double,
};
use crate::dataset::{ColumnData, MAX_STATA_DOUBLE};
use crate::estimation::design_rows::add_dots;
use crate::parallel::for_each_task;
use crate::session::{SessionError, StataSession};

/// Up to so many columns the rows of the design are read as they are.
const FEW_COLUMNS: usize = 5;

/// A design with the blocks of [`BLOCK`] rows one after the other, and in each of them the columns
/// one after the other: so many rows get their next product at once.
#[derive(Debug, Default)]
pub(super) struct Tiles(Vec<f64>);

impl Tiles {
    /// `None` for few columns.
    pub(super) fn of(design: &[f64], cols: usize, threads: usize) -> Option<Self> {
        if cols <= FEW_COLUMNS {
            return None;
        }
        let mut tiles = vec![0.0; design.len()];
        let part = |(rows, tiles): (&[f64], &mut [f64])| {
            let tiles = tiles.chunks_mut(BLOCK * cols);
            for (rows, tile) in rows.chunks(BLOCK * cols).zip(tiles) {
                let len = rows.len() / cols;
                for (r, row) in rows.chunks_exact(cols).enumerate() {
                    for (c, &x) in row.iter().enumerate() {
                        tile[c * len + r] = x;
                    }
                }
            }
        };
        let threads = if are_many(threads, design.len() / cols, cols) {
            threads
        } else {
            1
        };
        let task = TASK * cols;
        let tasks = design.chunks(task).zip(tiles.chunks_mut(task)).collect();
        for_each_task(threads, tasks, part);
        Some(Self(tiles))
    }
}

/// An equation at a point.
#[derive(Clone, Copy)]
pub(super) struct Linear<'a> {
    /// Row by row.
    pub(super) design: &'a [f64],
    pub(super) tiles: Option<&'a Tiles>,
    pub(super) offset: &'a [f64],
    pub(super) b: &'a [f64],
}

impl Linear<'_> {
    /// The predictors of the observations from `start` on, which is the first one of a block.
    pub(super) fn fill(&self, start: usize, out: &mut [f64]) {
        out.copy_from_slice(&self.offset[start..start + out.len()]);
        Arch::new().dispatch(AddProducts {
            of: self,
            start,
            out,
        });
    }

    /// A predictor costs about as much as so many light values: many rows get their next product at
    /// once. For 20,000 rows and 22 coefficients, threads take longer than one alone.
    pub(super) fn work(&self) -> usize {
        1 + self.b.len() / 8
    }

    /// All predictors.
    pub(super) fn values(&self, threads: usize) -> Vec<f64> {
        let mut values = vec![0.0; self.offset.len()];
        in_blocks(threads, self.work(), &mut values, |start, out| {
            self.fill(start, out);
        });
        values
    }
}

struct AddProducts<'a> {
    of: &'a Linear<'a>,
    start: usize,
    out: &'a mut [f64],
}

/// `WithSimd` only selects the instruction set that everything inlined here is compiled for.
impl WithSimd for AddProducts<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) {
        let Self { of, start, out } = self;
        let p = of.b.len();
        let Some(Tiles(tiles)) = of.tiles else {
            return add_dots(&of.design[start * p..], p, of.b, 0, out);
        };
        let tile = &tiles[start * p..][..out.len() * p];
        for (column, b) in tile.chunks_exact(out.len()).zip(of.b) {
            for (sum, x) in out.iter_mut().zip(column) {
                *sum += x * b;
            }
        }
    }
}

/// The variable that `mleval` last made for an equation that was not moved. While the derivatives by
/// another equation are taken, the same one is asked for again and again.
#[derive(Debug, Clone)]
struct Base {
    b: Vec<f64>,
    offset: Arc<Vec<f64>>,
    rows: SampleRows,
    cells: Arc<ColumnData>,
}

/// The [`Base`] of each equation.
#[derive(Debug, Default)]
pub(super) struct Bases(Vec<Mutex<Option<Base>>>);

impl Clone for Bases {
    fn clone(&self) -> Self {
        let of = |base: &Mutex<Option<Base>>| {
            Mutex::new(base.lock().unwrap_or_else(PoisonError::into_inner).clone())
        };
        Self(self.0.iter().map(of).collect())
    }
}

impl Bases {
    /// For no equations if nothing is to be kept.
    pub(super) fn new(equations: usize) -> Self {
        Self((0..equations).map(|_| Mutex::new(None)).collect())
    }

    /// Makes `name` the predictor `linear` of the equation `eq` with this `offset`, moved by `by`.
    pub(super) fn set(
        &self,
        session: &mut StataSession,
        name: &str,
        rows: &SampleRows,
        (eq, linear, offset): (usize, Linear<'_>, &Arc<Vec<f64>>),
        by: f64,
    ) -> Result<(), SessionError> {
        let moved = |start: usize, out: &mut [f64]| {
            linear.fill(start, out);
            out.iter_mut().for_each(|value| *value += by);
        };
        let Some(base) = self.0.get(eq) else {
            return set_double(session, name, rows, linear.work(), moved);
        };
        let n = session.dataset().n_obs();
        let mut base = base.lock().unwrap_or_else(PoisonError::into_inner);
        let is_same = |base: &&Base| {
            let same = |(x, y): (&f64, &f64)| x.to_bits() == y.to_bits();
            base.rows.is(rows)
                && base.cells.len() == n
                && Arc::ptr_eq(&base.offset, offset)
                && base.b.len() == linear.b.len()
                && base.b.iter().zip(linear.b).all(same)
        };
        if let Some(base) = base.as_ref().filter(is_same) {
            let cells = match &*base.cells {
                ColumnData::Double(cells) if by != 0.0 => cells.as_slice(),
                _ => return set_column(session, name, Arc::clone(&base.cells)),
            };
            let of_base = |start: usize, out: &mut [f64]| {
                let rows = &rows.rows()[start..start + out.len()];
                let mut lost = false;
                for (value, &row) in out.iter_mut().zip(rows) {
                    let cell = cells[row].raw();
                    lost |= cell > MAX_STATA_DOUBLE;
                    *value = cell + by;
                }
                if lost {
                    // Beside a missing one: moved it may be small enough for a `double`.
                    moved(start, out);
                }
            };
            return set_double(session, name, rows, 1, of_base);
        }
        if by != 0.0 {
            return set_double(session, name, rows, linear.work(), moved);
        }
        let threads = session.processors();
        let cells = Arc::new(double_column(n, rows, threads, linear.work(), moved));
        *base = Some(Base {
            b: linear.b.to_vec(),
            offset: Arc::clone(offset),
            rows: rows.clone(),
            cells: Arc::clone(&cells),
        });
        set_column(session, name, cells)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The loop that the blocks stand for.
    fn plain(design: &[f64], offset: &[f64], b: &[f64]) -> Vec<f64> {
        let mut values = offset.to_vec();
        for (value, row) in values.iter_mut().zip(design.chunks_exact(b.len())) {
            for (x, b) in row.iter().zip(b) {
                *value += x * b;
            }
        }
        values
    }

    #[test]
    fn predictors_have_the_bits_of_a_loop_over_the_columns() {
        let mut state = 7_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / 9e15 - 0.5
        };
        for cols in [1, 2, 3, 5, 6, 7, 22, 100] {
            for n in [1, 5, 63, 64, 65, 200] {
                let design: Vec<f64> = (0..n * cols)
                    .map(|at| if at % 7 < 3 { 0.0 } else { draw() * 1e3 })
                    .collect();
                let offset: Vec<f64> = (0..n).map(|_| draw()).collect();
                let mut b: Vec<f64> = (0..cols).map(|_| draw() * 10.0).collect();
                for special in [None, Some(0.0), Some(f64::NAN), Some(1e300)] {
                    b[cols / 2] = special.unwrap_or(b[cols / 2]);
                    let tiles = Tiles::of(&design, cols, 1);
                    assert_eq!(tiles.is_some(), cols > FEW_COLUMNS);
                    let linear = Linear {
                        design: &design,
                        tiles: tiles.as_ref(),
                        offset: &offset,
                        b: &b,
                    };
                    let bits = |values: Vec<f64>| -> Vec<Option<u64>> {
                        let bits = |v: f64| (!v.is_nan()).then_some(v.to_bits());
                        values.into_iter().map(bits).collect()
                    };
                    assert_eq!(
                        bits(linear.values(1)),
                        bits(plain(&design, &offset, &b)),
                        "{n} x {cols}, {special:?}"
                    );
                }
            }
        }
    }
}
