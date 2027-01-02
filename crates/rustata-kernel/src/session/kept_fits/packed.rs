//! The matrices of a fit in little memory.
//!
//! With many regressors nearly all that a fit leaves is `e(V)`: once in `e()`, once in the estimates
//! and, if the fit has shown a table, once more for `etable`. Here the same cells are there once, a number
//! takes its 8 bytes, and a matrix with two equal halves has only one of them.
//!
//! A fit with thousands of dummies has millions of cells, and most fits never come again. So the loops
//! over the cells have no branches, which lets them take several cells at a time, and those over both
//! halves go block by block: a cell and the one beyond the diagonal are far from each other.

use std::ops::Range;
use std::sync::Arc;

use crate::large_blocks::SetAside;
use crate::session::scalar_map::LaterId;
use crate::session::watch::{same_map, same_scalar};
use crate::session::{EstimationResult, MatrixCell, ReturnStore, StataMatrix};
use crate::set_aside;

/// What a matrix consists of: cells, or numbers alone.
pub(super) trait Cell: Copy {
    /// The bits of its number, and whether it is a missing value instead.
    fn bits(self) -> (u64, bool);
    fn of(number: f64) -> Self;
    fn cell(self) -> MatrixCell;
    /// `cell` is one of a matrix that consisted of `Self`.
    fn from_cell(cell: MatrixCell) -> Self;
}

impl Cell for f64 {
    #[inline]
    fn bits(self) -> (u64, bool) {
        (self.to_bits(), false)
    }

    fn of(number: f64) -> Self {
        number
    }

    fn cell(self) -> MatrixCell {
        MatrixCell::Finite(self)
    }

    fn from_cell(cell: MatrixCell) -> Self {
        match cell {
            MatrixCell::Finite(number) => number,
            MatrixCell::Missing(_) => unreachable!("numbers have no missing value"),
        }
    }
}

impl Cell for MatrixCell {
    #[inline]
    fn bits(self) -> (u64, bool) {
        match self {
            Self::Finite(number) => (number.to_bits(), false),
            Self::Missing(_) => (0, true),
        }
    }

    fn of(number: f64) -> Self {
        Self::Finite(number)
    }

    fn cell(self) -> MatrixCell {
        self
    }

    fn from_cell(cell: MatrixCell) -> Self {
        cell
    }
}

/// The cells of a matrix, row by row.
#[derive(Debug, PartialEq)]
enum Cells {
    Numbers(Vec<f64>),
    /// Of a square matrix, each row up to the diagonal. The other half has the same bits.
    Half(Vec<f64>),
    WithMissing(Vec<MatrixCell>),
}

/// A matrix without the names of its rows and columns.
#[derive(Debug)]
pub(super) struct Packed {
    columns: usize,
    cells: SetAside<'static, Cells>,
}

/// So many rows and columns make a block.
const BLOCK: usize = 32;

/// The rows and columns of all blocks of a square that are not beyond its diagonal.
fn blocks(side: usize) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
    let range = move |start: usize| start..side.min(start + BLOCK);
    (0..side).step_by(BLOCK).flat_map(move |top| {
        let columns = (0..=top).step_by(BLOCK);
        columns.map(move |left| (range(top), range(left)))
    })
}

/// Of these columns, those up to the diagonal in `row`.
fn up_to(row: usize, columns: &Range<usize>) -> Range<usize> {
    columns.start..columns.end.min(row + 1)
}

/// Reads the other cells of a block: into the place of a cell comes the one beyond the diagonal. True
/// if one of them is missing.
fn read_beyond<T: Cell>(
    cells: &[T],
    side: usize,
    (rows, columns): (&Range<usize>, &Range<usize>),
    beyond: &mut [[u64; BLOCK]; BLOCK],
) -> bool {
    let mut is_missing = false;
    for (place, column) in columns.clone().enumerate() {
        let cells = &cells[column * side..][rows.clone()];
        for (cell, beyond) in cells.iter().zip(&mut *beyond) {
            let (bits, missing) = cell.bits();
            beyond[place] = bits;
            is_missing |= missing;
        }
    }
    is_missing
}

/// Where a row of a half begins.
const fn start_of(row: usize) -> usize {
    row * (row + 1) / 2
}

/// The rows of a square up to the diagonal, if both of its halves have the same bits and no cell is
/// missing.
fn half_of<T: Cell>(cells: &[T], side: usize) -> Option<Vec<f64>> {
    let mut half = vec![0.0; start_of(side)];
    let mut beyond = [[0; BLOCK]; BLOCK];
    for (rows, columns) in blocks(side) {
        let is_missing = read_beyond(cells, side, (&rows, &columns), &mut beyond);
        let mut differs = u64::from(is_missing);
        for (row, beyond) in rows.zip(&beyond) {
            let columns = up_to(row, &columns);
            let cells = &cells[row * side..][columns.clone()];
            let half = &mut half[start_of(row)..][columns];
            for ((cell, beyond), half) in cells.iter().zip(beyond).zip(half) {
                let (bits, missing) = cell.bits();
                differs |= (bits ^ beyond) | u64::from(missing);
                *half = f64::from_bits(bits);
            }
        }
        if differs != 0 {
            return None;
        }
    }
    Some(half)
}

/// Whether [`half_of`] these cells is `half`.
fn is_half_of<T: Cell>(half: &[f64], cells: &[T], side: usize) -> bool {
    let mut beyond = [[0; BLOCK]; BLOCK];
    blocks(side).all(|(rows, columns)| {
        let is_missing = read_beyond(cells, side, (&rows, &columns), &mut beyond);
        let mut differs = u64::from(is_missing);
        for (row, beyond) in rows.zip(&beyond) {
            let columns = up_to(row, &columns);
            let cells = &cells[row * side..][columns.clone()];
            let half = &half[start_of(row)..][columns];
            for ((cell, beyond), half) in cells.iter().zip(beyond).zip(half) {
                let (bits, missing) = cell.bits();
                let half = half.to_bits();
                differs |= (bits ^ half) | (beyond ^ half) | u64::from(missing);
            }
        }
        differs == 0
    })
}

/// The whole square of a half.
fn square_of<T: Cell>(half: &[f64], side: usize) -> Vec<T> {
    let mut cells = Vec::with_capacity(side * side);
    // Some rows at a time, in memory that is near.
    let mut lines = vec![0.0; side * BLOCK.min(side)];
    for top in (0..side).step_by(BLOCK) {
        let rows = top..side.min(top + BLOCK);
        let lines = &mut lines[..rows.len() * side];
        for (line, row) in lines.chunks_exact_mut(side).zip(rows.clone()) {
            line[..=row].copy_from_slice(&half[start_of(row)..][..=row]);
        }
        for column in top + 1..side {
            let rows = rows.start..rows.end.min(column);
            let numbers = &half[start_of(column)..][rows];
            for (line, number) in lines.chunks_exact_mut(side).zip(numbers) {
                line[column] = *number;
            }
        }
        cells.extend(lines.iter().map(|&number| T::of(number)));
    }
    cells
}

impl Packed {
    fn new<T: Cell>(cells: &[T], columns: usize) -> Self {
        let is_square = columns > 0 && cells.len() == columns * columns;
        if is_square {
            let place = set_aside(start_of(columns) * size_of::<f64>());
            if let Some(half) = half_of(cells, columns) {
                let cells = place.with(Cells::Half(half));
                return Self { columns, cells };
            }
        }
        let cells = if cells.iter().any(|cell| cell.bits().1) {
            let place = set_aside(size_of::<MatrixCell>() * cells.len());
            let cells = cells.iter().map(|cell| cell.cell());
            place.with(Cells::WithMissing(cells.collect()))
        } else {
            let place = set_aside(size_of::<f64>() * cells.len());
            let cells = cells.iter().map(|cell| f64::from_bits(cell.bits().0));
            place.with(Cells::Numbers(cells.collect()))
        };
        Self { columns, cells }
    }

    /// Whether these are the cells, bit by bit.
    fn is<T: Cell>(&self, cells: &[T], columns: usize) -> bool {
        if self.columns != columns {
            return false;
        }
        match &*self.cells {
            Cells::Numbers(numbers) => {
                let mut parts = numbers.chunks(BLOCK).zip(cells.chunks(BLOCK));
                numbers.len() == cells.len()
                    && parts.all(|(numbers, cells)| {
                        let mut differs = 0;
                        for (number, cell) in numbers.iter().zip(cells) {
                            let (bits, missing) = cell.bits();
                            differs |= (bits ^ number.to_bits()) | u64::from(missing);
                        }
                        differs == 0
                    })
            }
            Cells::Half(half) => {
                cells.len() == columns * columns && is_half_of(half, cells, columns)
            }
            Cells::WithMissing(own) => {
                let is_same = |(own, cell): (&MatrixCell, &T)| {
                    let (own_bits, bits) = (own.bits(), cell.bits());
                    own_bits == bits && (!bits.1 || *own == cell.cell())
                };
                own.len() == cells.len() && own.iter().zip(cells).all(is_same)
            }
        }
    }

    /// All cells again, as they were packed.
    fn all<T: Cell>(&self) -> Vec<T> {
        match &*self.cells {
            Cells::Numbers(numbers) => numbers.iter().map(|&number| T::of(number)).collect(),
            Cells::Half(half) => square_of(half, self.columns),
            Cells::WithMissing(cells) => cells.iter().map(|&cell| T::from_cell(cell)).collect(),
        }
    }

    #[cfg(test)]
    pub(super) fn is_half(&self) -> bool {
        matches!(*self.cells, Cells::Half(_))
    }

    fn bytes(&self) -> usize {
        let cells = match &*self.cells {
            Cells::Numbers(numbers) | Cells::Half(numbers) => size_of_val(numbers.as_slice()),
            Cells::WithMissing(cells) => size_of_val(cells.as_slice()),
        };
        size_of::<Self>() + cells
    }
}

/// Packs the matrices of a fit, each one that comes again only once.
#[derive(Default)]
pub(super) struct Packer {
    known: Vec<Arc<Packed>>,
    /// What those take that were not known before.
    bytes: usize,
}

impl Packer {
    /// A packer that knows the matrices of `results`.
    fn knowing(results: &Results) -> Self {
        Self {
            known: results.cells.clone(),
            bytes: 0,
        }
    }

    pub(super) fn pack<T: Cell>(&mut self, cells: &[T], columns: usize) -> Arc<Packed> {
        let known = self.known.iter().find(|known| known.is(cells, columns));
        if let Some(known) = known {
            return Arc::clone(known);
        }
        let new = Arc::new(Packed::new(cells, columns));
        self.bytes += new.bytes();
        self.known.push(Arc::clone(&new));
        new
    }

    pub(super) const fn bytes(&self) -> usize {
        self.bytes
    }
}

/// `e()`, with a missing value in the place of a number for later.
#[derive(Debug)]
pub(super) struct Results {
    /// Its matrices have no cells.
    beside: ReturnStore,
    /// Those of its matrices, one after the other.
    cells: Vec<Arc<Packed>>,
}

impl Results {
    pub(super) fn new(results: &ReturnStore, packer: &mut Packer) -> Self {
        let matrices = results.matrices.values();
        let cells = matrices.map(|matrix| packer.pack(&matrix.values, matrix.cols));
        let mut beside = results.without_cells();
        beside.scalars.leave_later_out();
        Self {
            cells: cells.collect(),
            beside,
        }
    }

    /// The results of now, with those matrices of `self` that are the same, and what the others take.
    pub(super) fn changed_to(&self, now: &ReturnStore) -> (Self, usize) {
        let mut packer = Packer::knowing(self);
        let now = Self::new(now, &mut packer);
        let bytes = packer.bytes() + super::bytes_of_results(&now.beside);
        (now, bytes)
    }

    /// Whether the cells of one of the matrices are these, in the same place.
    #[cfg(test)]
    pub(super) fn has(&self, cells: &Arc<Packed>) -> bool {
        self.cells.iter().any(|own| Arc::ptr_eq(own, cells))
    }

    /// All that is not in the cells of the matrices.
    pub(super) const fn beside(&self) -> &ReturnStore {
        &self.beside
    }

    pub(super) fn all(&self) -> ReturnStore {
        let mut results = self.beside.clone();
        for (matrix, cells) in results.matrices.values_mut().zip(&self.cells) {
            matrix.values = cells.all();
        }
        results
    }

    /// Whether `now` holds the same, with `later` as the number for later.
    pub(super) fn are(&self, now: &ReturnStore, later: Option<&LaterId>) -> bool {
        let is_same_shape = |now: &StataMatrix, kept: &StataMatrix| {
            now.rows == kept.rows
                && now.cols == kept.cols
                && now.row_stripes == kept.row_stripes
                && now.col_stripes == kept.col_stripes
                && now.notes == kept.notes
        };
        let mut scalars = now.scalars.clone();
        let same_later = scalars.later_id().as_ref() == later;
        scalars.leave_later_out();
        same_later
            && scalars.is_same_by(&self.beside.scalars, same_scalar)
            && now.macros == self.beside.macros
            && now.has_same_notes(&self.beside)
            && same_map(&now.matrices, &self.beside.matrices, is_same_shape)
            && (now.matrices.values().zip(&self.cells))
                .all(|(matrix, cells)| cells.is(&matrix.values, matrix.cols))
    }
}

/// The estimates of a fit, without the sample and the columns of the data.
pub(super) struct Estimates {
    /// Without `v`, and its matrices have no cells.
    pub(super) beside: EstimationResult,
    v: Arc<Packed>,
    /// The cells of its matrices, one after the other.
    cells: Vec<Arc<Packed>>,
}

impl Estimates {
    pub(super) fn new(estimates: &EstimationResult, packer: &mut Packer) -> Self {
        let v = packer.pack(&estimates.v, estimates.stripes.len());
        let matrices = estimates.extra_matrices.values();
        let cells = matrices.map(|matrix| packer.pack(&matrix.values, matrix.cols));
        Self {
            v,
            cells: cells.collect(),
            beside: estimates.without_data_and_matrices(),
        }
    }

    pub(super) fn all(&self) -> EstimationResult {
        let mut estimates = self.beside.clone();
        estimates.v = self.v.all();
        let matrices = estimates.extra_matrices.values_mut();
        for (matrix, cells) in matrices.zip(&self.cells) {
            matrix.values = cells.all();
        }
        estimates
    }

    #[cfg(test)]
    pub(super) const fn v(&self) -> &Arc<Packed> {
        &self.v
    }
}

#[cfg(test)]
mod tests {
    use super::{Cell, Cells, Packed, Packer};
    use crate::session::{MatrixCell, StataMissing};

    /// A square matrix with two equal halves.
    fn symmetric(side: usize) -> Vec<f64> {
        let cell = |place: usize| {
            let (row, column) = (place / side, place % side);
            let (low, high) = (row.min(column), row.max(column));
            1.0 / (1 + low + 1000 * high) as f64
        };
        (0..side * side).map(cell).collect()
    }

    fn cells(numbers: &[f64]) -> Vec<MatrixCell> {
        numbers.iter().map(|number| number.cell()).collect()
    }

    fn bits(cells: &[MatrixCell]) -> Vec<(u64, bool)> {
        cells.iter().map(|cell| cell.bits()).collect()
    }

    /// Every size around the blocks, with one cell changed at a time: the cells come back as they
    /// were, and only the same ones are the same.
    #[test]
    fn cells_come_back_bit_by_bit() {
        for side in [1, 2, 3, 31, 32, 33, 64, 65, 100] {
            let same = symmetric(side);
            let packed = Packed::new(&same, side);
            assert!(
                matches!(&*packed.cells, Cells::Half(half) if half.len() == side * (side + 1) / 2)
            );
            assert_eq!(packed.all::<f64>(), same);
            assert_eq!(packed.all::<MatrixCell>(), cells(&same));
            assert!(packed.is(&same, side) && packed.is(&cells(&same), side));
            assert_eq!(*packed.cells, *Packed::new(&cells(&same), side).cells);
            for place in [
                0,
                1,
                side,
                side * side / 2,
                side * side - side,
                side * side - 1,
            ] {
                let place = place.min(side * side - 1);
                let mut other = same.clone();
                other[place] = f64::from_bits(other[place].to_bits() ^ 1);
                assert!(!packed.is(&other, side), "{place} of {side}");
                let one = Packed::new(&other, side);
                // A cell of the diagonal has no other half.
                let is_half = matches!(*one.cells, Cells::Half(_));
                assert_eq!(is_half, place / side == place % side, "{place} of {side}");
                assert_eq!(one.all::<f64>(), other);
                assert!(one.is(&other, side) && !one.is(&same, side));

                let mut missing = cells(&same);
                missing[place] = MatrixCell::Missing(StataMissing::Dot);
                assert!(!packed.is(&missing, side));
                let missing_one = Packed::new(&missing, side);
                assert!(matches!(*missing_one.cells, Cells::WithMissing(_)));
                assert_eq!(missing_one.all::<MatrixCell>(), missing);
                assert!(missing_one.is(&missing, side) && !missing_one.is(&same, side));
            }
        }
    }

    /// `-0` and `0` are equal, but not the same. So are all values that are no number.
    #[test]
    fn zeros_and_no_numbers_keep_their_bits() {
        let other_nan = f64::from_bits(f64::NAN.to_bits() | 5);
        for (a, b) in [(0.0, -0.0), (f64::NAN, other_nan), (f64::INFINITY, 1.0)] {
            let square = [1.0, a, b, 1.0];
            let packed = Packed::new(&square, 2);
            assert!(matches!(*packed.cells, Cells::Numbers(_)));
            assert_eq!(bits(&packed.all()), bits(&cells(&square)));
            assert!(packed.is(&square, 2) && !packed.is(&[1.0, b, a, 1.0], 2));
            let same = Packed::new(&[1.0, a, a, 1.0], 2);
            assert!(matches!(*same.cells, Cells::Half(_)));
            assert_eq!(bits(&same.all()), bits(&cells(&[1.0, a, a, 1.0])));
            assert!(!same.is(&square, 2));
        }
    }

    #[test]
    fn the_shape_counts() {
        let row = [1.0, 2.0, 3.0, 4.0];
        assert!(!Packed::new(&row, 4).is(&row, 1));
        assert!(!Packed::new(&row, 4).is(&row[..3], 4));
        assert!(!Packed::new(&symmetric(2), 2).is(&symmetric(2)[..2], 2));
        let nothing = Packed::new::<f64>(&[], 0);
        assert!(nothing.is::<f64>(&[], 0) && nothing.all::<f64>().is_empty());
    }

    #[test]
    fn the_same_matrix_is_there_once() {
        let mut packer = Packer::default();
        let of_results = packer.pack(&cells(&symmetric(50)), 50);
        let bytes = packer.bytes();
        assert!((8 * 1275..8 * 1275 + 100).contains(&bytes), "{bytes}");
        let of_estimates = packer.pack(&symmetric(50), 50);
        assert!(std::sync::Arc::ptr_eq(&of_results, &of_estimates));
        assert_eq!(packer.bytes(), bytes);
        packer.pack(&symmetric(49), 49);
        assert!(packer.bytes() > bytes);
    }
}
