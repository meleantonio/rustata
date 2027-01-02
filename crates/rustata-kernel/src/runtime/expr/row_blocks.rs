//! The values of an expression for many rows, in blocks of up to [`FLAT_BLOCK_LEN`] rows: with one
//! thread and with several, because an expression costs several times as much row by row.

use super::{
    BoundEvalCtx, BoundNumExpr, FLAT_BLOCK_LEN, FlatChunk, FlatOp, PreparedCols, RunningSumState,
};
use crate::dataset::MAX_STATA_DOUBLE;

/// What a value costs that is not light ([`BoundNumExpr::is_light`]), in light ones. Only several
/// threads are chosen by it.
#[cfg(not(target_arch = "wasm32"))]
const HEAVY: usize = 8;

/// At most [`FLAT_BLOCK_LEN`] rows in ascending order.
pub(crate) enum RowBlock<'a> {
    /// The first row and how many.
    Contig(usize, usize),
    Rows(&'a [usize]),
    /// From this row on those rows whose flag is on. There is a value for every flag: to compute
    /// all of them is faster than to go from one of the rows to the next.
    Flagged(usize, &'a [bool]),
}

impl<'a> RowBlock<'a> {
    /// The rows whose flag is on. The first of the `flags` belongs to the row `first`, and
    /// `places` has room for all of them.
    #[inline]
    pub(crate) fn of(
        first: usize,
        flags: &'a [bool],
        whole_from: usize,
        places: &'a mut [usize],
    ) -> Self {
        let taken = count_on(flags);
        if taken == flags.len() {
            Self::Contig(first, taken)
        } else if taken == 0 {
            Self::Rows(&[])
        } else if taken >= whole_from {
            Self::Flagged(first, flags)
        } else {
            push_rows(first, flags, places, 0);
            Self::Rows(&places[..taken])
        }
    }

    /// How many values belong to the block.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Contig(_, len) => *len,
            Self::Rows(rows) => rows.len(),
            Self::Flagged(_, flags) => flags.len(),
        }
    }

    pub(crate) fn places(&self) -> FlatChunk<'_> {
        match *self {
            Self::Contig(start, _) | Self::Flagged(start, _) => FlatChunk::Contig(start),
            Self::Rows(rows) => FlatChunk::Rows(rows),
        }
    }

    /// Calls `put` for the cells of the block with their values, and whether the row belongs to
    /// it: if not, the cell has to stay. The first of the `cells` belongs to the row `base`.
    #[inline(always)]
    pub(crate) fn zip_cells<T>(
        &self,
        cells: &mut [T],
        base: usize,
        values: &[f64],
        mut put: impl FnMut(&mut T, f64, bool),
    ) {
        match *self {
            // An empty block may stand behind the last cell.
            _ if values.is_empty() => {}
            Self::Contig(first, len) => {
                for (cell, &value) in cells[first - base..][..len].iter_mut().zip(values) {
                    put(cell, value, true);
                }
            }
            Self::Rows(rows) => {
                for (&row, &value) in rows.iter().zip(values) {
                    put(&mut cells[row - base], value, true);
                }
            }
            Self::Flagged(first, flags) => {
                let cells = &mut cells[first - base..][..flags.len()];
                for ((cell, &value), &on) in cells.iter_mut().zip(values).zip(flags) {
                    put(cell, value, on);
                }
            }
        }
    }

    /// How many rows of the block have a value that is `counted`.
    #[inline(always)]
    pub(crate) fn count(&self, values: &[f64], counted: impl Fn(f64) -> bool) -> usize {
        let all = values.iter().map(|&value| usize::from(counted(value)));
        match self {
            Self::Flagged(_, flags) => all
                .zip(*flags)
                .map(|(one, &on)| one & usize::from(on))
                .sum(),
            _ => all.sum(),
        }
    }

    /// Calls `f` for each row that belongs to the block, in ascending order.
    pub(crate) fn for_each_row(&self, mut f: impl FnMut(usize)) {
        match *self {
            Self::Contig(first, len) => (first..first + len).for_each(f),
            Self::Rows(rows) => rows.iter().copied().for_each(f),
            Self::Flagged(first, flags) => {
                for (row, &on) in (first..).zip(flags) {
                    if on {
                        f(row);
                    }
                }
            }
        }
    }
}

/// How many of the `flags` are on.
#[inline]
pub(crate) fn count_on(flags: &[bool]) -> usize {
    flags.iter().map(|&on| usize::from(on)).sum()
}

/// Writes the rows whose flag is on behind the first `taken` of `places`, and returns how many
/// there are then. The first of the `flags` belongs to the row `first`. There must be room for all
/// of them: a branch for each row would cost more than to write all.
#[inline]
pub(crate) fn push_rows(
    first: usize,
    flags: &[bool],
    places: &mut [usize],
    mut taken: usize,
) -> usize {
    assert!(taken + flags.len() <= places.len());
    for (row, &on) in (first..).zip(flags) {
        places[taken] = row;
        taken += usize::from(on);
    }
    taken
}

/// The rows of a statement that takes most of the rows in a part of the data.
#[derive(Clone, Copy)]
pub(crate) struct DenseRows<'a> {
    pub(crate) first: usize,
    pub(crate) end: usize,
    /// Of all rows, which ones are taken. `None` takes all from `first` to `end`.
    pub(crate) mask: Option<&'a [bool]>,
    /// From this number of taken rows on the values of a whole block are computed.
    pub(crate) whole_from: usize,
}

impl<'a> DenseRows<'a> {
    pub(crate) fn span(&self) -> usize {
        self.end.saturating_sub(self.first)
    }

    /// Those of the `len` rows from `start` on that are taken. `places` has room for them.
    #[inline]
    pub(crate) fn block<'p>(
        &self,
        start: usize,
        len: usize,
        places: &'p mut [usize; FLAT_BLOCK_LEN],
    ) -> RowBlock<'p>
    where
        'a: 'p,
    {
        let first = start.max(self.first).min(self.end);
        let end = (start + len).min(self.end).max(first);
        let Some(mask) = self.mask else {
            return RowBlock::Contig(first, end - first);
        };
        RowBlock::of(first, &mask[first..end], self.whole_from, places)
    }
}

impl FlatOp {
    fn is_light(self) -> bool {
        matches!(
            self,
            Self::Const(_)
                | Self::Col(_)
                | Self::RowNum
                | Self::NObs
                | Self::ESample
                | Self::Unary(_)
                | Self::Add
                | Self::Sub
                | Self::Mul
                | Self::Eq
                | Self::Ne
                | Self::Lt
                | Self::Le
                | Self::Gt
                | Self::Ge
                | Self::And
                | Self::Or
                | Self::IsMissing
        )
    }
}

/// Whether a packed value is missing.
fn is_missing(value: f64) -> bool {
    value > MAX_STATA_DOUBLE
}

impl BoundNumExpr {
    /// Computes the values for `rows` and puts them at the beginning of `values`.
    #[inline]
    pub(crate) fn eval_row_block<'v>(
        &self,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        sums: Option<&mut [RunningSumState]>,
        rows: &RowBlock<'_>,
        values: &'v mut [f64; FLAT_BLOCK_LEN],
    ) -> &'v [f64] {
        let values = &mut values[..rows.len()];
        if values.is_empty() {
            return values;
        }
        match (rows, sums) {
            (RowBlock::Flagged(..), Some(_)) => {
                unreachable!("a running sum takes the rows of the statement only")
            }
            (RowBlock::Contig(start, _), Some(sums)) => {
                self.eval_block_packed_with_sums(prep, ctx, Some(sums), *start, values);
            }
            (RowBlock::Contig(start, _) | RowBlock::Flagged(start, _), None) => {
                self.eval_block_packed_prepared(prep, ctx, *start, values);
            }
            (RowBlock::Rows(rows), Some(sums)) => {
                self.eval_rows_packed_with_sums(prep, ctx, Some(sums), rows, values);
            }
            (RowBlock::Rows(rows), None) => {
                self.eval_rows_packed_prepared(prep, ctx, rows, values);
            }
        }
        values
    }

    /// Whether packed values lose nothing, so that they can stand for what [`Self::eval_pure`]
    /// returns. The others may compute a number that is too large for a `double` of Stata: packed
    /// it is missing, but `replace` still has to see that it does not fit into a `byte`.
    pub(crate) fn packed_is_exact(&self) -> bool {
        match self {
            Self::Col(_) | Self::Flat(_) => true,
            Self::Const(value) => value.to_packed_double().to_stata_num() == *value,
            _ => false,
        }
    }

    /// From this number of wanted rows of a block on it is faster to compute the values of the
    /// whole block. More than a block has if that never pays.
    pub(crate) fn whole_from(&self) -> usize {
        match self {
            Self::Const(_) => FLAT_BLOCK_LEN / 8,
            Self::Col(_) => FLAT_BLOCK_LEN / 4,
            Self::Flat(prog) => prog.whole_from(),
            _ => usize::MAX,
        }
    }

    /// Whether the values cost about as little as it takes to read and write a cell, as in
    /// `y + 0.01 * x`. If they replace what they are computed from, one thread is faster than
    /// several, which have to keep the new values somewhere before they write them.
    pub(crate) fn is_light(&self) -> bool {
        let Self::Flat(prog) = self else {
            return matches!(self, Self::Const(_) | Self::Col(_));
        };
        prog.ops.len() <= 6 && prog.ops.iter().all(|op| op.is_light())
    }

    /// The packed values in the `rows`, 0 in the other rows of the data, and how many of the values
    /// are missing.
    pub(crate) fn packed_values(
        &self,
        ctx: &BoundEvalCtx<'_>,
        rows: DenseRows<'_>,
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
    ) -> (Vec<f64>, usize) {
        let prep = self.prepare_cols(ctx);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let as_it_is = |value| value;
            if let Some(result) = self.collect_in_parallel(
                threads, &prep, ctx, ctx.n_obs, rows, 0.0, as_it_is, is_missing,
            ) {
                return result;
            }
        }
        let mut cells = vec![0.0; ctx.n_obs];
        let mut missing = 0;
        let (mut values, mut places) = ([0.0; FLAT_BLOCK_LEN], [0; FLAT_BLOCK_LEN]);
        for start in (rows.first..rows.end).step_by(FLAT_BLOCK_LEN) {
            let len = (rows.end - start).min(FLAT_BLOCK_LEN);
            let taken = rows.block(start, len, &mut places);
            let values = self.eval_row_block(&prep, ctx, None, &taken, &mut values);
            taken.zip_cells(&mut cells, 0, values, |cell, value, on| {
                missing += usize::from(on & is_missing(value));
                *cell = if on { value } else { *cell };
            });
        }
        (cells, missing)
    }

    /// [`Self::packed_values`] for a list of rows, which are few.
    pub(crate) fn packed_values_in(
        &self,
        ctx: &BoundEvalCtx<'_>,
        rows: &[usize],
    ) -> (Vec<f64>, usize) {
        let prep = self.prepare_cols(ctx);
        let mut cells = vec![0.0; ctx.n_obs];
        let mut missing = 0;
        let mut values = [0.0; FLAT_BLOCK_LEN];
        for rows in rows.chunks(FLAT_BLOCK_LEN) {
            let values = &mut values[..rows.len()];
            self.eval_rows_packed_prepared(&prep, ctx, rows, values);
            for (&row, &value) in rows.iter().zip(&*values) {
                cells[row] = value;
                missing += usize::from(is_missing(value));
            }
        }
        (cells, missing)
    }

    /// `of(value)` for the `rows` and `elsewhere` for the other rows of `0..n_obs`, computed by
    /// several threads, and how many of the results are `counted`: `elsewhere` never is. `None` if
    /// one thread should do it.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_in_parallel<T: Copy + Send + Sync>(
        &self,
        threads: usize,
        prep: &PreparedCols<'_>,
        ctx: &BoundEvalCtx<'_>,
        n_obs: usize,
        rows: DenseRows<'_>,
        elsewhere: T,
        of: impl Fn(f64) -> T + Send + Sync,
        counted: impl Fn(T) -> bool + Send + Sync,
    ) -> Option<(Vec<T>, usize)> {
        let limit = crate::parallel::PARALLEL_EXPR_THRESHOLD;
        // A logarithm costs as much as many sums.
        let work = rows.span() * if self.is_light() { 1 } else { HEAVY };
        if threads <= 1 || rows.span() < limit || !crate::parallel::leaves_room_for(work, limit) {
            return None;
        }
        crate::parallel::collect_blocks::<_, _, FLAT_BLOCK_LEN>(
            threads,
            n_obs,
            elsewhere,
            || ([0.0; FLAT_BLOCK_LEN], [0; FLAT_BLOCK_LEN]),
            |(values, places), start, cells| {
                let taken = rows.block(start, cells.len(), places);
                let values = self.eval_row_block(prep, ctx, None, &taken, values);
                let mut count = 0;
                taken.zip_cells(cells, start, values, |cell, value, on| {
                    let new = of(value);
                    count += usize::from(on & counted(new));
                    *cell = if on { new } else { *cell };
                });
                count
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_have_exactly_the_rows_that_are_taken() {
        let mask: Vec<bool> = (0..300)
            .map(|row| (64..128).contains(&row) || row % 7 == 3)
            .collect();
        for (first, end) in [
            (0, 300),
            (10, 290),
            (70, 75),
            (64, 128),
            (100, 100),
            (299, 300),
        ] {
            for (mask, whole_from) in [
                (None, 1),
                (Some(mask.as_slice()), usize::MAX),
                (Some(mask.as_slice()), 1),
                (Some(mask.as_slice()), 10),
            ] {
                let rows = DenseRows {
                    first,
                    end,
                    mask,
                    whole_from,
                };
                let wanted: Vec<usize> = (first..end)
                    .filter(|&row| mask.is_none_or(|mask| mask[row]))
                    .collect();
                let mut found = Vec::new();
                let mut places = [0; FLAT_BLOCK_LEN];
                for start in (0..300).step_by(FLAT_BLOCK_LEN) {
                    let len = (300 - start).min(FLAT_BLOCK_LEN);
                    let block = rows.block(start, len, &mut places);
                    let values: Vec<f64> = (0..block.len()).map(|place| place as f64).collect();
                    let mut cells = [-1.0; 300];
                    block.zip_cells(&mut cells, 0, &values, |cell, value, on| {
                        *cell = if on { value } else { *cell };
                    });
                    let first_found = found.len();
                    block.for_each_row(|row| found.push(row));
                    let written: Vec<usize> = (0..300).filter(|&row| cells[row] >= 0.0).collect();
                    assert_eq!(found[first_found..], written);
                    if let Some(row) = written.first()
                        && let RowBlock::Contig(first, _) | RowBlock::Flagged(first, _) = block
                    {
                        assert_eq!(cells[*row], (row - first) as f64);
                    }
                }
                assert_eq!(found, wanted, "{first}..{end}, mask {}", mask.is_some());
            }
        }
    }
}
