//! `replace` of numbers where every row needs only its own old value: a block of new values is
//! computed, then written. Many rows are shared out to several threads, with the same result.

use super::RowSelection;
use super::data::{for_each_selection_chunk, replace_numeric_cell_in_place};
use crate::dataset::{
    ColumnData, LiveSample, MAX_STATA_BYTE, MAX_STATA_INT, MAX_STATA_LONG, MIN_STATA_BYTE,
    MIN_STATA_INT, MIN_STATA_LONG, PackedByte, PackedDouble, PackedFloat, PackedInt, PackedLong,
    PackedNum, StataNum, StataVariable,
};
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, ByGroupContext, ColumnView, FLAT_BLOCK_LEN, FlatChunk,
    PreparedCols, RowBlock,
};
use rustata_mata::wide::wide;

/// From this number of rows on, several threads write a constant faster than one.
const FILL_IN_PARALLEL: usize = 1 << 21;

/// The data around the column that changes.
pub(super) struct Beside<'a> {
    pub(super) left: &'a [StataVariable],
    pub(super) target_idx: usize,
    pub(super) right: &'a [StataVariable],
    pub(super) n_obs: usize,
    pub(super) by_ctx: Option<&'a ByGroupContext>,
    pub(super) e_sample: LiveSample<'a>,
}

impl Beside<'_> {
    /// With the column that changes, or without it if the expression does not read it.
    fn ctx<'b>(&'b self, target: Option<&'b ColumnData>) -> BoundEvalCtx<'b> {
        let (left, target_idx, right) = (self.left, self.target_idx, self.right);
        BoundEvalCtx {
            cols: match target {
                Some(target) => ColumnView::Split {
                    left,
                    target_idx,
                    target,
                    right,
                },
                None => ColumnView::SplitOmitted {
                    left,
                    target_idx,
                    right,
                },
            },
            n_obs: self.n_obs,
            by_ctx: self.by_ctx,
            e_sample: self.e_sample,
        }
    }
}

/// How many values changed, and how many of these to missing.
#[derive(Clone, Copy, Default)]
struct Changes {
    all: usize,
    to_missing: usize,
}

impl Changes {
    #[inline]
    fn write<P: PackedNum>(&mut self, cell: &mut P, new: P) {
        let changed = new != *cell;
        self.all += usize::from(changed);
        self.to_missing += usize::from(changed & new.is_missing());
        *cell = new;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn plus(self, other: Self) -> Self {
        Self {
            all: self.all + other.all,
            to_missing: self.to_missing + other.to_missing,
        }
    }
}

/// A type of cells that `replace` writes.
trait Cell: PackedNum {
    /// The least and the greatest number of a type for whole numbers. `float` and `double`, which
    /// never change their type for a number, have `None`.
    const WHOLE: Option<(f64, f64)>;

    fn cells(column: &mut ColumnData) -> &mut [Self];

    fn from_packed(value: PackedDouble) -> Self;

    /// Whether the column can keep its type when it gets this number.
    fn holds_number(value: StataNum) -> bool {
        match (value, Self::WHOLE) {
            (StataNum::Finite(x), Some((least, most))) => {
                x.fract() == 0.0 && x >= least && x <= most
            }
            _ => true,
        }
    }

    /// The same of a packed number.
    #[inline(always)]
    fn holds(value: PackedDouble) -> bool {
        match Self::WHOLE {
            Some((least, most)) => value.is_whole_within(least, most),
            None => true,
        }
    }
}

macro_rules! cell {
    ($packed:ident, $column:ident, $from_packed:path, $whole:expr) => {
        impl Cell for $packed {
            const WHOLE: Option<(f64, f64)> = $whole;

            fn cells(column: &mut ColumnData) -> &mut [Self] {
                match column {
                    ColumnData::$column(cells) => cells.as_mut_slice(),
                    _ => unreachable!("the type of the column is known"),
                }
            }

            #[inline(always)]
            fn from_packed(value: PackedDouble) -> Self {
                $from_packed(value)
            }
        }
    };
}
cell!(PackedDouble, Double, std::convert::identity, None);
cell!(PackedFloat, Float, PackedDouble::to_packed_float, None);
cell!(
    PackedLong,
    Long,
    PackedDouble::to_packed_long,
    Some((MIN_STATA_LONG as f64, MAX_STATA_LONG as f64))
);
cell!(
    PackedInt,
    Int,
    PackedDouble::to_packed_int,
    Some((MIN_STATA_INT as f64, MAX_STATA_INT as f64))
);
cell!(
    PackedByte,
    Byte,
    PackedDouble::to_packed_byte,
    Some((MIN_STATA_BYTE as f64, MAX_STATA_BYTE as f64))
);

/// `replace` of one column.
pub(super) struct Replacement<'a> {
    pub(super) beside: Beside<'a>,
    /// Without random numbers, running sums and subscripts on the column that changes.
    pub(super) expr: &'a BoundNumExpr,
    /// Whether the column changes its type for a value that does not fit.
    pub(super) promote: bool,
    pub(super) threads: usize,
}

/// The new values of a block, computed from `ctx`.
struct Source<'a> {
    ctx: &'a BoundEvalCtx<'a>,
    prep: &'a PreparedCols<'a>,
}

impl Replacement<'_> {
    /// Changes the rows of `selection` in `target` and returns how many values changed, and how
    /// many of these to missing.
    pub(super) fn run(&self, target: &mut ColumnData, selection: &RowSelection) -> (usize, usize) {
        let mut changes = Changes::default();
        if let BoundNumExpr::Const(number) = *self.expr
            && self.expr.packed_is_exact()
            && self.beside.n_obs < FILL_IN_PARALLEL
        {
            for_each_selection_chunk(selection, self.expr.whole_from(), |rows| {
                self.fill_block(target, number, &rows, &mut changes);
            });
        } else if !self.run_in_parallel(target, selection, &mut changes) {
            if self.expr.references_col(self.beside.target_idx) {
                for_each_selection_chunk(selection, self.expr.whole_from(), |rows| {
                    self.replace_block(target, None, &rows, &mut changes);
                });
            } else {
                let ctx = self.beside.ctx(None);
                let prep = self.expr.prepare_cols(&ctx);
                let source = Source {
                    ctx: &ctx,
                    prep: &prep,
                };
                for_each_selection_chunk(selection, self.expr.whole_from(), |rows| {
                    self.replace_block(target, Some(&source), &rows, &mut changes);
                });
            }
        }
        (changes.all, changes.to_missing)
    }

    /// [`Self::run`] for those rows of `selection` where `condition` holds. It reads the old value
    /// of its own row. Also returns whether there is such a row.
    pub(super) fn run_where(
        &self,
        target: &mut ColumnData,
        selection: &RowSelection,
        condition: &BoundNumExpr,
    ) -> (usize, usize, bool) {
        let mut changes = Changes::default();
        let mut any = false;
        let whole_from = self.expr.whole_from();
        let mut values = [0.0; FLAT_BLOCK_LEN];
        let mut flags = [false; FLAT_BLOCK_LEN];
        let mut places = [0; FLAT_BLOCK_LEN];
        for_each_selection_chunk(selection, usize::MAX, |rows| {
            let ctx = self.beside.ctx(Some(target));
            let prep = condition.prepare_cols(&ctx);
            let values = condition.eval_row_block(&prep, &ctx, None, &rows, &mut values);
            for (flag, &value) in flags.iter_mut().zip(values) {
                *flag = value != 0.0;
            }
            let flags = &flags[..values.len()];
            let rows = match rows.places() {
                FlatChunk::Contig(first) => RowBlock::of(first, flags, whole_from, &mut places),
                FlatChunk::Rows(rows) => {
                    let mut taken = 0;
                    for (&row, &on) in rows.iter().zip(flags) {
                        places[taken] = row;
                        taken += usize::from(on);
                    }
                    RowBlock::Rows(&places[..taken])
                }
            };
            if rows.len() > 0 {
                any = true;
                self.replace_block(target, None, &rows, &mut changes);
            }
        });
        (changes.all, changes.to_missing, any)
    }

    /// The same number for all of the `rows`.
    fn fill_block(
        &self,
        target: &mut ColumnData,
        number: StataNum,
        rows: &RowBlock<'_>,
        changes: &mut Changes,
    ) {
        let holds = match target {
            ColumnData::Byte(_) => PackedByte::holds_number(number),
            ColumnData::Int(_) => PackedInt::holds_number(number),
            ColumnData::Long(_) => PackedLong::holds_number(number),
            _ => true,
        };
        if self.promote && !holds {
            let mut first = None;
            rows.for_each_row(|row| first = first.or(Some(row)));
            if let Some(first) = first {
                // The column gets another type.
                let Changes { all, to_missing } = changes;
                replace_numeric_cell_in_place(target, first, number, all, to_missing);
            }
        }
        let number = number.to_packed_double().raw();
        match target {
            ColumnData::Byte(_) => fill_cells::<PackedByte>(target, number, rows, changes),
            ColumnData::Int(_) => fill_cells::<PackedInt>(target, number, rows, changes),
            ColumnData::Long(_) => fill_cells::<PackedLong>(target, number, rows, changes),
            ColumnData::Float(_) => fill_cells::<PackedFloat>(target, number, rows, changes),
            ColumnData::Double(_) => fill_cells::<PackedDouble>(target, number, rows, changes),
            ColumnData::Str(_) | ColumnData::StrL(_) => unreachable!("the column is numeric"),
        }
    }

    fn replace_block(
        &self,
        target: &mut ColumnData,
        source: Option<&Source<'_>>,
        rows: &RowBlock<'_>,
        changes: &mut Changes,
    ) {
        let done = match target {
            ColumnData::Byte(_) => self.write_block::<PackedByte>(target, source, rows, changes),
            ColumnData::Int(_) => self.write_block::<PackedInt>(target, source, rows, changes),
            ColumnData::Long(_) => self.write_block::<PackedLong>(target, source, rows, changes),
            ColumnData::Float(_) => self.write_block::<PackedFloat>(target, source, rows, changes),
            ColumnData::Double(_) => {
                self.write_block::<PackedDouble>(target, source, rows, changes)
            }
            ColumnData::Str(_) | ColumnData::StrL(_) => unreachable!("the column is numeric"),
        };
        if done {
            return;
        }
        // One of the values does not fit, so that the column gets another type at that row.
        rows.for_each_row(|row| {
            let value = self.expr.eval_pure(&self.beside.ctx(Some(target)), row);
            let Changes { all, to_missing } = changes;
            replace_numeric_cell_in_place(target, row, value, all, to_missing);
        });
    }

    /// Writes nothing and returns `false` if one of the values does not fit.
    #[inline]
    fn write_block<P: Cell>(
        &self,
        target: &mut ColumnData,
        source: Option<&Source<'_>>,
        rows: &RowBlock<'_>,
        changes: &mut Changes,
    ) -> bool {
        let mut values = [0.0; FLAT_BLOCK_LEN];
        let values = match source {
            Some(source) => self.values::<P>(source, rows, &mut values),
            None => {
                let ctx = self.beside.ctx(Some(target));
                let prep = self.expr.prepare_cols(&ctx);
                let source = Source {
                    ctx: &ctx,
                    prep: &prep,
                };
                self.values::<P>(&source, rows, &mut values)
            }
        };
        let Some(values) = values else {
            return false;
        };
        write_values(P::cells(target), 0, rows, values, changes);
        true
    }

    /// The packed new values, or `None` if one of them does not fit into `P`.
    #[inline]
    fn values<'v, P: Cell>(
        &self,
        source: &Source<'_>,
        rows: &RowBlock<'_>,
        values: &'v mut [f64; FLAT_BLOCK_LEN],
    ) -> Option<&'v [f64]> {
        let any_fits = P::WHOLE.is_none() || !self.promote;
        if any_fits || self.expr.packed_is_exact() {
            let values = (self.expr).eval_row_block(source.prep, source.ctx, None, rows, values);
            let too_wide = || {
                wide(
                    #[inline(always)]
                    || {
                        rows.count(
                            values,
                            #[inline(always)]
                            |value| !P::holds(PackedDouble::from_raw(value)),
                        )
                    },
                )
            };
            return (any_fits || too_wide() == 0).then_some(values);
        }
        for (place, value) in values.iter_mut().enumerate().take(rows.len()) {
            let number = (self.expr).eval_pure(source.ctx, rows.places().row_at(place));
            if !P::holds_number(number) {
                return None;
            }
            *value = number.to_packed_double().raw();
        }
        Some(&values[..rows.len()])
    }
}

/// Writes `values` into the `rows`. The first of the `cells` belongs to the row `base`.
#[inline]
fn write_values<P: Cell>(
    cells: &mut [P],
    base: usize,
    rows: &RowBlock<'_>,
    values: &[f64],
    changes: &mut Changes,
) {
    let counted = wide(
        #[inline(always)]
        || {
            let mut counted = Changes::default();
            rows.zip_cells(
                cells,
                base,
                values,
                #[inline(always)]
                |cell, value, on| {
                    let new = P::from_packed(PackedDouble::from_raw(value));
                    counted.write(cell, if on { new } else { *cell });
                },
            );
            counted
        },
    );
    changes.all += counted.all;
    changes.to_missing += counted.to_missing;
}

/// Writes one packed number into the `rows`.
#[inline]
fn fill_cells<P: Cell>(
    target: &mut ColumnData,
    number: f64,
    rows: &RowBlock<'_>,
    changes: &mut Changes,
) {
    let new = P::from_packed(PackedDouble::from_raw(number));
    let cells = P::cells(target);
    let mut counted = Changes::default();
    let values = [0.0; FLAT_BLOCK_LEN];
    rows.zip_cells(cells, 0, &values[..rows.len()], |cell, _, on| {
        counted.write(cell, if on { new } else { *cell });
    });
    changes.all += counted.all;
    changes.to_missing += counted.to_missing;
}

#[cfg(target_arch = "wasm32")]
impl Replacement<'_> {
    fn run_in_parallel(
        &self,
        _target: &mut ColumnData,
        _selection: &RowSelection,
        _changes: &mut Changes,
    ) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod parallel {
    use super::{Cell, Changes, Replacement, Source, write_values};
    use crate::commands::RowSelection;
    use crate::dataset::{
        ColumnData, PackedByte, PackedDouble, PackedFloat, PackedInt, PackedLong,
    };
    use crate::parallel::{CHUNK_SIZE, PARALLEL_EXPR_THRESHOLD, try_run_in_pool};
    use crate::runtime::expr::{DenseRows, FLAT_BLOCK_LEN};
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The values that are computed before the first of them is written, for one thread.
    const ROWS_PER_THREAD: usize = 2 * CHUNK_SIZE;

    /// How far the threads have come.
    enum Done {
        All,
        /// Up to the block that starts with this row: one of its values does not fit.
        Before(usize),
    }

    impl Replacement<'_> {
        /// Returns `false` and changes nothing if one thread should do it.
        pub(super) fn run_in_parallel(
            &self,
            target: &mut ColumnData,
            selection: &RowSelection,
            changes: &mut Changes,
        ) -> bool {
            let Some(mut rows) = selection.dense(self.expr.whole_from()) else {
                return false;
            };
            let end = rows.end;
            if self.threads <= 1
                || !crate::parallel::is_worth_threads(rows.span(), PARALLEL_EXPR_THRESHOLD)
            {
                return false;
            }
            let mut places = [0; FLAT_BLOCK_LEN];
            while rows.first < end {
                let done = match target {
                    ColumnData::Byte(_) => self.in_pool::<PackedByte>(target, rows, changes),
                    ColumnData::Int(_) => self.in_pool::<PackedInt>(target, rows, changes),
                    ColumnData::Long(_) => self.in_pool::<PackedLong>(target, rows, changes),
                    ColumnData::Float(_) => self.in_pool::<PackedFloat>(target, rows, changes),
                    ColumnData::Double(_) => self.in_pool::<PackedDouble>(target, rows, changes),
                    ColumnData::Str(_) | ColumnData::StrL(_) => {
                        unreachable!("the column is numeric")
                    }
                };
                let one_thread = match done {
                    Some(Done::All) => break,
                    Some(Done::Before(start)) => start..(start + FLAT_BLOCK_LEN).min(end),
                    // There is no pool, or it would not help.
                    None => rows.first..end,
                };
                for start in one_thread.clone().step_by(FLAT_BLOCK_LEN) {
                    let len = (end - start).min(FLAT_BLOCK_LEN);
                    let block = rows.block(start, len, &mut places);
                    self.replace_block(target, None, &block, changes);
                }
                rows.first = one_thread.end;
            }
            true
        }

        fn in_pool<P: Cell>(
            &self,
            target: &mut ColumnData,
            rows: DenseRows<'_>,
            changes: &mut Changes,
        ) -> Option<Done> {
            // An integer that does not fit must stop everything behind it.
            let any_fits = P::WHOLE.is_none() || !self.promote;
            let reads_target = self.expr.references_col(self.beside.target_idx);
            if reads_target && P::WHOLE.is_none() && self.expr.is_light() {
                return None;
            }
            let (counted, done) = if any_fits && !reads_target {
                try_run_in_pool(self.threads, || {
                    (self.write_at_once::<P>(target, rows), Done::All)
                })
            } else {
                // Not in the pool: each of its threads would keep the memory.
                let part = (self.threads.min(8) * ROWS_PER_THREAD).min(rows.span());
                let mut new = vec![P::MISSING_DOT; part];
                try_run_in_pool(self.threads, || {
                    self.compute_then_write::<P>(target, rows, &mut new)
                })
            }?;
            *changes = changes.plus(counted);
            Some(done)
        }

        fn write_at_once<P: Cell>(&self, target: &mut ColumnData, rows: DenseRows<'_>) -> Changes {
            let ctx = self.beside.ctx(None);
            let prep = self.expr.prepare_cols(&ctx);
            let source = Source {
                ctx: &ctx,
                prep: &prep,
            };
            P::cells(target)[rows.first..rows.end]
                .par_chunks_mut(CHUNK_SIZE)
                .enumerate()
                .map(|(chunk, cells)| {
                    let base = rows.first + chunk * CHUNK_SIZE;
                    let mut changes = Changes::default();
                    let mut values = [0.0; FLAT_BLOCK_LEN];
                    let mut places = [0; FLAT_BLOCK_LEN];
                    for start in (0..cells.len()).step_by(FLAT_BLOCK_LEN) {
                        let len = (cells.len() - start).min(FLAT_BLOCK_LEN);
                        let block = rows.block(base + start, len, &mut places);
                        let values = (self.expr).eval_row_block(
                            source.prep,
                            source.ctx,
                            None,
                            &block,
                            &mut values,
                        );
                        write_values(cells, base, &block, values, &mut changes);
                    }
                    changes
                })
                .reduce(Changes::default, Changes::plus)
        }

        /// As many of the new values as `new` has room for are computed while nobody writes, then
        /// written, and so on.
        fn compute_then_write<P: Cell>(
            &self,
            target: &mut ColumnData,
            rows: DenseRows<'_>,
            new: &mut [P],
        ) -> (Changes, Done) {
            let mut changes = Changes::default();
            // The first row of the first block with a value that does not fit.
            let stop = AtomicUsize::new(rows.end);
            let mut first = rows.first;
            while first < rows.end {
                let end = (first + new.len()).min(rows.end);
                self.compute::<P>(target, rows, first, &mut new[..end - first], &stop);
                let written = end.min(stop.load(Ordering::Relaxed));
                let counted = P::cells(target)[first..written]
                    .par_chunks_mut(CHUNK_SIZE)
                    .zip(new[..written - first].par_chunks(CHUNK_SIZE))
                    .enumerate()
                    .map(|(chunk, (cells, new))| {
                        let base = first + chunk * CHUNK_SIZE;
                        let mut changes = Changes::default();
                        let pairs = cells.iter_mut().zip(new);
                        if let Some(mask) = rows.mask {
                            for ((cell, &new), &on) in pairs.zip(&mask[base..]) {
                                changes.write(cell, if on { new } else { *cell });
                            }
                        } else {
                            pairs.for_each(|(cell, &new)| changes.write(cell, new));
                        }
                        changes
                    })
                    .reduce(Changes::default, Changes::plus);
                changes = changes.plus(counted);
                if written < end {
                    return (changes, Done::Before(written));
                }
                first = end;
            }
            (changes, Done::All)
        }

        /// The new cells of the rows from `first` on, up to a block with a value that does not fit.
        fn compute<P: Cell>(
            &self,
            target: &ColumnData,
            rows: DenseRows<'_>,
            first: usize,
            new: &mut [P],
            stop: &AtomicUsize,
        ) {
            let ctx = self.beside.ctx(Some(target));
            let prep = self.expr.prepare_cols(&ctx);
            let source = Source {
                ctx: &ctx,
                prep: &prep,
            };
            new.par_chunks_mut(CHUNK_SIZE)
                .enumerate()
                .for_each(|(chunk, new)| {
                    let base = first + chunk * CHUNK_SIZE;
                    let mut values = [0.0; FLAT_BLOCK_LEN];
                    let mut places = [0; FLAT_BLOCK_LEN];
                    for start in (0..new.len()).step_by(FLAT_BLOCK_LEN) {
                        if base + start >= stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let len = (new.len() - start).min(FLAT_BLOCK_LEN);
                        let block = rows.block(base + start, len, &mut places);
                        let Some(values) = self.values::<P>(&source, &block, &mut values) else {
                            stop.fetch_min(base + start, Ordering::Relaxed);
                            return;
                        };
                        let mut unused = Changes::default();
                        write_values(new, base, &block, values, &mut unused);
                    }
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Cell, PackedByte, PackedDouble, PackedInt, PackedLong, StataNum};
    use crate::commands::data::required_numeric_type_for_int_promotion;
    use crate::dataset::StataStorageType::{self, Byte, Int, Long};

    /// The rule for a packed number, that for a number, and the one that chooses the wider type say the same.
    #[test]
    fn a_column_keeps_its_type_for_the_numbers_it_holds() {
        fn check<P: Cell>(now: StataStorageType, bits: u64) {
            let packed = PackedDouble::from_raw(f64::from_bits(bits));
            let number = packed.to_stata_num();
            let stays = match number {
                StataNum::Finite(x) => required_numeric_type_for_int_promotion(now, x).is_none(),
                StataNum::Missing(_) => true,
            };
            assert_eq!(P::holds(packed), stays, "{now:?} {bits:x}");
            assert_eq!(P::holds_number(number), stays, "{now:?} {bits:x}");
        }
        let limits = [
            -127.0,
            100.0,
            -32_767.0,
            32_740.0,
            -2_147_483_647.0,
            2_147_483_620.0,
            0.0,
            -0.0,
            1e300,
            5e-324,
            f64::INFINITY,
            f64::NAN,
        ];
        let near = [-1.0, -0.5, 0.0, 0.25, 1.0];
        let numbers = (limits
            .iter()
            .flat_map(|limit| near.map(|step| limit + step)))
        .flat_map(|x| [x.next_down(), x, x.next_up()].map(f64::to_bits));
        // The codes of missing values, and what lies between them.
        let dot = PackedDouble::MISSING_DOT.raw().to_bits();
        let codes =
            (0..120).flat_map(|i| [dot + (i << 38), dot - 1 - i, (dot + (i << 38)) | 1 << 63]);
        for bits in numbers.chain(codes) {
            check::<PackedByte>(Byte, bits);
            check::<PackedInt>(Int, bits);
            check::<PackedLong>(Long, bits);
        }
    }
}
