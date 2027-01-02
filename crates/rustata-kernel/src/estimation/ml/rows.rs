//! The observations of the sample that an `ml` program works on: where they are in the data, and
//! loops over blocks of them.

use std::sync::{Arc, Mutex, PoisonError};

use crate::dataset::{ColumnData, MAX_STATA_DOUBLE, PackedDouble, StataNum, StataVariable};
use crate::parallel::{PARALLEL_SUMMARY_ROW_THRESHOLD, for_each_task, is_worth_threads};
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, Expr, FLAT_BLOCK_LEN, col_fill_packed_block, col_fill_packed_rows,
    eval_expr, parse_expr,
};
use crate::session::{SessionError, StataSession};

/// Observations that a loop takes at once.
pub(in crate::estimation) const BLOCK: usize = FLAT_BLOCK_LEN;
/// Observations that one task takes where several threads share the work: whole blocks.
pub(in crate::estimation) const TASK: usize = 128 * BLOCK;

/// About as many products as a value of a density costs.
pub(super) const WORK: usize = 8;

/// Observation `i` of the sample is in row `rows[i]` of the data.
#[derive(Debug, Clone)]
pub struct SampleRows {
    rows: Arc<Vec<usize>>,
    order: Order,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Order {
    /// Each row is the one after the last, from this one on.
    Straight(usize),
    Ascending,
    Any,
}

/// The rows of a block of observations.
enum Block<'a> {
    Straight(usize),
    Rows(&'a [usize]),
}

impl SampleRows {
    pub(in crate::estimation) fn new(rows: Arc<Vec<usize>>) -> Self {
        let order = if rows.windows(2).all(|pair| pair[1] == pair[0] + 1) {
            Order::Straight(rows.first().copied().unwrap_or(0))
        } else if rows.is_sorted() {
            Order::Ascending
        } else {
            Order::Any
        };
        Self { rows, order }
    }

    pub(in crate::estimation) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(in crate::estimation) fn rows(&self) -> &Arc<Vec<usize>> {
        &self.rows
    }

    /// Whether both are the same list. Equal ones that were found separately may count as different.
    pub(super) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows)
    }

    /// Whether these are all of the `n` rows of the data, in order.
    fn are_all_of(&self, n: usize) -> bool {
        self.order == Order::Straight(0) && self.len() == n
    }

    /// The rows of the `len` observations from `start` on.
    #[inline(always)]
    fn block(&self, start: usize, len: usize) -> Block<'_> {
        match self.order {
            Order::Straight(first) => Block::Straight(first + start),
            _ => Block::Rows(&self.rows[start..start + len]),
        }
    }

    /// The cells of a column, without those of a missing value or a text: then there are none.
    pub(super) fn read(&self, data: &ColumnData, threads: usize) -> Option<Vec<f64>> {
        if data.storage_type().is_string() {
            return None;
        }
        let missing = std::sync::atomic::AtomicBool::new(false);
        let mut values = vec![0.0; self.len()];
        in_blocks(threads, 1, &mut values, |start, out| {
            match self.block(start, out.len()) {
                Block::Straight(row) => col_fill_packed_block(data, row, out),
                Block::Rows(rows) => col_fill_packed_rows(data, rows, out),
            }
            if out.iter().fold(false, |any, &v| any | is_missing(v)) {
                missing.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        (!missing.into_inner()).then_some(values)
    }

    /// Writes the cells of the sample. `fill` gets the first observation of a block and the place for
    /// the values of all of its observations; whatever does not fit into a `double` is missing. A
    /// value costs about as much as `work` products.
    fn write(
        &self,
        threads: usize,
        work: usize,
        cells: &mut [PackedDouble],
        fill: impl Fn(usize, &mut [f64]) + Sync,
    ) {
        if let Order::Straight(first) = self.order {
            let cells = &mut cells[first..first + self.len()];
            return in_blocks(threads, work, cells, |start, cells| {
                let mut values = [0.0; BLOCK];
                let values = &mut values[..cells.len()];
                fill(start, values);
                for (cell, &value) in cells.iter_mut().zip(&*values) {
                    *cell = packed(value);
                }
            });
        }
        // The observations from `start` on, which lie in `cells`: the first of these is in row `base`.
        let part = |(start, rows, base, cells): (usize, &[usize], usize, &mut [PackedDouble])| {
            let mut values = [0.0; BLOCK];
            for (start, rows) in (start..).step_by(BLOCK).zip(rows.chunks(BLOCK)) {
                let values = &mut values[..rows.len()];
                fill(start, values);
                for (&row, &value) in rows.iter().zip(&*values) {
                    cells[row - base] = packed(value);
                }
            }
        };
        if self.order != Order::Ascending || !are_many(threads, self.len(), work) {
            return part((0, &self.rows, 0, cells));
        }
        let (mut base, mut left) = (0, cells);
        let mut tasks = Vec::with_capacity(self.len().div_ceil(TASK));
        for (start, rows) in (0..).step_by(TASK).zip(self.rows.chunks(TASK)) {
            let end = rows[rows.len() - 1] + 1;
            let (cells, rest) = left.split_at_mut(end - base);
            tasks.push((start, rows, base, cells));
            (base, left) = (end, rest);
        }
        for_each_task(threads, tasks, part);
    }
}

fn is_missing(packed: f64) -> bool {
    packed > MAX_STATA_DOUBLE
}

/// [`PackedDouble::from_f64_lossy`] without branches.
#[inline(always)]
fn packed(value: f64) -> PackedDouble {
    PackedDouble::from_raw(if value.abs() <= MAX_STATA_DOUBLE {
        value + 0.0
    } else {
        PackedDouble::MISSING_DOT.raw()
    })
}

/// Whether several threads finish light work on `n` observations sooner.
pub(in crate::estimation) fn are_many(threads: usize, n: usize, work: usize) -> bool {
    threads > 1 && n > TASK && is_worth_threads(n * work, PARALLEL_SUMMARY_ROW_THRESHOLD)
}

/// Calls `fill` for blocks of the cells with the place of the first one of the block.
pub(super) fn in_blocks<T: Send>(
    threads: usize,
    work: usize,
    cells: &mut [T],
    fill: impl Fn(usize, &mut [T]) + Sync,
) {
    let part = |(start, cells): (usize, &mut [T])| {
        for (start, block) in (start..).step_by(BLOCK).zip(cells.chunks_mut(BLOCK)) {
            fill(start, block);
        }
    };
    if !are_many(threads, cells.len(), work) {
        return part((0, cells));
    }
    let tasks = (0..).step_by(TASK).zip(cells.chunks_mut(TASK)).collect();
    for_each_task(threads, tasks, part);
}

/// Finds the observations of a sample again after a program has sorted the data: a variable holds the
/// place of each of them in the sample.
#[derive(Debug)]
pub struct Tracker {
    variable: String,
    /// Where they were at the last look.
    last: SampleRows,
    /// Where they are if the cells of the variable are those with this token.
    found: Mutex<Option<(u64, SampleRows)>>,
}

impl Clone for Tracker {
    fn clone(&self) -> Self {
        let found = self.found.lock().unwrap_or_else(PoisonError::into_inner);
        Self {
            variable: self.variable.clone(),
            last: self.last.clone(),
            found: Mutex::new(found.clone()),
        }
    }
}

impl Tracker {
    pub(super) fn new(variable: String, last: SampleRows) -> Self {
        Self {
            variable,
            last,
            found: Mutex::new(None),
        }
    }

    pub(super) fn last(&self) -> &SampleRows {
        &self.last
    }

    /// Where the observations are now. This costs nothing until something writes to the variable or
    /// moves rows.
    pub(super) fn now(&self, session: &StataSession) -> Result<SampleRows, SessionError> {
        let var = (session.dataset().variable(&self.variable)).ok_or_else(|| {
            SessionError::runtime(198, "evaluator altered ml sample tracking variable")
        })?;
        let token = var.cells_epoch();
        let mut found = self.found.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((of, rows)) = &*found
            && *of == token
        {
            return Ok(rows.clone());
        }
        let place = |row: usize| match var.data() {
            ColumnData::Double(cells) => {
                (cells.as_slice().get(row)).map(|cell| (cell.raw(), cell.is_missing()))
            }
            data => match data.get_num(row) {
                Some(StataNum::Finite(place)) => Some((place, false)),
                _ => None,
            },
        };
        let is_at = |(at, &row): (usize, &usize)| place(row) == Some((at as f64, false));
        let rows = if self.last.rows.iter().enumerate().all(is_at) {
            self.last.clone()
        } else {
            let mut rows = vec![usize::MAX; self.last.len()];
            for row in 0..session.dataset().n_obs() {
                if let Some((at, false)) = place(row)
                    && at >= 0.0
                    && at.fract() == 0.0
                    && let Some(found) = rows.get_mut(at as usize)
                    && *found == usize::MAX
                {
                    *found = row;
                }
            }
            if rows.contains(&usize::MAX) {
                return Err(SessionError::runtime(
                    198,
                    "evaluator dropped or corrupted estimation sample observations",
                ));
            }
            SampleRows::new(Arc::new(rows))
        };
        *found = Some((token, rows.clone()));
        Ok(rows)
    }

    /// [`Self::now`] where the last look is `rows`, which were found just now.
    pub(super) fn moved_to(&self, rows: SampleRows) -> Self {
        let found = self.found.lock().unwrap_or_else(PoisonError::into_inner);
        let found = found.as_ref().map(|(token, _)| (*token, rows.clone()));
        Self {
            variable: self.variable.clone(),
            last: rows,
            found: Mutex::new(found),
        }
    }
}

/// Makes `name` a `double` variable with values in the sample, missing in the other rows. For
/// `fill` and `work` see [`SampleRows::write`].
pub(super) fn set_double(
    session: &mut StataSession,
    name: &str,
    rows: &SampleRows,
    work: usize,
    fill: impl Fn(usize, &mut [f64]) + Sync,
) -> Result<(), SessionError> {
    let threads = session.processors();
    let dataset = session.dataset_mut();
    let n = dataset.n_obs();
    // The memory of a column that nothing else holds is used again.
    let own = dataset.variable_index(name).filter(|&index| {
        let held = dataset.variables()[index].held_data();
        held.is_some_and(|data| {
            matches!(**data, ColumnData::Double(_)) && Arc::strong_count(data) == 1
        })
    });
    if let Some(index) = own {
        dataset.with_column_mut_and_refs(index, |_, data, _, _| {
            if let ColumnData::Double(cells) = data {
                let cells = cells.as_mut_slice();
                if !rows.are_all_of(n) {
                    cells.fill(PackedDouble::MISSING_DOT);
                }
                rows.write(threads, work, cells, fill);
            }
        });
        dataset.finalize_column_mutation(index, false);
        return Ok(());
    }
    let column = double_column(n, rows, threads, work, fill);
    set_column(session, name, Arc::new(column))
}

/// The cells of the variable that [`set_double`] makes in data of `n` rows.
pub(super) fn double_column(
    n: usize,
    rows: &SampleRows,
    threads: usize,
    work: usize,
    fill: impl Fn(usize, &mut [f64]) + Sync,
) -> ColumnData {
    let mut cells = vec![PackedDouble::MISSING_DOT; n];
    rows.write(threads, work, &mut cells, fill);
    ColumnData::Double(cells.into())
}

/// Gives the variable `name` these cells, which it shares with whoever holds them.
pub(super) fn set_column(
    session: &mut StataSession,
    name: &str,
    cells: Arc<ColumnData>,
) -> Result<(), SessionError> {
    let dataset = session.dataset_mut();
    if dataset.variable_index(name).is_some() {
        dataset.replace_variable_shared(name, cells)
    } else {
        dataset.add_variable_unchecked_valid(StataVariable::with_arc(name, cells))
    }
}

/// A numeric expression, ready to be computed for any rows.
pub(in crate::estimation) enum Numbers {
    /// In blocks. Packed values lose nothing here.
    Packed(BoundNumExpr),
    /// The values of all rows.
    Cells(Vec<StataNum>),
}

impl Numbers {
    pub(super) fn parse(session: &StataSession, text: &str) -> Result<Self, SessionError> {
        let expr = parse_expr(text)?;
        if let Some(bound) = BoundNumExpr::compile(&expr, session, None, false) {
            if bound.packed_is_exact() {
                return Ok(Self::Packed(bound));
            }
            let ctx = BoundEvalCtx::from_session(session);
            return Ok(Self::Cells(bound.eval_pure_vec(
                &ctx,
                None,
                session.processors(),
            )));
        }
        let all = 0..session.dataset().n_obs();
        let cells = all.map(|row| eval_expr(&expr, session, Some(row))?.as_num());
        Ok(Self::Cells(cells.collect::<Result<_, _>>()?))
    }

    /// The expression, if blocks give the values that a row after the other gives.
    pub(in crate::estimation) fn in_blocks(session: &StataSession, expr: &Expr) -> Option<Self> {
        let bound = BoundNumExpr::compile(expr, session, None, false)?;
        bound.packed_is_exact().then_some(Self::Packed(bound))
    }

    /// The values in the rows, NaN for missing ones.
    pub(in crate::estimation) fn values(
        &self,
        session: &StataSession,
        rows: &SampleRows,
    ) -> Vec<f64> {
        let ctx = BoundEvalCtx::from_session(session);
        let mut all = vec![0.0; rows.len()];
        let read = self.reader(&ctx, rows);
        in_blocks(session.processors(), self.work(), &mut all, read);
        all
    }

    /// A function that writes the values of the block of observations from `start` on, NaN for
    /// missing ones.
    pub(in crate::estimation) fn reader<'a>(
        &'a self,
        ctx: &'a BoundEvalCtx<'a>,
        rows: &'a SampleRows,
    ) -> impl Fn(usize, &mut [f64]) + Sync + 'a {
        let prepared = match self {
            Self::Packed(bound) => Some((bound, bound.prepare_cols(ctx))),
            Self::Cells(_) => None,
        };
        move |start, out| {
            let block = rows.block(start, out.len());
            match (self, &prepared, block) {
                (_, Some((bound, prep)), block) => {
                    match block {
                        Block::Straight(row) => {
                            bound.eval_block_packed_prepared(prep, ctx, row, out);
                        }
                        Block::Rows(rows) => bound.eval_rows_packed_prepared(prep, ctx, rows, out),
                    }
                    for value in out {
                        *value = if is_missing(*value) { f64::NAN } else { *value };
                    }
                }
                (Self::Cells(cells), _, block) => {
                    for (i, value) in out.iter_mut().enumerate() {
                        let row = match block {
                            Block::Straight(row) => row + i,
                            Block::Rows(rows) => rows[i],
                        };
                        *value = match cells.get(row) {
                            Some(StataNum::Finite(value)) => *value,
                            _ => f64::NAN,
                        };
                    }
                }
                (Self::Packed(_), None, _) => unreachable!("a packed expression is prepared"),
            }
        }
    }

    /// A value costs about as much as so many products.
    pub(in crate::estimation) fn work(&self) -> usize {
        match self {
            Self::Packed(bound) if !bound.is_light() => WORK,
            _ => 1,
        }
    }
}

/// Calls `f` with each observation of the sample for which `cond` holds and its value, in order. At
/// the first missing value it ends and returns false.
pub(super) fn for_each_value(
    session: &StataSession,
    rows: &SampleRows,
    values: &Numbers,
    cond: Option<&Numbers>,
    mut f: impl FnMut(usize, f64),
) -> bool {
    let ctx = BoundEvalCtx::from_session(session);
    let threads = session.processors();
    let read = values.reader(&ctx, rows);
    let holds = cond.map(|cond| cond.reader(&ctx, rows));
    // Several threads compute the values first, one adds them up.
    let work = values.work();
    let computed = are_many(threads, rows.len(), work).then(|| {
        let mut all = vec![0.0; rows.len()];
        in_blocks(threads, work, &mut all, &read);
        all
    });
    let (mut block, mut on) = ([0.0; BLOCK], [0.0; BLOCK]);
    for start in (0..rows.len()).step_by(BLOCK) {
        let len = (rows.len() - start).min(BLOCK);
        let block = match &computed {
            Some(all) => &all[start..start + len],
            None => {
                read(start, &mut block[..len]);
                &block[..len]
            }
        };
        let Some(holds) = &holds else {
            for (i, &value) in (start..).zip(block) {
                if !value.is_finite() {
                    return false;
                }
                f(i, value);
            }
            continue;
        };
        let on = &mut on[..len];
        holds(start, on);
        for ((i, &value), &on) in (start..).zip(block).zip(&*on) {
            // A condition that is missing does not hold.
            if on.is_nan() || on == 0.0 {
                continue;
            }
            if !value.is_finite() {
                return false;
            }
            f(i, value);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(script: &str) -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session.run_script(script).expect("the data");
        session
    }

    fn sample(rows: impl IntoIterator<Item = usize>) -> SampleRows {
        SampleRows::new(Arc::new(rows.into_iter().collect()))
    }

    /// Samples of `n` rows that are all rows, some in a row, some with gaps, and in no order.
    fn samples(n: usize) -> [SampleRows; 5] {
        let samples = [
            sample(0..n),
            sample(n / 3..n),
            sample((0..n).filter(|row| row % 7 != 3)),
            sample((0..n).rev()),
            sample(
                (0..n)
                    .map(|row| (row + n / 2) % n)
                    .filter(|row| row % 5 > 0),
            ),
        ];
        let orders = samples.each_ref().map(|sample| sample.order);
        assert_eq!(orders[0], Order::Straight(0));
        assert_eq!(orders[1], Order::Straight(n / 3));
        assert_eq!(orders[2..], [Order::Ascending, Order::Any, Order::Any]);
        samples
    }

    #[test]
    fn values_get_to_their_rows_with_any_number_of_threads() {
        let value = |at: usize| match at % 11 {
            4 => f64::NAN,
            5 => -0.0,
            6 => 1e308,
            7 => -MAX_STATA_DOUBLE,
            _ => at as f64 / 3.0,
        };
        for n in [90, 3 * TASK + 17] {
            for sample in samples(n) {
                let mut plain = vec![PackedDouble::MISSING_DOT; n];
                for (at, &row) in sample.rows.iter().enumerate() {
                    plain[row] = PackedDouble::from_f64_lossy(value(at));
                }
                let read: Option<Vec<f64>> = (sample.rows.iter())
                    .map(|&row| Some(plain[row]).filter(|cell| !cell.is_missing()))
                    .map(|cell| cell.map(PackedDouble::raw))
                    .collect();
                assert_eq!(read, None);
                for threads in [1, 3] {
                    // Enough work for threads even here.
                    let written = double_column(n, &sample, threads, 1_000, |start, out| {
                        for (at, out) in (start..).zip(out) {
                            *out = value(at);
                        }
                    });
                    let ColumnData::Double(written) = &written else {
                        panic!("not a double");
                    };
                    let bits = |cells: &[PackedDouble]| -> Vec<u64> {
                        cells.iter().map(|cell| cell.raw().to_bits()).collect()
                    };
                    assert_eq!(bits(written.as_slice()), bits(&plain));
                    let data = ColumnData::Double(plain.clone().into());
                    assert_eq!(sample.read(&data, threads), None);
                    let whole = ColumnData::Double(
                        (0..n)
                            .map(|row| PackedDouble::from_f64_lossy(row as f64))
                            .collect::<Vec<_>>()
                            .into(),
                    );
                    let rows: Vec<f64> = sample.rows.iter().map(|&row| row as f64).collect();
                    assert_eq!(sample.read(&whole, threads), Some(rows));
                }
            }
        }
    }

    #[test]
    fn a_column_that_somebody_else_holds_is_not_written_to() {
        let mut session = session("set obs 200\ngenerate double x = 7\ngenerate str1 s = \"a\"\n");
        let rows = sample(10..200);
        let held = session
            .dataset()
            .variable("x")
            .expect("x")
            .held_data()
            .cloned();
        for round in 0..3 {
            for name in ["x", "s", "new"] {
                let fill = |start: usize, out: &mut [f64]| {
                    for (at, out) in (start..).zip(out) {
                        *out = (at + round) as f64;
                    }
                };
                let before = session
                    .dataset()
                    .variable(name)
                    .map(StataVariable::cells_epoch);
                set_double(&mut session, name, &rows, 1, fill).expect("a variable");
                let variable = session.dataset().variable(name).expect("the variable");
                assert_ne!(before, Some(variable.cells_epoch()));
                for row in 0..200 {
                    let expected = (row >= 10).then(|| (row - 10 + round) as f64);
                    let found = match variable.data().get_num(row) {
                        Some(StataNum::Finite(value)) => Some(value),
                        _ => None,
                    };
                    assert_eq!(found, expected, "{name} in row {row}");
                }
            }
        }
        if let Some(held) = held {
            assert_eq!(held.get_num(20), Some(StataNum::Finite(7.0)));
        }
    }

    #[test]
    fn the_sample_is_found_again_wherever_it_went() {
        let mut session = session(
            "set obs 50\ngenerate double key = mod(_n * 17, 50)\ngenerate double old = _n\n\
             generate double at = _n - 11 if _n > 10\n",
        );
        let first = sample(10..50);
        let tracker = Tracker::new("at".to_string(), first.clone());
        let now = tracker.now(&session).expect("the sample");
        assert!(now.is(&first));
        for step in [
            "sort key",
            "generate double other = 1",
            "sort old",
            "gsort -key",
            "drop in 1/3",
            "sort key old",
        ] {
            if step.starts_with("drop") {
                // None of the sample.
                session
                    .run_script("sort old\ndrop in 1/3")
                    .expect("fewer rows");
            } else {
                session.run_script(step).expect("a step");
            }
            for _ in 0..2 {
                let rows = tracker.now(&session).expect("the sample");
                let old = session
                    .dataset()
                    .variable("old")
                    .expect("old")
                    .data()
                    .clone();
                let found: Vec<_> = rows.rows().iter().map(|&row| old.get_num(row)).collect();
                let expected: Vec<_> = (11..=50)
                    .map(|row| Some(StataNum::Finite(f64::from(row))))
                    .collect();
                assert_eq!(found, expected, "after {step}");
                // From there on it is found, too.
                let moved = tracker.moved_to(rows.clone());
                assert!(moved.last().is(&rows));
                assert!(moved.now(&session).expect("the sample").is(&rows));
            }
        }
        session.run_script("drop if old == 30").expect("one less");
        let lost = tracker.now(&session).expect_err("one is gone");
        assert_eq!(lost.rc(), 198);
        session.run_script("drop at").expect("no variable");
        assert_eq!(tracker.now(&session).expect_err("no variable").rc(), 198);
    }

    #[test]
    fn numbers_are_those_of_the_row_evaluator() {
        let session = session(
            "set obs 300\nset seed 5\ngenerate double x = rnormal()\ngenerate byte k = mod(_n, 4)\n\
             generate str1 s = char(97 + mod(_n, 3))\ngenerate double gap = x if k\n\
             generate double big = 8e307\n",
        );
        let texts = [
            "x",
            "x * 3 - k",
            "k",
            "exp(x) / (1 + k)",
            "s == \"a\"",
            "big * 1.1",
            "gap",
            "x[_n - 1]",
            "x + (k == 2)",
            "cond(k > 1, x, .)",
        ];
        let conditions = [
            None,
            Some("k"),
            Some("k == 1 & x > 0"),
            Some("gap < 1"),
            Some("gap"),
        ];
        for rows in samples(300) {
            for text in texts {
                for condition in conditions {
                    let value = |text: &str, row| {
                        let expr = parse_expr(text).expect("an expression");
                        match eval_expr(&expr, &session, Some(row)).and_then(|v| v.as_num()) {
                            Ok(StataNum::Finite(value)) => Some(value),
                            _ => None,
                        }
                    };
                    let (mut expected, mut whole) = (Vec::new(), true);
                    for (at, &row) in rows.rows.iter().enumerate() {
                        let holds = |text| value(text, row).is_some_and(|on| on != 0.0);
                        if condition.is_none_or(holds) {
                            let Some(value) = value(text, row) else {
                                whole = false;
                                break;
                            };
                            expected.push((at, value.to_bits()));
                        }
                    }
                    let numbers = Numbers::parse(&session, text).expect("numbers");
                    let on = condition.map(|text| Numbers::parse(&session, text).expect("numbers"));
                    let mut found = Vec::new();
                    let all =
                        for_each_value(&session, &rows, &numbers, on.as_ref(), |at, value| {
                            found.push((at, value.to_bits()));
                        });
                    assert_eq!((all, found), (whole, expected), "{text} if {condition:?}");
                }
            }
        }
    }
}
