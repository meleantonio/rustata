//! The sorts inside Stata's commands.
//!
//! Many commands of Stata sort the data, go through them group by group and put them back. Each
//! of these sorts takes numbers from the stream behind `sort`, and with that decides how a later
//! `sort` orders equal rows. The commands here find their groups without sorting; they say with
//! these functions what Stata sorts, and only the stream moves.
//!
//! Black-box Stata 19.5: `c(sortseed)` before and after each command on some hundred small data
//! sets shows how many numbers it took. A sort of rows that are in order takes none, any other
//! sort two for each row.

use std::cell::RefCell;
use std::cmp::Ordering;

use super::StataSession;
use crate::commands::{RowSelection, SelectedRows};
use crate::dataset::{ColumnData, StataDataset, StataNum, StataVariable};

/// A question whose answer needs a look at every row of some columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Question {
    /// Whether the rows are in ascending order by the columns.
    Rise,
    /// Whether they are in order by the columns behind this many once they are sorted by those.
    RiseAfter(usize),
    /// Whether the first column has as many rows for each of its values, and the second none
    /// without a value.
    Balanced,
    /// The row that is last in the order of the columns.
    Last,
    /// How many different values the columns have.
    Levels,
    /// Which of the columns the first collinearity check of `xtreg, re` keeps: one bit for each.
    Independent,
}

struct Answer {
    question: Question,
    /// The tokens of the exact cells of the columns, see [`StataVariable::cells_epoch`].
    cells: Vec<u64>,
    answer: usize,
}

/// Fewer rows are looked at again.
const MANY_ROWS: usize = 1024;
const MOST_ANSWERS: usize = 32;

thread_local! {
    /// The last answers, the one that was asked for last in front. Commands in a loop over groups
    /// ask the same about the same data each time. An answer is found by the tokens of the cells
    /// alone: every change of a cell and every move of a row renews them, no other data have them,
    /// and a copy that shares them has the same cells.
    static ANSWERS: RefCell<Vec<Answer>> = const { RefCell::new(Vec::new()) };
}

/// The answer to `question` about variables of `data`, from `find` only if it is not known yet.
pub(crate) fn remembered(
    data: &StataDataset,
    question: Question,
    columns: &[usize],
    find: impl FnOnce() -> usize,
) -> usize {
    recall(data, question, columns).unwrap_or_else(|| {
        let answer = find();
        remember(data, question, columns, answer);
        answer
    })
}

/// The answer to `question` about variables of `data` if it is known.
pub(crate) fn recall(data: &StataDataset, question: Question, columns: &[usize]) -> Option<usize> {
    if data.n_obs() < MANY_ROWS {
        return None;
    }
    let cells = || columns.iter().map(|&k| data.variables()[k].cells_epoch());
    ANSWERS.with_borrow_mut(|answers| {
        let is_it =
            |known: &Answer| known.question == question && known.cells.iter().copied().eq(cells());
        let place = answers.iter().position(is_it)?;
        answers[..=place].rotate_right(1);
        Some(answers[0].answer)
    })
}

/// Keeps the `answer` to a question that [`recall`] did not know.
pub(crate) fn remember(data: &StataDataset, question: Question, columns: &[usize], answer: usize) {
    if data.n_obs() < MANY_ROWS {
        return;
    }
    let cells = columns.iter().map(|&k| data.variables()[k].cells_epoch());
    let answer = Answer {
        question,
        cells: cells.collect(),
        answer,
    };
    ANSWERS.with_borrow_mut(|answers| {
        answers.truncate(MOST_ANSWERS - 1);
        answers.insert(0, answer);
    });
}

impl StataSession {
    /// A sort of all rows by the variables `keys`.
    pub(crate) fn inner_sort(&self, keys: &[usize]) {
        if !self.rows_rise(keys) {
            self.skip_sort(self.dataset().n_obs());
        }
    }

    /// Whether the rows are in ascending order by the variables `keys`.
    pub(crate) fn rows_rise(&self, keys: &[usize]) -> bool {
        let data = self.dataset();
        let look = || usize::from(data.rows_in_order(keys, self.processors()));
        data.is_verified_sorted_by_indices(keys)
            || remembered(data, Question::Rise, keys, look) != 0
    }

    /// [`Self::inner_sort`] of other data than those in memory.
    pub(crate) fn inner_sort_of(&self, data: &StataDataset, keys: &[usize]) {
        if !data.rows_in_order(keys, self.processors()) {
            self.skip_sort(data.n_obs());
        }
    }

    /// [`Self::inner_sort`] by variables that exist.
    pub(crate) fn inner_sort_by_names(&self, names: &[String]) {
        self.inner_sort(&self.indices_of(names));
    }

    fn indices_of(&self, names: &[String]) -> Vec<usize> {
        let indices = names.iter().map(|name| self.dataset().variable_index(name));
        indices.flatten().collect()
    }

    /// A sort by the variables `names` of data that were sorted by the variables `before`.
    pub(crate) fn inner_sort_after(&self, before: &[String], names: &[String]) {
        if !self.in_order_after(&self.indices_of(before), &self.indices_of(names)) {
            self.skip_sort(self.dataset().n_obs());
        }
    }

    /// Whether the rows are in ascending order by `keys` once they are sorted by `before`.
    pub(crate) fn in_order_after(&self, before: &[usize], keys: &[usize]) -> bool {
        if before.is_empty() || self.rows_rise(before) {
            return self.rows_rise(keys);
        }
        let data = self.dataset();
        let look = || {
            let rows = data.group_all_rows_sorted_with_threads(before, self.processors());
            let columns = keys.iter().map(|&k| data.variables()[k].data());
            let columns: Vec<&ColumnData> = columns.collect();
            let rise = rows.row_order().windows(2).all(|pair| {
                let by_key = columns.iter().map(|key| key.cmp_rows(pair[0], pair[1]));
                by_key.fold(Ordering::Equal, Ordering::then).is_le()
            });
            usize::from(rise)
        };
        let question = Question::RiseAfter(before.len());
        remembered(data, question, &[before, keys].concat(), look) != 0
    }

    /// A sort of all rows by a computed variable, missing in the rows out of the sample.
    pub(crate) fn inner_sort_by_values(&self, value: impl Fn(usize) -> StataNum) {
        let rows = self.dataset().n_obs();
        self.inner_sort_by(rows, |a, b| cmp_numbers(value(a), value(b)));
    }

    /// A sort of all rows by the variables `names`, missing in the rows that are not `kept`. Texts
    /// that are missing come last, too, as in the numbers of `egen group()`.
    pub(crate) fn inner_sort_of_kept(&self, kept: &[bool], names: &[String]) {
        self.inner_sort_of_rows(kept.len(), SelectedRows::Flags(kept, 0), names);
    }

    /// [`Self::inner_sort_of_kept`] by the rows that are kept, in ascending order.
    pub(crate) fn inner_sort_of_rows(
        &self,
        all: usize,
        kept: impl IntoIterator<Item = usize>,
        names: &[String],
    ) {
        let data = self.dataset();
        let keys = self.indices_of(names);
        let columns: Vec<&ColumnData> = keys.iter().map(|&k| data.variables()[k].data()).collect();
        // They have to stand in front of all others.
        let in_order = kept.into_iter().enumerate().all(|(place, row)| {
            let by_key = || columns.iter().map(|column| column.cmp_rows(row - 1, row));
            row == place && (row == 0 || by_key().fold(Ordering::Equal, Ordering::then).is_le())
        });
        if !in_order {
            self.skip_sort(all);
        }
    }

    /// [`Self::inner_value_sort`] of the numbers of a column in some rows, without missing ones.
    pub(crate) fn inner_number_sort(&self, column: &ColumnData, rows: &RowSelection) {
        let values = rows.rows().filter_map(|row| column.get_num(row));
        self.inner_value_sort(values.filter_map(StataNum::finite));
    }

    /// A sort of `rows` rows by something that is no variable: `compare` says how two rows compare.
    pub(crate) fn inner_sort_by(&self, rows: usize, compare: impl Fn(usize, usize) -> Ordering) {
        if !(1..rows).all(|row| compare(row - 1, row).is_le()) {
            self.skip_sort(rows);
        }
    }

    /// A sort of all rows that puts those out of the sample first and the others behind them,
    /// ordered by the variables `keys`.
    pub(crate) fn inner_sort_of_sample(&self, sample: &[bool], keys: &[usize]) {
        let data = self.dataset();
        if sample.iter().all(|&on| on) {
            return self.inner_sort(keys);
        }
        let columns: Vec<&ColumnData> = keys.iter().map(|&k| data.variables()[k].data()).collect();
        self.inner_sort_by(data.n_obs(), |a, b| {
            let by_key = columns.iter().map(|column| column.cmp_rows(a, b));
            by_key.fold(sample[a].cmp(&sample[b]), Ordering::then)
        });
    }

    /// The sort that `summarize, detail`, `encode` and others do for the values of their sample. It
    /// takes half as many numbers, and none for values that never fall or never rise.
    pub(crate) fn inner_value_sort<T: PartialOrd>(&self, values: impl IntoIterator<Item = T>) {
        self.skip_sort(Run::of(values).numbers_of_sort());
    }

    /// `lpoly` sorts the rows by x and then the values of x in the sample.
    pub(crate) fn count_lpoly_sorts(&self, kept: &[bool], x: &str) {
        self.inner_sort_of_kept(kept, &[x.to_string()]);
        if let Some(x) = self.dataset().variable(x) {
            let rows = SelectedRows::Flags(kept, 0);
            let values = rows.filter_map(|row| x.data().get_num(row).and_then(StataNum::finite));
            self.inner_value_sort(values);
        }
    }

    /// Runs `work`, which sorts where Stata does not, without a move of the numbers behind `sort`.
    pub(crate) fn without_sort_numbers<T>(&mut self, work: impl FnOnce(&mut Self) -> T) -> T {
        let stream = self.sort_stream.unnoted().get();
        let result = work(self);
        self.sort_stream.unnoted().set(stream);
        result
    }

    /// Sorts of `data` after each other, each by the variables of one element of `sorts`. What one
    /// of them leaves to chance decides whether the next one has work.
    pub(crate) fn inner_sorts_in_turn(&self, mut data: StataDataset, sorts: &[&[usize]]) {
        let rows = data.n_obs();
        let in_order = |keys: &&&[usize]| data.rows_in_order(keys, self.processors());
        let sorts = &sorts[sorts.iter().take_while(in_order).count()..];
        // A sort by nothing never has work.
        let last = sorts.iter().rposition(|keys| !keys.is_empty());
        let sorts = &sorts[..last.map_or(0, |last| last + 1)];
        let Some((last, others)) = sorts.split_last() else {
            return;
        };
        if sorts
            .windows(2)
            .all(|two| surely_moves(&data, two[0], two[1]))
        {
            return self.skip_sort(sorts.len() * rows);
        }
        for keys in others {
            if let Some(order) = self.sort_order_of(&data, keys, 0, rows, false) {
                data.permute_rows_unchecked_with_threads(&order, self.processors());
            }
        }
        self.inner_sort_of(&data, last);
    }
}

/// The course of a list of values.
pub(crate) struct Run {
    pub(crate) count: usize,
    /// No value is below the one before.
    pub(crate) rises: bool,
    /// No value is above the one before.
    pub(crate) falls: bool,
}

impl Run {
    /// How many numbers [`StataSession::inner_value_sort`] takes for these values.
    pub(crate) fn numbers_of_sort(&self) -> usize {
        if self.rises || self.falls {
            0
        } else {
            self.count / 2
        }
    }

    pub(crate) fn of<T: PartialOrd>(values: impl IntoIterator<Item = T>) -> Self {
        // Missing values are not among them.
        Self::by(values, |a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal))
    }

    /// The course of values that `compare` puts in order.
    pub(crate) fn by<T>(
        values: impl IntoIterator<Item = T>,
        compare: impl Fn(&T, &T) -> Ordering,
    ) -> Self {
        let mut run = Self {
            count: 0,
            rises: true,
            falls: true,
        };
        let mut before = None;
        let mut values = values.into_iter();
        for value in values.by_ref() {
            if let Some(before) = &before {
                let order = compare(before, &value);
                run.rises &= order.is_le();
                run.falls &= order.is_ge();
            }
            before = Some(value);
            run.count += 1;
            if !run.rises && !run.falls {
                break;
            }
        }
        // Whatever comes now, the course does not change any more.
        run.count += values.count();
        run
    }
}

/// Numbers in the order of `sort`.
fn cmp_numbers(a: StataNum, b: StataNum) -> Ordering {
    match (a, b) {
        (StataNum::Finite(a), StataNum::Finite(b)) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
        (StataNum::Finite(_), _) => Ordering::Less,
        (_, StataNum::Finite(_)) => Ordering::Greater,
        (a, b) => a.to_packed_double().cmp_stata(b.to_packed_double()),
    }
}

/// Whether a sort by `next` surely has work after one by `keys` that moved rows: the order of
/// `keys` contradicts it, or so many equal rows differ in `next` that chance does not put them all
/// in order (less than one time in 10^12). Looks at some of the rows only.
fn surely_moves(data: &StataDataset, keys: &[usize], next: &[usize]) -> bool {
    const ENOUGH: usize = 40;
    let compare = |keys: &[usize], a: usize, b: usize| {
        let by_key = keys.iter().map(|&k| data.variables()[k].data());
        by_key.fold(Ordering::Equal, |order, key| {
            order.then_with(|| key.cmp_rows(a, b))
        })
    };
    let mut rows: Vec<usize> = (0..data.n_obs().min(4096)).collect();
    rows.sort_by(|&a, &b| compare(keys, a, b));
    let (mut last, mut ties) = (None, 0);
    for equal in rows.chunk_by(|&a, &b| compare(keys, a, b).is_eq()) {
        let mut largest = equal[0];
        for &row in equal {
            if last.is_some_and(|last| compare(next, last, row).is_gt()) {
                return true;
            }
            if compare(next, largest, row).is_lt() {
                largest = row;
            }
        }
        // Without a contradiction no row of the groups before is above these.
        last = Some(largest);
        let pairs = equal.chunks_exact(2);
        ties += pairs
            .filter(|pair| compare(next, pair[0], pair[1]).is_ne())
            .count();
        if ties >= ENOUGH {
            return true;
        }
    }
    false
}

/// Data of `keys` alone, for sorts by something that is no variable.
pub(crate) fn sort_keys(
    rows: usize,
    keys: impl IntoIterator<Item = StataVariable>,
) -> StataDataset {
    let mut data = StataDataset::with_obs(rows);
    for (k, mut key) in keys.into_iter().enumerate() {
        key.name = format!("key{k}");
        let added = data.add_variable(key);
        debug_assert!(added.is_ok(), "a key has another number of rows");
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{PackedLong, StataValue};

    /// Every way to change the data has to renew the answers.
    #[test]
    fn a_known_order_does_not_outlive_a_change_of_the_data() {
        let mut state = 3_u64;
        let mut below = move |n: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % n
        };
        let long = |cells: Vec<i32>| {
            let cells: Vec<PackedLong> = cells.into_iter().map(PackedLong::finite).collect();
            ColumnData::Long(cells.into())
        };
        let mut session = StataSession::new(".");
        let mut answers = [0; 2];
        for _ in 0..40 {
            let rows = MANY_ROWS + below(50);
            let mut data = StataDataset::with_obs(rows);
            let rising = (0..rows as i32).map(|row| row / 7).collect();
            data.add_variable(StataVariable::new("a", long(rising)))
                .unwrap();
            let other = (0..rows).map(|row| row as i32 % 7).collect();
            data.add_variable(StataVariable::new("b", long(other)))
                .unwrap();
            session.set_dataset(data);
            let kept = session.dataset().clone();
            for _ in 0..60 {
                let rows = session.dataset().n_obs();
                let row = below(rows);
                let data = session.dataset_mut();
                match below(9) {
                    0 | 1 => {
                        let value = StataValue::Numeric(StataNum::Finite(below(150) as f64));
                        data.set_cell(["a", "b"][below(2)], row, value).unwrap();
                    }
                    2 => {
                        let mut order: Vec<usize> = (0..rows).collect();
                        order.swap(row, 0);
                        data.permute_rows(&order).unwrap();
                    }
                    3 => {
                        let order = data.sort_order_for_keys(&[0, 1], 0, rows);
                        if let Some(order) = order {
                            data.permute_rows(&order).unwrap();
                        }
                    }
                    4 if rows > MANY_ROWS => {
                        let keep: Vec<bool> = (0..rows).map(|at| at != row).collect();
                        data.retain_rows(&keep).unwrap();
                    }
                    5 => data.set_obs(rows + 1).unwrap(),
                    6 => {
                        let names = [["a", "b"], ["b", "a"]][below(2)].map(String::from);
                        data.reorder_variables(&names).unwrap();
                    }
                    7 => session.set_dataset(kept.clone()),
                    _ => {}
                }
                let data = session.dataset();
                let column = |k: &usize| data.variables()[*k].data();
                let rises = |keys: &[usize], order: &[usize]| {
                    order.windows(2).all(|two| {
                        let by_key = keys.iter().map(|k| column(k).cmp_rows(two[0], two[1]));
                        by_key.fold(Ordering::Equal, Ordering::then).is_le()
                    })
                };
                let stand: Vec<usize> = (0..data.n_obs()).collect();
                for keys in [&[0][..], &[1], &[0, 1], &[1, 0]] {
                    let expected = rises(keys, &stand);
                    assert_eq!(session.rows_rise(keys), expected);
                    answers[usize::from(expected)] += 1;
                }
                let mut order = stand;
                order.sort_by(|&a, &b| column(&0).cmp_rows(a, b));
                assert_eq!(session.in_order_after(&[0], &[1]), rises(&[1], &order));
                assert_eq!(
                    session.in_order_after(&[0], &[0, 1]),
                    rises(&[0, 1], &order)
                );
            }
        }
        assert!(answers.iter().all(|&count| count > 500), "{answers:?}");
    }
}
