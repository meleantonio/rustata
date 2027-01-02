//! Finds the rows in which a column has a given value, without a look at every row.
//!
//! Loops over groups ask one column again and again (`summarize y if id == 7`). In data sorted by
//! the column, equal cells are neighbours and are found by halving. For other data, the fourth
//! question about unchanged cells puts the rows in groups of equal cells, which answers all
//! further questions.

use std::collections::HashMap;
use std::sync::Arc;

use super::derived::Derived;
use super::{ColumnData, FxBuildHasher, PackedCol, PackedNum, StataDataset, StataNum};

/// Data with fewer rows are always read through.
const MIN_ROWS: usize = 64;
/// The number of questions about unchanged cells after which a column is prepared.
const QUESTIONS_BEFORE_INDEX: u32 = 4;
/// The number of columns that are prepared at one time.
const MAX_COLUMNS: usize = 4;

/// The rows with one value, in ascending order.
#[derive(Debug, Clone)]
pub(crate) enum EqualRows {
    /// These neighbours: from the first number up to, not including, the second.
    Range(usize, usize),
    List(RowList),
}

/// A part of a list of rows, shared with the index it comes from.
#[derive(Debug, Clone)]
pub(crate) struct RowList {
    rows: Arc<Vec<usize>>,
    start: usize,
    end: usize,
}

impl RowList {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.rows[self.start..self.end]
    }
}

/// A column that is ready for questions.
pub(crate) struct ColumnSearch<'a> {
    data: &'a ColumnData,
    /// `None`: the cells never decrease from one row to the next.
    index: Option<Arc<ColumnIndex>>,
}

impl ColumnSearch<'_> {
    /// The rows of a numeric column equal to `value`.
    pub(crate) fn number(&self, value: StataNum) -> EqualRows {
        fn in_order<P: PackedNum>(cells: &PackedCol<P>, value: StataNum) -> EqualRows {
            let cells = cells.as_slice();
            let start = cells.partition_point(|cell| cell.to_stata_num().cmp_stata(value).is_lt());
            let same = |cell: &P| cell.to_stata_num().cmp_stata(value).is_eq();
            EqualRows::Range(start, start + cells[start..].partition_point(same))
        }
        /// The key of `value`, unless no cell of this type can hold it.
        fn key<P: PackedNum>(_: &PackedCol<P>, value: StataNum) -> Option<u64> {
            let cell = P::from_stata_num(value);
            let held = cell.to_stata_num().cmp_stata(value).is_eq();
            held.then(|| cell.sort_key())
        }
        let Some(index) = &self.index else {
            return match self.data {
                ColumnData::Byte(cells) => in_order(cells, value),
                ColumnData::Int(cells) => in_order(cells, value),
                ColumnData::Long(cells) => in_order(cells, value),
                ColumnData::Float(cells) => in_order(cells, value),
                ColumnData::Double(cells) => in_order(cells, value),
                ColumnData::Str(_) | ColumnData::StrL(_) => EqualRows::Range(0, 0),
            };
        };
        let key = match self.data {
            ColumnData::Byte(cells) => key(cells, value),
            ColumnData::Int(cells) => key(cells, value),
            ColumnData::Long(cells) => key(cells, value),
            ColumnData::Float(cells) => key(cells, value),
            ColumnData::Double(cells) => key(cells, value),
            ColumnData::Str(_) | ColumnData::StrL(_) => None,
        };
        index.group(key.and_then(|key| {
            match &index.groups {
                // A far number does not fit in 32 bits, and its lower half can be the place of another.
                Groups::Near { low } => key
                    .checked_sub(*low)
                    .and_then(|far| usize::try_from(far).ok()),
                Groups::Numbers(numbers) => numbers.get(&key).map(|&number| number as usize),
                Groups::Texts(_) => None,
            }
        }))
    }

    /// The rows of a text column equal to `value`.
    pub(crate) fn text(&self, value: &[u8]) -> EqualRows {
        if let Some(index) = &self.index {
            return index.group(match &index.groups {
                Groups::Texts(numbers) => numbers.get(value).map(|&number| number as usize),
                Groups::Near { .. } | Groups::Numbers(_) => None,
            });
        }
        let cell = |row: usize| match self.data {
            ColumnData::Str(cells) => cells.bytes_at(row),
            ColumnData::StrL(cells) => cells[row].as_bytes(),
            _ => &[],
        };
        if !self.data.storage_type().is_string() {
            return EqualRows::Range(0, 0);
        }
        let first = |after: bool| {
            let (mut low, mut high) = (0, self.data.len());
            while low < high {
                let middle = low.midpoint(high);
                if cell(middle) < value || after && cell(middle) == value {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low
        };
        EqualRows::Range(first(false), first(true))
    }
}

/// The number of each group of equal cells.
enum Groups {
    /// Whole numbers that lie close together: the distance to the lowest key.
    Near {
        low: u64,
    },
    Numbers(HashMap<u64, u32, FxBuildHasher>),
    Texts(HashMap<Box<[u8]>, u32, FxBuildHasher>),
}

/// The rows of a column in groups of equal cells.
struct ColumnIndex {
    groups: Groups,
    /// Where each group begins in `rows`, and the end of the last one.
    starts: Vec<u32>,
    rows: Arc<Vec<usize>>,
}

impl ColumnIndex {
    fn group(&self, number: Option<usize>) -> EqualRows {
        match number.filter(|&number| number + 1 < self.starts.len()) {
            Some(number) => EqualRows::List(RowList {
                rows: Arc::clone(&self.rows),
                start: self.starts[number] as usize,
                end: self.starts[number + 1] as usize,
            }),
            None => EqualRows::Range(0, 0),
        }
    }

    /// Puts the rows in groups, by the number of the group of each row.
    fn new(
        groups: Groups,
        count: usize,
        number_of_row: impl Iterator<Item = usize> + Clone,
    ) -> Self {
        // While the rows are put in place, `starts[g + 1]` is where the next row of `g` goes.
        let mut starts = vec![0u32; count + 2];
        let mut len = 0;
        for number in number_of_row.clone() {
            starts[number + 2] += 1;
            len += 1;
        }
        for group in 2..starts.len() {
            starts[group] += starts[group - 1];
        }
        let mut rows = vec![0usize; len];
        for (row, number) in number_of_row.enumerate() {
            let next = &mut starts[number + 1];
            rows[*next as usize] = row;
            *next += 1;
        }
        starts.pop();
        Self {
            groups,
            starts,
            rows: Arc::new(rows),
        }
    }

    fn of_numbers<P: PackedNum>(cells: &[P]) -> Self {
        let keys = || cells.iter().map(|cell| cell.sort_key());
        let low = keys().min().unwrap_or(0);
        let span = keys().max().unwrap_or(0) - low;
        if span < cells.len().max(256) as u64 {
            let place = |cell: &P| (cell.sort_key() - low) as usize;
            let groups = Groups::Near { low };
            return Self::new(groups, span as usize + 1, cells.iter().map(place));
        }
        let mut numbers: HashMap<u64, u32, FxBuildHasher> = HashMap::default();
        let of_row: Vec<u32> = keys()
            .map(|key| {
                let next = numbers.len() as u32;
                *numbers.entry(key).or_insert(next)
            })
            .collect();
        let count = numbers.len();
        let of_row = of_row.iter().map(|&number| number as usize);
        Self::new(Groups::Numbers(numbers), count, of_row)
    }

    fn of_texts<'a>(cells: impl Iterator<Item = &'a [u8]>) -> Self {
        let mut numbers: HashMap<Box<[u8]>, u32, FxBuildHasher> = HashMap::default();
        let of_row: Vec<u32> = cells
            .map(|text| {
                if let Some(&number) = numbers.get(text) {
                    return number;
                }
                let next = numbers.len() as u32;
                numbers.insert(text.into(), next);
                next
            })
            .collect();
        let count = numbers.len();
        let of_row = of_row.iter().map(|&number| number as usize);
        Self::new(Groups::Texts(numbers), count, of_row)
    }

    /// `None` for a column in ascending order, which needs no index.
    fn of_column(data: &ColumnData) -> Option<Self> {
        fn numbers<P: PackedNum>(cells: &PackedCol<P>) -> Option<ColumnIndex> {
            let cells = cells.as_slice();
            let in_order = cells.is_sorted_by(|a, b| a.cmp_stata(*b).is_le());
            (!in_order).then(|| ColumnIndex::of_numbers(cells))
        }
        match data {
            ColumnData::Byte(cells) => numbers(cells),
            ColumnData::Int(cells) => numbers(cells),
            ColumnData::Long(cells) => numbers(cells),
            ColumnData::Float(cells) => numbers(cells),
            ColumnData::Double(cells) => numbers(cells),
            ColumnData::Str(cells) => {
                (!cells.iter().is_sorted()).then(|| Self::of_texts(cells.iter()))
            }
            ColumnData::StrL(cells) => {
                let texts = || cells.iter().map(|cell| cell.as_bytes());
                (!texts().is_sorted()).then(|| Self::of_texts(texts()))
            }
        }
    }
}

/// The prepared columns, by the token of their exact cells ([`super::StataVariable::cells_epoch`]).
#[derive(Default)]
pub(super) struct Prepared {
    /// For each column that is not prepared: its cells and the number of questions about them.
    questions: HashMap<usize, (u64, u32)>,
    columns: Vec<(u64, Option<Arc<ColumnIndex>>)>,
}

/// The prepared columns of a dataset.
pub(super) type PreparedColumns = Derived<Prepared>;

impl StataDataset {
    /// Takes over what `other` has prepared, and which questions it was asked, about cells that are
    /// also in these data. Between `preserve` and `restore` the data are a copy.
    pub(crate) fn share_searches_of(&self, other: &Self) {
        let theirs = other.prepared_columns.0.borrow();
        let mut ours = self.prepared_columns.0.borrow_mut();
        for (cells, index) in &theirs.columns {
            if ours.columns.len() < MAX_COLUMNS
                && !ours.columns.iter().any(|(of, _)| of == cells)
                && self.tokens_unnoted().any(|token| token == *cells)
            {
                ours.columns.push((*cells, index.clone()));
            }
        }
        for (&column, &asked) in &theirs.questions {
            if self.tokens_unnoted().nth(column) == Some(asked.0) {
                ours.questions.insert(column, asked);
            }
        }
    }

    /// Variable number `column`, ready to be asked for the rows with a value. `None` for few rows,
    /// and for the first questions about a column that is not in order: preparing it takes as long
    /// as a few looks at every row.
    pub(crate) fn search_column(&self, column: usize) -> Option<ColumnSearch<'_>> {
        if self.n_obs < MIN_ROWS || self.n_obs > u32::MAX as usize {
            return None;
        }
        let variable = self.variables.get(column)?;
        let data = variable.data();
        if self.is_verified_sorted_by_indices(&[column]) {
            return Some(ColumnSearch { data, index: None });
        }
        let cells = variable.cells_epoch();
        let mut prepared = self.prepared_columns.0.borrow_mut();
        if let Some((_, index)) = prepared.columns.iter().find(|(of, _)| *of == cells) {
            let index = index.clone();
            return Some(ColumnSearch { data, index });
        }
        let count = self.variables.len();
        if prepared.questions.len() > count {
            prepared.questions.retain(|&column, _| column < count);
        }
        let asked = prepared.questions.entry(column).or_insert((cells, 0));
        if asked.0 != cells {
            *asked = (cells, 0);
        }
        asked.1 += 1;
        if asked.1 < QUESTIONS_BEFORE_INDEX {
            return None;
        }
        prepared.questions.remove(&column);
        // Nobody asks for cells again that are gone. What the others hold is not read here.
        let current = |of: u64| self.tokens_unnoted().any(|token| token == of);
        prepared.columns.retain(|(of, _)| current(*of));
        if prepared.columns.len() >= MAX_COLUMNS {
            prepared.columns.remove(0);
        }
        let index = ColumnIndex::of_column(data).map(Arc::new);
        prepared.columns.push((cells, index.clone()));
        Some(ColumnSearch { data, index })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{StataStorageType, StataValue, StataVariable};
    use crate::session::StataMissing;

    fn rows(found: &EqualRows) -> Vec<usize> {
        match found {
            EqualRows::Range(start, end) => (*start..*end).collect(),
            EqualRows::List(list) => list.as_slice().to_vec(),
        }
    }

    fn dataset(storage: StataStorageType, values: &[StataValue]) -> StataDataset {
        let mut data = ColumnData::empty_of_type(storage, values.len());
        for (row, value) in values.iter().enumerate() {
            data.set_value(row, value.clone()).unwrap();
        }
        let mut dataset = StataDataset::with_obs(values.len());
        dataset.add_variable(StataVariable::new("x", data)).unwrap();
        dataset
    }

    /// The answer after as many questions as it takes.
    fn ask(dataset: &StataDataset, value: &StataValue) -> Vec<usize> {
        let search = (0..QUESTIONS_BEFORE_INDEX).find_map(|_| dataset.search_column(0));
        let search = search.expect("the last question prepares the column");
        rows(&match value {
            StataValue::Numeric(number) => search.number(*number),
            text => search.text(text.as_bytes_if_string().unwrap()),
        })
    }

    fn check(name: &str, dataset: &StataDataset, values: &[StataValue]) {
        for value in values {
            let cells = dataset.variables()[0].data();
            let same = |row: &usize| {
                let cell = cells.get(*row).unwrap();
                cell.cmp_stata(value).unwrap().is_eq()
            };
            let expected: Vec<usize> = (0..cells.len()).filter(same).collect();
            assert_eq!(ask(dataset, value), expected, "{name}: {value:?}");
        }
    }

    fn numbers(values: &[f64]) -> Vec<StataValue> {
        let number = |v: &f64| StataValue::Numeric(StataNum::from_f64(*v));
        values.iter().map(number).collect()
    }

    #[test]
    fn numbers_of_every_type_are_found() {
        let missing = |tag| StataValue::Numeric(StataNum::Missing(tag));
        let mut asked = numbers(&[
            0.0,
            -0.0,
            1.0,
            2.0,
            2.5,
            3.0,
            99.0,
            100.0,
            101.0,
            127.0,
            -100.0,
            -128.0,
            0.1,
            300.0,
            40_000.0,
            1e9,
            1e10,
            1e300,
            f64::from(0.1f32),
        ]);
        asked.extend([StataMissing::Dot, StataMissing::A, StataMissing::Z].map(missing));
        let near: Vec<f64> = (0..200).map(|i| f64::from(i * 7 % 13) - 4.0).collect();
        let far: Vec<f64> = (0..200)
            .map(|i| match i % 9 {
                0 => 0.1,
                1 => -0.0,
                2 => 1e9,
                3 => -128.0,
                4 => 40_000.0,
                k => f64::from(k * 50),
            })
            .collect();
        for storage in [
            StataStorageType::Byte,
            StataStorageType::Int,
            StataStorageType::Long,
            StataStorageType::Float,
            StataStorageType::Double,
        ] {
            for (name, values) in [("near", &near), ("far", &far)] {
                let mut cells = numbers(values);
                cells[5] = missing(StataMissing::Dot);
                cells[60] = missing(StataMissing::A);
                cells[61] = missing(StataMissing::A);
                let name = format!("{storage:?} {name}");
                check(&name, &dataset(storage, &cells), &asked);
                cells.sort_by(|a, b| a.cmp_stata(b).unwrap());
                check(
                    &format!("{name} in order"),
                    &dataset(storage, &cells),
                    &asked,
                );
            }
        }
    }

    #[test]
    fn texts_are_found() {
        let text = |s: &str| StataValue::Str(s.to_string());
        let asked = ["", "a", "ab", "b", "aé", "zz", "a longer text"].map(text);
        let mut cells: Vec<StataValue> = (0..150).map(|i| asked[i * 5 % 11 % 6].clone()).collect();
        for storage in [StataStorageType::Str(20), StataStorageType::StrL] {
            check("texts", &dataset(storage, &cells), &asked);
        }
        cells.sort_by(|a, b| a.cmp_stata(b).unwrap());
        for storage in [StataStorageType::Str(20), StataStorageType::StrL] {
            check("texts in order", &dataset(storage, &cells), &asked);
        }
    }

    #[test]
    fn the_answers_follow_the_data() {
        let one = StataValue::Numeric(StataNum::Finite(1.0));
        let values: Vec<f64> = (0..100).map(|i| f64::from(i % 3)).collect();
        let mut data = dataset(StataStorageType::Double, &numbers(&values));
        for _ in 1..QUESTIONS_BEFORE_INDEX {
            assert!(data.search_column(0).is_none());
        }
        assert_eq!(ask(&data, &one).len(), 33);
        // Other variables do not matter: not a new one, not a change, not their place.
        let other = StataVariable::new("y", ColumnData::empty_of_type(StataStorageType::Byte, 100));
        data.add_variable(other).unwrap();
        assert!(data.search_column(0).is_some());
        data.set_cell("y", 1, one.clone()).unwrap();
        assert!(data.search_column(0).is_some());
        data.reorder_variables(&["y".to_string(), "x".to_string()])
            .unwrap();
        assert!(data.search_column(1).is_some());
        assert!(data.search_column(0).is_none());
        data.reorder_variables(&["x".to_string(), "y".to_string()])
            .unwrap();
        // The cells and the rows do.
        data.set_cell("x", 0, one.clone()).unwrap();
        assert!(data.search_column(0).is_none());
        assert_eq!(ask(&data, &one).len(), 34);
        let keep: Vec<bool> = (0..100).map(|row| row >= 10).collect();
        data.retain_rows(&keep).unwrap();
        assert!(data.search_column(0).is_none());
        check("rows gone", &data, &numbers(&[0.0, 1.0, 2.0]));
        // A sort makes the order known, and it stays known when rows go.
        let order = data.sort_order_for_keys(&[0], 0, 90).unwrap();
        data.permute_rows(&order).unwrap();
        data.record_verified_sort(&[0]);
        assert!(data.search_column(0).is_some());
        check("sorted", &data, &numbers(&[0.0, 1.0, 2.0, 3.0]));
        data.retain_rows(&(0..90).map(|row| row % 2 == 0).collect::<Vec<_>>())
            .unwrap();
        assert!(data.search_column(0).is_none(), "too few rows");
    }

    #[test]
    fn copies_share_what_is_known_about_their_common_cells() {
        let one = StataValue::Numeric(StataNum::Finite(1.0));
        let values: Vec<f64> = (0..100).map(|i| f64::from(i % 3)).collect();
        let mut data = dataset(StataStorageType::Double, &numbers(&values));
        assert!(data.search_column(0).is_none());
        // The copy goes on with the count of the questions.
        let copy = data.clone();
        copy.share_searches_of(&data);
        for _ in 2..QUESTIONS_BEFORE_INDEX {
            assert!(copy.search_column(0).is_none());
        }
        assert!(copy.search_column(0).is_some());
        let other = data.clone();
        other.share_searches_of(&copy);
        assert_eq!(ask(&other, &one).len(), 33);
        assert!(other.search_column(0).is_some());
        // Nothing is known about other cells.
        data.set_cell("x", 0, one.clone()).unwrap();
        data.share_searches_of(&copy);
        assert!(data.search_column(0).is_none());
        assert_eq!(ask(&data, &one).len(), 34);
        let mut fewer = copy.clone();
        fewer.retain_few_rows(&(0..80).collect::<Vec<_>>()).unwrap();
        fewer.share_searches_of(&copy);
        assert!(fewer.search_column(0).is_none());
        assert_eq!(ask(&fewer, &one).len(), 27);
    }

    #[test]
    fn a_short_list_of_rows_is_kept_like_a_mask() {
        let mut data = dataset(StataStorageType::Int, &numbers(&[7.0; 200]));
        let mut texts = ColumnData::empty_of_type(StataStorageType::Str(4), 200);
        for row in 0..200 {
            texts
                .set_value(row, StataValue::Str(format!("r{row}")))
                .unwrap();
        }
        data.add_variable(StataVariable::new("text", texts))
            .unwrap();
        let every_third: Vec<bool> = (0..200).map(|row| row % 3 == 0).collect();
        data.set_active_sample(Some(every_third.clone())).unwrap();
        data.set_stored_sample("m", every_third).unwrap();
        for rows in [&[0][..], &[199], &[3, 4, 90], &[0, 1, 2, 197, 198, 199]] {
            let (mut listed, mut masked) = (data.clone(), data.clone());
            listed.retain_few_rows(rows).unwrap();
            let mask: Vec<bool> = (0..200).map(|row| rows.contains(&row)).collect();
            masked.retain_rows(&mask).unwrap();
            assert_eq!(listed, masked, "{rows:?}");
            assert_eq!(listed.n_obs(), rows.len());
            assert_eq!(listed.active_sample(), masked.active_sample());
            assert_eq!(listed.stored_sample("m"), masked.stored_sample("m"));
            // Now the columns belong to these data alone.
            if rows.len() > 1 {
                listed.retain_few_rows(&[1]).unwrap();
                let mask: Vec<bool> = (0..rows.len()).map(|row| row == 1).collect();
                masked.retain_rows(&mask).unwrap();
                assert_eq!(listed, masked, "the second of {rows:?}");
            }
        }
    }

    #[test]
    fn only_a_few_columns_stay_prepared() {
        let mut data = StataDataset::with_obs(80);
        for column in 0..10 {
            let values = numbers(&(0..80).map(|i| f64::from(i * 3 % 7)).collect::<Vec<_>>());
            let mut cells = ColumnData::empty_of_type(StataStorageType::Int, 80);
            for (row, value) in values.into_iter().enumerate() {
                cells.set_value(row, value).unwrap();
            }
            data.add_variable(StataVariable::new(format!("x{column}"), cells))
                .unwrap();
        }
        for column in 0..10 {
            while data.search_column(column).is_none() {}
        }
        let prepared = data.prepared_columns.0.borrow();
        assert_eq!(
            (prepared.columns.len(), prepared.questions.len()),
            (MAX_COLUMNS, 0)
        );
    }

    #[test]
    fn cells_that_change_all_the_time_are_never_prepared() {
        let mut data = dataset(StataStorageType::Double, &numbers(&[0.0; 64]));
        for i in 0..500 {
            let value = StataValue::Numeric(StataNum::Finite(f64::from(i % 2)));
            data.set_cell_by_index(0, 0, value).unwrap();
            assert!(data.search_column(0).is_none());
        }
        let prepared = data.prepared_columns.0.borrow();
        assert_eq!((prepared.columns.len(), prepared.questions.len()), (0, 1));
    }
}
