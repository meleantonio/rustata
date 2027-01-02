//! The data of one variable, which may still have to be copied out of another column.

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use super::{ColumnData, StataStorageType};

/// The number of the last command whose reads are of interest. A cell keeps the number that stood here
/// when somebody looked at it last: so a new command need not go through all variables first.
static LAST_NOTES: AtomicU64 = AtomicU64::new(0);

/// From now on [`ColumnCell::was_read_since`] this number tells what is read.
pub(super) fn begin_notes() -> u64 {
    LAST_NOTES.fetch_add(1, Relaxed) + 1
}

/// The shared data of a variable. It reads as an `Arc<ColumnData>`.
pub(super) struct ColumnCell {
    source: Source,
    /// [`LAST_NOTES`] when somebody looked at the cells last, which `kept_fits` has to know. Threads
    /// look before they write, and only the first one writes: a row loop on many threads must not
    /// fight for this.
    read: AtomicU64,
}

#[derive(Clone)]
enum Source {
    Held(Arc<ColumnData>),
    Selected(Arc<RowsOf>),
}

/// `rows` of `column`, copied the first time a cell is read; the clones of a cell share the copy.
pub(super) struct RowsOf {
    column: Arc<ColumnData>,
    rows: Arc<[usize]>,
    copy: OnceLock<Arc<ColumnData>>,
}

impl RowsOf {
    #[cold]
    fn copy(&self) -> &Arc<ColumnData> {
        let copy = || Arc::new(self.column.gather_rows(&self.rows));
        self.copy.get_or_init(copy)
    }
}

impl From<Source> for ColumnCell {
    fn from(source: Source) -> Self {
        Self {
            source,
            read: AtomicU64::new(LAST_NOTES.load(Relaxed)),
        }
    }
}

/// Nobody watches what is read of a clone, so making one counts as a look at all cells.
impl Clone for ColumnCell {
    fn clone(&self) -> Self {
        self.note_read();
        self.source.clone().into()
    }
}

impl ColumnCell {
    /// `rows` of `column` (in the given order, duplicates allowed), all of them within it.
    /// `column` stays in memory until the last cell that needs it is changed or dropped.
    pub(super) fn rows_of(column: &Self, rows: &Arc<[usize]>) -> Self {
        Source::Selected(Arc::new(RowsOf {
            column: Arc::clone(column),
            rows: Arc::clone(rows),
            copy: OnceLock::new(),
        }))
        .into()
    }

    /// Somebody looks at the cells, or at something that tells which they are.
    #[inline]
    pub(super) fn note_read(&self) {
        let now = LAST_NOTES.load(Relaxed);
        if self.read.load(Relaxed) != now {
            self.read.store(now, Relaxed);
        }
    }

    /// Whether somebody has looked at the cells since [`begin_notes`] has given this number, or the
    /// cell is a new one. Other sessions may have begun in between.
    pub(super) fn was_read_since(&self, notes: u64) -> bool {
        self.read.load(Relaxed) >= notes
    }

    /// The data, unless they still have to be copied out of another column.
    pub(super) fn held(&self) -> Option<&Arc<ColumnData>> {
        match &self.source {
            Source::Held(data) => {
                self.note_read();
                Some(data)
            }
            Source::Selected(_) => None,
        }
    }

    /// [`Self::held`], also after the copy, for a look that no result depends on.
    pub(super) fn known_unnoted(&self) -> Option<&Arc<ColumnData>> {
        match &self.source {
            Source::Held(data) => Some(data),
            Source::Selected(source) => source.copy.get(),
        }
    }

    /// The data, if nothing else owns them. `Arc::get_mut` would also refuse data that only a
    /// `Weak` still points to, as it does to the columns of a file that was read or saved. Such a
    /// reference loses the data here, so it never leads to changed cells.
    pub(super) fn sole_owner_mut(&mut self) -> Option<&mut ColumnData> {
        let data: &mut Arc<ColumnData> = self;
        (Arc::strong_count(data) == 1).then(|| Arc::make_mut(data))
    }

    /// The data, if they are held and nothing else refers to them, not even a `Weak`: to change how
    /// much memory they take, but not a cell. Never copies.
    pub(super) fn only_reference_mut(&mut self) -> Option<&mut ColumnData> {
        match &mut self.source {
            Source::Held(data) => Arc::get_mut(data),
            Source::Selected(_) => None,
        }
    }

    pub(super) fn into_arc(self) -> Arc<ColumnData> {
        match self.source {
            Source::Held(data) => data,
            Source::Selected(source) => Arc::clone(source.copy()),
        }
    }

    pub(super) fn storage_type(&self) -> StataStorageType {
        match &self.source {
            Source::Held(data) => data.storage_type(),
            Source::Selected(source) => source.column.storage_type(),
        }
    }

    pub(super) fn len(&self) -> usize {
        match &self.source {
            Source::Held(data) => data.len(),
            Source::Selected(source) => source.rows.len(),
        }
    }

    /// Whether both read the same memory. Nobody can write to it as long as there are two of them.
    pub(super) fn is_the_same_memory(&self, other: &Self) -> bool {
        match (&self.source, &other.source) {
            (Source::Held(a), Source::Held(b)) => Arc::ptr_eq(a, b),
            (Source::Selected(a), Source::Selected(b)) => Arc::ptr_eq(a, b),
            (Source::Held(held), Source::Selected(rows))
            | (Source::Selected(rows), Source::Held(held)) => {
                rows.copy.get().is_some_and(|copy| Arc::ptr_eq(copy, held))
            }
        }
    }

    /// How much memory the cells take, those that are still to be copied included.
    pub(super) fn bytes(&self) -> usize {
        match &self.source {
            Source::Held(data) => data.bytes(),
            Source::Selected(source) => {
                let rows = source.rows.len();
                let whole = source.column.bytes();
                let copy = (whole / source.column.len().max(1)).saturating_mul(rows);
                // Long texts are not alike, so the copy may need as much as the whole column.
                let texts = source.column.storage_type() == StataStorageType::StrL;
                let copy = if texts { copy.max(whole) } else { copy };
                copy.saturating_add(rows.saturating_mul(size_of::<usize>()))
            }
        }
    }

    #[cfg(test)]
    pub(super) fn is_copied(&self) -> bool {
        match &self.source {
            Source::Held(_) => true,
            Source::Selected(source) => source.copy.get().is_some(),
        }
    }
}

impl From<Arc<ColumnData>> for ColumnCell {
    fn from(data: Arc<ColumnData>) -> Self {
        Source::Held(data).into()
    }
}

impl Deref for ColumnCell {
    type Target = Arc<ColumnData>;

    #[inline]
    fn deref(&self) -> &Arc<ColumnData> {
        self.note_read();
        match &self.source {
            Source::Held(data) => data,
            Source::Selected(source) => source.copy(),
        }
    }
}

impl DerefMut for ColumnCell {
    #[inline]
    fn deref_mut(&mut self) -> &mut Arc<ColumnData> {
        self.note_read();
        if let Source::Selected(source) = &self.source {
            // `sole_owner_mut` must see one owner, so the cell lets go of the rows it came from.
            self.source = Source::Held(Arc::clone(source.copy()));
        }
        match &mut self.source {
            Source::Held(data) => data,
            Source::Selected(_) => unreachable!("replaced above"),
        }
    }
}

impl PartialEq for ColumnCell {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl fmt::Debug for ColumnCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{PackedCol, PackedInt, StataNum, StataValue};

    fn ints(values: &[i16]) -> ColumnCell {
        let col: PackedCol<PackedInt> = values.iter().map(|&v| PackedInt::finite(v)).collect();
        Arc::new(ColumnData::Int(col)).into()
    }

    #[test]
    fn rows_are_copied_once_and_only_when_read() {
        let base = ints(&[10, 11, 12, 13]);
        let mut cell = ColumnCell::rows_of(&base, &Arc::from([3, 0, 3]));
        let mut clone = cell.clone();
        assert_eq!(cell.len(), 3);
        assert_eq!(cell.storage_type(), StataStorageType::Int);
        assert!(!cell.is_copied(), "asking for the type copies nothing");

        assert_eq!(cell, ints(&[13, 10, 13]));
        assert!(Arc::ptr_eq(&cell, &clone), "clones share the copy");

        Arc::make_mut(&mut clone)
            .set_value(0, StataValue::Numeric(StataNum::Finite(1.0)))
            .unwrap();
        assert_eq!(clone, ints(&[1, 10, 13]));
        assert_eq!(cell, ints(&[13, 10, 13]));
        assert!(cell.sole_owner_mut().is_some(), "one owner is left");
        assert_eq!(base, ints(&[10, 11, 12, 13]));

        let cell = ColumnCell::rows_of(&base, &Arc::from([1]));
        let data = cell.into_arc();
        assert_eq!(Arc::strong_count(&data), 1);
        assert_eq!(*data, **ints(&[11]));
    }

    #[test]
    fn the_only_reference_neither_copies_rows_nor_loses_a_weak_one() {
        let base = ints(&[10, 11]);
        let mut rows = ColumnCell::rows_of(&base, &Arc::from([1]));
        assert!(rows.only_reference_mut().is_none());
        assert!(!rows.is_copied());

        let mut cell = ints(&[1, 2]);
        assert!(cell.only_reference_mut().is_some());
        let weak = Arc::downgrade(&cell);
        assert!(cell.only_reference_mut().is_none());
        assert!(weak.upgrade().is_some());
    }

    #[test]
    fn a_weak_reference_neither_stops_a_change_in_place_nor_sees_it() {
        let mut cell = ints(&[1, 2]);
        let weak = Arc::downgrade(&cell);
        let cells_of = |cell: &ColumnCell| match &***cell {
            ColumnData::Int(col) => col.as_slice().as_ptr(),
            _ => unreachable!(),
        };
        let before = cells_of(&cell);
        let value = StataValue::Numeric(StataNum::Finite(9.0));
        let data = cell.sole_owner_mut().expect("one owner");
        data.set_value(0, value).unwrap();
        assert_eq!(cells_of(&cell), before, "the cells were not copied");
        assert_eq!(cell, ints(&[9, 2]));
        assert!(weak.upgrade().is_none());

        let shared = cell.clone();
        assert!(cell.sole_owner_mut().is_none());
        assert_eq!(shared, ints(&[9, 2]));
    }
}
