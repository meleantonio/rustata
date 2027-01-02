//! The parts of a session that repetitions of a program on several threads may not use, or not
//! change: see [`super::watch`].
//!
//! These types note by themselves when somebody does. So whoever reads or changes such a part, now
//! or in a function that is yet to be written, need not think of it.
//!
//! [`super::kept_fits`] asks more: which parts a fit has looked at. A [`Noted`] part is of interest
//! to it alone.

use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};

/// A part that only the session itself has. A copy for repetitions goes without it, so none of them
/// may even look.
#[derive(Debug)]
pub struct Kept<T> {
    value: T,
    touched: Cell<bool>,
}

/// A part that repetitions may read, but not change.
#[derive(Debug, Clone)]
pub struct Fixed<T> {
    value: T,
    touched: Cell<bool>,
    read: Cell<bool>,
}

/// A part that repetitions may read and change. Whether they did is found out in other ways, but
/// that a fit has looked at it stands here.
#[derive(Debug)]
pub struct Noted<T> {
    value: T,
    used: Cell<bool>,
}

impl<T> Deref for Kept<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.touched.set(true);
        &self.value
    }
}

impl<T> DerefMut for Kept<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.touched.set(true);
        &mut self.value
    }
}

// Whoever has a clone can look at it without a note here.
impl<T: Clone> Clone for Kept<T> {
    fn clone(&self) -> Self {
        (**self).clone().into()
    }
}

impl<T> Deref for Fixed<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.read.set(true);
        &self.value
    }
}

impl<T> Deref for Noted<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.used.set(true);
        &self.value
    }
}

impl<T> DerefMut for Noted<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.used.set(true);
        &mut self.value
    }
}

// Whoever has a clone can look at it without a note here.
impl<T: Clone> Clone for Noted<T> {
    fn clone(&self) -> Self {
        (**self).clone().into()
    }
}

impl<T> DerefMut for Fixed<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.touched.set(true);
        &mut self.value
    }
}

// A new part takes the place of an old one, which changes the session.
impl<T> From<T> for Kept<T> {
    fn from(value: T) -> Self {
        let touched = Cell::new(true);
        Self { value, touched }
    }
}

impl<T> From<T> for Fixed<T> {
    fn from(value: T) -> Self {
        let (touched, read) = (Cell::new(true), Cell::new(true));
        Self {
            value,
            touched,
            read,
        }
    }
}

impl<T> From<T> for Noted<T> {
    fn from(value: T) -> Self {
        let used = Cell::new(true);
        Self { value, used }
    }
}

impl<T: Default> Default for Kept<T> {
    fn default() -> Self {
        T::default().into()
    }
}

impl<T: Default> Default for Fixed<T> {
    fn default() -> Self {
        T::default().into()
    }
}

impl<T: Default> Default for Noted<T> {
    fn default() -> Self {
        T::default().into()
    }
}

/// A table with a number for its contents. No other contents have that number in this process, be it
/// in another session: whoever finds the number of an earlier look would find the same again.
#[derive(Debug, Clone)]
pub struct Numbered<T> {
    value: T,
    number: u64,
}

impl<T> Numbered<T> {
    fn next_number() -> u64 {
        static LAST: AtomicU64 = AtomicU64::new(0);
        LAST.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(super) const fn number(&self) -> u64 {
        self.number
    }
}

impl<T: Default> Default for Numbered<T> {
    fn default() -> Self {
        Self {
            value: T::default(),
            number: Self::next_number(),
        }
    }
}

impl<T> Deref for Numbered<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for Numbered<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.number = Self::next_number();
        &mut self.value
    }
}

/// What [`super::watch`] asks both types.
pub(super) trait Held {
    fn touched(&self) -> &Cell<bool>;

    /// Whether anybody has used the part in a way that repetitions may not.
    fn was_touched(&self) -> bool {
        self.touched().get()
    }

    fn note(&self, touched: bool) {
        self.touched().set(touched);
    }

    /// Forgets all that was noted.
    fn forget(&self) {
        self.note(false);
    }

    /// Whether anybody has as much as looked at the part.
    fn was_used(&self) -> bool {
        self.was_touched()
    }
}

impl<T> Held for Kept<T> {
    fn touched(&self) -> &Cell<bool> {
        &self.touched
    }
}

impl<T> Held for Fixed<T> {
    fn touched(&self) -> &Cell<bool> {
        &self.touched
    }

    fn forget(&self) {
        self.touched.set(false);
        self.read.set(false);
    }

    fn was_used(&self) -> bool {
        self.touched.get() || self.read.get()
    }
}

impl<T> Held for Noted<T> {
    fn touched(&self) -> &Cell<bool> {
        &self.used
    }
}

impl<T> Noted<T> {
    /// The part, for a look that no result depends on.
    pub(super) const fn unnoted(&self) -> &T {
        &self.value
    }
}

impl<T> Fixed<T> {
    /// See [`Noted::unnoted`].
    pub(super) const fn unnoted(&self) -> &T {
        &self.value
    }
}

impl<T> Kept<T> {
    /// The part, for [`super::watch`].
    pub(super) const fn unnoted_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

#[cfg(test)]
mod tests {
    use super::{Fixed, Held, Kept, Noted, Numbered};

    #[test]
    fn every_change_of_a_table_gives_it_a_new_number() {
        type Table = Fixed<Numbered<Vec<i32>>>;
        let mut table = Table::default();
        let mut seen = vec![table.number(), Numbered::<Vec<i32>>::default().number()];
        let changes: [fn(&mut Table); 5] = [
            |table| table.push(2),
            |table| table.clear(),
            |table| ***table = vec![3],
            |table| **table = Numbered::default(),
            |table| *table = Fixed::default(),
        ];
        for change in changes {
            change(&mut table);
            assert!(!seen.contains(&table.number()));
            seen.push(table.number());
            assert_eq!(table.first(), table.clone().first());
            assert_eq!(table.clone().number(), table.number());
        }
    }

    #[test]
    fn whoever_uses_a_part_is_noted() {
        let mut kept = Kept::from(vec![1]);
        let mut fixed = Fixed::from(vec![1]);
        let uses: [fn(&mut Kept<Vec<i32>>); 6] = [
            |part| _ = part.len(),
            |part| _ = part.clone(),
            |part| part.push(2),
            |part| **part = Vec::new(),
            |part| *part = Kept::default(),
            |part| _ = std::mem::take(part),
        ];
        for (i, uses) in uses.iter().enumerate() {
            kept.note(false);
            uses(&mut kept);
            assert!(kept.was_touched(), "{i}");
        }
        let changes: [fn(&mut Fixed<Vec<i32>>); 4] = [
            |part| part.push(2),
            |part| **part = Vec::new(),
            |part| *part = Fixed::default(),
            |part| _ = std::mem::take(part),
        ];
        for (i, changes) in changes.iter().enumerate() {
            fixed.note(false);
            assert!(fixed.is_empty() || !fixed.clone().is_empty());
            assert!(!fixed.was_touched());
            changes(&mut fixed);
            assert!(fixed.was_touched(), "{i}");
        }
    }
    #[test]
    fn whoever_looks_at_a_part_is_noted() {
        let mut fixed = Fixed::from(vec![1]);
        let looks: [fn(&mut Fixed<Vec<i32>>); 4] = [
            |part| _ = part.len(),
            |part| _ = part.iter().next(),
            |part| part.push(2),
            |part| *part = Fixed::default(),
        ];
        for (i, looks) in looks.iter().enumerate() {
            fixed.forget();
            assert!(!fixed.was_used());
            looks(&mut fixed);
            assert!(fixed.was_used(), "{i}");
        }
        let mut noted = Noted::from(vec![1]);
        let looks: [fn(&mut Noted<Vec<i32>>); 5] = [
            |part| _ = part.len(),
            |part| _ = part.clone(),
            |part| part.push(2),
            |part| *part = Noted::default(),
            |part| _ = std::mem::take(part),
        ];
        for (i, looks) in looks.iter().enumerate() {
            noted.forget();
            assert!(noted.unnoted().len() < 3 && !noted.was_used());
            looks(&mut noted);
            assert!(noted.was_used(), "{i}");
        }
    }
}
