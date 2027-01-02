//! Where the kept fits of a session are, and how much memory they take.
//!
//! What stays is what saves the most time for its memory. A do-file that runs again asks for its fits
//! in the same order as before: if the one that was not used for the longest time had to go, a shelf
//! that is a little too small would always have lost the next one, and nothing would be found at all.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Bound;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use super::{Fit, MOST_OF_ONE_TEXT, Sample};
use crate::dataset::{FxBuildHasher, LabelSizes, Shape};

/// The shelves of all sessions, for [`release_all`].
static SHELVES: Mutex<Vec<Weak<Mutex<Shelf>>>> = Mutex::new(Vec::new());

/// Lets go of all fits of all sessions, for the allocator, which calls this when memory has run out:
/// it waits for nobody and allocates nothing. Returns about how many bytes they took.
pub(crate) fn release_all() -> usize {
    SHELVES.try_lock().map_or(0, |shelves| release(&shelves))
}

fn release(shelves: &[Weak<Mutex<Shelf>>]) -> usize {
    let mut bytes = 0;
    for shelf in shelves.iter().filter_map(Weak::upgrade) {
        if let Ok(mut shelf) = shelf.try_lock() {
            bytes += shelf.bytes + shelf.bytes_of_last_shape();
            shelf.clear();
        }
    }
    bytes
}

/// A fit on the shelf.
struct Entry {
    fit: Arc<Fit>,
    /// What it is worth alone.
    own: Worth,
    /// The largest of `own` and the worths of its readers, which are lost with it.
    worth: Worth,
    /// The numbers of the commands that have read its estimates. Without it nobody finds them.
    readers: Vec<u64>,
}

/// The time that a fit saves for the memory that it takes, in thousandths of a nanosecond per byte.
type Worth = u64;

/// Something that several fits may have, such as a sample or the labels of the data.
#[derive(Debug)]
struct Part {
    bytes: usize,
    /// The numbers of the fits that have it.
    owners: HashSet<u64, FxBuildHasher>,
    /// Between how many of them it is divided in their worths. 0 if nobody has looked yet.
    sharers: usize,
}

impl Part {
    /// Whether the worths of its owners have to be found again. As long as about as many share it as
    /// before, they are close enough. But the last one of a hundred must not go on as if it had a
    /// hundredth of a large part: a shelf full of such fits would let nobody else in.
    fn is_out_of_date(&self) -> bool {
        let owners = self.owners.len();
        owners > 2 * self.sharers || 2 * owners < self.sharers
    }
}

/// All that `fit` may share with others, each part once, by its place and with its bytes. Whoever
/// counts what fits take, or could give back, goes by this list.
fn parts_of(fit: &Fit) -> impl Iterator<Item = (usize, usize)> {
    let samples = fit.samples();
    let samples = samples.map(|sample| (place_of(sample), size_of_val(sample.bits.as_slice())));
    let shape = (place_of(&fit.shape), fit.shape.bytes());
    samples.chain([shape]).chain(fit.shape.shared_parts())
}

/// The fits of a session. Between two looks at it, it may have lost all of them: [`release_all`].
#[derive(Default)]
pub(super) struct Shelf {
    /// By their numbers.
    fits: HashMap<u64, Entry, FxBuildHasher>,
    /// The numbers of the fits with each text. The one that was used last is the last one.
    by_text: HashMap<String, Vec<u64>>,
    /// The numbers of all fits, that with the smallest worth first.
    by_worth: BTreeSet<(Worth, u64)>,
    /// The samples of all fits.
    samples: HashSet<Arc<Sample>, FxBuildHasher>,
    /// The shape of the data when their token was this one.
    shape: Option<(u64, Arc<Shape>)>,
    label_sizes: LabelSizes,
    /// What the fits may share, by its place: see [`parts_of`].
    parts: HashMap<usize, Part, FxBuildHasher>,
    /// Those of them that more or fewer fits have than before.
    changed: Vec<usize>,
    /// What all fits take, each part once.
    bytes: usize,
    /// Whether [`release_all`] knows the shelf.
    is_listed: bool,
}

/// The shelf of one session.
#[derive(Default)]
pub(super) struct OwnShelf(Arc<Mutex<Shelf>>);

impl OwnShelf {
    pub(super) fn lock(&self) -> MutexGuard<'_, Shelf> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds `fit`. All fits together may take `limit` bytes. If that is not enough, others go, but
    /// only those that are worth less. `None` if these do not make room for it.
    pub(super) fn add(&self, fit: Fit, limit: usize) -> Option<Arc<Fit>> {
        self.list();
        self.lock().add(fit, limit)
    }

    /// Remembers the shape of the data with this token as the last one.
    pub(super) fn set_last_shape(&self, token: u64, shape: &Arc<Shape>) {
        self.list();
        self.lock().shape = Some((token, Arc::clone(shape)));
    }

    /// Makes the shelf known to [`release_all`]. Call it before there is anything on the shelf.
    fn list(&self) {
        if !std::mem::replace(&mut self.lock().is_listed, true) {
            let mut shelves = SHELVES.lock().unwrap_or_else(PoisonError::into_inner);
            shelves.retain(|shelf| shelf.strong_count() > 0);
            shelves.push(Arc::downgrade(&self.0));
        }
    }

    /// Lets go of all fits, as [`release_all`] does with those of every session.
    #[cfg(test)]
    pub(super) fn release(&self) -> usize {
        let is_known = |shelf: &Weak<_>| std::ptr::eq(shelf.as_ptr(), Arc::as_ptr(&self.0));
        let shelves = SHELVES.lock().unwrap_or_else(PoisonError::into_inner);
        let own: Vec<_> = (shelves.iter().filter(|shelf| is_known(shelf)).cloned()).collect();
        drop(shelves);
        release(&own)
    }
}

impl Shelf {
    pub(super) fn fits(&self) -> impl Iterator<Item = &Arc<Fit>> {
        self.fits.values().map(|entry| &entry.fit)
    }

    /// The fit with this number.
    pub(super) fn fit(&self, number: u64) -> Option<&Arc<Fit>> {
        self.fits.get(&number).map(|entry| &entry.fit)
    }

    /// The fits with this text, that which was used last as the first one.
    pub(super) fn with_text(&self, text: &str) -> impl Iterator<Item = &Arc<Fit>> {
        let numbers = self.by_text.get(text).into_iter().flatten().rev();
        numbers.filter_map(|number| self.fit(*number))
    }

    /// The fit was used: of those with its text it is the last one to go.
    pub(super) fn note_used(&mut self, fit: &Fit) {
        if let Some(numbers) = self.by_text.get_mut(&fit.text)
            && let Some(place) = numbers.iter().position(|number| *number == fit.number)
        {
            numbers[place..].rotate_left(1);
        }
    }

    /// The shape that was asked for last, with the token of its data.
    pub(super) const fn last_shape(&self) -> Option<&(u64, Arc<Shape>)> {
        self.shape.as_ref()
    }

    /// Lets go of the last shape if it has more than `few` bytes of labels that no fit has: whoever
    /// changes them would have to copy all of them only because of it.
    pub(super) fn let_labels_go(&mut self, few: usize) {
        let shape = self.shape.as_ref();
        if shape.is_some_and(|(_, shape)| self.bytes_of_new_labels(shape) > few) {
            self.shape = None;
        }
    }

    /// How much memory the last shape takes that no fit has.
    fn bytes_of_last_shape(&self) -> usize {
        self.shape.as_ref().map_or(0, |(_, shape)| {
            let is_of_fit = self.parts.contains_key(&place_of(shape));
            let own = if is_of_fit { 0 } else { shape.bytes() };
            own + self.bytes_of_new_labels(shape)
        })
    }

    /// How much memory those labels, notes and characteristics of `shape` take that no fit has.
    pub(super) fn bytes_of_new_labels(&self, shape: &Shape) -> usize {
        let parts = shape.shared_parts();
        let new = parts.filter(|(place, _)| !self.parts.contains_key(place));
        new.map(|(_, bytes)| bytes).sum()
    }

    pub(super) const fn label_sizes(&mut self) -> &mut LabelSizes {
        &mut self.label_sizes
    }

    /// This sample, or the same one of another fit.
    pub(super) fn sample(&self, sample: Sample) -> Arc<Sample> {
        let known = self.samples.get(&sample).map(Arc::clone);
        known.unwrap_or_else(|| Arc::new(sample))
    }

    fn add(&mut self, fit: Fit, limit: usize) -> Option<Arc<Fit>> {
        let fit = Arc::new(fit);
        let is_added = self.take_in(&fit, limit);
        self.shrink_to(limit);
        is_added.then_some(fit)
    }

    /// Lets go of fits until all take no more than `limit`: there may be less memory than the last
    /// time. The last shape goes if it does not fit in beside them. Call it after each fit that ran,
    /// whether it is kept or not.
    pub(super) fn shrink_to(&mut self, limit: usize) {
        self.make_room(limit, None, None);
        self.renew_worths();
        if self.bytes + self.bytes_of_last_shape() > limit {
            self.shape = None;
        }
        debug_assert!(self.bytes <= limit, "{} of {limit} bytes", self.bytes);
    }

    /// Adds `fit` if that is possible within `limit`.
    fn take_in(&mut self, fit: &Arc<Fit>, limit: usize) -> bool {
        let read = fit.read.as_ref().map(|read| read.of.fit);
        if read.is_some_and(|read| !self.fits.contains_key(&read)) {
            return false;
        }
        self.count(fit);
        // It may be one more of many that have something in common, and be worth more for it.
        self.renew_worths();
        let own = self.worth_of(fit);
        // The new one is of no use without the fit that it has read.
        if !self.make_room(limit, Some(own), read) {
            #[cfg(test)]
            assert!(!self.has_room_for(fit, limit), "{} was refused", fit.text);
            self.discount(fit);
            return false;
        }
        let number = fit.number;
        self.by_worth.insert((own, number));
        let numbers = self.by_text.entry(fit.text.clone()).or_default();
        numbers.push(number);
        let entry = Entry {
            fit: Arc::clone(fit),
            own,
            worth: own,
            readers: Vec::new(),
        };
        self.fits.insert(number, entry);
        if let Some(read) = read.and_then(|read| self.fits.get_mut(&read)) {
            read.readers.push(number);
        }
        self.settle(read);

        let of = |fit: &Fit| fit.read.as_ref().map(|read| read.of.clone());
        let is_same = |other: &&Arc<Fit>| of(other) == of(fit);
        let mut same = self.with_text(&fit.text).filter(is_same);
        let oldest = same.nth(MOST_OF_ONE_TEXT).map(|oldest| oldest.number);
        drop(same);
        if let Some(oldest) = oldest {
            self.remove(oldest);
        }
        true
    }

    /// Lets go of the fits with the smallest worths until all take no more than `limit`, but only of
    /// those that are worth less than `below`, and not of `needed`. If these are not enough, all stay,
    /// and this is false. It looks at few of them for a new fit: together they have hardly taken longer
    /// than the new one, and each of them [`SHORT`](super::SHORT) or more.
    fn make_room(&mut self, limit: usize, below: Option<Worth>, needed: Option<u64>) -> bool {
        let (mut out, mut are_out) = (Vec::new(), HashSet::<u64, FxBuildHasher>::default());
        let mut last = Bound::Unbounded;
        while self.bytes > limit {
            let mut others = self.by_worth.range((last, Bound::Unbounded));
            let next = others.next().copied();
            let next = next.filter(|(worth, _)| below.is_none_or(|below| *worth < below));
            let Some(next) = next else {
                break;
            };
            last = Bound::Excluded(next);
            let (_, number) = next;
            if Some(number) == needed {
                continue;
            }
            let readers = self.fits[&number].readers.iter().copied();
            for number in readers.chain([number]).collect::<Vec<_>>() {
                if are_out.insert(number) {
                    let fit = Arc::clone(&self.fits[&number].fit);
                    self.discount(&fit);
                    out.push(fit);
                }
            }
        }
        let is_enough = self.bytes <= limit;
        // Whoever has a large part in common with others has given nothing back until the last one of
        // them was out. So the dearest ones come back as far as they fit in again. This way a fit
        // comes before its readers.
        for fit in out.into_iter().rev() {
            let read = fit.read.as_ref().map(|read| read.of.fit);
            if read.is_none_or(|read| !are_out.contains(&read)) {
                self.count(&fit);
                if !is_enough || self.bytes <= limit {
                    are_out.remove(&fit.number);
                    continue;
                }
                self.discount(&fit);
            }
            self.forget(&fit);
        }
        is_enough
    }

    /// The time that `fit` saves for its share of the memory. It is counted already.
    fn worth_of(&self, fit: &Fit) -> Worth {
        let shares = parts_of(fit).map(|(place, bytes)| {
            let sharers = self.parts.get(&place).map_or(1, |part| part.sharers);
            bytes / sharers.max(1)
        });
        let bytes = fit.bytes + shares.sum::<usize>();
        let worth = 1000 * fit.took.as_nanos() / bytes.max(1) as u128;
        u64::try_from(worth).unwrap_or(u64::MAX)
    }

    /// Finds the worths of those fits again that have a part which more or fewer others have now.
    fn renew_worths(&mut self) {
        let mut numbers = BTreeSet::new();
        for place in std::mem::take(&mut self.changed) {
            let part = self.parts.get_mut(&place);
            if let Some(part) = part.filter(|part| part.is_out_of_date()) {
                part.sharers = part.owners.len();
                numbers.extend(part.owners.iter().copied());
            }
        }
        for number in numbers {
            let Some(entry) = self.fits.get(&number) else {
                continue;
            };
            let own = self.worth_of(&entry.fit);
            let read = entry.fit.read.as_ref().map(|read| read.of.fit);
            if let Some(entry) = self.fits.get_mut(&number) {
                entry.own = own;
            }
            self.settle(Some(number));
            self.settle(read);
        }
    }

    /// A fit is worth no less than what is lost with it.
    fn settle(&mut self, number: Option<u64>) {
        let Some((number, entry)) =
            number.and_then(|number| Some((number, self.fits.get(&number)?)))
        else {
            return;
        };
        let readers = entry
            .readers
            .iter()
            .filter_map(|reader| self.fits.get(reader));
        let worth = readers.map(|reader| reader.own).fold(entry.own, u64::max);
        let before = entry.worth;
        if worth != before {
            self.by_worth.remove(&(before, number));
            self.by_worth.insert((worth, number));
            if let Some(entry) = self.fits.get_mut(&number) {
                entry.worth = worth;
            }
        }
    }

    /// Removes a fit, if it is there, with the commands that have read its estimates.
    pub(super) fn remove(&mut self, number: u64) {
        let Some(entry) = self.fits.get(&number) else {
            return;
        };
        let numbers = [number].into_iter().chain(entry.readers.iter().copied());
        for number in numbers.collect::<Vec<_>>() {
            let fit = Arc::clone(&self.fits[&number].fit);
            self.discount(&fit);
            self.forget(&fit);
        }
        self.renew_worths();
    }

    /// Takes `fit` off all lists. It is no longer counted.
    fn forget(&mut self, fit: &Fit) {
        let number = fit.number;
        if let Some(entry) = self.fits.remove(&number) {
            self.by_worth.remove(&(entry.worth, number));
        }
        if let Some(numbers) = self.by_text.get_mut(&fit.text) {
            numbers.retain(|other| *other != number);
            if numbers.is_empty() {
                self.by_text.remove(&fit.text);
            }
        }
        let read = fit.read.as_ref().map(|read| read.of.fit);
        if let Some(read) = read.and_then(|read| self.fits.get_mut(&read)) {
            read.readers.retain(|reader| *reader != number);
        }
        self.settle(read);
    }

    fn count(&mut self, fit: &Fit) {
        self.bytes += fit.bytes;
        for (place, bytes) in parts_of(fit) {
            let part = self.parts.entry(place).or_insert_with(|| {
                self.bytes += bytes;
                Part {
                    bytes,
                    owners: HashSet::default(),
                    sharers: 0,
                }
            });
            part.owners.insert(fit.number);
            if part.is_out_of_date() {
                self.changed.push(place);
            }
        }
        for sample in fit.samples() {
            if self.parts[&place_of(sample)].owners.len() == 1 {
                self.samples.insert(Arc::clone(sample));
            }
        }
    }

    fn discount(&mut self, fit: &Fit) {
        self.bytes -= fit.bytes;
        for (place, _) in parts_of(fit) {
            let Some(part) = self.parts.get_mut(&place) else {
                continue;
            };
            part.owners.remove(&fit.number);
            if part.owners.is_empty() {
                self.bytes -= part.bytes;
                self.parts.remove(&place);
            } else if part.is_out_of_date() {
                self.changed.push(place);
            }
        }
        for sample in fit.samples() {
            if !self.parts.contains_key(&place_of(sample)) {
                self.samples.remove(&**sample);
            }
        }
    }

    /// Lets go of everything. Nothing is allocated here.
    fn clear(&mut self) {
        self.fits.clear();
        self.by_text.clear();
        self.by_worth.clear();
        self.samples.clear();
        self.shape = None;
        self.label_sizes = LabelSizes::default();
        self.parts.clear();
        self.changed.clear();
        self.bytes = 0;
    }

    /// Whether `new`, which is counted already, would get in if all went that are clearly worth less:
    /// not a quarter, with everything divided by those that have it now. The long way, to check
    /// [`Self::make_room`].
    #[cfg(test)]
    fn has_room_for(&self, new: &Fit, limit: usize) -> bool {
        let fits: Vec<&Fit> = self.fits().map(|fit| &**fit).chain([new]).collect();
        let parts: Vec<Vec<(usize, usize)>> =
            fits.iter().map(|fit| parts_of(fit).collect()).collect();
        let worth = |fit: usize| {
            let share = |(place, bytes): &(usize, usize)| {
                let has = |parts: &&Vec<(usize, usize)>| parts.iter().any(|(at, _)| at == place);
                *bytes as f64 / parts.iter().filter(has).count() as f64
            };
            let shares: f64 = parts[fit].iter().map(share).sum();
            fits[fit].took.as_secs_f64() / (fits[fit].bytes as f64 + shares)
        };
        let is_cheap: Vec<bool> = (0..fits.len())
            .map(|fit| 4.0 * worth(fit) < worth(fits.len() - 1))
            .collect();
        // Whoever is read stays with its reader.
        let stays = |fit: usize| {
            let is_read = |other: &Fit| {
                let read = other.read.as_ref().map(|read| read.of.fit);
                read == Some(fits[fit].number)
            };
            let mut others = fits.iter().zip(&is_cheap);
            !is_cheap[fit] || others.any(|(other, is_cheap)| !is_cheap && is_read(other))
        };
        let rest: Vec<usize> = (0..fits.len()).filter(|fit| stays(*fit)).collect();
        let shared: HashMap<usize, usize> =
            rest.iter().flat_map(|fit| &parts[*fit]).copied().collect();
        let own: usize = rest.iter().map(|fit| fits[*fit].bytes).sum();
        own + shared.values().sum::<usize>() <= limit
    }

    #[cfg(test)]
    pub(super) const fn bytes(&self) -> usize {
        self.bytes
    }

    /// [`Self::bytes`], counted anew. All lists have to tell the same.
    #[cfg(test)]
    pub(super) fn bytes_from_the_start(&self) -> usize {
        let mut new = Self::default();
        self.fits().for_each(|fit| new.count(fit));
        assert_eq!(new.parts.len(), self.parts.len());
        for (place, part) in &self.parts {
            let new = &new.parts[place];
            assert_eq!((new.bytes, &new.owners), (part.bytes, &part.owners));
            assert!(!part.is_out_of_date(), "{part:?}");
        }
        assert!(self.changed.is_empty());
        assert!(self.fits().all(|fit| fit.shape.has_right_sizes()));
        assert_eq!(new.samples, self.samples);
        let mut texts: Vec<_> = self.fits().map(|fit| (&fit.text, fit.number)).collect();
        let listed = self.by_text.iter();
        let mut listed: Vec<_> = listed
            .flat_map(|(text, numbers)| numbers.iter().map(move |number| (text, *number)))
            .collect();
        texts.sort_unstable();
        listed.sort_unstable();
        assert_eq!(texts, listed);
        let mut worths = BTreeSet::new();
        for (number, entry) in &self.fits {
            worths.insert((entry.worth, *number));
            assert_eq!(entry.own, self.worth_of(&entry.fit));
            let mut most = entry.own;
            for reader in &entry.readers {
                let reader = &self.fits[reader];
                let read = reader.fit.read.as_ref();
                assert_eq!(read.map(|read| read.of.fit), Some(*number));
                most = most.max(reader.own);
            }
            assert_eq!(most, entry.worth);
        }
        assert_eq!(worths, self.by_worth);
        let readers: usize = self.fits.values().map(|entry| entry.readers.len()).sum();
        assert_eq!(
            readers,
            self.fits().filter(|fit| fit.read.is_some()).count()
        );
        new.bytes
    }
}

/// Where `part` is. It tells the part apart from others as long as a fit has it.
fn place_of<T>(part: &Arc<T>) -> usize {
    Arc::as_ptr(part).addr()
}
