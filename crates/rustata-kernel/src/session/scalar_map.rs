//! The numbers of `r()`, `e()` or `s()`. One of them may still have to be worked out.

use std::collections::BTreeMap;
use std::collections::btree_map::{self, Keys};
use std::fmt;
use std::ops::Index;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::StataSession;
use super::types::{StataMissing, StataScalar};
use crate::dataset::{ColumnData, StataDataset, StataVariable};

/// How a number is worked out that nobody has read yet.
pub(crate) trait LaterWork: Send {
    fn run(&self) -> StataScalar;

    /// The columns that it needs, as they were when the command ran. They share their memory with
    /// the data as long as those do not change.
    fn data(&self) -> &StataDataset;

    /// The work without the columns, if they are all in `data`: for the same fit on the same data.
    fn plan(&self, _data: &StataDataset) -> Option<Arc<dyn LaterPlan>> {
        None
    }
}

/// A [`LaterWork`] without the columns.
pub(crate) trait LaterPlan: Send + Sync {
    /// The work on `data`, which have the variables of the first time.
    fn work(self: Arc<Self>, data: &StataDataset) -> Option<Box<dyn LaterWork>>;

    /// About how much memory this takes.
    fn bytes(&self) -> usize;
}

/// Which number a [`LaterNumber`] is, whether it is known or not: its name, and what it shares with
/// the numbers of the same fit on the same data.
#[derive(Clone)]
pub(crate) struct LaterId {
    name: String,
    value: Arc<OnceLock<StataScalar>>,
}

impl PartialEq for LaterId {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && Arc::ptr_eq(&self.value, &other.value)
    }
}

/// The same number for each run of a fit, which none may have worked out yet.
#[derive(Clone)]
pub(crate) struct PlannedNumber {
    value: Arc<OnceLock<StataScalar>>,
    plan: Arc<dyn LaterPlan>,
}

impl PlannedNumber {
    /// The number for a session with these data. Whoever reads one of these numbers has worked out all
    /// of them.
    pub(super) fn number(&self, data: &StataDataset) -> Option<Arc<LaterNumber>> {
        Some(Arc::new(LaterNumber {
            value: Arc::clone(&self.value),
            work: Mutex::new(Some(Arc::clone(&self.plan).work(data)?)),
        }))
    }

    pub(super) fn bytes(&self) -> usize {
        self.plan.bytes()
    }

    /// One that is not known yet, to work it out once more.
    #[cfg(any(test, debug_assertions))]
    pub(super) fn anew(&self) -> Self {
        Self {
            value: Arc::default(),
            plan: Arc::clone(&self.plan),
        }
    }
}

/// A number that is worked out when somebody reads it for the first time.
pub(crate) struct LaterNumber {
    /// Shared with the numbers of the same fit on the same data.
    value: Arc<OnceLock<StataScalar>>,
    work: Mutex<Option<Box<dyn LaterWork>>>,
}

impl LaterNumber {
    pub(crate) fn new(work: Box<dyn LaterWork>) -> Arc<Self> {
        Arc::new(Self {
            value: Arc::default(),
            work: Mutex::new(Some(work)),
        })
    }

    /// How to have the number again without the columns that it needs, if those are all in `data`.
    pub(super) fn planned(&self, data: &StataDataset) -> Option<PlannedNumber> {
        let work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        Some(PlannedNumber {
            value: Arc::clone(&self.value),
            plan: work.as_ref()?.plan(data)?,
        })
    }

    fn value(&self) -> &StataScalar {
        self.value.get_or_init(|| {
            let mut work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
            let value = work.as_ref().map(|work| work.run());
            // Not before it is done: if it panics, the next reader begins anew.
            *work = None;
            value.unwrap_or(StataScalar::Missing(StataMissing::Dot))
        })
    }

    /// The number, worked out if need be.
    #[cfg(any(test, debug_assertions))]
    pub(super) fn read(&self) -> StataScalar {
        self.value().clone()
    }

    pub(super) fn is_known(&self) -> bool {
        self.value.get().is_some()
    }

    /// Calls `look` with the columns that the number still needs, if any.
    pub(super) fn look_at_data(&self, look: impl FnOnce(&StataDataset)) {
        let mut work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        if self.is_known() {
            // Another number of the same fit has been read.
            *work = None;
        }
        if let Some(work) = &*work {
            look(work.data());
        }
    }
}

/// The numbers by name. It reads like a `BTreeMap`, but one of them may be a [`LaterNumber`]:
/// whoever reads that one gets the number, while names and copies leave it alone.
///
/// There is no `Deref` to the map: a new way to read it has to say here what becomes of that one.
#[derive(Clone, Default)]
pub struct ScalarMap {
    /// Has a missing value in the place of `later`.
    ready: BTreeMap<String, StataScalar>,
    later: Option<(String, Arc<LaterNumber>)>,
}

impl ScalarMap {
    fn value<'a>(&'a self, name: &str, ready: &'a StataScalar) -> &'a StataScalar {
        match &self.later {
            Some((later, number)) if later == name => number.value(),
            _ => ready,
        }
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&StataScalar> {
        let ready = self.ready.get(name)?;
        Some(self.value(name, ready))
    }

    #[must_use]
    pub fn contains_key(&self, name: &str) -> bool {
        self.ready.contains_key(name)
    }

    pub fn keys(&self) -> Keys<'_, String, StataScalar> {
        self.ready.keys()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.ready.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }

    #[must_use]
    pub fn iter(&self) -> Iter<'_> {
        self.into_iter()
    }

    /// The numbers, without those that would have to be worked out first.
    pub fn iter_known(&self) -> impl Iterator<Item = (&String, Option<&StataScalar>)> {
        self.ready.iter().map(|(name, ready)| {
            let number = self.later().filter(|(later, _)| later == name);
            let is_known = number.is_none_or(|(_, number)| number.is_known());
            (name, is_known.then(|| self.value(name, ready)))
        })
    }

    pub fn insert(&mut self, name: String, value: StataScalar) {
        self.later.take_if(|(later, _)| *later == name);
        self.ready.insert(name, value);
    }

    pub fn remove(&mut self, name: &str) {
        self.later.take_if(|(later, _)| later == name);
        self.ready.remove(name);
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn retain_names(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.later.take_if(|(later, _)| !keep(later));
        self.ready.retain(|name, _| keep(name));
    }

    /// Puts `number` in the place of `name`.
    pub(crate) fn insert_later(&mut self, name: &str, number: Arc<LaterNumber>) {
        self.remove(name);
        self.settle();
        let missing = StataScalar::Missing(StataMissing::Dot);
        self.ready.insert(name.to_string(), missing);
        self.later = Some((name.to_string(), number));
    }

    /// The number that is or was a [`LaterNumber`], with its name.
    pub(crate) fn later(&self) -> Option<(&str, &Arc<LaterNumber>)> {
        let (name, number) = self.later.as_ref()?;
        Some((name, number))
    }

    /// Which number [`Self::later`] is.
    pub(super) fn later_id(&self) -> Option<LaterId> {
        let (name, number) = self.later.as_ref()?;
        Some(LaterId {
            name: name.clone(),
            value: Arc::clone(&number.value),
        })
    }

    /// Leaves out the number that is or was a [`LaterNumber`].
    pub(crate) fn forget_later(&mut self) {
        if let Some((name, _)) = self.later.take() {
            self.ready.remove(&name);
        }
    }

    /// Keeps the place of the number that is or was a [`LaterNumber`], but not the number.
    pub(super) fn leave_later_out(&mut self) {
        self.later = None;
    }

    /// Undoes [`Self::leave_later_out`] of the number `name`.
    pub(super) fn bring_later_back(&mut self, name: &str, number: Arc<LaterNumber>) {
        self.later = Some((name.to_string(), number));
    }

    /// Works the number out that is not known yet, if there is one.
    fn settle(&mut self) {
        if let Some((name, number)) = self.later.take() {
            self.ready.insert(name, number.value().clone());
        }
    }

    /// Whether all are the same by `same`, but without working out any: different [`LaterNumber`]s
    /// are not the same.
    pub(super) fn is_same_by(
        &self,
        other: &Self,
        same: impl Fn(&StataScalar, &StataScalar) -> bool,
    ) -> bool {
        let is_same_later = match (&self.later, &other.later) {
            (None, None) => true,
            (Some((a, x)), Some((b, y))) => a == b && Arc::ptr_eq(x, y),
            _ => false,
        };
        is_same_later
            && self.len() == other.len()
            && (self.ready.iter().zip(&other.ready)).all(|((a, x), (b, y))| a == b && same(x, y))
    }
}

impl From<BTreeMap<String, StataScalar>> for ScalarMap {
    fn from(ready: BTreeMap<String, StataScalar>) -> Self {
        Self { ready, later: None }
    }
}

impl From<ScalarMap> for BTreeMap<String, StataScalar> {
    fn from(mut map: ScalarMap) -> Self {
        map.settle();
        map.ready
    }
}

impl Extend<(String, StataScalar)> for ScalarMap {
    fn extend<I: IntoIterator<Item = (String, StataScalar)>>(&mut self, more: I) {
        for (name, value) in more {
            self.insert(name, value);
        }
    }
}

impl Index<&str> for ScalarMap {
    type Output = StataScalar;

    fn index(&self, name: &str) -> &StataScalar {
        self.get(name).expect("no entry found for key")
    }
}

/// The numbers in the order of their names. See [`ScalarMap::iter`].
pub struct Iter<'a> {
    map: &'a ScalarMap,
    ready: btree_map::Iter<'a, String, StataScalar>,
}

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a String, &'a StataScalar);

    fn next(&mut self) -> Option<Self::Item> {
        let (name, ready) = self.ready.next()?;
        Some((name, self.map.value(name, ready)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ready.size_hint()
    }
}

impl<'a> IntoIterator for &'a ScalarMap {
    type Item = (&'a String, &'a StataScalar);
    type IntoIter = Iter<'a>;

    fn into_iter(self) -> Iter<'a> {
        Iter {
            map: self,
            ready: self.ready.iter(),
        }
    }
}

impl<'a> IntoIterator for &'a mut ScalarMap {
    type Item = (&'a String, &'a mut StataScalar);
    type IntoIter = btree_map::IterMut<'a, String, StataScalar>;

    fn into_iter(self) -> Self::IntoIter {
        self.settle();
        self.ready.iter_mut()
    }
}

impl IntoIterator for ScalarMap {
    type Item = (String, StataScalar);
    type IntoIter = btree_map::IntoIter<String, StataScalar>;

    fn into_iter(self) -> Self::IntoIter {
        BTreeMap::from(self).into_iter()
    }
}

impl PartialEq for ScalarMap {
    fn eq(&self, other: &Self) -> bool {
        self.is_same_by(other, StataScalar::eq)
            || (self.len() == other.len() && self.iter().eq(other.iter()))
    }
}

impl fmt::Debug for ScalarMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter_known()).finish()
    }
}

impl Serialize for ScalarMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self)
    }
}

impl<'de> Deserialize<'de> for ScalarMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        BTreeMap::deserialize(deserializer).map(Self::from)
    }
}

/// Most memory for columns that nothing but numbers of stored results needs.
const MOST_OLD_BYTES: usize = 256 << 20;

impl StataSession {
    /// Works out the numbers of stored and held results that keep columns in memory which the data no
    /// longer have, once these take much. A loop that reads a file, fits a model and stores it would
    /// otherwise end with all files in memory.
    pub(crate) fn let_go_of_old_data(&self) {
        self.let_go_of_old_data_above(MOST_OLD_BYTES);
    }

    fn let_go_of_old_data_above(&self, most: usize) {
        // What a command does cannot depend on this, only its time.
        let stored = self.stored_estimates.unnoted().values();
        let stored = stored.map(|slot| &slot.e_returns);
        let results = stored.chain(self.ado_spine.unnoted().held_results());
        let numbers = results.filter_map(|results| Some(results.scalars.later()?.1));
        // Copies of the same results have the same number.
        let numbers: BTreeMap<_, _> = numbers.map(|n| (Arc::as_ptr(n), n)).collect();
        // No more than it takes: in a loop that is one number for each new one, not many at once.
        while let Some(number) = with_old_data(&numbers, most)
            && !self.cancel_token().is_cancelled()
        {
            number.value();
        }
    }
}

/// One of `numbers` that keeps old columns, if all of these together take more than `most` bytes.
fn with_old_data<'a>(
    numbers: &BTreeMap<*const LaterNumber, &'a Arc<LaterNumber>>,
    most: usize,
) -> Option<&'a LaterNumber> {
    #[derive(Default)]
    struct Column {
        bytes: usize,
        owners: usize,
        numbers: usize,
    }
    let mut columns: BTreeMap<*const ColumnData, Column> = BTreeMap::new();
    for number in numbers.values() {
        number.look_at_data(|data| {
            for cells in data.variables().iter().filter_map(StataVariable::held_data) {
                let column = columns.entry(Arc::as_ptr(cells)).or_default();
                column.bytes = cells.bytes();
                column.owners = Arc::strong_count(cells);
                column.numbers += 1;
            }
        });
    }
    columns.retain(|_, column| column.owners == column.numbers);
    if columns.values().map(|column| column.bytes).sum::<usize>() <= most {
        return None;
    }
    let has_old = |number: &&&Arc<LaterNumber>| {
        let mut is_old = false;
        number.look_at_data(|data| {
            let mut cells = data.variables().iter().filter_map(StataVariable::held_data);
            is_old = cells.any(|cells| columns.contains_key(&Arc::as_ptr(cells)));
        });
        is_old
    };
    numbers.values().find(has_old).map(|number| &***number)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct Counted {
        runs: Arc<AtomicUsize>,
        data: StataDataset,
    }

    impl LaterWork for Counted {
        fn run(&self) -> StataScalar {
            self.runs.fetch_add(1, Ordering::Relaxed);
            StataScalar::Float(7.0)
        }

        fn data(&self) -> &StataDataset {
            &self.data
        }
    }

    /// `a` = 1, `m` = 7 when it is read, `z` = 2, and how often `m` was worked out.
    fn map() -> (ScalarMap, Arc<AtomicUsize>) {
        let runs = Arc::new(AtomicUsize::new(0));
        let work = Counted {
            runs: Arc::clone(&runs),
            data: StataDataset::new(),
        };
        let mut map = ScalarMap::default();
        map.insert("a".to_string(), StataScalar::Float(1.0));
        map.insert("z".to_string(), StataScalar::Float(2.0));
        map.insert_later("m", LaterNumber::new(Box::new(work)));
        (map, runs)
    }

    const SEVEN: StataScalar = StataScalar::Float(7.0);

    #[test]
    fn names_and_copies_leave_the_number_alone() {
        let (mut map, runs) = map();
        let copy = map.clone();
        assert_eq!(map.keys().collect::<Vec<_>>(), ["a", "m", "z"]);
        assert!(map.contains_key("m") && map.len() == 3 && !map.is_empty());
        assert_eq!(map.get("a"), Some(&StataScalar::Float(1.0)));
        assert_eq!(map.get("b"), None);
        assert_eq!(map, copy);
        let known: Vec<_> = map.iter_known().map(|(_, value)| value.is_some()).collect();
        assert_eq!(known, [true, false, true]);
        assert_eq!(
            format!("{map:?}").matches("None").count(),
            1,
            "it is not known"
        );
        map.insert("b".to_string(), StataScalar::Float(3.0));
        map.retain_names(|name| name != "z");
        map.remove("a");
        assert_ne!(map, copy);
        assert_eq!(runs.load(Ordering::Relaxed), 0);
        map.remove("m");
        assert_eq!(map.get("m"), None);
        drop(copy);
        assert_eq!(runs.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn whoever_reads_it_gets_the_number() {
        type Read = fn(ScalarMap) -> Option<StataScalar>;
        let reads: [Read; 8] = [
            |map| map.get("m").cloned(),
            |map| Some(map["m"].clone()),
            |map| map.iter().find(|(name, _)| *name == "m")?.1.clone().into(),
            |mut map| map.value_by_iter_mut("m"),
            |map| map.into_iter().find(|(name, _)| name == "m").map(|m| m.1),
            |map| BTreeMap::from(map).remove("m"),
            |map| {
                let text = serde_json::to_string(&map).ok()?;
                serde_json::from_str::<ScalarMap>(&text)
                    .ok()?
                    .get("m")
                    .cloned()
            },
            |mut map| {
                map.insert_later("n", super::tests::map().0.later.unwrap().1);
                map.get("m").cloned()
            },
        ];
        for (at, read) in reads.into_iter().enumerate() {
            let (map, runs) = map();
            let copy = map.clone();
            assert_eq!(read(map), Some(SEVEN), "way {at}");
            assert_eq!(copy.get("m"), Some(&SEVEN), "way {at}");
            let known: Vec<_> = copy.iter_known().map(|(_, value)| value).collect();
            assert_eq!(known[1], Some(&SEVEN), "way {at}");
            assert_eq!(runs.load(Ordering::Relaxed), 1, "way {at}: once for all");
        }
    }

    impl ScalarMap {
        fn value_by_iter_mut(&mut self, name: &str) -> Option<StataScalar> {
            let found = self.into_iter().find(|(known, _)| *known == name);
            found.map(|(_, value)| value.clone())
        }
    }

    #[test]
    fn a_new_value_replaces_the_number() {
        let (mut map, runs) = map();
        map.extend([("m".to_string(), StataScalar::Float(5.0))]);
        assert_eq!(map.get("m"), Some(&StataScalar::Float(5.0)));
        assert_eq!(runs.load(Ordering::Relaxed), 0);
    }

    /// Whether the numbers of the stored results `names` are known.
    fn known(session: &StataSession, names: &[&str]) -> Vec<bool> {
        let slot = |name: &&str| session.stored_estimates[*name].e_returns.scalars.later();
        let is_known = |name| slot(name).is_none_or(|(_, number)| number.is_known());
        names.iter().map(is_known).collect()
    }

    /// Data with groups that begin at `first`: the same fit to other data. (The same fit to the same
    /// data shares its number, see `kept_fits`.)
    fn make(first: u32) -> String {
        format!(
            "quietly {{\nclear\nset obs 400\ngenerate id = mod(_n, 23) + {first}\n\
             generate t = mod(_n, 7)\ngenerate double x = mod(_n * _n, 97)\n\
             generate double y = x + mod(_n * 31, 53) + mod(_n, 23)\n}}"
        )
    }

    #[test]
    fn old_columns_do_not_stay_for_a_number() {
        let mut session = StataSession::new(std::env::temp_dir());
        let run = |session: &mut StataSession, text: &str| {
            let outcome = session.run_script(text).unwrap();
            assert_eq!(outcome.rc, 0, "{text}: {}", outcome.output);
        };
        let fit = "quietly reghdfe y x, absorb(id t)\nestimates store";
        run(&mut session, &format!("{}\n{fit} a\n{fit} b", make(0)));
        session.let_go_of_old_data_above(0);
        assert_eq!(
            known(&session, &["a", "b"]),
            [false, false],
            "still the data"
        );
        run(
            &mut session,
            &format!("{}\n{fit} c\nestimates store d", make(1)),
        );
        session.let_go_of_old_data_above(1 << 20);
        assert_eq!(known(&session, &["a", "b"]), [false, false], "not much");
        session.let_go_of_old_data_above(0);
        let all = known(&session, &["a", "b", "c", "d"]);
        assert_eq!(all, [true, true, false, false]);
        run(&mut session, "replace y = 1 in 1");
        session.let_go_of_old_data_above(0);
        assert_eq!(known(&session, &["c", "d"]), [true, true]);
        // `_estimates hold` keeps its results in another place.
        run(
            &mut session,
            &format!(
                "{}\nquietly reghdfe y x, absorb(id t)\n_estimates hold h\n{}",
                make(2),
                make(3)
            ),
        );
        let waits = |session: &StataSession| {
            let mut held = session.ado_spine().held_results();
            let results = held.next().expect("held results");
            let number = results.scalars.later().expect("e(ic) of the fit").1;
            !number.is_known()
        };
        assert!(waits(&session));
        session.let_go_of_old_data_above(0);
        assert!(!waits(&session));
        let numbers = ["a", "b", "c", "d"].map(|name| {
            let numbers = &session.stored_estimates[name].e_returns.scalars;
            numbers["ic"].clone()
        });
        assert!(numbers.iter().all(|number| *number == numbers[0]));
        assert!(matches!(numbers[0], StataScalar::Float(steps) if steps > 1.0));
    }

    /// Three fits, each to data of its own, 9,600 bytes.
    #[test]
    fn no_more_numbers_than_it_takes() {
        let mut session = StataSession::new(std::env::temp_dir());
        let fits = [("a", 0), ("b", 1), ("c", 2), ("a", 3)].map(|(name, first)| {
            format!(
                "{}\nquietly reghdfe y x, absorb(id t)\nestimates store {name}\n",
                make(first)
            )
        });
        let other = make(4);
        let outcome = session
            .run_script(&format!("{}{other}", fits[..3].concat()))
            .unwrap();
        assert_eq!(outcome.rc, 0, "{}", outcome.output);
        for (most, expected) in [(30_000, 0), (24_000, 1), (10_000, 2), (0, 3)] {
            session.let_go_of_old_data_above(most);
            let known = known(&session, &["a", "b", "c"]);
            let known = known.iter().filter(|known| **known).count();
            assert_eq!(known, expected, "{most}");
        }
        // A cancelled command does not go on with it.
        session.run_script(&format!("{}{other}", fits[3])).unwrap();
        session.cancel_token().cancel();
        session.let_go_of_old_data_above(0);
        assert_eq!(known(&session, &["a"]), [false]);
    }

    /// A panic does not turn the number into a missing value.
    #[test]
    fn work_that_panics_begins_anew() {
        struct Panics(AtomicUsize, StataDataset);
        impl LaterWork for Panics {
            fn run(&self) -> StataScalar {
                assert!(self.0.fetch_add(1, Ordering::Relaxed) > 0, "the first time");
                SEVEN
            }

            fn data(&self) -> &StataDataset {
                &self.1
            }
        }
        let work = Panics(AtomicUsize::new(0), StataDataset::new());
        let number = LaterNumber::new(Box::new(work));
        let read = || number.value().clone();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(read)).is_err());
        assert_eq!(read(), SEVEN);
    }

    #[test]
    fn equal_maps() {
        let ((map, runs), (other, _)) = (map(), map());
        let mut plain = ScalarMap::from(BTreeMap::from(other.clone()));
        assert!(!map.is_same_by(&other, StataScalar::eq));
        assert_eq!(runs.load(Ordering::Relaxed), 0);
        assert_eq!(map, other);
        assert_eq!(map, plain);
        plain.insert("m".to_string(), StataScalar::Float(8.0));
        assert_ne!(map, plain);
    }
}
