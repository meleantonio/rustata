//! Repetitions of a command, often a program of the user, on several threads: `simulate`,
//! `permute`, `bootstrap`, `jackknife`, `mi estimate`, `mi impute`.
//!
//! The results are those of one repetition after the other, to the last bit, or the threads are
//! not used. That a program keeps to itself cannot be told from its text, so it is watched
//! (`session::watch`):
//!
//! - The first run notes the random numbers it draws, how far it moves the numbers behind `sort`,
//!   and every command. Only the statements of [`plain`] may be in such a program: anything else
//!   ends the matter.
//! - That list does not have to be right. Whatever the command, a run that changes a file or
//!   anything else outside the session, or uses a part of the session that only one run at a time
//!   can have, is stopped at the place where that happens ([`crate::outside`], `session::held`).
//! - From the draws follow the random numbers that every repetition starts with. Each thread runs
//!   repetitions in its own copy of the session, all from the same state.
//! - A repetition counts only if the one before it ended with the random numbers that this one
//!   started with, and if it has read nothing that an earlier one had changed: no data, results or
//!   names from before that it had not replaced itself.
//! - At the first one that does not count the threads stop, and the session goes on from there as
//!   it always did, one by one. It turns to the threads again if many counted before.
//! - The session itself runs the last repetition once more, or as many as it takes to leave every
//!   name and result that the repetitions leave. It must find the same values again.

// The browser has one thread.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_variables))]

mod plain;

pub(super) use plain::{are_options_by_name, in_two};

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::dataset::StataDataset;
use crate::runtime::rng::Draws;
use crate::runtime::split_command_word;
use crate::session::watch::Trace;
use crate::session::{SessionError, StataSession};
use rustata_mata::sort_order::SortStream;

/// What was found out about a command while it ran once.
pub(crate) struct FirstRun {
    draws: Draws,
    /// The numbers behind `sort`, before and after.
    sorts: (SortStream, SortStream),
    trace: Trace,
    took: Duration,
    /// What it took to copy the session and to compare it afterwards.
    extra: Duration,
}

/// Calls `run`, which runs a command once, and notes what it does. `None`: repetitions of it cannot
/// go on beside each other.
pub(crate) fn watched_run<T>(
    session: &mut StataSession,
    run: impl FnOnce(&mut StataSession) -> T,
) -> (T, Option<FirstRun>) {
    #[cfg(not(target_arch = "wasm32"))]
    if session.processors() > 1 && !session.is_watched() && rayon::current_thread_index().is_none()
    {
        let watched = std::time::Instant::now();
        let base = session.copy_for_runs();
        let sorts = session.sort_stream();
        let mut random = session.rng_state();
        random.note_draws();
        session.set_rng_state(random);
        let mut took = Duration::ZERO;
        let (result, trace) = session.watched(&base, None, |session| {
            let started = std::time::Instant::now();
            let result = run(session);
            took = started.elapsed();
            result
        });
        let extra = watched.elapsed().saturating_sub(took);
        let mut random = session.rng_state();
        let draws = random.take_noted_draws();
        session.set_rng_state(random);
        let first = draws.map(|draws| FirstRun {
            draws,
            sorts: (sorts, session.sort_stream()),
            trace,
            took,
            extra,
        });
        return (result, first);
    }
    (run(session), None)
}

/// Changes the data before each repetition, as `permute` does.
#[derive(Clone, Copy)]
pub(crate) struct Prepare<'a> {
    pub change: &'a (dyn Fn(&mut StataSession) -> Result<(), SessionError> + Sync),
    /// The variables whose values it reads.
    pub reads: &'a [String],
}

/// Data of which runs on several threads take rows or copies. Both are quick, as they share the
/// columns.
pub(crate) struct SharedData(Mutex<StataDataset>);

impl SharedData {
    pub(crate) const fn new(data: StataDataset) -> Self {
        Self(Mutex::new(data))
    }

    fn data(&self) -> MutexGuard<'_, StataDataset> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn copy(&self) -> StataDataset {
        self.data().clone()
    }

    /// The columns are copied when the run reads them.
    pub(crate) fn rows(&self, rows: Vec<usize>) -> Result<StataDataset, SessionError> {
        self.data().select_rows_when_read(rows)
    }
}

/// Calls `prepare` and `run` until `found` has `count` results of `run`, in this order. `run` is told
/// how many there were before. `first` is a run of the same command before. An error ends the work;
/// `run` gives one only if nothing is to run after it.
pub(crate) fn repeat<T: Send + PartialEq>(
    session: &mut StataSession,
    first: Option<FirstRun>,
    count: usize,
    prepare: Option<Prepare<'_>>,
    run: impl Fn(&mut StataSession, usize) -> Result<T, SessionError> + Sync,
    found: &mut Vec<T>,
) -> Result<(), SessionError> {
    #[cfg(not(target_arch = "wasm32"))]
    threads::run_side_by_side(session, first, count, prepare, &run, found)?;
    while found.len() < count {
        if let Some(prepare) = prepare {
            (prepare.change)(session)?;
        }
        found.push(run(session, found.len())?);
    }
    Ok(())
}

/// [`repeat`] without a run before. One by one if `run` shows something.
pub(crate) fn repeat_all<T: Send + PartialEq>(
    session: &mut StataSession,
    count: usize,
    shows: bool,
    run: impl Fn(&mut StataSession, usize) -> Result<T, SessionError> + Sync,
    found: &mut Vec<T>,
) -> Result<(), SessionError> {
    let mut first = None;
    while !shows && first.is_none() && found.len() < count {
        // Only some of the first runs move the numbers behind `sort` in their search of `ml`.
        let searches = session.searches_left();
        let (result, watched) = watched_run(session, |session| run(session, found.len()));
        found.push(result?);
        if searches == session.searches_left() {
            first = watched;
            break;
        }
    }
    repeat(session, first, count, None, run, found)
}

/// Runs one command of a repetition that is watched.
pub(crate) fn watched_command<T>(
    session: &mut StataSession,
    command: &str,
    run: impl FnOnce(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    let (word, rest) = split_command_word(command);
    if !(plain::may_run(session, word, rest) || allows_all_commands()) {
        // On another thread the repetition ends here.
        session.refuse_watched()?;
    }
    // A command for one group of rows can mean less than it says.
    let for_all = session.by_group_context().is_none() && session.row_restriction().is_none();
    let result = if plain::runs_program(session, word) {
        // Its statements come here one by one.
        run(session)
    } else if for_all && plain::gives_up_the_data(word, rest) {
        session.giving_up_the_data(run)
    } else if plain::is_blind(word, rest) {
        session.not_reading_the_data(run)
    } else if for_all && let Some((reads, sets)) = plain::columns_of(session, word, rest) {
        session.with_known_columns((&reads, &sets), run)
    } else {
        run(session)
    };
    session.note_memory();
    result
}

/// Whether this is an estimator that finds its sample anew and does not read the one of a fit before.
pub(crate) fn finds_its_own_sample(session: &StataSession, command: &str) -> bool {
    let (word, rest) = split_command_word(command);
    plain::is_estimator(word)
        && !plain::runs_program(session, word)
        && !rest.trim_start().is_empty()
        && !rest.trim_start().starts_with(',')
        && !rest
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|word| word == "e")
}

/// Whether a statement may run without [`watched_command`], as those of loops do whose meaning is
/// kept.
pub(crate) fn may_run_directly(session: &StataSession, command: &str) -> bool {
    if !session.is_watched() {
        return true;
    }
    let (word, rest) = split_command_word(command);
    plain::may_run(session, word, rest) || allows_all_commands()
}

/// Tests leave out the list of commands, to see whether the session itself refuses what it has to.
#[cfg(test)]
fn allows_all_commands() -> bool {
    tests::ALL_COMMANDS.get()
}

#[cfg(not(test))]
const fn allows_all_commands() -> bool {
    false
}

#[cfg(not(target_arch = "wasm32"))]
mod threads {
    use std::collections::VecDeque;
    use std::ops::Range;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
    use std::time::{Duration, Instant};

    use super::{FirstRun, Prepare, watched_run};
    use crate::dataset::StataDataset;
    use crate::parallel::cached_pool;
    use crate::runtime::rng::StataRng;
    use crate::session::watch::{Left, Others, Trace};
    use crate::session::{SessionError, StataSession};
    use rustata_mata::sort_order::SortStream;

    /// The threads are not worth their start for less work than this.
    const LEAST_WORK: Duration = Duration::from_millis(20);

    /// Repetitions shorter than this can lose more time on waiting for each other, above all for the
    /// heap, than the threads save.
    const SHORT: Duration = Duration::from_millis(2);

    /// How long the threads may be slower than one of them alone.
    const SHORTEST_LOOK: Duration = Duration::from_millis(10);
    const LONGEST_LOOK: Duration = Duration::from_millis(200);

    /// What all copies of the session may take together beside the size of the data, in bytes.
    const MEMORY: usize = 256 << 20;

    /// How often to look how much memory the process has.
    const LOOK: Duration = Duration::from_millis(20);

    /// A repetition takes hardly more than this times what is known of it: its data and results.
    /// Every estimator has a work space of its own.
    const SPARE: usize = 8;

    /// The number behind `name` in a file of the system that counts in kB, in bytes. `None` if
    /// there is no such file, as on other systems than Linux.
    fn kilobytes(file: &str, name: &str) -> Option<usize> {
        let text = std::fs::read_to_string(file).ok()?;
        let number = text.lines().find_map(|line| line.strip_prefix(name))?;
        let number = number.split_whitespace().next()?.parse::<usize>().ok()?;
        number.checked_mul(1 << 10)
    }

    /// What the process takes now.
    fn own_memory() -> Option<usize> {
        kilobytes("/proc/self/status", "VmRSS:")
    }

    /// What all copies of the session may take together, in bytes.
    fn limit(session: &StataSession) -> usize {
        let data = session.dataset_unwatched().variables().iter();
        let data = data.fold(0usize, |all, column| all.saturating_add(column.bytes()));
        let limit = data.saturating_add(MEMORY);
        crate::heap::free_memory().map_or(limit, |free| limit.min(free / 4))
    }

    /// Says that something is over, also if it ends with a panic.
    struct Over<'a>(&'a AtomicBool);

    impl Drop for Over<'_> {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }

    /// The most that the process takes while `work` goes on, if the system tells.
    fn most_memory(work: impl FnOnce()) -> Option<usize> {
        let is_over = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let watcher = std::thread::Builder::new().spawn_scoped(scope, || {
                let mut most = own_memory();
                while !is_over.load(Relaxed) {
                    std::thread::park_timeout(Duration::from_millis(1));
                    most = most.max(own_memory());
                }
                most
            });
            let over = Over(&is_over);
            work();
            drop(over);
            let watcher = watcher.ok()?;
            watcher.thread().unpark();
            watcher.join().ok()?
        })
    }

    /// How many threads go on, so that their copies do not take too much memory together.
    ///
    /// If it is not certain that there is room for all, a few of them begin with one repetition
    /// each, then twice as many, as long as the memory of the process shows that they may.
    pub(super) struct Room {
        /// What all copies may take, in bytes.
        limit: usize,
        /// What is known of the needs of one repetition, and what it takes in truth.
        known: usize,
        copy: usize,
        pub(super) workers: usize,
        most: usize,
        pub(super) is_trial: bool,
        /// What the process took at the start, if the system tells.
        before: Option<usize>,
        looked: Instant,
    }

    impl Room {
        /// At most this many threads can have room.
        fn most(limit: usize, known: usize) -> usize {
            limit / (known / 4).max(1)
        }

        pub(super) fn new(limit: usize, known: usize, most: usize, before: Option<usize>) -> Self {
            let copy = known.saturating_mul(SPARE).max(1);
            let workers = (limit / copy).clamp(1, most.max(1));
            Self {
                limit,
                known,
                copy,
                workers,
                most,
                is_trial: workers < most && before.is_some(),
                before,
                looked: Instant::now(),
            }
        }

        /// Every thread has run one repetition, and the process took so much meanwhile.
        pub(super) fn go_on(&mut self, most: Option<usize>) {
            let (Some(before), Some(most)) = (self.before, most) else {
                self.is_trial = false;
                return;
            };
            // A bit more, since they also use memory that was free before.
            let copy = most.saturating_sub(before) / self.workers;
            self.copy = (copy + copy / 4).max(1);
            let more = self.most.min(2 * self.workers);
            self.workers = (self.limit / self.copy).clamp(1, more);
            self.is_trial = self.workers == more && more < self.most;
        }

        /// This much is known of the needs of a repetition that has ended.
        pub(super) fn note(&mut self, known: usize) {
            if known > self.known {
                let more = (known - self.known).saturating_mul(SPARE);
                self.copy = self.copy.saturating_add(more);
                self.known = known;
                self.workers = self.workers.min(self.limit / self.copy).max(1);
            }
        }

        /// Looks now and then whether it is more than was thought.
        fn check(&mut self) {
            if let Some(before) = self.before
                && self.workers > 1
                && self.looked.elapsed() >= LOOK
            {
                self.looked = Instant::now();
                if own_memory().is_some_and(|now| now.saturating_sub(before) > self.limit) {
                    self.workers = self.workers.div_ceil(2);
                }
            }
        }
    }

    fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn into_inner<T>(mutex: Mutex<T>) -> T {
        mutex.into_inner().unwrap_or_else(PoisonError::into_inner)
    }

    /// The numbers that a repetition starts or ends with.
    #[derive(Clone, PartialEq)]
    struct Streams {
        random: StataRng,
        sorts: SortStream,
    }

    impl Streams {
        fn of(session: &StataSession) -> Self {
            Self {
                random: session.rng_state(),
                sorts: session.sort_stream(),
            }
        }

        fn give_to(self, session: &StataSession) {
            session.set_rng_state(self.random);
            session.set_sort_stream(self.sorts);
        }
    }

    /// The state of the session before a repetition. The data are here if [`Prepare`] changes them.
    #[derive(Clone)]
    struct Before {
        streams: Streams,
        data: Option<StataDataset>,
    }

    impl Before {
        fn put_back(self, session: &mut StataSession) {
            self.streams.give_to(session);
            if let Some(data) = self.data {
                session.set_dataset(data);
            }
        }
    }

    /// The repetitions, and what is known about them.
    struct Job<'a, F> {
        first: FirstRun,
        /// How long a repetition takes when none runs beside it.
        alone: Duration,
        prepare: Option<Prepare<'a>>,
        run: &'a F,
    }

    /// What a thread needs for a repetition.
    struct Work {
        i: usize,
        start: Before,
        /// What the repetition should end with.
        end: Streams,
    }

    /// Whether the threads are worth it.
    struct Pace {
        alone: Duration,
        workers: usize,
        /// How long to look before it counts as slow.
        least: Duration,
        /// A time after every thread has got going, and the number of the repetition that began then.
        start: Option<(Instant, usize)>,
        is_slow: bool,
    }

    impl Pace {
        /// Repetition number `i` is about to begin.
        fn check(&mut self, i: usize) {
            let Some((time, first)) = self.start else {
                self.start = (i >= 2 * self.workers).then(|| (Instant::now(), i));
                return;
            };
            let (runs, took) = (i - first, time.elapsed());
            if runs >= 2 * self.workers && took >= self.least {
                let runs = u32::try_from(runs).unwrap_or(u32::MAX);
                // Less than a tenth is saved.
                self.is_slow =
                    took.saturating_mul(10) > self.alone.saturating_mul(runs).saturating_mul(9);
            }
        }
    }

    /// The work that is left. Only one thread at a time takes from it.
    struct Queue<'a> {
        session: &'a mut StataSession,
        next: usize,
        pace: Pace,
        room: &'a mut Room,
        /// The states before the last repetitions, each with its number.
        before: VecDeque<(usize, Before)>,
    }

    /// A repetition that has ended.
    struct Ended<T> {
        i: usize,
        result: Result<T, SessionError>,
        trace: Trace,
        /// The next repetition had the right start.
        as_expected: bool,
    }

    /// Runs repetitions on several threads as long as all goes well, and adds their results to
    /// `found`. The session is then as after the last of them.
    pub(super) fn run_side_by_side<T, F>(
        session: &mut StataSession,
        first: Option<FirstRun>,
        count: usize,
        prepare: Option<Prepare<'_>>,
        run: &F,
        found: &mut Vec<T>,
    ) -> Result<(), SessionError>
    where
        T: Send + PartialEq,
        F: Fn(&mut StataSession, usize) -> Result<T, SessionError> + Sync,
    {
        let Some(first) = first else {
            return Ok(());
        };
        let mut job = Job {
            alone: first.took,
            first,
            prepare,
            run,
        };
        if job.workers(session, count - found.len()) < 2 {
            return Ok(());
        }
        // The first run can do what no other does again, such as load a program or sort the data.
        if job.first.trace.would_disturb_the_next() {
            job.prepare(session)?;
            let (result, second) = watched_run(session, |session| run(session, found.len()));
            found.push(result?);
            match second {
                Some(second) if !second.trace.would_disturb_the_next() => job.first = second,
                _ => return Ok(()),
            }
        }
        job.alone = job.alone.min(job.first.took);
        #[cfg(test)]
        {
            let is_slow = super::tests::SLOW_THREADS.get();
            job.alone = if is_slow {
                Duration::ZERO
            } else {
                Duration::MAX
            };
        }
        // The first runs also read the program.
        for _ in 0..2 {
            if job.alone < SHORT && found.len() < count {
                job.prepare(session)?;
                let started = Instant::now();
                found.push(run(session, found.len())?);
                job.alone = job.alone.min(started.elapsed());
            }
        }
        let known = job.memory(session, &job.first.trace);
        let most = job.workers(session, count - found.len());
        let mut room = Room::new(limit(session), known, most, own_memory());
        #[cfg(test)]
        if super::tests::SLOW_START.get() {
            room = Room::new(known, known, most, Some(usize::MAX));
        }
        let mut at_most = usize::MAX;
        loop {
            let left = count - found.len();
            let workers = job.workers(session, left).min(at_most);
            let has_room = room.is_trial || room.workers > 1;
            let pool = cached_pool(session.processors()).filter(|_| workers > 1 && has_room);
            let Some(pool) = pool else {
                return Ok(());
            };
            let runs = found.len()..count;
            let (mut good, is_slow) = job.run_on(&pool, (workers, &mut room), session, runs)?;
            let enough = good.len() >= 2 * workers;
            found.append(&mut good);
            if !enough || found.len() == count {
                return Ok(());
            }
            if is_slow {
                // Other programs use the processors, too: fewer threads may get enough of them.
                at_most = if workers > 2 { (workers / 4).max(2) } else { 1 };
            }
            // One that needs its order now and then does not matter.
            job.prepare(session)?;
            found.push(run(session, found.len())?);
        }
    }

    fn times(time: Duration, n: usize) -> Duration {
        time.saturating_mul(u32::try_from(n).unwrap_or(u32::MAX))
    }

    impl<F> Job<'_, F> {
        /// How many of `count` repetitions may run at the same time.
        fn workers(&self, session: &StataSession, count: usize) -> usize {
            let room = Room::most(limit(session), self.memory(session, &self.first.trace));
            let workers = session.processors().min(count).min(room);
            let work = times(self.alone, count);
            // Two copies for each thread, then a comparison after each repetition.
            let extra = times(self.first.extra, 2 * workers + count / workers.max(1));
            let is_worth_it = work >= LEAST_WORK && extra <= work / 4;
            if is_worth_it || cfg!(test) {
                workers
            } else {
                1
            }
        }

        /// What is known of the memory that a thread needs for a repetition like this, in bytes.
        fn memory(&self, session: &StataSession, trace: &Trace) -> usize {
            // The data that `prepare` has changed are in the copy and in two of the states that the
            // queue keeps.
            let changed = self.prepare.map_or(0, |prepare| {
                let data = session.dataset_unwatched();
                let columns = prepare.reads.iter().filter_map(|name| data.variable(name));
                columns.map(|column| column.bytes()).sum()
            });
            trace.memory.saturating_add(changed.saturating_mul(3))
        }

        fn prepare(&self, session: &mut StataSession) -> Result<(), SessionError> {
            self.prepare
                .map_or(Ok(()), |prepare| (prepare.change)(session))
        }

        fn state(&self, session: &StataSession) -> Before {
            Before {
                streams: Streams::of(session),
                data: self.prepare.map(|_| session.dataset().clone()),
            }
        }

        /// Moves the session on as one more repetition would. Returns what the repetition starts
        /// with and the numbers that it should end with.
        fn pass_one(&self, session: &mut StataSession) -> Result<(Before, Streams), SessionError> {
            self.prepare(session)?;
            let start = self.state(session);
            let mut end = start.streams.clone();
            end.random.repeat_draws(&self.first.draws);
            end.sorts = end.sorts.moved_as(self.first.sorts.0, self.first.sorts.1);
            end.clone().give_to(session);
            Ok((start, end))
        }

        /// The results of the first of these `runs`, all of them if none needs its order. Also
        /// whether the threads have ended because they were not worth it.
        fn run_on<T>(
            &self,
            pool: &rayon::ThreadPool,
            (workers, room): (usize, &mut Room),
            session: &mut StataSession,
            runs: Range<usize>,
        ) -> Result<(Vec<T>, bool), SessionError>
        where
            T: Send + PartialEq,
            F: Fn(&mut StataSession, usize) -> Result<T, SessionError> + Sync,
        {
            let (done, count) = (runs.start, runs.len());
            let base = session.copy_for_runs();
            let begin = self.state(session);
            let copies = (0..workers).map(|_| Mutex::new(Some(base.clone())));
            let copies: Vec<_> = copies.collect();
            let others = Arc::new(Others::default());
            let ended = Mutex::new(Vec::with_capacity(count));
            let varabbrev = session.varabbrev();
            let term_rules = crate::estimation::factor::TermRules::of_this_thread();
            #[cfg(test)]
            let all_commands = super::allows_all_commands();
            let queue = Mutex::new(Queue {
                room,
                session,
                next: 0,
                pace: Pace {
                    alone: self.alone,
                    workers,
                    // A part of the work, so that little is lost. Other programs can take the
                    // processors away for a moment.
                    least: if cfg!(test) {
                        Duration::ZERO
                    } else {
                        (times(self.alone, count) / 20).clamp(SHORTEST_LOOK, LONGEST_LOOK)
                    },
                    start: None,
                    is_slow: false,
                },
                before: VecDeque::new(),
            });
            let next = |thread: usize| {
                let mut queue = lock(&queue);
                let i = queue.next;
                queue.room.check();
                let has_room = thread < queue.room.workers;
                if i == count || queue.pace.is_slow || others.has_stopped() || !has_room {
                    return None;
                }
                queue.pace.check(i);
                // Of the last repetitions of the threads, one is the last of all.
                if queue.before.len() == 2 * workers {
                    queue.before.pop_front();
                }
                queue.next += 1;
                let before = self.state(queue.session);
                queue.before.push_back((i, before));
                // The session meets an error again when it gets there.
                let work = self.pass_one(queue.session).map_err(|_| others.stop());
                let (start, end) = work.ok()?;
                Some(Work { i, start, end })
            };
            let run_all = |is_trial: bool, thread: usize| {
                let Some(mut base) = copies.get(thread).and_then(|copy| lock(copy).take()) else {
                    return;
                };
                crate::commands::set_thread_varabbrev(varabbrev);
                let _own = term_rules.take_over();
                let _absent = crate::runtime::ado_loader::absent::Run::begin();
                #[cfg(test)]
                super::tests::ALL_COMMANDS.set(all_commands);
                let mut copy = base.clone();
                while let Some(Work { i, start, end }) = next(thread) {
                    start.clone().put_back(&mut base);
                    start.put_back(&mut copy);
                    let run = Some((Arc::clone(&others), i));
                    let (result, mut trace) =
                        copy.watched(&base, run, |copy| (self.run)(copy, done + i));
                    if let Some(prepare) = self.prepare {
                        trace.note_columns_read(prepare.reads);
                    }
                    let as_expected = Streams::of(&copy) == end;
                    if !as_expected || trace.refused || result.is_err() {
                        others.stop();
                    }
                    others.add(i, &trace);
                    copy.go_back_to(&base, &trace);
                    let memory = self.memory(&base, &trace);
                    lock(&queue).room.note(memory);
                    lock(&ended).push(Ended {
                        i,
                        result,
                        trace,
                        as_expected,
                    });
                    if is_trial {
                        break;
                    }
                }
                if let Some(copy) = copies.get(thread) {
                    *lock(copy) = Some(base);
                }
            };
            let run_all = |is_trial| {
                pool.broadcast(|thread| run_all(is_trial, thread.index()));
            };
            while lock(&queue).room.is_trial && !others.has_stopped() {
                let most = most_memory(|| run_all(true));
                lock(&queue).room.go_on(most);
            }
            // One thread alone is no faster than the session.
            if lock(&queue).room.workers > 1 {
                run_all(false);
            }
            let queue = into_inner(queue);
            let is_slow = queue.pace.is_slow;
            let session = queue.session;
            if let Err(err) = session.check_cancelled() {
                begin.put_back(session);
                return Err(err);
            }

            let (good, changes) = those_that_count(into_inner(ended));
            // The session runs the last ones itself, and so leaves what they leave.
            let Some(last) = good.len().checked_sub(1) else {
                begin.put_back(session);
                return Ok((good, is_slow));
            };
            let from = changes.first_needed(last);
            let mut before = queue.before.into_iter();
            let before = before.find(|(i, _)| *i == from);
            let run_last = |session: &mut StataSession| {
                if let Some((_, before)) = before {
                    before.put_back(session);
                } else {
                    begin.clone().put_back(session);
                    for _ in 0..from {
                        self.pass_one(session)?;
                    }
                }
                for (i, expected) in good.iter().enumerate().skip(from) {
                    self.prepare(session)?;
                    if (self.run)(session, done + i)? != *expected {
                        return Ok(false);
                    }
                }
                Ok(true)
            };
            let result: Result<bool, SessionError> = run_last(session);
            if !matches!(result, Ok(true)) {
                // None of them has run, as far as the session can tell.
                session.put_back(base);
                begin.put_back(session);
                if let Err(err) = result
                    && err.is_interrupted()
                {
                    return Err(err);
                }
                // Something was missed: all of them once more, in their order.
                #[cfg(test)]
                super::tests::MISSED.set(true);
                return Ok((Vec::new(), is_slow));
            }
            #[cfg(test)]
            super::tests::COUNTED.set(super::tests::COUNTED.get() + good.len());
            Ok((good, is_slow))
        }
    }

    /// The results up to the first repetition that does not count, and what these have left.
    fn those_that_count<T>(mut ended: Vec<Ended<T>>) -> (Vec<T>, Left) {
        ended.sort_unstable_by_key(|ended| ended.i);
        let (mut good, mut changes) = (Vec::with_capacity(ended.len()), Left::default());
        for ended in ended {
            let Ok(result) = ended.result else { break };
            if ended.i != good.len()
                || ended.trace.refused
                || changes.was_read_by(ended.i, &ended.trace)
            {
                break;
            }
            changes.add(ended.i, &ended.trace);
            good.push(result);
            if !ended.as_expected {
                break;
            }
        }
        (good, changes)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashSet;

    use super::threads::Room;
    use super::{plain, watched_run};
    use crate::estimation::fixreg_bridge::make_ctx;
    use crate::runtime::{ExecCtx, execute_source, execute_statement};
    use crate::session::{CancelToken, SessionError, StataSession};

    thread_local! {
        /// The repetitions that other threads have run and that count.
        pub(super) static COUNTED: Cell<usize> = const { Cell::new(0) };
        /// Whether a repetition gave something else on another thread, although it seemed to count.
        pub(super) static MISSED: Cell<bool> = const { Cell::new(false) };
        /// Whether to begin as with large data, which then turn out to need no memory.
        pub(super) static SLOW_START: Cell<bool> = const { Cell::new(false) };
        /// Whether one thread alone seems to be faster than all others together.
        pub(super) static SLOW_THREADS: Cell<bool> = const { Cell::new(false) };
        /// Whether to run also what `plain` does not know.
        pub(super) static ALL_COMMANDS: Cell<bool> = const { Cell::new(false) };
    }

    const DATA: &str = "set seed 4\nset obs 60\ngenerate id = ceil(_n / 6)\n\
        bysort id: generate t = _n\ngenerate x = rnormal()\ngenerate z = x + rnormal()\n\
        generate g = 1 + mod(_n, 3)\ngenerate w = runiform() + 1\ngenerate y = x + z + rnormal()\n\
        generate d = y > rnormal()\ngenerate c = int(abs(y) * 2)\ngenerate str s = \"a\" + string(g)\n\
        label define g 1 one 2 two 3 three\nlabel values g g\nsave data, replace\n";

    fn session(folder: &tempfile::TempDir, threads: usize) -> StataSession {
        let mut session = StataSession::new(folder.path());
        session.set_processors(threads).unwrap();
        run(&mut session, DATA).unwrap();
        let other =
            "capture program drop helper\nprogram helper, rclass\nreturn scalar h = 7\nend\n";
        std::fs::write(folder.path().join("other.do"), other).unwrap();
        session
    }

    fn run(session: &mut StataSession, source: &str) -> Result<(), SessionError> {
        execute_source(session, "test.do", source, None).map(|_| ())
    }

    /// The names of all files with their contents, as they were written.
    fn files(folder: &std::path::Path, found: &mut Vec<(String, Vec<u8>)>) {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            let name = path.to_string_lossy().into_owned();
            if path.is_dir() {
                files(&path, found);
                found.push((name, Vec::new()));
            } else {
                found.push((name, std::fs::read(&path).unwrap()));
            }
        }
        found.sort_unstable();
    }

    /// Runs `command` with a program `mc` of these lines, and shows all that it leaves.
    fn all_that_is_left(before: &str, body: &str, command: &str, threads: usize) -> String {
        let folder = tempfile::tempdir().unwrap();
        let mut session = session(&folder, threads);
        COUNTED.set(0);
        let helper = "program helper, rclass\nreturn scalar h = _N + `1'\nend\n";
        let program = format!("{before}\n{helper}program mc, rclass\n{body}\nend\n");
        run(&mut session, &program).unwrap();
        let result = run(&mut session, command).map_err(|error| error.to_string());
        assert!(!MISSED.get(), "{command}\n{body}");
        let look = "display c(rngstate) c(sortseed)\ndescribe\nlist\nreturn list\nereturn list\n\
            sreturn list\nscalar list\nmacro list count FIRST RARE\nmatrix dir\nestimates dir\n\
            label list\nframe dir\nnotes\npwd\nforeach kind in scalars matrices globals {\n\
            local all : all `kind'\ndisplay \"`all'\"\n}\n\
            display \"`x[a]'\"\ndisplay _rc c(k) c(level) c(more) c(type)\n\
            capture noisily mata: total\ncapture noisily program list helper";
        run(&mut session, look).unwrap();
        let mut found = Vec::new();
        files(folder.path(), &mut found);
        let found = found.iter().map(|(name, bytes)| {
            let bytes = String::from_utf8_lossy(bytes);
            format!("{name}: {bytes}\n")
        });
        let found: String = found.collect();
        let folder = folder.path().to_string_lossy();
        format!("{result:?}\n{}{found}", session.output()).replace(&*folder, "")
    }

    const SIMULATED: &str = "simulate b = r(b), reps(30): mc";
    const CAPTURED: &str = "simulate b = r(b), reps(90): capture mc";
    const PERMUTED: &str = "permute x b = r(b), reps(30): mc";
    const DRAWN: &str = "bootstrap b = r(b), reps(30): mc";

    const MADE: &str =
        "drop _all\nset obs 40\ngenerate x = rnormal()\ngenerate y = x + rnormal()\n";
    const FITTED: &str = "regress y x\nreturn scalar b = _b[x]";

    #[test]
    fn programs_that_only_use_their_own_run_on_all_threads() {
        let cases = [
            (SIMULATED, format!("{MADE}{FITTED}")),
            (
                SIMULATED,
                format!("{MADE}sort y\nscalar low = y[1]\nglobal FIRST = low\n{FITTED}"),
            ),
            (SIMULATED, format!("clear\n{}{FITTED}", &MADE[10..])),
            (SIMULATED, format!("preserve\nbsample\n{FITTED}\nrestore")),
            (
                SIMULATED,
                format!(
                    "syntax [, Half]\npreserve\ntempvar e\ngenerate `e' = rnormal()\n\
                    replace y = x + `e'\nbysort g: generate k = _n\n{FITTED}"
                ),
            ),
            (
                SIMULATED,
                format!(
                    "{MADE}scalar sum = 0\nforeach v in x y {{\nsummarize `v'\n\
                    scalar sum = sum + r(mean)\n}}\nmatrix M = (sum, 1)\nhelper 1\n{FITTED}"
                ),
            ),
            (
                SIMULATED,
                format!("{MADE}if y[1] > 1 global RARE = y[1]\n{FITTED}"),
            ),
            (SIMULATED, format!("{MADE}if y[2] > 2 error 459\n{FITTED}")),
            (
                SIMULATED,
                format!(
                    "{MADE}generate id = ceil(_n / 4)\nbysort id: generate t = _n\n\
                    xtset id t\nxtreg y x, fe\ntest x\n{FITTED}"
                ),
            ),
            (SIMULATED, format!("replace y = x + rnormal()\n{FITTED}")),
            (
                SIMULATED,
                format!(
                    "{MADE}replace y = y + rchi2(3) + rgamma(.5, 2)\ngenerate k = rpoisson(40)\n\
                    generate two = rbinomial(1, .5)\n{FITTED}"
                ),
            ),
            (
                SIMULATED,
                "args a\ncapture drop new\ngenerate double new = 2 * x + z * rnormal()\n\
                    capture drop o\ngenerate o = new > 0\nlogit o z\nregress new x\n\
                    return scalar b = _b[x]"
                    .into(),
            ),
            (
                PERMUTED,
                format!("capture drop e\n{FITTED}\npredict e, residuals"),
            ),
            (PERMUTED, FITTED.to_string()),
            (
                PERMUTED,
                format!("tempvar e\ngenerate `e' = y - x\nsummarize `e'\n{FITTED}\ntest x"),
            ),
            (
                "permute g b = r(b), reps(30) strata(d): mc",
                "regress y i.g\nreturn scalar b = e(F)".into(),
            ),
        ];
        for (command, body) in cases {
            let expected = all_that_is_left("", &body, command, 1);
            assert_eq!(COUNTED.get(), 0);
            assert!(expected.starts_with("Ok"), "{expected}");
            assert_eq!(all_that_is_left("", &body, command, 4), expected, "{body}");
            assert!(COUNTED.get() >= 28, "{} of 30: {body}", COUNTED.get());
        }
    }

    /// What people do with a model or with the data before they look at one number.
    #[test]
    fn programs_with_more_commands_run_on_all_threads() {
        for body in [
            "logit d x i.g\nmargins, dydx(x)\nmatrix M = r(b)\nreturn scalar b = M[1, 1]",
            "probit d x i.g\nmargins g, at(x = (0 1)) post\nlincom 1._at#1.g - 2._at#1.g\n\
             return scalar b = r(estimate)",
            "regress y x z\nnlcom _b[x] / _b[z]\nmatrix M = r(b)\nreturn scalar b = M[1, 1]",
            "capture drop m sums\negen m = mean(y), by(g)\negen double sums = total(x)\n\
             summarize m\nreturn scalar b = r(Var) + sums[1]",
            "capture drop q\nxtile q = x, nq(4)\nsummarize y if q == 4\nscalar m = r(mean)\n_pctile y, p(10 90)\n\
             return scalar b = m - r(r1) / r(r2)",
            "preserve\ncollapse (mean) y x, by(g)\nregress y x\nreturn scalar b = _b[x]\nrestore",
            "levelsof g, local(all)\nscalar m = 0\nforeach k of local all {\nregress y x if g == `k'\n\
             scalar m = m + _b[x]\n}\nreturn scalar b = m",
            "tabulate d g, matcell(M)\nreturn scalar b = M[1, 1] / r(N)",
            "gsort g -y\nassert _N > 0\nconfirm variable y\ndisplay y[1]\n\
             local all : display %21x y[1]\nreturn scalar b = y[1]",
            "preserve\nkeep y x\ngenerate long k = _n\nrename (y x) (v1 v2)\n\
             reshape long v, i(k) j(which)\nregress v which\nreturn scalar b = _b[which]\nrestore",
            "ivreg2 y (x = z), robust\nscalar m = _b[x]\nheckman y x, select(d = x z) twostep\n\
             return scalar b = m + _b[x]",
        ] {
            let command = "bootstrap b = r(b), reps(30) nodrop: mc";
            let expected = all_that_is_left("", body, command, 1);
            assert!(expected.starts_with("Ok"), "{body}: {expected}");
            assert_eq!(all_that_is_left("", body, command, 4), expected, "{body}");
            assert!(COUNTED.get() >= 26, "{} of 30: {body}", COUNTED.get());
        }
    }

    #[test]
    fn samples_and_their_parts_run_on_all_threads() {
        let body = "syntax [if] [in]\nmarksample touse\ntempvar e\n\
            generate `e' = y - x if `touse'\nsummarize `e'\nscalar m = r(mean)\n\
            return scalar N = r(N)\nregress y x if `touse'\nreturn scalar b = _b[x]";
        // Each of its runs leaves another sample, which the next one could read.
        let own = "jackknife b = r(b): mc";
        let expected = all_that_is_left("", body, own, 1);
        assert_eq!(all_that_is_left("", body, own, 4), expected);
        for (command, least) in [
            ("bootstrap, reps(40): regress y x", 38),
            (
                "bootstrap r = (_b[x] / _b[z]) _se, reps(40): regress y x z",
                38,
            ),
            ("bootstrap m = r(mean), reps(40) strata(g): summarize y", 38),
            (
                "bootstrap m = r(p50), reps(40) size(30) double: summarize y, detail",
                38,
            ),
            // Here the first fits need their order.
            ("bootstrap, reps(40) cluster(id): logit d x", 36),
            (
                "bootstrap, reps(40) cluster(id) idcluster(new): regress y x i.g",
                38,
            ),
            ("bootstrap, reps(40): qreg y x", 38),
            ("bootstrap b = r(b), reps(40): mc", 38),
            ("bootstrap b = r(b), reps(40) strata(g) nodrop: mc", 38),
            ("bootstrap, reps(4) bca: regress y x", 58),
            ("regress y x, vce(bootstrap, reps(40))", 38),
            ("xtset id t\nxtreg y x, fe vce(bootstrap, reps(40))", 38),
            ("jackknife: regress y x if g < 3", 38),
            ("jackknife m = r(mean) s = r(sd), double: summarize y", 58),
            ("jackknife, cluster(id): regress y x z", 8),
            ("jackknife: logit d x i.g, vce(robust)", 58),
            // The condition is read once, before the runs.
            (
                "regress y x in 5/50\njackknife: regress y x if e(sample)",
                44,
            ),
            // The threads treat the terms as the session does.
            (
                "fvset base 3 g\nstepwise, pr(.99): regress y (2.g) x z, vce(bootstrap, reps(40))",
                38,
            ),
            (
                "version 14\nregress y 2.g i.g#c.x, vce(bootstrap, reps(40))",
                38,
            ),
        ] {
            let command = &format!("set seed 8\n{command}\nmatrix list e(V), format(%21x)");
            let expected = all_that_is_left("", body, command, 1);
            assert_eq!(COUNTED.get(), 0);
            assert!(expected.starts_with("Ok"), "{command}: {expected}");
            assert_eq!(all_that_is_left("", body, command, 4), expected);
            assert!(COUNTED.get() >= least, "{} {command}", COUNTED.get());
        }
        // They show something, or put the weights back.
        for command in [
            "bootstrap, reps(9) noisily: regress y x",
            "jackknife, noisily cluster(id): regress y x",
            "jackknife: regress y x [fw = g]",
            "bootstrap, reps(9): regress y x, beta",
        ] {
            let expected = all_that_is_left("", body, command, 1);
            assert_eq!(all_that_is_left("", body, command, 4), expected);
            assert_eq!(COUNTED.get(), 0, "{command}");
        }
    }

    #[test]
    fn fits_to_imputed_data_run_on_all_threads() {
        let impute = "generate gone = mod(_n, 7) == 0\nreplace x = . if gone\nreplace z = . if mod(_n, 17) == 0\n\
            mi set mlong\nmi register imputed x z\nmi impute regress x y if z < ., \
            add(24) rseed(3) force";
        let show = "matrix list e(V_mi), format(%21x)\nmatrix list e(B_mi), format(%21x)";
        for (change, command, least) in [
            ("", "regress y x z", 44),
            (
                "mi convert wide, clear",
                "logit d x i.g, vce(cluster id)",
                42,
            ),
            ("mi convert flong, clear", "mixed y x || id:", 42),
            ("mi xtset id t", "xtreg y x, fe", 44),
            ("", "quietly mean x, over(g)", 44),
            // Chains of draws, some of which take more uniforms than others.
            (
                "mi impute chained (regress) x (pmm, knn(3)) z = y, replace rseed(7)",
                "regress y x z",
                64,
            ),
            // One of the fits has other rows, or another term is left out.
            ("replace x = .a if _mi_m == 9 & _n > 90", "regress y x", 0),
            (
                "mi convert flong, clear\nreplace x = 1 if _mi_m == 9",
                "regress y x if gone",
                0,
            ),
        ] {
            let command = &format!("{impute}\n{change}\nmi estimate: {command}\n{show}");
            let expected = all_that_is_left("", FITTED, command, 1);
            assert_eq!(COUNTED.get(), 0);
            assert_eq!(least > 0, expected.starts_with("Ok"), "{expected}");
            assert_eq!(all_that_is_left("", FITTED, command, 4), expected);
            assert!(COUNTED.get() >= least, "{} {command}", COUNTED.get());
        }
    }

    #[test]
    fn a_slow_start_gives_the_same() {
        SLOW_START.set(true);
        let rare = "if y[1] > 1 global RARE = y[1]\nif y[2] > 1.5 error 459";
        let cases = [
            (SIMULATED, format!("{MADE}{FITTED}")),
            (SIMULATED, format!("{MADE}{rare}\n{FITTED}")),
            (CAPTURED, format!("replace y = x + rnormal()\n{FITTED}")),
            (PERMUTED, FITTED.to_string()),
        ];
        for (command, body) in cases {
            let expected = all_that_is_left("", &body, command, 1);
            let found = all_that_is_left("", &body, command, 8);
            assert_eq!(found, expected, "{command}\n{body}");
            assert!(COUNTED.get() >= 24, "{} {command}\n{body}", COUNTED.get());
        }
        need_their_order(
            true,
            &[
                "if y[1] > 1 scalar total = total + 1",
                "if y[1] > 1.5 matrix drop SUM",
            ],
        );
        SLOW_START.set(false);
    }

    #[test]
    fn slow_threads_give_way_to_fewer() {
        SLOW_THREADS.set(true);
        for (command, body) in [
            (SIMULATED, format!("{MADE}{FITTED}")),
            (PERMUTED, FITTED.to_string()),
        ] {
            let command = &command.replace(", reps(30)", ", reps(60)");
            assert!(command.contains("reps(60)"), "{command}");
            let expected = all_that_is_left("", &body, command, 1);
            // All threads for four of them each, then two for at least eight, and the rest alone.
            for (threads, least) in [(8, 40), (4, 24)] {
                let found = all_that_is_left("", &body, command, threads);
                assert_eq!(found, expected, "{threads} {command}");
                let counted = COUNTED.get();
                assert!(
                    (least..59).contains(&counted),
                    "{counted} {threads} {command}\n{body}"
                );
            }
        }
        SLOW_THREADS.set(false);
    }

    /// Compares one thread with four, with the list of commands in `plain` and without it. The
    /// programs make data of their own if `own`.
    fn need_their_order(own: bool, bodies: &[&str]) {
        let before = "scalar total = 0\nglobal count = 0\nmatrix SUM = (0, 0)\n\
            regress y i.g\nmatrix NOTED = e(b)\nregress y x\n\
            estimates store m\nmata: total = 0\nchar x[a] 0";
        let made = format!("{MADE}generate g = 1 + mod(_n, 2)\n");
        for body in bodies {
            let body = if own {
                format!("{made}{body}\n{FITTED}")
            } else {
                format!("{body}\n{FITTED}")
            };
            for command in [SIMULATED, CAPTURED, PERMUTED, DRAWN] {
                ALL_COMMANDS.set(false);
                let expected = all_that_is_left(before, &body, command, 1);
                for all_commands in [false, true] {
                    ALL_COMMANDS.set(all_commands);
                    let found = all_that_is_left(before, &body, command, 4);
                    assert_eq!(found, expected, "{all_commands} {command}\n{body}");
                }
            }
        }
    }

    #[test]
    fn programs_that_count_on_each_other_give_the_same() {
        need_their_order(
            true,
            &[
                "scalar total = total + y[1]",
                "if y[1] > 1 scalar total = total + 1",
                "global count = $count + 1",
                "matrix SUM[1, 1] = SUM[1, 1] + 1",
                "if \"$RARE\" != \"\" scalar seen = $RARE\nif y[1] > 1 global RARE = y[1]",
                "scalar before = _b[x]",
                "return scalar before = e(N)",
                // Only what the matrix remembers of its names changes.
                "local names : colnames NOTED\nif y[1] > 1 matrix colnames NOTED = `names'\n\
                    _ms_display, element(1) matrix(NOTED)\n\
                    if \"`r(note)'\" == \"(base)\" replace y = y + x",
                "set seed 5",
                "set sortseed 5",
                "generate k = rgamma(2, 1)",
                "if runiform() < .3 replace y = rnormal()",
                "generate byte m = regexm(\"a1\", \"([0-9])\")\nscalar m = real(regexs(1)) + $count",
                "set level `=80 + ceil(runiform() * 9)'",
                "set varabbrev off",
                "if y[1] > 1 exit 1",
                "constraint 1 x = `=y[1]'",
                "test x = 1, accumulate",
                "local a : all scalars\nscalar n`=ceil(y[1])' = wordcount(\"`a'\")",
                "sreturn local a `=y[1]'",
                "simulate m = r(mean), reps(3): summarize x\ngenerate y = m\ngenerate x = _n",
            ],
        );
    }

    #[test]
    fn programs_that_drop_and_make_names_give_the_same() {
        need_their_order(
            true,
            &[
                "if y[1] > 1 matrix drop SUM",
                "if y[1] > 1 scalar drop total",
                "if y[1] > 1 capture matrix drop SUM\nif _rc scalar total = 7",
                // The lists of names have the newest first.
                "if y[1] > 1 scalar one = 1\nif y[2] > 1 scalar two = 2",
                "if y[1] > 1 scalar one = \"a\"\nelse scalar one = 1\nif y[2] > 1 scalar two = 2",
                "if y[1] > 1 scalar one = substr(\"abc\", 1, 1 + (y[2] > 1))\nscalar two = \"b\"",
                "if y[1] > 1 {\ncapture scalar drop total\nscalar total = 1\n}\n\
                    if y[2] > 1 scalar two = 2\nif y[3] > 1 scalar total = 3",
                "if y[1] > 1 matrix total = (1, 2)\nif y[2] > 1 scalar total = 3",
                "if y[1] > 1 matrix one = (1, 2)\nif y[2] > 1 matrix SUM = (3, 4)",
                "if y[1] > 1 global one = 1\nif y[2] > 1 global count\nif y[3] > 1 global count 3",
            ],
        );
    }

    #[test]
    fn programs_that_leave_other_data_give_the_same() {
        need_their_order(
            false,
            &[
                "scalar before = r(mean)\nsummarize y",
                "replace y = y + rnormal()",
                "replace y = rnormal() if g == 1",
                "replace y if g == 1 = y + 1\nreplace g = 1 + (runiform() < .5)",
                "replace y in 1/9 = z\nreplace z = rnormal()",
                "generate k if g == 1 = y\nsummarize k\nscalar k = r(mean)\ndrop k\n\
                    replace g = 1 + (runiform() < .5)",
                "generate new = y\ndrop y\nrename new y\nreplace y = y + 1",
                "summarize y\nreplace y = r(mean) + rnormal()",
                "if y[1] > 1 replace x = rnormal()\nelse replace x = y + rnormal()",
                "capture drop new\ngenerate new = rnormal()\nreplace y = new",
                "capture generate once = 1\nscalar new = _rc",
                "drop in 1",
                "drop _all\nset obs `=_N + 1 + (runiform() < .5)'\nreturn scalar b = _N\nexit",
                "capture use nosuch, clear\nreplace y = y + rnormal()",
                "use data if y[1] > 0, clear\nreplace y = y + _N",
                "capture clear nosuch\nreplace y = y + 1",
                "sort g\nreplace x = _n",
                "bysort g: replace y = y[_n - 1] + rnormal()",
                "by id: summarize y\nreplace y = r(mean) + y",
                "version 17: bsample",
                "version 17: replace y = y + rnormal()",
                "label variable x \"`: variable label x'a\"",
                "char x[a] `= 1 + `x[a]''",
                "notes x: `=y[1]'",
                "format x %`=5 + ceil(runiform() * 9)'.2f",
                "label define g `=ceil(runiform() * 99)' \"n\", modify",
                "order y",
                "order x",
                "merge 1:1 id t using data, nogenerate\nreplace y = y + 1",
                "xtset id t\nreplace y = L.y + 1 if L.y < .\nreplace id = id + 1",
            ],
        );
    }

    #[test]
    fn programs_that_change_something_outside_give_the_same() {
        need_their_order(
            true,
            &[
                "mata: st_numscalar(\"rows\", st_nobs())",
                "mata: total = total + 1",
                "mata: total = st_data(1, \"y\")",
                "scalar kept = 1\ncapture mata: st_numscalar(\"kept\", total)\nclear mata",
                "capture frame create other\nframe other: set obs `=_N + 1'",
                "capture frame rename default main",
                "estimates store m, title(\"`=y[1]'\")",
                "estimates restore m",
                "estimates drop _all",
                "_estimates hold h, nullok\ncapture _estimates unhold h",
                "program drop helper",
                "quietly run other.do\nhelper 1\nscalar h = r(h)",
                "file open h using out.txt, write append text\nfile write h (y[1])\nfile close h",
                "noisily display \"shown\"",
                "postfile h v using out.dta, replace\npost h (y[1])\npostclose h",
                "save out, replace",
                "capture append using out\nsave out, replace\nkeep in 1/40",
                "outsheet y in 1/2 using out.txt, replace",
                "export delimited y in 1/2 using out.csv, replace",
                "label define new `=ceil(y[1])' \"n\"\nlabel save new using out.do, replace",
                "regress y x\nmargins\n_marg_save, saving(out, replace)",
                "display _newline \"`total'\" _continue\nnoisily tabulate g",
                "regress y x\nmargins, dydx(x) saving(out, replace)",
                "regress y x\nestimates save out, replace",
                "capture mkdir sub`=ceil(runiform() * 99)'",
                "capture mkdir sub\ncd sub",
                "capture erase data.dta",
                "copy data.dta sub`=ceil(runiform() * 9)'.dta, replace",
                "tempfile f\nsave `f'\nuse `f', clear",
                "sysdir set PLUS sub`=ceil(runiform() * 9)'",
                "log using out.log, replace name(a)\nlog close a\nerase out.log",
                "timer on 1\ntimer off 1\ntimer clear",
                "table g, statistic(mean y)\ncollect clear",
                "scatter y x, name(p, replace)\ngraph drop p",
                "matrix M = (1, 2)\nmatrix list M",
                "set more off\nset type double",
            ],
        );
    }

    /// The time does not go back from one repetition to the next.
    #[test]
    fn programs_that_look_at_the_clock_keep_their_order() {
        for clock in [
            "scalar at = now()",
            "scalar at = today()",
            "scalar at = c(current_time)",
            "local at = c(current_date)",
            "local at `c(current_time)'",
            "local at \"$S_TIME\"",
            "local at $S_DATE",
            "forvalues k = 1/2 {\nreplace x = x + 0 * now()\n}",
            "if clock(c(current_time), \"hms\") > . exit",
        ] {
            for all_commands in [false, true] {
                ALL_COMMANDS.set(all_commands);
                let body = format!("{MADE}{clock}\n{FITTED}");
                let left = all_that_is_left("", &body, SIMULATED, 4);
                assert!(left.starts_with("Ok"), "{clock}: {left}");
                assert_eq!(COUNTED.get(), 0, "{all_commands} {clock}");
            }
        }
    }

    /// The commands are silent, but what is computed from their results is not.
    #[test]
    fn output_is_on_or_off_as_in_the_session() {
        let body = format!("{MADE}if runiform() < .2 error 459\n{FITTED}");
        for command in [
            "simulate b = r(b) on = c(noisily), reps(40): mc",
            "quietly simulate b = r(b) on = c(noisily), reps(40): mc",
            "permute x b = r(b) on = (cond(r(b) > 0, c(noisily), 0)), reps(40): mc",
            "permute x b = r(b), reps(40) reject(r(b) < 0 & c(noisily) == 1): mc",
        ] {
            let expected = all_that_is_left("", &body, command, 1);
            assert!(expected.starts_with("Ok"), "{command}: {expected}");
            assert_eq!(
                all_that_is_left("", &body, command, 4),
                expected,
                "{command}"
            );
            assert!(COUNTED.get() > 0, "{command}");
        }
    }

    /// A loop keeps what its statements mean, but the list holds for them too.
    #[test]
    fn statements_of_loops_are_looked_up_as_well() {
        for (line, counts) in [
            ("regress y x", true),
            ("summarize `v', detail", true),
            ("regress y x, beta", false),
            ("regress y `v', beta", false),
            ("_regress y x", false),
            ("summarize x, format", false),
            ("summarize `v', format", false),
        ] {
            let body = format!("{MADE}foreach v in x y {{\n{line}\n}}\n{FITTED}");
            let expected = all_that_is_left("", &body, SIMULATED, 1);
            assert_eq!(
                all_that_is_left("", &body, SIMULATED, 4),
                expected,
                "{line}"
            );
            assert_eq!(COUNTED.get() > 0, counts, "{line}");
        }
    }

    #[test]
    fn a_cancellation_ends_all_threads() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = session(&folder, 4);
        let program = "program mc, rclass\ndrop _all\nset obs 50\ngenerate x = rnormal()\n\
            summarize x\nreturn scalar b = r(mean)\nend\n";
        run(&mut session, program).unwrap();
        let token = session.cancel_token().clone();
        let cancels = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            token.cancel();
        });
        let result = run(&mut session, "simulate b = r(b), reps(10000000): mc");
        assert!(result.is_err_and(|error| error.is_interrupted()));
        cancels.join().unwrap();
    }

    #[test]
    fn a_break_in_jackknife_keeps_the_fit_of_all_rows() {
        let fit = "reghdfe y x if id > 2, absorb(id)";
        let left = "count if e(sample)\ndisplay e(N) \" \" e(cmd) \" \" _b[x]";
        for threads in [1, 4] {
            let folder = tempfile::tempdir().unwrap();
            let mut session = session(&folder, threads);
            let mut after = |command: &str, token: &CancelToken| {
                session.set_cancel_token(token.clone());
                session.take_output();
                let result = run(&mut session, &format!("quietly {command}"));
                token.reset();
                session.take_output();
                run(&mut session, left).unwrap();
                (result, session.take_output())
            };
            let token = CancelToken::new();
            let (result, expected) = after(fit, &token);
            result.unwrap();
            assert!(expected.contains("48"), "{expected}");
            // Far behind the fit of all rows, and far before the last of the 48 others.
            let token = CancelToken::cancelling_after_solver_polls(20 * token.solver_polls());
            let (result, found) = after(&format!("jackknife _b, nodots: {fit}"), &token);
            assert!(result.is_err_and(|error| error.is_interrupted()));
            assert_eq!(found, expected, "{threads}");
        }
    }

    #[test]
    fn a_break_leaves_what_runs_in_their_order_can_leave() {
        let look = "return list\ncapture noisily count if e(sample)\ndisplay e(N) \" \" e(cmd)\n\
            capture noisily display %21x _b[x]";
        let next = "display c(rngstate) \" \" c(sortseed)";
        let program = "program mc, eclass\nsort z\nreghdfe y x, absorb(id)\nend\n";
        for command in ["reghdfe y x, absorb(id)", "mc"] {
            // What a break at one of the solver's polls leaves, the random numbers that come next,
            // and how many polls there are.
            let broken = |threads: usize, repetitions: usize, poll: u64| {
                let folder = tempfile::tempdir().unwrap();
                let mut session = session(&folder, threads);
                run(&mut session, program).unwrap();
                COUNTED.set(0);
                let token = CancelToken::cancelling_after_solver_polls(poll);
                session.set_cancel_token(token.clone());
                let bootstrap = format!("bootstrap _b, reps({repetitions}) seed(3) nodots");
                let result = run(&mut session, &format!("quietly {bootstrap}: {command}"));
                assert_eq!(result.is_err(), poll > 0, "{command}: {poll}");
                assert!(result.is_ok() || token.is_cancelled());
                let polls = token.solver_polls();
                token.reset();
                session.take_output();
                run(&mut session, look).unwrap();
                let left = session.take_output();
                run(&mut session, next).unwrap();
                (left, session.take_output(), polls)
            };
            let (complete, end, polls) = broken(1, 12, 0);
            let (mut possible, mut numbers) = (Vec::new(), Vec::new());
            for poll in 1..=polls {
                let (left, next, _) = broken(1, 12, poll);
                possible.push(left);
                numbers.push(next);
            }
            // Several threads go back to the beginning of a repetition. The second one begins after
            // these steps, the others where a `bootstrap` with fewer ends.
            let folder = tempfile::tempdir().unwrap();
            let mut session = session(&folder, 1);
            run(&mut session, program).unwrap();
            let one = format!("set seed 3\n{command}\nbsample\n{command}");
            run(&mut session, &one).unwrap();
            session.take_output();
            run(&mut session, next).unwrap();
            numbers.push(session.take_output());
            numbers.extend((2..12).map(|repetitions| broken(1, repetitions, 0).1));
            let (found, found_end, all_polls) = broken(4, 12, 0);
            assert_eq!((found, found_end), (complete, end));
            assert!(COUNTED.get() > 0 && all_polls > polls, "{command}");
            // The last of them belong to the run that the session does once more.
            for poll in (1..=all_polls).rev().step_by(3).chain([all_polls - 1]) {
                let (left, next, _) = broken(4, 12, poll);
                assert!(possible.contains(&left), "{command}, {poll}:\n{left}");
                assert!(numbers.contains(&next), "{command}, {poll}: {next}");
            }
        }
    }

    #[test]
    fn a_solver_on_a_thread_of_the_pool_starts_no_others() {
        let token = CancelToken::new();
        let threads = || make_ctx(&token, 8).threads;
        assert_eq!(threads(), 8);
        assert_eq!(crate::parallel::try_run_in_pool(2, threads), Some(1));
    }

    #[test]
    fn large_copies_run_on_fewer_threads() {
        let folder = tempfile::tempdir().unwrap();
        let mut session = session(&folder, 2);
        let mut memory = |body: &str| {
            let program = format!("capture program drop mc\nprogram mc\n{body}\nend");
            run(&mut session, &program).unwrap();
            let (_, first) = watched_run(&mut session, |session| run(session, "quietly mc"));
            first.unwrap().trace.memory
        };
        // 60 rows. A text counts with its length, and data that all share do not count.
        let small = memory("summarize y");
        assert!(small < 9_000, "{small}");
        assert!(memory("generate k = 1") >= small + 60 * 8);
        assert!(memory("generate strL l = 5000 * \"a\"") >= small + 60 * 5000);
        assert!(memory("replace s = 900 * \"a\"") >= small + 60 * 900);
        assert!(memory("preserve\nreplace s = 900 * \"a\"\nkeep s in 1") >= small + 60 * 900);
        // Also of a loop that keeps what its statements mean.
        let in_loop = "preserve\nforvalues k = 1/1 {\nreplace g = 1.5 * g\ndrop g\n}\nrestore";
        assert!(memory(in_loop) > small + 60 * 4);

        const MB: usize = 1 << 20;
        let mut room = Room::new(256 * MB, MB, 32, Some(0));
        assert!(room.workers == 32 && !room.is_trial);
        // Later ones need much more than the first.
        room.note(9 * MB);
        assert_eq!(room.workers, 256 / (8 + 64));

        // Each of them takes 60 MB, as is seen.
        let mut room = Room::new(256 * MB, 20 * MB, 32, Some(100 * MB));
        let mut seen = Vec::new();
        while room.is_trial {
            seen.push(room.workers);
            room.go_on(Some((100 + 60 * room.workers) * MB));
        }
        assert_eq!((seen, room.workers), (vec![1, 2], 3));
        // They take next to nothing.
        let mut room = Room::new(256 * MB, 20 * MB, 6, Some(100 * MB));
        while room.is_trial {
            room.go_on(Some(101 * MB));
        }
        assert_eq!(room.workers, 6);
        // The system does not tell.
        let room = Room::new(256 * MB, 10 * MB, 32, None);
        assert!(room.workers == 3 && !room.is_trial);
    }

    /// One or more lines for each command in `plain`, with `@` between them.
    const EXAMPLES: &str = "\
        if 1 scalar q = 1\nelse scalar q = 2@foreach v in y x {\nsummarize `v'\n}@\
        forvalues i = 1/2 {\nif `i' == 1 continue\n}@while _N > 99 {\n}@exit@error 9@\
        version 17@args a b@syntax [anything] [, Level(real 5)]@tempvar v\ngenerate `v' = 1@\
        syntax [anything] [if]\nmarksample k\nmarkout `k' y@count if y == 1@\
        tempname s\nscalar `s' = 1@local k = 3@global K = 3@scalar q = y[1]@matrix M = (1, 2)@\
        return scalar q = 1@matrix b = J(1, 1, 2)\nmatrix V = b\nereturn post b V@\
        ereturn clear@clear@drop x@keep y@set obs 99@generate k = 1@replace y = 1@sort y@\
        bysort g: generate k = _n@expand 2@xtset id t@preserve\nrestore@preserve\ndrop y@\
        bsample@summarize y, detail@by id: summarize y@regress y x@regress y x, vce(cluster g)@\
        areg y x, absorb(g)@reghdfe y x, absorb(g)@xtset id t\nxtreg y x, fe@\
        xtset id t\nxtreg y x, re@ivregress 2sls y (x = z)@logit d x@probit d x@poisson c x@\
        logistic d x@cloglog d x@ologit g x@oprobit g x@nbreg c x@mlogit g x@\
        glm d x, family(binomial) link(logit)@qreg y x@mean y, over(g)@\
        tobit y x, ll(0)@clogit d x, group(g)@stcox x@ppmlhdfe c x, absorb(g)@mixed y x || id:@\
        correlate y x@\
        ttest y == 0@ttest y, by(d)@regress y x\ntest x@regress y x\nlincom x@\
        capture drop k\nregress y x\npredict k, residuals@capture drop k\nlogit d x\npredict k@tempname M\nmatrix `M' = I(3)@\
        logit d x i.g\nmargins@logit d x i.g\nmargins g, dydx(x) at(z = (0 1)) post@\
        regress y x z\nnlcom _b[x] / _b[z], post@regress y x z\ntestparm x z, equal@\
        egen k = mean(y), by(g)@egen k = group(g d)@xtile k = y, nq(4)@_pctile y, p(10 90)@\
        centile y, centile(90)@tabulate g, generate(k)@tabulate g d, matcell(M) chi2@\
        levelsof g, local(k)@gsort g -y@collapse (mean) y (sd) x, by(g)@contract g d, freq(k)@\
        keep id t y\nreshape wide y, i(id) j(t)@keep id t y\nreshape wide y, i(id) j(t)\nreshape long@\
        rename y k@order y, last@recode g (1 2 = 0), generate(k)@duplicates drop g, force@\
        duplicates tag g, generate(k)@assert y < 99@confirm variable y@display y[1]@\
        local k : display %9.2f y[1]@local k : type y@local k : variable label y@\
        local k : value label g@local k : label g 1@local k : format y@\
        esize twosample y, by(d)@drawnorm u v, n(60) clear@\
        ranksum y, by(d)@signrank y = x@prtest d = .5@generate k = x > 0\nprtest d, by(k)@sdtest y, by(d)@\
        pwcorr y x, obs@spearman y x@tabstat y x, statistics(mean sd) by(g) save@\
        ivreg2 y (x = z), robust@ivreghdfe y (x = z), absorb(g)@xtset id t\nxtivreg y (x = z), fe@\
        xtset id t\nxtlogit d x, fe@xtset id t\nxtpoisson c x, fe@\
        generate k = _n\ntsset k\nnewey y x, lag(2)@sureg (y x) (z x)@\
        heckman y x, select(d = x z) twostep@heckman y x, select(d = x z)@ivprobit d (x = z)@\
        generate k = z > 0\nbiprobit (d = x) (k = x)@truncreg w x, ll(0)@\
        generate k = y + 1\nintreg y k x@generate k = d / 2\nfracreg logit k x@\
        zip c x, inflate(z)@zinb c x, inflate(z)";

    /// They do nothing that a repetition may not: neither one of them nor what the engine does to
    /// run them uses a part of the session that is not for repetitions.
    #[test]
    fn the_commands_need_nothing_that_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let fresh = session(&folder, 2);
        let ctx = ExecCtx {
            source_name: "test.do",
            depth: 0,
            loop_depth: 0,
        };
        for example in EXAMPLES.split('@') {
            let mut session = fresh.clone();
            if example.starts_with("stcox") {
                run(&mut session, "stset w, failure(d)").unwrap();
            }
            let program = format!("program mc, rclass\n{example}\nend\nquietly mc 1");
            run(&mut session, &program).ok();
            let (_, first) = watched_run(&mut session, |session| {
                execute_statement(session, ctx, 1, "quietly mc 1").ok();
            });
            let parts = session.touched_parts();
            assert!(
                first.is_some_and(|first| !first.trace.refused),
                "{example} {parts:?}"
            );
        }
        let words = EXAMPLES.split(['@', '\n', ' ', ',']);
        let words: HashSet<&str> = words.collect();
        for (command, _) in plain::COMMANDS {
            let command = command.replace('*', "");
            assert!(words.contains(command.as_str()), "no example of {command}");
        }
    }
}
