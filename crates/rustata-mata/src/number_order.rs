//! Puts the steps of [`crate::number_loops`] into the order in which they run.
//!
//! A loop tests its condition at the end of a pass here, together with the count of its variable,
//! and not after a jump back to its start. Before the first pass of an innermost loop there is a
//! step that makes many passes at once, if [`crate::number_blocks`] can read them. So is there for a
//! loop with [`inner_loops`] that are short.

mod inner_loops;

#[cfg(any(test, debug_assertions))]
pub(crate) mod checks;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::number_blocks::{BLOCK, BlockEnd, Blocks, Memory, Met};
use crate::number_loops::{Call, Compare, Do, Holds, PASSES_PER_LOOK, Place, Stop, Surroundings};
use crate::value::MataReal;
use inner_loops::Known;
pub(crate) use inner_loops::Now;

/// The most steps of a condition that are written a second time, for the end of a pass.
const MOST_STEPS_OF_TEST: usize = 6;

/// A block with fewer steps than this in all of its passes is not worth its start.
const FEWEST_STEPS: f64 = 100.0;

/// The fewest passes of a block, however many steps they have. A loop that counts its passes needs
/// more to start with one, see [`Blocks::fewest_passes`].
const FEWEST_PASSES: f64 = 8.0;

/// The fewest passes that a block tries to make. Fewer passes between writing a cell and reading it
/// are left to the steps.
const FEWEST_TO_TRY: usize = 12;

/// The passes before the first block of a loop that may end at any time.
const FIRST_PAUSE: u32 = 16;

/// The longest pause after blocks that had to stop early.
const LONGEST_PAUSE: u32 = 1024;

/// The passes that blocks have to make between two pauses, if it was a meeting that ended them.
const FEWEST_BETWEEN_PAUSES: u64 = 64;

/// The most blocks of one length before a longer one is tried.
const MOST_BEFORE_TRY: u8 = 64;

/// The most passes that a loop expects to make until a condition ends a block.
const LONGEST_WAY: u64 = 1024;

/// A loop whose blocks have stopped early this often starts with [`LONGEST_PAUSE`].
const MOST_FAILURES: u8 = 8;

/// A loop that can make passes in blocks.
#[derive(Debug)]
pub(crate) struct BlockLoop {
    pub(crate) blocks: Blocks,
    /// The step at which the loop tests its condition for the first time.
    pub(crate) start: u32,
    /// The condition is a comparison before the pass.
    has_test: bool,
    /// Where the loop stops for the Break key.
    pub(crate) exit: u16,
    count: Option<Count>,
    /// Blocks start if at least so many passes are left.
    fewest: f64,
    /// A block that had to stop after fewer passes was not worth it.
    enough: f64,
    /// The passes of inner loops in each pass, if there are such loops.
    pub(crate) copies: Option<u32>,
    /// What decides how many these are.
    known: Vec<Known>,
    /// How often in a row a block made too few passes.
    failures: AtomicU8,
    /// The [`Pace`] for the next run, if a block can end early.
    pace: AtomicU64,
}

/// The variable, its limit and the change per pass of a loop that ends with a comparison.
#[derive(Debug, Clone, Copy)]
struct Count {
    place: Place,
    limit: Place,
    by: f64,
    /// One if there is a pass for the limit itself.
    last: f64,
}

impl Count {
    fn passes_left(&self, variable: MataReal, limit: MataReal) -> f64 {
        (limit.to_stata_double() - variable.to_stata_double()) / self.by + self.last
    }
}

/// How long a loop makes its passes with the steps before the next block.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Wait {
    /// The passes of the run before that.
    pub(crate) until: u64,
    pause: u32,
    /// The passes that blocks have made, and calls of functions for passes that did not count.
    made: u64,
    for_nothing: u64,
}

impl Wait {
    /// Whether blocks may go on to call functions for passes that may not count. Such a function
    /// takes as long as in the steps.
    fn has_little_for_nothing(&self) -> bool {
        self.for_nothing <= self.made / 8
    }
}

/// How many passes a block tries to make.
///
/// All later passes were made for nothing if one reads a cell that an earlier one of the block has
/// written, or if it changes a variable under a condition that the later ones need. After the first,
/// the next blocks are as short. A longer one is tried now and then, and more and more seldom as long
/// as that fails. After the second, there are often about as many passes until the next one.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pace {
    passes: u8,
    /// Blocks before a longer one is tried, now and after the last failure.
    left: u8,
    rest: u8,
    /// The passes until a condition ends a block, or 0 if nobody knows.
    way: u16,
}

impl Pace {
    fn of(passes: usize) -> Self {
        Self {
            passes: passes as u8,
            left: 1,
            rest: 1,
            way: 0,
        }
    }

    fn pack(self) -> u64 {
        let [low, high] = self.way.to_le_bytes();
        u64::from_le_bytes([self.passes, self.left, self.rest, low, high, 0, 0, 0])
    }

    fn unpack(packed: u64) -> Self {
        let [passes, left, rest, low, high, ..] = packed.to_le_bytes();
        Self {
            passes,
            left,
            rest,
            way: u16::from_le_bytes([low, high]),
        }
    }

    /// A block made all passes that it tried, and there were `made` since the last condition.
    fn has_made_all(&mut self, made: u64) {
        self.left = self.left.saturating_sub(1);
        if self.left == 0 {
            let rest = u64::from(self.way).saturating_sub(made) as usize;
            let next = if rest > 0 {
                rest.max(FEWEST_TO_TRY)
            } else {
                2 * self.passes as usize
            };
            self.passes = next.min(BLOCK) as u8;
            self.left = 1;
        }
        if self.passes as usize == BLOCK {
            self.rest = 1;
        }
    }

    fn has_met(&mut self, met: Met, count: usize) {
        self.passes = count as u8;
        self.rest = match met {
            Met::Always => MOST_BEFORE_TRY,
            Met::Sometimes => self.rest.saturating_mul(2).min(MOST_BEFORE_TRY),
        };
        self.left = self.rest;
    }

    /// A condition ended a block after `made` passes. `None` if it was the end of a loop that counts
    /// its passes, which says nothing about the next one.
    fn has_stopped(&mut self, made: Option<u64>) {
        let more = |passes: u64| passes + passes / 8 + 1;
        if let Some(made) = made {
            let way = match self.way {
                0 => more(made),
                way => more(made).min(more(way.into())),
            };
            self.way = way.clamp(FEWEST_TO_TRY as u64, LONGEST_WAY) as u16;
        }
        if self.way > 0 {
            let next = self.way.min(BLOCK as u16) as u8;
            let has_met = self.left > 1;
            self.passes = if has_met { next.min(self.passes) } else { next };
        }
    }
}

/// What [`BlockLoop::run`] has done.
pub(crate) enum Made {
    Nothing,
    /// The inner loops make more passes or fewer than were written out.
    OtherInnerPasses,
    Passes,
    /// Somebody pressed the Break key.
    UntilBreak,
}

impl BlockLoop {
    pub(crate) fn first_wait(&self) -> Wait {
        let passes = if self.failures.load(Ordering::Relaxed) >= MOST_FAILURES {
            LONGEST_PAUSE
        } else if self.count.is_none() || self.blocks.can_stop {
            FIRST_PAUSE
        } else {
            0
        };
        Wait {
            until: self.with_copies(passes),
            ..Wait::default()
        }
    }

    /// So many passes, together with those of inner loops.
    fn with_copies(&self, passes: u32) -> u64 {
        u64::from(passes) * u64::from(self.copies.unwrap_or(0) + 1)
    }

    #[inline]
    pub(crate) fn is_worth_it(&self, numbers: &[MataReal]) -> bool {
        (self.passes_left(numbers)).is_none_or(|left| left >= self.fewest)
    }

    #[inline]
    fn passes_left(&self, numbers: &[MataReal]) -> Option<f64> {
        let at = |place: Place| numbers[place as usize];
        (self.count).map(|count| count.passes_left(at(count.place), at(count.limit)))
    }

    /// Make as many passes as possible in blocks. They start where the condition of the loop is
    /// tested, and so do the steps after them.
    #[inline(never)]
    pub(crate) fn run(
        &self,
        wait: &mut Wait,
        numbers: &mut [MataReal],
        around: &mut Surroundings<'_>,
        memory: &mut Memory,
        stop: &mut Stop,
        is_interrupted: &dyn Fn() -> bool,
    ) -> Made {
        let now = Now { numbers, around };
        if !self.known.iter().all(|known| known.is_the_same(now)) {
            // That may be so until the loop ends. Each of its passes counts at least once.
            let left = self.passes_left(numbers).unwrap_or(LONGEST_PAUSE.into());
            wait.until = stop.passes.saturating_add(left as u64);
            #[cfg(test)]
            tests::OTHER_INNER_PASSES.set(tests::OTHER_INNER_PASSES.get() + 1);
            return Made::OtherInnerPasses;
        }
        let mut made = 0;
        let keeps_pace = self.blocks.can_stop || self.blocks.can_meet();
        let old_pace = self.pace.load(Ordering::Relaxed);
        let mut pace = if keeps_pace {
            Pace::unpack(old_pace)
        } else {
            Pace::of(BLOCK)
        };
        let end = loop {
            let most = pace.passes as usize;
            let end = self.blocks.run(most, numbers, around, memory, stop);
            let looks = stop.passes / PASSES_PER_LOOK;
            made += end.count as u64;
            stop.passes += (end.count + end.inner) as u64;
            wait.made += end.count as u64;
            wait.for_nothing += end.calls.saturating_sub(end.count) as u64;
            #[cfg(test)]
            {
                let passes = (end.count + end.inner) as u64;
                tests::PASSES_IN_BLOCKS.set(tests::PASSES_IN_BLOCKS.get() + passes);
                tests::PASSES_TRIED.set(tests::PASSES_TRIED.get() + most as u64);
                tests::CALLS.set(tests::CALLS.get() + end.calls as u64);
            }
            if stop.passes / PASSES_PER_LOOK > looks && is_interrupted() {
                #[cfg(test)]
                tests::BREAKS_IN_BLOCKS.set(tests::BREAKS_IN_BLOCKS.get() + 1);
                return Made::UntilBreak;
            }
            match end.met {
                None if end.count == most => pace.has_made_all(made),
                Some(met)
                    if end.count >= FEWEST_TO_TRY
                        && (met == Met::Always || wait.has_little_for_nothing()) =>
                {
                    pace.has_met(met, end.count);
                }
                _ => break end,
            }
        };
        if end.met.is_some() {
            pace = Pace {
                way: pace.way,
                ..Pace::of(FEWEST_TO_TRY)
            };
        } else if self.blocks.can_stop {
            let is_known = end.is_end && self.count.is_some();
            pace.has_stopped((!is_known).then_some(made));
        }
        // Other threads read this, too.
        if keeps_pace && pace.pack() != old_pace {
            self.pace.store(pace.pack(), Ordering::Relaxed);
        }
        self.has_made(made, end, wait);
        wait.until += stop.passes;
        if made == 0 {
            Made::Nothing
        } else {
            Made::Passes
        }
    }

    /// Set the pause after blocks with so many passes.
    fn has_made(&self, passes: u64, end: BlockEnd, wait: &mut Wait) {
        let is_enough = match end.met {
            Some(_) => passes >= FEWEST_BETWEEN_PAUSES,
            None => passes as f64 >= self.enough,
        };
        if is_enough && wait.has_little_for_nothing() {
            // The steps make the pass that ended the block.
            let has_ended = end.is_end && self.has_test;
            wait.until = u64::from(!has_ended);
            wait.pause = 0;
            if self.failures.load(Ordering::Relaxed) > 0 {
                self.failures.store(0, Ordering::Relaxed);
            }
            return;
        }
        let failures = if end.met == Some(Met::Always) {
            wait.pause = LONGEST_PAUSE;
            MOST_FAILURES
        } else {
            wait.pause = (2 * wait.pause).clamp(FIRST_PAUSE, LONGEST_PAUSE);
            self.failures.load(Ordering::Relaxed).saturating_add(1)
        };
        wait.until = self.with_copies(wait.pause);
        self.failures.store(failures, Ordering::Relaxed);
    }
}

/// The steps of a loop: where it starts, where it leads back, and its test at the start.
#[derive(Debug, Clone, Copy)]
struct Loop {
    first: usize,
    last: usize,
    test: Option<usize>,
    /// A `goto` leads from outside to a step behind the first. Such a pass has not run the steps at
    /// the start of the loop, so all of them stay where they are.
    is_entered: bool,
}

#[derive(Debug, Default)]
pub(crate) struct Ordered {
    pub(crate) steps: Vec<Do>,
    /// The same steps, but no pass of the outermost loop comes to its [`Do::Blocks`]: for the rest of
    /// a run after [`Made::OtherInnerPasses`]. Empty if no pass but the first comes there anyway.
    pub(crate) past_blocks: Vec<Do>,
    pub(crate) blocks: Vec<BlockLoop>,
    end: Option<Count>,
    /// Whether there is another loop in the loop.
    pub(crate) has_inner: bool,
    /// For one more loop it is worth it to write out the inner loops after so many passes.
    pub(crate) to_write_out: Option<Enough>,
}

/// When it is worth it to write out the inner loops of a loop.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Enough {
    /// See [`inner_loops::Inner::enough`].
    pub(crate) passes: u64,
    /// The outermost loop has so many passes left: see [`inner_loops::Inner::fewest_passes`].
    pub(crate) around: f64,
}

impl Ordered {
    /// Steps in this order, without blocks.
    #[cfg(test)]
    pub(crate) fn plain(steps: Vec<Do>) -> Self {
        Self {
            steps,
            ..Self::default()
        }
    }

    /// The loop that counts its passes with this exit, if it can make them in blocks.
    pub(crate) fn blocks_at(&self, exit: u16) -> Option<usize> {
        self.blocks.iter().position(|lp| lp.exit == exit)
    }

    /// About how many passes there are until the loop ends, if it does not stop before. Passes of
    /// loops in it do not count. `None` if nobody knows.
    pub(crate) fn passes_left(
        &self,
        numbers: &[MataReal],
        holds: &[Holds],
        size: impl Fn(u16) -> Option<MataReal>,
    ) -> Option<f64> {
        let end = self.end?;
        let limit = match holds[end.limit as usize] {
            Holds::Local(_) | Holds::Constant(_) | Holds::One => numbers[end.limit as usize],
            // A step at the start of the loop says how large a matrix is.
            Holds::Temporary | Holds::Column => self.steps.iter().find_map(|step| match *step {
                Do::Size { dst, which, .. } if dst == end.limit => size(which),
                _ => None,
            })?,
        };
        Some(end.passes_left(numbers[end.place as usize], limit))
    }
}

/// Put the steps of `code` in order. To find out how passes can be made in blocks takes longer than
/// all the rest, so it is only done with the numbers of now, for loops that make about so many passes.
pub(crate) fn order(
    now: Option<(Now<'_>, u64)>,
    code: &[Do],
    numbers: &[Holds],
    calls: &[Call],
    sizes: &[(u16, bool, u16)],
) -> Ordered {
    let mut is_entry = vec![false; code.len()];
    let mut lasts = BTreeMap::new();
    for (at, step) in code.iter().enumerate() {
        if let Some(to) = step.to() {
            is_entry[to as usize] = true;
        }
        if let Do::Back { to, .. } = *step
            && (to as usize) < at
        {
            lasts.insert(to as usize, at);
        }
    }
    let mut writer = Writer {
        now,
        code,
        numbers,
        calls,
        sizes,
        is_entry,
        steps: Vec::with_capacity(code.len() + 8),
        new: vec![0; code.len()],
        old_targets: Vec::new(),
        bodies: BTreeMap::new(),
        blocks: Vec::new(),
        to_write_out: None,
    };
    let loops: BTreeMap<usize, Loop> = (lasts.iter())
        .map(|(&first, &last)| {
            let steps = first..=last;
            let is_entered = (code.iter().enumerate())
                .filter(|(at, _)| !steps.contains(at))
                .filter_map(|(_, step)| step.to())
                .any(|to| to as usize > first && steps.contains(&(to as usize)));
            let test = (!is_entered).then(|| writer.test_of(first, last));
            let lp = Loop {
                first,
                last,
                test: test.flatten(),
                is_entered,
            };
            (first, lp)
        })
        .collect();
    let mut open: Vec<Loop> = Vec::new();
    for at in 0..code.len() {
        writer.new[at] = writer.steps.len() as u32;
        if let Some(&lp) = loops.get(&at) {
            open.push(lp);
            if lp.test.is_none() {
                writer.start_body(lp, &loops);
            }
        }
        writer.copy(at, &loops);
        if let Some(&lp) = open.last() {
            if lp.test == Some(at) {
                writer.start_body(lp, &loops);
            }
            if lp.last == at {
                open.pop();
            }
        }
    }
    for &at in &writer.old_targets {
        if let Some(to) = writer.steps[at].target() {
            *to = writer.new[*to as usize];
        }
    }
    for lp in &mut writer.blocks {
        lp.start = writer.new[lp.start as usize];
    }
    let outermost = (loops.values().next())
        .filter(|outermost| loops.values().all(|lp| lp.last <= outermost.last));
    let end = outermost.and_then(|&lp| writer.count_of(lp));
    let (steps, mut blocks) = (writer.steps, writer.blocks);
    #[cfg(any(test, debug_assertions))]
    let (single, starts) = (
        steps.clone(),
        blocks.iter().map(|lp| lp.start).collect::<Vec<_>>(),
    );
    let steps = joined(&steps, &mut blocks);
    #[cfg(any(test, debug_assertions))]
    checks::check_joined(
        &single,
        &steps,
        starts.into_iter().zip(blocks.iter().map(|lp| lp.start)),
    );
    let past_blocks = match (outermost, blocks.first()) {
        // No pass of this loop changes what decides about its inner loops.
        (Some(outermost), Some(lp))
            if lp.copies.is_some()
                && lp.blocks.can_end_early()
                && matches!(code[outermost.last], Do::Back { exit, .. } if exit == lp.exit) =>
        {
            past_blocks(&steps, 0)
        }
        _ => Vec::new(),
    };
    Ordered {
        steps,
        past_blocks,
        blocks,
        end,
        has_inner: loops.len() > 1,
        to_write_out: writer.to_write_out,
    }
}

/// The steps with every way to [`Do::Blocks`] of this loop leading to the step behind it.
fn past_blocks(steps: &[Do], which: u16) -> Vec<Do> {
    let mut steps = steps.to_vec();
    let blocks = (steps.iter()).position(|step| *step == Do::Blocks { which });
    for step in &mut steps {
        if let Some(to) = step.target()
            && Some(*to as usize) == blocks
        {
            *to += 1;
        }
    }
    steps
}

/// Write one step for two neighbors where there is one that does both.
fn joined(steps: &[Do], blocks: &mut [BlockLoop]) -> Vec<Do> {
    let mut is_entry = vec![false; steps.len()];
    let targets = steps.iter().filter_map(|step| step.to());
    for to in targets.chain(blocks.iter().map(|lp| lp.start)) {
        is_entry[to as usize] = true;
    }
    let mut new = vec![0; steps.len()];
    let mut joined = Vec::with_capacity(steps.len() + 4);
    let mut at = 0;
    while at < steps.len() {
        new[at] = joined.len() as u32;
        let next = (steps.get(at + 1)).filter(|_| !is_entry[at + 1]);
        if let Some(both) = next.and_then(|next| steps[at].and(next)) {
            joined.push(both);
            at += 2;
            continue;
        }
        if let Do::Jump { to } = steps[at]
            && let end @ (Do::Next { .. } | Do::Again { .. }) = steps[to as usize]
        {
            // The end of the pass can as well come here.
            joined.extend([end, Do::Jump { to: to + 1 }]);
        } else {
            joined.push(steps[at]);
        }
        at += 1;
    }
    for step in &mut joined {
        if let Some(to) = step.target() {
            *to = new[*to as usize];
        }
    }
    for lp in blocks {
        lp.start = new[lp.start as usize];
    }
    joined
}

impl Do {
    /// This step and the next one in one.
    fn and(&self, next: &Self) -> Option<Self> {
        // The place that a sum or product adds to or multiplies with `value`, which it reads once.
        let other = |value: Place, a: Place, b: Place| match (a == value, b == value) {
            (false, true) => Some(a),
            (true, false) => Some(b),
            _ => None,
        };
        Some(match (*self, *next) {
            (
                Self::Copy { dst, from },
                Self::Copy {
                    dst: second,
                    from: second_from,
                },
            ) => Self::CopyTwo {
                dst,
                from,
                second,
                second_from,
            },
            (
                Self::Subtract { dst: value, a, b },
                Self::OwnItem {
                    dst,
                    matrix,
                    at,
                    exit,
                },
            ) if at == value => Self::OwnItemBefore {
                dst,
                a,
                b,
                value,
                matrix,
                exit,
            },
            (
                Self::Item {
                    dst: value,
                    matrix,
                    at,
                    exit,
                },
                Self::Add { dst, a, b },
            ) => Self::AddItem {
                dst,
                a: other(value, a, b)?,
                value,
                matrix,
                at,
                exit,
            },
            (
                Self::Cell {
                    dst: value,
                    matrix,
                    row,
                    col,
                    exit,
                },
                Self::Add { dst, a, b },
            ) => Self::AddCell {
                dst,
                a: other(value, a, b)?,
                value,
                matrix,
                row,
                col,
                exit,
            },
            (
                Self::Item {
                    dst: value,
                    matrix,
                    at,
                    exit,
                },
                Self::Multiply { dst, a, b },
            ) => Self::MultiplyItem {
                dst,
                a: other(value, a, b)?,
                value,
                matrix,
                at,
                exit,
            },
            (
                Self::Cell {
                    dst: value,
                    matrix,
                    row,
                    col,
                    exit,
                },
                Self::Multiply { dst, a, b },
            ) => Self::MultiplyCell {
                dst,
                a: other(value, a, b)?,
                value,
                matrix,
                row,
                col,
                exit,
            },
            (
                Self::Multiply {
                    dst: value,
                    a: b,
                    b: c,
                },
                Self::Add { dst, a: x, b: y },
            ) => Self::AddProduct {
                dst,
                a: other(value, x, y)?,
                value,
                b,
                c,
            },
            (
                Self::Add { dst, a, b },
                Self::UnlessCompare {
                    how,
                    a: x,
                    b: limit,
                    to,
                },
            ) if x == dst => Self::AddUnless {
                how,
                dst,
                a,
                b,
                limit,
                to,
            },
            (
                Self::Item {
                    dst,
                    matrix,
                    at,
                    exit,
                },
                Self::UnlessCompare {
                    how,
                    a,
                    b: limit,
                    to,
                },
            ) if a == dst => Self::ItemUnless {
                how,
                dst,
                matrix,
                at,
                limit,
                exit,
                to,
            },
            (
                Self::UnlessCompare { how, a, b, to },
                Self::UnlessCompare {
                    how: second,
                    a: c,
                    b: d,
                    to: same,
                },
            ) if to == same => Self::UnlessBoth {
                how,
                a,
                b,
                second,
                c,
                d,
                to,
            },
            _ => return None,
        })
    }
}

struct Writer<'a> {
    now: Option<(Now<'a>, u64)>,
    code: &'a [Do],
    numbers: &'a [Holds],
    calls: &'a [Call],
    sizes: &'a [(u16, bool, u16)],
    is_entry: Vec<bool>,
    steps: Vec<Do>,
    /// The new number of each old step.
    new: Vec<u32>,
    /// New steps that still lead to an old one.
    old_targets: Vec<usize>,
    /// Where the passes of a loop start after the first test, by the first step of the loop.
    bodies: BTreeMap<usize, u32>,
    blocks: Vec<BlockLoop>,
    to_write_out: Option<Enough>,
}

impl Writer<'_> {
    /// The comparison that ends the loop, if the loop starts with it. The steps before it only
    /// compute what it compares.
    fn test_of(&self, first: usize, last: usize) -> Option<usize> {
        for at in first..=last.min(first + MOST_STEPS_OF_TEST) {
            if at > first && self.is_entry[at] {
                return None;
            }
            match self.code[at] {
                Do::UnlessCompare { to, .. } => {
                    return (!(first..=last).contains(&(to as usize))).then_some(at);
                }
                // Any other jump, a cell that is written, and a variable that changes.
                step => {
                    let place = step.changes()?;
                    if matches!(self.numbers[place as usize], Holds::Local(_)) {
                        return None;
                    }
                }
            }
        }
        None
    }

    /// The passes of a loop start here.
    fn start_body(&mut self, lp: Loop, loops: &BTreeMap<usize, Loop>) {
        let (calls, sizes) = (self.calls, self.sizes);
        let is_innermost = loops.range(lp.first + 1..=lp.last).next().is_none();
        let mut steps = lp.last - lp.first;
        let (mut copies, mut known) = (None, Vec::new());
        let mut fewest_around = 0.0;
        let now = self.now.filter(|_| !lp.is_entered);
        let blocks = now.and_then(|(now, passes)| {
            if is_innermost {
                return Blocks::of(self.code, self.numbers, calls, sizes, (lp.first, lp.last));
            }
            let inner = self.inner_loops(lp, loops, now)?;
            let enough = inner.enough(lp)?;
            fewest_around = inner.fewest_passes();
            if passes < enough {
                let is_outermost = loops.keys().next() == Some(&lp.first);
                let around = if is_outermost { fewest_around } else { 0.0 };
                let others = self.to_write_out;
                self.to_write_out = Some(Enough {
                    passes: others.map_or(enough, |others| others.passes.min(enough)),
                    around: others.map_or(around, |others| others.around.min(around)),
                });
                return None;
            }
            let pass = self.written_out(lp, inner)?;
            steps = pass.code.len() - 1;
            (copies, known) = (Some(pass.copies as u32), pass.known);
            Blocks::of(&pass.code, &pass.numbers, calls, sizes, (0, steps))
        });
        let mut body = self.steps.len() as u32;
        if let Some(blocks) = blocks
            && let Do::Back { exit, .. } = self.code[lp.last]
        {
            let enough = (FEWEST_STEPS / steps as f64).max(FEWEST_PASSES);
            let fewest = match is_innermost {
                true => enough.max(blocks.fewest_passes()),
                false => enough.max(fewest_around),
            };
            let blocks = BlockLoop {
                blocks,
                start: lp.first as u32,
                has_test: lp.test.is_some(),
                exit,
                count: self.count_of(lp),
                fewest,
                enough,
                copies,
                known,
                failures: AtomicU8::new(0),
                pace: AtomicU64::new(Pace::of(FEWEST_TO_TRY).pack()),
            };
            self.steps.push(Do::Blocks {
                which: self.blocks.len() as u16,
            });
            // The next pass does not come to this step: see [`Ordered::blocks_at`]. With inner loops
            // it does if a block can end before the loop does, as these count passes as well.
            body += u32::from(is_innermost || !blocks.blocks.can_end_early());
            self.blocks.push(blocks);
        }
        self.bodies.insert(lp.first, body);
    }

    /// A loop that counts away from its limit, such as `for (i = 1; i > 0; i++)`, ends somewhere
    /// else: its comparison says nothing about its passes.
    fn count_of(&self, lp: Loop) -> Option<Count> {
        let Do::UnlessCompare { how, a, b, .. } = self.code[lp.test?] else {
            return None;
        };
        let (a_goes_up, last) = match how {
            Compare::Less => (true, 0.0),
            Compare::LessEqual => (true, 1.0),
            Compare::Greater => (false, 0.0),
            Compare::GreaterEqual => (false, 1.0),
            Compare::Equal | Compare::Unequal => return None,
        };
        let steps = &self.code[lp.first..=lp.last];
        let changes = |place| {
            steps
                .iter()
                .filter(move |step| step.changes() == Some(place))
        };
        let sides = [(a, b, a_goes_up), (b, a, !a_goes_up)];
        sides.into_iter().find_map(|(place, limit, goes_up)| {
            let mut all = changes(place);
            let by = match all.next()? {
                Do::AddOne { .. } if goes_up => 1.0,
                Do::SubtractOne { .. } if !goes_up => -1.0,
                _ => return None,
            };
            let is_only = all.next().is_none();
            is_only.then_some(Count {
                place,
                limit,
                by,
                last,
            })
        })
    }

    /// Write the step again. Its target stays the old step until the end.
    fn copy(&mut self, at: usize, loops: &BTreeMap<usize, Loop>) {
        let step = self.code[at];
        let Do::Back { to, exit } = step else {
            self.push_old(step);
            return;
        };
        let first = to as usize;
        let Some((lp, test)) = loops.get(&first).and_then(|lp| Some((lp, lp.test?))) else {
            // The condition is part of the pass, or there is none.
            match self.bodies.get(&first) {
                Some(&to) => self.steps.push(Do::Back { to, exit }),
                None => self.push_old(step),
            }
            return;
        };
        let Do::UnlessCompare {
            how,
            a,
            b,
            to: behind,
        } = self.code[test]
        else {
            unreachable!("the test of a loop");
        };
        let body = self.bodies[&first];
        let steps = &self.code[first..=lp.last];
        let is_set_once =
            |place| (steps.iter().filter(|step| step.changes() == Some(place))).count() == 1;
        // The shape of a matrix stays what it was before the first pass.
        let test: Vec<Do> = (self.code[first..test].iter())
            .filter(|step| !matches!(step, Do::Size { dst, .. } if is_set_once(*dst)))
            .copied()
            .collect();
        let count = match self.steps.last() {
            _ if self.is_entry[at] || !test.is_empty() => None,
            Some(&Do::AddOne { place }) if place == a => Some((place, true)),
            Some(&Do::SubtractOne { place }) if place == a => Some((place, false)),
            _ => None,
        };
        if let Some((place, is_more)) = count {
            self.steps.pop();
            self.new[at] -= 1;
            self.steps.push(Do::Next {
                place,
                is_more,
                how,
                limit: b,
                exit,
                to: body,
            });
        } else if test.is_empty() {
            self.steps.push(Do::Again {
                how,
                a,
                b,
                exit,
                to: body,
            });
        } else {
            self.steps.push(Do::Count { exit });
            self.steps.extend(test);
            self.steps.push(Do::IfCompare {
                how,
                a,
                b,
                to: body,
            });
        }
        self.push_old(Do::Jump { to: behind });
    }

    fn push_old(&mut self, step: Do) {
        if step.to().is_some() {
            self.old_targets.push(self.steps.len());
        }
        self.steps.push(step);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;

    thread_local! {
        pub(crate) static PASSES_IN_BLOCKS: Cell<u64> = const { Cell::new(0) };
        /// These and the ones that were made for nothing.
        pub(crate) static PASSES_TRIED: Cell<u64> = const { Cell::new(0) };
        /// See [`super::BlockEnd::calls`].
        pub(crate) static CALLS: Cell<u64> = const { Cell::new(0) };
        /// How many loops got a pass with their inner loops written out.
        pub(crate) static WRITTEN_OUT: Cell<u64> = const { Cell::new(0) };
        /// How often an inner loop made more or fewer passes than were written out.
        pub(crate) static OTHER_INNER_PASSES: Cell<u64> = const { Cell::new(0) };
        /// How often the Break key ended a run between two blocks.
        pub(crate) static BREAKS_IN_BLOCKS: Cell<u64> = const { Cell::new(0) };
    }
}
