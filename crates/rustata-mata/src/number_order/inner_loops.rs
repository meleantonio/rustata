//! Passes of a loop with those of its short inner loops written out.
//!
//! [`crate::number_blocks`] reads passes without a way back. So the steps of an inner loop stand
//! here as many times as it makes passes, one copy behind the other. That is only done where it is
//! faster for certain: all passes of the loop have to make the same number of passes of each inner
//! loop, and none may read a cell of a matrix that the loop changes.
//!
//! The loop itself keeps its steps. It makes its passes with these if, the next time that it runs, an
//! inner loop makes more passes or fewer: see [`Known`].

use std::collections::BTreeMap;
use std::ops::Range;

use super::{Count, FEWEST_PASSES, Loop, Writer};
use crate::number_loops::{Do, Holds, Place, Size, Surroundings};
use crate::value::MataReal;

/// A pass that is written out has at most so many steps.
const MOST_STEPS: usize = 400;

/// An inner loop that is written out makes at most so many passes. With about 36, blocks of its own
/// passes are as fast, and with 60 up to a fifth faster.
const MOST_PASSES: usize = 32;

/// The fewest passes for which a loop is written out.
const FEWEST_TO_WRITE_OUT: f64 = 4096.0;

/// Where a jump leads that ends the block.
const OUTSIDE: usize = u32::MAX as usize;

/// The numbers at some time, before the first pass of a loop.
#[derive(Clone, Copy)]
pub(crate) struct Now<'a> {
    pub(crate) numbers: &'a [MataReal],
    pub(crate) around: &'a Surroundings<'a>,
}

/// A number that decides how many passes an inner loop makes. No pass of the outer loop changes it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Known {
    of: Source,
    number: MataReal,
}

#[derive(Debug, Clone, Copy)]
enum Source {
    /// A variable or a constant.
    Place(Place),
    /// What [`Do::Size`] gives: see [`Surroundings::size`].
    Size(Size, bool, u16),
}

impl Known {
    /// Whether this is still the number that it was when the passes were written out.
    pub(super) fn is_the_same(&self, now: Now<'_>) -> bool {
        self.of.number(now) == self.number
    }
}

impl Source {
    fn number(self, now: Now<'_>) -> MataReal {
        match self {
            Self::Place(place) => now.numbers[place as usize],
            Self::Size(size, is_own, matrix) => now.around.size(size, is_own, matrix),
        }
    }
}

/// A step that leads to one of the old steps, which is not written yet.
type Jump = (usize, usize);

/// A pass with all of its inner loops written out.
pub(super) struct Pass {
    /// The last step leads to the first one.
    pub(super) code: Vec<Do>,
    pub(super) numbers: Vec<Holds>,
    /// The copies of inner loops in it.
    pub(super) copies: usize,
    pub(super) known: Vec<Known>,
}

/// The loops in a loop that all of its passes run equally often.
pub(super) struct Inner {
    /// Each with its number of passes, by its first step.
    loops: BTreeMap<usize, (Loop, usize)>,
    known: Vec<Known>,
}

impl Inner {
    /// How often a pass of `outer` comes to the step number `at`.
    fn times(&self, at: usize) -> f64 {
        let around = |lp: &Loop| (lp.first..=lp.last).contains(&at);
        let counts = self.loops.values().filter(|(lp, _)| around(lp));
        counts.map(|&(_, count)| count as f64).product()
    }

    /// The passes of the longest inner loop.
    fn longest(&self) -> f64 {
        let counts = self.loops.values().map(|&(_, count)| count);
        counts.max().unwrap_or(0) as f64
    }

    /// The fewest passes of the loop around these for which its blocks are faster than those of the
    /// inner loops. Both have a number for each pass, so the inner ones win if they make more passes:
    /// with 20 in them it takes about 20, with 25 about 30 and with 30 about 40.
    pub(super) fn fewest_passes(&self) -> f64 {
        2.0 * self.longest() - 20.0
    }

    /// So many passes of all loops are worth the time that it takes to write these out and to make
    /// blocks of them, which is up to 1 µs per step. A pass saves about 14 ns if the inner loops are
    /// too short for blocks of their own, and about 3 ns if not. `None` if `outer` gets too many steps.
    pub(super) fn enough(&self, outer: Loop) -> Option<u64> {
        let steps: f64 = (outer.first..=outer.last).map(|at| self.times(at)).sum();
        // That takes 12 to 20 passes, depending on their steps.
        let has_blocks = self.longest() >= 16.0;
        let saved = if has_blocks { 3.0 } else { 14.0 };
        let enough = (1250.0 * steps / saved).max(FEWEST_TO_WRITE_OUT);
        (steps <= MOST_STEPS as f64).then_some(enough as u64)
    }
}

struct Copier<'a> {
    code: &'a [Do],
    inner: BTreeMap<usize, (Loop, usize)>,
    pass: Pass,
    /// The places of this copy for those that only one pass of an inner loop needs. The innermost
    /// loop is the last.
    own: Vec<BTreeMap<Place, Place>>,
}

impl Writer<'_> {
    /// The loops in `lp`, if it is faster to write them out.
    pub(super) fn inner_loops(
        &self,
        lp: Loop,
        loops: &BTreeMap<usize, Loop>,
        now: Now<'_>,
    ) -> Option<Inner> {
        let mut steps = self.code[lp.first..=lp.last].iter();
        if steps.any(|step| matches!(step, Do::OwnCell { .. } | Do::OwnItem { .. })) {
            return None;
        }
        let mut inner = BTreeMap::new();
        let mut known = Vec::new();
        for (&first, &other) in loops.range(lp.first + 1..=lp.last) {
            if other.is_entered || other.last >= lp.last {
                return None;
            }
            let passes = self.passes_of(other, lp, now, MOST_PASSES, &mut known)?;
            inner.insert(first, (other, passes));
        }
        let inner = Inner {
            loops: inner,
            known,
        };
        let around = loops
            .values()
            .rfind(|other| other.first < lp.first && lp.last < other.last);
        let is_short = around.is_some_and(|&around| self.is_short(lp, around, now, &inner));
        (!is_short).then_some(inner)
    }

    /// A pass of `lp` with its inner loops written out.
    pub(super) fn written_out(&self, lp: Loop, inner: Inner) -> Option<Pass> {
        #[cfg(test)]
        super::tests::WRITTEN_OUT.set(super::tests::WRITTEN_OUT.get() + 1);
        let mut copier = Copier {
            code: self.code,
            inner: inner.loops,
            pass: Pass {
                code: Vec::new(),
                numbers: self.numbers.to_vec(),
                copies: 0,
                known: inner.known,
            },
            own: Vec::new(),
        };
        for (step, to) in copier.copy(lp.first, lp.last, true)? {
            let is_last = step + 1 == copier.pass.code.len();
            if (lp.first..=lp.last).contains(&to) != is_last {
                // Into the middle of an inner loop, or back from the middle of the pass.
                return None;
            }
            *copier.pass.code[step].target()? = if is_last { 0 } else { OUTSIDE as u32 };
        }
        #[cfg(any(test, debug_assertions))]
        super::checks::check_pass(&copier.pass.code, &copier.pass.numbers, OUTSIDE as u32);
        Some(copier.pass)
    }

    /// Whether `lp` makes too few passes for a block with those of `inner` each time that the loop
    /// `around` it comes there. Its blocks would only cost the time to write them.
    fn is_short(&self, lp: Loop, around: Loop, now: Now<'_>, inner: &Inner) -> bool {
        let fewest = inner.fewest_passes().max(FEWEST_PASSES + 1.0) as usize;
        let passes = self.passes_of(lp, around, now, fewest, &mut Vec::new());
        passes.is_some_and(|passes| passes < fewest)
    }

    /// How many passes the inner loop makes in every pass of `outer`, if there are not more than
    /// `most`, it counts them from one number to another, and no pass of `outer` changes these, which
    /// are then `known`.
    fn passes_of(
        &self,
        lp: Loop,
        outer: Loop,
        now: Now<'_>,
        most: usize,
        known: &mut Vec<Known>,
    ) -> Option<usize> {
        let Count {
            place, limit, by, ..
        } = self.count_of(lp)?;
        let test = lp.test?;
        let Do::UnlessCompare { how, a, .. } = self.code[test] else {
            return None;
        };
        // The variable gets its first number right before the loop, in every pass.
        let straight = (outer.first..lp.first).rev().take_while(|&at| {
            let is_start = at + 1 == lp.first;
            !self.code[at].is_jump() && (is_start || !self.is_entry[at + 1])
        });
        let first = (straight.map(|at| self.code[at])).find(|step| step.changes() == Some(place));
        let Some(Do::Copy { from, .. }) = first else {
            return None;
        };
        let mut number = |place: Place| {
            let steps = self.code[outer.first..outer.last].iter().enumerate();
            let mut changes = steps.filter(|(_, step)| step.changes() == Some(place));
            let of = match (changes.next(), changes.next()) {
                (Some((at, &Do::Size { which, .. })), None)
                    if self.is_on_every_way(outer.first..test, outer.first + at) =>
                {
                    let (call, is_own, matrix) = self.sizes[which as usize];
                    Source::Size(self.calls[call as usize].size?, is_own, matrix)
                }
                (None, _) if self.numbers[place as usize] != Holds::Temporary => {
                    Source::Place(place)
                }
                _ => return None,
            };
            let number = of.number(now);
            known.push(Known { of, number });
            Some(number)
        };
        let (start, limit) = (number(from)?.to_stata_double(), number(limit)?);
        (0..=most).find(|&count| {
            let now = MataReal::new(start + by * count as f64);
            !match a == place {
                true => how.holds(now, limit),
                false => how.holds(limit, now),
            }
        })
    }

    /// Whether whoever gets to the end of `steps` has come through the one with the number `at`.
    fn is_on_every_way(&self, steps: Range<usize>, at: usize) -> bool {
        if !steps.contains(&at) {
            return false;
        }
        let mut targets = (self.code[steps.start..at].iter()).filter_map(|step| step.to());
        targets.all(|to| !(at + 1..=steps.end).contains(&(to as usize)))
    }
}

impl Copier<'_> {
    /// Write the steps from `first` to `last`, which are a pass of the loop that starts there if
    /// it `is_pass`. Returns the jumps that lead elsewhere, also those to the next pass.
    fn copy(&mut self, first: usize, last: usize, is_pass: bool) -> Option<Vec<Jump>> {
        let mut new = BTreeMap::new();
        let mut jumps = Vec::new();
        let mut at = first;
        while at <= last {
            let start = self.pass.code.len();
            new.insert(at, start);
            if start > MOST_STEPS {
                return None;
            }
            if let Some(&(lp, count)) = self.inner.get(&at)
                && !(is_pass && at == first)
            {
                jumps.extend(self.passes(lp, count)?);
                at = lp.last + 1;
                continue;
            }
            let mut step = self.code[at];
            step.each_place(&mut |place| {
                let own = self.own.iter().rev().find_map(|own| own.get(place));
                *place = own.copied().unwrap_or(*place);
            });
            if let Do::Back { exit, to } = step
                && !self.own.is_empty()
            {
                self.pass.code.push(Do::Count { exit });
                step = Do::Jump { to };
            }
            if let Some(&mut to) = step.target() {
                jumps.push((self.pass.code.len(), to as usize));
            }
            self.pass.code.push(step);
            at += 1;
        }
        let mut is_forward = true;
        jumps.retain(|&(step, to)| {
            let inside = new.get(&to).filter(|_| !(is_pass && to == first));
            if let Some(&to) = inside
                && let Some(target) = self.pass.code[step].target()
            {
                is_forward &= to > step;
                *target = to as u32;
            }
            inside.is_none()
        });
        is_forward.then_some(jumps)
    }

    /// Write `count` passes of an inner loop. Returns the jumps that lead elsewhere.
    fn passes(&mut self, lp: Loop, count: usize) -> Option<Vec<Jump>> {
        let own = self.own_places(lp);
        let test = lp.test?;
        let mut elsewhere = Vec::new();
        let mut to_next = Vec::new();
        for _ in 0..count {
            let start = self.start_copy(&mut to_next, &own)?;
            for (step, to) in self.copy(lp.first, lp.last, true)? {
                if to == lp.first {
                    to_next.push(step);
                } else if step - start == test - lp.first {
                    // Whoever needs fewer passes ends the block.
                    elsewhere.push((step, OUTSIDE));
                } else {
                    elsewhere.push((step, to));
                }
            }
            self.own.pop();
            self.pass.copies += 1;
        }
        // And so does whoever needs more.
        self.start_copy(&mut to_next, &own)?;
        let &[(step, end)] = self.copy(lp.first, test, true)?.as_slice() else {
            return None;
        };
        let Do::UnlessCompare { how, .. } = &mut self.pass.code[step] else {
            return None;
        };
        *how = how.opposite();
        elsewhere.extend([(step, OUTSIDE), (self.pass.code.len(), end)]);
        self.pass.code.push(Do::Jump { to: 0 });
        self.own.pop();
        Some(elsewhere)
    }

    /// The next copy of an inner loop starts here, with places for `own`.
    fn start_copy(&mut self, to_next: &mut Vec<usize>, own: &[Place]) -> Option<usize> {
        let start = self.pass.code.len();
        for step in to_next.drain(..) {
            *self.pass.code[step].target()? = start as u32;
        }
        let numbers = &mut self.pass.numbers;
        let first = numbers.len();
        numbers.resize(first + own.len(), Holds::Temporary);
        Place::try_from(numbers.len()).ok()?;
        self.own
            .push(own.iter().copied().zip(first as Place..).collect());
        Some(start)
    }

    /// The temporary places that a pass of the loop writes before it reads them, and that no step
    /// outside of the loop reads.
    fn own_places(&self, lp: Loop) -> Vec<Place> {
        let steps = lp.first..=lp.last;
        let is_read = |place: Place, step: &Do| step.reads().any(|read| read == place);
        let is_own = |&place: &Place| {
            let mut others = (self.code.iter().enumerate()).filter(|(at, _)| !steps.contains(at));
            if self.pass.numbers[place as usize] != Holds::Temporary
                || others.any(|(_, step)| is_read(place, step))
            {
                return false;
            }
            let mut seen = vec![false; lp.last - lp.first + 1];
            let mut open = vec![lp.first];
            while let Some(at) = open.pop() {
                if !steps.contains(&at) || std::mem::replace(&mut seen[at - lp.first], true) {
                    continue;
                }
                let step = self.code[at];
                if is_read(place, &step) {
                    return false;
                }
                if step.changes() != Some(place) {
                    open.extend(step.to().map(|to| to as usize));
                    let is_end =
                        matches!(step, Do::Jump { .. } | Do::Back { .. } | Do::Leave { .. });
                    open.extend((!is_end).then_some(at + 1));
                }
            }
            true
        };
        let changed = self.code[steps.clone()].iter().filter_map(Do::changes);
        let changed: std::collections::BTreeSet<Place> = changed.collect();
        changed.into_iter().filter(is_own).collect()
    }
}
