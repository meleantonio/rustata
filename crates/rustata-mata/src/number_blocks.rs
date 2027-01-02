//! Many passes of an innermost loop of [`crate::number_loops`] at once.
//!
//! The steps of `for (i=1; i<=n; i++) z = z + x[i] * y[i]` are the same in each pass. Here every
//! step is made for a block of passes before the next one: a short loop over a list of numbers for
//! each step, which the compiler turns into vector instructions.
//!
//! What decides that the numbers are those of one pass after the other:
//!
//! - A variable that is set in a pass before it is read has a number of its own for each pass.
//! - A running value (`z = z + e`) goes from pass to pass in their order. No sum is split.
//! - Any other variable that one pass leaves for the next one stops the block before the pass that
//!   changes it, if that depends on a condition. Otherwise the loop is left to the steps.
//! - In `if (x[i] > z) z = x[i]`, each pass compares with what the ones before it have left.
//! - Cells are written when the whole block is known. If a pass reads a cell that an earlier pass of
//!   the block writes, the block ends before it.
//! - `if` and `else` are both made for all passes, and each keeps the passes that it is for.
//! - Whatever leads out of the loop ends the block before its pass: `break`, a subscript that no
//!   cell has, a function that nobody has called yet. The steps then make that pass from its start, so
//!   every error comes from where it always came.

mod lanes;
mod lists;
mod numbers;
mod pass;
mod run;
mod running;
mod writer;

use std::collections::{BTreeMap, BTreeSet};

use crate::number_loops::{Call, Compare, Do, Holds, ListFunction, Place};
pub(crate) use numbers::Memory;
use pass::Pass;
pub(crate) use run::{BlockEnd, Met};
use writer::Writer;

/// The most passes of a block.
pub(crate) const BLOCK: usize = 128;

/// Loops with more steps are left to them.
const MOST_STEPS: usize = 400;

/// How often the reading of a pass may start again with what it has learned.
const MOST_ATTEMPTS: usize = 12;

type Lane = u16;

type Mask = u16;

/// A number of each pass.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Value {
    /// The number at this place, which no pass of the block changes.
    At(Place),
    Exactly(f64),
    Lane(Lane),
}

/// What a place holds in the pass that is being read.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Held {
    Number(Value),
    /// 1 where a condition holds, and 0 elsewhere.
    Condition(Mask),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Subscript {
    Item(Value),
    Cell(Value, Value),
}

/// A cell that each pass reads or writes. `list` is the number of the list of these cells.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Access {
    matrix: u16,
    is_own: bool,
    at: Subscript,
    list: u16,
}

/// `mask` says for which passes a step is; `None`: for all.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    /// A variable that every pass changes by the same number, before and after that.
    Count {
        before: Lane,
        after: Lane,
        place: Place,
        by: Value,
        is_minus: bool,
    },
    Arithmetic {
        how: Arithmetic,
        dst: Lane,
        a: Value,
        b: Value,
    },
    Negate {
        dst: Lane,
        from: Value,
    },
    Load {
        dst: Lane,
        access: Access,
        mask: Option<Mask>,
    },
    Size {
        dst: Lane,
        call: u16,
        matrix: u16,
        is_own: bool,
        mask: Option<Mask>,
    },
    Call {
        dst: Lane,
        call: u16,
        x: Value,
        y: Option<Value>,
        mask: Option<Mask>,
    },
    /// A condition as a number.
    Number {
        dst: Lane,
        from: Mask,
    },
    /// `new` where the mask holds, `old` elsewhere.
    Choose {
        dst: Lane,
        mask: Mask,
        new: Value,
        old: Value,
    },
    /// The running value of a variable after each pass.
    Running {
        dst: Lane,
        place: Place,
        links: (u16, u16),
    },
    Compare {
        how: Compare,
        dst: Mask,
        a: Value,
        b: Value,
    },
    /// The passes that give a [`Record`] a new number, one after the other.
    Record {
        dst: Mask,
        record: Record,
        x: Value,
        mask: Option<Mask>,
    },
    /// Where a number is not 0.
    Truth {
        dst: Mask,
        from: Value,
    },
    Not {
        dst: Mask,
        from: Mask,
    },
    Both {
        dst: Mask,
        a: Mask,
        b: Mask,
    },
    Either {
        dst: Mask,
        a: Mask,
        b: Mask,
    },
    /// The block ends before the first pass for which this does not hold.
    Stay {
        how: Compare,
        a: Value,
        b: Value,
    },
    /// The block ends before the first pass of the mask.
    Leave {
        mask: Mask,
    },
    /// Go on with the step `to` if the mask has no pass.
    Skip {
        mask: Mask,
        to: u16,
    },
    /// These two only note what is written: see [`Block::write`].
    Store {
        from: Value,
        access: Access,
        mask: Option<Mask>,
        /// No other step writes to this matrix.
        is_only: bool,
    },
    /// `m[i] = m[i - 1] * e`, for a matrix that the loop uses nowhere else.
    Change {
        read: Access,
        written: Access,
        links: (u16, u16),
        scratch: Lane,
        mask: Option<Mask>,
    },
}

/// The `z` of `if (x[i] > z) z = x[i]`, which nothing else reads.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Record {
    place: Place,
    how: Compare,
    /// The comparison is `z < x[i]`.
    is_first: bool,
    /// Where the other number is.
    other: Place,
}

/// A step of a running value.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Link {
    change: Change,
    by: Value,
    mask: Option<Mask>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Change {
    Becomes,
    /// The running value is the first operand, or the second one.
    First(Arithmetic),
    Second(Arithmetic),
}

/// A cell is read that the loop also writes to: the lists of both.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Meeting {
    read: u16,
    written: u16,
    /// The pass writes first.
    is_after: bool,
    /// The passes that read, and those that write.
    reads: Option<Mask>,
    writes: Option<Mask>,
}

/// The number of `place` after a pass, for the passes in `mask`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct End {
    place: Place,
    held: Held,
    mask: Option<Mask>,
}

/// The passes of a loop.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Blocks {
    ops: Vec<Op>,
    links: Vec<Link>,
    meetings: Vec<Meeting>,
    ends: Vec<End>,
    /// The passes of inner loops that are written out, and which passes make them.
    inner: Vec<Option<Mask>>,
    lanes: u16,
    masks: u16,
    lists: u16,
    functions: Vec<ListFunction>,
    /// There is a condition that can end a block early.
    pub(crate) can_stop: bool,
}

/// Why a pass could not be read.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Trouble {
    /// The value of this place comes from the pass before.
    Carried(Place),
    Unknown,
}

type Attempt<T> = Result<T, Trouble>;

impl Blocks {
    /// Read the passes of the loop from step `first` to step `last`, which leads back to it.
    pub(crate) fn of(
        code: &[Do],
        numbers: &[Holds],
        calls: &[Call],
        sizes: &[(u16, bool, u16)],
        (first, last): (usize, usize),
    ) -> Option<Self> {
        if last - first > MOST_STEPS {
            return None;
        }
        let mut pass = Pass {
            code,
            numbers,
            first,
            last,
            stops: BTreeSet::new(),
            running: BTreeMap::new(),
            records: BTreeMap::new(),
            reach: Vec::new(),
            is_entry: Vec::new(),
            written: BTreeMap::new(),
            counters: BTreeMap::new(),
            sums: Vec::new(),
        };
        for _ in 0..MOST_ATTEMPTS {
            pass.look()?;
            match Writer::write(&pass, sizes) {
                Ok(mut blocks) => {
                    blocks.functions = calls.iter().map(|call| call.list).collect();
                    blocks.share_lanes();
                    return Some(blocks);
                }
                Err(Trouble::Carried(place)) => pass.learn(place)?,
                Err(Trouble::Unknown) => return None,
            }
        }
        None
    }

    /// Whether passes can be left after a block that only the steps can make.
    pub(crate) fn can_end_early(&self) -> bool {
        // A function has to be called in the steps first.
        let is_call = |op: &Op| matches!(op, Op::Call { .. } | Op::Size { .. });
        self.can_stop || self.can_meet() || self.ops.iter().any(is_call)
    }

    /// The fewest passes of a loop for which a block is faster than the steps. Conditions and powers
    /// take longer in a block, and functions take much longer in the steps.
    pub(crate) fn fewest_passes(&self) -> f64 {
        let has = |is_it: fn(&Op) -> bool| self.ops.iter().any(is_it);
        if has(|op| matches!(op, Op::Call { .. })) {
            return 12.0;
        }
        let count = |is_it: fn(&&Op) -> bool| self.ops.iter().filter(is_it).count();
        let conditions = count(|op| matches!(op, Op::Compare { .. } | Op::Truth { .. }));
        // The one of a `break` ends the block, and the passes before it have none.
        let has_condition = conditions > count(|op| matches!(op, Op::Leave { .. }));
        let has_power =
            has(|op| matches!(op, Op::Arithmetic { how, .. } if *how == Arithmetic::Power));
        12.0 + 4.0 * f64::from(u8::from(has_condition) + u8::from(has_power))
    }
}

#[cfg(test)]
mod tests;
