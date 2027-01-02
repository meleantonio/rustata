//! Loops over real scalars and cells of real matrices, run on a list of plain numbers.
//!
//! The bytecode of `for (i=1; i<=n; i++) z = z + x[i]` checks on every pass what each register
//! holds, and it takes and clears temporary values. Such a loop is translated once more here, into
//! [`Do`] steps on a list of numbers: its scalar variables, its temporary values and its constants.
//! All that is checked once per loop (each variable is a real scalar or a real matrix) needs no
//! check per pass. A member of a struct or class instance (`s.y`, `this.k`) is a variable like any
//! other: see [`Member`].
//!
//! Whatever else a loop contains leads out of it: an instruction that is not a [`Do`], a subscript
//! that no cell has, a missing argument of `sqrt()`. [`Stop`] then names an instruction before which
//! nothing of its statement has happened, and the bytecode goes on from there. So every error, view,
//! string, struct and function call is as without this module.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::ast::{BinaryOp, IncDecOp, UnaryOp};
use crate::bytecode::{BcLoopMeta, BcOp, BytecodeFunc};
use crate::number_blocks;
use crate::number_order::{self, BlockLoop, Made, Now, Ordered, Wait};
use crate::shortcuts::MAX_STEPS;
use crate::stdlib::{Arguments, OfReals, of_reals};
use crate::value::MataReal;
use crate::vm::{arith, real_bool, scalar_binary_real, truth, unary_real};

#[cfg(any(test, debug_assertions))]
mod checks;

/// Place of a number in the list.
pub(crate) type Place = u16;

/// The passes that the bytecode makes before a loop is translated: many loops run only once. The
/// loops of the tests are short.
const PASSES_BEFORE: u8 = if cfg!(test) { 3 } else { 10 };

/// The passes that the translation makes before it is written again with blocks of passes, which
/// takes as long as [`PASSES_FOR_BLOCKS`] save. A run with this many ends then.
const PASSES_BEFORE_BLOCKS: u64 = PASSES_PER_LOOK;

/// If fewer passes are left in a loop, it goes on without blocks. A loop that has made as many gets
/// them in any case: it runs again and again.
const PASSES_FOR_BLOCKS: u64 = 8 * PASSES_PER_LOOK;

/// The translation with fewer passes is not worth its start.
const PASSES_WORTH_A_START: u64 = 4;

/// A loop that goes on after so many guesses in a row about its end gets no other one.
const MOST_GUESSES: u8 = 2;

/// The longest wait after passes that were too few to be worth the start of the translation.
const LONGEST_WAIT: u8 = 250;

/// To read a cell of a view takes the bytecode longer than it takes to copy this many.
const CELLS_PER_PASS: u64 = 32;

/// Longer loops are left to the bytecode.
const MOST_INSTRUCTIONS: usize = 4_000;

/// A loop that reads more columns of a matrix gets all of them.
const MOST_COLUMNS: usize = 16;

/// How often a loop is read again because ways meet with a value in different places.
const MOST_READS: usize = 8;

/// The most built-in functions in a loop: [`Stop::called`] has one bit for each.
const MOST_CALLS: usize = 64;

/// How many passes there are between two looks for the Break key.
pub(crate) const PASSES_PER_LOOK: u64 = 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Compare {
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    Unequal,
}

/// What a built-in function says about the shape of a matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Size {
    Rows,
    Cols,
    Length,
}

/// A function that a block of passes calls without a call for each pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ListFunction {
    Exp,
    Ln,
    Sqrt,
    Abs,
    Floor,
    Mod,
    Min,
    Max,
    Missing,
    NonMissing,
    Other,
}

/// One step. `matrix` counts the matrices of a [`Plan`]: `Cell` and `Item` read one that the loop
/// only reads, the others one that it changes. `exit` is where the loop stops if there is no result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Do {
    Copy {
        dst: Place,
        from: Place,
    },
    Add {
        dst: Place,
        a: Place,
        b: Place,
    },
    Subtract {
        dst: Place,
        a: Place,
        b: Place,
    },
    Multiply {
        dst: Place,
        a: Place,
        b: Place,
    },
    Divide {
        dst: Place,
        a: Place,
        b: Place,
    },
    /// Any other operator on two scalars.
    Other {
        op: BinaryOp,
        dst: Place,
        a: Place,
        b: Place,
    },
    Compare {
        how: Compare,
        dst: Place,
        a: Place,
        b: Place,
    },
    Negate {
        dst: Place,
        from: Place,
    },
    Not {
        dst: Place,
        from: Place,
    },
    AddOne {
        place: Place,
    },
    SubtractOne {
        place: Place,
    },
    /// `x[row, col]`
    Cell {
        dst: Place,
        matrix: u16,
        row: Place,
        col: Place,
        exit: u16,
    },
    /// `x[at]` of a vector
    Item {
        dst: Place,
        matrix: u16,
        at: Place,
        exit: u16,
    },
    OwnCell {
        dst: Place,
        matrix: u16,
        row: Place,
        col: Place,
        exit: u16,
    },
    OwnItem {
        dst: Place,
        matrix: u16,
        at: Place,
        exit: u16,
    },
    SetCell {
        from: Place,
        matrix: u16,
        row: Place,
        col: Place,
        exit: u16,
    },
    SetItem {
        from: Place,
        matrix: u16,
        at: Place,
        exit: u16,
    },
    Size {
        dst: Place,
        /// The number of its use in [`Plan::sizes`].
        which: u16,
        exit: u16,
    },
    CallOne {
        dst: Place,
        call: u16,
        x: Place,
        exit: u16,
    },
    CallTwo {
        dst: Place,
        call: u16,
        x: Place,
        y: Place,
        exit: u16,
    },
    Jump {
        to: u32,
    },
    /// To the start of a pass.
    Back {
        to: u32,
        exit: u16,
    },
    Unless {
        condition: Place,
        to: u32,
    },
    UnlessCompare {
        how: Compare,
        a: Place,
        b: Place,
        to: u32,
    },
    Leave {
        exit: u16,
    },
    /// The steps below come from [`number_order`]. First the end of a pass, where [`Self::Back`]
    /// counts it.
    Count {
        exit: u16,
    },
    IfCompare {
        how: Compare,
        a: Place,
        b: Place,
        to: u32,
    },
    /// `Count` and `IfCompare`.
    Again {
        how: Compare,
        a: Place,
        b: Place,
        exit: u16,
        to: u32,
    },
    /// `AddOne` or `SubtractOne`, and `Again` with `limit`.
    Next {
        place: Place,
        is_more: bool,
        how: Compare,
        limit: Place,
        exit: u16,
        to: u32,
    },
    /// Make many passes at once, if that is possible.
    Blocks {
        /// Number in [`Plan::blocks`].
        which: u16,
    },
    /// Two steps in one. The first one puts its value at `value`.
    CopyTwo {
        dst: Place,
        from: Place,
        second: Place,
        second_from: Place,
    },
    /// `dst = x[a - b]` of a matrix that the loop changes.
    OwnItemBefore {
        dst: Place,
        a: Place,
        b: Place,
        value: Place,
        matrix: u16,
        exit: u16,
    },
    /// `dst = a + x[at]`
    AddItem {
        dst: Place,
        a: Place,
        value: Place,
        matrix: u16,
        at: Place,
        exit: u16,
    },
    AddCell {
        dst: Place,
        a: Place,
        value: Place,
        matrix: u16,
        row: Place,
        col: Place,
        exit: u16,
    },
    MultiplyItem {
        dst: Place,
        a: Place,
        value: Place,
        matrix: u16,
        at: Place,
        exit: u16,
    },
    MultiplyCell {
        dst: Place,
        a: Place,
        value: Place,
        matrix: u16,
        row: Place,
        col: Place,
        exit: u16,
    },
    /// `dst = a + b * c`
    AddProduct {
        dst: Place,
        a: Place,
        value: Place,
        b: Place,
        c: Place,
    },
    /// `dst = a + b`, and jump unless it compares with `limit`.
    AddUnless {
        how: Compare,
        dst: Place,
        a: Place,
        b: Place,
        limit: Place,
        to: u32,
    },
    ItemUnless {
        how: Compare,
        dst: Place,
        matrix: u16,
        at: Place,
        limit: Place,
        exit: u16,
        to: u32,
    },
    /// Jump unless both comparisons hold.
    UnlessBoth {
        how: Compare,
        a: Place,
        b: Place,
        second: Compare,
        c: Place,
        d: Place,
        to: u32,
    },
}

/// Every pass reads its steps from memory, so none of them may make the others larger.
const _: () = assert!(size_of::<Do>() == 16);

/// Where the bytecode goes on, and which temporary registers it needs there.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Exit {
    pub(crate) pc: u32,
    pub(crate) temporaries: Vec<(u16, Place)>,
}

/// What stands at a place of the list when the loop starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Holds {
    Local(u16),
    Constant(u16),
    /// The number 1.
    One,
    Temporary,
    /// The `place` of a [`Part::Column`].
    Column,
}

/// A member that a loop uses like a variable. It is taken from its instance when the loop starts and
/// is back there when it stops, so nobody sees it anywhere else. Its position comes from an inline
/// cache, which holds only what the function may use, or is looked up with the same checks.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Member {
    /// The variable that holds the instance.
    pub(crate) base: u16,
    pub(crate) path: Vec<MemberStep>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MemberStep {
    pub(crate) field_idx: u16,
    /// The inline caches of all places in the loop that name this member.
    pub(crate) caches: Vec<u16>,
}

/// A matrix that the loop does not change, or a part of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Read {
    pub(crate) local: u16,
    pub(crate) part: Part,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Part {
    /// No cell, only what `rows()`, `cols()` or `length()` say.
    Size,
    All,
    /// The cells of one column, whose number at `col` no pass changes. `place` holds the number that
    /// the column has among the cells that the steps get.
    Column {
        col: Place,
        place: Place,
    },
}

/// A built-in function of a loop.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Call {
    pub(crate) callee_idx: u16,
    /// The function of a shape, or `None` for one of real scalars.
    pub(crate) size: Option<Size>,
    pub(crate) arguments: Arguments,
    pub(crate) list: ListFunction,
}

/// A translated loop.
#[derive(Debug, Default)]
pub(crate) struct Plan {
    /// The steps as the bytecode has them, and in the order in which they run: first without blocks
    /// of passes, then with them, and then also in loops whose inner loops take longer to write out:
    /// see [`Ordered::to_write_out`].
    code: Vec<Do>,
    ordered: Ordered,
    with_blocks: OnceLock<Ordered>,
    with_inner_loops: OnceLock<Ordered>,
    /// The passes that were made before the last of these.
    passes: AtomicU64,
    /// See [`Plan::run_for`]: how many passes the run that stopped there has made for each one of the
    /// outermost loop, as the bits of a double. 0 if nobody knows, and after the next start.
    passes_per_pass: AtomicU64,
    /// How often in a row a run has gone by that.
    guesses: AtomicU8,
    pub(crate) numbers: Vec<Holds>,
    pub(crate) exits: Vec<Exit>,
    /// The scalar variables that the loop changes.
    pub(crate) changed: Vec<(u16, Place)>,
    /// The matrices that it only reads, and those that it changes.
    pub(crate) read: Vec<Read>,
    pub(crate) own: Vec<u16>,
    pub(crate) calls: Vec<Call>,
    /// The function in `calls`, whether the matrix is one of `own`, and its number there.
    pub(crate) sizes: Vec<(u16, bool, u16)>,
    /// The members among the variables above. Their numbers are larger than those of registers.
    pub(crate) members: BTreeMap<u16, Member>,
    #[cfg(any(test, debug_assertions))]
    needs: number_order::checks::Needs,
}

/// The cells of a matrix during a loop.
#[derive(Debug)]
pub(crate) struct Cells<T> {
    pub(crate) cells: T,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// The first subscripts too large for a row, a column, and an element of a vector.
    pub(crate) row_end: f64,
    pub(crate) col_end: f64,
    pub(crate) item_end: f64,
}

impl<T> Cells<T> {
    pub(crate) fn new(cells: T, (rows, cols): (usize, usize)) -> Self {
        let is_vector = rows == 1 || cols == 1;
        Self {
            cells,
            rows,
            cols,
            row_end: rows as f64 + 1.0,
            col_end: cols as f64 + 1.0,
            item_end: if is_vector {
                (rows * cols + 1) as f64
            } else {
                0.0
            },
        }
    }

    #[inline(always)]
    fn cell(&self, row: MataReal, col: MataReal) -> Option<usize> {
        Some(before(row, self.row_end)? * self.cols + before(col, self.col_end)?)
    }

    pub(crate) fn size(&self, which: Size) -> MataReal {
        MataReal::new(match which {
            Size::Rows => self.rows as f64,
            Size::Cols => self.cols as f64,
            Size::Length => self.rows as f64 * self.cols as f64,
        })
    }
}

/// Subscript `k`, counted from 0, if it is at least 1 and less than `end`. Decimals do not count,
/// and a missing value is larger than any `end`.
#[inline(always)]
pub(crate) fn before(k: MataReal, end: f64) -> Option<usize> {
    let k = k.to_stata_double();
    (k >= 1.0 && k < end).then(|| k as usize - 1)
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Function {
    Size(Size),
    OfReals(OfReals),
}

/// The matrices and functions of a loop.
pub(crate) struct Surroundings<'a> {
    pub(crate) read: Vec<Cells<&'a [MataReal]>>,
    pub(crate) own: Vec<Cells<&'a mut [MataReal]>>,
    /// `None` for one that is not known yet, or not the built-in function.
    pub(crate) calls: Vec<Option<Function>>,
}

impl Surroundings<'_> {
    /// What `size` says about the matrix, which the loop changes if it `is_own`.
    pub(crate) fn size(&self, size: Size, is_own: bool, matrix: u16) -> MataReal {
        if is_own {
            self.own[matrix as usize].size(size)
        } else {
            self.read[matrix as usize].size(size)
        }
    }
}

/// How a loop stopped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Stop {
    /// Number in [`Plan::exits`].
    pub(crate) exit: u16,
    pub(crate) passes: u64,
    /// A bit for each of [`Plan::calls`] that was called.
    pub(crate) called: u64,
    /// A missing value was written to a matrix.
    pub(crate) wrote_missing: bool,
}

#[inline]
fn of_reals_there(
    around: &Surroundings<'_>,
    call: u16,
    x: MataReal,
    y: Option<MataReal>,
) -> Option<MataReal> {
    match around.calls[call as usize] {
        Some(Function::OfReals(function)) => Some(function.call(x, y)),
        _ => None,
    }
}

impl Compare {
    fn of(op: BinaryOp) -> Option<Self> {
        Some(match op {
            BinaryOp::Lt | BinaryOp::ColonLt => Self::Less,
            BinaryOp::Le | BinaryOp::ColonLe => Self::LessEqual,
            BinaryOp::Gt | BinaryOp::ColonGt => Self::Greater,
            BinaryOp::Ge | BinaryOp::ColonGe => Self::GreaterEqual,
            BinaryOp::Eq | BinaryOp::ColonEq => Self::Equal,
            BinaryOp::Ne | BinaryOp::ColonNe => Self::Unequal,
            _ => return None,
        })
    }

    /// The comparison that holds if this one does not.
    pub(crate) fn opposite(self) -> Self {
        match self {
            Self::Less => Self::GreaterEqual,
            Self::LessEqual => Self::Greater,
            Self::Greater => Self::LessEqual,
            Self::GreaterEqual => Self::Less,
            Self::Equal => Self::Unequal,
            Self::Unequal => Self::Equal,
        }
    }

    /// Missing values are the largest numbers.
    #[inline(always)]
    pub(crate) fn holds(self, a: MataReal, b: MataReal) -> bool {
        let (a, b) = (a.to_stata_double(), b.to_stata_double());
        match self {
            Self::Less => a < b,
            Self::LessEqual => a <= b,
            Self::Greater => a > b,
            Self::GreaterEqual => a >= b,
            Self::Equal => a == b,
            Self::Unequal => a != b,
        }
    }
}

impl ListFunction {
    fn of(name: &str, arguments: Arguments) -> Self {
        match name {
            "min" if arguments == Arguments::Joined => Self::Min,
            "max" if arguments == Arguments::Joined => Self::Max,
            "missing" | "hasmissing" => Self::Missing,
            "nonmissing" => Self::NonMissing,
            "exp" => Self::Exp,
            "ln" | "log" => Self::Ln,
            "sqrt" => Self::Sqrt,
            "abs" => Self::Abs,
            "floor" => Self::Floor,
            "mod" => Self::Mod,
            _ => Self::Other,
        }
    }
}

impl Size {
    fn of(name: &str) -> Option<Self> {
        Some(match name {
            "rows" => Self::Rows,
            "cols" => Self::Cols,
            "length" => Self::Length,
            _ => return None,
        })
    }
}

/// What the runs of all loops share, so that not every run has to get memory.
#[derive(Debug, Default)]
pub(crate) struct Memory {
    pub(crate) numbers: Vec<MataReal>,
    blocks: number_blocks::Memory,
    waits: Vec<Wait>,
}

/// Nothing in it outlives a run.
impl Clone for Memory {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// So many passes, and at least one. `None` if that is no number of passes that a loop can have left.
fn at_least_one(passes: f64) -> Option<u64> {
    (passes > 0.0).then_some((passes as u64).max(1))
}

#[cfg(not(test))]
const fn starts_with_blocks() -> bool {
    false
}

#[cfg(test)]
use tests::starts_with_blocks;

impl Plan {
    /// The instruction that goes on after `stop`.
    pub(crate) fn next(&self, stop: &Stop) -> usize {
        self.exits[stop.exit as usize].pc as usize
    }

    /// Run the loop from the start of a pass until it ends or stops.
    pub(crate) fn run(
        &self,
        memory: &mut Memory,
        around: &mut Surroundings<'_>,
        is_interrupted: &dyn Fn() -> bool,
    ) -> Stop {
        let made = self.passes.load(Ordering::Relaxed);
        if made < PASSES_BEFORE_BLOCKS && !starts_with_blocks() {
            // The first look for the Break key ends the run.
            let stop = self.run_ordered(&self.ordered, memory, around, &|| true);
            self.passes.fetch_add(stop.passes, Ordering::Relaxed);
            return stop;
        }
        if made < PASSES_FOR_BLOCKS && !self.has_enough_left(memory, around) {
            let more = PASSES_FOR_BLOCKS - made;
            return self.run_for(more, &self.ordered, memory, around, is_interrupted);
        }
        if let Some(ordered) = self.with_inner_loops.get() {
            return self.run_ordered(ordered, memory, around, is_interrupted);
        }
        let left = self.all_passes_left(memory, around);
        if let Some(left) = left
            && left < PASSES_FOR_BLOCKS
            && self.with_blocks.get().is_none()
        {
            // If there are far more, the run stops, and the next start knows better.
            return self.run_for(2 * left, &self.ordered, memory, around, is_interrupted);
        }
        let now = Now {
            numbers: &memory.numbers,
            around,
        };
        // A new run promises as many passes as were made until now.
        let passes = match left {
            _ if starts_with_blocks() => u64::MAX,
            left => left.unwrap_or(made),
        };
        let ordered = (self.with_blocks).get_or_init(|| self.in_blocks(now, passes));
        let Some(enough) = ordered.to_write_out else {
            return self.run_ordered(ordered, memory, around, is_interrupted);
        };
        if passes < enough.passes {
            let more = enough.passes.max(2 * made) - made;
            return self.run_for(more, ordered, memory, around, is_interrupted);
        }
        let left = self.passes_left(memory, around);
        if left.is_some_and(|left| left < enough.around) {
            return self.run_ordered(ordered, memory, around, is_interrupted);
        }
        let ordered = (self.with_inner_loops).get_or_init(|| self.in_blocks(now, u64::MAX));
        self.run_ordered(ordered, memory, around, is_interrupted)
    }

    /// The steps with blocks, if the loop makes about so many passes.
    fn in_blocks(&self, now: Now<'_>, passes: u64) -> Ordered {
        let ordered = number_order::order(
            Some((now, passes)),
            &self.code,
            &self.numbers,
            &self.calls,
            &self.sizes,
        );
        #[cfg(any(test, debug_assertions))]
        for steps in [&ordered.steps, &ordered.past_blocks] {
            if steps.is_empty() {
                continue;
            }
            number_order::checks::check_steps(steps, &ordered.blocks, &self.numbers, &self.needs);
        }
        ordered
    }

    /// Run the loop for about `more` passes, at least one. The next start is to decide about blocks
    /// once more.
    fn run_for(
        &self,
        more: u64,
        ordered: &Ordered,
        memory: &mut Memory,
        around: &mut Surroundings<'_>,
        is_interrupted: &dyn Fn() -> bool,
    ) -> Stop {
        let most = more.div_ceil(PASSES_PER_LOOK).max(1);
        let looks = std::cell::Cell::new(0);
        let before = self.passes_left(memory, around);
        let stop = self.run_ordered(ordered, memory, around, &|| {
            looks.set(looks.get() + 1);
            if looks.get() >= most {
                return true;
            }
            let is_break = is_interrupted();
            #[cfg(test)]
            tests::BREAKS_BEFORE_BLOCKS
                .set(tests::BREAKS_BEFORE_BLOCKS.get() + u64::from(is_break));
            is_break
        });
        self.passes.fetch_add(stop.passes, Ordering::Relaxed);
        if looks.get() >= most
            && let Some(before) = before
            && let Some(left) = self.passes_left(memory, around)
        {
            let passes_per_pass = stop.passes as f64 / (before - left).max(1.0);
            (self.passes_per_pass).store(passes_per_pass.to_bits(), Ordering::Relaxed);
        }
        stop
    }

    /// About how many passes this run has left with those of inner loops, and at least 1. Each pass
    /// has as many of these as there were until the last run stopped in [`Self::run_for`], which may
    /// not have been this one. `None` if nobody knows, and if the run went on after the last two of
    /// these numbers: the loop changes its limit, or hardly ever its variable.
    fn all_passes_left(&self, memory: &Memory, around: &Surroundings<'_>) -> Option<u64> {
        let passes_per_pass = self.passes_per_pass.load(Ordering::Relaxed);
        let guesses = self.guesses.load(Ordering::Relaxed);
        if passes_per_pass == 0 || guesses >= MOST_GUESSES {
            self.guesses.store(0, Ordering::Relaxed);
            return None;
        }
        self.guesses.store(guesses + 1, Ordering::Relaxed);
        self.passes_per_pass.store(0, Ordering::Relaxed);
        let left = self.passes_left(memory, around)?;
        at_least_one(left * f64::from_bits(passes_per_pass))
    }

    /// Whether this run has so many passes left that blocks are worth what it takes to write them.
    /// Not if nobody knows.
    fn has_enough_left(&self, memory: &Memory, around: &Surroundings<'_>) -> bool {
        if self.with_blocks.get().is_some() || starts_with_blocks() {
            return true;
        }
        let left = self.passes_left(memory, around);
        left.is_some_and(|left| !self.ordered.has_inner && left >= PASSES_FOR_BLOCKS as f64)
    }

    /// See [`Ordered::passes_left`].
    fn passes_left(&self, memory: &Memory, around: &Surroundings<'_>) -> Option<f64> {
        let size = |which: u16| {
            let (call, is_own, matrix) = self.sizes[which as usize];
            Some(around.size(self.calls[call as usize].size?, is_own, matrix))
        };
        (self.ordered).passes_left(&memory.numbers, &self.numbers, size)
    }

    fn run_ordered(
        &self,
        ordered: &Ordered,
        memory: &mut Memory,
        around: &mut Surroundings<'_>,
        is_interrupted: &dyn Fn() -> bool,
    ) -> Stop {
        memory.waits.clear();
        (memory.waits).extend(ordered.blocks.iter().map(BlockLoop::first_wait));
        #[cfg(test)]
        if tests::RUNS_TWICE.get() {
            return self.check(ordered, memory, around, is_interrupted);
        }
        self.run_steps(ordered, memory, around, is_interrupted)
    }

    /// Run the loop, and once more one step after the other as the bytecode has them. Both must
    /// leave the same numbers, cells and end.
    #[cfg(test)]
    fn check(
        &self,
        ordered: &Ordered,
        memory: &mut Memory,
        around: &mut Surroundings<'_>,
        is_interrupted: &dyn Fn() -> bool,
    ) -> Stop {
        let mut plain = Memory {
            numbers: memory.numbers.clone(),
            ..Memory::default()
        };
        let mut own: Vec<Vec<MataReal>> = around.own.iter().map(|m| m.cells.to_vec()).collect();
        let was_interrupted = std::cell::Cell::new(false);
        let stop = self.run_steps(ordered, memory, around, &|| {
            was_interrupted.set(is_interrupted());
            was_interrupted.get()
        });
        if was_interrupted.get() {
            return stop;
        }
        let mut around_plain = Surroundings {
            read: (around.read.iter())
                .map(|m| Cells::new(m.cells, (m.rows, m.cols)))
                .collect(),
            own: (around.own.iter().zip(&mut own))
                .map(|(m, cells)| Cells::new(cells.as_mut_slice(), (m.rows, m.cols)))
                .collect(),
            calls: around.calls.clone(),
        };
        let code = Ordered::plain(self.code.clone());
        let plain_stop = self.run_steps(&code, &mut plain, &mut around_plain, &|| false);
        let bits = |list: &[MataReal]| -> Vec<u64> {
            list.iter().map(|x| x.to_stata_double().to_bits()).collect()
        };
        let variables = |numbers: &[MataReal]| -> Vec<(u16, u64)> {
            let number = |place: Place| numbers[place as usize].to_stata_double().to_bits();
            (self
                .changed
                .iter()
                .map(|&(local, place)| (local, number(place))))
            .collect()
        };
        assert_eq!(stop, plain_stop, "{self:#?}");
        assert_eq!(
            variables(&memory.numbers),
            variables(&plain.numbers),
            "{self:#?}"
        );
        for (cells, plain) in around.own.iter().zip(&own) {
            assert_eq!(bits(cells.cells), bits(plain), "{self:#?}");
        }
        stop
    }

    fn run_steps(
        &self,
        ordered: &Ordered,
        memory: &mut Memory,
        around: &mut Surroundings<'_>,
        is_interrupted: &dyn Fn() -> bool,
    ) -> Stop {
        let Memory {
            numbers,
            blocks,
            waits,
        } = memory;
        let numbers = &mut numbers[..self.numbers.len()];
        let mut code = ordered.steps.as_slice();
        let mut at = 0;
        // Numbers of their own, which stay in registers.
        let (mut passes, mut called, mut wrote_missing) = (0u64, 0u64, false);
        macro_rules! stop {
            ($exit:expr) => {
                Stop {
                    exit: $exit,
                    passes,
                    called,
                    wrote_missing,
                }
            };
        }
        macro_rules! number {
            ($place:expr) => {
                numbers[$place as usize]
            };
        }
        macro_rules! or_leave {
            ($value:expr, $exit:expr) => {
                match $value {
                    Some(value) => value,
                    None => return stop!($exit),
                }
            };
        }
        let look_after = |passes: u64| (passes / PASSES_PER_LOOK + 1) * PASSES_PER_LOOK;
        let mut next_look = PASSES_PER_LOOK;
        /// Count a pass. Now and then, look for the Break key and whether the next passes can be made
        /// in blocks.
        macro_rules! count_pass {
            ($exit:expr) => {
                passes += 1;
                if passes >= next_look {
                    if passes.is_multiple_of(PASSES_PER_LOOK) && is_interrupted() {
                        return stop!($exit);
                    }
                    next_look = look_after(passes);
                    if let Some(which) = ordered.blocks_at($exit) {
                        if passes >= waits[which].until {
                            at = ordered.blocks[which].start as usize;
                            continue;
                        }
                        next_look = next_look.min(waits[which].until);
                    }
                }
            };
        }
        loop {
            let step = code[at];
            at += 1;
            match step {
                Do::Copy { dst, from } => number!(dst) = number!(from),
                Do::Add { dst, a, b } => {
                    number!(dst) = arith(number!(a), number!(b), |a, b| a + b);
                }
                Do::Subtract { dst, a, b } => {
                    number!(dst) = arith(number!(a), number!(b), |a, b| a - b);
                }
                Do::Multiply { dst, a, b } => {
                    number!(dst) = arith(number!(a), number!(b), |a, b| a * b);
                }
                Do::Divide { dst, a, b } => {
                    let divide = |a, b| if b == 0.0 { f64::NAN } else { a / b };
                    number!(dst) = arith(number!(a), number!(b), divide);
                }
                Do::Other { op, dst, a, b } => {
                    let value = scalar_binary_real(op, number!(a), number!(b));
                    number!(dst) = value.expect("an operator on scalars");
                }
                Do::Compare { how, dst, a, b } => {
                    number!(dst) = real_bool(how.holds(number!(a), number!(b)));
                }
                Do::Negate { dst, from } => number!(dst) = unary_real(number!(from), |x| -x),
                Do::Not { dst, from } => number!(dst) = real_bool(!truth(number!(from))),
                Do::AddOne { place } => number!(place) = unary_real(number!(place), |x| x + 1.0),
                Do::SubtractOne { place } => {
                    number!(place) = unary_real(number!(place), |x| x + -1.0);
                }
                Do::Cell {
                    dst,
                    matrix,
                    row,
                    col,
                    exit,
                } => {
                    let m = &around.read[matrix as usize];
                    let cell = or_leave!(m.cell(number!(row), number!(col)), exit);
                    number!(dst) = m.cells[cell];
                }
                Do::Item {
                    dst,
                    matrix,
                    at,
                    exit,
                } => {
                    let m = &around.read[matrix as usize];
                    number!(dst) = m.cells[or_leave!(before(number!(at), m.item_end), exit)];
                }
                Do::OwnCell {
                    dst,
                    matrix,
                    row,
                    col,
                    exit,
                } => {
                    let m = &around.own[matrix as usize];
                    let cell = or_leave!(m.cell(number!(row), number!(col)), exit);
                    number!(dst) = m.cells[cell];
                }
                Do::OwnItem {
                    dst,
                    matrix,
                    at,
                    exit,
                } => {
                    let m = &around.own[matrix as usize];
                    number!(dst) = m.cells[or_leave!(before(number!(at), m.item_end), exit)];
                }
                Do::SetCell {
                    from,
                    matrix,
                    row,
                    col,
                    exit,
                } => {
                    let m = &mut around.own[matrix as usize];
                    let cell = or_leave!(m.cell(number!(row), number!(col)), exit);
                    let value = number!(from);
                    wrote_missing |= value.is_missing();
                    m.cells[cell] = value;
                }
                Do::SetItem {
                    from,
                    matrix,
                    at,
                    exit,
                } => {
                    let m = &mut around.own[matrix as usize];
                    let item = or_leave!(before(number!(at), m.item_end), exit);
                    let value = number!(from);
                    wrote_missing |= value.is_missing();
                    m.cells[item] = value;
                }
                Do::Size { dst, which, exit } => {
                    let (call, is_own, matrix) = self.sizes[which as usize];
                    let Some(Function::Size(size)) = around.calls[call as usize] else {
                        return stop!(exit);
                    };
                    number!(dst) = if is_own {
                        around.own[matrix as usize].size(size)
                    } else {
                        around.read[matrix as usize].size(size)
                    };
                    called |= 1 << call;
                }
                Do::CallOne { dst, call, x, exit } => {
                    let value = of_reals_there(around, call, number!(x), None);
                    number!(dst) = or_leave!(value, exit);
                    called |= 1 << call;
                }
                Do::CallTwo {
                    dst,
                    call,
                    x,
                    y,
                    exit,
                } => {
                    let value = of_reals_there(around, call, number!(x), Some(number!(y)));
                    number!(dst) = or_leave!(value, exit);
                    called |= 1 << call;
                }
                Do::Jump { to } => at = to as usize,
                Do::Back { to, exit } => {
                    count_pass!(exit);
                    at = to as usize;
                }
                Do::Unless { condition, to } => {
                    if !truth(number!(condition)) {
                        at = to as usize;
                    }
                }
                Do::UnlessCompare { how, a, b, to } => {
                    if !how.holds(number!(a), number!(b)) {
                        at = to as usize;
                    }
                }
                Do::Leave { exit } => return stop!(exit),
                Do::Count { exit } => {
                    count_pass!(exit);
                }
                Do::Again {
                    how,
                    a,
                    b,
                    exit,
                    to,
                } => {
                    count_pass!(exit);
                    if how.holds(number!(a), number!(b)) {
                        at = to as usize;
                    }
                }
                Do::IfCompare { how, a, b, to } => {
                    if how.holds(number!(a), number!(b)) {
                        at = to as usize;
                    }
                }
                Do::Next {
                    place,
                    is_more,
                    how,
                    limit,
                    exit,
                    to,
                } => {
                    let one = if is_more { 1.0 } else { -1.0 };
                    let value = unary_real(number!(place), |x| x + one);
                    number!(place) = value;
                    count_pass!(exit);
                    if how.holds(value, number!(limit)) {
                        at = to as usize;
                    }
                }
                Do::CopyTwo {
                    dst,
                    from,
                    second,
                    second_from,
                } => {
                    number!(dst) = number!(from);
                    number!(second) = number!(second_from);
                }
                Do::OwnItemBefore {
                    dst,
                    a,
                    b,
                    value,
                    matrix,
                    exit,
                } => {
                    let at = arith(number!(a), number!(b), |a, b| a - b);
                    number!(value) = at;
                    let m = &around.own[matrix as usize];
                    number!(dst) = m.cells[or_leave!(before(at, m.item_end), exit)];
                }
                Do::AddItem {
                    dst,
                    a,
                    value,
                    matrix,
                    at,
                    exit,
                } => {
                    let m = &around.read[matrix as usize];
                    let cell = m.cells[or_leave!(before(number!(at), m.item_end), exit)];
                    number!(value) = cell;
                    number!(dst) = arith(number!(a), cell, |a, b| a + b);
                }
                Do::AddCell {
                    dst,
                    a,
                    value,
                    matrix,
                    row,
                    col,
                    exit,
                } => {
                    let m = &around.read[matrix as usize];
                    let cell = m.cells[or_leave!(m.cell(number!(row), number!(col)), exit)];
                    number!(value) = cell;
                    number!(dst) = arith(number!(a), cell, |a, b| a + b);
                }
                Do::MultiplyItem {
                    dst,
                    a,
                    value,
                    matrix,
                    at,
                    exit,
                } => {
                    let m = &around.read[matrix as usize];
                    let cell = m.cells[or_leave!(before(number!(at), m.item_end), exit)];
                    number!(value) = cell;
                    number!(dst) = arith(number!(a), cell, |a, b| a * b);
                }
                Do::MultiplyCell {
                    dst,
                    a,
                    value,
                    matrix,
                    row,
                    col,
                    exit,
                } => {
                    let m = &around.read[matrix as usize];
                    let cell = m.cells[or_leave!(m.cell(number!(row), number!(col)), exit)];
                    number!(value) = cell;
                    number!(dst) = arith(number!(a), cell, |a, b| a * b);
                }
                Do::AddProduct {
                    dst,
                    a,
                    value,
                    b,
                    c,
                } => {
                    let product = arith(number!(b), number!(c), |b, c| b * c);
                    number!(value) = product;
                    number!(dst) = arith(number!(a), product, |a, b| a + b);
                }
                Do::AddUnless {
                    how,
                    dst,
                    a,
                    b,
                    limit,
                    to,
                } => {
                    let value = arith(number!(a), number!(b), |a, b| a + b);
                    number!(dst) = value;
                    if !how.holds(value, number!(limit)) {
                        at = to as usize;
                    }
                }
                Do::ItemUnless {
                    how,
                    dst,
                    matrix,
                    at: subscript,
                    limit,
                    exit,
                    to,
                } => {
                    let m = &around.read[matrix as usize];
                    let cell = m.cells[or_leave!(before(number!(subscript), m.item_end), exit)];
                    number!(dst) = cell;
                    if !how.holds(cell, number!(limit)) {
                        at = to as usize;
                    }
                }
                Do::UnlessBoth {
                    how,
                    a,
                    b,
                    second,
                    c,
                    d,
                    to,
                } => {
                    let holds = how.holds(number!(a), number!(b));
                    if !(holds && second.holds(number!(c), number!(d))) {
                        at = to as usize;
                    }
                }
                Do::Blocks { which } => {
                    #[cfg(test)]
                    tests::COMES_TO_BLOCKS.set(tests::COMES_TO_BLOCKS.get() + 1);
                    let wait = &mut waits[which as usize];
                    let lp = &ordered.blocks[which as usize];
                    if passes < wait.until || !lp.is_worth_it(numbers) {
                        next_look = look_after(passes);
                        if passes < wait.until {
                            next_look = next_look.min(wait.until);
                        }
                        continue;
                    }
                    let mut stop = stop!(lp.exit);
                    let made = lp.run(wait, numbers, around, blocks, &mut stop, is_interrupted);
                    Stop {
                        passes,
                        called,
                        wrote_missing,
                        ..
                    } = stop;
                    next_look = look_after(passes).min(wait.until);
                    match made {
                        Made::Nothing => {}
                        Made::OtherInnerPasses => {
                            if which == 0 && !ordered.past_blocks.is_empty() {
                                code = &ordered.past_blocks;
                            }
                        }
                        Made::Passes => at = lp.start as usize,
                        Made::UntilBreak => return stop,
                    }
                }
            }
        }
    }

    /// Translate the loop `lp` of `func`. `None` if no pass can stay in the translation. Without
    /// `with_members`, an instruction that uses one leads out of the loop.
    fn of(func: &BytecodeFunc, lp: &BcLoopMeta, with_members: bool) -> Option<Self> {
        let pcs = lp.header_pc as usize..lp.exit_pc as usize;
        if pcs.len() > MOST_INSTRUCTIONS {
            return None;
        }
        let mut meetings = BTreeSet::new();
        for _ in 0..MOST_READS {
            let mut reader = Reader::new(func, pcs.start, meetings);
            reader.with_members = with_members;
            for pc in pcs.clone() {
                reader.read(pc);
            }
            reader.leave();
            if reader.is_lost {
                return None;
            }
            if reader.is_complete {
                return reader.finish(lp.exit_pc);
            }
            meetings = reader.meetings;
        }
        None
    }
}

/// A subscripted matrix, or a function, whose arguments are being read.
#[derive(Debug, Clone, PartialEq)]
enum Waiting {
    Cell {
        local: u16,
        is_vector: bool,
        subscripts: Vec<Place>,
    },
    Call {
        callee_idx: u16,
        arguments: Vec<Place>,
        matrix: Option<u16>,
        /// The two arguments stand in one matrix.
        is_joined: bool,
    },
    /// An instance, and the members on the way to the one that is meant: `field_idx` and `ic_idx`.
    Part {
        base: u16,
        path: Vec<(u16, u16)>,
        is_changed: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Scalar(Place),
    /// A matrix, and whether the loop changes it.
    Matrix(bool),
}

/// `(a, b)` or `(a \ b)`, where `a` can stand for several numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pair {
    a: Place,
    b: Place,
    /// The rows and columns of the matrix that nobody makes.
    shape: (usize, usize),
}

/// What was known before the statement part that is being read.
#[derive(Debug, Clone, Default)]
struct Before {
    pc: u32,
    steps: usize,
    /// How long [`Reader::old_kinds`] was.
    kinds: usize,
    held: BTreeMap<u16, Place>,
    exit: Option<u16>,
}

/// What is known at an instruction after one way to it.
///
/// A place in it is a constant, a variable, or the result of one step: no step on the way changes it
/// after that. If a variable changes, what stands for its old number moves first ([`Reader::changed`]).
#[derive(Debug, Clone, Default, PartialEq)]
struct State {
    /// Where the value of a temporary register is. One that is not here has no value any more.
    held: BTreeMap<u16, Place>,
    waiting: Vec<Waiting>,
    /// Temporary registers with `(a, b)`, which only `min()` and `max()` read.
    pairs: BTreeMap<u16, Pair>,
    /// The new numbers of variables that change while something waits. They get them when nothing
    /// waits any more: until then a step can lead back to the start of the statement part, which
    /// changes them once more.
    moved: BTreeMap<u16, Place>,
}

/// What a value in a [`State`] is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Use {
    Register(u16),
    /// The number of one that waits, and of its subscript or argument.
    Waiting(usize, usize),
    /// A register with a pair, and whether this is the second number of it.
    Pair(u16, bool),
    /// A variable that has moved.
    Moved(u16),
    /// No value: only later instructions lead to this start of a pass.
    Start,
}

impl State {
    fn values(&mut self) -> impl Iterator<Item = (Use, &mut Place)> {
        let held = (self.held.iter_mut()).map(|(&reg, place)| (Use::Register(reg), place));
        let waiting = self
            .waiting
            .iter_mut()
            .enumerate()
            .flat_map(|(which, waiting)| {
                let places = match waiting {
                    Waiting::Cell { subscripts, .. } => subscripts.as_mut_slice(),
                    Waiting::Call { arguments, .. } => arguments.as_mut_slice(),
                    Waiting::Part { .. } => &mut [],
                };
                (places.iter_mut().enumerate())
                    .map(move |(n, place)| (Use::Waiting(which, n), place))
            });
        let pairs = self.pairs.iter_mut().flat_map(|(&reg, Pair { a, b, .. })| {
            [(Use::Pair(reg, false), a), (Use::Pair(reg, true), b)]
        });
        let moved = (self.moved.iter_mut()).map(|(&local, place)| (Use::Moved(local), place));
        held.chain(waiting).chain(pairs).chain(moved)
    }

    /// What waits, whatever the places of its values.
    fn form(&self) -> State {
        let mut form = self.clone();
        form.held.clear();
        form.moved.clear();
        form.values().for_each(|(_, place)| *place = 0);
        form
    }
}

/// A way to an instruction further on.
#[derive(Debug)]
struct Way {
    /// The step that jumps there.
    step: usize,
    state: State,
    /// [`Reader::before`] of what waits.
    before: Before,
}

struct Reader<'a> {
    func: &'a BytecodeFunc,
    first: usize,
    /// Whether a later instruction leads back to the instruction, for all from `first` on.
    is_head: Vec<bool>,
    /// The step that each instruction from `first` on begins with.
    starts: Vec<Option<u32>>,
    code: Vec<Do>,
    /// Where the steps begin that follow the last instruction at which ways met. The ones before
    /// belong to one of these ways: to move or to leave out one of them would miss the others.
    since_target: usize,
    numbers: Vec<Holds>,
    kinds: BTreeMap<u16, Kind>,
    /// What was there before each change of `kinds`.
    old_kinds: Vec<(u16, Option<Kind>)>,
    changed: BTreeSet<u16>,
    exits: Vec<Exit>,
    calls: Vec<Call>,
    with_members: bool,
    /// The members that have numbers as variables, from `func.num_regs` on.
    members: Vec<Member>,
    /// The function and the variable of each [`Do::Size`].
    sizes: Vec<(u16, u16)>,
    /// Where each of them is.
    size_places: Vec<Place>,
    /// What is known here.
    state: State,
    /// The ways to instructions further on, by these.
    ways: BTreeMap<usize, Vec<Way>>,
    /// Instructions at which ways meet that have a value at different places. Each of them gets a
    /// place of its own for that, to which every way brings the value.
    meetings: BTreeSet<(usize, Use)>,
    /// These places. Only the ways to a meeting write there, each time that they lead to it, and
    /// nothing may still stand for the number before that then: see [`Self::bring`].
    homes: BTreeMap<(usize, Use), Place>,
    /// The instructions behind the loop to which it leads, and what is known there.
    ends: BTreeMap<u32, BTreeMap<u16, Place>>,
    /// Steps, without the places of their results, and where these are. What such a step reads has
    /// not changed since.
    known: Vec<(Do, Place)>,
    /// Steps `a & b` and `a | b` that are the only ones to read `a` and `b`.
    joined: Vec<Do>,
    before: Before,
    /// Steps can be reached here.
    is_reached: bool,
    /// Nothing was added to `meetings`: the steps can be used.
    is_complete: bool,
    /// The instructions are not as this expects them.
    is_lost: bool,
    #[cfg(any(test, debug_assertions))]
    facts: checks::Facts,
}

impl<'a> Reader<'a> {
    fn new(func: &'a BytecodeFunc, first: usize, meetings: BTreeSet<(usize, Use)>) -> Self {
        let mut is_head = vec![false; func.ops.len() + 1 - first];
        is_head[0] = true;
        for (pc, op) in func.ops.iter().enumerate() {
            if let BcOp::Jump { target }
            | BcOp::JumpBack { target }
            | BcOp::JumpIfFalse { target, .. }
            | BcOp::JumpIfNotOptBuiltin { target, .. } = *op
                && target as usize <= pc
                && let Some(is_head) = (target as usize)
                    .checked_sub(first)
                    .and_then(|i| is_head.get_mut(i))
            {
                *is_head = true;
            }
        }
        Self {
            func,
            first,
            is_head,
            starts: Vec::new(),
            code: Vec::new(),
            since_target: 0,
            numbers: Vec::new(),
            kinds: BTreeMap::new(),
            old_kinds: Vec::new(),
            changed: BTreeSet::new(),
            exits: Vec::new(),
            calls: Vec::new(),
            with_members: true,
            members: Vec::new(),
            sizes: Vec::new(),
            size_places: Vec::new(),
            state: State::default(),
            ways: BTreeMap::new(),
            meetings,
            homes: BTreeMap::new(),
            ends: BTreeMap::new(),
            known: Vec::new(),
            joined: Vec::new(),
            before: Before::default(),
            is_reached: true,
            is_complete: true,
            is_lost: false,
            #[cfg(any(test, debug_assertions))]
            facts: checks::Facts::of(func),
        }
    }

    fn read(&mut self, pc: usize) {
        self.meet(pc);
        let start = self.is_reached.then_some(self.code.len() as u32);
        self.starts.push(start);
        if !self.is_reached {
            return;
        }
        if self.state.waiting.is_empty() {
            self.before = Before {
                pc: pc as u32,
                steps: self.code.len(),
                kinds: self.old_kinds.len(),
                held: self.state.held.clone(),
                exit: None,
            };
        }
        let has_read = self.instruction(pc).and_then(|()| self.settle());
        if has_read.is_none() {
            self.give_up();
        }
        #[cfg(any(test, debug_assertions))]
        self.check_state(pc);
    }

    /// The ways to the instruction `pc` meet. This is all that decides what is known after that:
    ///
    /// - What stands at the same place after every way stays there.
    /// - A variable that only some of the ways have moved is where it was after the others.
    /// - A register that one of the ways has no value of has none here. Nothing reads it.
    /// - A value at different places gets a place for this meeting, to which each way brings it: see
    ///   [`Self::bring`]. The steps of the ways are there already if this is news, so the loop is
    ///   read once more.
    /// - At the start of a pass, nobody knows yet what the later way leads there with. No register
    ///   may have a value there. None has one between two statements.
    /// - No step before this one may be moved or left out after it.
    fn meet(&mut self, pc: usize) {
        let mut ways = self.ways.remove(&pc).unwrap_or_default();
        let is_head = self.is_head[pc - self.first];
        if ways.is_empty() && !self.is_reached {
            if self.meetings.contains(&(pc, Use::Start)) {
                self.start_here();
            }
            return;
        }
        if ways.is_empty() && !is_head {
            return;
        }
        if self.is_reached {
            self.bring(pc, true);
            ways.push(Way {
                step: self.code.len(),
                state: std::mem::take(&mut self.state),
                before: std::mem::take(&mut self.before),
            });
        }
        let moved = ways.iter().flat_map(|way| way.state.moved.keys().copied());
        for local in moved.collect::<BTreeSet<_>>() {
            let Some(place) = self.variable(local) else {
                continue;
            };
            for way in &mut ways {
                way.state.moved.entry(local).or_insert(place);
            }
        }
        let mut ways = ways.into_iter();
        let Some(Way {
            mut state, before, ..
        }) = ways.next()
        else {
            return;
        };
        let form = state.form();
        let mut has_one_form = true;
        let mut differ = BTreeSet::new();
        for mut way in ways {
            has_one_form &= way.state.form() == form;
            self.is_lost |= !state.waiting.is_empty() && way.before.pc != before.pc;
            state.held.retain(|reg, _| way.state.held.contains_key(reg));
            let others: BTreeMap<Use, Place> =
                (way.state.values().map(|(of, place)| (of, *place))).collect();
            let other = state
                .values()
                .filter(|(of, place)| others.get(of) != Some(place));
            differ.extend(other.map(|(of, _)| of));
        }
        self.is_lost |= is_head && !(state.held.is_empty() && state.waiting.is_empty());
        if !has_one_form {
            // As `rows(a ? A : 3)`. All of the statement part is given up.
            self.is_lost |= state.waiting.is_empty();
            self.before = before;
            self.give_up();
            return;
        }
        for (of, place) in state.values() {
            if differ.contains(&of) {
                self.is_complete &= !self.meetings.insert((pc, of));
                *place = self.home(pc, of);
            }
        }
        self.state = state;
        self.before = before;
        self.start_here();
    }

    /// No step before the next one may be moved or left out after it, and no result is known.
    fn start_here(&mut self) {
        self.known.clear();
        self.since_target = self.code.len();
        #[cfg(any(test, debug_assertions))]
        self.facts.ways.clone_from(&self.code);
        self.is_reached = true;
    }

    /// The place for the value `of` something where ways meet at `pc`.
    fn home(&mut self, pc: usize, of: Use) -> Place {
        if let Some(&home) = self.homes.get(&(pc, of)) {
            return home;
        }
        // Without a place left, the plan is dropped (see `finish`).
        let home = self.new_place(Holds::Temporary).unwrap_or(Place::MAX);
        self.homes.insert((pc, of), home);
        home
    }

    /// The values that the way from here to `to` has to bring to other places, where they are, and
    /// these places.
    fn values_for(&mut self, to: usize) -> Vec<(Use, Place, Place)> {
        let moved = self.meetings.iter().filter_map(|&(pc, of)| match of {
            Use::Moved(local) if pc == to => Some(local),
            _ => None,
        });
        for local in moved.collect::<Vec<_>>() {
            if let Some(place) = self.variable(local) {
                self.state.moved.entry(local).or_insert(place);
            }
        }
        let meetings = &self.meetings;
        let values = (self.state.values()).filter(|(of, _)| meetings.contains(&(to, *of)));
        let values: Vec<(Use, Place)> = values.map(|(of, place)| (of, *place)).collect();
        (values.into_iter())
            .map(|(of, from)| (of, from, self.home(to, of)))
            .collect()
    }

    /// Bring what the meeting at `to` needs to its places. The last step can give its value to
    /// such a place at once if it `can_move`.
    fn bring(&mut self, to: usize, can_move: bool) {
        for (of, from, home) in self.values_for(to) {
            if from == home {
                continue;
            }
            // Another value is still there. No code that is known leads here.
            self.is_lost |= !self.is_free(home, None);
            self.forget(home);
            match self.last_for(from, Some(of)).filter(|_| can_move) {
                Some(step) => {
                    self.code.pop();
                    self.forget(from);
                    self.push(step.with_result(home));
                }
                None => self.push(Do::Copy { dst: home, from }),
            }
            let brought = self.state.values().filter(|value| value.0 == of);
            brought.for_each(|(_, place)| *place = home);
        }
    }

    /// The last step leads to the instruction `to`, with this state.
    fn go(&mut self, from: usize, to: usize, state: State) {
        // The start of a pass knows what it needs.
        if to > from {
            let before = if state.waiting.is_empty() {
                Before::default()
            } else {
                self.before.clone()
            };
            self.ways.entry(to).or_default().push(Way {
                step: self.code.len() - 1,
                state,
                before,
            });
        }
    }

    /// The ways out of the loop.
    fn leave(&mut self) {
        // The last instruction leads back to the start of a pass.
        self.is_lost |= self.is_reached;
        while let Some(&to) = self.ways.keys().next() {
            self.meet(to);
            if std::mem::take(&mut self.is_reached) {
                let state = std::mem::take(&mut self.state);
                self.is_lost |= !state.waiting.is_empty() || !state.pairs.is_empty();
                self.ends.insert(to as u32, state.held);
            }
        }
    }

    /// Every step is added here.
    fn push(&mut self, step: Do) {
        #[cfg(any(test, debug_assertions))]
        self.check_change(&step);
        self.code.push(step);
    }

    /// Leave the loop before the statement part that is being read.
    fn give_up(&mut self) {
        self.state = State::default();
        self.code.truncate(self.before.steps);
        for ways in self.ways.values_mut() {
            ways.retain(|way| way.step < self.before.steps);
        }
        while self.old_kinds.len() > self.before.kinds
            && let Some((reg, old)) = self.old_kinds.pop()
        {
            match old {
                Some(kind) => self.kinds.insert(reg, kind),
                None => self.kinds.remove(&reg),
            };
        }
        let exit = self.exit();
        self.push(Do::Leave { exit });
        self.is_reached = false;
    }

    /// The exit before the statement part that is being read.
    fn exit(&mut self) -> u16 {
        #[cfg(any(test, debug_assertions))]
        self.check_exit();
        if let Some(exit) = self.before.exit {
            return exit;
        }
        let exit = self.new_exit(self.before.pc, self.before.held.clone());
        self.before.exit = Some(exit);
        exit
    }

    fn new_exit(&mut self, pc: u32, temporaries: BTreeMap<u16, Place>) -> u16 {
        self.exits.push(Exit {
            pc,
            temporaries: temporaries.into_iter().collect(),
        });
        // More than 65,535 exits do not fit into `MOST_INSTRUCTIONS`.
        (self.exits.len() - 1) as u16
    }

    fn new_place(&mut self, holds: Holds) -> Option<Place> {
        let place = Place::try_from(self.numbers.len()).ok()?;
        self.numbers.push(holds);
        Some(place)
    }

    fn is_temporary(&self, reg: u16) -> bool {
        (self.func.num_locals..self.func.num_regs).contains(&reg)
    }

    /// The number as a variable of the member that `path` leads to. Without a path, `base` itself.
    fn member(&mut self, base: u16, path: &[(u16, u16)]) -> Option<u16> {
        if path.is_empty() {
            return Some(base);
        }
        if !self.with_members || path.len() > MAX_STEPS {
            return None;
        }
        let is_it = |member: &Member| {
            let fields = member.path.iter().map(|step| step.field_idx);
            member.base == base && fields.eq(path.iter().map(|&(field_idx, _)| field_idx))
        };
        let place = match self.members.iter().position(is_it) {
            Some(place) => place,
            None => {
                let step = |&(field_idx, _): &(u16, u16)| MemberStep {
                    field_idx,
                    caches: Vec::new(),
                };
                let path = path.iter().map(step).collect();
                self.members.push(Member { base, path });
                self.members.len() - 1
            }
        };
        for (step, &(_, cache)) in self.members[place].path.iter_mut().zip(path) {
            if !step.caches.contains(&cache) {
                step.caches.push(cache);
            }
        }
        self.func.num_regs.checked_add(u16::try_from(place).ok()?)
    }

    /// The member that has just been named without a subscript, and whether it is to be changed.
    fn named(&mut self) -> Option<(u16, bool)> {
        let Waiting::Part {
            base,
            path,
            is_changed,
        } = self.state.waiting.pop()?
        else {
            return None;
        };
        Some((self.member(base, &path)?, is_changed))
    }

    /// Where the scalar in `reg` is.
    fn number(&mut self, reg: u16) -> Option<Place> {
        if self.is_temporary(reg) {
            // A pair is not a number.
            let is_number = !self.state.pairs.contains_key(&reg);
            return (self.state.held.get(&reg)).copied().filter(|_| is_number);
        }
        match self.state.moved.get(&reg) {
            Some(place) => Some(*place),
            None => self.variable(reg),
        }
    }

    /// The place of the scalar variable `reg`, whether or not it gets a new number.
    fn variable(&mut self, reg: u16) -> Option<Place> {
        match self.kinds.get(&reg) {
            Some(Kind::Scalar(place)) => Some(*place),
            Some(Kind::Matrix(_)) => None,
            None => {
                let known = self.numbers.iter().position(|&n| n == Holds::Local(reg));
                let place = match known {
                    Some(place) => place as Place,
                    None => self.new_place(Holds::Local(reg))?,
                };
                self.becomes(reg, Kind::Scalar(place));
                Some(place)
            }
        }
    }

    /// [`Self::number`], which may be the last that is needed of a temporary register.
    fn operand(&mut self, reg: u16, is_last: bool) -> Option<Place> {
        let place = self.number(reg)?;
        if is_last {
            self.state.held.remove(&reg);
        }
        Some(place)
    }

    fn matrix(&mut self, local: u16, is_changed: bool) -> Option<()> {
        if self.is_temporary(local) {
            return None;
        }
        match self.kinds.get(&local) {
            Some(Kind::Scalar(_)) => return None,
            Some(Kind::Matrix(was_changed)) if *was_changed || !is_changed => {}
            _ => self.becomes(local, Kind::Matrix(is_changed)),
        }
        Some(())
    }

    fn becomes(&mut self, reg: u16, kind: Kind) {
        let old = self.kinds.insert(reg, kind);
        self.old_kinds.push((reg, old));
    }

    fn constant(&mut self, k: u16) -> Option<Place> {
        let known = self.numbers.iter().position(|&n| n == Holds::Constant(k));
        match known {
            Some(place) => Some(place as Place),
            None => self.new_place(Holds::Constant(k)),
        }
    }

    /// The place with the number 1.
    fn one(&mut self) -> Option<Place> {
        match self.numbers.iter().position(|&n| n == Holds::One) {
            Some(place) => Some(place as Place),
            None => self.new_place(Holds::One),
        }
    }

    /// The place of the result of `step`, which has none yet. A step that is known has made it.
    fn value(&mut self, step: Do) -> Option<Place> {
        let known = self.known.iter().find(|(known, _)| *known == step.plain());
        if let Some(&(_, place)) = known {
            return Some(place);
        }
        let place = self.new_place(Holds::Temporary)?;
        self.push(step.with_result(place));
        // A jump may stand for a condition: see `leave_unless`.
        let is_condition = matches!(
            step,
            Do::Compare { .. }
                | Do::Other {
                    op: BinaryOp::And | BinaryOp::ColonAnd | BinaryOp::Or | BinaryOp::ColonOr,
                    ..
                }
        );
        if !is_condition {
            self.known.push((step.plain(), place));
        }
        Some(place)
    }

    /// The number at `place` changes.
    fn forget(&mut self, changed: Place) {
        (self.known)
            .retain(|(step, place)| *place != changed && step.reads().all(|read| read != changed));
    }

    /// The steps that every way to the next one has made, and that nobody goes back behind.
    fn sure_steps(&self) -> &[Do] {
        let since = if self.state.waiting.is_empty() {
            self.since_target
        } else {
            self.since_target.max(self.before.steps)
        };
        self.code.get(since..).unwrap_or_default()
    }

    /// Whether `place` holds the result of a step that nothing stands for, `but` perhaps this.
    fn is_free(&mut self, place: Place, but: Option<Use>) -> bool {
        (self.numbers.get(place as usize)).is_some_and(|&holds| holds == Holds::Temporary)
            && (self.state.values()).all(|(of, other)| *other != place || Some(of) == but)
    }

    /// The last step, if it gives the temporary number at `place` and nothing stands for that, `but`
    /// perhaps this.
    fn last_for(&mut self, place: Place, but: Option<Use>) -> Option<Do> {
        let last = self.sure_steps().last().copied();
        last.filter(|step| step.result() == Some(place) && self.is_free(place, but))
    }

    /// The place of the scalar variable `local`, which gets a new value. What else is read from it
    /// has to be copied before.
    fn changed(&mut self, local: u16) -> Option<Place> {
        let is_settled = self.state.waiting.is_empty() && self.state.moved.is_empty();
        if self.is_temporary(local) || !is_settled {
            return None;
        }
        let place = self.variable(local)?;
        if self.state.held.values().any(|&held| held == place) {
            let copy = self.new_place(Holds::Temporary)?;
            self.push(Do::Copy {
                dst: copy,
                from: place,
            });
            let all = self.state.held.values_mut();
            (all.filter(|held| **held == place)).for_each(|held| *held = copy);
        }
        self.forget(place);
        self.changed.insert(local);
        Some(place)
    }

    /// The variable `local` gets the number at `from` when nothing waits any more. Returns where that
    /// number is until then.
    fn moves(&mut self, local: u16, from: Place) -> Option<Place> {
        if self.is_temporary(local) || self.has_open_arguments() {
            return None;
        }
        self.variable(local)?;
        let mut place = from;
        // Another variable may change first.
        if let Holds::Local(_) = self.numbers[from as usize] {
            place = self.new_place(Holds::Temporary)?;
            self.push(Do::Copy { dst: place, from });
        }
        self.state.moved.insert(local, place);
        Some(place)
    }

    /// Whether a function still waits for its next argument. The bytecode hands over variables and
    /// members by reference, so `mod(a, a++)` gets the new number of `a` twice. The translation has
    /// read the first argument by then.
    fn has_open_arguments(&self) -> bool {
        (self.state.waiting.iter()).any(|waiting| match waiting {
            Waiting::Call { arguments, .. } => !arguments.is_empty(),
            Waiting::Cell { .. } | Waiting::Part { .. } => false,
        })
    }

    /// If nothing waits any more, the variables that have moved get their numbers.
    fn settle(&mut self) -> Option<()> {
        if !self.state.waiting.is_empty() {
            return Some(());
        }
        for (local, from) in std::mem::take(&mut self.state.moved) {
            if from != self.variable(local)? {
                let dst = self.changed(local)?;
                self.push(Do::Copy { dst, from });
            }
        }
        Some(())
    }

    /// `local++` and the like. `dst` gets the old or the new number.
    fn add_one(&mut self, local: u16, op: IncDecOp, dst: Option<u16>) -> Option<()> {
        let old = self.number(local)?;
        if !self.state.waiting.is_empty() {
            let one = self.one()?;
            let step = match op.is_increment() {
                true => Do::Add {
                    dst: 0,
                    a: old,
                    b: one,
                },
                false => Do::Subtract {
                    dst: 0,
                    a: old,
                    b: one,
                },
            };
            let new = self.value(step)?;
            self.moves(local, new)?;
            let place = if op.is_prefix() { new } else { old };
            return dst.map_or(Some(()), |reg| self.hold(reg, place));
        }
        let place = self.changed(local)?;
        if let Some(reg) = dst.filter(|_| !op.is_prefix()) {
            let old = self.new_place(Holds::Temporary)?;
            self.push(Do::Copy {
                dst: old,
                from: place,
            });
            self.hold(reg, old)?;
        }
        self.push(Do::add_one(place, op.is_increment()));
        let reg = dst.filter(|_| op.is_prefix());
        reg.map_or(Some(()), |reg| self.hold(reg, place))
    }

    fn binary(op: BinaryOp, a: Place, b: Place) -> Option<Do> {
        use BinaryOp as B;
        let dst = 0;
        Some(match op {
            B::Add | B::ColonAdd => Do::Add { dst, a, b },
            B::Sub | B::ColonSub => Do::Subtract { dst, a, b },
            B::Mul | B::ColonMul => Do::Multiply { dst, a, b },
            B::Div | B::ColonDiv => Do::Divide { dst, a, b },
            B::Pow | B::ColonPow | B::And | B::ColonAnd | B::Or | B::ColonOr | B::Kron => {
                Do::Other { op, dst, a, b }
            }
            B::ColJoin | B::RowJoin | B::RowRange | B::ColRange => return None,
            _ => Do::Compare {
                how: Compare::of(op)?,
                dst,
                a,
                b,
            },
        })
    }

    /// `i = i + 1` is `i++`.
    fn simple(&self, step: Do) -> Do {
        let is_one = |place: Place| match self.numbers[place as usize] {
            Holds::Constant(k) => self.func.const_reals[k as usize].to_stata_double() == 1.0,
            Holds::One => true,
            _ => false,
        };
        match step {
            Do::Add { dst, a, b } if a == dst && is_one(b) || b == dst && is_one(a) => {
                Do::AddOne { place: dst }
            }
            Do::Subtract { dst, a, b } if a == dst && is_one(b) => Do::SubtractOne { place: dst },
            step => step,
        }
    }

    /// Translate one instruction. `None`, whatever was changed: [`Self::give_up`].
    fn instruction(&mut self, pc: usize) -> Option<()> {
        match self.func.ops[pc] {
            BcOp::LoadReal { dst, k } => {
                let place = self.constant(k)?;
                self.hold(dst, place)?;
            }
            BcOp::LoadLocal { dst, local } => {
                let place = self.number(local)?;
                self.hold(dst, place)?;
            }
            BcOp::StoreLocal {
                local,
                src,
                consume_src,
                expr_dst,
                ..
            } => self.store(local, (src, consume_src), expr_dst)?,
            BcOp::GetFieldLocal {
                dst,
                local,
                field_idx,
                ic_idx,
            } => {
                let member = self.member(local, &[(field_idx, ic_idx)])?;
                let place = self.number(member)?;
                self.hold(dst, place)?;
            }
            BcOp::SetFieldLocal {
                local,
                field_idx,
                ic_idx,
                src,
                consume_src,
                expr_dst,
                ..
            } => {
                let member = self.member(local, &[(field_idx, ic_idx)])?;
                self.store(member, (src, consume_src), expr_dst)?;
            }
            BcOp::EolPushLocal { local, .. } => self.state.waiting.push(Waiting::Part {
                base: local,
                path: Vec::new(),
                is_changed: false,
            }),
            BcOp::PlacePushLocal { local, .. } => self.state.waiting.push(Waiting::Part {
                base: local,
                path: Vec::new(),
                is_changed: true,
            }),
            BcOp::EolStepField {
                field_idx,
                ic_idx,
                arrow: false,
            }
            | BcOp::PlaceStepField { field_idx, ic_idx } => match self.state.waiting.last_mut()? {
                Waiting::Part { path, .. } => path.push((field_idx, ic_idx)),
                _ => return None,
            },
            BcOp::EolPushShape | BcOp::PlacePushShape => {
                let (local, is_changed) = self.named()?;
                self.subscripted(local, is_changed)?;
            }
            BcOp::PlaceStepIndex => {
                let Waiting::Cell { .. } = self.state.waiting.last()? else {
                    return None;
                };
            }
            BcOp::EolToReg { dst } => {
                let (local, _) = self.named()?;
                let place = self.number(local)?;
                self.hold(dst, place)?;
            }
            BcOp::PlaceWritePop {
                src,
                consume_src,
                expr_dst,
                keep_place: false,
                ..
            } => {
                if let Waiting::Part { .. } = self.state.waiting.last()? {
                    let (local, _) = self.named()?;
                    return self.store(local, (src, consume_src), expr_dst);
                }
                let from = self.write_cell(src, consume_src)?;
                if let Some(reg) = expr_dst {
                    self.hold(reg, from)?;
                }
            }
            BcOp::AssignLocalCompound {
                local,
                op,
                cur,
                rhs,
                consume_cur,
                consume_rhs,
                expr_dst,
            } => {
                let a = self.operand(cur, consume_cur)?;
                let b = self.operand(rhs, consume_rhs)?;
                if !self.state.waiting.is_empty() {
                    let value = self.value(Self::binary(op, a, b)?)?;
                    let place = self.moves(local, value)?;
                    return expr_dst.map_or(Some(()), |reg| self.hold(reg, place));
                }
                let dst = self.changed(local)?;
                let step = self.simple(Self::binary(op, a, b)?.with_result(dst));
                self.push(step);
                if let Some(reg) = expr_dst {
                    self.hold(reg, dst)?;
                }
            }
            BcOp::IncDecLocal { dst, local, op } => self.add_one(local, op, dst)?,
            BcOp::PlaceIncDecPop { dst, op } => {
                let (local, _) = self.named()?;
                self.add_one(local, op, dst)?;
            }
            BcOp::Unary {
                dst,
                op,
                src,
                consume_src,
            } => {
                let from = self.operand(src, consume_src)?;
                let value = self.value(match op {
                    UnaryOp::Neg => Do::Negate { dst: 0, from },
                    UnaryOp::Not => Do::Not { dst: 0, from },
                    _ => return None,
                })?;
                self.hold(dst, value)?;
            }
            BcOp::Binary {
                dst,
                op,
                lhs,
                rhs,
                consume_lhs,
                consume_rhs,
            } => {
                if matches!(op, BinaryOp::ColJoin | BinaryOp::RowJoin) {
                    return self.join(op, dst, (lhs, consume_lhs), (rhs, consume_rhs));
                }
                let a = self.operand(lhs, consume_lhs)?;
                let b = self.operand(rhs, consume_rhs)?;
                let step = Self::binary(op, a, b)?;
                let value = self.value(step)?;
                self.hold(dst, value)?;
                if a != b && self.is_free(a, None) && self.is_free(b, None) {
                    self.joined.push(step.with_result(value));
                }
            }
            BcOp::FusedElemTernary {
                dst,
                a,
                b,
                c,
                op1,
                op2,
                stage1_on_left,
                consume_a,
                consume_b,
                consume_c,
            } => {
                let a = self.operand(a, consume_a)?;
                let b = self.operand(b, consume_b)?;
                let c = self.operand(c, consume_c)?;
                let first = self.value(Self::binary(op1, a, b)?)?;
                let value = self.value(if stage1_on_left {
                    Self::binary(op2, first, c)?
                } else {
                    Self::binary(op2, c, first)?
                })?;
                self.hold(dst, value)?;
            }
            // Two scalars always go together, and other values lead out of the loop later.
            BcOp::ValidateElemConform { lhs, rhs, .. } => {
                self.number(lhs)?;
                self.number(rhs)?;
            }
            BcOp::TryParallelFor { .. } if self.state.waiting.is_empty() => {}
            BcOp::Jump { target } => {
                self.bring(target as usize, true);
                self.push(Do::Jump { to: target });
                let state = std::mem::take(&mut self.state);
                self.go(pc, target as usize, state);
                self.is_reached = false;
            }
            BcOp::JumpBack { target } if self.state.waiting.is_empty() => {
                // A `goto` to a label in front of this loop, or to itself, is no loop of steps.
                let start = (target as usize).checked_sub(self.first)?;
                match *self.starts.get(start)? {
                    Some(start) if (start as usize) < self.code.len() => {}
                    Some(_) => return None,
                    // Nothing else leads there: the loop is read once more.
                    None => {
                        self.is_lost |= !self.state.held.is_empty();
                        self.meetings.insert((target as usize, Use::Start));
                        self.is_complete = false;
                    }
                }
                self.bring(target as usize, true);
                let exit = self.exit();
                self.push(Do::Back { to: target, exit });
                self.state = State::default();
                self.is_reached = false;
            }
            BcOp::JumpIfFalse {
                cond,
                consume_cond,
                target,
            } => {
                let condition = self.operand(cond, consume_cond)?;
                // The start of the other branch, to which nothing else leads while a value waits.
                if !self.values_for(target as usize).is_empty() {
                    return None;
                }
                self.leave_unless(condition, target, pc as u32 + 1);
                self.go(pc, target as usize, self.state.clone());
            }
            BcOp::PushLocalShape { local } => self.subscripted(local, false)?,
            BcOp::PushLocalShapeForAssign { local, .. } => self.subscripted(local, true)?,
            BcOp::PushFieldLocalShape {
                local,
                field_idx,
                ic_idx,
            } => {
                let member = self.member(local, &[(field_idx, ic_idx)])?;
                self.subscripted(member, false)?;
            }
            BcOp::RequireVectorShape => match self.state.waiting.last_mut()? {
                Waiting::Cell { is_vector, .. } => *is_vector = true,
                _ => return None,
            },
            BcOp::DimSelReg {
                reg, consume_reg, ..
            } => {
                let place = self.operand(reg, consume_reg)?;
                match self.state.waiting.last_mut()? {
                    Waiting::Cell { subscripts, .. } => subscripts.push(place),
                    _ => return None,
                }
            }
            BcOp::IndexLocalRead { dst, .. }
            | BcOp::GetFieldElemLocal { dst, .. }
            | BcOp::EolReadIndex { dst } => {
                let at = self.state.waiting.pop()?;
                self.read_cell(&at, dst)?;
            }
            BcOp::IndexLocalPeekRead { dst, .. } => {
                let at = self.state.waiting.last()?.clone();
                self.read_cell(&at, dst)?;
            }
            BcOp::AssignIndexLocal {
                rhs, consume_rhs, ..
            } => {
                self.write_cell(rhs, consume_rhs)?;
            }
            BcOp::CallDirectBegin { callee_idx, .. } => self.state.waiting.push(Waiting::Call {
                callee_idx,
                arguments: Vec::new(),
                matrix: None,
                is_joined: false,
            }),
            BcOp::CallPushLocal { local } => self.variable_argument(local)?,
            BcOp::CallPushEol => {
                let (local, _) = self.named()?;
                self.variable_argument(local)?;
            }
            BcOp::CallPushTemp {
                src,
                consume_src: true,
            } if self.state.pairs.contains_key(&src) => {
                let Pair { a, b, .. } = self.state.pairs.remove(&src)?;
                self.argument(a)?;
                self.argument(b)?;
                match self.state.waiting.last_mut()? {
                    Waiting::Call { is_joined, .. } => *is_joined = true,
                    _ => return None,
                }
            }
            BcOp::CallPushTemp { src, consume_src } => {
                let place = self.operand(src, consume_src)?;
                self.argument(place)?;
            }
            BcOp::CallExec { dst: Some(dst), .. } => self.call(dst)?,
            _ => return None,
        }
        Some(())
    }

    /// Jump to `to` unless `condition` is true. If nothing else reads it, a comparison need not put its
    /// result anywhere, and `a & b` is two jumps. The next instruction is `next`.
    fn leave_unless(&mut self, condition: Place, to: u32, next: u32) {
        if !self.is_free(condition, None) {
            self.push(Do::Unless { condition, to });
            return;
        }
        // Another way would miss what this one brings to a meeting at the next instruction.
        let meets_there = to == next
            || self.ways.contains_key(&(next as usize))
            || self.is_head[next as usize - self.first];
        if !meets_there
            && let [
                ..,
                Do::Compare { how, dst, a, b },
                Do::Compare { dst: second, .. },
                or,
            ] = *self.sure_steps()
            && let Do::Other {
                op: BinaryOp::Or | BinaryOp::ColonOr,
                dst: result,
                a: x,
                b: y,
            } = or
            && (result, x, y) == (condition, dst, second)
            && self.joined.contains(&or)
        {
            self.code.pop();
            let at = self.code.len() - 2;
            #[cfg(any(test, debug_assertions))]
            let taken = self.code[at];
            self.code[at] = Do::UnlessCompare {
                how: how.opposite(),
                a,
                b,
                to: next,
            };
            #[cfg(any(test, debug_assertions))]
            self.check_taken(&taken, at);
            self.leave_unless(second, to, next);
            return;
        }
        let mut open = vec![condition];
        let mut jumps = Vec::new();
        while let Some(condition) = open.pop() {
            let last = self.sure_steps().last().copied();
            let jump = match last.filter(|step| step.result() == Some(condition)) {
                Some(Do::Compare { how, a, b, .. }) => Do::UnlessCompare { how, a, b, to },
                Some(
                    and @ Do::Other {
                        op: BinaryOp::And | BinaryOp::ColonAnd,
                        a,
                        b,
                        ..
                    },
                ) if self.joined.contains(&and) => {
                    self.code.pop();
                    #[cfg(any(test, debug_assertions))]
                    self.check_taken(&and, self.code.len());
                    open.extend([a, b]);
                    continue;
                }
                _ => {
                    jumps.push(Do::Unless { condition, to });
                    continue;
                }
            };
            self.code.pop();
            #[cfg(any(test, debug_assertions))]
            last.iter()
                .for_each(|step| self.check_taken(step, self.code.len()));
            jumps.push(jump);
        }
        self.code.extend(jumps.into_iter().rev());
    }

    /// The variable `local` gets the value of the register `src`, which may be read for the last time.
    fn store(
        &mut self,
        local: u16,
        (src, is_last): (u16, bool),
        expr_dst: Option<u16>,
    ) -> Option<()> {
        let is_plain = expr_dst.is_none_or(|reg| self.is_temporary(reg));
        if self.is_temporary(local) || !is_plain {
            return None;
        }
        let from = self.operand(src, is_last)?;
        if !self.state.waiting.is_empty() {
            let place = self.moves(local, from)?;
            return expr_dst.map_or(Some(()), |reg| self.hold(reg, place));
        }
        let dst = self.changed(local)?;
        // The step before gave the value: it can give it to the variable at once.
        match self.last_for(from, None).filter(|_| is_last) {
            Some(step) => {
                self.code.pop();
                let step = self.simple(step.with_result(dst));
                self.push(step);
                let known = self.known.iter_mut();
                (known.filter(|known| known.1 == from)).for_each(|known| known.1 = dst);
            }
            None if from != dst => self.push(Do::Copy { dst, from }),
            None => {}
        }
        expr_dst.map_or(Some(()), |reg| self.hold(reg, dst))
    }

    /// The cell whose subscripts have just been read gets the value of the register `src`. Returns
    /// where that is.
    fn write_cell(&mut self, src: u16, is_last: bool) -> Option<Place> {
        let from = self.operand(src, is_last)?;
        let at = self.state.waiting.pop()?;
        // More would have to happen again if this one leads out of the loop.
        if !self.state.waiting.is_empty() {
            return None;
        }
        let exit = self.exit();
        let Waiting::Cell {
            local,
            is_vector,
            subscripts,
        } = at
        else {
            return None;
        };
        self.push(match (is_vector, subscripts.as_slice()) {
            (true, &[at]) => Do::SetItem {
                from,
                matrix: local,
                at,
                exit,
            },
            (false, &[row, col]) => Do::SetCell {
                from,
                matrix: local,
                row,
                col,
                exit,
            },
            _ => return None,
        });
        self.known.retain(|(step, _)| {
            !matches!(step, Do::Cell { matrix, .. } | Do::Item { matrix, .. } if *matrix == local)
        });
        let read = Do::cell(local, is_vector, &subscripts, exit)?;
        self.known.push((read.plain(), from));
        Some(from)
    }

    /// The temporary register `reg` stands for the number at `place`, which stays there.
    fn hold(&mut self, reg: u16, place: Place) -> Option<()> {
        if !self.is_temporary(reg) {
            return None;
        }
        self.state.pairs.remove(&reg);
        self.state.held.insert(reg, place);
        Some(())
    }

    fn subscripted(&mut self, local: u16, is_changed: bool) -> Option<()> {
        self.matrix(local, is_changed)?;
        self.state.waiting.push(Waiting::Cell {
            local,
            is_vector: false,
            subscripts: Vec::new(),
        });
        Some(())
    }

    fn read_cell(&mut self, at: &Waiting, dst: u16) -> Option<()> {
        let Waiting::Cell {
            local,
            is_vector,
            subscripts,
        } = at
        else {
            return None;
        };
        let exit = self.exit();
        let value = self.value(Do::cell(*local, *is_vector, subscripts, exit)?)?;
        self.hold(dst, value)
    }

    fn argument(&mut self, place: Place) -> Option<()> {
        match self.state.waiting.last_mut()? {
            Waiting::Call { arguments, .. } => arguments.push(place),
            _ => return None,
        }
        Some(())
    }

    /// The variable `local` is an argument: its shape is all that `rows()` needs of it.
    fn variable_argument(&mut self, local: u16) -> Option<()> {
        let Some(Waiting::Call { callee_idx, .. }) = self.state.waiting.last() else {
            return None;
        };
        let is_size = Size::of(self.func.callee_names[*callee_idx as usize].as_ref());
        if is_size.is_some() {
            self.matrix(local, false)?;
            let Some(Waiting::Call { matrix, .. }) = self.state.waiting.last_mut() else {
                return None;
            };
            return matrix.replace(local).is_none().then_some(());
        }
        let place = self.number(local)?;
        self.argument(place)
    }

    /// `(a, b)` for `min()` and `max()`, which need no matrix to be made of them. `None` if the
    /// parts do not fit, and if one of them does not come before the other row by row: the first of
    /// two equal numbers counts.
    fn join(&mut self, op: BinaryOp, dst: u16, a: (u16, bool), b: (u16, bool)) -> Option<()> {
        let Some(&Waiting::Call {
            callee_idx,
            ref arguments,
            ..
        }) = self.state.waiting.last()
        else {
            return None;
        };
        let name = self.func.callee_names[callee_idx as usize].as_ref();
        of_reals(name, Arguments::Joined)?;
        if !arguments.is_empty() || !self.is_temporary(dst) {
            return None;
        }
        let (a, (rows, cols)) = self.part_of_join(callee_idx, a)?;
        let (b, (more_rows, more_cols)) = self.part_of_join(callee_idx, b)?;
        let shape = match op {
            BinaryOp::ColJoin if (rows, more_rows) == (1, 1) => (1, cols + more_cols),
            BinaryOp::RowJoin if cols == more_cols => (rows + more_rows, cols),
            _ => return None,
        };
        self.state.held.remove(&dst);
        self.state.pairs.insert(dst, Pair { a, b, shape });
        Some(())
    }

    /// A number and the shape of what it stands for. The largest of three numbers is that of two,
    /// compared with the third.
    fn part_of_join(
        &mut self,
        callee_idx: u16,
        (reg, is_last): (u16, bool),
    ) -> Option<(Place, (usize, usize))> {
        let Some(Pair { a: x, b: y, shape }) = self.state.pairs.remove(&reg) else {
            return Some((self.operand(reg, is_last)?, (1, 1)));
        };
        if !is_last {
            return None;
        }
        let call = self.function(callee_idx, None, Arguments::Joined)?;
        let exit = self.exit();
        let value = self.value(Do::CallTwo {
            dst: 0,
            call,
            x,
            y,
            exit,
        })?;
        Some((value, shape))
    }

    /// The number of a function in [`Plan::calls`].
    fn function(
        &mut self,
        callee_idx: u16,
        size: Option<Size>,
        arguments: Arguments,
    ) -> Option<u16> {
        let name = self.func.callee_names[callee_idx as usize].as_ref();
        if size.is_none() {
            of_reals(name, arguments)?;
        }
        let call = Call {
            callee_idx,
            size,
            arguments,
            list: ListFunction::of(name, arguments),
        };
        let known = self.calls.iter().position(|known| *known == call);
        let call = match known {
            Some(call) => call,
            None if self.calls.len() == MOST_CALLS => return None,
            None => {
                self.calls.push(call);
                self.calls.len() - 1
            }
        };
        Some(call as u16)
    }

    fn call(&mut self, dst: u16) -> Option<()> {
        let Waiting::Call {
            callee_idx,
            arguments,
            matrix,
            is_joined,
        } = self.state.waiting.pop()?
        else {
            return None;
        };
        let size = Size::of(self.func.callee_names[callee_idx as usize].as_ref());
        let how = match (is_joined, arguments.len()) {
            (true, 2) => Arguments::Joined,
            (false, 0) if size.is_none() => Arguments::None,
            (false, 0 | 1) => Arguments::One,
            (false, 2) => Arguments::Two,
            _ => return None,
        };
        let call = self.function(callee_idx, size, how)?;
        let exit = self.exit();
        if let (Some(_), Some(local), []) = (size, matrix, arguments.as_slice()) {
            // No step changes the shape of a matrix, so its size has a place that nothing else uses.
            let known = self.sizes.iter().position(|size| *size == (call, local));
            let which = match known {
                Some(which) => which,
                None => {
                    let place = self.new_place(Holds::Temporary)?;
                    self.sizes.push((call, local));
                    self.size_places.push(place);
                    self.sizes.len() - 1
                }
            };
            let place = self.size_places[which];
            self.push(Do::Size {
                dst: place,
                which: u16::try_from(which).ok()?,
                exit,
            });
            return self.hold(dst, place);
        }
        let step = match (size, matrix, arguments.as_slice()) {
            // A function without an argument does not look at the number that it gets.
            (None, None, &[]) => Do::CallOne {
                dst: 0,
                call,
                x: self.one()?,
                exit,
            },
            (None, None, &[x]) => Do::CallOne {
                dst: 0,
                call,
                x,
                exit,
            },
            (None, None, &[x, y]) => Do::CallTwo {
                dst: 0,
                call,
                x,
                y,
                exit,
            },
            _ => return None,
        };
        let value = self.value(step)?;
        self.hold(dst, value)
    }

    /// Put steps for the ends of the loop behind it, and let the jumps lead to steps.
    fn finish(mut self, end: u32) -> Option<Plan> {
        if self.is_reached || self.numbers.len() >= Place::MAX as usize {
            return None;
        }
        let mut ends = BTreeMap::new();
        for at in 0..self.code.len() {
            let mut step = self.code[at];
            if let Some(to) = step.target() {
                let inside = (*to >= self.first as u32 && *to < end)
                    .then(|| self.starts[*to as usize - self.first]);
                *to = match inside {
                    // An instruction to which no way leads has no steps.
                    Some(start) => start?,
                    None => match ends.get(to) {
                        Some(&step) => step,
                        None => {
                            let held = self.ends.remove(to).unwrap_or_default();
                            let exit = self.new_exit(*to, held);
                            self.push(Do::Leave { exit });
                            let step = (self.code.len() - 1) as u32;
                            ends.insert(*to, step);
                            step
                        }
                    },
                };
                self.code[at] = step;
            }
        }
        #[cfg(any(test, debug_assertions))]
        self.check_code();
        if !self.can_stay() {
            return None;
        }
        let mut read = Vec::new();
        let mut own = Vec::new();
        let mut numbered = BTreeMap::new();
        let mut parts = BTreeMap::new();
        for (&local, kind) in &self.kinds {
            match kind {
                Kind::Scalar(_) => {}
                Kind::Matrix(true) => {
                    numbered.insert(local, (true, own.len() as u16));
                    own.push(local);
                }
                Kind::Matrix(false) => {
                    numbered.insert(local, (false, read.len() as u16));
                    let columns = self.columns_of(local);
                    let part = match &columns {
                        Some(columns) if !columns.is_empty() => None,
                        Some(_) => Some(Part::Size),
                        None => Some(Part::All),
                    };
                    read.extend(part.map(|part| Read { local, part }));
                    if part.is_some() {
                        continue;
                    }
                    for col in columns.into_iter().flatten() {
                        let place = Place::try_from(self.numbers.len()).ok()?;
                        self.numbers.push(Holds::Column);
                        parts.insert((local, col), (read.len() as u16, place));
                        let part = Part::Column { col, place };
                        read.push(Read { local, part });
                    }
                    if self.sizes.iter().any(|&(_, of)| of == local) {
                        numbered.insert(local, (false, read.len() as u16));
                        let part = Part::Size;
                        read.push(Read { local, part });
                    }
                }
            }
        }
        for step in &mut self.code {
            if let Do::Cell { matrix, col, .. } = step
                && let Some(&(number, place)) = parts.get(&(*matrix, *col))
            {
                (*matrix, *col) = (number, place);
            } else {
                step.number_matrix(&numbered);
            }
        }
        let sizes = (self.sizes.iter())
            .map(|(call, local)| {
                // A size that was given up again has no matrix, and no step either.
                let (is_own, matrix) = numbered.get(local).copied().unwrap_or_default();
                (*call, is_own, matrix)
            })
            .collect::<Vec<_>>();
        let place = |&local: &u16| match self.kinds.get(&local) {
            Some(Kind::Scalar(place)) => Some((local, *place)),
            _ => None,
        };
        let changed = self.changed.iter().filter_map(place).collect();
        // Variables of a part that was given up need not be scalars.
        let numbers = (self.numbers.iter())
            .map(|&holds| match holds {
                Holds::Local(local) if !matches!(self.kinds.get(&local), Some(Kind::Scalar(_))) => {
                    Holds::Temporary
                }
                holds => holds,
            })
            .collect::<Vec<_>>();
        let ordered = number_order::order(None, &self.code, &numbers, &self.calls, &sizes);
        #[cfg(any(test, debug_assertions))]
        let needs = self.needs();
        #[cfg(any(test, debug_assertions))]
        number_order::checks::check_steps(&ordered.steps, &[], &numbers, &needs);
        let members = (self.func.num_regs..).zip(self.members);
        let members = members.filter(|(local, _)| self.kinds.contains_key(local));
        Some(Plan {
            ordered,
            with_blocks: OnceLock::new(),
            with_inner_loops: OnceLock::new(),
            passes: AtomicU64::new(0),
            passes_per_pass: AtomicU64::new(0),
            guesses: AtomicU8::new(0),
            code: self.code,
            numbers,
            exits: self.exits,
            changed,
            read,
            own,
            calls: self.calls,
            sizes,
            members: members.collect(),
            #[cfg(any(test, debug_assertions))]
            needs,
        })
    }

    /// The places with the numbers of the only columns that the loop reads of the matrix `local`,
    /// if no pass changes these numbers. `None` if any cell may be read.
    fn columns_of(&self, local: u16) -> Option<BTreeSet<Place>> {
        let mut columns = BTreeSet::new();
        for step in &self.code {
            match *step {
                Do::Item { matrix, .. } if matrix == local => return None,
                Do::Cell { matrix, col, .. } if matrix == local => {
                    let is_fixed = match self.numbers[col as usize] {
                        Holds::Constant(_) | Holds::One => true,
                        Holds::Local(local) => !self.changed.contains(&local),
                        Holds::Temporary | Holds::Column => false,
                    };
                    if !is_fixed {
                        return None;
                    }
                    columns.insert(col);
                }
                _ => {}
            }
        }
        (columns.len() <= MOST_COLUMNS).then_some(columns)
    }

    /// Whether steps lead from the start of a pass to the next pass.
    fn can_stay(&self) -> bool {
        let mut seen = vec![false; self.code.len()];
        let mut next = vec![0];
        while let Some(at) = next.pop() {
            if std::mem::replace(&mut seen[at], true) {
                continue;
            }
            match self.code[at] {
                Do::Back { to: 0, .. } => return true,
                Do::Leave { .. } => {}
                Do::Jump { to } | Do::Back { to, .. } => next.push(to as usize),
                Do::Unless { to, .. } | Do::UnlessCompare { to, .. } => {
                    next.extend([to as usize, at + 1]);
                }
                _ => next.push(at + 1),
            }
        }
        false
    }
}

impl Do {
    fn add_one(place: Place, is_more: bool) -> Self {
        if is_more {
            Self::AddOne { place }
        } else {
            Self::SubtractOne { place }
        }
    }

    /// The step that reads a cell, as long as nobody knows whether the loop changes the matrix.
    fn cell(matrix: u16, is_vector: bool, subscripts: &[Place], exit: u16) -> Option<Self> {
        let dst = 0;
        match (is_vector, subscripts) {
            (true, &[at]) => Some(Self::Item {
                dst,
                matrix,
                at,
                exit,
            }),
            (false, &[row, col]) => Some(Self::Cell {
                dst,
                matrix,
                row,
                col,
                exit,
            }),
            _ => None,
        }
    }

    /// The step without its place and its exit: two equal ones give the same number.
    fn plain(self) -> Self {
        let mut step = self.with_result(0);
        if let Self::Cell { exit, .. }
        | Self::Item { exit, .. }
        | Self::CallOne { exit, .. }
        | Self::CallTwo { exit, .. } = &mut step
        {
            *exit = 0;
        }
        step
    }

    /// The places that the step reads.
    pub(crate) fn reads(&self) -> impl Iterator<Item = Place> + use<> {
        let mut step = *self;
        (step.read_places().map(|place| place.copied()))
            .into_iter()
            .flatten()
    }

    /// The places that it reads, to change them.
    fn read_places(&mut self) -> [Option<&mut Place>; 3] {
        match self {
            Self::Copy { from, .. } | Self::Negate { from, .. } | Self::Not { from, .. } => {
                [Some(from), None, None]
            }
            Self::Add { a, b, .. }
            | Self::Subtract { a, b, .. }
            | Self::Multiply { a, b, .. }
            | Self::Divide { a, b, .. }
            | Self::Other { a, b, .. }
            | Self::Compare { a, b, .. }
            | Self::UnlessCompare { a, b, .. }
            | Self::IfCompare { a, b, .. }
            | Self::Again { a, b, .. } => [Some(a), Some(b), None],
            Self::AddOne { place } | Self::SubtractOne { place } => [Some(place), None, None],
            Self::Next { place, limit, .. } => [Some(place), Some(limit), None],
            Self::Cell { row, col, .. } | Self::OwnCell { row, col, .. } => {
                [Some(row), Some(col), None]
            }
            Self::Item { at, .. } | Self::OwnItem { at, .. } => [Some(at), None, None],
            Self::SetCell { from, row, col, .. } => [Some(from), Some(row), Some(col)],
            Self::SetItem { from, at, .. } => [Some(from), Some(at), None],
            Self::CallOne { x, .. } => [Some(x), None, None],
            Self::CallTwo { x, y, .. } => [Some(x), Some(y), None],
            Self::Unless { condition, .. } => [Some(condition), None, None],
            // Steps that are made after everybody has asked.
            Self::CopyTwo { .. }
            | Self::OwnItemBefore { .. }
            | Self::AddItem { .. }
            | Self::AddCell { .. }
            | Self::MultiplyItem { .. }
            | Self::MultiplyCell { .. }
            | Self::AddProduct { .. }
            | Self::AddUnless { .. }
            | Self::ItemUnless { .. }
            | Self::UnlessBoth { .. } => unreachable!("two steps in one"),
            Self::Size { .. }
            | Self::Jump { .. }
            | Self::Back { .. }
            | Self::Leave { .. }
            | Self::Count { .. }
            | Self::Blocks { .. } => [None, None, None],
        }
    }

    /// Call `f` for each place of the step.
    pub(crate) fn each_place(&mut self, f: &mut impl FnMut(&mut Place)) {
        self.read_places().into_iter().flatten().for_each(&mut *f);
        self.result_place().into_iter().for_each(f);
    }

    /// The place whose number the step changes.
    pub(crate) fn changes(&self) -> Option<Place> {
        match *self {
            Self::AddOne { place } | Self::SubtractOne { place } => Some(place),
            _ => self.result(),
        }
    }

    /// Where the step may lead, if that is not the next one.
    pub(crate) fn to(mut self) -> Option<u32> {
        self.target().copied()
    }

    /// Where the step puts its value.
    fn result(mut self) -> Option<Place> {
        self.result_place().copied()
    }

    fn result_place(&mut self) -> Option<&mut Place> {
        match self {
            Self::Copy { dst, .. }
            | Self::Add { dst, .. }
            | Self::Subtract { dst, .. }
            | Self::Multiply { dst, .. }
            | Self::Divide { dst, .. }
            | Self::Other { dst, .. }
            | Self::Compare { dst, .. }
            | Self::Negate { dst, .. }
            | Self::Not { dst, .. }
            | Self::Cell { dst, .. }
            | Self::Item { dst, .. }
            | Self::OwnCell { dst, .. }
            | Self::OwnItem { dst, .. }
            | Self::Size { dst, .. }
            | Self::CallOne { dst, .. }
            | Self::CallTwo { dst, .. } => Some(dst),
            _ => None,
        }
    }

    fn with_result(mut self, place: Place) -> Self {
        if let Some(dst) = self.result_place() {
            *dst = place;
        }
        self
    }

    pub(crate) fn target(&mut self) -> Option<&mut u32> {
        match self {
            Self::Jump { to }
            | Self::Back { to, .. }
            | Self::Unless { to, .. }
            | Self::UnlessCompare { to, .. }
            | Self::IfCompare { to, .. }
            | Self::Again { to, .. }
            | Self::Next { to, .. }
            | Self::AddUnless { to, .. }
            | Self::ItemUnless { to, .. }
            | Self::UnlessBoth { to, .. } => Some(to),
            _ => None,
        }
    }

    /// Replace the variable of a matrix with its number in one of the two lists.
    fn number_matrix(&mut self, numbered: &BTreeMap<u16, (bool, u16)>) {
        let (Self::Cell { matrix, .. }
        | Self::Item { matrix, .. }
        | Self::SetCell { matrix, .. }
        | Self::SetItem { matrix, .. }) = self
        else {
            return;
        };
        let (is_own, number) = numbered[matrix];
        *matrix = number;
        if !is_own {
            return;
        }
        *self = match *self {
            Self::Cell {
                dst,
                matrix,
                row,
                col,
                exit,
            } => Self::OwnCell {
                dst,
                matrix,
                row,
                col,
                exit,
            },
            Self::Item {
                dst,
                matrix,
                at,
                exit,
            } => Self::OwnItem {
                dst,
                matrix,
                at,
                exit,
            },
            other => other,
        };
    }
}

/// A loop of a function, and how its translation has done so far.
#[derive(Debug)]
pub(crate) struct NumberLoop {
    meta: BcLoopMeta,
    plan: OnceLock<Option<Box<Plan>>>,
    /// For the time in which the members in `plan` cannot be variables: the loop may only seldom
    /// come to where it uses them.
    plan_without_members: OnceLock<Option<Box<Plan>>>,
    /// The tries that go to `plan_without_members` before the next one with members.
    without_members: AtomicU8,
    member_failures: AtomicU8,
    /// The passes of `plan_without_members`.
    #[cfg(test)]
    made_without_members: AtomicU64,
    #[cfg(test)]
    tries_with_members: AtomicU64,
    /// The passes that the bytecode makes before the next try, or `u8::MAX`: no more tries.
    wait: AtomicU8,
    /// What `wait` was at first.
    waited: AtomicU8,
    failures: AtomicU8,
    /// The passes since cells were copied for this loop.
    passes: AtomicU64,
    /// All passes, and one for each run.
    made: AtomicU64,
}

/// What the translated loops in a part of a function have done: all their passes and those of loops
/// that write to certain matrices, with one more for each run.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PassesMade {
    pub(crate) all: u64,
    pub(crate) writing: u64,
}

impl NumberLoop {
    fn new(meta: BcLoopMeta) -> Self {
        Self {
            meta,
            plan: OnceLock::new(),
            plan_without_members: OnceLock::new(),
            without_members: AtomicU8::new(0),
            member_failures: AtomicU8::new(0),
            #[cfg(test)]
            made_without_members: AtomicU64::new(0),
            #[cfg(test)]
            tries_with_members: AtomicU64::new(0),
            wait: AtomicU8::new(PASSES_BEFORE),
            waited: AtomicU8::new(PASSES_BEFORE),
            failures: AtomicU8::new(0),
            passes: AtomicU64::new(0),
            made: AtomicU64::new(0),
        }
    }

    /// Counts a pass. True if the translation is to run the next one.
    #[inline]
    pub(crate) fn is_due(&self) -> bool {
        match self.wait.load(Ordering::Relaxed) {
            0 => true,
            u8::MAX => false,
            wait => {
                self.wait.store(wait - 1, Ordering::Relaxed);
                false
            }
        }
    }

    pub(crate) fn plan(&self, func: &BytecodeFunc) -> Option<&Plan> {
        let plan = self
            .plan
            .get_or_init(|| Plan::of(func, &self.meta, true).map(Box::new));
        if plan.is_none() {
            self.wait.store(u8::MAX, Ordering::Relaxed);
        }
        plan.as_deref()
    }

    pub(crate) fn plan_without_members(&self, func: &BytecodeFunc) -> Option<&Plan> {
        self.plan_without_members
            .get_or_init(|| Plan::of(func, &self.meta, false).map(Box::new))
            .as_deref()
    }

    /// Whether members are to be variables in the next try.
    pub(crate) fn is_turn_of_members(&self) -> bool {
        self.without_members.load(Ordering::Relaxed) == 0
    }

    /// Whether a try that has made `passes` and led to `next` says nothing about members: there were
    /// hardly any passes left.
    fn was_late(&self, (passes, next): (u64, usize)) -> bool {
        let pcs = self.meta.header_pc as usize..self.meta.exit_pc as usize;
        passes < PASSES_WORTH_A_START && !pcs.contains(&next)
    }

    /// The translation with members has made some passes and led to an instruction, or `None`: it
    /// could not start. Then this try and the next ones go without them, more of them each time.
    pub(crate) fn has_tried_members(&self, end: Option<(u64, usize)>) {
        #[cfg(test)]
        self.tries_with_members.fetch_add(1, Ordering::Relaxed);
        let failures = self.member_failures.load(Ordering::Relaxed);
        let (failures, without) = match end {
            Some(end) if self.was_late(end) => (failures, 0),
            Some(_) => (0, 0),
            None => ((failures + 1).min(5), 2 << failures),
        };
        self.member_failures.store(failures, Ordering::Relaxed);
        self.without_members.store(without, Ordering::Relaxed);
        if let Some((passes, _)) = end {
            self.has_made(passes);
        }
    }

    /// The same for the translation without members. It has the next tries only while it is worth
    /// them.
    pub(crate) fn has_made_without_members(&self, end: Option<(u64, usize)>) {
        let passes = end.map_or(0, |(passes, _)| passes);
        let left = match self.without_members.load(Ordering::Relaxed) {
            left if passes >= PASSES_WORTH_A_START => left.saturating_sub(1),
            left if end.is_some_and(|end| self.was_late(end)) => left,
            _ => 0,
        };
        self.without_members.store(left, Ordering::Relaxed);
        #[cfg(test)]
        self.made_without_members
            .fetch_add(passes, Ordering::Relaxed);
        self.has_made(passes);
    }

    /// The translation has made `passes`, or could not start: the next try waits longer after each
    /// that was too short to be worth its start.
    pub(crate) fn has_made(&self, passes: u64) {
        let made = self.made.load(Ordering::Relaxed);
        self.made
            .store(made.wrapping_add(passes + 1), Ordering::Relaxed);
        let before = self.passes.load(Ordering::Relaxed);
        self.passes
            .store(before.saturating_add(passes), Ordering::Relaxed);
        if passes >= PASSES_WORTH_A_START {
            self.failures.store(0, Ordering::Relaxed);
            return;
        }
        let failures = self.failures.load(Ordering::Relaxed).saturating_add(1);
        self.failures.store(failures, Ordering::Relaxed);
        let wait = match failures {
            0..=6 => (2 << failures) - 1,
            _ => LONGEST_WAIT,
        };
        self.wait.store(wait, Ordering::Relaxed);
        self.waited.store(wait, Ordering::Relaxed);
    }

    /// Whether the loop can have a copy of so many cells: passes that need no view save more time
    /// than the copies take, however often the data change.
    pub(crate) fn can_copy(&self, cells: usize) -> bool {
        let waited = u64::from(self.waited.swap(0, Ordering::Relaxed));
        let passes = self.passes.load(Ordering::Relaxed).saturating_add(waited);
        let is_worth_it = passes.saturating_mul(CELLS_PER_PASS) >= cells as u64;
        let left = if is_worth_it { 0 } else { passes };
        self.passes.store(left, Ordering::Relaxed);
        is_worth_it
    }
}

/// The loops of a function, by the instruction that leads back to their start.
#[derive(Debug, Default)]
pub(crate) struct NumberLoops {
    list: Vec<NumberLoop>,
    /// Number in `list` plus one, or 0, for each instruction.
    at: Vec<u16>,
}

/// A copy of a function starts anew.
impl Clone for NumberLoops {
    fn clone(&self) -> Self {
        let list = self.list.iter().map(|lp| NumberLoop::new(lp.meta));
        Self {
            list: list.collect(),
            at: self.at.clone(),
        }
    }
}

impl NumberLoops {
    pub(crate) fn find(func: &BytecodeFunc) -> Self {
        let mut found = Self::default();
        if func.loops.is_empty() || func.loops.len() >= u16::MAX as usize {
            return found;
        }
        found.at = vec![0; func.ops.len()];
        for &meta in &func.loops {
            let back = meta.exit_pc as usize - 1;
            if matches!(func.ops.get(back), Some(BcOp::JumpBack { target }) if *target == meta.header_pc)
            {
                found.list.push(NumberLoop::new(meta));
                found.at[back] = found.list.len() as u16;
            }
        }
        found
    }

    #[inline]
    pub(crate) fn at(&self, pc: usize) -> Option<&NumberLoop> {
        let place = *self.at.get(pc)?;
        self.list.get((place as usize).wrapping_sub(1))
    }

    /// Whether a translated loop has made passes in the end, with its members as variables.
    #[cfg(test)]
    pub(crate) fn has_run(&self) -> bool {
        self.list.iter().any(|lp| {
            matches!(lp.plan.get(), Some(Some(_)))
                && lp.failures.load(Ordering::Relaxed) == 0
                && lp.member_failures.load(Ordering::Relaxed) == 0
        })
    }

    /// Whether a loop has made passes without its members.
    #[cfg(test)]
    pub(crate) fn has_run_without_members(&self) -> bool {
        self.passes_without_members() >= PASSES_WORTH_A_START
    }

    /// The most passes that a loop has made without its members.
    #[cfg(test)]
    pub(crate) fn passes_without_members(&self) -> u64 {
        let made = (self.list.iter()).map(|lp| lp.made_without_members.load(Ordering::Relaxed));
        made.max().unwrap_or(0)
    }

    /// The most tries of a loop with its members as variables.
    #[cfg(test)]
    pub(crate) fn tries_with_members(&self) -> u64 {
        let tries = (self.list.iter()).map(|lp| lp.tries_with_members.load(Ordering::Relaxed));
        tries.max().unwrap_or(0)
    }

    /// What the loops between these instructions have done up to now.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn made_between(
        &self,
        pcs: std::ops::Range<usize>,
        is_written: impl Fn(u16) -> bool,
    ) -> PassesMade {
        let mut passes = PassesMade::default();
        for lp in &self.list {
            if let Some(Some(plan)) = lp.plan.get()
                && pcs.contains(&(lp.meta.exit_pc as usize - 1))
            {
                let made = lp.made.load(Ordering::Relaxed);
                passes.all = passes.all.wrapping_add(made);
                if plan.own.iter().any(|&local| is_written(local)) {
                    passes.writing = passes.writing.wrapping_add(made);
                }
            }
        }
        passes
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use crate::host::MataHost;
    use crate::number_order::tests::{
        BREAKS_IN_BLOCKS, CALLS, OTHER_INNER_PASSES, PASSES_IN_BLOCKS, PASSES_TRIED, WRITTEN_OUT,
    };
    use crate::vm::tests::TestHost;
    use crate::vm::{MataEngineMode, MataVm, RunOptions};

    const FUNCTIONS: &str = r#"
real scalar next(real scalar x) {
x = x + 1
return(x)
}
void add(a, b) {
real scalar i
for (i = 1; i <= 20; i++) b = b + a
}
void fill(real matrix M, real matrix N) {
real scalar i
for (i = 1; i <= 20; i++) M[i] = N[21 - i] + 1
}
real scalar product(real matrix M, real matrix N) {
real scalar i, s
s = 0
for (i = 1; i <= 20; i++) s = s + M[i] * N[21 - i]
return(s)
}
"#;

    thread_local! {
        /// Most loops of the tests are too short to get blocks later.
        pub(crate) static STARTS_WITH_BLOCKS: Cell<bool> = const { Cell::new(true) };
        /// Whether each loop runs once more to compare, which takes far longer than the loop.
        pub(crate) static RUNS_TWICE: Cell<bool> = const { Cell::new(true) };
        /// How often a pass came to [`super::Do::Blocks`].
        pub(crate) static COMES_TO_BLOCKS: Cell<u64> = const { Cell::new(0) };
        /// How often the Break key ended a run that was to decide about blocks later.
        pub(crate) static BREAKS_BEFORE_BLOCKS: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) fn starts_with_blocks() -> bool {
        STARTS_WITH_BLOCKS.get()
    }

    const VARIABLES: &str = r#"
real scalar a, b, i, j, k, n, z
real matrix A, B, E
real colvector x
real rowvector r
string scalar s
pointer(real scalar) scalar p
external g
a = b = z = 0
k = 1
n = 20
g = 3
x = (1::20) :/ 4
r = (3, 1, 4, 1, 5, 9, 2, 6)
A = (1, 2, 3 \ 4, 5, 6 \ 7, 8, 9 \ 10, 11, 12)
B = x
E = J(0, 3, 1)
s = ""
p = &z
i = j = 0
"#;

    const HELD: &str = r#"
st_matrix("A", A)
st_matrix("B", B)
st_matrix("x", x)
st_matrix("r", r)
st_matrix("rest", (a, b, i, j, k, n, g, strlen(s), missing(x), hasmissing(x), sum(x), sum(A)))
st_matrix("z", z)
"#;

    /// Run `body` in a function with the variables above: the return code, what they hold in the
    /// end, the functions that were noted for the trace, and whether a translated loop has made
    /// passes in the end.
    fn end_of(engine: MataEngineMode, body: &str) -> (i32, String, bool) {
        let mut vm = MataVm::new();
        vm.set_engine_mode(engine);
        let mut host = TestHost::default();
        let function = format!("void f() {{{VARIABLES}{body}{HELD}}}\n");
        for text in [FUNCTIONS, &function] {
            vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{body}: {e}"));
        }
        let end = vm.run(&mut host, &b"f()"[..], &RunOptions::abort());
        let has_run = ["f", "product"].into_iter().any(|name| {
            let function = vm.lookup_function_in_scope(name, None).unwrap();
            (function.bytecode.as_ref()).is_some_and(|code| code.number_loops.has_run())
        });
        let held: Vec<String> = ["A", "B", "x", "r", "rest", "z"]
            .iter()
            .map(|name| match host.st_matrix(name) {
                Ok(Some(m)) => format!("{name} {:?} {:?}", m.shape(), m.as_slice()),
                _ => format!("no {name}"),
            })
            .collect();
        let held = format!("{}\n{:?}", held.join("\n"), host.trace);
        (end.map_or_else(|e| e.stata_rc(), |_| 0), held, has_run)
    }

    /// Statements, return code, and whether there must be a translated loop.
    #[test]
    fn a_loop_does_what_its_statements_mean() {
        let mut wrong = Vec::new();
        for (body, rc, is_fast) in [
            ("for (i = 1; i <= n; i++) z = z + x[i]", 0, true),
            (
                "for (i = 1; i <= n; i++) z = z + x[i, 1] * i - 1 / i",
                0,
                true,
            ),
            ("for (i = n; i >= 1; i--) z = z * 2 + x[i]", 0, true),
            (
                "for (i = 1; i <= length(x); i = i + 1.5) z = z + x[i]",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[i] = x[i] ^ 2 + (i > 5 & i != 7)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[i] = -x[i] + !mod(i, 3)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + sqrt(abs(x[i] - 2)) + floor(x[i])",
                0,
                true,
            ),
            ("for (i = 1; i <= n; i++) z = sqrt(5 - i)", 0, true),
            ("for (i = 1; i <= n; i++) z = (i > 7 ? x[i] : -i)", 0, true),
            (
                "for (i = 1; i <= n; i++) z = z + (i > 3 && x[i] < 4 || i == 2)",
                0,
                true,
            ),
            ("while (i < n) z = z + i++ * 2", 0, true),
            ("while (i++ < n) z = z + i * 2", 0, true),
            (
                "while (++i < n) { a = b = i; k = ++j + j-- - z--; }",
                0,
                true,
            ),
            ("do { i++; z = z + 1 / x[i]; } while (i < n)", 0, true),
            (
                "for (i = 1; i <= n; i++) { a = a + i; b = b - x[i]; k = k * 1.5; z = z / 3 + a; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { if (i == 3) continue; if (i > 11) break; z = z + i; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { if (mod(i, 2)) z = z + i; else { a = a + 1; b = b - i; } }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= rows(A); i++) { for (j = 1; j <= cols(A); j++) A[i, j] = A[i, j] / 3 + i * 10 + j; }",
                0,
                false,
            ),
            (
                "for (k = 1; k <= 9; k++) { for (i = 1; i <= 4; i++) { for (j = 1; j <= 3; j++) { if (j > i) break; z = z + A[i, j] * r[j]; } a = a + z; } }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n / 2; i++) { a = x[i]; x[i] = x[n - i + 1]; x[n - i + 1] = a; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[r[mod(i, 8) + 1]] = A[mod(i, 4) + 1, 2.9]",
                0,
                true,
            ),
            ("for (i = 1; i <= n; i++) z = z + x[i + 1]", 3301, true),
            (
                "for (i = 1; i <= n; i++) x[21 - i - (i > 15) * 5] = i",
                3301,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + x[(i == 12 ? . : i)]",
                3200,
                true,
            ),
            // Something waits while the ways divide.
            (
                "for (i = 1; i <= n; i++) z = z + abs(x[i] < 3 ? -x[i] : i)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + min((x[i], i - (x[i] < 3 ? 0 : 9))) * max(((x[i] > 2 ? i : 4), 7))",
                0,
                true,
            ),
            // A variable changes while something waits.
            ("for (i = 1; i <= n; i++) z = z + x[k++]", 0, true),
            ("for (i = 1; i <= n; i++) z = z + x[++j] * k", 0, true),
            (
                "for (i = 1; i <= n; i++) x[++j] = x[i] + (k = j) + x[k + 1]",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { z = z + x[(mod(i, 3) ? k++ : k)] + k; b = b + k; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z * .5 + x[k++] * x[k] - k",
                3301,
                true,
            ),
            (
                "for (i = 1; i <= 9; i++) z = z + x[k++ + k++] + abs(a = a - k--) + a",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[(i == 9 ? 21 : i)] = abs(i > 3 ? -i : z++)",
                3301,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + min(((a = i), (b = a + b))) + (abs(k = i) > 4 ? abs(j = k + a) : j)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[(j = i)] = j + (i > 2 ? x[(j = j - 1)] : j) + j",
                0,
                true,
            ),
            (
                "while (k <= n) x[k++] = x[k] + (k < 6 ? abs(z++) : z)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + pi() * i + abs(pi())",
                0,
                true,
            ),
            // `x[i] > 2 ? i : (4, 7)`: a number on one way and a pair on the other one.
            (
                "for (i = 1; i <= n; i++) z = z + max((x[i] > 2 ? i : 4, 7))",
                0,
                false,
            ),
            (
                "for (i = 1; i <= n; i++) x[(x[i] > 4 ? i : 1)] = i",
                0,
                true,
            ),
            (
                "for (i = 1; i <= 12; i++) A[(mod(i, 5) ? 1 : 2), (i > 9 ? 2 : 1)] = A[(i > 4 ? 4 : i), (i < 3 ? 3 : 1)] + z",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + (i > 5 ? abs(i > 7 ? -z : 1) : min((i, (z > 4 ? 3 : z))))",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = i * 2 + (mod(i, 3) ? (z = i > 8 ? z + 1 : 4) : z) - z",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { a = z + (i > 3 ? (z = z + i) : 5) * (z = 2 + (i == 7 ? z : i)) + z; b = b + a; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + (i > 14 ? x[i] : x[(i == 13 ? 30 : i)])",
                3301,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[(i == 9 ? 21 : i)] = abs(i > 3 ? -i : z)",
                3301,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[(i == 9 ? . : 2)] = x[2] + abs(i > 3 ? -i : 1)",
                3200,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z * .5 + abs(i > 13 ? log(14 - i) : i)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) if (abs(i > 7 ? z : i) > 3 | (i < 4 ? b : x[i]) == 1) { z = z - i; b = !b; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { if (mod(i, 4) == (i > 9 ? 1 : 2)) continue; if (abs(i > 12 ? i : 0) > 14) break; z = z + i; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= 6; i++) for (j = (i > 3 ? i : 1); j <= abs(i < 3 ? -4 : 6); j++) z = z + abs(i > j ? i - j : j) * x[(j > 5 ? i : j)]",
                0,
                true,
            ),
            (
                "i = 0; while (i++ < n) z = z + (i > 3 ? i : max((z, (i == 2 ? 4 : z))))",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + (x[i] > 2 ? (x[i] > 4 ? 1 : (x[i] > 3 ? z : i)) : (x[i] < 1 ? b : (a = z)))",
                0,
                true,
            ),
            ("for (i = 1; i <= n; i++) z = z + A[i]", 3201, false),
            ("for (i = 1; i <= n; i++) x[i] = (i > 9 ? .b : i)", 0, true),
            (
                "x[4] = .a; for (i = 1; i <= n; i++) z = z + (x[i] < .)",
                0,
                true,
            ),
            (
                "x[4] = .a; for (i = 1; i <= n; i++) if (x[i] >= .) x[i] = 5",
                0,
                true,
            ),
            ("x[4] = .a; for (i = 1; i <= n; i++) z = x[i] + z", 0, true),
            ("for (i = 1; i <= n; i++) z = z * 1e40 + 1", 0, true),
            (
                "for (i = 1; i <= n; i++) if (i == 15) s = s + \"hit\"; else z = z + i",
                0,
                true,
            ),
            ("for (i = 1; i <= n; i++) s = s + \"a\"", 0, false),
            ("for (i = 1; i <= n; i++) z = z + next(i)", 0, false),
            (
                "for (i = 1; i <= n; i++) { if (i == 10) z = next(i) + z; z = z + i; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { if (i == 10) z = (1, 2); a = i; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { z = z + 1; if (i == 7) *p = 100; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { if (i == 7) x = x \\ 1; x[i] = z = z + x[i]; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { g = g + 1; z = z + g; }",
                0,
                true,
            ),
            ("for (i = 1; i <= n; i++) x[i] = 0", 0, true),
            (
                "for (i = 1; i <= n; i++) for (j = 1; j <= rows(E); j++) z = z + 1",
                0,
                true,
            ),
            ("for (i = 1; i <= n; i++) z = z + E[i, 1]", 3301, false),
            ("for (i = 1; i <= n; i++) z = z + (i, 2)[1]", 0, false),
            (
                "for (i = 1; i <= n; i++) { n = n - 1; i = i + (n > 15); }",
                0,
                true,
            ),
            // An assignment within an expression changes what is read after it, not before.
            ("for (i = 1; i <= n; i++) b = (a = a + i) * 2 - a", 0, true),
            (
                "for (i = 1; i <= n; i++) a = a + (a = i * 2) * (b = a + 1) - b",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) if ((a = a + 1) > b) b = a + (a = 0)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + (a = (b = i) + a) * (a > 3 ? (a = a - 7) : b)",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { a = i; b = a + a++ * a - --a; k = (a = b) + a; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) x[(j = mod(i, 5)) + 1] = (j = j + x[j + 1]) - j++",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { j = 1; z = z + x[(mod(i, 2) ? 3 : (j = 2))] * j; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { j = 1; z = z + x[(mod(i, 2) ? (j = 2) : 3)] * j; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { j = 1; z = z + abs((mod(i, 3) ? j++ : (mod(i, 2) ? 5 : ++j))) * j; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { a = i; b = 2 * i; z = z + abs((j = a) + (a = b)) * j - a; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { a = mod(i, 5) + 1; b = 7 - a; z = z + x[(k = a) + (a = b) - a] * k - a; }",
                0,
                true,
            ),
            // What a pass has computed or read before is not computed again, unless it has changed.
            (
                "for (i = 1; i <= n; i++) { a = k * 3 + x[i]; k = k + 1; b = b + k * 3 - x[i]; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { a = x[i]; j = i; x[j] = a + 1; z = z + x[i] * x[i]; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { a = i * 2; a = a + i * 2; b = i * 2; i = i + 1; z = z + i * 2 + a; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + (i > 5 ? x[i] : -x[i]) * x[i]",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { k = (a & n); k = x[i]; x[i] = x[i] - k * .75; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { x[i] = (x[i] + 1) * x[i]; z = z + x[i]; x[i] = x[i] / 2; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { z = z + round(i / 3); a = round(x[i], .3); }",
                0,
                true,
            ),
            // Functions of missing numbers.
            (
                "x[4] = .a; for (i = 1; i <= n; i++) if (!missing(x[i])) z = z + x[i]",
                0,
                true,
            ),
            (
                "x[4] = .; for (i = 1; i <= n; i++) { a = a + missing(x[i]); b = b + nonmissing(x[i]); x[i] = floor(x[i]); }",
                0,
                true,
            ),
            (
                "x[4] = .a; for (i = 1; i <= n; i++) { x[i] = editmissing(x[i], i - 9); z = z + sin(x[i]); }",
                0,
                true,
            ),
            (
                "x[4] = .a; for (i = 1; i <= n; i++) { z = max((z, x[i])); a = min((a \\ x[i] \\ 3 - i)); x[i] = normal(x[i]); }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + max((A[1, i], 1))",
                3301,
                false,
            ),
            (
                "for (i = 1; i <= n; i++) z = max((z, i)) + max((x[i], (a = i)))",
                0,
                true,
            ),
            ("for (i = 1; i <= n; i++) z = z + sum((x[i], 1))", 0, false),
            ("for (i = 1; i <= n; i++) z = max((z, i, B))", 3200, false),
            // Parts that do not fit, and parts that fit: the first of two equal numbers counts.
            (
                "for (i = 1; i <= n; i++) { z = z + max((x[i], 1)); if (i == 15) z = max((x[i], 1 \\ 2)); }",
                3200,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { z = z + min((x[i], 1)); if (i == 15) z = min(((x[i] \\ 2), 3)); }",
                3200,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { z = z + min((x[i], 1)); if (i == 15) z = max((3 \\ (x[i], 2))); }",
                3200,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { z = z + x[i]; if (i == 15) z = max(((1, 2, 3) \\ (i, z))); }",
                3200,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) z = z + max(((x[i], 1) \\ (2, i))) - min((x[i], i, 3) \\ (2, 1, -i))",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { a = min(((1 \\ 0), (-0 \\ x[i]))); b = b + 1; }",
                0,
                false,
            ),
            (
                "for (i = 1; i <= n; i++) { a = min(((1, -0) \\ (0, x[i]))); b = max((-0, 0 * i)); }",
                0,
                true,
            ),
            // A comparison that nothing else reads is a jump.
            (
                "for (i = 1; i <= n; i++) if (i < 4 | i > 15) z = z + i; else b = b - i",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { if (i < 4 | x[i] > 3 & i != 18) z = z + i; if (i > 9 & x[i] < 4 & i != 12) a = a - i; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { if (a = i > 4 | i == 2) z = z + a; if (x[i] & i - 7) b = b + 1; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { p = &(x[i]); z = z + *p; }",
                0,
                false,
            ),
            // A cell gets the value of several branches and is read again.
            (
                "for (i = 1; i <= n; i++) { a = x[i] = (i > 5 ? i : b); z = z + ((b + 1) + (x[i] + (i > 3 ? 1 : 2))); }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { b = x[i] = (i > 5 ? a + i : i); z = a + (x[i] + (a = a + 1)); }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { b = x[i] = (i > 5 ? a + i : i); z = a + (a = x[i]); }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) if ((x[i] = (i > 5 && b < 9)) > 0) b = b + (x[i] + (i > 8 ? b : 1));",
                0,
                true,
            ),
            // Too large after some passes, and then a number again.
            (
                "for (i = 1; i <= n; i++) { z = z * 1e50 + 1; if (mod(i, 17) == 0) z = i; }",
                0,
                true,
            ),
            (
                "for (i = 1; i <= n; i++) { z = z + 2e307; b = b + (z >= .); if (i == 9) z = 5; }",
                0,
                true,
            ),
            ("add(2, z); add(z, z); add(x[3], a)", 0, false),
            ("fill(x, B); fill(x, x)", 0, false),
            // Two names for one matrix do no harm while the loop only reads it.
            ("z = product(x, x)", 0, true),
        ] {
            let tree = end_of(MataEngineMode::Ast, body);
            let run = end_of(MataEngineMode::Bytecode, body);
            if (run.0, &run.1) != (tree.0, &tree.1) {
                wrong.push(format!("{body}\n  {tree:?}\n  {run:?}"));
            } else if (run.0, run.2) != (rc, is_fast) {
                wrong.push(format!("{body}: r({}), translated: {}", run.0, run.2));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// `goto` leads back to a label in front of the loop, in the loop around it, or to itself.
    #[test]
    fn labels_in_front_of_a_loop() {
        const BODIES: [&str; 9] = [
            "for (i = 1; i <= n; i++) { j = 3; if (i >= 9) goto M; L: if (j > rows(x)) goto E; z = z + j; M: j++; if (j < 99) goto L; E: k = j; }",
            "L: k++; for (i = 1; i <= n; i++) { z = z + i * k; if (i == 15 & k < 5) goto L; }",
            "L: k++; for (i = 1; i <= n; i++) { z = z + i * k; if (0) goto L; }",
            "for (i = 1; i <= n; i++) { z = z + i; if (0) { L: goto L; } }",
            "for (i = 1; i <= n; i++) { z = z + i; if (i > 99) { L: a = a; goto L; } }",
            "for (i = 1; i <= n; i++) { j = 0; L: j++; for (k = 1; k <= n; k++) { z = z + j; if (k == 12 & j < 3) goto L; } }",
            "for (i = 1; i <= n; i++) { j = 0; L: j++; z = z + j * i; if (j < 12) goto L; }",
            "L: k++; i = 0; while (i < n) { i++; if (i == 18 & k < 4) goto L; z = z + x[i] / k; }",
            "L: k++; i = 0; do { i++; if (i == 9 & k < 4) goto L; z = z + x[i] / k; } while (i < n)",
        ];
        for body in BODIES {
            let tree = end_of(MataEngineMode::Ast, body);
            let run = end_of(MataEngineMode::Bytecode, body);
            assert_eq!((tree.0, &tree.1), (0, &run.1), "{body}");
        }
    }

    /// `goto` leads into a loop past its condition. The label is all that is in the loop.
    #[test]
    fn a_loop_that_is_entered_behind_its_start() {
        for (condition, step) in [
            ("j <= rows(x)", "j++"),
            ("j <= length(x) + 2", "j++"),
            ("j >= cols(x)", "j--"),
            ("j * 2 <= n", "j++"),
            ("j < A[1, 1] + 7", "j++"),
        ] {
            for first in ["i >= 9", "i >= 1", "mod(i, 2)"] {
                let start = format!("for (i = 1; i <= n; i++) {{ j = ({first} ? 3 : 1);");
                let end = "z = z + j * i; }";
                let body =
                    format!("{start} if ({first}) goto L; for (; {condition}; {step}) L: ; {end}");
                let same = format!("{start} do {step}; while ({condition}); {end}");
                let run = end_of(MataEngineMode::Bytecode, &body);
                let expected = end_of(MataEngineMode::Ast, &same);
                assert_eq!((run.0, &run.1), (0, &expected.1), "{body}");
                assert!(run.2, "{body}");
            }
        }
    }

    /// Several branches can lead to one value, and each of them counts, whatever reads the value.
    #[test]
    fn a_value_of_several_branches_counts_each_of_them() {
        const VALUES: [&str; 7] = [
            "(k ? a : b)",
            "(k ? a < b : b < a)",
            "(a ? b > 1 : k > 0)",
            "(a > 2 ? 1 : (b > 2 ? 2 : 0))",
            "(k && a < b)",
            "(a < 2 || b < 2)",
            "-(k ? a : b)",
        ];
        const USES: [&str; 10] = [
            "if (@) z = z + 1",
            "if (!(@)) z = z + 3; else z = z - i",
            "z = z + (@)",
            "z = @; g = g + z",
            "j = z = @; g = g * 1.5 + j",
            "x[i] = @",
            "x[abs(@) + 1] = i",
            "z = z + abs(@)",
            "if ((@) & i > 3) z = z + i",
            "if (i > 3 | (@)) z = z - i / 8",
        ];
        let mut wrong = Vec::new();
        let mut values: Vec<String> = VALUES.map(String::from).to_vec();
        for (left, right) in VALUES
            .iter()
            .flat_map(|left| VALUES.map(|right| (left, right)))
        {
            values.extend(["&", "|", "+"].map(|op| format!("{left} {op} {right}")));
        }
        for value in values {
            let loops = USES.map(|part| {
                let part = part.replace('@', &value);
                format!(
                    "for (i = 1; i <= n; i++) {{ a = mod(i, 7); b = mod(i, 5); k = mod(i, 3); {part}; }}"
                )
            });
            let body = loops.join("\n");
            let tree = end_of(MataEngineMode::Ast, &body);
            let run = end_of(MataEngineMode::Bytecode, &body);
            assert!(
                run.0 == 0 && run.2,
                "{value}: r({}), translated: {}",
                run.0,
                run.2
            );
            if run.1 != tree.1 {
                wrong.push(value);
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// `text` runs in a function after `first`: how many passes were made in blocks.
    fn passes_in_blocks(first: &str, text: &str) -> u64 {
        let mut vm = MataVm::new();
        let mut host = TestHost::default();
        for text in [FUNCTIONS, first] {
            vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                .unwrap();
        }
        PASSES_IN_BLOCKS.set(0);
        vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        PASSES_IN_BLOCKS.get()
    }

    /// What a block knows about cells that no pass of the next one needs, of this loop or another
    /// one, does not end that.
    #[test]
    fn blocks_know_nothing_of_the_blocks_before() {
        const SCAN: &str = "
real scalar scan(real colvector x, real scalar at) {
real scalar i, z
z = 0
for (i = 1; i <= rows(x); i++) {
if (i == at) x[i] = 9
z = z + x[i]
}
return(z)
}
void back(real colvector x) {
real scalar i
for (i = rows(x); i >= 1; i--) x[i] = i * .5
}
x = 1::20000
y = 1::400
z = scan(x, 0)
";
        let never = passes_in_blocks(SCAN, "z = scan(x, 0)");
        assert!(never > 19_900, "{never}");
        let once = passes_in_blocks(SCAN, "z = scan(x, 300)");
        assert!(once > 19_500, "{once}");
        assert_eq!(
            passes_in_blocks(&format!("{SCAN}back(y)"), "z = scan(x, 0)"),
            never
        );
    }

    const PASSES: u64 = 4_000;

    /// Run a loop with this body, and see how many passes it makes in blocks.
    fn passes_of(body: &str, d: u64, p: u64) -> u64 {
        let function = format!(
            "real scalar f(real colvector x, real scalar d, real scalar p) {{
real scalar i, s, t
s = 0
t = 1
for (i = 201; i <= {}; i++) {{ {body}; }}
return(s + t)
}}
x = (1::4500) :/ 7
",
            PASSES + 200,
        );
        passes_in_blocks(&function, &format!("z = f(x, {d}, {p})"))
    }

    /// Passes after one that reads what a pass of the same block has written, or that changes a
    /// variable under a condition, were made for nothing.
    #[test]
    fn blocks_are_as_long_as_the_way_to_the_pass_that_ends_them() {
        const DISTANCE: &str = "x[i] = floor(x[i - d] * .5) + i";
        const SELDOM: &str = "if (mod(i, p) == 1) x[i] = 1; s = s + x[i]";
        const STOP: &str = "x[i] = x[i] * t; if (mod(i, p) == 0) t = 3 - t";
        const WAYS: [&str; 10] = [
            DISTANCE,
            SELDOM,
            STOP,
            "s = s + x[i] * t; if (mod(i * d, 1009) < 1009 / p) t = x[i]",
            "s = s + x[i - d]; x[i] = x[i - d] * .5 + 1",
            "if (mod(i, p) == 0) x[i + d] = i; s = s + x[i]",
            "x[i] = s * .001; if (mod(i, p) == 0) s = s + x[i - d]; s = s * .5",
            "if (mod(i, p) < 9) x[i] = s * 1e-3 + 1; if (mod(i, p + 7) < 5) s = s + x[i - d]",
            "if (floor(i / p) == 2) x[i] = 1; else x[i + d] = 2; s = s + x[i] * x[i + 1]",
            "x[mod(i * d, 900) + 1] = i; if (mod(i, p) == 0) s = s + x[mod(i, 900) + 1]",
        ];
        let mut is_wrong = Vec::new();
        for way in WAYS {
            for d in [1, 3, 8, 11, 12, 13, 17, 31, 40, 64, 90, 127, 128, 200] {
                for p in [2, 9, 20, 50, 77, 130, 300, 1000] {
                    PASSES_TRIED.set(0);
                    let made = passes_of(way, d, p);
                    let for_nothing = PASSES_TRIED.get() - made;
                    // The blocks compute at most as many passes as two such loops have, and much
                    // fewer if the way is always the same.
                    let most = match way {
                        DISTANCE => PASSES / 16,
                        STOP => PASSES / 3,
                        _ => 2 * PASSES - made,
                    };
                    let is_far = match way {
                        DISTANCE => d >= 12,
                        SELDOM => p >= 300,
                        STOP => p >= 20,
                        _ => false,
                    };
                    if for_nothing > most || is_far && made < PASSES * 3 / 4 {
                        is_wrong.push(format!(
                            "{way}, d = {d}, p = {p}: {made} in blocks, {for_nothing} for nothing"
                        ));
                    }
                }
            }
        }
        assert!(is_wrong.is_empty(), "{}", is_wrong.join("\n"));
    }

    /// A function that takes long is not called for passes that do not need it.
    #[test]
    fn functions_are_seldom_called_for_nothing() {
        const SELDOM: &str = "if (mod(i, p) == 0) s = s + normal(x[i])";
        const WAYS: [&str; 6] = [
            SELDOM,
            "x[i] = normal(x[i - d]) + i",
            "s = s + normal(x[i] * t); if (mod(i, p) == 0) t = x[i]",
            "s = s + normal(x[i] * t); if (mod(i * d, 1009) < 1009 / p) t = x[i]",
            "if (mod(i, p) == 0) x[i + d] = i; s = s + normal(x[i])",
            "x[mod(i * d, 900) + 1] = i; if (mod(i, p) < 5) s = normal(s + x[mod(i, 900) + 1])",
        ];
        let mut is_wrong = Vec::new();
        for way in WAYS {
            for d in [1, 3, 8, 13, 31, 64, 90, 127, 200] {
                for p in [2, 9, 20, 50, 130, 300, 1000] {
                    CALLS.set(0);
                    let made = passes_of(way, d, p);
                    let calls = CALLS.get();
                    let most = if way == SELDOM {
                        PASSES / p + 1
                    } else {
                        made + PASSES / 5
                    };
                    if calls > most {
                        is_wrong.push(format!(
                            "{way}, d = {d}, p = {p}: {calls} calls for {made} passes in blocks"
                        ));
                    }
                }
            }
        }
        assert!(is_wrong.is_empty(), "{}", is_wrong.join("\n"));
    }

    /// A step to the next pass that is far outside of the matrix.
    #[test]
    fn a_wide_step_is_no_cell() {
        for (body, rc) in [
            ("z = total(X, 1, 1e13, 1)", 0),
            ("z = total(X, 1, 1e13, 2e13)", 3301),
            ("z = total(X', 1, 1e13, 1) + total(X', 1, 999999, 1e6)", 0),
            ("z = total(X, 2 ^ 50, 1, 2 ^ 50 + 200)", 3301),
            ("z = total(X, 1, 1, 1) + total(X, 4e9, 1, 4e9 + 1)", 3301),
            // The first pass finds a cell, or none does.
            ("far(z, X, 0, 1e13)", 3301),
            ("far(z, X, 0, -1e13)", 3301),
            ("far(z, X, 1e13, 1e13)", 3301),
            ("far(z, X', 999999, 1e6)", 3301),
            ("far(z, X', 0, 1e13)", 3301),
        ] {
            let ends = [MataEngineMode::Ast, MataEngineMode::Bytecode].map(|engine| {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut host = TestHost::default();
                let text = format!(
                    "real scalar total(real matrix X, real scalar first, real scalar step, real scalar last) {{
real scalar i, z
z = 0
for (i = first; i <= last; i = i + step) z = z + X[i, 1]
return(z)
}}
void far(real scalar z, real matrix X, real scalar first, real scalar step) {{
real scalar i
for (i = 1; i <= 300; i++) z = z + X[(i - 1) * step + first + 1, 1]
}}
z = total(J(400, 2, 1.5), 1, 1, 400)
far(z, J(400, 2, 1.5), 0, 1)
X = J(1, 1000000, 2.5)
{body}
st_numscalar(\"z\", z)
"
                );
                let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
                let z = host.st_numscalar("z").unwrap();
                (end.map_or_else(|e| e.stata_rc(), |()| 0), z)
            });
            assert_eq!(ends[0], ends[1], "{body}");
            assert_eq!(ends[1].0, rc, "{body}");
        }
    }

    /// Blocks take time to write, which a loop with few passes left does not win back.
    #[test]
    fn short_loops_get_blocks_only_if_they_run_often() {
        STARTS_WITH_BLOCKS.set(false);
        const SUM: &str = "
real scalar total(real scalar n) {
real scalar i, z
z = 0
for (i = 1; i <= n; i++) z = z + i
return(z)
}
real scalar down(real colvector x) {
real scalar i, z
z = 0
for (i = rows(x); i >= 1; i--) z = z + x[i]
return(z)
}
real scalar open(real scalar n) {
real scalar i, z
i = z = 0
while (i < n & i != -5) {
i = i + 1
z = z + i
}
return(z)
}
real scalar upto(real colvector x) {
real scalar i, z
z = 0
for (i = 1; i <= rows(x); i++) z = z + x[i]
return(z)
}
real scalar table(real scalar n, real scalar m) {
real scalar i, j, z
z = 0
for (i = 1; i <= n; i++) for (j = 1; j <= m; j++) z = z + i * j
return(z)
}
real scalar cube(real scalar n) {
real scalar i, j, k, z
z = 0
for (i = 1; i <= n; i++) for (j = 1; j <= 3; j++) for (k = 1; k <= 4; k++) z = z + i * j - k
return(z)
}
real scalar box(real scalar n, real scalar m) {
real scalar i, j, k, z
z = 0
for (i = 1; i <= n; i++) for (j = 1; j <= m; j++) for (k = 1; k <= 25; k++) z = z + i * j - k
return(z)
}
real scalar growing(real scalar n) {
real scalar i, j, k, z
z = 0
for (i = 1; i <= n; i++) {
for (j = 1; j <= i; j = j + 20) for (k = 1; k <= 5; k++) z = z + j * k
}
return(z)
}
real scalar open_table(real scalar n) {
real scalar i, j, z
i = z = 0
while (i < n & i != -5) {
i = i + 1
for (j = 1; j <= 5; j++) z = z + i * j
}
return(z)
}
";
        for (text, has_blocks) in [
            ("z = total(300)", false),
            ("z = total(2000)", false),
            ("z = total(9000)", true),
            ("for (k = 1; k <= 5; k++) z = total(300)", false),
            ("for (k = 1; k <= 20; k++) z = total(300)", true),
            ("z = upto(1::900)", false),
            ("z = upto(1::9000)", true),
            ("z = down(1::900)", false),
            ("z = down(1::9000)", true),
            // Nobody knows when this one ends.
            ("z = open(1900)", false),
            ("z = open(9000)", true),
            ("for (k = 1; k <= 20; k++) z = open(300)", true),
            // To write out the inner loops takes longer.
            ("z = table(400, 5)", false),
            ("z = table(900, 5)", false),
            ("z = table(4000, 5)", true),
            ("for (k = 1; k <= 20; k++) z = table(400, 5)", true),
            ("z = growing(80)", false),
            ("z = growing(700)", true),
            ("z = open_table(600)", false),
            ("z = open_table(3000)", true),
        ] {
            let passes = passes_in_blocks(SUM, text);
            assert_eq!(passes > 0, has_blocks, "{text}: {passes}");
        }
        for (text, is_written) in [
            ("for (k = 1; k <= 900; k++) z = table(40, 30)", false),
            ("for (k = 1; k <= 900; k++) z = table(50, 30)", true),
            (
                "for (k = 1; k <= 900; k++) z = table(20, 30); z = table(50000, 30)",
                true,
            ),
            // Without blocks of its own, each pass of a short inner loop saves more.
            ("z = cube(300)", false),
            ("z = cube(1200)", true),
            // A loop in the middle that is too short for blocks of its own gets none.
            ("z = box(900, 10)", false),
            ("z = box(900, 29)", false),
            ("z = box(900, 30)", true),
            ("z = box(900, 50)", true),
        ] {
            WRITTEN_OUT.set(0);
            passes_in_blocks(SUM, text);
            let written = WRITTEN_OUT.get();
            assert_eq!(written, u64::from(is_written), "{text}");
        }
        STARTS_WITH_BLOCKS.set(true);
    }

    /// A run that stops to decide about blocks may end before it starts again. What it knew about
    /// its own passes says nothing about the next call.
    #[test]
    fn the_end_of_one_call_does_not_keep_the_next_from_blocks() {
        STARTS_WITH_BLOCKS.set(false);
        const SUM: &str = "
real scalar ends(real scalar n, real scalar m, real scalar at, real scalar how) {
real scalar i, k, z
z = 0
for (k = 1; k <= n; k++) {
for (i = 1; i <= m; i++) z = z + i * k
if (k == at) {
if (how == 1) break
if (how == 2) return(z)
if (how == 3) goto out
}
}
z = z + 1
out:
return(z)
}
";
        for at in 15..=35 {
            for how in 1..=3 {
                let first = format!("{SUM}z = ends(35, 100, {at}, {how})");
                // The same passes as before, and fewer of them with far more inner ones.
                for (next, all) in [("400, 100", 40_400), ("9, 5000", 45_009)] {
                    let passes = passes_in_blocks(&first, &format!("z = ends({next}, 0, 0)"));
                    assert!(
                        passes > all - 12_000,
                        "{next} after an end at {at} ({how}): {passes} of {all}"
                    );
                }
            }
        }
        STARTS_WITH_BLOCKS.set(true);
    }

    /// Passes get blocks only where that is faster for certain: enough passes, and with inner loops
    /// only if all make the same number of passes of these and none reads what others write.
    #[test]
    fn blocks_are_only_for_loops_that_win() {
        const INNER: &str = "
void nested(real scalar m, real scalar d) {
real scalar i, k, a, s
real colvector x, y, w
real matrix B
s = a = 0
x = w = mod((1::400) :* 7, 41)
y = J(400, 1, 1)
B = J(400, 8, 2)
for (k = 1; k <= 400; k++) { @; }
if (s + a + sum(y) + sum(B) == .) _error(3498)
}
nested(5, 0)
";
        for (body, least) in [
            (
                "a = 0; for (i = 1; i <= 5; i++) a = a + w[i] * x[k]; y[k] = a",
                2_000,
            ),
            ("for (i = 1; i <= m; i++) s = s + w[i] * x[k]", 2_000),
            ("for (i = m; i >= 1; i--) s = s + w[i] * x[k]", 2_000),
            ("for (i = 1; i <= cols(B); i++) s = s + B[k, i]", 2_000),
            ("for (i = 1; i <= cols(B); i++) B[k, i] = i * x[k]", 2_000),
            (
                "for (i = 1; i <= 2; i++) for (a = 1; a <= m; a++) s = s + a * i",
                2_000,
            ),
            (
                "for (i = 1; i <= m; i++) s = s + normal(i); s = s + exp(x[k])",
                2_000,
            ),
            (
                "for (i = 1; i <= m; i++) { if (w[i] > x[k]) break; s = s + 1; }",
                800,
            ),
            (
                "a = cols(B); for (i = 1; i <= a; i++) s = s + B[k, i]",
                2_000,
            ),
            // Every pass can make another number of passes.
            ("for (i = 1; i <= mod(k, 5); i++) s = s + w[i] * x[k]", 0),
            ("for (i = mod(k, 5); i <= m; i++) s = s + i * x[k]", 0),
            (
                "if (mod(k, 2)) i = 1; while (i <= m) { s = s + w[i] * x[k]; i++; }",
                0,
            ),
            ("a = x[k]; while (a > 1) a = a / 2; s = s + a", 0),
            (
                "for (i = 1; i <= m; i++) { s = s + 1; if (w[i] > x[k]) i++; }",
                0,
            ),
            (
                "a = cols(B); a = a - 1; for (i = 1; i <= a; i++) s = s + B[k, i]",
                0,
            ),
            (
                "if (x[k] > 30) a = cols(B); for (i = 1; i <= a; i++) s = s + B[k, i]",
                0,
            ),
            // Another pass may have written the cell.
            ("for (i = 1; i <= m; i++) y[k] = y[k] + w[i]", 0),
            ("for (i = 1; i <= m; i++) B[k, i] = B[k, 1] + w[i]", 0),
            ("s = s + y[k]; for (i = 1; i <= m; i++) y[i] = w[i]", 0),
        ] {
            PASSES_TRIED.set(0);
            let passes = passes_in_blocks(&INNER.replace('@', body), "nested(5, 0)");
            let tried = PASSES_TRIED.get();
            // An inner loop that nobody knows the end of tries a few.
            let is_right = if least == 0 {
                tried < 200
            } else {
                passes >= least
            };
            assert!(is_right, "{body}: {passes}, {tried} tried");
        }
        // Long inner loops have blocks of their own in each of the 400 passes.
        for (count, is_long) in [(32, false), (33, true)] {
            let body = format!("for (i = 1; i <= {count}; i++) s = s + i * x[k]");
            PASSES_TRIED.set(0);
            passes_in_blocks(&INNER.replace('@', &body), "nested(5, 0)");
            let tried = PASSES_TRIED.get();
            assert_eq!(tried > 400 * 32, is_long, "{body}: {tried} tried");
        }
        // So do those of a loop that makes too few passes itself. The bytecode makes its first.
        for (around, count) in [(12, 16), (20, 20), (30, 25), (40, 30)] {
            let [few, enough] = [around, around + 1].map(|passes| {
                let text = format!(
                    "real scalar f(real scalar n) {{
real scalar i, k, s
s = 0
for (k = 1; k <= n; k++) for (i = 1; i <= {count}; i++) s = s + (i + 1) * (k + 2) * (i + 3) - i
return(s)
}}
"
                );
                PASSES_TRIED.set(0);
                let calls = format!("for (r = 1; r <= 20; r++) z = f({passes})");
                passes_in_blocks(&text, &calls);
                PASSES_TRIED.get()
            });
            // The blocks of the outer loop are fewer: one for each call.
            assert!(
                few > 4 * enough,
                "{count} in {around}: {few} and {enough} tried"
            );
        }
        // The steps make the passes if an inner loop makes more or fewer, without a try.
        let inner = INNER.replace('@', "for (i = 1; i <= m; i++) s = s + w[i] * x[k]");
        for (text, has_blocks) in [
            ("nested(6, 0)", false),
            ("nested(4, 0)", false),
            ("nested(0, 0)", false),
            ("nested(5, 0)", true),
            ("nested(6, 0); nested(5, 0)", true),
        ] {
            let [(_, none), (passes, tried)] = ["x = 1", text].map(|text| {
                PASSES_TRIED.set(0);
                OTHER_INNER_PASSES.set(0);
                (passes_in_blocks(&inner, text), PASSES_TRIED.get())
            });
            // It does not ask in each of the 400 passes.
            let asked = OTHER_INNER_PASSES.get();
            assert!(asked <= 30, "{text}: asked {asked} times");
            assert!(none > 0, "the first call has blocks");
            assert_eq!(passes >= 2_000, has_blocks, "{text}: {passes}");
            assert_eq!(tried > none, has_blocks, "{text}: {tried} tried");
        }
        // Nor does it come to the blocks in each of them if these can end early.
        let inner = INNER.replace(
            '@',
            "for (i = 1; i <= m; i++) { if (w[i] > 99) break; s = s + x[k]; }",
        );
        for text in ["nested(6, 0)", "nested(4, 0)", "nested(0, 0)"] {
            let [none, all] = ["x = 1", text].map(|text| {
                COMES_TO_BLOCKS.set(0);
                passes_in_blocks(&inner, text);
                COMES_TO_BLOCKS.get()
            });
            // Inner loops have some of their own, to which each of their starts comes.
            assert!(all - none <= 450, "{text}: {}", all - none);
        }
        const MANY: &str = "s = s + (w[i + 1] + 1) * (i + 2) * (i + 3) - i / 3";
        for (body, fewest) in [
            (MANY, 12),
            (&format!("{MANY}; if (w[i + 1] > m) m = w[i + 1]"), 12),
            (&format!("{MANY}; if (w[i + 1] > 9) s = s + 1"), 16),
            (&format!("{MANY}; if (w[i + 1] > 99) break"), 12),
            (&format!("{MANY}; s = s + w[i + 1]^i"), 16),
            (
                &format!("{MANY}; s = s + (i == 2 ? 5 : 1) * w[i + 1]^i"),
                20,
            ),
            (&format!("{MANY}; if (mod(i, 2)) s = s + 1"), 12),
        ] {
            let text = "x = mod((1::400) :* 7, 41)\nz = f(x, 3, 0)";
            for (passes, has_blocks) in [(fewest - 1, false), (fewest, true)] {
                let function = format!(
                    "real scalar f(real colvector w, real scalar m, real scalar s) {{
real scalar i, k
for (k = 1; k <= 400; k++) {{
w[400] = w[400] + 1
for (i = 0; i < {passes}; i++) {{ {body}; }}
}}
return(s)
}}
"
                );
                let made = passes_in_blocks(&function, text);
                assert_eq!(made > 0, has_blocks, "{passes} passes of {body}: {made}");
            }
        }
    }

    /// A comparison that does not end the loop says nothing about the passes until then.
    #[test]
    fn loops_that_end_elsewhere_get_blocks() {
        STARTS_WITH_BLOCKS.set(false);
        // Each loop ends after 400 passes. Those of the inner loop count, too.
        const INNER: &str = "for (j = 1; j <= 50; j++) s = s + i * j";
        for (start, body, all) in [
            ("for (i = 1; i > 0; i++)", INNER, 20_400_u64),
            ("for (i = 1; i >= 1; i++)", INNER, 20_400),
            ("for (i = 1; 0 < i; i++)", INNER, 20_400),
            ("for (i = -1; i < 0; i--)", INNER, 20_400),
            ("for (i = -1; i < .; i--)", INNER, 20_400),
            ("for (i = -1; 0 >= i; i--)", INNER, 20_400),
            // Inner loops with few passes are written out.
            (
                "for (i = 1; i > 0; i++)",
                "for (j = 1; j <= 5; j++) s = s + i * j",
                2_400,
            ),
        ] {
            for calls in [1, 30] {
                let made = passes_in_blocks(&ends_elsewhere(start, body), &run(calls));
                // One call of the last loop ends before its blocks are written.
                let fewest = if calls == 1 {
                    all.saturating_sub(8_000)
                } else {
                    calls * all * 8 / 10
                };
                assert!(made >= fewest, "{start} {body}: {made} of {}", calls * all);
            }
        }
        // No inner loop.
        let made = passes_in_blocks(
            &ends_elsewhere("for (i = 1; i > 0; i++)", "s = s + i"),
            &run(30),
        );
        assert!(made > 30 * 300, "{made}");
        STARTS_WITH_BLOCKS.set(true);
    }

    /// The loop has always half a pass left, and two others about one.
    #[test]
    fn wrong_guesses_about_the_end_come_to_an_end() {
        STARTS_WITH_BLOCKS.set(false);
        const INNER: &str = "for (j = 1; j <= 50; j++) s = s + i * j";
        for (start, body) in [
            ("for (i = 1; i < n; i++)", format!("{INNER}; n = i + 1.5")),
            ("for (i = 1; i <= n; i++)", format!("{INNER}; n = n + 1")),
            ("for (i = 1; i <= i; i++)", INNER.to_string()),
        ] {
            let made = passes_in_blocks(&ends_elsewhere(start, &body), &run(1));
            assert!(made > 10_000, "{start} {body}: {made}");
        }
        STARTS_WITH_BLOCKS.set(true);
    }

    fn ends_elsewhere(start: &str, body: &str) -> String {
        format!(
            "real scalar f(real scalar n) {{
real scalar i, j, s, count
s = count = 0
{start} {{
{body}
if (++count == 400) break
}}
return(s)
}}
"
        )
    }

    fn run(calls: u64) -> String {
        format!("for (k = 1; k <= {calls}; k++) z = f(1.5)")
    }

    #[test]
    fn a_loop_has_no_negative_number_of_passes_left() {
        for (passes, count) in [
            (-1e9, None),
            (-0.5, None),
            (0.0, None),
            (f64::NAN, None),
            (0.5, Some(1)),
            (300.7, Some(300)),
            (f64::INFINITY, Some(u64::MAX)),
        ] {
            assert_eq!(super::at_least_one(passes), count, "{passes}");
        }
    }

    /// The Break key stops a loop that never ends.
    #[test]
    fn a_loop_without_an_end_can_be_stopped() {
        for (body, is_in_blocks) in [
            ("while (1) z = z + 1", true),
            ("while (1) for (i = 1; i <= 5; i++) x[i] = i", true),
            ("for (i = 1; i <= 1e15; i++) z = z + i", true),
            ("for (i = 1; i <= 1e15; i++) x[mod(i, 20) + 1] = i", true),
            (
                "while (1) { i = i + 1; if (i < 0) break; z = z + i; }",
                true,
            ),
            ("while (1) { a = b; b = z; z = a + 1; }", false),
        ] {
            let before = PASSES_IN_BLOCKS.get();
            let mut vm = MataVm::new();
            let mut host = TestHost {
                interrupt_after: Some(40),
                ..TestHost::default()
            };
            let text = format!("void f() {{{VARIABLES}{body}\n}}\nf()\n");
            let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
            assert_eq!(end.map_or_else(|e| e.stata_rc(), |_| 0), 1, "{body}");
            assert_eq!(PASSES_IN_BLOCKS.get() > before, is_in_blocks, "{body}");
        }
    }

    /// It stops each part of a run at the next look: the passes that are made until the loop decides
    /// about blocks, and the blocks.
    #[test]
    fn the_break_key_stops_a_loop_wherever_it_is() {
        STARTS_WITH_BLOCKS.set(false);
        for (body, decides_later) in [
            ("for (i = 1; i <= 2e6; i++) { z = z + i; y[1] = i; }", false),
            (
                "while (1) { i = i + 1; z = z + i; y[1] = i; if (i > 2e6) break; }",
                true,
            ),
            (
                "for (i = 1; i <= 4e5; i++) { for (j = 1; j <= 5; j++) z = z + 1; y[1] = i; }",
                true,
            ),
            (
                "for (k = 1; k <= 2e4; k++) { for (j = 1; j <= 90; j++) z = z + 1; y[1] = k; }",
                true,
            ),
        ] {
            let mut in_part = [0, 0];
            let mut last = 0.0;
            for polls in 0..40 {
                let before = [&BREAKS_BEFORE_BLOCKS, &BREAKS_IN_BLOCKS].map(|n| n.get());
                let mut vm = MataVm::new();
                let mut host = TestHost::default();
                // The argument holds what the loop has done.
                let text = format!("void f(y) {{{VARIABLES}{body}\n}}\ny = J(1, 1, 0)\n");
                vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                    .unwrap();
                host.polls.set(0);
                host.interrupt_after = Some(polls);
                let end = vm.run(&mut host, &b"f(y)"[..], &RunOptions::abort());
                assert!(
                    matches!(end, Err(crate::error::MataError::Interrupted)),
                    "{body} after {polls}"
                );
                // The one that ended the run, and the one of the bytecode there.
                let more = host.polls.get() - polls;
                assert!((1..=2).contains(&more), "{body} after {polls}: {more} more");
                host.interrupt_after = None;
                vm.run(
                    &mut host,
                    &b"st_numscalar(\"passes\", y[1])"[..],
                    &RunOptions::abort(),
                )
                .unwrap();
                let passes = host.scalars["passes"].to_stata_double();
                assert!(passes >= last, "{body} after {polls}: {passes} < {last}");
                last = passes;
                let after = [&BREAKS_BEFORE_BLOCKS, &BREAKS_IN_BLOCKS].map(|n| n.get());
                for (part, count) in in_part.iter_mut().enumerate() {
                    *count += after[part] - before[part];
                }
            }
            assert_eq!(in_part[0] > 4, decides_later, "{body}: {in_part:?}");
            assert!(in_part[1] > 4, "{body}: {in_part:?}");
        }
        STARTS_WITH_BLOCKS.set(true);
    }

    /// Another thread sets the sign for Break while the blocks run.
    #[test]
    fn another_thread_stops_the_blocks() {
        for body in [
            "for (i = 1; i <= 4e9; i++) z = z + i",
            "for (i = 1; i <= 1e9; i++) for (j = 1; j <= 5; j++) x[j] = j",
        ] {
            let before = BREAKS_IN_BLOCKS.get();
            let break_key = Arc::new(AtomicBool::new(false));
            let mut host = TestHost {
                break_key: break_key.clone(),
                ..TestHost::default()
            };
            let text = format!("void f() {{{VARIABLES}{body}\n}}\nf()\n");
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    std::thread::sleep(Duration::from_millis(100));
                    break_key.store(true, Ordering::Relaxed);
                });
                let end = MataVm::new().run(&mut host, text.as_bytes(), &RunOptions::abort());
                assert!(matches!(end, Err(crate::error::MataError::Interrupted)));
            });
            assert_eq!(BREAKS_IN_BLOCKS.get() - before, 1, "{body}");
        }
    }
}
