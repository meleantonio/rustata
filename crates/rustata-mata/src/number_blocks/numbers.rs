//! The numbers, conditions and cells of a block, and what is known about them without a look at
//! each one.

use super::lists::{Operand, fast};
use super::running::Stages;
use super::{Arithmetic, BLOCK, Blocks, Mask, Op};
use crate::value::MataReal;

/// Sums and products of whole numbers up to this size are exact.
const WHOLE: f64 = (1u64 << 51) as f64;

/// The numbers of a lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Form {
    Same(MataReal),
    /// Whole numbers at one distance: `first`, `first + step`, ... None of them is -0.
    Steps {
        first: f64,
        step: f64,
    },
    /// Those in the list.
    Each,
}

#[derive(Debug, Clone)]
pub(super) struct Numbers {
    pub(super) form: Form,
    /// The numbers of [`Form::Steps`] are in the list, too.
    pub(super) is_filled: bool,
    pub(super) list: Vec<MataReal>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Passes {
    None,
    All,
    Some,
}

#[derive(Debug, Clone)]
pub(super) struct Condition {
    pub(super) passes: Passes,
    /// All bits of the passes for which it holds.
    pub(super) list: Vec<u64>,
}

/// The cells that the passes use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Where {
    Nowhere,
    Steps { first: usize, step: isize },
    Each,
}

#[derive(Debug, Clone)]
pub(super) struct List {
    pub(super) cells: Where,
    pub(super) list: Vec<usize>,
}

/// The memory of a block, which is used again for the next one.
#[derive(Debug, Default)]
pub(crate) struct Memory {
    pub(super) lanes: Vec<Numbers>,
    pub(super) masks: Vec<Condition>,
    pub(super) lists: Vec<List>,
    /// The steps that write to matrices.
    pub(super) writes: Vec<Op>,
    pub(super) called: Vec<(u16, Option<Mask>)>,
    /// See [`super::BlockEnd::calls`].
    pub(super) calls: usize,
    pub(super) stages: Stages,
}

impl Memory {
    pub(super) fn make_room(&mut self, blocks: &Blocks) {
        let lane = || Numbers {
            form: Form::Same(MataReal::ZERO),
            is_filled: false,
            list: vec![MataReal::ZERO; BLOCK],
        };
        let mask = || Condition {
            passes: Passes::None,
            list: vec![0; BLOCK],
        };
        let list = || List {
            cells: Where::Nowhere,
            list: Vec::new(),
        };
        let grow = |now: usize, needed: u16| now.max(needed as usize);
        self.lanes
            .resize_with(grow(self.lanes.len(), blocks.lanes), lane);
        self.masks
            .resize_with(grow(self.masks.len(), blocks.masks), mask);
        self.lists
            .resize_with(grow(self.lists.len(), blocks.lists), list);
        // A step that no pass needs is left out, and must not leave the cells of another block.
        for list in &mut self.lists[..blocks.lists as usize] {
            list.cells = Where::Nowhere;
        }
    }
}

/// Whether it is a whole number, not -0 and not too large to add to it exactly.
pub(super) fn is_whole(x: f64) -> bool {
    x.abs() <= WHOLE && (x as i64 as f64).to_bits() == x.to_bits()
}

pub(super) fn steps(first: f64, step: f64) -> Option<Form> {
    let is_exact = is_whole(first) && first.abs() + BLOCK as f64 * step.abs() <= WHOLE;
    is_exact.then_some(Form::Steps { first, step })
}

/// Result of an operator on numbers at one distance, if they have one again.
pub(super) fn with_steps(how: Arithmetic, a: Form, b: Form) -> Option<Form> {
    use Arithmetic as A;
    use Form::{Same, Steps};
    let whole = |x: MataReal| Some(x.to_stata_double()).filter(|&x| is_whole(x));
    match (how, a, b) {
        (_, Same(a), Same(b)) => Some(Same(how.of(a, b))),
        (A::Add, Steps { first, step }, Same(x)) | (A::Add, Same(x), Steps { first, step }) => {
            steps(first + whole(x)?, step)
        }
        (A::Subtract, Steps { first, step }, Same(x)) => steps(first - whole(x)?, step),
        (A::Subtract, Same(x), Steps { first, step }) => steps(whole(x)? - first, -step),
        // A product of 0 and a negative number is -0.
        (A::Multiply, Steps { first, step }, Same(x))
        | (A::Multiply, Same(x), Steps { first, step }) => {
            let x = whole(x).filter(|&x| x > 0.0)?;
            steps(first * x, step * x)
        }
        _ => None,
    }
}

/// 0, 1, 2, ...
const COUNT: [f64; BLOCK] = {
    let mut count = [0.0; BLOCK];
    let mut k = 0;
    while k < BLOCK {
        count[k] = k as f64;
        k += 1;
    }
    count
};

impl Numbers {
    /// Put the numbers in the list, if they are not there.
    pub(super) fn fill(&mut self, n: usize) {
        if let Form::Steps { first, step } = self.form
            && !self.is_filled
        {
            let list = &mut self.list[..n];
            fast(
                #[inline(always)]
                || {
                    for (x, k) in list.iter_mut().zip(&COUNT) {
                        *x = MataReal::from_canonical_raw(first + k * step);
                    }
                },
            );
            self.is_filled = true;
        }
    }

    pub(super) fn operand(&self) -> Operand<'_> {
        match self.form {
            Form::Same(x) => Operand::Same(x),
            _ => Operand::Each(&self.list),
        }
    }
}

impl Condition {
    /// Find out whether it holds for all of the first `n` passes, for some or for none.
    pub(super) fn look(&mut self, n: usize) {
        let list = &self.list[..n];
        let (any, all) = fast(
            #[inline(always)]
            || (list.iter()).fold((0, u64::MAX), |(any, all), x| (any | x, all & x)),
        );
        self.passes = match (any, all) {
            (0, _) => Passes::None,
            (_, u64::MAX) => Passes::All,
            _ => Passes::Some,
        };
    }

    pub(super) fn holds(&self, pass: usize) -> bool {
        match self.passes {
            Passes::None => false,
            Passes::All => true,
            Passes::Some => self.list[pass] != 0,
        }
    }

    /// The first of `n` passes for which it is `value`, or `n`.
    pub(super) fn first(&self, value: bool, n: usize) -> usize {
        match (self.passes, value) {
            (Passes::All, true) | (Passes::None, false) => 0,
            (Passes::All, false) | (Passes::None, true) => n,
            (Passes::Some, _) => (self.list[..n].iter())
                .position(|&x| (x != 0) == value)
                .unwrap_or(n),
        }
    }
}

/// How many of the numbers `first`, `first + step`, ... are at least 1 and less than `end`, up to
/// the first one that is not, and at most `n`.
pub(super) fn inside((first, step): (f64, f64), end: f64, n: usize) -> usize {
    if !(first >= 1.0 && first < end) {
        return 0;
    }
    // Whole numbers, and `end` is one more than a number of cells.
    let (first, step, end) = (first as i64, step as i64, end as i64);
    let more = match step {
        0 => return n,
        1.. => (end - 1 - first) / step,
        _ => (first - 1) / -step,
    };
    n.min(more as usize + 1)
}

/// Whether all numbers of a form are whole and at one distance.
pub(super) fn progression(form: Form) -> Option<(f64, f64)> {
    match form {
        Form::Steps { first, step } => Some((first, step)),
        Form::Same(x) => {
            let x = x.to_stata_double();
            (x.abs() <= WHOLE).then_some((x as i64 as f64, 0.0))
        }
        Form::Each => None,
    }
}

/// How many passes there are before one that reads a cell which an earlier pass has written, at
/// most `n`. No pass before `first_read` reads one, and none before `first_write` writes one or any
/// other that does not hold for `writes`.
pub(super) fn before_meeting(
    (read, first_read): (&List, usize),
    (written, first_write): (&List, usize),
    writes: impl Fn(usize) -> bool,
    is_after: bool,
    n: usize,
) -> usize {
    let ends = |list: &List| match list.cells {
        Where::Nowhere => None,
        Where::Steps { first, step } => {
            let last = first as isize + (n as isize - 1) * step;
            Some((first.min(last as usize), first.max(last as usize)))
        }
        Where::Each => {
            let cells = &list.list[..n];
            Some((*cells.iter().min()?, *cells.iter().max()?))
        }
    };
    let (Some(r), Some(w)) = (ends(read), ends(written)) else {
        return n;
    };
    if r.1 < w.0 || w.1 < r.0 {
        return n;
    }
    // A pass that reads what it has written itself does not count, nor does one after it.
    let before = |first: usize| n.min(first.max(first_read));
    let own = before(first_write + usize::from(!is_after));
    if n == 1 {
        return own;
    }
    let (
        Where::Steps {
            first: read,
            step: read_step,
        },
        Where::Steps {
            first: written,
            step,
        },
    ) = (read.cells, written.cells)
    else {
        return 0;
    };
    let distance = read as isize - written as isize;
    if read_step == 0 && step != 0 {
        // All passes read one cell, and at most one of them writes it.
        let writer = Some(distance / step).filter(|writer| writer * step == distance);
        let writer = (writer.and_then(|writer| usize::try_from(writer).ok()))
            .filter(|&writer| writer < n && writes(writer));
        return writer.map_or(n, |writer| before(writer + usize::from(!is_after)));
    }
    if read_step != step {
        return 0;
    }
    if step == 0 {
        // One cell for all passes, which read what was there before the block until one writes.
        return own;
    }
    if distance % step != 0 {
        return n;
    }
    // Pass `k` reads what pass `k + distance / step` writes.
    match distance / step {
        0 if is_after => own,
        0.. => n,
        back => before(first_write + back.unsigned_abs()),
    }
}

impl List {
    /// Put the cells in the list, if they are not there.
    pub(super) fn fill(&mut self, n: usize) {
        if let Where::Steps { first, step } = self.cells {
            self.list.resize(BLOCK, 0);
            for (k, cell) in self.list[..n].iter_mut().enumerate() {
                *cell = (first as isize + k as isize * step) as usize;
            }
            self.cells = Where::Each;
        }
    }

    pub(super) fn at(&self, pass: usize) -> usize {
        match self.cells {
            Where::Steps { first, step } => (first as isize + pass as isize * step) as usize,
            _ => self.list[pass],
        }
    }
}

pub(super) fn all_or_none(holds: bool) -> Passes {
    if holds { Passes::All } else { Passes::None }
}

/// The number of a pass, if the form tells it.
pub(super) fn at_pass(form: Form, pass: usize) -> Option<MataReal> {
    match form {
        Form::Same(x) => Some(x),
        Form::Steps { first, step } => Some(MataReal::new(first + pass as f64 * step)),
        Form::Each => None,
    }
}
