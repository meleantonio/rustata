//! Makes a block of passes.

use super::lists::{Cellwise, Operand, Shape, cells, choose, fast, items, kept, zip};
use super::numbers::{
    Condition, Form, List, Memory, Passes, Where, all_or_none, at_pass, before_meeting, inside,
    is_whole, progression, steps, with_steps,
};
use super::running::{Now, Stages, follow};
use super::{
    Access, Arithmetic, BLOCK, Blocks, Held, Lane, Link, Mask, Op, Record, Subscript, Value,
};
use crate::number_loops::{Compare, Function, ListFunction, Place, Stop, Surroundings, before};
use crate::value::MataReal;

/// What [`Blocks::run`] has done.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockEnd {
    /// The passes, and those of the inner loops in them.
    pub(crate) count: usize,
    pub(crate) inner: usize,
    /// The comparison at the start of the loop has ended it.
    pub(crate) is_end: bool,
    /// The next pass reads a cell that one of these has written.
    pub(crate) met: Option<Met>,
    /// How often a function was called for one pass after the other, even if they do not count.
    pub(crate) calls: usize,
}

/// Whether the passes of a block that has met such a cell say how many the next one can make.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Met {
    /// As many again: each pass writes a cell, and a later one reads it.
    Always,
    Sometimes,
}

/// A block of passes that is being made.
struct Block<'r, 'a> {
    blocks: &'r Blocks,
    memory: &'r mut Memory,
    numbers: &'r mut [MataReal],
    around: &'r mut Surroundings<'a>,
    /// The passes that count: every one before this can be made without the steps.
    n: usize,
}

impl Blocks {
    /// Whether passes may read cells that others write, which ends a block.
    pub(crate) fn can_meet(&self) -> bool {
        !self.meetings.is_empty()
    }

    /// Make up to `most` passes from the start of a pass on.
    pub(crate) fn run(
        &self,
        most: usize,
        numbers: &mut [MataReal],
        around: &mut Surroundings<'_>,
        memory: &mut Memory,
        stop: &mut Stop,
    ) -> BlockEnd {
        memory.make_room(self);
        memory.writes.clear();
        memory.called.clear();
        memory.calls = 0;
        let mut block = Block {
            blocks: self,
            memory,
            numbers,
            around,
            n: most.min(BLOCK),
        };
        let mut at = 0;
        let mut is_end = false;
        while let Some(&op) = self.ops.get(at) {
            at += 1;
            if let Op::Skip { mask, to } = op {
                if block.memory.masks[mask as usize].passes == Passes::None {
                    at = to as usize;
                }
                continue;
            }
            let before = block.n;
            block.step(op);
            if block.n < before {
                is_end = matches!(op, Op::Stay { .. });
            }
            if block.n == 0 {
                return BlockEnd {
                    count: 0,
                    inner: 0,
                    is_end,
                    met: None,
                    calls: block.memory.calls,
                };
            }
        }
        let mut met = None;
        for meeting in &self.meetings {
            // A mask of steps that no pass needs is that of an earlier block, but then they have no
            // cells.
            let of = |list: u16, mask: Option<Mask>| {
                let first = mask.map_or(0, |mask| block.condition(mask).first(true, block.n));
                (&block.memory.lists[list as usize], first)
            };
            let read = of(meeting.read, meeting.reads);
            let written = of(meeting.written, meeting.writes);
            let writes = |pass: usize| block.is_for(meeting.writes, pass);
            let n = before_meeting(read, written, writes, meeting.is_after, block.n);
            if n < block.n {
                let has_steps = |list: &List| matches!(list.cells, Where::Steps { .. });
                let is_always = meeting.reads.is_none() && meeting.writes.is_none();
                met = Some(if is_always && has_steps(read.0) && has_steps(written.0) {
                    Met::Always
                } else {
                    Met::Sometimes
                });
                is_end = false;
                block.n = n;
            }
        }
        if block.n > 0 {
            block.write(stop);
        }
        let inner = self.inner.iter().map(|&mask| match block.passes(mask) {
            Passes::None => 0,
            Passes::All => block.n,
            Passes::Some => (0..block.n).filter(|&k| block.is_for(mask, k)).count(),
        });
        BlockEnd {
            count: block.n,
            inner: inner.sum(),
            is_end,
            met,
            calls: block.memory.calls,
        }
    }
}

impl Block<'_, '_> {
    fn form(&self, value: Value) -> Form {
        match value {
            Value::At(place) => Form::Same(self.numbers[place as usize]),
            Value::Exactly(x) => Form::Same(MataReal::new(x)),
            Value::Lane(lane) => self.memory.lanes[lane as usize].form,
        }
    }

    /// Make sure that [`Self::operand`] finds the numbers of each pass.
    fn fill(&mut self, value: Value) {
        if let Value::Lane(lane) = value {
            self.memory.lanes[lane as usize].fill(self.n);
        }
    }

    fn operand(&self, value: Value) -> Operand<'_> {
        match value {
            Value::At(place) => Operand::Same(self.numbers[place as usize]),
            Value::Exactly(x) => Operand::Same(MataReal::new(x)),
            Value::Lane(lane) => self.memory.lanes[lane as usize].operand(),
        }
    }

    fn set_form(&mut self, dst: Lane, form: Form) {
        let lane = &mut self.memory.lanes[dst as usize];
        lane.form = form;
        lane.is_filled = false;
    }

    /// Let `f` write the list of a lane, which it does not read.
    fn set(&mut self, dst: Lane, f: impl FnOnce(&Self, &mut [MataReal])) {
        let mut list = std::mem::take(&mut self.memory.lanes[dst as usize].list);
        f(self, &mut list[..self.n]);
        let lane = &mut self.memory.lanes[dst as usize];
        lane.list = list;
        lane.form = Form::Each;
        lane.is_filled = true;
    }

    fn set_running(&mut self, dst: Lane, links: &[Link], start: MataReal) {
        let mut stages = std::mem::take(&mut self.memory.stages);
        self.set(dst, |block, out| {
            block.follow(links, start, &mut stages, out);
        });
        self.memory.stages = stages;
    }

    fn set_mask(&mut self, dst: Mask, f: impl FnOnce(&Self, &mut [u64])) {
        let mut list = std::mem::take(&mut self.memory.masks[dst as usize].list);
        f(self, &mut list[..self.n]);
        let mask = &mut self.memory.masks[dst as usize];
        mask.list = list;
        mask.look(self.n);
    }

    fn condition(&self, mask: Mask) -> &Condition {
        &self.memory.masks[mask as usize]
    }

    fn passes(&self, mask: Option<Mask>) -> Passes {
        mask.map_or(Passes::All, |mask| self.condition(mask).passes)
    }

    fn is_for(&self, mask: Option<Mask>, pass: usize) -> bool {
        mask.is_none_or(|mask| self.condition(mask).holds(pass))
    }

    /// No pass of the mask can be made here.
    fn stop_at(&mut self, mask: Option<Mask>) {
        self.n = mask.map_or(0, |mask| self.condition(mask).first(true, self.n));
    }

    fn step(&mut self, op: Op) {
        match op {
            Op::Count {
                before,
                after,
                place,
                by,
                is_minus,
            } => self.count(before, after, place, by, is_minus),
            Op::Arithmetic { how, dst, a, b } => {
                if let Some(form) = with_steps(how, self.form(a), self.form(b)) {
                    return self.set_form(dst, form);
                }
                self.fill(a);
                self.fill(b);
                self.set(dst, |block, out| {
                    how.fill(block.operand(a), block.operand(b), out);
                });
            }
            Op::Negate { dst, from } => {
                self.fill(from);
                self.set(dst, |block, out| {
                    let from = block.operand(from);
                    let zero = Operand::Same(MataReal::ZERO);
                    fast(
                        #[inline(always)]
                        || {
                            zip(
                                from,
                                zero,
                                out,
                                #[inline(always)]
                                |x, _| kept(x, 0.0, -x),
                            )
                        },
                    );
                });
            }
            Op::Load { dst, access, mask } => {
                if self.find(access, mask) {
                    self.load(dst, access);
                } else {
                    self.set_form(dst, Form::Same(MataReal::ZERO));
                }
            }
            Op::Size {
                dst,
                call,
                matrix,
                is_own,
                mask,
            } => {
                let Some(Function::Size(which)) = self.around.calls[call as usize] else {
                    return self.stop_at(mask);
                };
                let size = if is_own {
                    self.around.own[matrix as usize].size(which)
                } else {
                    self.around.read[matrix as usize].size(which)
                };
                self.set_form(dst, Form::Same(size));
                self.memory.called.push((call, mask));
            }
            Op::Call {
                dst,
                call,
                x,
                y,
                mask,
            } => self.call(dst, call, (x, y), mask),
            Op::Number { dst, from } => match self.condition(from).passes {
                Passes::None => self.set_form(dst, Form::Same(MataReal::ZERO)),
                Passes::All => self.set_form(dst, Form::Same(MataReal::ONE)),
                Passes::Some => self.set(dst, |block, out| {
                    let from = &block.condition(from).list;
                    for (out, &from) in out.iter_mut().zip(from) {
                        *out = if from != 0 {
                            MataReal::ONE
                        } else {
                            MataReal::ZERO
                        };
                    }
                }),
            },
            Op::Choose {
                dst,
                mask,
                new,
                old,
            } => {
                let (one, other) = (self.form(new), self.form(old));
                if let (Form::Same(new), Form::Same(old)) = (one, other)
                    && new.to_stata_double().to_bits() == old.to_stata_double().to_bits()
                {
                    return self.set_form(dst, one);
                }
                let only = match self.condition(mask).passes {
                    Passes::None => old,
                    Passes::All => new,
                    Passes::Some => {
                        self.fill(new);
                        self.fill(old);
                        return self.set(dst, |block, out| {
                            let (new, old) = (block.operand(new), block.operand(old));
                            choose(&block.condition(mask).list, new, old, out);
                        });
                    }
                };
                let form = self.form(only);
                if form != Form::Each {
                    return self.set_form(dst, form);
                }
                self.set(dst, |block, out| {
                    if let Operand::Each(list) = block.operand(only) {
                        out.copy_from_slice(&list[..out.len()]);
                    }
                });
            }
            Op::Running { dst, place, links } => {
                let links = self.blocks.links_in(links);
                links.iter().for_each(|link| self.fill(link.by));
                let start = self.numbers[place as usize];
                self.set_running(dst, links, start);
            }
            Op::Compare { how, dst, a, b } => {
                if let Some(passes) = self.compared(how, a, b) {
                    self.memory.masks[dst as usize].passes = passes;
                    return;
                }
                self.fill(a);
                self.fill(b);
                self.set_mask(dst, |block, out| {
                    how.fill(block.operand(a), block.operand(b), out);
                });
            }
            Op::Record {
                dst,
                record,
                x,
                mask,
            } => self.record(dst, record, x, mask),
            Op::Truth { dst, from } => {
                if let Form::Same(x) = self.form(from) {
                    let holds = x.to_stata_double() != 0.0;
                    self.memory.masks[dst as usize].passes = all_or_none(holds);
                    return;
                }
                self.fill(from);
                self.set_mask(dst, |block, out| {
                    let zero = Operand::Same(MataReal::ZERO);
                    Compare::Unequal.fill(block.operand(from), zero, out);
                });
            }
            Op::Not { dst, from } => match self.condition(from).passes {
                Passes::None => self.memory.masks[dst as usize].passes = Passes::All,
                Passes::All => self.memory.masks[dst as usize].passes = Passes::None,
                Passes::Some => self.set_mask(dst, |block, out| {
                    for (out, from) in out.iter_mut().zip(&block.condition(from).list) {
                        *out = !from;
                    }
                }),
            },
            Op::Both { dst, a, b } => self.combine(dst, (a, b), Passes::All, |a, b| a & b),
            Op::Either { dst, a, b } => self.combine(dst, (a, b), Passes::None, |a, b| a | b),
            Op::Stay { how, a, b } => self.stay(how, a, b),
            Op::Leave { mask } => self.stop_at(Some(mask)),
            Op::Store { access, mask, .. } => {
                if self.find(access, mask) {
                    self.memory.writes.push(op);
                }
            }
            Op::Change {
                read,
                written,
                mask,
                ..
            } => {
                if self.find(read, mask) && self.find(written, mask) {
                    self.memory.writes.push(op);
                }
            }
            Op::Skip { .. } => {}
        }
    }

    fn record(&mut self, dst: Mask, record: Record, x: Value, mask: Option<Mask>) {
        self.fill(x);
        let start = self.numbers[record.place as usize];
        self.set_mask(dst, |block, out| {
            let x = block.operand(x);
            let is_new = |x: MataReal, best: MataReal| match record.is_first {
                true => record.how.holds(best, x),
                false => record.how.holds(x, best),
            };
            // As long as no pass is better than the start, no pass changes it.
            let same = Operand::Same(start);
            match record.is_first {
                true => record.how.fill(same, x, out),
                false => record.how.fill(x, same, out),
            }
            let here = mask.map(|mask| block.condition(mask));
            let is_here = |k: usize| here.is_none_or(|here| here.holds(k));
            let Some(first) = (0..out.len()).find(|&k| out[k] != 0 && is_here(k)) else {
                return out.fill(0);
            };
            out[..first].fill(0);
            let mut best = start;
            for (k, out) in out.iter_mut().enumerate().skip(first) {
                let is_better = is_here(k) && is_new(x.at(k), best);
                *out = if is_better { u64::MAX } else { 0 };
                if is_better {
                    best = x.at(k);
                }
            }
        });
    }

    fn count(&mut self, before: Lane, after: Lane, place: Place, by: Value, is_minus: bool) {
        let start = self.numbers[place as usize];
        let Form::Same(by) = self.form(by) else {
            unreachable!("a number that no pass changes");
        };
        let (first, step) = (start.to_stata_double(), by.to_stata_double());
        if is_whole(step) {
            let step = if is_minus { -step } else { step };
            if let (Some(old), Some(new)) = (steps(first, step), steps(first + step, step)) {
                self.set_form(before, old);
                return self.set_form(after, new);
            }
        }
        let how = if is_minus {
            Arithmetic::Subtract
        } else {
            Arithmetic::Add
        };
        self.set(after, |_, out| {
            let mut x = start;
            for out in out {
                x = how.of(x, by);
                *out = x;
            }
        });
        self.set(before, |block, out| {
            let after = &block.memory.lanes[after as usize].list;
            out[0] = start;
            let n = out.len();
            out[1..].copy_from_slice(&after[..n - 1]);
        });
    }

    /// Whether a comparison holds for all passes or for none, if the forms tell.
    fn compared(&self, how: Compare, a: Value, b: Value) -> Option<Passes> {
        let (a, b) = (self.form(a), self.form(b));
        if let (Form::Same(a), Form::Same(b)) = (a, b) {
            return Some(all_or_none(how.holds(a, b)));
        }
        // Rising or falling numbers are on one side of a limit if the first and last ones are.
        let holds = |k| how.holds(at_pass(a, k)?, at_pass(b, k)?).into();
        let (first, last): (Option<bool>, Option<bool>) = (holds(0), holds(self.n - 1));
        let is_order = !matches!(how, Compare::Equal | Compare::Unequal);
        (is_order && first == last).then_some(all_or_none(first?))
    }

    fn stay(&mut self, how: Compare, a: Value, b: Value) {
        match self.compared(how, a, b) {
            Some(Passes::All) => return,
            Some(_) => return self.n = 0,
            None => {}
        }
        let (from, to) = (self.form(a), self.form(b));
        let is_order = !matches!(how, Compare::Equal | Compare::Unequal);
        let holds = |k| Some(how.holds(at_pass(from, k)?, at_pass(to, k)?));
        if is_order && let Some(first) = holds(0) {
            // Rising or falling numbers cross a limit once.
            let (mut low, mut high) = (0, self.n - 1);
            while high - low > 1 {
                let middle = usize::midpoint(low, high);
                if holds(middle) == Some(true) {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            self.n = if first { high } else { 0 };
            return;
        }
        self.fill(a);
        self.fill(b);
        let (a, b) = (self.operand(a), self.operand(b));
        let end = (0..self.n).find(|&k| !how.holds(a.at(k), b.at(k)));
        self.n = end.unwrap_or(self.n);
    }

    /// `and` or `or` of two masks. `neutral` is the one that leaves the other as it is.
    fn combine(
        &mut self,
        dst: Mask,
        (a, b): (Mask, Mask),
        neutral: Passes,
        f: impl Fn(u64, u64) -> u64,
    ) {
        let (one, other) = (self.condition(a).passes, self.condition(b).passes);
        let only = match (one, other) {
            (Passes::Some, Passes::Some) => {
                return self.set_mask(dst, |block, out| {
                    let (a, b) = (&block.condition(a).list, &block.condition(b).list);
                    for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
                        *out = f(*a, *b);
                    }
                });
            }
            (one, _) if one == neutral => b,
            (_, other) if other == neutral => a,
            (Passes::Some, _) => b,
            _ => a,
        };
        match self.condition(only).passes {
            Passes::Some => self.set_mask(dst, |block, out| {
                out.copy_from_slice(&block.condition(only).list[..out.len()]);
            }),
            passes => self.memory.masks[dst as usize].passes = passes,
        }
    }

    /// Find the cells of a step. The block ends before a pass that has none. False if no pass
    /// needs a cell.
    fn find(&mut self, access: Access, mask: Option<Mask>) -> bool {
        let passes = self.passes(mask);
        let number = access.list as usize;
        if passes == Passes::None {
            self.memory.lists[number].cells = Where::Nowhere;
            return false;
        }
        let matrix = access.matrix as usize;
        let shape = if access.is_own {
            Shape::of(&self.around.own[matrix])
        } else {
            Shape::of(&self.around.read[matrix])
        };
        let (row, col) = match access.at {
            Subscript::Item(at) => (None, at),
            Subscript::Cell(row, col) => (Some(row), col),
        };
        let col_end = if row.is_some() {
            shape.col_end
        } else {
            shape.item_end
        };

        let row_steps = row.map_or(Some((1.0, 0.0)), |row| progression(self.form(row)));
        if let (Some(rows), Some(cols)) = (row_steps, progression(self.form(col))) {
            let row_end = if row.is_some() { shape.row_end } else { 2.0 };
            let good = inside(rows, row_end, self.n).min(inside(cols, col_end, self.n));
            if good == self.n || passes == Passes::All {
                self.n = good;
                // The first cell is there, and the second one too if there are two passes: so no
                // product is larger than the matrix. A step that no pass makes can have any size.
                let width = shape.cols as isize;
                let cell = |(row, col): (f64, f64)| row as isize * width + col as isize;
                let first = (good > 0).then(|| cell((rows.0 - 1.0, cols.0 - 1.0)) as usize);
                let step = (good > 1).then(|| cell((rows.1, cols.1)));
                self.memory.lists[number].cells = first.map_or(Where::Nowhere, |first| {
                    let step = step.unwrap_or(0);
                    Where::Steps { first, step }
                });
                return good > 0;
            }
        }

        row.into_iter().for_each(|row| self.fill(row));
        self.fill(col);
        let mut list = std::mem::take(&mut self.memory.lists[number].list);
        list.resize(BLOCK, 0);
        let is_good = {
            let list = &mut list[..self.n];
            match row {
                Some(row) => cells(self.operand(row), self.operand(col), &shape, list),
                None => items(self.operand(col), col_end, list),
            }
        };
        if is_good {
            self.memory.lists[number] = List {
                cells: Where::Each,
                list,
            };
            return true;
        }
        let end = {
            let col = self.operand(col);
            let row = row.map(|row| self.operand(row));
            let cell = |k: usize| {
                let col = before(col.at(k), col_end)?;
                match row {
                    Some(row) => Some(before(row.at(k), shape.row_end)? * shape.cols + col),
                    None => Some(col),
                }
            };
            // The cell of a pass that needs none is the first one, if there is any.
            (list[..self.n].iter_mut().enumerate()).find_map(|(k, to)| {
                let cell = cell(k);
                *to = cell.unwrap_or(0);
                (cell.is_none() && self.is_for(mask, k)).then_some(k)
            })
        };
        self.n = end.unwrap_or(self.n);
        self.memory.lists[number] = List {
            cells: Where::Each,
            list,
        };
        self.n > 0 && shape.count > 0
    }

    fn load(&mut self, dst: Lane, access: Access) {
        let number = access.list as usize;
        let Where::Steps { first, step } = self.memory.lists[number].cells else {
            return self.set(dst, |block, out| {
                let from = block.cells_of(access);
                for (out, &cell) in out.iter_mut().zip(&block.memory.lists[number].list) {
                    *out = from[cell];
                }
            });
        };
        if step == 0 {
            let x = self.cells_of(access)[first];
            return self.set_form(dst, Form::Same(x));
        }
        self.set(dst, |block, out| {
            let from = block.cells_of(access);
            match step {
                1 => out.copy_from_slice(&from[first..first + out.len()]),
                2.. => {
                    let from = from[first..].iter().step_by(step as usize);
                    out.iter_mut().zip(from).for_each(|(out, x)| *out = *x);
                }
                _ => {
                    let from = from[..=first].iter().rev().step_by(step.unsigned_abs());
                    out.iter_mut().zip(from).for_each(|(out, x)| *out = *x);
                }
            }
        });
    }

    fn cells_of(&self, access: Access) -> &[MataReal] {
        if access.is_own {
            &*self.around.own[access.matrix as usize].cells
        } else {
            self.around.read[access.matrix as usize].cells
        }
    }

    fn call(&mut self, dst: Lane, call: u16, (x, y): (Value, Option<Value>), mask: Option<Mask>) {
        let Some(Function::OfReals(function)) = self.around.calls[call as usize] else {
            return self.stop_at(mask);
        };
        self.memory.called.push((call, mask));
        let same = match (self.form(x), y.map(|y| self.form(y))) {
            (Form::Same(x), None) => Some((x, None)),
            (Form::Same(x), Some(Form::Same(y))) => Some((x, Some(y))),
            _ => None,
        };
        if let Some((x, y)) = same {
            return self.set_form(dst, Form::Same(function.call(x, y)));
        }
        self.fill(x);
        if let Some(y) = y {
            self.fill(y);
        }
        let list = self.blocks.functions[call as usize];
        let is_one_by_one = list == ListFunction::Other;
        // Others are as fast for all passes as for those that need them.
        let only =
            mask.filter(|&mask| is_one_by_one && self.condition(mask).passes == Passes::Some);
        let mut calls = if is_one_by_one { self.n } else { 0 };
        self.set(dst, |block, out| {
            let (x, y) = (block.operand(x), y.map(|y| block.operand(y)));
            let Some(only) = only.map(|mask| block.condition(mask)) else {
                return list.fill(function, x, y, out);
            };
            calls = 0;
            for (k, out) in out.iter_mut().enumerate() {
                *out = if only.holds(k) {
                    calls += 1;
                    function.call(x.at(k), y.map(|y| y.at(k)))
                } else {
                    MataReal::ZERO
                };
            }
        });
        self.memory.calls = self.memory.calls.max(calls);
    }

    /// The running value after each pass.
    fn follow(&self, links: &[Link], start: MataReal, stages: &mut Stages, out: &mut [MataReal]) {
        let links = links.iter().filter_map(|link| {
            let mask = match link.mask.map(|mask| self.condition(mask)) {
                Some(condition) if condition.passes == Passes::None => return None,
                Some(condition) if condition.passes == Passes::Some => Some(&*condition.list),
                _ => None,
            };
            Some(Now {
                change: link.change,
                by: self.operand(link.by),
                mask,
            })
        });
        follow(links, start, stages, out);
    }

    /// Write the cells and variables of the first `n` passes.
    fn write(&mut self, stop: &mut Stop) {
        let writes = std::mem::take(&mut self.memory.writes);
        let mut is_mixed = false;
        for &op in &writes {
            match op {
                Op::Store {
                    from,
                    access,
                    mask,
                    is_only: true,
                } => self.store(from, access, mask, stop),
                Op::Store { .. } => is_mixed = true,
                Op::Change {
                    read,
                    written,
                    links,
                    scratch,
                    mask,
                } => self.change((read, written), links, scratch, mask, stop),
                _ => {}
            }
        }
        if is_mixed {
            // Two steps may write to one cell, so the passes follow each other.
            for op in &writes {
                if let Op::Store { from, .. } = *op {
                    self.fill(from);
                }
            }
            for k in 0..self.n {
                for op in &writes {
                    if let Op::Store {
                        from,
                        access,
                        mask,
                        is_only: false,
                    } = *op
                        && self.is_for(mask, k)
                    {
                        let value = self.operand(from).at(k);
                        let cell = self.memory.lists[access.list as usize].at(k);
                        stop.wrote_missing |= value.is_missing();
                        self.around.own[access.matrix as usize].cells[cell] = value;
                    }
                }
            }
        }
        self.memory.writes = writes;

        for end in &self.blocks.ends {
            let last = match end.mask.map(|mask| self.condition(mask)) {
                Some(condition) => (0..self.n).rev().find(|&k| condition.holds(k)),
                None => Some(self.n - 1),
            };
            let Some(last) = last else {
                continue;
            };
            self.numbers[end.place as usize] = match end.held {
                Held::Condition(mask) if self.condition(mask).holds(last) => MataReal::ONE,
                Held::Condition(_) => MataReal::ZERO,
                Held::Number(value) => match self.form(value) {
                    Form::Each => self.operand(value).at(last),
                    form => at_pass(form, last).expect("a form without a list"),
                },
            };
        }
        for &(call, mask) in &self.memory.called {
            let first = mask.map_or(0, |mask| self.condition(mask).first(true, self.n));
            if first < self.n {
                stop.called |= 1 << call;
            }
        }
    }

    fn store(&mut self, from: Value, access: Access, mask: Option<Mask>, stop: &mut Stop) {
        self.fill(from);
        let n = self.n;
        let value = match from {
            Value::Lane(lane) => self.memory.lanes[lane as usize].operand(),
            Value::At(place) => Operand::Same(self.numbers[place as usize]),
            Value::Exactly(x) => Operand::Same(MataReal::new(x)),
        };
        let to = &mut *self.around.own[access.matrix as usize].cells;
        let list = &self.memory.lists[access.list as usize];
        let condition = mask.map(|mask| &self.memory.masks[mask as usize]);
        let is_all = condition.is_none_or(|condition| condition.passes == Passes::All);
        if is_all && let Where::Steps { first, step: 1 } = list.cells {
            let to = &mut to[first..first + n];
            match value {
                Operand::Same(x) => to.fill(x),
                Operand::Each(list) => to.copy_from_slice(&list[..n]),
            }
            let missing = |any, x: &MataReal| any | x.is_missing();
            stop.wrote_missing |= fast(
                #[inline(always)]
                || to.iter().fold(false, missing),
            );
            return;
        }
        for k in 0..n {
            if is_all || condition.is_some_and(|condition| condition.holds(k)) {
                let x = value.at(k);
                stop.wrote_missing |= x.is_missing();
                to[list.at(k)] = x;
            }
        }
    }

    /// Read a cell, change its value and write it, pass after pass.
    fn change(
        &mut self,
        (read, written): (Access, Access),
        links: (u16, u16),
        scratch: Lane,
        mask: Option<Mask>,
        stop: &mut Stop,
    ) {
        let n = self.n;
        let links = self.blocks.links_in(links);
        links.iter().for_each(|link| self.fill(link.by));
        let matrix = written.matrix as usize;
        let [from, to] = [read, written].map(|access| access.list as usize);
        if self.passes(mask) == Passes::All
            && let (
                Where::Steps { first, step },
                Where::Steps {
                    first: to,
                    step: by,
                },
            ) = (self.memory.lists[from].cells, self.memory.lists[to].cells)
            && step == by
            && first as isize + step == to as isize
        {
            // Each pass reads what the one before has written, or all use one cell.
            let start = self.around.own[matrix].cells[first];
            self.set_running(scratch, links, start);
            let values = &self.memory.lanes[scratch as usize].list[..n];
            stop.wrote_missing |= values.iter().fold(false, |any, x| any | x.is_missing());
            let cells = &mut *self.around.own[matrix].cells;
            match step {
                0 => cells[first] = values[n - 1],
                1 => cells[to..to + n].copy_from_slice(values),
                _ => {
                    for (k, &x) in values.iter().enumerate() {
                        cells[(to as isize + k as isize * step) as usize] = x;
                    }
                }
            }
            return;
        }

        for list in [from, to] {
            self.memory.lists[list].fill(n);
        }
        let Memory {
            lanes,
            masks,
            lists,
            ..
        } = &mut *self.memory;
        let is_made = match mask.map(|mask| &masks[mask as usize]) {
            Some(condition) if condition.passes == Passes::Some => Some(&condition.list[..n]),
            _ => None,
        };
        let cells = Cellwise {
            cells: &mut *self.around.own[matrix].cells,
            from: &lists[from].list[..n],
            to: &lists[to].list[..n],
            is_made,
        };
        let by = |link: &Link| match link.by {
            Value::At(place) => Operand::Same(self.numbers[place as usize]),
            Value::Exactly(x) => Operand::Same(MataReal::new(x)),
            Value::Lane(lane) => lanes[lane as usize].operand(),
        };
        stop.wrote_missing |= match links {
            [link] => cells.change(link.change, by(link)),
            _ => cells.each(|k, x| {
                links
                    .iter()
                    .fold(x, |x, link| link.change.of(x, by(link).at(k)))
            }),
        };
    }
}

impl Blocks {
    fn links_in(&self, (start, end): (u16, u16)) -> &[Link] {
        &self.links[start as usize..end as usize]
    }
}
