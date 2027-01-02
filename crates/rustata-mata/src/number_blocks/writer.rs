//! Writes the steps of a pass as steps for a block of passes.

use std::collections::{BTreeMap, BTreeSet};

use super::pass::Pass;
use super::{
    Access, Arithmetic, Attempt, Blocks, Change, End, Held, Lane, Link, Mask, Meeting, Op,
    Subscript, Trouble, Value,
};
use crate::ast::BinaryOp;
use crate::number_loops::{Compare, Do, Holds, Place};

/// Where a part of the passes is.
#[derive(Debug, Clone, Default)]
struct Flow {
    mask: Option<Mask>,
    /// The places that these passes have set.
    set: BTreeSet<Place>,
}

#[derive(Debug, Clone, Copy)]
struct Known {
    held: Held,
    /// The passes that have set it.
    mask: Option<Mask>,
}

/// Writes the steps for a block of passes.
pub(super) struct Writer<'a> {
    pass: &'a Pass<'a>,
    sizes: &'a [(u16, bool, u16)],
    blocks: Blocks,
    flow: Flow,
    known: BTreeMap<Place, Known>,
    /// The running values so far, and the finished ones.
    links: BTreeMap<Place, Vec<Link>>,
    finished: BTreeMap<Place, Lane>,
    /// The [`Op::Skip`] of the steps that are being written.
    skip: Option<usize>,
    /// Steps that read cells which the loop writes to, and those that write.
    reads: Vec<(usize, Access, Option<Mask>)>,
    writes: Vec<(usize, Access, Option<Mask>)>,
    /// What steps gave, for all passes or those of a mask: the same step gives it again.
    done: Vec<(Option<Mask>, Op, Held)>,
    /// The cells of [`Pass::sums`], and the changes so far.
    sums: BTreeMap<usize, (Access, Vec<Link>)>,
}

impl<'a> Writer<'a> {
    pub(super) fn write(pass: &'a Pass<'a>, sizes: &'a [(u16, bool, u16)]) -> Attempt<Blocks> {
        let mut writer = Self {
            pass,
            sizes,
            blocks: Blocks::default(),
            flow: Flow::default(),
            known: BTreeMap::new(),
            links: BTreeMap::new(),
            finished: BTreeMap::new(),
            skip: None,
            reads: Vec::new(),
            writes: Vec::new(),
            done: Vec::new(),
            sums: BTreeMap::new(),
        };
        writer.blocks.lanes = 2 * pass.counters.len() as Lane;
        for (&place, counter) in &pass.counters {
            writer.blocks.ops.push(Op::Count {
                before: counter.before,
                after: counter.after,
                place,
                by: counter.by,
                is_minus: counter.is_minus,
            });
        }
        let mut waiting: BTreeMap<usize, Vec<Flow>> = BTreeMap::new();
        let mut is_here = true;
        for at in pass.first..=pass.last {
            if let Some(mut flows) = waiting.remove(&at) {
                if is_here {
                    flows.push(std::mem::take(&mut writer.flow));
                }
                writer.join(flows, waiting.is_empty())?;
                is_here = true;
            }
            if !is_here {
                continue;
            }
            is_here = writer.step(at, &mut waiting)?;
        }
        writer.finish()
    }

    fn op(&mut self, op: Op) {
        self.blocks.ops.push(op);
    }

    fn new_lane(&mut self) -> Lane {
        self.blocks.lanes += 1;
        self.blocks.lanes - 1
    }

    fn new_mask(&mut self) -> Mask {
        self.blocks.masks += 1;
        self.blocks.masks - 1
    }

    /// Passes from several places go on together.
    fn join(&mut self, flows: Vec<Flow>, are_all: bool) -> Attempt<()> {
        self.end_skip();
        let mut flows = flows.into_iter();
        let mut joined = flows.next().ok_or(Trouble::Unknown)?;
        for flow in flows {
            joined.set = &joined.set & &flow.set;
            joined.mask = match (joined.mask, flow.mask) {
                (Some(a), Some(b)) if !are_all => Some(self.either(a, b)),
                _ => None,
            };
        }
        if are_all {
            joined.mask = None;
        }
        self.flow = joined;
        self.start_skip();
        Ok(())
    }

    /// The steps from here on are only for the passes of the mask.
    fn start_skip(&mut self) {
        if let Some(mask) = self.flow.mask {
            self.skip = Some(self.blocks.ops.len());
            self.op(Op::Skip { mask, to: 0 });
        }
    }

    fn end_skip(&mut self) {
        if let Some(skip) = self.skip.take() {
            let end = self.blocks.ops.len() as u16;
            if let Op::Skip { to, .. } = &mut self.blocks.ops[skip] {
                *to = end;
            }
        }
    }

    /// A step that counts although the passes before it may be none.
    fn always(&mut self, op: Op) {
        let is_skipping = self.skip.is_some();
        self.end_skip();
        self.op(op);
        if is_skipping {
            self.start_skip();
        }
    }

    fn either(&mut self, a: Mask, b: Mask) -> Mask {
        let dst = self.new_mask();
        self.always(Op::Either { dst, a, b });
        dst
    }

    fn both(&mut self, a: Option<Mask>, b: Mask) -> Mask {
        let Some(a) = a else {
            return b;
        };
        let dst = self.new_mask();
        self.always(Op::Both { dst, a, b });
        dst
    }

    fn read(&self, place: Place) -> Attempt<Held> {
        if let Some(&lane) = self.finished.get(&place) {
            return Ok(Held::Number(Value::Lane(lane)));
        }
        let is_set = self.flow.set.contains(&place);
        if let Some(counter) = self.pass.counters.get(&place) {
            let lane = if is_set {
                counter.after
            } else {
                counter.before
            };
            return Ok(Held::Number(Value::Lane(lane)));
        }
        if is_set {
            return self
                .known
                .get(&place)
                .map(|known| known.held)
                .ok_or(Trouble::Unknown);
        }
        if self.pass.written.contains_key(&place) {
            return Err(Trouble::Carried(place));
        }
        Ok(Held::Number(Value::At(place)))
    }

    /// What the same step has given before for the passes that are here. A step is the same if it
    /// is with 0 for its result.
    fn done_before(&self, key: Op) -> Option<Held> {
        let here = self.flow.mask;
        let is_same = |done: &&(Option<Mask>, Op, Held)| {
            done.1 == key && (done.0.is_none() || done.0 == here)
        };
        self.done.iter().find(is_same).map(|&(.., held)| held)
    }

    fn lane_of(&mut self, op: impl Fn(Lane) -> Op) -> Value {
        if let Some(Held::Number(value)) = self.done_before(op(0)) {
            return value;
        }
        let dst = self.new_lane();
        self.op(op(dst));
        let value = Value::Lane(dst);
        self.done.push((self.flow.mask, op(0), Held::Number(value)));
        value
    }

    fn mask_of(&mut self, op: impl Fn(Mask) -> Op) -> Mask {
        if let Some(Held::Condition(mask)) = self.done_before(op(0)) {
            return mask;
        }
        let dst = self.new_mask();
        self.op(op(dst));
        self.done
            .push((self.flow.mask, op(0), Held::Condition(dst)));
        dst
    }

    fn as_number(&mut self, held: Held) -> Value {
        match held {
            Held::Number(value) => value,
            Held::Condition(from) => self.lane_of(|dst| Op::Number { dst, from }),
        }
    }

    fn number(&mut self, place: Place) -> Attempt<Value> {
        let held = self.read(place)?;
        Ok(self.as_number(held))
    }

    fn condition(&mut self, place: Place) -> Attempt<Mask> {
        match self.read(place)? {
            Held::Condition(mask) => Ok(mask),
            Held::Number(from) => Ok(self.mask_of(|dst| Op::Truth { dst, from })),
        }
    }

    fn compare(&mut self, how: Compare, a: Place, b: Place) -> Attempt<Mask> {
        let (a, b) = (self.number(a)?, self.number(b)?);
        Ok(self.mask_of(|dst| Op::Compare { how, dst, a, b }))
    }

    /// The passes that are here set `place`.
    fn set(&mut self, at: usize, place: Place, held: Held) {
        let is_variable = matches!(self.pass.numbers[place as usize], Holds::Local(_));
        let (mut held, mut mask) = (held, self.flow.mask);
        if let (Some(old), Some(here)) = (self.known.get(&place).copied(), mask) {
            if is_variable || self.pass.is_read_after(at, place) {
                let new = self.as_number(held);
                // Its number must be there for the passes that are elsewhere.
                let is_skipping = self.skip.is_some();
                self.end_skip();
                self.flow.mask = None;
                let old = self.as_number(old.held);
                self.flow.mask = Some(here);
                let dst = self.new_lane();
                self.op(Op::Choose {
                    dst,
                    mask: here,
                    new,
                    old,
                });
                if is_skipping {
                    self.start_skip();
                }
                held = Held::Number(Value::Lane(dst));
            }
            if is_variable {
                mask = old.mask.map(|old| self.either(old, here));
            }
        }
        self.known.insert(place, Known { held, mask });
        self.flow.set.insert(place);
    }

    fn access(&mut self, matrix: u16, is_own: bool, at: Subscript) -> Access {
        self.blocks.lists += 1;
        Access {
            matrix,
            is_own,
            at,
            list: self.blocks.lists - 1,
        }
    }

    fn cell(&mut self, matrix: u16, is_own: bool, row: Place, col: Place) -> Attempt<Access> {
        let at = Subscript::Cell(self.number(row)?, self.number(col)?);
        Ok(self.access(matrix, is_own, at))
    }

    fn item(&mut self, matrix: u16, is_own: bool, at: Place) -> Attempt<Access> {
        let at = Subscript::Item(self.number(at)?);
        Ok(self.access(matrix, is_own, at))
    }

    fn load(&mut self, at: usize, access: Access) -> Held {
        let mask = self.flow.mask;
        // The list of its cells and the mask do not make another step of it.
        let key = Op::Load {
            dst: 0,
            access: Access { list: 0, ..access },
            mask: None,
        };
        if !access.is_own
            && let Some(held) = self.done_before(key)
        {
            return held;
        }
        let dst = self.new_lane();
        self.op(Op::Load { dst, access, mask });
        let held = Held::Number(Value::Lane(dst));
        if access.is_own {
            // The loop may write to the cell before it is read again.
            self.reads.push((at, access, mask));
        } else {
            self.done.push((mask, key, held));
        }
        held
    }

    /// The value that a step gives to its place.
    fn value(&mut self, at: usize) -> Attempt<Held> {
        let mask = self.flow.mask;
        let step = self.pass.code[at];
        if let Some((how, a, b)) = step.arithmetic() {
            let (a, b) = (self.number(a)?, self.number(b)?);
            let value = self.lane_of(|dst| Op::Arithmetic { how, dst, a, b });
            return Ok(Held::Number(value));
        }
        Ok(match step {
            Do::Copy { from, .. } => self.read(from)?,
            Do::AddOne { place } | Do::SubtractOne { place } => {
                let a = self.number(place)?;
                let one = if matches!(step, Do::AddOne { .. }) {
                    1.0
                } else {
                    -1.0
                };
                let dst = self.new_lane();
                self.op(Op::Arithmetic {
                    how: Arithmetic::Add,
                    dst,
                    a,
                    b: Value::Exactly(one),
                });
                Held::Number(Value::Lane(dst))
            }
            Do::Other { op, a, b, .. } => {
                let (a, b) = (self.condition(a)?, self.condition(b)?);
                let dst = self.new_mask();
                self.op(match op {
                    BinaryOp::And | BinaryOp::ColonAnd => Op::Both { dst, a, b },
                    BinaryOp::Or | BinaryOp::ColonOr => Op::Either { dst, a, b },
                    _ => return Err(Trouble::Unknown),
                });
                Held::Condition(dst)
            }
            Do::Compare { how, a, b, .. } => Held::Condition(self.compare(how, a, b)?),
            Do::Negate { from, .. } => {
                let from = self.number(from)?;
                let dst = self.new_lane();
                self.op(Op::Negate { dst, from });
                Held::Number(Value::Lane(dst))
            }
            Do::Not { from, .. } => {
                let from = self.condition(from)?;
                let dst = self.new_mask();
                self.op(Op::Not { dst, from });
                Held::Condition(dst)
            }
            Do::Cell {
                matrix, row, col, ..
            } => {
                let access = self.cell(matrix, false, row, col)?;
                self.load(at, access)
            }
            Do::Item {
                matrix, at: item, ..
            } => {
                let access = self.item(matrix, false, item)?;
                self.load(at, access)
            }
            Do::OwnCell {
                matrix, row, col, ..
            } => {
                let access = self.cell(matrix, true, row, col)?;
                self.load(at, access)
            }
            Do::OwnItem {
                matrix, at: item, ..
            } => {
                let access = self.item(matrix, true, item)?;
                self.load(at, access)
            }
            Do::Size { which, .. } => {
                let (call, is_own, matrix) = self.sizes[which as usize];
                let dst = self.new_lane();
                self.op(Op::Size {
                    dst,
                    call,
                    matrix,
                    is_own,
                    mask,
                });
                Held::Number(Value::Lane(dst))
            }
            Do::CallOne { call, x, .. } => {
                let x = self.number(x)?;
                self.call(call, x, None)
            }
            Do::CallTwo { call, x, y, .. } => {
                let (x, y) = (self.number(x)?, self.number(y)?);
                self.call(call, x, Some(y))
            }
            _ => return Err(Trouble::Unknown),
        })
    }

    fn call(&mut self, call: u16, x: Value, y: Option<Value>) -> Held {
        let (dst, mask) = (self.new_lane(), self.flow.mask);
        self.op(Op::Call {
            dst,
            call,
            x,
            y,
            mask,
        });
        Held::Number(Value::Lane(dst))
    }

    /// How a step changes the running value at `tip`.
    fn link(&mut self, at: usize, tip: Place) -> Attempt<Option<Link>> {
        let mask = self.flow.mask;
        let step = self.pass.code[at];
        let (change, by) = match (step, step.arithmetic()) {
            (_, Some((how, a, b))) if a == tip => (Change::First(how), self.number(b)?),
            (_, Some((how, a, b))) if b == tip => (Change::Second(how), self.number(a)?),
            (Do::AddOne { .. }, _) => (Change::First(Arithmetic::Add), Value::Exactly(1.0)),
            (Do::SubtractOne { .. }, _) => (Change::First(Arithmetic::Add), Value::Exactly(-1.0)),
            (Do::Copy { from, .. }, _) if from == tip => return Ok(None),
            _ => return Err(Trouble::Unknown),
        };
        Ok(Some(Link { change, by, mask }))
    }

    /// Write one step. False if no pass goes on with the next one.
    fn step(&mut self, at: usize, waiting: &mut BTreeMap<usize, Vec<Flow>>) -> Attempt<bool> {
        let pass = self.pass;
        if pass.stops.contains(&at) {
            self.leave(self.flow.mask)?;
            return Ok(false);
        }
        if self.running_step(at)? || self.sum_step(at)? {
            return Ok(true);
        }
        match pass.code[at] {
            Do::Unless { condition, to } => {
                let holds = self.condition(condition)?;
                self.split(holds, to, waiting)?;
            }
            Do::UnlessCompare { to, .. } if pass.records.contains_key(&at) => {
                let (record, mask) = (pass.records[&at], self.flow.mask);
                let (x, dst) = (self.number(record.other)?, self.new_mask());
                self.op(Op::Record {
                    dst,
                    record,
                    x,
                    mask,
                });
                self.split(dst, to, waiting)?;
            }
            Do::UnlessCompare { how, a, b, to } => {
                if !pass.is_inside(to) && self.flow.mask.is_none() {
                    let (a, b) = (self.number(a)?, self.number(b)?);
                    self.op(Op::Stay { how, a, b });
                    return Ok(true);
                }
                let holds = self.compare(how, a, b)?;
                self.split(holds, to, waiting)?;
            }
            Do::Jump { to } if pass.is_inside(to) => {
                self.end_skip();
                let flow = std::mem::take(&mut self.flow);
                waiting.entry(to as usize).or_default().push(flow);
                return Ok(false);
            }
            Do::Jump { .. } | Do::Leave { .. } => {
                self.leave(self.flow.mask)?;
                return Ok(false);
            }
            Do::Back { .. } => {}
            Do::Count { .. } => self.blocks.inner.push(self.flow.mask),
            Do::SetCell {
                from,
                matrix,
                row,
                col,
                ..
            } => {
                let from = self.number(from)?;
                let access = self.cell(matrix, true, row, col)?;
                self.store(at, from, access);
            }
            Do::SetItem {
                from,
                matrix,
                at: item,
                ..
            } => {
                let from = self.number(from)?;
                let access = self.item(matrix, true, item)?;
                self.store(at, from, access);
            }
            step => {
                let place = step.changes().ok_or(Trouble::Unknown)?;
                if pass.counters.contains_key(&place) {
                    self.flow.set.insert(place);
                    return Ok(true);
                }
                let held = self.value(at)?;
                self.set(at, place, held);
            }
        }
        Ok(true)
    }

    fn store(&mut self, at: usize, from: Value, access: Access) {
        self.writes.push((at, access, self.flow.mask));
        self.op(Op::Store {
            from,
            access,
            mask: self.flow.mask,
            is_only: true,
        });
    }

    /// The block ends before the first pass of the mask.
    fn leave(&mut self, mask: Option<Mask>) -> Attempt<()> {
        let mask = mask.ok_or(Trouble::Unknown)?;
        self.end_skip();
        self.op(Op::Leave { mask });
        self.blocks.can_stop = true;
        Ok(())
    }

    /// The passes for which `holds` is false go on with step `to`.
    fn split(
        &mut self,
        holds: Mask,
        to: u32,
        waiting: &mut BTreeMap<usize, Vec<Flow>>,
    ) -> Attempt<()> {
        let fails = self.new_mask();
        let here = self.flow.mask;
        self.end_skip();
        self.op(Op::Not {
            dst: fails,
            from: holds,
        });
        let fails = self.both(here, fails);
        if !self.pass.is_inside(to) {
            // All passes that count go on here.
            self.leave(Some(fails))?;
            self.start_skip();
            return Ok(());
        }
        let mut flow = self.flow.clone();
        flow.mask = Some(fails);
        waiting.entry(to as usize).or_default().push(flow);
        self.flow.mask = Some(self.both(here, holds));
        self.start_skip();
        Ok(())
    }

    /// A step of a running value. False if it is none.
    fn running_step(&mut self, at: usize) -> Attempt<bool> {
        let found = (self.pass.running.iter()).find(|(_, steps)| steps.contains(&at));
        let Some((&place, steps)) = found else {
            return Ok(false);
        };
        let number = steps.partition_point(|&step| step < at);
        // The value is where the last step left it. A step that does not read it starts it anew.
        let tip = match number.checked_sub(1).map(|n| self.pass.code[steps[n]]) {
            Some(before) => before.changes().ok_or(Trouble::Unknown)?,
            None => place,
        };
        let link = if self.pass.code[at].reads().any(|read| read == tip) {
            self.link(at, tip)?
        } else {
            let held = self.value(at)?;
            Some(Link {
                change: Change::Becomes,
                by: self.as_number(held),
                mask: self.flow.mask,
            })
        };
        self.links.entry(place).or_default().extend(link);
        if number + 1 == steps.len() {
            let links = self.links.remove(&place).unwrap_or_default();
            let links = self.add_links(links);
            let dst = self.new_lane();
            self.always(Op::Running { dst, place, links });
            self.finished.insert(place, dst);
        }
        Ok(true)
    }

    fn add_links(&mut self, links: Vec<Link>) -> (u16, u16) {
        let start = self.blocks.links.len() as u16;
        self.blocks.links.extend(links);
        (start, self.blocks.links.len() as u16)
    }

    /// A step of `m[i] = m[i - 1] * e`. False if it is none.
    fn sum_step(&mut self, at: usize) -> Attempt<bool> {
        let pass = self.pass;
        for sum in &pass.sums {
            if at == sum.reads || at == sum.writes {
                let access = match pass.code[at] {
                    Do::OwnCell {
                        matrix, row, col, ..
                    }
                    | Do::SetCell {
                        matrix, row, col, ..
                    } => self.cell(matrix, true, row, col)?,
                    Do::OwnItem {
                        matrix, at: item, ..
                    }
                    | Do::SetItem {
                        matrix, at: item, ..
                    } => self.item(matrix, true, item)?,
                    _ => return Err(Trouble::Unknown),
                };
                if at == sum.reads {
                    self.sums.insert(at, (access, Vec::new()));
                    return Ok(true);
                }
                let (read, mut links) = self.sums.remove(&sum.reads).ok_or(Trouble::Unknown)?;
                for link in &mut links {
                    // The step as a whole has the mask.
                    link.mask = None;
                }
                let links = self.add_links(links);
                let scratch = self.new_lane();
                self.op(Op::Change {
                    read,
                    written: access,
                    links,
                    scratch,
                    mask: self.flow.mask,
                });
                return Ok(true);
            }
            if let Ok(number) = sum.links.binary_search(&at) {
                let before = number.checked_sub(1).map_or(sum.reads, |n| sum.links[n]);
                let tip = pass.code[before].changes().ok_or(Trouble::Unknown)?;
                let link = self.link(at, tip)?;
                if let Some((_, links)) = self.sums.get_mut(&sum.reads) {
                    links.extend(link);
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn finish(mut self) -> Attempt<Blocks> {
        self.end_skip();
        let pass = self.pass;
        for &(at, read, reads) in &self.reads {
            for &(written_at, written, writes) in &self.writes {
                if read.matrix == written.matrix {
                    self.blocks.meetings.push(Meeting {
                        read: read.list,
                        written: written.list,
                        is_after: at > written_at,
                        reads,
                        writes,
                    });
                }
            }
        }
        for op in &mut self.blocks.ops {
            if let Op::Store {
                access, is_only, ..
            } = op
            {
                let same = self.writes.iter().filter(|w| w.1.matrix == access.matrix);
                *is_only = same.count() == 1;
            }
        }
        for &place in pass.written.keys() {
            if !matches!(pass.numbers[place as usize], Holds::Local(_)) {
                continue;
            }
            let lane = |lane| Known {
                held: Held::Number(Value::Lane(lane)),
                mask: None,
            };
            let known = match (self.finished.get(&place), pass.counters.get(&place)) {
                (Some(&finished), _) => lane(finished),
                (_, Some(counter)) => lane(counter.after),
                _ => *self.known.get(&place).ok_or(Trouble::Unknown)?,
            };
            self.blocks.ends.push(End {
                place,
                held: known.held,
                mask: known.mask,
            });
        }
        let limit = u16::MAX as usize;
        if self.blocks.ops.len() >= limit || self.blocks.links.len() >= limit {
            return Err(Trouble::Unknown);
        }
        Ok(self.blocks)
    }
}
