//! What the reader of the loops takes for granted. Debug and test builds check it while they read a
//! loop, so a fault shows as soon as such a loop is translated, and not only where a number is wrong.

use std::collections::BTreeMap;

use super::{Do, Exit, Holds, Place, Reader, Use};
use crate::bytecode::{BcOp, BytecodeFunc, op_use_def};
use crate::number_order::checks::{Needs, check_steps};

impl Reader<'_> {
    /// What somebody reads later, and where it is.
    fn in_use(&self) -> Vec<(Use, Place)> {
        let mut state = self.state.clone();
        state.values().map(|(of, place)| (of, *place)).collect()
    }

    /// The size of a matrix is the same each time, so its place can get it again.
    fn is_size(&self, step: &Do) -> bool {
        matches!(step, Do::Size { dst, .. } if self.size_places.contains(dst))
    }

    /// A step may give a place another number only if nobody reads the one before later, and if no
    /// step is known that has read it or put its result there.
    pub(super) fn check_change(&self, step: &Do) {
        let Some(place) = step.changes() else {
            return;
        };
        if self.is_size(step) {
            return;
        }
        let is_used = self.in_use().iter().any(|&(_, used)| used == place);
        let is_known = (self.known.iter())
            .any(|&(step, result)| result == place || step.reads().any(|read| read == place));
        assert!(
            !is_used && !is_known,
            "{step:?} changes a number that is in use: {:?} {:?}",
            self.state,
            self.known,
        );
    }

    /// After the instruction `pc`, wherever it leads:
    ///
    /// - The steps that belong to only one of the ways to the last meeting are still there, unless
    ///   all of the statement part was given up.
    /// - Nothing stands at the place of a meeting that is still to come.
    /// - What somebody still reads was made by a step that nobody has taken back.
    /// - The instruction has not changed what a function gets that still waits for an argument.
    pub(super) fn check_state(&self, pc: usize) {
        let op = &self.func.ops[pc];
        let kept = match self.code.last() {
            Some(Do::Leave { .. }) => self.since_target.min(self.before.steps),
            _ => self.since_target,
        };
        assert!(
            self.code.get(..kept) == self.facts.ways.get(..kept),
            "{op:?} took back a step of one way",
        );
        if !self.is_reached {
            return;
        }
        assert!(
            !self.facts.changes_argument[pc],
            "{op:?} changes a variable that an open call gets by reference",
        );
        let in_use = self.in_use();
        for &(of, place) in &in_use {
            let home = self.homes.iter().find(|&(_, &home)| home == place);
            assert!(
                home.is_none_or(|((meeting, _), _)| *meeting <= pc),
                "after {op:?}: {of:?} stands at the place of {home:?}",
            );
        }
        let places = in_use.iter().map(|&(_, place)| place);
        for place in places.chain(self.known.iter().map(|&(_, place)| place)) {
            assert!(
                self.numbers[place as usize] != Holds::Temporary
                    || self.is_home(place)
                    || (self.code.iter().rev()).any(|step| step.changes() == Some(place)),
                "after {op:?}: nothing writes place {place} any more",
            );
        }
    }

    /// Whether ways that meet bring a value there.
    fn is_home(&self, place: Place) -> bool {
        self.homes.values().any(|&home| home == place)
    }

    /// At an exit, the bytecode carries out the statement part that is being read from its start. So
    /// no step of it until here has changed a variable or a cell, or a register that the bytecode
    /// still reads.
    pub(super) fn check_exit(&self) {
        let made = self.code.get(self.before.steps..).unwrap_or_default();
        let registers: Vec<Option<Place>> = (self.facts.needed(self.before.pc))
            .map(|reg| self.before.held.get(&reg).copied())
            .collect();
        for step in made.iter().filter(|step| !self.is_size(step)) {
            let is_visible = match step.changes() {
                Some(place) => {
                    matches!(self.numbers[place as usize], Holds::Local(_))
                        || registers.contains(&Some(place))
                }
                None => matches!(step, Do::SetCell { .. } | Do::SetItem { .. }),
            };
            assert!(!is_visible, "{step:?} would be made twice after an exit");
        }
    }

    /// The step number `at`, which has just been taken back, was for nobody else.
    pub(super) fn check_taken(&self, step: &Do, at: usize) {
        let place = step.changes();
        let is_used =
            (self.code[at..].iter()).any(|step| step.reads().any(|read| Some(read) == place));
        let is_known = (self.known.iter()).any(|&(known, result)| {
            Some(result) == place || known.reads().any(|read| Some(read) == place)
        });
        assert!(
            at >= self.since_target
                && place.is_some_and(|place| !self.is_home(place)
                    && self.numbers[place as usize] == Holds::Temporary)
                && self.in_use().iter().all(|&(_, used)| Some(used) != place)
                && !is_used
                && !is_known,
            "{step:?} was taken back, but it is still needed",
        );
    }

    /// The registers that the bytecode reads after each exit.
    pub(super) fn needs(&self) -> Needs {
        let place = |exit: &Exit, reg: u16| {
            let found = exit.temporaries.iter().find(|&&(of, _)| of == reg);
            found.map(|&(_, place)| place)
        };
        (self.exits.iter())
            .map(|exit| {
                (self.facts.needed(exit.pc))
                    .map(|reg| (reg, place(exit, reg)))
                    .collect()
            })
            .collect()
    }

    /// The jumps of the steps lead to steps now.
    ///
    /// - Each place gets its number from one step, unless it is a home, a variable, or a size. No step
    ///   changes a constant.
    /// - See [`check_steps`].
    pub(super) fn check_code(&self) {
        let mut writes = vec![0_usize; self.numbers.len()];
        for place in self.code.iter().filter_map(Do::changes) {
            writes[place as usize] += 1;
        }
        for (at, &count) in writes.iter().enumerate() {
            let place = at as Place;
            let most = match self.numbers[at] {
                Holds::Temporary if self.size_places.contains(&place) => usize::MAX,
                Holds::Temporary if self.is_home(place) => usize::MAX,
                Holds::Temporary => 1,
                Holds::Local(_) => usize::MAX,
                Holds::Constant(_) | Holds::One | Holds::Column => 0,
            };
            assert!(count <= most, "{count} steps write place {place}");
        }
        check_steps(&self.code, &[], &self.numbers, &self.needs());
    }
}

/// What the checks know besides the reader.
#[derive(Debug, Default)]
pub(super) struct Facts {
    /// The steps before the last instruction at which ways met.
    pub(super) ways: Vec<Do>,
    /// For each instruction, so many `words` with a bit for each register that it or a later one
    /// reads before another value is there.
    needed: Vec<u64>,
    words: usize,
    num_locals: u16,
    /// For each instruction, whether it changes a variable or a member that an earlier argument of a
    /// call has handed over by reference. The bytecode reads it only when the function runs.
    changes_argument: Vec<bool>,
}

/// A variable, and the names of the members that lead from there to the one that is meant. `None`
/// for anything else.
type Variable<'a> = Option<(u16, Vec<&'a str>)>;

/// What the bytecode holds at an instruction: the arguments of all open calls, and the values and
/// places that it has named.
#[derive(Debug, Clone, Default)]
struct Open<'a> {
    calls: Vec<Vec<Variable<'a>>>,
    values: Vec<Variable<'a>>,
    places: Vec<Variable<'a>>,
}

/// Every instruction that takes something finds it there.
const TAKEN: &str = "something that is not open";

impl<'a> Open<'a> {
    /// The instruction `op` runs. Returns the variable that it changes.
    fn run(&mut self, op: &BcOp, names: &[&'a str]) -> Variable<'a> {
        let step = |on: &mut Vec<Variable<'a>>, field_idx: u16| {
            if let Some((_, path)) = on.last_mut().expect(TAKEN) {
                path.push(names[field_idx as usize]);
            }
        };
        match *op {
            BcOp::CallMethodBegin { .. } => {
                self.values.pop().expect(TAKEN);
                self.calls.push(Vec::new());
            }
            BcOp::CallDirectBegin { .. } | BcOp::CallIndirectBegin { .. } => {
                self.calls.push(Vec::new());
            }
            BcOp::CallPushLocal { local } => {
                let call = self.calls.last_mut().expect(TAKEN);
                call.push(Some((local, Vec::new())));
            }
            BcOp::CallPushEol => {
                let value = self.values.pop().expect(TAKEN);
                self.calls.last_mut().expect(TAKEN).push(value);
            }
            BcOp::CallExec { .. } => drop(self.calls.pop().expect(TAKEN)),
            BcOp::EolPushLocal { local, .. } => self.values.push(Some((local, Vec::new()))),
            BcOp::EolPushReg { .. } | BcOp::EolPushDeref { .. } => self.values.push(None),
            BcOp::EolStepField { field_idx, .. } => step(&mut self.values, field_idx),
            BcOp::EolStepIndex => *self.values.last_mut().expect(TAKEN) = None,
            BcOp::EolReadSubmatrix { .. }
            | BcOp::EolReadIndex { .. }
            | BcOp::EolToReg { .. }
            | BcOp::AddrOfExprOrLoc { .. } => {
                self.values.pop().expect(TAKEN);
            }
            BcOp::PlacePushLocal { local, .. } => self.places.push(Some((local, Vec::new()))),
            BcOp::PlacePushDeref { .. } | BcOp::PlacePushArrow { .. } => self.places.push(None),
            BcOp::PlaceStepField { field_idx, .. } => step(&mut self.places, field_idx),
            BcOp::PlaceStepIndex | BcOp::PlaceStepSubmatrix { .. } => {
                *self.places.last_mut().expect(TAKEN) = None;
            }
            BcOp::PlaceWritePop {
                keep_place: true, ..
            } => return self.places.last().expect(TAKEN).clone(),
            BcOp::PlaceWritePop { .. } | BcOp::PlaceIncDecPop { .. } => {
                return self.places.pop().expect(TAKEN);
            }
            BcOp::StoreLocal { local, .. }
            | BcOp::AssignLocalCompound { local, .. }
            | BcOp::IncDecLocal { local, .. } => return Some((local, Vec::new())),
            BcOp::SetFieldLocal {
                local, field_idx, ..
            } => return Some((local, vec![names[field_idx as usize]])),
            _ => {}
        }
        None
    }

    /// Another way leads here, too: `f(c ? a : b, …)` can have got `a` or `b`.
    fn meet(&mut self, other: Self) {
        for (arguments, others) in self.calls.iter_mut().zip(other.calls) {
            arguments.extend(others);
        }
    }
}

/// See [`Facts::changes_argument`]. Nothing is open where an instruction leads back or out.
fn changes_argument(func: &BytecodeFunc) -> Vec<bool> {
    let names: Vec<&str> = func.field_names.iter().map(|name| &**name).collect();
    let mut here = Some(Open::default());
    let mut ways: BTreeMap<usize, Vec<Open<'_>>> = BTreeMap::new();
    let mut changes = Vec::new();
    for (pc, op) in func.ops.iter().enumerate() {
        for other in ways.remove(&pc).unwrap_or_default() {
            match &mut here {
                Some(here) => here.meet(other),
                None => here = Some(other),
            }
        }
        // Nothing leads to some instructions.
        let mut open = here.take().unwrap_or_default();
        let changed = open.run(op, &names);
        let mut arguments = open.calls.iter().flatten();
        changes.push(changed.is_some() && arguments.any(|argument| *argument == changed));
        if let BcOp::Jump { target }
        | BcOp::JumpIfFalse { target, .. }
        | BcOp::JumpIfNotOptBuiltin { target, .. } = *op
        {
            ways.entry(target as usize).or_default().push(open.clone());
        }
        if matches!(op, BcOp::JumpBack { .. } | BcOp::Return { .. }) {
            let Open {
                calls,
                values,
                places,
            } = &open;
            let is_empty = calls.is_empty() && values.is_empty() && places.is_empty();
            assert!(is_empty, "open at the end of a way: {open:?}");
        }
        let is_end = matches!(
            op,
            BcOp::Jump { .. } | BcOp::JumpBack { .. } | BcOp::Return { .. }
        );
        here = (!is_end).then_some(open);
    }
    changes
}

impl Facts {
    pub(super) fn of(func: &BytecodeFunc) -> Self {
        let words = (func.num_regs as usize).div_ceil(64);
        // Nothing is needed after the last instruction.
        let mut needed = vec![0; words * (func.ops.len() + 1)];
        let mut here = vec![0; words];
        let mut is_done = false;
        while !std::mem::replace(&mut is_done, true) {
            for (pc, op) in func.ops.iter().enumerate().rev() {
                let (next, target) = match *op {
                    BcOp::Jump { target } | BcOp::JumpBack { target } => (None, Some(target)),
                    BcOp::JumpIfFalse { target, .. } | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                        (Some(pc + 1), Some(target))
                    }
                    BcOp::Return { .. } => (None, None),
                    _ => (Some(pc + 1), None),
                };
                here.fill(0);
                for to in next.into_iter().chain(target.map(|to| to as usize)) {
                    let there = needed.iter().skip(to * words);
                    here.iter_mut()
                        .zip(there)
                        .for_each(|(here, there)| *here |= there);
                }
                let (mut uses, mut use_count) = ([0; 5], 0);
                let (mut defs, mut def_count) = ([0; 2], 0);
                op_use_def(op, &mut uses, &mut use_count, &mut defs, &mut def_count);
                for &reg in &defs[..def_count] {
                    here[reg as usize / 64] &= !(1 << (reg % 64));
                }
                for &reg in &uses[..use_count] {
                    here[reg as usize / 64] |= 1 << (reg % 64);
                }
                let before = &mut needed[pc * words..][..words];
                if before != here {
                    before.copy_from_slice(&here);
                    is_done = false;
                }
            }
        }
        Self {
            ways: Vec::new(),
            needed,
            words,
            num_locals: func.num_locals,
            changes_argument: changes_argument(func),
        }
    }

    /// The temporary registers that the bytecode reads if it goes on with the instruction `pc`.
    fn needed(&self, pc: u32) -> impl Iterator<Item = u16> {
        let bits = &self.needed[pc as usize * self.words..][..self.words];
        (self.num_locals..(bits.len() * 64) as u16)
            .filter(|&reg| bits[reg as usize / 64] >> (reg % 64) & 1 != 0)
    }
}
