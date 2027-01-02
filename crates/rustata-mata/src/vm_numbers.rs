//! Moves the variables of a loop into the list of numbers of [`crate::number_loops`], and back.

use crate::bytecode::BytecodeFunc;
use crate::error::MataResult;
use crate::host::MataHost;
use crate::number_loops::{
    Call, Cells, Function, Holds, Member, NumberLoop, Part, Plan, Stop, Surroundings, before,
};
use crate::parallel::ParallelIterCapture;
use crate::shortcuts::MAX_STEPS;
use crate::value::{
    MataReal, MataStruct, MataValue, Matrix, RealMatrix, VarSlotId, ViewHandle, ViewKind,
};

use super::{
    BcExecScratch, BcReg, CachedCallee, MataVm, Node, NodeMut, PathStep, find_attached_member,
    unshared_node,
};

/// Views with more cells are not copied: whoever uses one may not have the memory for a matrix.
const MOST_VIEW_CELLS: usize = 1 << 24;

const MOST_VIEW_COPIES: usize = 64;

/// The cells of a matrix that a loop reads, if it reads any, and the shape.
type ReadCells = (Option<RealMatrix>, (usize, usize));

/// A copy of the cells of a view, or of its only column that is needed.
#[derive(Debug, Clone)]
struct ViewCopy {
    view: ViewHandle,
    /// Counted from 0; `None` for all columns.
    column: Option<usize>,
    /// The revision of the data.
    revision: u64,
    cells: RealMatrix,
}

/// The cells of views (`st_view()`) that loops read, until the data change, a Stata command runs or
/// the run of Mata ends.
#[derive(Debug, Clone, Default)]
pub(super) struct ViewCopies {
    list: Vec<ViewCopy>,
}

impl ViewCopies {
    pub(super) fn clear(&mut self) {
        self.list.clear();
    }

    fn find(&self, view: &ViewHandle, column: Option<usize>) -> Option<&ViewCopy> {
        let of = |column| {
            (self.list.iter()).find(move |copy| copy.column == column && copy.view == *view)
        };
        of(column).or_else(|| column.and_then(|_| of(None)))
    }

    /// How many cells have to be copied for [`Self::cells_of`]. `None` for a view of strings.
    fn missing_cells(&self, view: &ViewHandle, column: Option<usize>) -> Option<usize> {
        if self.find(view, column).is_some() {
            return Some(0);
        }
        let cells = (view.rows()).checked_mul(column.map_or(view.cols(), |_| 1))?;
        (view.kind() == ViewKind::Numeric).then_some(cells)
    }

    /// The cells of `view`, or at least those of its `column`, and which column that is there,
    /// counted from 1. `None` if the bytecode is to read them: it gives the errors of views.
    fn cells_of(
        &mut self,
        host: &dyn MataHost,
        view: &ViewHandle,
        column: Option<usize>,
    ) -> Option<(RealMatrix, usize)> {
        if let Some(copy) = self.find(view, column) {
            let number = match (copy.column, column) {
                (None, Some(column)) => column + 1,
                _ => 1,
            };
            return Some((copy.cells.clone(), number));
        }
        let columns = column.map(|column| [column]);
        let columns = columns.as_ref().map(<[usize; 1]>::as_slice);
        let Ok(MataValue::RealMatrix(cells)) = host.view_read(view, None, columns) else {
            return None;
        };
        #[cfg(test)]
        tests::COPIED.with_borrow_mut(|copied| copied.push(cells.len()));
        let in_use: usize = self.list.iter().map(|copy| copy.cells.len()).sum();
        if in_use + cells.len() > MOST_VIEW_CELLS || self.list.len() == MOST_VIEW_COPIES {
            self.list.clear();
        }
        self.list.push(ViewCopy {
            view: view.clone(),
            column,
            revision: host.dataset_revision(),
            cells: cells.clone(),
        });
        Some((cells, 1))
    }
}

/// Where a member of a [`Plan`] is during a run.
#[derive(Debug, Clone, Copy)]
struct Found {
    /// Its number as a variable of the loop.
    local: u16,
    /// The register of its instance.
    base: u16,
    len: u8,
    /// The places of the members on the way, each in its own instance.
    path: [u32; MAX_STEPS],
}

impl Found {
    fn path(&self) -> &[u32] {
        &self.path[..self.len as usize]
    }
}

/// The members that a loop uses. Most loops use none, and many of those start often and make few
/// passes: without `ANY`, the compiler leaves out all that is only for members.
struct Members<const ANY: bool>(Vec<Found>);

impl<const ANY: bool> Members<ANY> {
    #[inline]
    fn find(&self, local: u16) -> Option<&Found> {
        if !ANY {
            return None;
        }
        self.0.iter().find(|member| member.local == local)
    }
}

/// The variable that a loop finds something in. No reference leads to one in a register.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Root {
    Slot(VarSlotId),
    Register(u16),
}

/// Something that a loop uses: the variable, what leads from there to the instance that the loop
/// names, and the way from that to the member.
struct Spot<'a> {
    root: Root,
    above: &'a [PathStep],
    path: &'a [u32],
    changes: bool,
}

impl Spot<'_> {
    /// Whether one of them changes and both may be the same. Two ways to one instance need not look
    /// alike, so they count as the same.
    fn is_shared_with(&self, other: &Self) -> bool {
        (self.changes || other.changes)
            && self.root == other.root
            && (self.above != other.above || self.path == other.path)
    }
}

impl MataVm {
    /// The next passes of `number_loop`, which is due, as numbers. Where the bytecode goes on, or
    /// `None`: with the next pass. What a worker writes for all of them stays with the bytecode, since
    /// `capture` collects it instruction by instruction.
    ///
    /// Not a part of the loop that runs the bytecode: most passes do not come here.
    #[inline(never)]
    pub(super) fn bc_number_loop(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        number_loop: &NumberLoop,
        capture: Option<&ParallelIterCapture<'_>>,
    ) -> MataResult<Option<usize>> {
        let is_free = |plan: &Plan| {
            capture.is_none_or(|capture| {
                let mut own = plan.own.iter();
                own.all(|&local| capture.disjoint_target(local).is_none())
            })
        };
        let Some(plan) = number_loop.plan(bf).filter(|plan| is_free(plan)) else {
            return Ok(None);
        };
        if plan.members.is_empty() {
            let stop = self.bc_run_plan::<false>(host, fn_id, bf, sc, number_loop, plan)?;
            number_loop.has_made(stop.map_or(0, |stop| stop.passes));
            return Ok(stop.map(|stop| plan.next(&stop)));
        }
        let mut end = None;
        if number_loop.is_turn_of_members() {
            let stop = self.bc_run_plan::<true>(host, fn_id, bf, sc, number_loop, plan)?;
            end = stop.map(|stop| (stop.passes, plan.next(&stop)));
            number_loop.has_tried_members(end);
        }
        // As long as the members cannot be its variables, the loop runs up to where it uses them.
        if end.is_none() {
            if let Some(plan) = number_loop.plan_without_members(bf)
                && is_free(plan)
            {
                let stop = self.bc_run_plan::<false>(host, fn_id, bf, sc, number_loop, plan)?;
                end = stop.map(|stop| (stop.passes, plan.next(&stop)));
            }
            number_loop.has_made_without_members(end);
        }
        Ok(end.map(|(_, next)| next))
    }

    #[inline(never)]
    fn bc_run_plan<const ANY: bool>(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        number_loop: &NumberLoop,
        plan: &Plan,
    ) -> MataResult<Option<Stop>> {
        let members = if ANY {
            self.bc_find_members(fn_id, bf, sc, plan)
        } else {
            Some(Vec::new())
        };
        let Some(members) = members.map(Members::<ANY>) else {
            return Ok(None);
        };
        if !self.bc_are_separate(sc, plan, &members) || !self.bc_can_change(sc, plan, &members) {
            return Ok(None);
        }
        let mut memory = std::mem::take(&mut self.loop_memory);
        let numbers = &mut memory.numbers;
        numbers.clear();
        for holds in &plan.numbers {
            let number = match *holds {
                Holds::Local(local) => match self.bc_number(sc, &members, local) {
                    Some(number) => number,
                    None => break,
                },
                Holds::Constant(k) => bf.const_reals[k as usize],
                Holds::One => MataReal::ONE,
                Holds::Temporary | Holds::Column => MataReal::ZERO,
            };
            numbers.push(number);
        }
        let is_ready = numbers.len() == plan.numbers.len();
        let read = is_ready
            .then(|| self.bc_matrices_to_read(host, sc, number_loop, plan, &members, numbers));
        let own = match &read {
            Some(Some(_)) => self.bc_take_matrices(sc, &members, &plan.own)?,
            _ => None,
        };
        let (Some(Some(read)), Some(mut own)) = (read, own) else {
            self.loop_memory = memory;
            return Ok(None);
        };

        let missing: Vec<_> = own.iter().map(RealMatrix::missing_state).collect();
        let shapes: Vec<_> = own.iter().map(RealMatrix::shape).collect();
        let changeable: MataResult<Vec<_>> = own.iter_mut().map(RealMatrix::try_make_mut).collect();
        // Without memory for a copy of a shared matrix, the assignment fails as it does otherwise.
        let stop = changeable.ok().map(|changeable| {
            let mut around = Surroundings {
                read: (read.iter())
                    .map(|(m, shape)| {
                        let cells = m.as_ref().map(RealMatrix::as_slice);
                        Cells::new(cells.unwrap_or_default(), *shape)
                    })
                    .collect(),
                own: (changeable.into_iter().zip(shapes))
                    .map(|(cells, shape)| Cells::new(cells, shape))
                    .collect(),
                calls: (plan.calls.iter())
                    .map(|call| self.bc_function_of(fn_id, bf, call))
                    .collect(),
            };
            plan.run(&mut memory, &mut around, &|| host.is_interrupted())
        });
        for ((m, before), &local) in own.into_iter().zip(missing).zip(&plan.own) {
            if stop.is_some_and(|stop| !stop.wrote_missing) {
                m.keep_missing_state(before);
            }
            self.bc_give_matrix(sc, &members, local, m)?;
        }
        let Some(stop) = stop else {
            self.loop_memory = memory;
            return Ok(None);
        };

        for &(local, place) in &plan.changed {
            let number = memory.numbers[place as usize];
            if let Some(member) = members.find(local) {
                *self.bc_found_mut(sc, member) = MataValue::RealMatrix(Matrix::scalar(number));
            } else if let BcReg::Slot(id) = sc.regs[local as usize] {
                if !self.slots.try_set_real_scalar_in_place(id, number)? {
                    self.write_local_slot(id, MataValue::RealMatrix(Matrix::scalar(number)))?;
                }
            } else {
                sc.regs[local as usize] = BcReg::Real(number);
            }
        }
        for &(reg, place) in &plan.exits[stop.exit as usize].temporaries {
            let number = BcReg::Real(memory.numbers[place as usize]);
            let old = std::mem::replace(&mut sc.regs[reg as usize], number);
            self.bc_recycle_reg(old);
        }
        self.loop_memory = memory;
        for (i, call) in plan.calls.iter().enumerate() {
            if stop.called & (1 << i) != 0
                && let Some(entry) = self.bc_known_builtin(fn_id, call.callee_idx)
            {
                self.trace_builtin_call(host, entry.id, entry.name);
            }
        }
        Ok(Some(stop))
    }

    /// Where the members are that the loop uses. `None` if the bytecode is to use one of them: a
    /// static one, one that this function may not use, or one that is not there.
    fn bc_find_members(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &BcExecScratch,
        plan: &Plan,
    ) -> Option<Vec<Found>> {
        let mut members = Vec::with_capacity(plan.members.len());
        for (&local, member) in &plan.members {
            members.push(self.bc_find_member(fn_id, bf, sc, local, member)?);
        }
        Some(members)
    }

    fn bc_find_member(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &BcExecScratch,
        local: u16,
        member: &Member,
    ) -> Option<Found> {
        let mut found = Found {
            local,
            base: member.base,
            len: 0,
            path: [0; MAX_STEPS],
        };
        for step in &member.path {
            let instance = self.bc_node_of(sc, &found)?.into_instance()?;
            let cached = (step.caches.iter())
                .find_map(|&cache| self.bc_try_cached_field_pos(fn_id, cache, instance));
            let pos = match cached {
                Some(pos) => pos,
                None => {
                    let instance = instance.clone();
                    let place = (step.field_idx, *step.caches.first()?);
                    self.bc_look_up_member(fn_id, bf, &instance, place)?
                }
            };
            found.path[found.len as usize] = u32::try_from(pos).ok()?;
            found.len += 1;
        }
        Some(found)
    }

    /// The position of a member that the bytecode has not come across yet, found as it does it.
    #[cold]
    fn bc_look_up_member(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        instance: &MataStruct,
        (field_idx, cache): (u16, u16),
    ) -> Option<usize> {
        let field = bf.field_names[field_idx as usize].as_ref();
        let shadow = bf.bare_this_field_shadow(field_idx);
        if !instance.is_class() || shadow.is_some() {
            let found = self.bc_update_field_ic(fn_id, bf, cache, instance, field, shadow);
            return found.ok();
        }
        let pos = instance.layout().field_index(field)?;
        let (class, scope) = (instance.type_name(), instance.class_scope_arc());
        match self.resolve_class_member_access(class, scope, &[], field, false) {
            Ok(None) => {
                self.bc_store_field_ic(fn_id, bf, cache, instance.layout(), pos);
                Some(pos)
            }
            _ => None,
        }
    }

    fn bc_node_of<'a>(&'a self, sc: &'a BcExecScratch, found: &Found) -> Option<Node<'a>> {
        let mut node = match &sc.regs[found.base as usize] {
            BcReg::Value(value) => Node::Value(value),
            BcReg::Slot(id) => self.loc_node_parts(*id, &[]).ok()?,
            BcReg::Real(_) | BcReg::Uninit => return None,
        };
        for &pos in found.path() {
            let instance = node.into_instance()?;
            node = Node::Value(instance.field_values().get(pos as usize)?);
        }
        Some(node)
    }

    #[inline(never)]
    fn bc_found<'a>(&'a self, sc: &'a BcExecScratch, found: &Found) -> Option<&'a MataValue> {
        match self.bc_node_of(sc, found)? {
            Node::Value(value) => Some(value),
            Node::Elem(_) => None,
        }
    }

    /// The member at `found`, to be changed. `None` if somebody else holds its instance or anything
    /// around that: only a copy could change then.
    fn bc_member_mut<'a>(
        &'a mut self,
        sc: &'a mut BcExecScratch,
        found: &Found,
    ) -> Option<&'a mut MataValue> {
        let mut node = match &mut sc.regs[found.base as usize] {
            BcReg::Value(value) => NodeMut::Value(value),
            BcReg::Slot(id) => {
                // Like `attached_member_loc`, which would hold on to all of `self`.
                let bound = (self.active_member_args != 0)
                    .then(|| find_attached_member(&self.frames, &self.suspended_frames, *id))
                    .flatten();
                let (slot, above) = bound.map_or((*id, &[][..]), |loc| (loc.slot, &loc.path));
                unshared_node(self.slots.get_mut(slot).ok()?, above)?
            }
            BcReg::Real(_) | BcReg::Uninit => return None,
        };
        for &pos in found.path() {
            let instance = match node {
                NodeMut::Value(MataValue::Struct(m)) if m.is_scalar() => {
                    m.unshared_mut()?.first_mut()?
                }
                NodeMut::Elem(instance) => instance,
                NodeMut::Value(_) => return None,
            };
            node = NodeMut::Value(instance.unshared_field_mut_by_index(pos as usize)?);
        }
        match node {
            NodeMut::Value(value) => Some(value),
            NodeMut::Elem(_) => None,
        }
    }

    /// Whether the members that the loop changes can change where they are. As long as a copy of an
    /// instance or of its cells is around, the bytecode goes on: the first of its passes that changes
    /// one separates them, and many a loop changes nothing.
    fn bc_can_change<const ANY: bool>(
        &mut self,
        sc: &mut BcExecScratch,
        plan: &Plan,
        members: &Members<ANY>,
    ) -> bool {
        let changed = plan.changed.iter().map(|(local, _)| local);
        let mut changed = changed
            .chain(&plan.own)
            .filter_map(|&local| members.find(local));
        changed.all(|member| match self.bc_member_mut(sc, member) {
            Some(MataValue::RealMatrix(m)) => m.holders() <= 1,
            _ => false,
        })
    }

    /// The scalar in a variable or member.
    fn bc_number<const ANY: bool>(
        &self,
        sc: &BcExecScratch,
        members: &Members<ANY>,
        local: u16,
    ) -> Option<MataReal> {
        match members.find(local) {
            Some(_) => self.bc_real_matrix(sc, members, local)?.as_scalar_copy(),
            None => self.bc_reg_as_real(&sc.regs, local),
        }
    }

    /// Whether nothing that the loop changes has a second name in it, as `x` has in `f(x, x)`.
    fn bc_are_separate<const ANY: bool>(
        &self,
        sc: &BcExecScratch,
        plan: &Plan,
        members: &Members<ANY>,
    ) -> bool {
        let locals = plan.numbers.iter().filter_map(|holds| match *holds {
            Holds::Local(local) => Some(local),
            _ => None,
        });
        let mut spots: Vec<Spot<'_>> = Vec::new();
        let read = plan.read.iter().map(|read| read.local);
        for local in locals.chain(read).chain(plan.own.iter().copied()) {
            let member = members.find(local);
            let base = member.map_or(local, |member| member.base);
            let (root, above) = match sc.regs[base as usize] {
                BcReg::Slot(id) => match self.attached_member_loc(id) {
                    Some(loc) if member.is_some() => (Root::Slot(loc.slot), &loc.path[..]),
                    Some(_) => return false,
                    None => (Root::Slot(id), &[][..]),
                },
                // Nothing else leads to a register.
                _ if member.is_none() => continue,
                _ => (Root::Register(base), &[][..]),
            };
            let spot = Spot {
                root,
                above,
                path: member.map_or(&[], Found::path),
                changes: plan.own.contains(&local)
                    || plan.changed.iter().any(|&(of, _)| of == local),
            };
            if spots.iter().any(|other| spot.is_shared_with(other)) {
                return false;
            }
            spots.push(spot);
        }
        true
    }

    /// What the loop reads of the matrices that it does not change: cells that they share with the
    /// variables, or copies of views, and shapes. The places of columns in `numbers` are set.
    /// `None` if a variable holds something else, or if the bytecode is to read a view: to copy it
    /// has to be worth it.
    fn bc_matrices_to_read<const ANY: bool>(
        &mut self,
        host: &dyn MataHost,
        sc: &BcExecScratch,
        lp: &NumberLoop,
        plan: &Plan,
        members: &Members<ANY>,
        numbers: &mut [MataReal],
    ) -> Option<Vec<ReadCells>> {
        let mut copies = std::mem::take(&mut self.view_copies);
        let now = host.dataset_revision();
        copies.list.retain(|copy| copy.revision == now);
        let read = self.bc_read_with(&mut copies, host, sc, lp, plan, members, numbers);
        self.view_copies = copies;
        read
    }

    #[allow(clippy::too_many_arguments)]
    fn bc_read_with<const ANY: bool>(
        &self,
        copies: &mut ViewCopies,
        host: &dyn MataHost,
        sc: &BcExecScratch,
        lp: &NumberLoop,
        plan: &Plan,
        members: &Members<ANY>,
        numbers: &mut [MataReal],
    ) -> Option<Vec<ReadCells>> {
        // Without such a column, there is nothing to copy.
        let column = |view: &ViewHandle, part: Part, numbers: &[MataReal]| match part {
            Part::Column { col, .. } => {
                before(numbers[col as usize], view.cols() as f64 + 1.0).map(Some)
            }
            Part::Size | Part::All => Some(None),
        };
        let mut missing = 0usize;
        for read in &plan.read {
            if let MataValue::View(view) = self.bc_matrix(sc, members, read.local)?
                && read.part != Part::Size
            {
                let column = column(view, read.part, numbers)?;
                missing = missing.checked_add(copies.missing_cells(view, column)?)?;
            }
        }
        if missing > 0 && (missing > MOST_VIEW_CELLS || !lp.can_copy(missing)) {
            return None;
        }
        let mut found = Vec::with_capacity(plan.read.len());
        for read in &plan.read {
            let value = self.bc_matrix(sc, members, read.local)?;
            let (cells, number) = match (value, read.part) {
                (MataValue::RealMatrix(_) | MataValue::View(_), Part::Size) => {
                    found.push((None, value.shape()));
                    continue;
                }
                (MataValue::RealMatrix(m), Part::All) => (m.clone(), MataReal::ONE),
                (MataValue::RealMatrix(m), Part::Column { col, .. }) => {
                    (m.clone(), numbers[col as usize])
                }
                (MataValue::View(view), part) => {
                    let column = column(view, part, numbers)?;
                    let (cells, number) = copies.cells_of(host, view, column)?;
                    (cells, MataReal::new(number as f64))
                }
                _ => return None,
            };
            if let Part::Column { place, .. } = read.part {
                numbers[place as usize] = number;
            }
            let shape = cells.shape();
            found.push((Some(cells), shape));
        }
        Some(found)
    }

    fn bc_matrix<'a, const ANY: bool>(
        &'a self,
        sc: &'a BcExecScratch,
        members: &Members<ANY>,
        local: u16,
    ) -> Option<&'a MataValue> {
        if let Some(member) = members.find(local) {
            return self.bc_found(sc, member);
        }
        match &sc.regs[local as usize] {
            BcReg::Value(value) => Some(value),
            BcReg::Slot(id) => self.slots.get(*id).ok(),
            BcReg::Real(_) | BcReg::Uninit => None,
        }
    }

    fn bc_real_matrix<'a, const ANY: bool>(
        &'a self,
        sc: &'a BcExecScratch,
        members: &Members<ANY>,
        local: u16,
    ) -> Option<&'a RealMatrix> {
        match self.bc_matrix(sc, members, local)? {
            MataValue::RealMatrix(m) => Some(m),
            _ => None,
        }
    }

    /// The matrices in these variables, which are empty until [`Self::bc_give_matrix`]. `None`, and
    /// nothing is taken, if one of them holds something else.
    fn bc_take_matrices<const ANY: bool>(
        &mut self,
        sc: &mut BcExecScratch,
        members: &Members<ANY>,
        locals: &[u16],
    ) -> MataResult<Option<Vec<RealMatrix>>> {
        let is_matrix = |&local: &u16| self.bc_real_matrix(sc, members, local).is_some();
        if !locals.iter().all(is_matrix) {
            return Ok(None);
        }
        let mut taken = Vec::with_capacity(locals.len());
        for &local in locals {
            let value = self.bc_matrix_mut(sc, members, local)?;
            let MataValue::RealMatrix(m) = std::mem::take(value) else {
                unreachable!("a matrix, as seen above");
            };
            taken.push(m);
        }
        Ok(Some(taken))
    }

    fn bc_give_matrix<const ANY: bool>(
        &mut self,
        sc: &mut BcExecScratch,
        members: &Members<ANY>,
        local: u16,
        m: RealMatrix,
    ) -> MataResult<()> {
        *self.bc_matrix_mut(sc, members, local)? = MataValue::RealMatrix(m);
        Ok(())
    }

    /// The variable or member that holds, or has held, a matrix.
    fn bc_matrix_mut<'a, const ANY: bool>(
        &'a mut self,
        sc: &'a mut BcExecScratch,
        members: &Members<ANY>,
        local: u16,
    ) -> MataResult<&'a mut MataValue> {
        if let Some(member) = members.find(local) {
            return Ok(self.bc_found_mut(sc, member));
        }
        match &mut sc.regs[local as usize] {
            BcReg::Slot(id) => self.slots.get_mut(*id),
            BcReg::Value(value) => Ok(value),
            BcReg::Real(_) | BcReg::Uninit => unreachable!("a variable with a matrix"),
        }
    }

    /// A member for which [`Self::bc_can_change`] is true: nobody else gets at it during the loop.
    #[inline(never)]
    fn bc_found_mut<'a>(
        &'a mut self,
        sc: &'a mut BcExecScratch,
        found: &Found,
    ) -> &'a mut MataValue {
        self.bc_member_mut(sc, found)
            .expect("the member that was found there")
    }

    fn bc_known_builtin(
        &self,
        fn_id: u32,
        callee_idx: u16,
    ) -> Option<&crate::stdlib::BuiltinEntry> {
        let callees = self.resolved_callees.get(fn_id as usize)?;
        match callees.get(callee_idx as usize)? {
            Some(CachedCallee::Builtin(entry)) => Some(entry),
            _ => None,
        }
    }

    /// The function that a loop means by `call`. Before the bytecode has called it once, nobody
    /// knows whether there is one of the user with this name.
    fn bc_function_of(&self, fn_id: u32, bf: &BytecodeFunc, call: &Call) -> Option<Function> {
        let entry = self.bc_known_builtin(fn_id, call.callee_idx)?;
        match call.size {
            Some(size) => {
                let name = bf.callee_names[call.callee_idx as usize].as_ref();
                (entry.name == name).then_some(Function::Size(size))
            }
            None => entry.of_reals[call.arguments as usize].map(Function::OfReals),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use crate::host::MataHost;
    use crate::value::MataReal;
    use crate::vm::tests::TestHost;
    use crate::vm::{MataEngineMode, MataVm, RunOptions};

    thread_local! {
        /// The cells of each copy of a view.
        pub(super) static COPIED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    const FUNCTIONS: &str = r#"
real scalar total(transmorphic matrix V) {
real scalar i, z
z = 0
for (i = 1; i <= rows(V); i++) if (!missing(V[i])) z = z + V[i] * i
return(z)
}
void again() {
real matrix V
V = .
st_view(V, ., "x")
st_numscalar("inner", total(V))
}
"#;

    /// Loops read a view as it is at that moment, whatever changes the data in between.
    #[test]
    fn loops_read_the_present_cells_of_a_view() {
        for (body, rc, copies) in [
            ("z = total(V)", 0, 1),
            ("for (k = 1; k <= 9; k++) z = z + total(V)", 0, 1),
            // Each pass changes the data.
            (
                "for (k = 1; k <= 9; k++) { z = z / 7 + total(V); V[k] = z; }",
                0,
                9,
            ),
            (
                "for (k = 1; k <= 9; k++) { z = z + total(V); st_store(., 1, V :+ k); }",
                0,
                9,
            ),
            (
                "for (k = 1; k <= 3; k++) { z = z + total(V); stata(\"replace x = x * 2\"); }",
                0,
                3,
            ),
            (
                "z = total(V); stata(\"mata: again()\"); z = z + total(V)",
                0,
                3,
            ),
            // Too few passes for so many cells.
            ("for (i = 1; i <= 8; i++) z = z + V[i]", 0, 0),
            ("for (i = 1; i <= 400; i++) z = z + V[i]", 3301, 1),
            ("for (i = 1; i <= 300; i++) z = z + V[i, 2]", 3301, 0),
            ("for (i = 1; i <= 300; i++) V[i] = V[301 - i] + 1", 0, 0),
            (
                "st_addobs(1); for (i = 1; i <= 300; i++) z = z + V[i]",
                3498,
                0,
            ),
            ("z = total(V); V = V[(1::40)]; z = z + total(V)", 0, 1),
        ] {
            let ends = [MataEngineMode::Ast, MataEngineMode::Bytecode].map(|engine| {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut column: Vec<_> = (0..300)
                    .map(|i| MataReal::new(f64::from(i) / 7.0))
                    .collect();
                column[4] = MataReal::MISSING;
                let mut host = TestHost {
                    column,
                    ..TestHost::default()
                };
                let text = format!(
                    "{FUNCTIONS}void f() {{
real scalar i, k, z
transmorphic matrix V
z = 0
V = .
st_view(V, ., \"x\")
{body}
st_numscalar(\"z\", z)
}}
f()
"
                );
                COPIED.take();
                let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
                let bits = |x: &MataReal| x.to_stata_double().to_bits();
                let scalars = ["z", "inner"].map(|name| {
                    let value = host.st_numscalar(name).unwrap();
                    value.map(|value| bits(&value))
                });
                let column: Vec<_> = host.column.iter().map(bits).collect();
                let rc = end.map_or_else(|e| e.stata_rc(), |()| 0);
                (rc, scalars, column)
            });
            assert_eq!(ends[0], ends[1], "{body}");
            assert_eq!((ends[1].0, COPIED.take().len()), (rc, copies), "{body}");
        }
    }

    /// Of a wide view, a loop gets the columns that it reads, and only the shape if that is all it
    /// asks for.
    #[test]
    fn loops_copy_no_more_of_a_view_than_they_read() {
        for (body, rc, copied) in [
            ("for (i = 1; i <= rows(V); i++) z = z + i", 0, vec![]),
            (
                "for (i = 1; i <= length(V); i++) z = z + cols(V) * x[mod(i, 9) + 1]",
                0,
                vec![],
            ),
            (
                "for (i = 1; i <= rows(V); i++) z = z + V[i, 3]",
                0,
                vec![300],
            ),
            (
                "for (i = 1; i <= rows(V); i++) z = z + V[i, 3] * V[i, k] - V[i, 3] + cols(V)",
                0,
                vec![300, 300],
            ),
            (
                "for (k = 1; k <= 5; k++) for (i = 1; i <= rows(V); i++) z = z * .5 + V[i, k]",
                0,
                vec![300, 300, 300, 300, 300],
            ),
            // The second column is there already, and later all of them are.
            (
                "for (i = 1; i <= 300; i++) z = z + V[i, 2]; for (i = 1; i <= 300; i++) z = z - V[i, 2] * V[i, 1]",
                0,
                vec![300, 300],
            ),
            (
                "for (i = 1; i <= 300; i++) z = z + V[i, mod(i, 5) + 1]; for (i = 1; i <= 300; i++) z = z - V[i, 4] / 3",
                0,
                vec![1_500],
            ),
            // The number of the column changes in the loop, is no number of a column, or is one of a
            // cell that no pass reads.
            (
                "for (i = 1; i <= 300; i++) { z = z + V[i, k]; k = mod(k, 5) + 1; }",
                0,
                vec![1_500],
            ),
            ("for (i = 1; i <= 300; i++) z = z + V[i, 6]", 3301, vec![]),
            (
                "for (i = 1; i <= 300; i++) { if (i > 300) z = V[i, 9]; z = z + V[i, 5.5]; }",
                0,
                vec![],
            ),
            (
                "for (i = 1; i <= 400; i++) z = z + V[i, 5]",
                3301,
                vec![300],
            ),
            // The same loop with a matrix.
            (
                "M = V; for (i = 1; i <= rows(M); i++) z = z + M[i, 3] * M[i, k] - cols(M)",
                0,
                vec![],
            ),
        ] {
            let ends = [MataEngineMode::Ast, MataEngineMode::Bytecode].map(|engine| {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut column: Vec<_> = (0..300)
                    .map(|i| MataReal::new(f64::from(i) / 7.0))
                    .collect();
                column[200] = MataReal::MISSING;
                let mut host = TestHost {
                    column,
                    view_cols: 5,
                    ..TestHost::default()
                };
                let text = format!(
                    "void f() {{
real scalar i, k, z
real colvector x
real matrix M
transmorphic matrix V
z = 0
k = 2
x = 1::9
V = .
st_view(V, ., \"x\")
{body}
st_numscalar(\"z\", z)
}}
f()
"
                );
                COPIED.take();
                let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
                let z = host.st_numscalar("z").unwrap();
                let rc = end.map_or_else(|e| e.stata_rc(), |()| 0);
                (rc, z.map(|z| z.to_stata_double().to_bits()))
            });
            assert_eq!(ends[0], ends[1], "{body}");
            assert_eq!((ends[1].0, COPIED.take()), (rc, copied), "{body}");
        }
    }
}

/// Loops over members of structs and classes.
#[cfg(test)]
mod member_tests {
    use crate::host::MataHost;
    use crate::value::{MataReal, TestAllocLimitGuard};
    use crate::vm::tests::TestHost;
    use crate::vm::{MataEngineMode, MataVm, RunOptions};

    const TYPES: &str = r#"
struct S {
real colvector p, y
real matrix M
real scalar k, n
transmorphic v
}
struct O {
struct S scalar in
struct S vector list
real colvector y
}
class Box {
real colvector p, y
real matrix X
real scalar n, k
static real scalar count
static real colvector all
struct S scalar in
void set(), rare(), bare(), own(), both(), reads_both(), statics(), scalars(), inner(), with(), of_members()
virtual void sum()
final void last()
real colvector boxes()
private real scalar hidden
real scalar get_hidden()
}
class Kid extends Box {
real colvector y
void kid()
virtual void sum()
}
void Box::set(real colvector x) y = x
void Box::rare() {
real scalar i
for (i = 1; i <= 20; i++) {
k = k + 1
if (i > 17) y[i] = -i
}
}
void Box::bare() {
real scalar i
for (i = 1; i <= rows(p); i++) y[p[i]] = y[p[i]] + i
}
void Box::own() {
real scalar i
for (i = 1; i <= length(this.p); i++) this.y[this.p[i]] = this.y[this.p[i]] + i
}
void Box::both() {
real scalar i
for (i = 2; i <= n; i++) y[i] = this.y[i - 1] + 1
for (i = 1; i <= n; i++) {
k = k + i
this.k = this.k * 2
}
}
void Box::reads_both() {
real scalar i
for (i = 1; i <= this.n; i++) k = k + y[i] * this.y[n + 1 - i]
}
void Box::statics() {
real scalar i
for (i = 1; i <= n; i++) {
count = count + i
all[i] = all[i] + count
}
for (i = 1; i <= n; i++) this.count = count + 1
for (i = 1; i <= n; i++) hidden = hidden + this.hidden + 1
}
void Box::scalars() {
for (k = 1; k <= n; k++) X[mod(k, 4) + 1, 2] = k
while (this.k > 0) this.k = this.k - 1.5
}
void Box::inner(struct S scalar other) {
real scalar i
for (i = 2; i <= n; i++) in.y[i] = in.y[i - 1] + in.p[i] + other.y[i - 1]
}
void Box::with(real colvector x) {
real scalar i
for (i = 2; i <= n; i++) y[i] = y[i] + x[i - 1]
}
void Box::of_members(class Box scalar other) {
real scalar i
for (i = 2; i <= n; i++) y[i] = other.y[i - 1] + 1
}
void Box::sum() {
real scalar i
for (i = 1; i <= n; i++) k = k + y[i]
}
void Box::last() {
real scalar i
for (i = 1; i <= n; i++) X[1, 1] = X[1, 1] + sqrt(y[i])
}
real colvector Box::boxes() return(y)
real scalar Box::get_hidden() return(hidden)
void Kid::kid() {
real scalar i
for (i = 1; i <= n; i++) y[i] = y[i] + p[i]
}
void Kid::sum() {
real scalar i
for (i = 1; i <= n; i++) k = k - y[i]
}
void two(struct S scalar a, struct S scalar b) {
real scalar i
for (i = 2; i <= 20; i++) a.y[i] = b.y[i - 1] + 1
}
void part(struct O scalar a, struct S scalar b) {
real scalar i
for (i = 2; i <= 20; i++) a.in.y[i] = b.y[i - 1] + 1
}
void cell(real colvector y, struct S scalar a) {
real scalar i
for (i = 2; i <= 20; i++) y[i] = a.y[i - 1] + 1
}
void number(real scalar k, struct S scalar a) {
real scalar i
for (i = 2; i <= 20; i++) a.k = k + 1
}
void sizes(real colvector y, struct S scalar a) {
real scalar i
for (i = 2; i <= 20; i++) a.k = a.k + rows(y)
}
void sums(real scalar k, struct S scalar a) {
real scalar i
for (i = 2; i <= 20; i++) a.n = a.n + k
}
void numbers(struct S scalar a, struct S scalar b) {
real scalar i
for (i = 2; i <= 20; i++) a.k = b.k + 1
}
"#;

    const VARIABLES: &str = r#"
s = S(); t = S(); o = O(); b = Box(); c = Box(); d = Kid()
s.p = (20 :- (0::19)); s.y = (1::20) :/ 8; s.M = J(4, 3, 2); s.k = 3; s.n = 20
t = s
o.in = s; o.list = S(3); o.list[1] = s; o.list[2] = s; o.list[2].y = s.y * 2; o.y = s.y
b.p = s.p; b.y = s.y; b.X = J(4, 3, 7); b.n = 20; b.k = 2; b.in = s; b.count = 1; b.all = J(20, 1, 4)
c = b
d.p = s.p; d.set(s.y * 3); d.y = s.y :+ 100; d.X = J(4, 3, 7); d.n = 20; d.k = 2; d.in = s
"#;

    /// What the test looks at in the end.
    const HELD: [&str; 27] = [
        "s.p",
        "s.y",
        "s.M",
        "s.k",
        "s.n",
        "s.v",
        "t.p",
        "t.y",
        "t.M",
        "(t.k, t.n)",
        "o.in.y",
        "(o.in.k, o.list[1].k, o.list[2].k)",
        "o.list[1].y",
        "o.list[2].y",
        "o.y",
        "b.p",
        "b.y",
        "b.X",
        "b.in.y",
        "(b.n, b.k, b.count, b.get_hidden())",
        "b.all",
        "c.y",
        "(c.k, c.in.k)",
        "d.y",
        "d.boxes()",
        "d.X",
        "(d.n, d.k)",
    ];

    struct End {
        rc: i32,
        held: String,
        /// Whether a translated loop has made passes in the end, and one without its members.
        has_run: bool,
        has_run_without: bool,
    }

    fn start(engine: MataEngineMode) -> (MataVm, TestHost) {
        let mut vm = MataVm::new();
        vm.set_engine_mode(engine);
        let mut host = TestHost {
            column: (1..=20).map(|x| MataReal::new(f64::from(x))).collect(),
            ..TestHost::default()
        };
        for text in [TYPES, VARIABLES] {
            vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{e}: {text}"));
        }
        (vm, host)
    }

    fn held(vm: &mut MataVm, host: &mut TestHost) -> String {
        let of = |what: &&str| {
            host.matrices.clear();
            let text = format!("st_matrix(\"held\", {what})");
            let end = vm.run(host, text.as_bytes(), &RunOptions::abort());
            match (end, host.st_matrix("held")) {
                (Ok(_), Ok(Some(m))) => format!("{what} {:?} {:?}\n", m.shape(), m.as_slice()),
                (end, _) => format!("{what} {:?}\n", end.map_err(|e| e.stata_rc())),
            }
        };
        let matrices: String = HELD.iter().map(of).collect();
        format!("{matrices}x {:?}", host.column)
    }

    /// Whether the loops of these functions and of all methods run as numbers, with their members
    /// or without.
    fn has_run(vm: &MataVm, names: &[&str]) -> [bool; 2] {
        let functions = names.iter().filter_map(|name| {
            let function = vm.lookup_function_in_scope(name, None)?;
            function.bytecode.clone()
        });
        let methods = vm.bc_method_cache.iter().flatten();
        let methods = methods.filter_map(|(_, _, bytecode)| bytecode.clone());
        functions
            .chain(methods)
            .fold([false; 2], |[with, without], bytecode| {
                let loops = &bytecode.number_loops;
                [
                    with || loops.has_run(),
                    without || loops.has_run_without_members(),
                ]
            })
    }

    fn end_of(engine: MataEngineMode, body: &str, call: &str) -> End {
        let (mut vm, mut host) = start(engine);
        let function = format!(
            "void f(struct S scalar s, struct S scalar t, struct O scalar o, class Box scalar b, class Kid scalar d) {{\nreal scalar i, j, z\npointer scalar q\nz = 0\n{body}\nst_numscalar(\"z\", z)\n}}\n"
        );
        vm.run(&mut host, function.as_bytes(), &RunOptions::abort())
            .unwrap_or_else(|e| panic!("{body}: {e}"));
        let end = vm.run(&mut host, call.as_bytes(), &RunOptions::abort());
        let names = [
            "f", "two", "part", "cell", "number", "sizes", "sums", "numbers",
        ];
        let [has_run, has_run_without] = has_run(&vm, &names);
        let z = format!("{:?} ", host.scalars.get("z"));
        End {
            rc: end.map_or_else(|e| e.stata_rc(), |_| 0),
            held: z + &held(&mut vm, &mut host),
            has_run,
            has_run_without,
        }
    }

    /// Statements of `f`, or none and a call; the return code; whether a loop must run as numbers,
    /// or must not.
    fn check(cases: &[(&str, &str, i32, bool)]) {
        let mut wrong = Vec::new();
        for &(body, call, rc, is_fast) in cases {
            let call = if call.is_empty() {
                "f(s, t, o, b, d)"
            } else {
                call
            };
            let plain = end_of(MataEngineMode::Ast, body, call);
            let end = end_of(MataEngineMode::Bytecode, body, call);
            if (plain.rc, &plain.held) != (end.rc, &end.held) {
                wrong.push(format!(
                    "{body} {call}: r({}) and r({})\n{}\n{}",
                    plain.rc, end.rc, plain.held, end.held
                ));
            }
            if (end.rc, end.has_run) != (rc, is_fast) {
                wrong.push(format!(
                    "{body} {call}: r({}), as numbers: {}",
                    end.rc, end.has_run
                ));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
    }

    #[test]
    fn members_are_variables_of_a_loop() {
        check(&[
            (
                "for (i = 1; i <= rows(s.p); i++) s.y[s.p[i]] = s.y[s.p[i]] + i",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= s.n; i++) { s.k = s.k + s.y[i]; if (s.k > 9) s.n = 15; }",
                "",
                0,
                true,
            ),
            (
                "for (z = 1; z <= 5; z++) { for (i = 1; i <= 4; i++) { for (j = 1; j <= 3; j++) s.M[i, j] = s.M[i, j] * i - j; } }",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= o.in.n; i++) o.in.y[i] = o.y[21 - i] + o.in.k",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= length(b.y); i++) b.in.y[i] = b.y[i] + max((b.k, i))",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) z = s.y[i] = t.k = i",
                "",
                0,
                true,
            ),
            ("while (s.k < 50) s.k = s.k + 1", "", 0, true),
            (
                "for (s.k = 1; s.k <= s.n; s.k = s.k + 1) z = z + s.k",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) s.y[i] = (s.y[i] > 1 ? . : s.y[i])",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) z = z + (s.y[i] > 1 & t.y[i] < 2 | d.y[i] == 101)",
                "",
                0,
                true,
            ),
            // A member of a branch that no pass has taken yet.
            (
                "s.k = 4; b.k = 5; for (i = 1; i <= 20; i++) { z = z + i; if (i == 19) s.k = -1; if (i == 18) b.k = -1; }",
                "",
                0,
                true,
            ),
            ("", "b.bare()", 0, true),
            ("", "b.own()", 0, true),
            ("", "b.scalars()", 0, true),
            ("", "b.inner(t)", 0, true),
            ("", "b.last()", 0, true),
        ]);
    }

    /// A line that hardly any pass comes to does not keep the others in the bytecode, whatever is in
    /// its members, and later passes can change them.
    #[test]
    fn a_loop_runs_up_to_members_that_cannot_be_variables() {
        for body in [
            "t = s; for (i = 1; i <= 40; i++) { z = z + i; if (i == 21) s.k = -i; }",
            "s.y = t.y; for (i = 1; i <= 40; i++) { z = z + i; if (i == 21) s.y[i - 20] = -i; }",
            "s.v = \"a\"; for (i = 1; i <= 40; i++) { z = z + i; if (i == 21) s.v = s.v + \"b\"; }",
            "for (i = 1; i <= 40; i++) { z = z + i; if (i == 21) b.count = b.count + i; }",
            "for (i = 1; i <= 40; i++) { z = z + i * 2; if (i == 21) s.v = \"c\"; if (i > 90) s.v = i; }",
        ] {
            let plain = end_of(MataEngineMode::Ast, body, "f(s, t, o, b, d)");
            let end = end_of(MataEngineMode::Bytecode, body, "f(s, t, o, b, d)");
            assert_eq!((plain.rc, plain.held), (0, end.held), "{body}");
            assert!(end.rc == 0 && end.has_run_without, "{body}: r({})", end.rc);
        }
        // Copies come and go: the members get another turn soon.
        let body = "for (j = 1; j <= 9; j++) { t = s; for (i = 1; i <= 20; i++) { if (i > 5) t.y[i] = t.y[i] + j; }; s.k = s.k + sum(t.y); }";
        check(&[(body, "", 0, true)]);
    }

    /// Copies, pointers, instances in instances, elements and parents.
    #[test]
    fn what_else_leads_to_an_instance_sees_what_it_is_to_see() {
        check(&[
            // `t` was a copy of `s` and shares its cells.
            (
                "for (i = 1; i <= 20; i++) { t.y[i] = -i; t.k = i; }",
                "",
                0,
                true,
            ),
            (
                "t = s; for (i = 1; i <= 20; i++) { s.y[i] = t.y[21 - i]; t.k = s.k + 1; }",
                "",
                0,
                true,
            ),
            (
                "q = &s; for (i = 1; i <= 20; i++) s.y[i] = i; z = sum(q->y)",
                "",
                0,
                true,
            ),
            (
                "q = &(s.y); for (i = 1; i <= 20; i++) s.y[i] = i; z = sum(*q)",
                "",
                0,
                true,
            ),
            (
                "q = &(s.y); for (i = 2; i <= 20; i++) { s.y[i] = i; z = z * 2 + (*q)[i - 1]; }",
                "",
                0,
                false,
            ),
            (
                "q = &s; for (i = 2; i <= 20; i++) { s.k = i; z = z * 2 + q->k; }",
                "",
                0,
                false,
            ),
            (
                "q = &(s.k); for (i = 2; i <= 20; i++) { *q = i; z = z * 2 + s.k; }",
                "",
                0,
                false,
            ),
            (
                "for (i = 1; i <= 20; i++) { s.k = s.k + 1; if (i == 9) s = o.list[2]; z = z + s.y[i]; }",
                "",
                0,
                false,
            ),
            // While a copy is around, a loop that has changed nothing yet stays with the bytecode.
            (
                "t = s; for (i = 1; i <= 20; i++) { z = z + i; if (i == 19) s.k = -1; }",
                "",
                0,
                false,
            ),
            (
                "s.y = t.y; for (i = 1; i <= 20; i++) { z = z + i; if (i == 19) s.y[i] = -1; }",
                "",
                0,
                false,
            ),
            (
                "s.y = s.y :+ 0; for (i = 1; i <= 20; i++) { z = z + i; if (i == 19) s.y[i] = -1; }",
                "",
                0,
                true,
            ),
            // One place under two names.
            ("", "two(s, s)", 0, false),
            ("", "two(s, t)", 0, true),
            ("", "two(o.in, o.in)", 0, false),
            ("", "two(o.list[1], o.list[1])", 0, false),
            ("", "two(o.list[1], o.list[2])", 0, false),
            ("", "two(o.list[1], s)", 0, true),
            ("", "part(o, o.in)", 0, false),
            ("", "part(o, s)", 0, true),
            ("", "cell(s.y, s)", 0, false),
            ("", "cell(t.y, s)", 0, false),
            ("", "number(s.k, s)", 0, false),
            ("", "sizes(s.y, t)", 0, false),
            ("", "sizes(J(7, 1, 0), t)", 0, true),
            ("", "sums(s.k, t)", 0, false),
            ("", "sums(3, t)", 0, true),
            ("", "numbers(s, s)", 0, false),
            ("", "numbers(s, t)", 0, true),
            ("", "b.of_members(b)", 0, false),
            ("", "b.of_members(c)", 0, true),
            ("", "b.with(b.y)", 0, false),
            ("", "b.with(s.p)", 0, false),
            ("", "b.with(1::20)", 0, true),
            ("", "b.inner(b.in)", 0, false),
            ("", "b.both()", 0, false),
            ("", "b.reads_both()", 0, true),
            // Elements stay with the bytecode.
            (
                "for (i = 1; i <= 20; i++) o.list[2].y[i] = o.list[mod(i, 2) + 1].y[i] + 1",
                "",
                0,
                false,
            ),
            // Members of a parent, also under the same name, virtual, final, static and private ones.
            ("", "d.bare()", 0, true),
            ("", "d.kid()", 0, true),
            // The first pass that names `Box::y` comes after the translation.
            ("", "d.rare()", 0, true),
            ("", "d.sum()", 0, true),
            ("", "b.sum()", 0, true),
            ("", "d.last()", 0, true),
            ("", "b.statics()", 0, true),
            (
                "for (i = 1; i <= 20; i++) b.count = b.count + i",
                "",
                0,
                false,
            ),
            (
                "for (i = 1; i <= 20; i++) if (i > 15) z = z + b.hidden",
                "",
                3000,
                false,
            ),
            (
                "for (i = 1; i <= 20; i++) if (i > 15) z = z + b.nothing",
                "",
                3000,
                false,
            ),
        ]);
    }

    /// Whatever ends a loop finds the members as the bytecode leaves them.
    #[test]
    fn a_stop_leaves_the_members_in_their_instances() {
        check(&[
            (
                "for (i = 1; i <= 25; i++) { s.k = s.k + i; s.y[i] = s.k; }",
                "",
                3301,
                true,
            ),
            (
                "for (i = 1; i <= 25; i++) { s.k = s.k + i; t.k = t.k + s.y[i]; }",
                "",
                3301,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) { b.y[i] = i; b.X[i / 4 + 1, 2] = i; }",
                "",
                3301,
                true,
            ),
            // What happens before an error in the same statement happens once.
            (
                "s.y = J(20, 1, 0); for (i = 1; i <= 20; i++) s.M[(s.y[i] = s.y[i] + i), 1] = i",
                "",
                3301,
                false,
            ),
            (
                "for (i = 1; i <= 20; i++) { s.y[i] = i; if (i == 12) s.v = s.k + \"a\"; }",
                "",
                3250,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) { s.y[i] = i; if (i == 12) nothing(s); }",
                "",
                3499,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) { s.y[i] = i; if (i == 12) _error(9); }",
                "",
                9,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) { s.y[i] = i; if (i == 12) return; }",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) { s.y[i] = i; if (i == 12) break; if (i > 5) continue; s.k = i; }",
                "",
                0,
                true,
            ),
            (
                "for (i = 1; i <= 20; i++) { s.y[i] = i; if (i == 12) s.y = J(5, 1, 0); }",
                "",
                3301,
                false,
            ),
        ]);
    }

    /// Members of every kind and shape when the loop starts.
    #[test]
    fn members_with_other_values_stay_with_the_bytecode() {
        check(&[
            (
                "s = S(); for (i = 1; i <= 20; i++) z = z + rows(s.y) + rows(s.M)",
                "",
                0,
                true,
            ),
            (
                "s = S(); for (i = 1; i <= 20; i++) z = z + s.k",
                "",
                0,
                true,
            ),
            (
                "s = S(); for (i = 1; i <= 20; i++) s.y[i] = 1",
                "",
                3301,
                false,
            ),
            (
                "s.y = J(0, 1, .); for (i = 1; i <= rows(s.y); i++) s.y[i] = 1",
                "",
                0,
                false,
            ),
            (
                "s.y = J(0, 1, .); for (i = 1; i <= 20; i++) if (i <= rows(s.y)) z = z + s.y[i]",
                "",
                0,
                true,
            ),
            (
                "s.M = J(1, 20, 3); for (i = 1; i <= 20; i++) s.M[i] = s.M[i] + i",
                "",
                0,
                true,
            ),
            (
                "s.M = 5; for (i = 1; i <= 20; i++) s.M = s.M + i",
                "",
                0,
                true,
            ),
            (
                "s.y[7] = .b; for (i = 1; i <= 20; i++) { t.y[i] = s.y[i]; if (missing(s.y[i])) s.k = .c; }",
                "",
                0,
                true,
            ),
            (
                "s.v = J(20, 1, \"a\"); for (i = 1; i <= 20; i++) if (s.v[i] == \"a\") z = z + 1",
                "",
                0,
                false,
            ),
            (
                "s.v = \"a\"; for (i = 1; i <= 20; i++) s.v = s.v + \"b\"; z = strlen(s.v)",
                "",
                0,
                false,
            ),
            (
                "s.v = J(20, 1, 2i); for (i = 1; i <= 20; i++) z = z + Im(s.v[i])",
                "",
                0,
                false,
            ),
            (
                "s.v = &z; for (i = 1; i <= 20; i++) z = z + *(s.v)",
                "",
                0,
                false,
            ),
            (
                "s.v = 1; for (i = 1; i <= 20; i++) { s.v = s.v + 1; if (i == 9) s.v = J(20, 1, 3); if (i == 9) i = 99; } z = sum(s.v)",
                "",
                0,
                false,
            ),
            // A view is read, and written through.
            (
                "s.v = .; st_view(s.v, ., \"x\"); for (j = 1; j <= 9; j++) for (i = 1; i <= 20; i++) z = z + s.v[i] * j",
                "",
                0,
                true,
            ),
            (
                "s.v = .; st_view(s.v, ., \"x\"); for (i = 2; i <= 20; i++) s.v[i] = s.v[i - 1] * 2",
                "",
                0,
                false,
            ),
        ]);
    }

    /// Break comes in the middle of a loop: as many cells are filled as passes were counted.
    #[test]
    fn a_break_leaves_the_members_in_their_instances() {
        for polls in [0, 1, 2, 5, 9, 17] {
            let (mut vm, mut host) = start(MataEngineMode::Bytecode);
            let text = b"void g(struct S scalar s) {\nreal scalar i\nfor (i = 1; i <= 5000; i++) {\ns.y[i] = i\ns.k = s.k + i\n}\n}\ns.y = J(5000, 1, 0); s.k = 0";
            vm.run(&mut host, &text[..], &RunOptions::abort()).unwrap();
            host.polls.set(0);
            host.interrupt_after = Some(polls);
            let end = vm.run(&mut host, &b"g(s)"[..], &RunOptions::abort());
            assert!(matches!(end, Err(crate::error::MataError::Interrupted)));
            host.interrupt_after = None;
            let text = b"st_numscalar(\"left\", s.k - sum(s.y)); st_numscalar(\"rows\", rows(s.y))";
            vm.run(&mut host, &text[..], &RunOptions::abort()).unwrap();
            assert_eq!(host.scalars["left"], MataReal::ZERO, "{polls}");
            assert_eq!(host.scalars["rows"], MataReal::new(5000.0), "{polls}");
        }
    }

    /// Without memory for the copy of a shared instance or of shared cells, nothing is lost.
    #[test]
    fn no_memory_leaves_the_members_in_their_instances() {
        const ALL: &str = "o.in = s; o.list[1] = t; o.list[2] = u";
        // What the first passes write is no longer shared when the translated loop starts.
        for before in [0u8, 8] {
            let at = (1..=16).map(TestAllocLimitGuard::fail_on_nth as fn(usize) -> _);
            let ends = at.map(|guard| ends_in_order(before, ALL, guard));
            assert!(ends.filter(|&rc| rc != 0).count() > 0);
        }
        for shared in [ALL, "o.list[1] = t", "o.list[2] = u"] {
            for most in [3, 10] {
                let rc = ends_in_order(8, shared, TestAllocLimitGuard::new(most));
                // Ten are enough for the members of an instance, but not for the cells of one.
                let is_enough = most == 10 && shared == "o.list[2] = u";
                assert_eq!(rc, if is_enough { 0 } else { 3900 }, "{shared} {most}");
            }
        }
    }

    /// The return code of a loop that changes members of three instances in turn, from the pass
    /// after `before` on. Each statement must have run as often as the one before it, or once less,
    /// and what holds copies of these instances must not have changed.
    fn ends_in_order(before: u8, shared: &str, guard: TestAllocLimitGuard) -> i32 {
        let (rc, held, k) = {
            let (mut vm, mut host) = {
                // Everything up to the loop has all the memory it needs.
                let _all = TestAllocLimitGuard::fail_on_nth(usize::MAX);
                let (mut vm, mut host) = start(MataEngineMode::Bytecode);
                let text = format!(
                    "void g(struct S scalar s, struct S scalar t, struct S scalar u) {{\nreal scalar i\nfor (i = 1; i <= 20; i++) {{\nif (i > {before}) {{\ns.y[i] = i\nt.y[i] = i\nu.k = u.k + i\n}}\n}}\n}}\ns = S(); t = S(); u = S(); s.y = J(20, 1, 0); t.y = J(20, 1, 0); u.k = 0; o.in = S(); o.list = S(3); o.list[2].k = 0; {shared}"
                );
                vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                    .unwrap();
                (vm, host)
            };
            let end = vm.run(&mut host, &b"g(s, t, u)"[..], &RunOptions::abort());
            drop(guard);
            let text = b"st_matrix(\"held\", (s.y, t.y)); st_numscalar(\"k\", u.k); st_numscalar(\"others\", o.list[2].k + sum(o.in.y) + sum(o.list[1].y))";
            vm.run(&mut host, &text[..], &RunOptions::abort()).unwrap();
            assert_eq!(host.scalars["others"], MataReal::ZERO, "{before} {shared}");
            let held = host.st_matrix("held").unwrap().unwrap();
            assert_eq!(held.shape(), (20, 2), "{before} {shared}");
            let rc = end.map_or_else(|e| e.stata_rc(), |_| 0);
            (rc, held.as_slice().to_vec(), host.scalars["k"])
        };
        assert!([0, 3900].contains(&rc), "{before} {shared}: r({rc})");
        let filled = |col: usize| {
            let cells = held.iter().skip(col).step_by(2);
            let cells: Vec<f64> = cells.map(|cell| cell.value().unwrap()).collect();
            let count = cells.iter().filter(|&&cell| cell != 0.0).count();
            let is_filled = |i: u8| i > before && usize::from(i - before) <= count;
            let expected = (1..=20).map(|i| if is_filled(i) { f64::from(i) } else { 0.0 });
            assert_eq!(cells, expected.collect::<Vec<_>>(), "{before} {shared}");
            count
        };
        let (first, second) = (filled(0), filled(1));
        let sum = |n: u8| MataReal::new((before + 1..=before + n).map(f64::from).sum());
        let third = (0..=20 - before).position(|n| sum(n) == k);
        let third = third.unwrap_or_else(|| panic!("{before} {shared}: {k:?}"));
        let is_in_turn = first >= second && second >= third && first <= third + 1;
        assert!(is_in_turn, "{before} {shared}: {first} {second} {third}");
        assert_eq!(
            rc == 0,
            third == usize::from(20 - before),
            "{before} {shared}"
        );
        rc
    }

    /// The way to a member may be longer than what a translated loop can follow.
    #[test]
    fn long_ways_to_a_member_stay_with_the_bytecode() {
        for (depth, is_fast) in [(3, true), (4, true), (5, false), (6, false)] {
            let mut types = String::from("struct L1 {\nreal scalar k\nreal colvector y\n}\n");
            for level in 2..=depth {
                types += &format!("struct L{level} {{\nstruct L{} scalar n\n}}\n", level - 1);
            }
            let way = ".n".repeat(depth - 1);
            let text = format!(
                "{types}void deep(struct L{depth} scalar a) {{\nreal scalar i\na{way}.k = 1\na{way}.y = J(20, 1, 2)\nfor (i = 1; i <= 20; i++) {{\na{way}.k = a{way}.k + a{way}.y[i]\na{way}.y[i] = a{way}.k\n}}\nst_numscalar(\"k\", a{way}.k + sum(a{way}.y))\n}}\ndeep(L{depth}())"
            );
            let (mut vm, mut host) = start(MataEngineMode::Bytecode);
            vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{depth}: {e}"));
            assert_eq!(host.scalars["k"], MataReal::new(481.0), "{depth}");
            assert_eq!(has_run(&vm, &["deep"])[0], is_fast, "{depth}");
        }
    }

    /// A function gets its variables and members by reference, so a later argument still changes what
    /// an earlier one is: also one of a call in that argument, a subscript, and a branch.
    #[test]
    fn a_later_argument_changes_an_earlier_one() {
        const TYPES: &str = "
struct S {
real scalar k
}
class C {
real scalar k
struct S scalar in
real scalar run()
}
";
        const STATEMENTS: [(&str, bool); 27] = [
            ("z = z + mod(T, (T = 5))", false),
            ("z = z + mod(T, T++)", false),
            ("z = z + mod(T, ++T)", false),
            ("z = z + mod(T, T-- + 3)", false),
            ("z = z + comb(T + 2, (T = 2)) + comb(T, (T = 1))", false),
            ("z = z + mod((T = 11), (T = 4))", false),
            ("z = z + mod((mod(i, 2) ? T : i + 1), (T = 7))", false),
            ("z = z + mod((mod(i, 2) ? i : T), (T = 7))", false),
            ("z = z + mod((mod(i, 2) ? (T = 9) : T), (T = 7))", false),
            ("z = z + mod(T, (mod(i, 2) ? (T = 3) : 4))", false),
            ("z = z + mod(T, (mod(i, 2) ? 4 : T++))", false),
            ("z = z + mod(T, abs(T = 5))", false),
            ("z = z + mod(T, abs(mod((T = 5), 3)) + 1)", false),
            ("z = z + mod(mod(T, 9), mod(T, (T = 5)) + 2)", false),
            ("z = z + mod(T, x[(T = 5)])", false),
            ("z = z + mod(T, max(((T = 5), 3)))", false),
            ("x[mod(T, T++) + 1] = T", false),
            ("x[i] = mod(T, (T = 6))", false),
            ("if (mod(T, (T = 4)) == 0) z = z + i", false),
            ("for (j = mod(T, (T = 3)); j < 4; j++) z = z + j + T", false),
            // The bytecode is not needed if no function still waits for an argument.
            ("z = z + mod(T++, 7) + T", true),
            ("z = z + abs(T = 5) + T", true),
            ("z = z + mod((T = i + 1), 4) * T", true),
            ("z = z + mod((mod(i, 2) ? T : (T = 9)), 4) * T", true),
            ("z = z + x[mod(T, 5) + 1] * (T = T + 1) - T", true),
            ("x[mod(T, 7) + 1] = T++ + x[T]", true),
            ("x[(T = mod(i, 7)) + 1] = mod(T, 3) + (T = T + 1) + T", true),
        ];
        // The same variable in the function `f` and in a method.
        const PLACES: [[&str; 2]; 3] = [["a", "k"], ["s.k", "this.k"], ["c.in.k", "in.k"]];
        let end_of = |engine, places: [&str; 2], statement: &str| {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            let body = |place: &str| {
                let statement = statement.replace('T', place);
                format!(
                    "real scalar a, i, j, z
real colvector x
x = mod((1::30) :* 7, 11) :+ 1
a = z = 0
for (i = 1; i <= 20; i++) {{
{place} = i
{statement}
}}
return(z + {place} * 1000 + sum(x :* (1::30)) / 64)
"
                )
            };
            let text = format!(
                "{TYPES}real scalar C::run() {{\n{}}}
real scalar f(struct S scalar s, class C scalar c) {{\n{}}}
c = C(); s = S()
st_numscalar(\"f\", f(s, c)); st_numscalar(\"run\", c.run())
",
                body(places[1]),
                body(places[0]),
            );
            vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{e}: {text}"));
            let of = |name| host.scalars[name].to_stata_double().to_bits();
            let has_run = [&["f"][..], &[]].map(|names| has_run(&vm, names)[0]);
            ([of("f"), of("run")], has_run)
        };
        let mut wrong = Vec::new();
        for places in PLACES {
            for (statement, is_fast) in STATEMENTS {
                let (tree, _) = end_of(MataEngineMode::Ast, places, statement);
                let (run, has_run) = end_of(MataEngineMode::Bytecode, places, statement);
                let has_method_run = has_run[1];
                if run != tree || has_method_run != is_fast {
                    wrong.push(format!(
                        "{places:?} {statement}: {tree:?} {run:?}, as numbers: {has_run:?}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Several branches can lead to the value of one statement, and each of them counts: whatever
    /// gets the value, however many instructions that takes, and whatever becomes of it.
    #[test]
    fn a_value_of_several_branches_reaches_a_member() {
        const TYPES: &str = "
struct S {
real scalar k
real colvector y
}
struct O {
real scalar k
struct S scalar in
struct S vector list
}
class C {
real scalar k
real colvector y
struct S scalar in
struct O scalar far
real rowvector run()
}
";
        const VALUES: [(&str, bool); 22] = [
            ("(mod(i, 2) ? x[i] + 1 : x[i] + 2)", true),
            ("(mod(i, 2) ? 10 : 20)", true),
            ("(mod(i, 2) ? x[i] + 1 : 5)", true),
            ("(mod(i, 2) ? 5 : x[i] + 1)", true),
            ("(mod(i, 2) ? T + 1 : T + 2)", true),
            ("(mod(i, 2) ? T : T + 2)", true),
            ("(mod(i, 2) ? T + 2 : T)", true),
            ("(mod(i, 2) == 1 && x[i] > 5)", true),
            ("(mod(i, 2) == 1 || x[i] > 15)", true),
            ("(mod(i, 2) == 1 && x[i] > 5 || x[i] < 3)", true),
            ("(mod(i, 2) == 1 & x[i] > 5 | x[i] < 3)", true),
            ("!(mod(i, 2) == 1 && x[i] > 5)", true),
            ("(mod(i, 2) ? (mod(i, 3) ? i + 1 : i + 2) : i * 3)", true),
            ("(mod(i, 2) ? i * 3 : (mod(i, 3) ? i + 1 : i + 2))", true),
            (
                "(mod(i, 2) && x[i] > 5 ? i + 1 : (i > 7 || x[i] > 9 ? i + 2 : -i))",
                true,
            ),
            (
                "(mod(i, 2) ? i + 1 : i + 2) * (mod(i, 3) ? x[i] + 3 : x[i] + 4)",
                true,
            ),
            (
                "((mod(i, 2) ? x[i] < 9 : x[i] < 15) & (mod(i, 3) ? x[i] > 2 : x[i] > 4))",
                true,
            ),
            ("((mod(i, 2) ? x[i] < 9 : x[i] > 9) & x[i] < 17)", true),
            ("((mod(i, 2) ? x[i] < 9 : x[i] > 9) | x[i] == 12)", true),
            ("(mod(i, 2) ? (j = j + 2) : (j = j + 3))", true),
            // A branch within a subscript or an argument stays with the bytecode.
            ("x[(mod(i, 2) ? i : 21 - i)]", false),
            ("max(((mod(i, 2) ? i + 1 : i + 2), 7))", false),
        ];
        const STATEMENTS: [&str; 12] = [
            "T = V",
            "z = z + (T = V)",
            "z = T = V",
            "T = z = V",
            "T = z = T = V",
            "y[i] = T = V",
            "T = y[i] = V",
            "if (T = V) z = z + i",
            "if (V) T = i + 1; else T = i + 2",
            "if (V & i < 15) T = T + i; else z = z + i",
            "if (V | i > 15) T = T + i; else z = z + i",
            "if (i > 3) T = V; else T = x[i] + 4",
        ];
        // The same place in a function `f` and in a method.
        const PLACES: [[&str; 2]; 9] = [
            ["w", "w"],
            ["s.k", "k"],
            ["s.k", "this.k"],
            ["o.in.k", "in.k"],
            ["o.in.k", "this.in.k"],
            ["o.k", "far.in.k"],
            ["c.in.k", "this.far.in.k"],
            ["c.far.in.k", "far.k"],
            ["c.far.k", "s.k"],
        ];
        let end_of = |engine, place: [&str; 2], statement: &str| {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            let body = |of: &str, place: &str| {
                let statement = statement.replace('T', place);
                format!(
                    "real rowvector {of}({}) {{
real scalar i, j, z, w
real colvector x, y, seen
x = mod((1::20) * 7, 20)
y = seen = J(20, 1, 0)
j = z = w = 1
{place} = 1
for (i = 1; i <= 20; i++) {{
{statement}
seen[i] = {place} + z / 8 + j * 64
}}
return((seen', y', z, j, {place}))
}}
",
                    match of {
                        "f" => "struct S scalar s, struct O scalar o, class C scalar c",
                        _ => "struct S scalar s",
                    }
                )
            };
            let text = format!(
                "{TYPES}{}{}
s = S(); o = O(); c = C()
s.k = o.k = o.in.k = c.k = c.in.k = c.far.k = c.far.in.k = 0
f = f(s, o, c)
st_matrix(\"seen\", (f, c.run(s), s.k, o.k, o.in.k, c.k, c.in.k, c.far.k, c.far.in.k))
",
                body("f", place[0]),
                body("C::run", place[1]),
            );
            vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{e}: {text}"));
            let seen = host.st_matrix("seen").unwrap().unwrap();
            let bits: Vec<_> = seen
                .as_slice()
                .iter()
                .map(|x| x.to_stata_double().to_bits())
                .collect();
            let functions = [vm.lookup_function_in_scope("f", None), None];
            let made = functions
                .into_iter()
                .flatten()
                .filter_map(|function| function.bytecode.clone())
                .chain(
                    (vm.bc_method_cache.iter().flatten())
                        .filter_map(|(_, _, bytecode)| bytecode.clone()),
                )
                .map(|bytecode| bytecode.number_loops.has_run())
                .collect::<Vec<_>>();
            (bits, made)
        };
        let mut wrong = Vec::new();
        for place in PLACES {
            for (value, is_fast) in VALUES {
                for statement in STATEMENTS {
                    let statement = statement.replace('V', value);
                    let (plain, _) = end_of(MataEngineMode::Ast, place, &statement);
                    let (end, made) = end_of(MataEngineMode::Bytecode, place, &statement);
                    if plain != end {
                        wrong.push(format!("{place:?}: {statement}"));
                    }
                    if is_fast && made != [true, true] {
                        wrong.push(format!("{place:?}: {statement} as numbers: {made:?}"));
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} are wrong\n{}",
            wrong.len(),
            wrong.join("\n")
        );
    }

    /// `goto` leads back to a label in front of the loop, in the loop around it, or to itself, or
    /// from outside into the loop behind its start.
    #[test]
    fn a_goto_in_a_loop_over_members() {
        // Loops, and what the last two mean without the `goto`, which the plain engine does not know.
        // A label is all that such a loop does in a pass.
        const LOOPS: [[&str; 2]; 9] = [
            [
                "L: n++; for (i = 1; i <= 20; i++) { T.k = T.k + i * n; if (i == 15 & n < 5) goto L; }",
                "",
            ],
            [
                "L: n++; for (i = 1; i <= 20; i++) { T.y[i] = T.k + i; if (0) goto L; }",
                "",
            ],
            [
                "for (i = 1; i <= 20; i++) { T.k = T.k + i; if (i > 99) { L: T.k = 1; goto L; } }",
                "",
            ],
            [
                "for (i = 1; i <= 20; i++) { n = 0; L: n++; for (j = 1; j <= 20; j++) { T.y[j] = T.y[j] + n; if (j == 12 & n < 3) goto L; } }",
                "",
            ],
            [
                "for (i = 1; i <= 20; i++) { n = 0; L: n++; T.k = T.k + n * i; if (n < 12) goto L; }",
                "",
            ],
            [
                "L: n++; T.k = T.k * 2; i = 0; while (i < 20) { i++; if (i == 18 & n < 4) goto L; T.k = T.k + T.y[i] / n; }",
                "",
            ],
            [
                "for (i = 1; i <= 20; i++) { j = 3; if (i >= 9) goto L; for (; j <= rows(T.y); j++) L: ; T.k = T.k + j * i; }",
                "for (i = 1; i <= 20; i++) { j = 3; do j++; while (j <= rows(T.y)); T.k = T.k + j * i; }",
            ],
            // Only its last instruction leads to the start of the inner loop.
            [
                "for (i = 1; i <= 20; i++) { if (i > 15) goto M; j = 3; goto L; for (j = 1; j * .5 < rows(T.y); j++) L: ; M: T.k = T.k + j * i; }",
                "for (i = 1; i <= 20; i++) { if (i <= 15) { j = 3; do j++; while (j * .5 < rows(T.y)); } T.k = T.k + j * i; }",
            ],
            [
                "for (i = 1; i <= 20; i++) { T.k = 3; if (mod(i, 2)) goto L; for (; T.k <= length(T.y); T.k = T.k + 1) L: ; T.y[i] = T.y[i] + (i > 5 ? T.k : 1); }",
                "for (i = 1; i <= 20; i++) { T.k = 3; do T.k = T.k + 1; while (T.k <= length(T.y)); T.y[i] = T.y[i] + (i > 5 ? T.k : 1); }",
            ],
        ];
        for [body, meaning] in LOOPS {
            let end_of = |engine, body: &str| {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut host = TestHost::default();
                let own = |of: &str, whole: &str| {
                    let body = body.replace("T.", whole);
                    format!("void {of} {{\nreal scalar i, j, n\nn = 0\n{body}\n}}\n")
                };
                let text = format!(
                    "class C {{\nreal scalar k\nreal colvector y\nvoid run()\n}}\n{}{}c = C(); d = C(); c.k = d.k = 1; c.y = d.y = 1::20\nf(c); d.run()\nst_matrix(\"seen\", (c.k \\ d.k \\ c.y \\ d.y))\n",
                    own("f(class C scalar c)", "c."),
                    own("C::run()", "this."),
                );
                vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                    .unwrap_or_else(|e| panic!("{e}: {text}"));
                host.st_matrix("seen").unwrap().unwrap().as_slice().to_vec()
            };
            let meaning = if meaning.is_empty() { body } else { meaning };
            let tree = end_of(MataEngineMode::Ast, meaning);
            let run = end_of(MataEngineMode::Bytecode, body);
            assert_eq!(tree, run, "{body}");
        }
    }

    /// A cell that got the value of several branches is read again while the next ways meet, or while
    /// a variable changes. That does not change what was read.
    #[test]
    fn a_cell_with_a_value_of_several_branches_is_read_again() {
        const TYPES: &str = "
struct S {
real colvector y
real matrix M
}
struct O {
struct S scalar in
}
class C {
real colvector y
real matrix M
struct S scalar in
real rowvector run()
}
";
        const VALUES: [&str; 3] = [
            "(i > 5 ? a + i : b + i)",
            "(i > 5 && a > 0)",
            "(mod(i, 3) ? x[i] : (i > 9 ? c : T))",
        ];
        const STATEMENTS: [&str; 17] = [
            // The next ways meet.
            "w = T = V; z = z + ((c + 1) + (T + (i > 3 ? 1 : 2)))",
            "w = T = V; w = (c + 1) + (T + (i > 3 && a > 0))",
            "w = T = V; w = (T > 4 ? c : a) - (T - (i > 3 ? b : T))",
            "T = V; w = (c + 1) + (T + (i > 3 ? 1 : 2))",
            "b = T = w = V; w = (w + 1) + (T + (i > 3 ? b : 2)) - (T > 5 || b)",
            // They meet before the cell is read.
            "T = V; w = (c + 1) + (i > 3 ? T : 2)",
            "T = V; w = (c > a ? b : T)",
            "x[i] = T = V; w = (x[i] + 1) + (T + (i > 3 ? x[i] : T))",
            "if ((T = V) > 4) z = z + T; w = c + (T + (i > 3 ? 1 : 2))",
            "if (w = T = V) z = z + T - (i > 7 ? w : T)",
            // A variable changes.
            "w = T = V; w = a + (T + (a = a + 1))",
            "w = T = V; w = a + (T + a++)",
            "w = T = V; w = a + (a = T)",
            "w = T = V; w = T; z = a + (a = w) + T",
            "T = V; w = T + (a = T)",
            // A size is read a second time.
            "T = V; w = rows(x) + x[rows(x)] * T",
            // One pass of 99 leaves the loop before the statement whose subscript changes a variable.
            "T = V; if (mod(i, 99) == 98) x[(c = mod(c, 5) + 1)] = T + (a = T)",
        ];
        // The same cell in a function `f` and in a method.
        const CELLS: [[&str; 2]; 5] = [
            ["y[i]", "y[i]"],
            ["s.y[i]", "this.y[i]"],
            ["o.in.y[i]", "in.y[i]"],
            ["s.M[1, i]", "M[1, i]"],
            ["M[2, i]", "this.in.M[2, i]"],
        ];
        let end_of = |engine, cell: [&str; 2], statement: &str, passes: usize| {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            let body = |of: &str, own: &str, cell: &str| {
                let statement = statement.replace('T', cell);
                format!(
                    "real rowvector {of}(struct S scalar s, struct O scalar o) {{
real scalar i, a, b, c, z, w
real colvector x
{own}
x = mod((1::{passes}) * 7, 20)
a = 3; b = 5; c = 2; z = w = 1
for (i = 1; i <= {passes}; i++) {{
{statement}
z = z * .5 + w
a = mod(a, 50) + (w > 99)
}}
return((a, b, c, z, w, sum(x)))
}}
"
                )
            };
            let text = format!(
                "{TYPES}{}{}
s = S(); o = O(); c = C()
c.y = c.in.y = o.in.y = s.y = J({passes}, 1, 1)
c.M = c.in.M = s.M = J(2, {passes}, 1)
f = f(s, o)
st_matrix(\"seen\", (f, c.run(s, o), sum(s.y), sum(o.in.y), sum(s.M), sum(c.y), sum(c.in.y), sum(c.M), sum(c.in.M)))
",
                body(
                    "f",
                    &format!("real colvector y\nreal matrix M\ny = J({passes}, 1, 1); M = J(2, {passes}, 1)"),
                    cell[0]
                ),
                body("C::run", "", cell[1]),
            );
            vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{e}: {text}"));
            let f = vm.lookup_function_in_scope("f", None).unwrap();
            let methods = vm.bc_method_cache.iter().flatten();
            let methods = methods.filter_map(|(_, _, bytecode)| bytecode.clone());
            let made: Vec<_> = (f.bytecode.clone().into_iter().chain(methods))
                .map(|bytecode| bytecode.number_loops.has_run())
                .collect();
            (host.st_matrix("seen").unwrap().unwrap(), made)
        };
        let mut wrong = Vec::new();
        let mut tried = 0;
        for cell in CELLS {
            for (at, value) in VALUES.into_iter().enumerate() {
                for statement in STATEMENTS {
                    let statement = statement.replace('V', value);
                    for passes in [40, 2600].into_iter().take(if at == 0 { 2 } else { 1 }) {
                        let (plain, _) = end_of(MataEngineMode::Ast, cell, &statement, passes);
                        let (end, made) =
                            end_of(MataEngineMode::Bytecode, cell, &statement, passes);
                        if plain.as_slice() != end.as_slice() || made != [true, true] {
                            wrong.push(format!(
                                "{cell:?}, {passes} passes: {statement}, as numbers: {made:?}"
                            ));
                        }
                        tried += 1;
                    }
                }
            }
        }
        assert_eq!(tried, 5 * 17 * 4);
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A copy is made before each start and changed in the last pass: only there can its members be
    /// variables, and that does not lead to more tries with them.
    #[test]
    fn the_end_of_a_loop_does_not_count_as_a_try_with_members() {
        let text = "
void f(struct S scalar s) {
real scalar i, j, z
struct S scalar t
z = 0
for (j = 1; j <= 400; j++) {
t = s
for (i = 1; i <= 12; i++) {
z = z + i
if (i == 12) t.k = i
}
z = z + t.k
}
st_numscalar(\"z\", z)
}
f(s)
";
        let (mut vm, mut host) = start(MataEngineMode::Bytecode);
        vm.run(&mut host, text.as_bytes(), &RunOptions::abort())
            .unwrap();
        assert_eq!(host.scalars["z"], MataReal::new(36000.0));
        let f = vm.lookup_function_in_scope("f", None).unwrap();
        let loops = &f.bytecode.as_ref().unwrap().number_loops;
        // Of the 4,800 passes, the bytecode makes four of each start and the last one.
        let made = loops.passes_without_members();
        assert!((2700..=2900).contains(&made), "{made}");
        let tries = loops.tries_with_members();
        assert!(tries < 40, "{tries}");
    }
}
