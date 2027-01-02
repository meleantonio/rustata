//! Flat register bytecode VM interpreter.
//!
//! Child module of `vm`: executes [`crate::bytecode::BytecodeFunc`] inside a single flat
//! `while pc < ops.len()` loop with pooled local registers (`regs: Vec<BcReg>`), safe disjoint
//! borrowing for zero-slot `ReadOnly` / `InspectsLvalue` builtin calls (`Arg::ReadOnlyRef`),
//! `Arc<StructLayout>` field inline caches, and a single unwind-safe cleanup path.

use std::sync::Arc;

use crate::ast::{BinaryOp, UnaryOp};
use crate::bytecode::{BcMethodCallInfo, BcOp, BcTransposeReduceKind, BytecodeFunc};
use crate::error::{MataError, MataResult};
use crate::fast_ir::{
    DimSel, assign_elements_dimsel_with_validated_bounds, dim_sel_from_value_fast_with_pool,
    preflight_struct_subassign, select_real_matrix_dimsel_with_validated_bounds,
    select_value_dimsel, select_value_dimsel_with_validated_bounds, view_read_dimsel,
    view_write_dimsel,
};
use crate::host::MataHost;
use crate::shortcuts::{CellAt, CellUse, Leaf, MAX_STEPS, Operand, Step, Work};
use crate::simd_kernels::{FusedStage2Op, SimdBinOp, SimdCmpOp};
use crate::value::{
    MataComplex, MataPointer, MataReal, MataValue, Matrix, RealMatrix, StructLayout, VarSlotId,
    ViewKind, check_virtual_alloc, f64_to_count_usize,
};

use super::calls::CallKit;
use super::{
    Arg, CachedCallee, ExprOrLoc, Loc, MataVm, Node, NodeMut, NominalKind, PathStep, Place,
    RC_POINTER_REQUIRED, RC_VECTOR_REQUIRED, ThisCtx, colon_shape, cond_value, conformability,
    could_grow_at_target, find_attached_member, grow_target, range_indices,
    range_indices_from_value, real_bool, real_required, scalar_binary_real, scalar_required,
    select_value, struct_field, truth, try_range_dim_sel, unary_real, unshared_value,
    walk_mut_node,
};

/// Register cell inside a bytecode frame.
#[derive(Debug)]
pub(crate) enum BcReg {
    Uninit,
    Real(MataReal),
    Value(MataValue),
    Slot(VarSlotId),
}

impl BcReg {
    #[inline]
    pub(super) fn from_value(v: MataValue) -> Self {
        if let MataValue::RealMatrix(ref m) = v
            && let Some(r) = m.as_scalar_copy()
        {
            return Self::Real(r);
        }
        Self::Value(v)
    }

    #[inline]
    fn is_uninit(&self) -> bool {
        matches!(self, Self::Uninit)
    }
}

/// Inline cache entry for `GetFieldLocal` / `GetFieldElemLocal` (keyed by `Arc::ptr_eq`).
#[derive(Debug, Clone, Default)]
pub(super) struct FieldIc {
    pub(super) layout: Option<Arc<StructLayout>>,
    pub(super) field_pos: usize,
}

/// Staged argument on the zero-slot `ReadOnly` / `InspectsLvalue` fast call path.
#[derive(Debug, Clone, Copy)]
enum BcStageArg {
    Local(u16),
    Temp { reg: u16, consume: bool },
}

/// Active call state tracked on `call_stack` between `Call*Begin` and `CallExec`.
enum BcCallFrame {
    FastReadOnly {
        entry: crate::stdlib::BuiltinEntry,
        stage_start: usize,
    },
    PendingUser {
        target: Arc<super::UserFunction>,
    },
    PendingBuiltin {
        entry: crate::stdlib::BuiltinEntry,
        pf_idx: usize,
    },
    PendingCtor {
        name: Arc<str>,
        is_class: bool,
    },
    PendingMethod {
        scope: Option<Arc<str>>,
        class: Arc<str>,
        target: Arc<super::UserFunction>,
        tmp_recv_slot: Option<VarSlotId>,
    },
    /// A function or method that gets its arguments straight into its registers.
    Kit(Box<CallKit>),
}

const MAX_DIM_IDX_POOL_LEN: usize = 2;
const MAX_DIM_IDX_POOL_BYTES: usize = 2 * 1024 * 1024;

#[inline]
fn recycle_dimsel_idx(pool: &mut Vec<Vec<usize>>, sel: DimSel, scratch_budget_bytes: usize) {
    if let DimSel::List(mut buf) = sel {
        let max_bytes = MAX_DIM_IDX_POOL_BYTES.min(scratch_budget_bytes / 32);
        let cap_bytes = buf.capacity().saturating_mul(std::mem::size_of::<usize>());
        let used_bytes: usize = pool
            .iter()
            .map(|b| b.capacity().saturating_mul(std::mem::size_of::<usize>()))
            .sum();
        if pool.len() < MAX_DIM_IDX_POOL_LEN
            && cap_bytes > 0
            && used_bytes.saturating_add(cap_bytes) <= max_bytes
        {
            buf.clear();
            pool.push(buf);
        }
    }
}

/// One step from a variable towards a part of it.
#[derive(Debug, Clone, Copy)]
enum QuickStep {
    /// The member at `pos`, whose name is `field_names[field_idx]` or, if `qualified`, the name
    /// under which a derived class keeps the member of the method's own class.
    Member {
        pos: u32,
        field_idx: u16,
        qualified: bool,
    },
    /// Element of a struct or class matrix.
    Element(u32),
}

/// At most [`MAX_STEPS`] steps, without heap.
#[derive(Debug, Clone, Copy)]
struct QuickPath {
    len: u8,
    steps: [QuickStep; MAX_STEPS],
}

impl QuickPath {
    const EMPTY: Self = Self {
        len: 0,
        steps: [QuickStep::Element(0); MAX_STEPS],
    };

    #[inline]
    fn steps(&self) -> &[QuickStep] {
        &self.steps[..self.len as usize]
    }

    /// `None` if there is no room for one more step.
    #[inline]
    fn push(&mut self, step: QuickStep) -> Option<()> {
        *self.steps.get_mut(self.len as usize)? = step;
        self.len += 1;
        Some(())
    }
}

/// A [`Loc`] of a few steps: members by position instead of by name. The names are compared at each
/// use, so it always denotes what the `Loc` with those names does ([`MataVm::quick_node`],
/// [`MataVm::full_loc`]).
#[derive(Debug, Clone, Copy)]
struct QuickLoc {
    slot: VarSlotId,
    path: QuickPath,
}

impl QuickLoc {
    #[inline]
    fn slot(slot: VarSlotId) -> Self {
        let path = QuickPath::EMPTY;
        Self { slot, path }
    }

    #[inline]
    fn child(mut self, step: QuickStep) -> Option<Self> {
        self.path.push(step)?;
        Some(self)
    }
}

enum BcLoc {
    Quick(QuickLoc),
    Full(Loc),
}

impl From<Loc> for BcLoc {
    #[inline]
    fn from(loc: Loc) -> Self {
        if loc.path.is_empty() {
            Self::Quick(QuickLoc::slot(loc.slot))
        } else {
            Self::Full(loc)
        }
    }
}

/// An [`ExprOrLoc`] on the stack.
enum BcEol {
    At(BcLoc),
    Val(MataValue),
}

impl From<ExprOrLoc> for BcEol {
    #[inline]
    fn from(eol: ExprOrLoc) -> Self {
        match eol {
            ExprOrLoc::Loc(loc) => Self::At(loc.into()),
            ExprOrLoc::Val(v) => Self::Val(v),
        }
    }
}

/// A [`Place`] on the stack.
struct BcPlace {
    at: BcLoc,
    index: Option<super::Selection>,
    validated_dims: (usize, usize),
}

impl BcPlace {
    #[inline]
    fn unindexed(at: BcLoc) -> Self {
        Self {
            at,
            index: None,
            validated_dims: (usize::MAX, usize::MAX),
        }
    }

    /// Row and column of the one element the subscript picks, if it is written as two scalars.
    #[inline]
    fn one_element(&self) -> Option<(usize, usize)> {
        match self.index {
            Some((DimSel::One(row), DimSel::One(col))) => Some((row, col)),
            _ => None,
        }
    }
}

/// Reusable scratch buffers pooled across bytecode calls on `MataVm` to avoid per-call
/// `Vec` allocations AND keep the Rust/WASM stack frame of `exec_bc_function_body` tiny.
#[derive(Default)]
pub(crate) struct BcExecScratch {
    pub(crate) regs: Vec<BcReg>,
    pub(crate) local_birth: Vec<u32>,
    pub(crate) owned_births: Vec<(u32, VarSlotId)>,
    dim_stack: Vec<(DimSel, usize)>,
    pub(super) dim_idx_pool: Vec<Vec<usize>>,
    shape_stack: Vec<(usize, usize)>,
    eol_stack: Vec<BcEol>,
    place_stack: Vec<BcPlace>,
    stage_args: Vec<BcStageArg>,
    call_stack: Vec<BcCallFrame>,
    literals: Vec<SmallMatrix>,
    /// `X = X \ y`, until the instruction that writes `X` ([`MataVm::bc_finish_join`]).
    waiting_join: Option<WaitingJoin>,
}

struct WaitingJoin {
    op: BinaryOp,
    a: MataValue,
    b: MataValue,
}

/// A real matrix of at most four elements, the value of `reg` while a literal is built: the rows of
/// `(r1, c1 \ r2, c2)`, or all of it in `x[|r1, c1 \ r2, c2|]`. No heap: only a finished literal
/// becomes a [`MataValue`], and a range never does.
#[derive(Clone, Copy)]
struct SmallMatrix {
    reg: u16,
    rows: usize,
    cols: usize,
    cells: [MataReal; 4],
}

impl SmallMatrix {
    #[inline]
    fn scalar(x: MataReal) -> Self {
        let mut cells = [MataReal::ZERO; 4];
        cells[0] = x;
        Self {
            reg: 0,
            rows: 1,
            cols: 1,
            cells,
        }
    }

    fn cells(&self) -> &[MataReal] {
        &self.cells[..self.rows * self.cols]
    }

    /// `self , b` (`horizontal`) or `self \ b`, unless that is an error or too large.
    #[inline]
    fn join(&self, b: &Self, horizontal: bool, reg: u16) -> Option<Self> {
        let (conform, rows, cols) = if horizontal {
            (self.rows == b.rows, self.rows, self.cols + b.cols)
        } else {
            (self.cols == b.cols, self.rows + b.rows, self.cols)
        };
        if !conform || rows * cols > 4 {
            return None;
        }
        let mut cells = [MataReal::ZERO; 4];
        for (i, cell) in cells[..rows * cols].iter_mut().enumerate() {
            let (r, c) = (i / cols, i % cols);
            *cell = if r < self.rows && c < self.cols {
                self.cells[r * self.cols + c]
            } else if horizontal {
                b.cells[r * b.cols + c - self.cols]
            } else {
                b.cells[(r - self.rows) * cols + c]
            };
        }
        Some(Self {
            reg,
            rows,
            cols,
            cells,
        })
    }

    fn value(&self) -> MataResult<MataValue> {
        let mut data = crate::value::alloc_elements(self.rows, self.cols)?;
        data.extend_from_slice(self.cells());
        let missing = data.iter().any(|x: &MataReal| x.is_missing());
        RealMatrix::from_certified_vec(self.rows, self.cols, data, missing)
            .map(MataValue::RealMatrix)
    }
}

impl BcExecScratch {
    /// Empty registers for `bf`.
    pub(super) fn for_calls_of(bf: &BytecodeFunc) -> Self {
        let mut scratch = Self::default();
        scratch.make_room(bf);
        scratch
    }

    fn make_room(&mut self, bf: &BytecodeFunc) {
        let (num_locals, num_regs) = (bf.num_locals as usize, bf.num_regs as usize);
        self.local_birth.clear();
        self.local_birth.extend(1..=u32::from(bf.num_params));
        self.local_birth.resize(num_locals, 0);
        if self.regs.len() < num_regs {
            self.regs.resize_with(num_regs, || BcReg::Uninit);
        }
    }

    /// The instructions go on with what the next argument of `kit` needs.
    pub(super) fn wait_with(&mut self, kit: Box<CallKit>) {
        self.call_stack.push(BcCallFrame::Kit(kit));
    }

    #[inline]
    fn take_literal(&mut self, reg: u16) -> Option<SmallMatrix> {
        self.literals.pop_if(|l| l.reg == reg)
    }

    /// Put the literals that are being built into their registers.
    fn spill_literals(&mut self) -> MataResult<()> {
        while let Some(l) = self.literals.pop() {
            self.regs[l.reg as usize] = BcReg::Value(l.value()?);
        }
        Ok(())
    }
}

/// Whether the value that the instruction before `pc` puts in `value` becomes a whole variable, member
/// or `*p`, and what comes before that only finds the place: it changes nothing, and nobody sees
/// `value` or the old value of the place meanwhile.
fn goes_to_a_place(bf: &BytecodeFunc, regs: &[BcReg], pc: usize, value: u16) -> bool {
    for op in &bf.ops[pc..] {
        return match *op {
            BcOp::PlacePushLocal { .. }
            | BcOp::PlacePushDeref { .. }
            | BcOp::PlacePushArrow { .. }
            | BcOp::PlaceStepField { .. }
            | BcOp::PlacePushShape
            | BcOp::PlaceStepIndex
            | BcOp::PushLocalShape { .. }
            | BcOp::RequireVectorShape
            | BcOp::DimSelAll
            | BcOp::DimSelReg { .. }
            | BcOp::DimSelRange { .. }
            | BcOp::IndexLocalRead { .. }
            | BcOp::LoadReal { .. } => continue,
            BcOp::StoreLocal {
                local,
                src,
                consume_src: true,
                expr_dst: None,
                ..
            } => src == value && matches!(regs[local as usize], BcReg::Slot(_)),
            BcOp::SetFieldLocal {
                src,
                consume_src: true,
                expr_dst: None,
                ..
            }
            | BcOp::PlaceWritePop {
                src,
                consume_src: true,
                expr_dst: None,
                keep_place: false,
                ..
            } => src == value,
            _ => false,
        };
    }
    false
}

/// The evaluated corners of a range subscript.
enum RangeOperand {
    Literal(SmallMatrix),
    Value(MataValue),
}

impl RangeOperand {
    fn indices(&self, shape: (usize, usize)) -> MataResult<super::Selection> {
        match self {
            Self::Literal(l) => range_indices(l.cells(), (l.rows, l.cols), shape),
            Self::Value(v) => range_indices_from_value(v, shape),
        }
    }
}

/// The value of a staged argument (`None`: unused place) and whether it is an expression.
#[inline]
fn staged_reg<'a>(regs: &'a [BcReg], staged: Option<&BcStageArg>) -> (&'a BcReg, bool) {
    match staged {
        Some(&BcStageArg::Local(r)) => (&regs[r as usize], false),
        Some(&BcStageArg::Temp { reg, .. }) => (&regs[reg as usize], true),
        None => (&BcReg::Uninit, true),
    }
}

#[inline]
fn staged_real(vm: &MataVm, regs: &[BcReg], staged: &BcStageArg) -> Option<MataReal> {
    let (BcStageArg::Local(reg) | BcStageArg::Temp { reg, .. }) = *staged;
    vm.bc_reg_as_real(regs, reg)
}

#[inline]
fn staged_scalar(reg: &BcReg) -> MataValue {
    match reg {
        BcReg::Real(r) => MataValue::RealMatrix(Matrix::scalar(*r)),
        _ => MataValue::Void,
    }
}

#[inline]
fn staged_arg<'a>((reg, fleeting): (&'a BcReg, bool), scalar: &'a MataValue) -> Arg<'a> {
    let value = match reg {
        BcReg::Slot(id) => return Arg::Slot(*id),
        BcReg::Value(v) => v,
        _ => scalar,
    };
    Arg::ReadOnlyRef { value, fleeting }
}

/// Call a built-in that only reads its arguments, straight from the registers.
#[inline]
fn exec_fast_readonly_call(
    vm: &mut MataVm,
    host: &mut dyn MataHost,
    entry: crate::stdlib::BuiltinEntry,
    regs: &[BcReg],
    staged: &[BcStageArg],
) -> MataResult<MataValue> {
    if staged
        .iter()
        .any(|s| staged_reg(regs, Some(s)).0.is_uninit())
    {
        return Err(MataError::Internal(
            "BcStageArg referenced BcReg::Uninit after touch".into(),
        ));
    }
    if let (Some(x), y, None) = (staged.first(), staged.get(1), staged.get(2))
        && let Some(of_reals) = entry.of_scalars(y.is_some())
        && let Some(x) = staged_real(vm, regs, x)
        && let y_real = y.and_then(|y| staged_real(vm, regs, y))
        && y.is_some() == y_real.is_some()
    {
        let value = of_reals.call(x, y_real);
        if host.is_interrupted() {
            return Err(MataError::Interrupted);
        }
        vm.trace_builtin_call(host, entry.id, entry.name);
        return Ok(MataValue::RealMatrix(Matrix::scalar(value)));
    }
    match staged.len() {
        0..=2 => exec_readonly_call_n::<2>(vm, host, entry, regs, staged),
        3..=8 => exec_readonly_call_n::<8>(vm, host, entry, regs, staged),
        _ => {
            let get = |s| staged_reg(regs, Some(s));
            let scalars: Vec<MataValue> = staged.iter().map(|s| staged_scalar(get(s).0)).collect();
            let args = staged.iter().zip(&scalars);
            let bound: Vec<Arg<'_>> = args.map(|(s, v)| staged_arg(get(s), v)).collect();
            crate::stdlib::call_builtin_entry(vm, host, entry, &bound)
        }
    }
}

/// Out-of-line so that the argument arrays never bloat the stack frame of `exec_bc_loop`
/// (preserving WASM depth-200 recursion headroom).
#[inline(never)]
fn exec_readonly_call_n<const N: usize>(
    vm: &mut MataVm,
    host: &mut dyn MataHost,
    entry: crate::stdlib::BuiltinEntry,
    regs: &[BcReg],
    staged: &[BcStageArg],
) -> MataResult<MataValue> {
    let get = |i| staged_reg(regs, staged.get(i));
    let scalars: [MataValue; N] = std::array::from_fn(|i| staged_scalar(get(i).0));
    let bound: [Arg<'_>; N] = std::array::from_fn(|i| staged_arg(get(i), &scalars[i]));
    crate::stdlib::call_builtin_entry(vm, host, entry, &bound[..staged.len()])
}

/// Core helpers used inside `MataVm::exec_bc_function_body`:
/// - `bc_is_scalar_class(vm, v)`: tag check for scalar class instances (user-defined or built-in).
/// - `bc_promote_local(vm, regs, local_birth, owned_births, next_birth, local, create_if_uninit)`:
///   if `regs[local]` is already `BcReg::Slot(id)` returns `Ok(id)`; if `Uninit` and `!create_if_uninit`
///   returns `Err(not_found(name))`; else allocates a slot in `vm.slots`, records `(birth, id)` in
///   `owned_births`, pushes `id` into `vm.frames.last_mut().owned`, replaces `regs[local]` with
///   `BcReg::Slot(id)`, and returns `Ok(id)`.
/// - `bc_write_local(vm, regs, local_birth, owned_births, next_birth, local, val)`:
///   coerces `Void -> 0x0`; if `regs[local]` is `BcReg::Slot(id)`, calls `vm.write_local_slot(id, val)`;
///   else if `val` is a scalar class instance, promotes to `BcReg::Slot(id)`; else assigns `birth_seq`
///   if transitioning `Uninit -> init` and stores `BcReg::from_value(val)` in `regs[local]`.
/// - `bc_take_or_clone_value(vm, host, regs, reg, consume, local_names)`:
///   - `BcReg::Real(r)` => `MataValue::RealMatrix(Matrix::scalar(r))` (if `consume && reg >= num_locals`, clears to `Uninit`);
///   - `BcReg::Value(_)` => if `consume` takes ownership via `std::mem::replace(&mut regs[reg], BcReg::Uninit)`
///     (preserving `Arc::strong_count == 1` for zero-clone CoW in-place SIMD ops!), else materializes/clones;
///   - `BcReg::Slot(id)` => NEVER moves or clears the slot; reads via `vm.loc_value(host, &Loc::slot(id))` (or materialized `slots.get(id)`);
///   - `BcReg::Uninit` => `Ok(MataValue::default())` (`0 x 0` real) for function locals
///     (`reg < bf.num_locals`), or `Err(Internal)` for temporary registers.
/// - On exit (normal `Return` OR `Err` unwind):
///   1. Unwind any active `BcCallFrame` entries on `call_stack` (`Pending*` calls `vm.discard_pending_arg_frame()`,
///      `PendingMethod` also frees `tmp_recv_slot` if unpinned).
///   2. If `!vm.methods.is_empty() && owned_births.len() > 1`, reorder promoted local IDs inside
///      `vm.frames.last_mut().owned` by ascending `birth_seq` so `call_user`'s epilogue invokes
///      `destroy_instance()` in 100% identical creation order to AST/Fast.
///   3. Clear & return `BcExecScratch` to `vm.bc_scratch_pool` so `regs` capacity is recycled cleanly.
#[inline]
pub(super) fn bc_is_scalar_class(_vm: &MataVm, v: &MataValue) -> bool {
    matches!(v, MataValue::Struct(m) if m.is_scalar() && m.as_slice()[0].is_class())
}

impl MataVm {
    /// Execute a compiled [`BytecodeFunc`] inside a single flat `while pc < ops.len()` loop.
    ///
    /// Called by `call_user` after parameter binding:
    /// - `scratch.regs` holds bound parameter `BcReg`s for `0..bf.num_params`;
    /// - `scratch.owned_births` already holds `(i as u32 + 1, id)` for every `frame.owned`
    ///   parameter slot allocated during binding (so `destroy()` runs in exact AST/Fast order);
    /// - `frame.local_slots` already holds every bound `Arg::Slot(id)` parameter so
    ///   `gc_detached_ptr_slots` keeps caller slots reachable during bytecode execution.
    pub(super) fn exec_bc_function_body(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        mut scratch: Box<BcExecScratch>,
    ) -> MataResult<MataValue> {
        // Ensure scratch buffers match this function's register & local count.
        // Preserve `scratch.owned_births` populated during `call_user` parameter binding!
        scratch.make_room(bf);
        let res = self.bc_run(host, fn_id, bf, &mut scratch);
        scratch.regs.clear();
        if self.bc_scratch_pool.len() < 16 {
            self.bc_scratch_pool.push(scratch);
        }
        res
    }

    /// Runs `bf`, whose parameters are in the first registers of `scratch`, which had
    /// [`BcExecScratch::make_room`]. All else in `scratch` is empty before and after that, and the
    /// registers are `Uninit` afterwards.
    pub(super) fn bc_run(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        scratch: &mut BcExecScratch,
    ) -> MataResult<MataValue> {
        let num_params = bf.num_params as usize;
        let mut next_birth = u32::from(bf.num_params) + 1;

        // Class-method prologue: bind synthetic `this_local` and bare static member slots
        // directly into `regs` (NOT into `frame.owned` or `frame.local_slots`).
        let mut init_err = None;
        if let Some(this_local) = bf.this_local
            && let Some(slot) = self.this_ctx().map(|ctx| ctx.loc.slot)
        {
            scratch.regs[this_local as usize] = BcReg::Slot(slot);
        }
        if bf.this_local.is_some()
            && !bf.static_field_locals.is_empty()
            && let Some(ctx) = self.this_ctx().cloned()
        {
            for &(local, ref name) in &bf.static_field_locals {
                match self.resolve_this_static_slot(&ctx, name.as_ref()) {
                    Ok(Some(sid)) => {
                        scratch.regs[local as usize] = BcReg::Slot(sid);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        init_err = Some(e);
                        break;
                    }
                }
            }
        }

        let res = match init_err {
            Some(e) => Err(e),
            None => self.exec_bc_loop::<false>(
                host,
                fn_id,
                bf,
                scratch,
                &mut next_birth,
                0,
                bf.ops.len(),
                None,
            ),
        };

        // Single centralized unwind/cleanup epilogue for `call_stack` & creation-order `destroy()`.
        while let Some(cf) = scratch.call_stack.pop() {
            match cf {
                BcCallFrame::FastReadOnly { .. } | BcCallFrame::Kit(_) => {}
                BcCallFrame::PendingUser { .. }
                | BcCallFrame::PendingBuiltin { .. }
                | BcCallFrame::PendingCtor { .. } => {
                    self.discard_pending_arg_frame();
                }
                BcCallFrame::PendingMethod { tmp_recv_slot, .. } => {
                    self.discard_pending_arg_frame();
                    if let Some(id) = tmp_recv_slot
                        && (self.pinned.is_empty() || !self.pinned.contains(&id))
                    {
                        let _ = self.free_raw_slot(id);
                    }
                }
            }
        }
        // Reorder promoted local slots in `frame.owned` by ascending `birth_seq` if class methods
        // exist so `call_user`'s epilogue runs `destroy_instance()` in exact AST/Fast creation
        // order. Done completely in-place with zero heap allocations so OOM unwinds cannot fail.
        if self.has_any_methods() && scratch.owned_births.len() > 1 {
            scratch.owned_births.sort_unstable_by_key(|&(b, _)| b);
            if let Some(frame) = self.frames.last_mut() {
                let mut next_idx = 0usize;
                for slot in &mut frame.owned {
                    if scratch.owned_births.iter().any(|&(_, id)| id == *slot) {
                        *slot = scratch.owned_births[next_idx].1;
                        next_idx += 1;
                    }
                }
            }
        }
        for reg in &mut scratch.regs {
            match reg {
                BcReg::Uninit => {}
                BcReg::Value(_) => {
                    let old = std::mem::replace(reg, BcReg::Uninit);
                    self.bc_recycle_reg(old);
                }
                BcReg::Real(_) | BcReg::Slot(_) => *reg = BcReg::Uninit,
            }
        }
        scratch.local_birth[num_params..].fill(0);
        scratch.owned_births.clear();
        scratch.dim_stack.clear();
        if res.as_ref().is_err_and(|e| e.stata_rc() == 3900) {
            scratch.dim_idx_pool.clear();
        }
        scratch.shape_stack.clear();
        scratch.eol_stack.clear();
        scratch.place_stack.clear();
        scratch.stage_args.clear();
        scratch.call_stack.clear();
        scratch.literals.clear();
        scratch.waiting_join = None;
        res
    }

    #[inline]
    pub(super) fn bc_promote_local(
        &mut self,
        sc: &mut BcExecScratch,
        next_birth: &mut u32,
        _bf: &BytecodeFunc,
        local: u16,
        _create_if_uninit: bool,
    ) -> MataResult<VarSlotId> {
        let li = local as usize;
        if let BcReg::Slot(id) = &sc.regs[li] {
            return Ok(*id);
        }
        let val = match std::mem::replace(&mut sc.regs[li], BcReg::Uninit) {
            BcReg::Uninit => MataValue::default(),
            BcReg::Real(r) => MataValue::RealMatrix(Matrix::scalar(r)),
            BcReg::Value(v) => v,
            BcReg::Slot(_) => unreachable!(),
        };
        let id = self.slots.alloc(val)?;
        if sc.local_birth[li] == 0 {
            sc.local_birth[li] = *next_birth;
            *next_birth = next_birth.saturating_add(1);
        }
        sc.owned_births.push((sc.local_birth[li], id));
        if let Some(frame) = self.frames.last_mut() {
            if li < frame.local_slots.len() {
                frame.local_slots[li] = Some(id);
            }
            frame.owned.push(id);
        }
        sc.regs[li] = BcReg::Slot(id);
        Ok(id)
    }

    #[inline]
    pub(crate) fn bc_write_local(
        &mut self,
        regs: &mut [BcReg],
        local_birth: &mut [u32],
        owned_births: &mut Vec<(u32, VarSlotId)>,
        next_birth: &mut u32,
        local: u16,
        v: MataValue,
    ) -> MataResult<()> {
        let mut v = match v {
            MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
            other => other,
        };
        let li = local as usize;
        if let BcReg::Slot(id) = regs[li] {
            return self.write_local_slot(id, v);
        }
        if !matches!(
            (&regs[li], &v),
            (BcReg::Value(MataValue::Struct(old)), MataValue::Struct(new))
                if old.same_struct_storage(new)
        ) {
            self.prepare_struct_copy(&mut v)?;
        }
        if local_birth[li] == 0 {
            local_birth[li] = *next_birth;
            *next_birth = next_birth.saturating_add(1);
        }
        if bc_is_scalar_class(self, &v) {
            let id = self.slots.alloc(v)?;
            owned_births.push((local_birth[li], id));
            if let Some(frame) = self.frames.last_mut() {
                if li < frame.local_slots.len() {
                    frame.local_slots[li] = Some(id);
                }
                frame.owned.push(id);
            }
            let old = std::mem::replace(&mut regs[li], BcReg::Slot(id));
            self.bc_recycle_reg(old);
            return Ok(());
        }
        let old = std::mem::replace(&mut regs[li], BcReg::from_value(v));
        self.bc_recycle_reg(old);
        Ok(())
    }

    /// Prepare the value of the class variable `from` for the class variable `target`.
    #[inline(never)]
    fn bc_copy_class(
        &mut self,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        value: u16,
        from: u16,
        target: u16,
    ) -> MataResult<()> {
        let BcReg::Value(v) = &mut sc.regs[value as usize] else {
            return Ok(());
        };
        let v = std::mem::take(v);
        let name = |local: u16| bf.local_names[local as usize].as_ref();
        let is_class = self
            .static_nominal_of_ident(name(from), self.current_scope())
            .is_some_and(|n| n.kind == NominalKind::Class && n.ptr_depth == 0);
        let v = if is_class {
            self.slice_to_class_of(name(target), v)?
        } else {
            v
        };
        if self.has_live_member_refs()
            && let BcReg::Slot(id) = sc.regs[target as usize]
        {
            self.renew_class_instances(&Loc::slot(id), &v)?;
        }
        sc.regs[value as usize] = BcReg::Value(v);
        Ok(())
    }

    #[inline]
    pub(crate) fn bc_recycle_reg(&mut self, reg: BcReg) {
        if let BcReg::Value(MataValue::RealMatrix(m)) = reg {
            self.recycle_real_matrix_bounded(m);
        }
    }

    /// Pre-validate & detach a live-out private value on the parent VM BEFORE mutating any parent
    /// registers for an iteration.
    ///
    /// Returns:
    /// - `Ok(true)`: target register & value are prepared so [`Self::bc_write_prepared_live_out`]
    ///   is infallible (zero allocation, zero error).
    /// - `Ok(false)`: target slot holds a struct/attached-member or value is a scalar class
    ///   (caller falls back cleanly to serial before mutating any parent register).
    /// - `Err(e)`: fallible struct-shell detachment failed (e.g. `r(3900)` OOM); caller falls back
    ///   to serial cleanly with zero partial mutation.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn bc_prepare_live_out(
        &self,
        reg: &BcReg,
        value: &mut MataValue,
    ) -> MataResult<bool> {
        if bc_is_scalar_class(self, value) {
            return Ok(false);
        }
        if let BcReg::Slot(id) = *reg {
            if self.attached_member_loc(id).is_some() {
                return Ok(false);
            }
            match self.slots.get(id) {
                Ok(MataValue::Struct(_)) | Err(_) => return Ok(false),
                Ok(_) => {}
            }
        }
        self.prepare_struct_copy(value)?;
        Ok(true)
    }

    /// Infallibly write a pre-prepared live-out value into `regs[local]` (or its non-struct,
    /// non-attached-member formal `BcReg::Slot`) after [`Self::bc_prepare_live_out`] returned
    /// `Ok(true)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn bc_write_prepared_live_out(
        &mut self,
        regs: &mut [BcReg],
        local_birth: &mut [u32],
        next_birth: &mut u32,
        local: u16,
        v: MataValue,
    ) {
        let li = local as usize;
        if let BcReg::Slot(id) = regs[li] {
            let _ = self.slots.set(id, v);
            return;
        }
        if local_birth[li] == 0 {
            local_birth[li] = *next_birth;
            *next_birth = next_birth.saturating_add(1);
        }
        let old = std::mem::replace(&mut regs[li], BcReg::from_value(v));
        self.bc_recycle_reg(old);
    }

    /// Execute ONE pilot iteration `[body_pc, latch_pc)` directly on the parent VM with nested
    /// `TryParallelFor` suppressed, preserving 100% serial semantics, RNG, and trace order.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_bc_serial_pilot(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        next_birth: &mut u32,
        body_pc: usize,
        latch_pc: usize,
    ) -> MataResult<()> {
        let prev_suppress = self.suppress_parallel_dispatch;
        self.suppress_parallel_dispatch = true;
        let res =
            self.exec_bc_loop::<false>(host, fn_id, bf, sc, next_birth, body_pc, latch_pc, None);
        self.suppress_parallel_dispatch = prev_suppress;
        res.map(|_| ())
    }

    /// Execute ONE iteration `[body_pc, latch_pc)` of an auto-parallel `for` loop on an isolated
    /// worker VM, capturing disjoint writes, ordered reduction deltas, and live-out
    /// private values, and reclaiming all temporary worker slots on both normal exit and error.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_bc_parallel_iter(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        body_pc: usize,
        latch_pc: usize,
        live_out_privates: &[u16],
        capture: &mut crate::parallel::ParallelIterCapture<'_>,
    ) -> MataResult<Vec<(u16, MataValue)>> {
        let num_locals = bf.num_locals as usize;
        let num_regs = bf.num_regs as usize;
        sc.local_birth.fill(0);
        if sc.local_birth.len() < num_locals {
            sc.local_birth.resize(num_locals, 0);
        }
        sc.owned_births.clear();
        sc.dim_stack.clear();
        sc.shape_stack.clear();
        sc.eol_stack.clear();
        sc.place_stack.clear();
        sc.literals.clear();
        sc.waiting_join = None;
        sc.stage_args.clear();
        sc.call_stack.clear();
        if sc.regs.len() < num_regs {
            sc.regs.resize_with(num_regs, || BcReg::Uninit);
        }
        let mut next_birth: u32 = 1;

        let res = self.exec_bc_loop::<true>(
            host,
            fn_id,
            bf,
            sc,
            &mut next_birth,
            body_pc,
            latch_pc,
            Some(capture),
        );

        let final_res = match res {
            Ok(_) => {
                if !live_out_privates.is_empty() {
                    match capture.try_alloc_live_outs(live_out_privates.len()) {
                        Ok(mut live_outs) => {
                            let mut read_err = None;
                            for &l in live_out_privates {
                                match self.bc_read_reg_value(host, &mut sc.regs, bf, l, true) {
                                    Ok(v) => {
                                        if let Err(e) = capture.charge_live_out_value(&v) {
                                            read_err = Some(e);
                                            break;
                                        }
                                        live_outs.push((l, v));
                                    }
                                    Err(e) => {
                                        read_err = Some(e);
                                        break;
                                    }
                                }
                            }
                            match read_err {
                                Some(e) => Err(e),
                                None => Ok(live_outs),
                            }
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(Vec::new())
                }
            }
            Err(e) => Err(e),
        };

        // Centralized worker-iteration unwind & slot/scratch reclamation.
        while let Some(cf) = sc.call_stack.pop() {
            match cf {
                BcCallFrame::FastReadOnly { .. } | BcCallFrame::Kit(_) => {}
                BcCallFrame::PendingUser { .. }
                | BcCallFrame::PendingBuiltin { .. }
                | BcCallFrame::PendingCtor { .. } => {
                    self.discard_pending_arg_frame();
                }
                BcCallFrame::PendingMethod { tmp_recv_slot, .. } => {
                    self.discard_pending_arg_frame();
                    if let Some(id) = tmp_recv_slot
                        && (self.pinned.is_empty() || !self.pinned.contains(&id))
                    {
                        let _ = self.free_raw_slot(id);
                    }
                }
            }
        }
        for reg in sc.regs.iter_mut() {
            let old = std::mem::replace(reg, BcReg::Uninit);
            self.bc_recycle_reg(old);
        }
        sc.local_birth.fill(0);
        sc.owned_births.clear();
        sc.dim_stack.clear();
        if final_res.as_ref().is_err_and(|e| e.stata_rc() == 3900) {
            sc.dim_idx_pool.clear();
        }
        sc.shape_stack.clear();
        sc.eol_stack.clear();
        sc.place_stack.clear();
        sc.literals.clear();
        sc.waiting_join = None;
        sc.stage_args.clear();
        self.reclaim_parallel_worker_slots();
        final_res
    }

    #[inline]
    fn bc_read_reg_value(
        &mut self,
        host: &mut dyn MataHost,
        regs: &mut [BcReg],
        bf: &BytecodeFunc,
        reg: u16,
        consume: bool,
    ) -> MataResult<MataValue> {
        let ri = reg as usize;
        match &regs[ri] {
            BcReg::Uninit => {
                if ri < bf.num_locals as usize {
                    Ok(MataValue::default())
                } else {
                    Err(MataError::Internal(format!(
                        "uninitialized temp register r{reg}"
                    )))
                }
            }
            BcReg::Real(r) => {
                let r = *r;
                if consume && ri >= bf.num_locals as usize {
                    regs[ri] = BcReg::Uninit;
                }
                Ok(MataValue::RealMatrix(Matrix::scalar(r)))
            }
            BcReg::Value(_) => {
                let can_move = consume
                    && (ri >= bf.num_locals as usize
                        || matches!(
                            &regs[ri],
                            BcReg::Value(
                                MataValue::RealMatrix(_)
                                    | MataValue::ComplexMatrix(_)
                                    | MataValue::StringMatrix(_)
                            )
                        ));
                if can_move {
                    let BcReg::Value(v) = std::mem::replace(&mut regs[ri], BcReg::Uninit) else {
                        unreachable!()
                    };
                    if matches!(v, MataValue::View(_)) {
                        Ok(Self::materialize(host, &v)?.into_owned())
                    } else {
                        Ok(v)
                    }
                } else {
                    let BcReg::Value(v) = &regs[ri] else {
                        unreachable!()
                    };
                    Ok(Self::materialize(host, v)?.into_owned())
                }
            }
            BcReg::Slot(id) => {
                let id = *id;
                if self.attached_member_loc(id).is_some() {
                    self.loc_value(host, &Loc::slot(id))
                } else {
                    Ok(Self::materialize(host, self.slots.get(id)?)?.into_owned())
                }
            }
        }
    }

    /// `lhs , rhs` or `lhs \ rhs`, the [`BcOp::Binary`] at `pc`. Out-of-line: a join is rare
    /// beside arithmetic, and this keeps it out of the way of the loop.
    #[inline(never)]
    fn bc_join(
        &mut self,
        host: &mut dyn MataHost,
        sc: &mut BcExecScratch,
        bf: &BytecodeFunc,
        pc: usize,
    ) -> MataResult<()> {
        let BcOp::Binary {
            dst,
            op,
            lhs,
            rhs,
            consume_lhs,
            consume_rhs,
        } = bf.ops[pc]
        else {
            unreachable!("a join is a binary operation")
        };
        let (b, a) = (sc.take_literal(rhs), sc.take_literal(lhs));
        let matrix = |reg: u16| matches!(&sc.regs[reg as usize], BcReg::Value(MataValue::RealMatrix(m)) if m.len() != 1);
        let small = |kept: Option<SmallMatrix>, reg| {
            kept.or_else(|| self.bc_reg_as_real(&sc.regs, reg).map(SmallMatrix::scalar))
        };
        if (a.is_some() || !matrix(lhs))
            && (b.is_some() || !matrix(rhs))
            && let Some(y) = small(b, rhs)
            && let Some(x) = small(a, lhs)
            && let Some(joined) = x.join(&y, op == BinaryOp::ColJoin, dst)
        {
            if bf.keeps_literal(pc) {
                sc.literals.push(joined);
            } else {
                sc.regs[dst as usize] = BcReg::Value(joined.value()?);
            }
            return Ok(());
        }
        for literal in [a, b].into_iter().flatten() {
            sc.regs[literal.reg as usize] = BcReg::Value(literal.value()?);
        }
        let av = self.bc_read_reg_value(host, &mut sc.regs, bf, lhs, consume_lhs && lhs != rhs)?;
        let bv = self.bc_read_reg_value(host, &mut sc.regs, bf, rhs, consume_rhs)?;
        // `x = x \ f(y)`: `av` is the copy that kept `x` as it was before `f()`. The result
        // replaces `x` next, so let go of `x` here, and `av` can grow in place. After an error the
        // function ends, and nobody else sees a register.
        if let Some(&BcOp::StoreLocal { local, src, .. }) = bf.ops.get(pc + 1)
            && src == dst
            && let BcReg::Value(old) = &sc.regs[local as usize]
            && match old {
                MataValue::RealMatrix(_)
                | MataValue::StringMatrix(_)
                | MataValue::ComplexMatrix(_)
                | MataValue::Pointer(_) => true,
                MataValue::Struct(_) => !self.has_live_member_refs(),
                _ => false,
            }
        {
            let old = std::mem::replace(&mut sc.regs[local as usize], BcReg::Uninit);
            self.bc_recycle_reg(old);
        }
        // Others can see a member, `*p` or an argument. It lets go of its value only when it gets the
        // new one.
        if !self.in_parallel_worker
            && could_grow_at_target(&av, &bv, op == BinaryOp::ColJoin)
            && goes_to_a_place(bf, &sc.regs, pc + 1, dst)
        {
            sc.regs[dst as usize] = BcReg::Uninit;
            sc.waiting_join = Some(WaitingJoin { op, a: av, b: bv });
            return Ok(());
        }
        let out = self.eval_join(op, av, bv)?;
        sc.regs[dst as usize] = BcReg::from_value(out);
        Ok(())
    }

    /// Do the join that waits for the write at `pc`. `true`: the target has grown in place, and nothing
    /// is left to write. Otherwise the result is in the register that the instruction reads.
    #[inline(never)]
    fn bc_finish_join(
        &mut self,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        pc: usize,
    ) -> MataResult<bool> {
        let Some(WaitingJoin { op, a, b }) = sc.waiting_join.take() else {
            return Ok(false);
        };
        // `None` where the target is no location, or an error, which then comes from the write
        let (result, target) = match bf.ops[pc] {
            BcOp::StoreLocal { local, src, .. } => match sc.regs[local as usize] {
                BcReg::Slot(id) => (src, Some(Loc::slot(id))),
                _ => (src, None),
            },
            BcOp::SetFieldLocal {
                local,
                field_idx,
                src,
                ..
            } => {
                let field = bf.field_names[field_idx as usize].as_ref();
                let target = match sc.regs[local as usize] {
                    BcReg::Slot(id) => match bf.bare_this_field_shadow(field_idx) {
                        Some(shadow) => self.bc_bare_this_field_loc(Loc::slot(id), field, shadow),
                        None => self.member_loc(Loc::slot(id), field),
                    }
                    .ok(),
                    _ => None,
                };
                (src, target)
            }
            BcOp::PlaceWritePop { src, .. } => {
                let place = sc.place_stack.last().expect("balanced place_stack");
                let target = place.index.is_none().then(|| match &place.at {
                    BcLoc::Quick(quick) => Self::full_loc(bf, BcLoc::Quick(*quick)),
                    BcLoc::Full(loc) => loc.clone(),
                });
                (src, target)
            }
            _ => unreachable!("a join waits for a write"),
        };
        let grown = if let Some(loc) = target {
            self.grow_at(&loc, op, a, b)?
        } else if let BcOp::SetFieldLocal {
            local, field_idx, ..
        } = bf.ops[pc]
            && let BcReg::Value(root) = &mut sc.regs[local as usize]
            && matches!(&*root, MataValue::Struct(m) if m.as_slice().first().is_some_and(|s| !s.is_class()))
            && (!matches!(a, MataValue::Struct(_)) || !self.has_live_member_refs())
            && let field = PathStep::Field(Arc::clone(&bf.field_names[field_idx as usize]))
            && let Some(x) = unshared_value(root, &[field])
        {
            grow_target(x, a, b, op == BinaryOp::ColJoin)?
        } else {
            Err((a, b))
        };
        let Err((a, b)) = grown else {
            if matches!(bf.ops[pc], BcOp::PlaceWritePop { .. }) {
                sc.place_stack.pop();
            }
            return Ok(true);
        };
        let out = self.eval_join(op, a, b)?;
        sc.regs[result as usize] = BcReg::from_value(out);
        Ok(false)
    }

    #[inline]
    fn bc_range_operand(
        &mut self,
        host: &mut dyn MataHost,
        sc: &mut BcExecScratch,
        bf: &BytecodeFunc,
        range: u16,
        consume: bool,
    ) -> MataResult<RangeOperand> {
        if let Some(l) = sc.take_literal(range) {
            return Ok(RangeOperand::Literal(l));
        }
        self.bc_read_reg_value(host, &mut sc.regs, bf, range, consume)
            .map(RangeOperand::Value)
    }

    /// `f(s[i])`, where the location `base` holds structs. Black-box Stata 19.5: `f()` gets the element
    /// by reference, and a selection of several elements as a copy, in `dst`. Returns the instruction to
    /// go on with: `after` if the element was pushed, and otherwise the one after `pc`.
    fn bc_push_element(
        &mut self,
        host: &mut dyn MataHost,
        sc: &mut BcExecScratch,
        (pc, after, dst): (usize, usize, u16),
        base: Loc,
        (rows, rows_val): (DimSel, usize),
        (cols, cols_val): (DimSel, usize),
    ) -> MataResult<usize> {
        let picked = self.resolve_index_at_loc_with_validated_bounds(
            host, base, &rows, rows_val, &cols, cols_val,
        )?;
        recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
        recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
        let value = match (picked, sc.call_stack.last()) {
            // A built-in that only reads
            (ExprOrLoc::Loc(loc), Some(BcCallFrame::FastReadOnly { entry, stage_start })) => {
                match self.loc_node(&loc)? {
                    Node::Elem(s) => {
                        Self::element_copy(entry, sc.stage_args.len() - stage_start, s)?
                    }
                    Node::Value(v) => v.clone(),
                }
            }
            (ExprOrLoc::Loc(loc), Some(BcCallFrame::PendingCtor { .. })) => {
                self.loc_value(host, &loc)?
            }
            (ExprOrLoc::Loc(loc), _) => {
                self.bc_without_kit(sc)?;
                self.push_pending_loc_arg(loc)?;
                return Ok(after);
            }
            (ExprOrLoc::Val(v), _) => v,
        };
        sc.regs[dst as usize] = BcReg::from_value(value);
        Ok(pc + 1)
    }

    /// If a kit has the arguments of the innermost call so far, `call_user` is to make that call.
    #[inline]
    fn bc_without_kit(&mut self, sc: &mut BcExecScratch) -> MataResult<()> {
        if let Some(BcCallFrame::Kit(_)) = sc.call_stack.last()
            && let Some(BcCallFrame::Kit(kit)) = sc.call_stack.pop()
        {
            let (target, class) = self.unpack_kit(kit)?;
            sc.call_stack.push(match class {
                Some((scope, class)) => BcCallFrame::PendingMethod {
                    scope,
                    class,
                    target,
                    tmp_recv_slot: None,
                },
                None => BcCallFrame::PendingUser { target },
            });
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn bc_reg_as_real(&self, regs: &[BcReg], reg: u16) -> Option<MataReal> {
        match &regs[reg as usize] {
            BcReg::Real(r) => Some(*r),
            BcReg::Slot(id) => self.bc_slot_as_real(*id),
            _ => None,
        }
    }

    /// The number in a variable that is a real scalar.
    #[inline]
    pub(super) fn bc_slot_as_real(&self, id: VarSlotId) -> Option<MataReal> {
        if self.attached_member_loc(id).is_some() {
            return None;
        }
        match self.slots.get(id) {
            Ok(MataValue::RealMatrix(m)) => m.as_scalar_copy(),
            _ => None,
        }
    }

    #[inline]
    fn bc_reg_real_matrix_ref<'a>(
        slots: &'a crate::value::SlotStore,
        active_member_args: usize,
        frames: &[Box<super::Frame>],
        suspended_frames: &[super::Frames],
        regs: &'a [BcReg],
        reg: u16,
    ) -> Option<&'a RealMatrix> {
        match &regs[reg as usize] {
            BcReg::Value(MataValue::RealMatrix(m)) => Some(m),
            BcReg::Slot(id) => {
                if active_member_args != 0
                    && super::find_attached_member(frames, suspended_frames, *id).is_some()
                {
                    return None;
                }
                match slots.get(*id) {
                    Ok(MataValue::RealMatrix(m)) => Some(m),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    #[inline]
    fn bc_recycle_consumed_reg(&mut self, regs: &mut [BcReg], reg: u16, num_locals: usize) {
        let ri = reg as usize;
        if ri >= num_locals || matches!(&regs[ri], BcReg::Value(MataValue::RealMatrix(_))) {
            let old = std::mem::replace(&mut regs[ri], BcReg::Uninit);
            self.bc_recycle_reg(old);
        }
    }

    #[inline]
    fn bc_resolve_callee(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        callee_idx: u16,
    ) -> MataResult<Option<CachedCallee>> {
        let fn_i = fn_id as usize;
        let c_i = callee_idx as usize;
        if let Some(t) = self
            .resolved_callees
            .get(fn_i)
            .and_then(|s| s.get(c_i))
            .and_then(|o| o.as_ref())
        {
            return Ok(Some(t.clone()));
        }
        self.bc_resolve_callee_slow(host, fn_id, bf, callee_idx)
    }

    #[cold]
    #[inline(never)]
    fn bc_resolve_callee_slow(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        callee_idx: u16,
    ) -> MataResult<Option<CachedCallee>> {
        let fn_i = fn_id as usize;
        let c_i = callee_idx as usize;
        let raw_name = bf.callee_names[c_i].as_ref();
        let (explicit_global, name) = match raw_name.strip_prefix("::") {
            Some(g) => (true, g),
            None => (false, raw_name),
        };
        if !explicit_global
            && bf.is_class_method
            && let Some(ctx) = self.this_ctx().cloned()
            && let Some(entry) =
                self.cached_class_method_entry(&ctx.class, ctx.scope.as_deref(), name)
            && let Some(resolved) = entry.internal
        {
            let t = if !resolved.is_virtual
                && let Some(target) = resolved.body
            {
                CachedCallee::ThisNonVirtualMethod {
                    ctx_scope: ctx.scope,
                    ctx_class: ctx.class,
                    target,
                    decl_scoped: resolved.decl_owner.0.is_some(),
                }
            } else {
                CachedCallee::ThisMethod
            };
            self.cache_callee(fn_i, bf.callee_names.len(), c_i, t.clone());
            return Ok(Some(t));
        }
        if let Some(f) = self.lookup_function(name) {
            let t = CachedCallee::User(f);
            self.cache_callee(fn_i, bf.callee_names.len(), c_i, t.clone());
            return Ok(Some(t));
        }
        if (self.has_any_types() || crate::assoc_class::is_builtin_class(name))
            && (self.lookup_class(name).is_some()
                || self.lookup_struct_in(name, self.current_scope()).is_some())
        {
            return Ok(None); // Constructor (never cached as User/Builtin)
        }
        if let Some(entry) = crate::stdlib::lookup_builtin(name) {
            let t = CachedCallee::Builtin(entry);
            // Do not cache a built-in across scopes if any loaded `.ado` shadows it with a
            // private class (which takes precedence dynamically while that `.ado` is active).
            if !self.scoped_classes.values().any(|m| m.contains_key(name)) {
                self.cache_callee(fn_i, bf.callee_names.len(), c_i, t.clone());
            }
            return Ok(Some(t));
        }
        if self.autoload_symbol(host, name)? {
            if let Some(f) = self.lookup_function(name) {
                let t = CachedCallee::User(f);
                self.cache_callee(fn_i, bf.callee_names.len(), c_i, t.clone());
                return Ok(Some(t));
            }
            if self.lookup_class(name).is_some()
                || self.lookup_struct_in(name, self.current_scope()).is_some()
            {
                return Ok(None); // Constructor (never cached as User/Builtin)
            }
        }
        Err(MataError::UnresolvedFunction(name.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_bc_loop<const PARALLEL_WORKER: bool>(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        next_birth: &mut u32,
        start_pc: usize,
        end_pc: usize,
        mut capture: Option<&mut crate::parallel::ParallelIterCapture<'_>>,
    ) -> MataResult<MataValue> {
        // Otherwise the compiler loads some thirty parts of `bf` before the first instruction, which
        // costs a short function more than its instructions.
        let bf = std::hint::black_box(bf);
        let ops = bf.ops.as_slice();
        #[cfg(target_arch = "wasm32")]
        let _ = &mut capture;
        let mut pc: usize = start_pc;
        while pc < end_pc {
            #[cfg(not(target_arch = "wasm32"))]
            if PARALLEL_WORKER
                && let Some(cap) = capture.as_deref_mut()
                && let Some(action) = cap.reduction_action(pc)
            {
                use crate::parallel::{
                    ReductionDelta, ReductionDeltaKind, ReductionDeltaVal, ReductionPcAction,
                };
                sc.spill_literals()?;
                match action {
                    ReductionPcAction::SkipLoad => {
                        pc += 1;
                        continue;
                    }
                    ReductionPcAction::IncDec { local, op } => {
                        cap.push_reduction_delta(ReductionDelta {
                            local,
                            kind: ReductionDeltaKind::IncDec(op),
                        })?;
                        pc += 1;
                        continue;
                    }
                    ReductionPcAction::Compound { local, rhs_reg, op } => {
                        let consume_rhs = matches!(
                            ops[pc],
                            BcOp::AssignLocalCompound {
                                consume_rhs: true,
                                ..
                            }
                        );
                        let delta_val = if let Some(r) = self.bc_reg_as_real(&sc.regs, rhs_reg) {
                            if consume_rhs && (rhs_reg as usize) >= bf.num_locals as usize {
                                sc.regs[rhs_reg as usize] = BcReg::Uninit;
                            }
                            ReductionDeltaVal::RealScalar(r)
                        } else {
                            let v = self.bc_read_reg_value(
                                host,
                                &mut sc.regs,
                                bf,
                                rhs_reg,
                                consume_rhs,
                            )?;
                            ReductionDeltaVal::Value(v)
                        };
                        cap.push_reduction_delta(ReductionDelta {
                            local,
                            kind: ReductionDeltaKind::Binary(op, delta_val),
                        })?;
                        pc += 1;
                        continue;
                    }
                    ReductionPcAction::BinaryStore { local, rhs_reg, op } => {
                        let consume_rhs = matches!(
                            ops[pc],
                            BcOp::Binary {
                                consume_rhs: true,
                                ..
                            }
                        );
                        let delta_val = if let Some(r) = self.bc_reg_as_real(&sc.regs, rhs_reg) {
                            if consume_rhs && (rhs_reg as usize) >= bf.num_locals as usize {
                                sc.regs[rhs_reg as usize] = BcReg::Uninit;
                            }
                            ReductionDeltaVal::RealScalar(r)
                        } else {
                            let v = self.bc_read_reg_value(
                                host,
                                &mut sc.regs,
                                bf,
                                rhs_reg,
                                consume_rhs,
                            )?;
                            ReductionDeltaVal::Value(v)
                        };
                        cap.push_reduction_delta(ReductionDelta {
                            local,
                            kind: ReductionDeltaKind::Binary(op, delta_val),
                        })?;
                        pc += 2;
                        continue;
                    }
                    ReductionPcAction::FusedTernaryStore {
                        local,
                        a_reg,
                        b_reg,
                        op1,
                        op2,
                    } => {
                        let (consume_a, consume_b) = match ops[pc] {
                            BcOp::FusedElemTernary {
                                consume_a,
                                consume_b,
                                ..
                            } => (consume_a, consume_b),
                            _ => (false, false),
                        };
                        let delta_val = if let (Some(av), Some(bv)) = (
                            self.bc_reg_as_real(&sc.regs, a_reg),
                            self.bc_reg_as_real(&sc.regs, b_reg),
                        ) && let Some(t1) = scalar_binary_real(op1, av, bv)
                        {
                            let nl = bf.num_locals as usize;
                            if consume_a && (a_reg as usize) >= nl {
                                sc.regs[a_reg as usize] = BcReg::Uninit;
                            }
                            if consume_b && (b_reg as usize) >= nl {
                                sc.regs[b_reg as usize] = BcReg::Uninit;
                            }
                            ReductionDeltaVal::RealScalar(t1)
                        } else {
                            let av = self.bc_read_reg_value(
                                host,
                                &mut sc.regs,
                                bf,
                                a_reg,
                                consume_a && a_reg != b_reg,
                            )?;
                            let bv =
                                self.bc_read_reg_value(host, &mut sc.regs, bf, b_reg, consume_b)?;
                            let t1 = self.eval_binary_op(op1, av, bv)?;
                            ReductionDeltaVal::Value(t1)
                        };
                        cap.push_reduction_delta(ReductionDelta {
                            local,
                            kind: ReductionDeltaKind::Binary(op2, delta_val),
                        })?;
                        pc += 2;
                        continue;
                    }
                }
            }
            match ops[pc] {
                BcOp::LoadReal { dst, k } => {
                    sc.regs[dst as usize] = BcReg::Real(bf.const_reals[k as usize]);
                }
                BcOp::LoadImag { dst, k } => {
                    sc.regs[dst as usize] =
                        BcReg::Value(MataValue::complex(0.0, bf.const_imags[k as usize]));
                }
                BcOp::LoadString { dst, k } => {
                    sc.regs[dst as usize] =
                        BcReg::Value(MataValue::string(bf.const_strings[k as usize].clone()));
                }
                BcOp::LoadNull { dst } => {
                    sc.regs[dst as usize] = BcReg::Value(MataValue::null_pointer());
                }
                BcOp::LoadVoid { dst } => {
                    sc.regs[dst as usize] = BcReg::Value(MataValue::Void);
                }
                BcOp::Display { src } => {
                    let is_void = matches!(sc.regs[src as usize], BcReg::Value(MataValue::Void));
                    if !is_void && host.display_line_size()?.is_some() {
                        let v = self.bc_read_reg_value(host, &mut sc.regs, bf, src, false)?;
                        crate::display::display(host, &v)?;
                    }
                }
                BcOp::LoadFuncAddr { dst, name_idx } => {
                    let name = bf.callee_names[name_idx as usize].as_ref();
                    let ptr = self.resolve_function_addr(host, name)?;
                    sc.regs[dst as usize] = BcReg::Value(ptr);
                }
                BcOp::LoadLocal { dst, local } => {
                    if let Some(r) = self.bc_reg_as_real(&sc.regs, local) {
                        sc.regs[dst as usize] = BcReg::Real(r);
                    } else {
                        let v = self.bc_read_reg_value(host, &mut sc.regs, bf, local, false)?;
                        sc.regs[dst as usize] = BcReg::from_value(v);
                    }
                }
                BcOp::StoreLocal {
                    local,
                    src,
                    consume_src,
                    expr_dst,
                    is_stored,
                } => {
                    if let Some(r) = self.bc_reg_as_real(&sc.regs, src) {
                        if consume_src && (src as usize) >= bf.num_locals as usize {
                            sc.regs[src as usize] = BcReg::Uninit;
                        }
                        if let BcReg::Slot(id) = sc.regs[local as usize] {
                            if self.attached_member_loc(id).is_some()
                                || !self.slots.try_set_real_scalar_in_place(id, r)?
                            {
                                self.write_local_slot(
                                    id,
                                    MataValue::RealMatrix(Matrix::scalar(r)),
                                )?;
                            }
                        } else {
                            let li = local as usize;
                            if sc.local_birth[li] == 0 {
                                sc.local_birth[li] = *next_birth;
                                *next_birth = next_birth.saturating_add(1);
                            }
                            let old = std::mem::replace(&mut sc.regs[li], BcReg::Real(r));
                            self.bc_recycle_reg(old);
                        }
                        if let Some(d) = expr_dst {
                            sc.regs[d as usize] = BcReg::Real(r);
                        }
                    } else if sc.waiting_join.is_none() || !self.bc_finish_join(bf, sc, pc)? {
                        let v = self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                        let v = match v {
                            MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                            other => other,
                        };
                        let ret = expr_dst.map(|d| (d, v.clone()));
                        let is_written = matches!(sc.regs[local as usize], BcReg::Slot(id)
                                if self.write_stored(&Loc::slot(id), &v, is_stored, false)?);
                        if !is_written {
                            self.bc_write_local(
                                &mut sc.regs,
                                &mut sc.local_birth,
                                &mut sc.owned_births,
                                next_birth,
                                local,
                                v,
                            )?;
                        }
                        if let Some((d, ret)) = ret {
                            sc.regs[d as usize] = BcReg::from_value(ret);
                        }
                    }
                }
                BcOp::CopyClass {
                    value,
                    from,
                    target,
                } => self.bc_copy_class(bf, sc, value, from, target)?,
                BcOp::DeclLocals { decl_idx } => {
                    let grp = &bf.decl_groups[decl_idx as usize];
                    if grp.external {
                        for &(idx, ref name) in &grp.locals {
                            let id = self.bind_external_decl(name.as_ref(), grp.ty.as_ref())?;
                            if !grp.shadowed_by_field {
                                sc.regs[idx as usize] = BcReg::Slot(id);
                                if let Some(frame) = self.frames.last_mut()
                                    && (idx as usize) < frame.local_slots.len()
                                {
                                    frame.local_slots[idx as usize] = Some(id);
                                }
                            }
                        }
                    } else {
                        for &(idx, _) in &grp.locals {
                            let li = idx as usize;
                            if let Some(MataValue::RealMatrix(m)) = &grp.first
                                && let Some(x) = m.as_scalar_copy()
                                && let BcReg::Uninit | BcReg::Real(_) = sc.regs[li]
                            {
                                if sc.local_birth[li] == 0 {
                                    sc.local_birth[li] = *next_birth;
                                    *next_birth = next_birth.saturating_add(1);
                                }
                                sc.regs[li] = BcReg::Real(x);
                                continue;
                            }
                            let v = match (&grp.first, &grp.ty) {
                                (Some(first), _) => first.clone(),
                                (None, Some(ty)) => self.member_default(host, ty)?,
                                (None, None) => MataValue::default(),
                            };
                            self.bc_write_local(
                                &mut sc.regs,
                                &mut sc.local_birth,
                                &mut sc.owned_births,
                                next_birth,
                                idx,
                                v,
                            )?;
                        }
                    }
                }
                BcOp::Binary {
                    dst,
                    op,
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                } => {
                    if let (Some(x), Some(y)) = (
                        self.bc_reg_as_real(&sc.regs, lhs),
                        self.bc_reg_as_real(&sc.regs, rhs),
                    ) && let Some(res) = scalar_binary_real(op, x, y)
                    {
                        if consume_lhs && (lhs as usize) >= bf.num_locals as usize {
                            sc.regs[lhs as usize] = BcReg::Uninit;
                        }
                        if consume_rhs && (rhs as usize) >= bf.num_locals as usize {
                            sc.regs[rhs as usize] = BcReg::Uninit;
                        }
                        sc.regs[dst as usize] = BcReg::Real(res);
                    } else if matches!(op, BinaryOp::ColJoin | BinaryOp::RowJoin) {
                        self.bc_join(host, sc, bf, pc)?;
                    } else if op == BinaryOp::Mul
                        && let (Some(a), Some(b)) = (
                            Self::bc_reg_real_matrix_ref(
                                &self.slots,
                                self.active_member_args,
                                &self.frames,
                                &self.suspended_frames,
                                &sc.regs,
                                lhs,
                            ),
                            Self::bc_reg_real_matrix_ref(
                                &self.slots,
                                self.active_member_args,
                                &self.frames,
                                &self.suspended_frames,
                                &sc.regs,
                                rhs,
                            ),
                        )
                    {
                        let scratch = Some(&mut self.scratch_pool);
                        let (res, used_quick_win, used_simd) =
                            match super::matmul_with_scratch(a, b, scratch) {
                                Ok(out) => out,
                                Err(e) => {
                                    if e.stata_rc() == 3900 {
                                        self.scratch_pool.clear();
                                    }
                                    return Err(e);
                                }
                            };
                        if used_quick_win {
                            self.record_quick_win_op();
                        }
                        if used_simd {
                            self.record_simd_op();
                        }
                        let num_locals = bf.num_locals as usize;
                        if lhs == rhs {
                            if consume_lhs || consume_rhs {
                                self.bc_recycle_consumed_reg(&mut sc.regs, lhs, num_locals);
                            }
                        } else {
                            if consume_lhs {
                                self.bc_recycle_consumed_reg(&mut sc.regs, lhs, num_locals);
                            }
                            if consume_rhs {
                                self.bc_recycle_consumed_reg(&mut sc.regs, rhs, num_locals);
                            }
                        }
                        sc.regs[dst as usize] = BcReg::from_value(MataValue::RealMatrix(res));
                    } else {
                        let av = self.bc_read_reg_value(
                            host,
                            &mut sc.regs,
                            bf,
                            lhs,
                            consume_lhs && lhs != rhs,
                        )?;
                        let bv =
                            self.bc_read_reg_value(host, &mut sc.regs, bf, rhs, consume_rhs)?;
                        let out = self.eval_binary_op(op, av, bv)?;
                        sc.regs[dst as usize] = BcReg::from_value(out);
                    }
                }
                BcOp::IncDecLocal { dst, local, op } => {
                    let delta = if op.is_increment() { 1.0 } else { -1.0 };
                    let li = local as usize;
                    match &mut sc.regs[li] {
                        BcReg::Uninit => {
                            if sc.local_birth[li] == 0 {
                                sc.local_birth[li] = *next_birth;
                                *next_birth = next_birth.saturating_add(1);
                            }
                            sc.regs[li] = BcReg::Value(MataValue::default());
                            if let Some(d) = dst {
                                sc.regs[d as usize] = BcReg::Value(MataValue::default());
                            }
                        }
                        BcReg::Real(cell) => {
                            let old = *cell;
                            let new = unary_real(old, |y| y + delta);
                            *cell = new;
                            if let Some(d) = dst {
                                sc.regs[d as usize] =
                                    BcReg::Real(if op.is_prefix() { new } else { old });
                            }
                        }
                        BcReg::Slot(id)
                            if self.attached_member_loc(*id).is_none()
                                && matches!(
                                    self.slots.get(*id),
                                    Ok(MataValue::RealMatrix(m)) if m.is_scalar()
                                ) =>
                        {
                            let id = *id;
                            let Ok(MataValue::RealMatrix(m)) = self.slots.get(id) else {
                                unreachable!()
                            };
                            let old = m.as_slice()[0];
                            let new = unary_real(old, |y| y + delta);
                            if !self.slots.try_set_real_scalar_in_place(id, new)? {
                                self.write_local_slot(
                                    id,
                                    MataValue::RealMatrix(Matrix::scalar(new)),
                                )?;
                            }
                            if let Some(d) = dst {
                                sc.regs[d as usize] =
                                    BcReg::Real(if op.is_prefix() { new } else { old });
                            }
                        }
                        _ => {
                            let cur =
                                self.bc_read_reg_value(host, &mut sc.regs, bf, local, false)?;
                            let new = match &cur {
                                MataValue::RealMatrix(m) => MataValue::RealMatrix(
                                    m.try_map(|x| unary_real(*x, |y| y + delta))?,
                                ),
                                other => {
                                    return Err(real_required(&format!(
                                        "{}{}",
                                        op.symbol(),
                                        other.type_name()
                                    )));
                                }
                            };
                            if let Some(d) = dst {
                                let ret = if op.is_prefix() { new.clone() } else { cur };
                                self.bc_write_local(
                                    &mut sc.regs,
                                    &mut sc.local_birth,
                                    &mut sc.owned_births,
                                    next_birth,
                                    local,
                                    new,
                                )?;
                                sc.regs[d as usize] = BcReg::from_value(ret);
                            } else {
                                self.bc_write_local(
                                    &mut sc.regs,
                                    &mut sc.local_birth,
                                    &mut sc.owned_births,
                                    next_birth,
                                    local,
                                    new,
                                )?;
                            }
                        }
                    }
                }
                BcOp::TryParallelFor { plan_idx } => {
                    #[cfg(not(target_arch = "wasm32"))]
                    if !PARALLEL_WORKER
                        && !self.in_parallel_worker
                        && !self.suppress_parallel_dispatch
                        && plan_idx != u16::MAX
                        && host.processors() > 1
                        && let Some(exit_pc) = crate::parallel::try_exec_parallel_for(
                            self, host, fn_id, bf, plan_idx, sc, next_birth,
                        )?
                    {
                        pc = exit_pc;
                        continue;
                    }
                    #[cfg(target_arch = "wasm32")]
                    let _ = plan_idx;
                }
                BcOp::Jump { target } => {
                    pc = target as usize;
                    continue;
                }
                BcOp::JumpBack { target } => {
                    if host.is_interrupted() {
                        return Err(MataError::Interrupted);
                    }
                    if let Some(number_loop) = bf.number_loops.at(pc)
                        && number_loop.is_due()
                    {
                        let capture = capture.as_deref().filter(|_| PARALLEL_WORKER);
                        let next =
                            self.bc_number_loop(host, fn_id, bf, sc, number_loop, capture)?;
                        if let Some(next) = next {
                            pc = next;
                            continue;
                        }
                    }
                    pc = target as usize;
                    continue;
                }
                BcOp::JumpIfFalse {
                    cond,
                    consume_cond,
                    target,
                } => {
                    let is_true = if let Some(r) = self.bc_reg_as_real(&sc.regs, cond) {
                        if consume_cond && (cond as usize) >= bf.num_locals as usize {
                            sc.regs[cond as usize] = BcReg::Uninit;
                        }
                        truth(r)
                    } else {
                        let v =
                            self.bc_read_reg_value(host, &mut sc.regs, bf, cond, consume_cond)?;
                        cond_value(&v)?
                    };
                    if !is_true {
                        pc = target as usize;
                        continue;
                    }
                }
                BcOp::Return { src, consume_src } => {
                    let v = match src {
                        Some(r) => {
                            self.bc_read_reg_value(host, &mut sc.regs, bf, r, consume_src)?
                        }
                        None => MataValue::Void,
                    };
                    return Ok(v);
                }
                BcOp::UnresolvedGoto { name_idx } => {
                    return Err(MataError::Syntax(format!(
                        "label {} not found",
                        bf.unresolved_labels[name_idx as usize]
                    )));
                }
                BcOp::BreakOutsideLoop | BcOp::ContinueOutsideLoop => {
                    return Err(MataError::Syntax("break or continue outside a loop".into()));
                }
                BcOp::Unary {
                    dst,
                    op,
                    src,
                    consume_src,
                } => match op {
                    UnaryOp::Neg => {
                        if let Some(r) = self.bc_reg_as_real(&sc.regs, src) {
                            if consume_src && (src as usize) >= bf.num_locals as usize {
                                sc.regs[src as usize] = BcReg::Uninit;
                            }
                            sc.regs[dst as usize] = BcReg::Real(unary_real(r, |y| -y));
                        } else {
                            let v =
                                self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                            let out = match v {
                                MataValue::RealMatrix(m) => {
                                    MataValue::RealMatrix(self.eval_neg_real(m)?)
                                }
                                MataValue::ComplexMatrix(m) => {
                                    MataValue::ComplexMatrix(m.try_map_owned(|c| {
                                        MataComplex::from_parts(
                                            unary_real(c.re, |y| -y),
                                            unary_real(c.im, |y| -y),
                                        )
                                    })?)
                                }
                                other => {
                                    return Err(super::nonreal(&format!("-{}", other.type_name())));
                                }
                            };
                            sc.regs[dst as usize] = BcReg::from_value(out);
                        }
                    }
                    UnaryOp::Not => {
                        if let Some(r) = self.bc_reg_as_real(&sc.regs, src) {
                            if consume_src && (src as usize) >= bf.num_locals as usize {
                                sc.regs[src as usize] = BcReg::Uninit;
                            }
                            sc.regs[dst as usize] = BcReg::Real(real_bool(!truth(r)));
                        } else {
                            let v =
                                self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                            let out = match v {
                                MataValue::RealMatrix(m) => MataValue::RealMatrix(
                                    m.try_map_owned(|x| real_bool(!truth(x)))?,
                                ),
                                other => {
                                    return Err(real_required(&format!("!{}", other.type_name())));
                                }
                            };
                            sc.regs[dst as usize] = BcReg::from_value(out);
                        }
                    }
                    UnaryOp::Transpose => {
                        if let Some(r) = self.bc_reg_as_real(&sc.regs, src) {
                            if consume_src && (src as usize) >= bf.num_locals as usize {
                                sc.regs[src as usize] = BcReg::Uninit;
                            }
                            sc.regs[dst as usize] = BcReg::Real(r);
                        } else {
                            let v =
                                self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                            let out = self.eval_transpose_value(&v)?;
                            sc.regs[dst as usize] = BcReg::from_value(out);
                        }
                    }
                    UnaryOp::Deref => {
                        let p = self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                        let out = if let MataValue::Pointer(m) = &p
                            && m.is_scalar()
                            && let MataPointer::Function(name) = &m.as_slice()[0]
                        {
                            MataValue::Pointer(Matrix::scalar(MataPointer::Function(Arc::clone(
                                name,
                            ))))
                        } else {
                            let loc = self.pointer_loc(&p)?;
                            self.loc_value(host, &loc)?
                        };
                        sc.regs[dst as usize] = BcReg::from_value(out);
                    }
                    UnaryOp::Plus | UnaryOp::Void | UnaryOp::AddrOf => {
                        unreachable!("lowered to dedicated opcodes")
                    }
                },
                BcOp::TransposeLocal { dst, local } => {
                    let li = local as usize;
                    match &sc.regs[li] {
                        BcReg::Uninit => {
                            sc.regs[dst as usize] = BcReg::Value(MataValue::default());
                        }
                        BcReg::Real(r) => {
                            sc.regs[dst as usize] = BcReg::Real(*r);
                        }
                        BcReg::Value(MataValue::RealMatrix(m)) => {
                            if let Some(r) = m.as_scalar_copy() {
                                sc.regs[dst as usize] = BcReg::Real(r);
                            } else {
                                let scratch = Some(&mut self.scratch_pool);
                                let (t, qw) = match m.try_transpose_with_scratch(scratch) {
                                    Ok(out) => out,
                                    Err(e) => {
                                        if e.stata_rc() == 3900 {
                                            self.scratch_pool.clear();
                                        }
                                        return Err(e);
                                    }
                                };
                                if qw {
                                    self.record_quick_win_op();
                                }
                                sc.regs[dst as usize] = BcReg::Value(MataValue::RealMatrix(t));
                            }
                        }
                        BcReg::Slot(id) if self.attached_member_loc(*id).is_none() => {
                            let id = *id;
                            if let MataValue::RealMatrix(m) = self.slots.get(id)? {
                                if let Some(r) = m.as_scalar_copy() {
                                    sc.regs[dst as usize] = BcReg::Real(r);
                                } else {
                                    let scratch = Some(&mut self.scratch_pool);
                                    let (t, qw) = match m.try_transpose_with_scratch(scratch) {
                                        Ok(out) => out,
                                        Err(e) => {
                                            if e.stata_rc() == 3900 {
                                                self.scratch_pool.clear();
                                            }
                                            return Err(e);
                                        }
                                    };
                                    if qw {
                                        self.record_quick_win_op();
                                    }
                                    sc.regs[dst as usize] = BcReg::Value(MataValue::RealMatrix(t));
                                }
                            } else {
                                let v =
                                    self.bc_read_reg_value(host, &mut sc.regs, bf, local, false)?;
                                let out = self.eval_transpose_value(&v)?;
                                sc.regs[dst as usize] = BcReg::from_value(out);
                            }
                        }
                        _ => {
                            let v = self.bc_read_reg_value(host, &mut sc.regs, bf, local, false)?;
                            let out = self.eval_transpose_value(&v)?;
                            sc.regs[dst as usize] = BcReg::from_value(out);
                        }
                    }
                }
                BcOp::AddrOfLocal { dst, local } => {
                    let id = self.bc_promote_local(sc, next_birth, bf, local, true)?;
                    let ptr = self.pointer_for_loc(&Loc::slot(id))?;
                    sc.regs[dst as usize] = BcReg::Value(ptr);
                }
                BcOp::AddrOfExprOrLoc { dst } => {
                    let ptr = match sc.eol_stack.pop().expect("balanced eol_stack") {
                        BcEol::At(at) => self.pointer_for_loc(&Self::full_loc(bf, at))?,
                        BcEol::Val(v) => {
                            let id = self.alloc_pinned(v)?;
                            MataValue::pointer(id)
                        }
                    };
                    sc.regs[dst as usize] = BcReg::Value(ptr);
                }
                BcOp::AddrOfTemp {
                    dst,
                    src,
                    consume_src,
                } => {
                    let v = self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                    let id = self.alloc_pinned(v)?;
                    sc.regs[dst as usize] = BcReg::Value(MataValue::pointer(id));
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
                    if let (Some(x), Some(y)) = (
                        self.bc_reg_as_real(&sc.regs, cur),
                        self.bc_reg_as_real(&sc.regs, rhs),
                    ) && let Some(res) = scalar_binary_real(op, x, y)
                    {
                        if consume_cur && (cur as usize) >= bf.num_locals as usize {
                            sc.regs[cur as usize] = BcReg::Uninit;
                        }
                        if consume_rhs && (rhs as usize) >= bf.num_locals as usize {
                            sc.regs[rhs as usize] = BcReg::Uninit;
                        }
                        if let BcReg::Slot(id) = sc.regs[local as usize] {
                            if self.attached_member_loc(id).is_some()
                                || !self.slots.try_set_real_scalar_in_place(id, res)?
                            {
                                self.write_local_slot(
                                    id,
                                    MataValue::RealMatrix(Matrix::scalar(res)),
                                )?;
                            }
                        } else {
                            let li = local as usize;
                            if sc.local_birth[li] == 0 {
                                sc.local_birth[li] = *next_birth;
                                *next_birth = next_birth.saturating_add(1);
                            }
                            sc.regs[li] = BcReg::Real(res);
                        }
                        if let Some(d) = expr_dst {
                            sc.regs[d as usize] = BcReg::Real(res);
                        }
                    } else {
                        let cv = self.bc_read_reg_value(
                            host,
                            &mut sc.regs,
                            bf,
                            cur,
                            consume_cur && cur != rhs,
                        )?;
                        let rv =
                            self.bc_read_reg_value(host, &mut sc.regs, bf, rhs, consume_rhs)?;
                        let out = match self.eval_binary_op(op, cv, rv)? {
                            MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                            other => other,
                        };
                        if let Some(d) = expr_dst {
                            let ret = out.clone();
                            self.bc_write_local(
                                &mut sc.regs,
                                &mut sc.local_birth,
                                &mut sc.owned_births,
                                next_birth,
                                local,
                                out,
                            )?;
                            sc.regs[d as usize] = BcReg::from_value(ret);
                        } else {
                            self.bc_write_local(
                                &mut sc.regs,
                                &mut sc.local_birth,
                                &mut sc.owned_births,
                                next_birth,
                                local,
                                out,
                            )?;
                        }
                    }
                }
                BcOp::RequireVectorShape => {
                    let &(r, c) = sc.shape_stack.last().expect("balanced shape_stack");
                    if r != 1 && c != 1 {
                        return Err(MataError::runtime(
                            RC_VECTOR_REQUIRED,
                            "subscript: vector required",
                        ));
                    }
                }
                BcOp::DimSelAll => sc.dim_stack.push((DimSel::All, 0)),
                BcOp::DimSelReg {
                    reg,
                    consume_reg,
                    axis,
                } => {
                    let &(sr, sc_cols) = sc.shape_stack.last().expect("balanced shape_stack");
                    let dim = match axis {
                        0 => sr,
                        1 => sc_cols,
                        _ => {
                            if sr == 1 {
                                sc_cols
                            } else {
                                sr
                            }
                        }
                    };
                    let (sel, val_dim) = if let Some(x) = self.bc_reg_as_real(&sc.regs, reg) {
                        if consume_reg && (reg as usize) >= bf.num_locals as usize {
                            sc.regs[reg as usize] = BcReg::Uninit;
                        }
                        if let Some(f) = x.value() {
                            let k = f.trunc();
                            if k < 1.0 || k > dim as f64 {
                                return Err(MataError::IndexOutOfBounds(format!("{k} of {dim}")));
                            }
                            (DimSel::One(k as usize - 1), dim)
                        } else {
                            (DimSel::All, 0)
                        }
                    } else {
                        let borrowed = match &sc.regs[reg as usize] {
                            BcReg::Value(v) if !matches!(v, MataValue::View(_)) => {
                                Some(dim_sel_from_value_fast_with_pool(
                                    v,
                                    dim,
                                    Some(&mut sc.dim_idx_pool),
                                )?)
                            }
                            BcReg::Slot(id) if self.attached_member_loc(*id).is_none() => {
                                let sv = self.slots.get(*id)?;
                                if !matches!(sv, MataValue::View(_)) {
                                    Some(dim_sel_from_value_fast_with_pool(
                                        sv,
                                        dim,
                                        Some(&mut sc.dim_idx_pool),
                                    )?)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        let sel = if let Some(sel) = borrowed {
                            if consume_reg && (reg as usize) >= bf.num_locals as usize {
                                let old =
                                    std::mem::replace(&mut sc.regs[reg as usize], BcReg::Uninit);
                                self.bc_recycle_reg(old);
                            }
                            sel
                        } else {
                            let v =
                                self.bc_read_reg_value(host, &mut sc.regs, bf, reg, consume_reg)?;
                            let sel = dim_sel_from_value_fast_with_pool(
                                &v,
                                dim,
                                Some(&mut sc.dim_idx_pool),
                            )?;
                            if let MataValue::RealMatrix(m) = v {
                                self.recycle_real_matrix_bounded(m);
                            }
                            sel
                        };
                        let val_dim = if matches!(sel, DimSel::All) { 0 } else { dim };
                        (sel, val_dim)
                    };
                    if axis == 2 {
                        if sr == 1 {
                            sc.dim_stack.push((DimSel::One(0), 1));
                            sc.dim_stack.push((sel, val_dim));
                        } else {
                            sc.dim_stack.push((sel, val_dim));
                            sc.dim_stack.push((DimSel::One(0), 1));
                        }
                    } else {
                        sc.dim_stack.push((sel, val_dim));
                    }
                }
                BcOp::DimSelRange {
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                    col_range,
                    axis,
                } => {
                    let &(sr, sc_cols) = sc.shape_stack.last().expect("balanced shape_stack");
                    let dim = match axis {
                        0 => sr,
                        1 => sc_cols,
                        _ => {
                            if sr == 1 {
                                sc_cols
                            } else {
                                sr
                            }
                        }
                    };
                    let sel = if let (Some(x), Some(y)) = (
                        self.bc_reg_as_real(&sc.regs, lhs),
                        self.bc_reg_as_real(&sc.regs, rhs),
                    ) && let Some(s) = try_range_dim_sel(x, y, dim)
                    {
                        if consume_lhs && (lhs as usize) >= bf.num_locals as usize {
                            sc.regs[lhs as usize] = BcReg::Uninit;
                        }
                        if consume_rhs && (rhs as usize) >= bf.num_locals as usize {
                            sc.regs[rhs as usize] = BcReg::Uninit;
                        }
                        s
                    } else {
                        let av = self.bc_read_reg_value(
                            host,
                            &mut sc.regs,
                            bf,
                            lhs,
                            consume_lhs && lhs != rhs,
                        )?;
                        let bv =
                            self.bc_read_reg_value(host, &mut sc.regs, bf, rhs, consume_rhs)?;
                        let bop = if col_range {
                            BinaryOp::ColRange
                        } else {
                            BinaryOp::RowRange
                        };
                        let rv = self.eval_binary_op(bop, av, bv)?;
                        let sel = dim_sel_from_value_fast_with_pool(
                            &rv,
                            dim,
                            Some(&mut sc.dim_idx_pool),
                        )?;
                        if let MataValue::RealMatrix(m) = rv {
                            self.recycle_real_matrix_bounded(m);
                        }
                        sel
                    };
                    let val_dim = if matches!(sel, DimSel::All) { 0 } else { dim };
                    if axis == 2 {
                        if sr == 1 {
                            sc.dim_stack.push((DimSel::One(0), 1));
                            sc.dim_stack.push((sel, val_dim));
                        } else {
                            sc.dim_stack.push((sel, val_dim));
                            sc.dim_stack.push((DimSel::One(0), 1));
                        }
                    } else {
                        sc.dim_stack.push((sel, val_dim));
                    }
                }
                BcOp::PushLocalShape { local } => {
                    if let Some(after) =
                        self.bc_shortcut::<PARALLEL_WORKER>(host, fn_id, bf, sc, pc)?
                    {
                        pc = after;
                        continue;
                    }
                    let shape = match &sc.regs[local as usize] {
                        BcReg::Uninit => (0, 0),
                        BcReg::Real(_) => (1, 1),
                        BcReg::Value(v) => v.shape(),
                        BcReg::Slot(id) => self.loc_node(&Loc::slot(*id))?.shape(),
                    };
                    sc.shape_stack.push(shape);
                }
                BcOp::PushLocalShapeForAssign { local, .. } => {
                    if let Some(after) =
                        self.bc_shortcut::<PARALLEL_WORKER>(host, fn_id, bf, sc, pc)?
                    {
                        pc = after;
                        continue;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if PARALLEL_WORKER
                        && let Some(cap) = capture.as_deref()
                        && let Some(shape) = cap.disjoint_shape(local)
                    {
                        sc.shape_stack.push(shape);
                        pc += 1;
                        continue;
                    }
                    let li = local as usize;
                    if sc.regs[li].is_uninit() {
                        if sc.local_birth[li] == 0 {
                            sc.local_birth[li] = *next_birth;
                            *next_birth = next_birth.saturating_add(1);
                        }
                        sc.regs[li] = BcReg::Value(MataValue::default());
                    }
                    let shape = match &sc.regs[li] {
                        BcReg::Real(_) => (1, 1),
                        BcReg::Value(v) => v.shape(),
                        BcReg::Slot(id) => self.loc_node(&Loc::slot(*id))?.shape(),
                        BcReg::Uninit => unreachable!(),
                    };
                    sc.shape_stack.push(shape);
                }
                BcOp::IndexLocalRead { dst, local } => {
                    let (cols, cols_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    let (rows, rows_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    sc.shape_stack.pop().expect("balanced shape_stack");
                    if let Some(after) = bf.pushed(pc, dst)
                        && match &sc.regs[local as usize] {
                            BcReg::Value(v) => matches!(v, MataValue::Struct(_)),
                            BcReg::Slot(id) => self.loc_node(&Loc::slot(*id))?.is_struct(),
                            _ => false,
                        }
                    {
                        let id = self.bc_promote_local(sc, next_birth, bf, local, false)?;
                        let (rows, cols) = ((rows, rows_val), (cols, cols_val));
                        let (at, base) = ((pc, after, dst), Loc::slot(id));
                        pc = self.bc_push_element(host, sc, at, base, rows, cols)?;
                        continue;
                    }
                    let out = self.bc_read_indexed_local(
                        host, &sc.regs, bf, local, &rows, rows_val, &cols, cols_val,
                    )?;
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
                    let old = std::mem::replace(&mut sc.regs[dst as usize], out);
                    self.bc_recycle_reg(old);
                }
                BcOp::IndexLocalPeekRead { dst, local } => {
                    let n = sc.dim_stack.len();
                    let (ref rows, rows_val) = sc.dim_stack[n - 2];
                    let (ref cols, cols_val) = sc.dim_stack[n - 1];
                    let out = self.bc_read_indexed_local(
                        host, &sc.regs, bf, local, rows, rows_val, cols, cols_val,
                    )?;
                    let old = std::mem::replace(&mut sc.regs[dst as usize], out);
                    self.bc_recycle_reg(old);
                }
                BcOp::AssignIndexLocal {
                    local,
                    rhs,
                    consume_rhs,
                } => {
                    let (cols, cols_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    let (rows, rows_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    sc.shape_stack.pop().expect("balanced shape_stack");
                    #[cfg(not(target_arch = "wasm32"))]
                    if PARALLEL_WORKER
                        && let Some(cap) = capture.as_deref_mut()
                        && let Some((tr, tc, kind)) = cap.disjoint_target(local)
                    {
                        use crate::parallel::{
                            DisjointContainerKind, DisjointWrite, DisjointWriteVal,
                            validate_disjoint_write,
                        };
                        if kind == DisjointContainerKind::Real
                            && let (DimSel::One(r), DimSel::One(c), Some(x)) =
                                (&rows, &cols, self.bc_reg_as_real(&sc.regs, rhs))
                        {
                            if *r >= tr || *c >= tc {
                                return Err(MataError::IndexOutOfBounds(format!(
                                    "({}, {}) of ({tr}, {tc})",
                                    r + 1,
                                    c + 1
                                )));
                            }
                            if consume_rhs && (rhs as usize) >= bf.num_locals as usize {
                                sc.regs[rhs as usize] = BcReg::Uninit;
                            }
                            cap.push_disjoint_write(DisjointWrite {
                                local,
                                rows,
                                cols,
                                val: DisjointWriteVal::RealScalar(x),
                            })?;
                            pc += 1;
                            continue;
                        }
                        let val = match self.bc_read_reg_value(
                            host,
                            &mut sc.regs,
                            bf,
                            rhs,
                            consume_rhs,
                        )? {
                            MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                            other => other,
                        };
                        validate_disjoint_write(tr, tc, kind, &rows, &cols, &val)?;
                        cap.push_disjoint_write(DisjointWrite {
                            local,
                            rows,
                            cols,
                            val: DisjointWriteVal::Value(val),
                        })?;
                        pc += 1;
                        continue;
                    }
                    let li = local as usize;
                    // Ultra-fast direct `RealMatrix` scalar write (`A[i, j] = x`) with zero alloc!
                    if let (DimSel::One(r), DimSel::One(c), Some(x)) =
                        (&rows, &cols, self.bc_reg_as_real(&sc.regs, rhs))
                    {
                        match &mut sc.regs[li] {
                            BcReg::Value(MataValue::RealMatrix(m)) => {
                                m.set_real(*r, *c, x)?;
                                if consume_rhs && (rhs as usize) >= bf.num_locals as usize {
                                    sc.regs[rhs as usize] = BcReg::Uninit;
                                }
                                pc += 1;
                                continue;
                            }
                            BcReg::Slot(id) if self.attached_member_loc(*id).is_none() => {
                                let id = *id;
                                if let Ok(MataValue::RealMatrix(m)) = self.slots.get_mut(id) {
                                    m.set_real(*r, *c, x)?;
                                    if consume_rhs && (rhs as usize) >= bf.num_locals as usize {
                                        sc.regs[rhs as usize] = BcReg::Uninit;
                                    }
                                    pc += 1;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut val =
                        match self.bc_read_reg_value(host, &mut sc.regs, bf, rhs, consume_rhs)? {
                            MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                            other => other,
                        };
                    let mut promote_class_local = false;
                    match &mut sc.regs[li] {
                        BcReg::Slot(id) => {
                            let id = *id;
                            if self.attached_member_loc(id).is_some() {
                                self.write_place(
                                    host,
                                    &Place {
                                        loc: Loc::slot(id),
                                        index: Some((rows, cols)),
                                    },
                                    val,
                                )?;
                                pc += 1;
                                continue;
                            } else if let MataValue::View(view) = self.slots.get(id)? {
                                let view = view.clone();
                                view_write_dimsel(host, &view, &rows, &cols, &val)?;
                            } else {
                                if self.has_live_member_refs() {
                                    let will_ow = preflight_struct_subassign(
                                        self.slots.get_mut(id)?,
                                        &rows,
                                        &cols,
                                        &val,
                                    )?;
                                    if will_ow {
                                        self.detach_member_args_for_struct_subassign(
                                            &Loc::slot(id),
                                            &rows,
                                            &cols,
                                            &val,
                                        )?;
                                    }
                                }
                                if matches!(val, MataValue::Struct(_)) {
                                    self.prepare_struct_copy(&mut val)?;
                                }
                                assign_elements_dimsel_with_validated_bounds(
                                    self.slots.get_mut(id)?,
                                    &rows,
                                    rows_val,
                                    &cols,
                                    cols_val,
                                    val,
                                )?;
                            }
                        }
                        BcReg::Real(r) => {
                            let mut mv = MataValue::RealMatrix(Matrix::scalar(*r));
                            assign_elements_dimsel_with_validated_bounds(
                                &mut mv, &rows, rows_val, &cols, cols_val, val,
                            )?;
                            sc.regs[li] = BcReg::from_value(mv);
                        }
                        BcReg::Value(MataValue::View(view)) => {
                            let view = view.clone();
                            view_write_dimsel(host, &view, &rows, &cols, &val)?;
                        }
                        BcReg::Value(mv) => {
                            if matches!(val, MataValue::Struct(_)) {
                                self.prepare_struct_copy(&mut val)?;
                            }
                            assign_elements_dimsel_with_validated_bounds(
                                mv, &rows, rows_val, &cols, cols_val, val,
                            )?;
                            promote_class_local = bc_is_scalar_class(self, mv);
                        }
                        BcReg::Uninit => {
                            let mut mv = MataValue::default();
                            assign_elements_dimsel_with_validated_bounds(
                                &mut mv, &rows, rows_val, &cols, cols_val, val,
                            )?;
                            if sc.local_birth[li] == 0 {
                                sc.local_birth[li] = *next_birth;
                                *next_birth = next_birth.saturating_add(1);
                            }
                            sc.regs[li] = BcReg::from_value(mv);
                        }
                    }
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
                    if promote_class_local {
                        let _ = self.bc_promote_local(sc, next_birth, bf, local, false)?;
                    }
                }
                BcOp::SubmatrixLocalRead {
                    dst,
                    local,
                    range,
                    consume_range,
                } => {
                    let rv = self.bc_range_operand(host, sc, bf, range, consume_range)?;
                    let shape = match &sc.regs[local as usize] {
                        BcReg::Uninit => (0, 0),
                        BcReg::Real(_) => (1, 1),
                        BcReg::Value(v) => v.shape(),
                        BcReg::Slot(id) => self.loc_node(&Loc::slot(*id))?.shape(),
                    };
                    let (rows, cols) = rv.indices(shape)?;
                    let unchecked = usize::MAX;
                    sc.regs[dst as usize] = self.bc_read_indexed_local(
                        host, &sc.regs, bf, local, &rows, unchecked, &cols, unchecked,
                    )?;
                }
                BcOp::GetFieldLocal {
                    dst,
                    local,
                    field_idx,
                    ic_idx,
                } => {
                    let val = self
                        .bc_get_field_local(host, fn_id, bf, &sc.regs, local, field_idx, ic_idx)?;
                    sc.regs[dst as usize] = val;
                }
                BcOp::SetFieldLocal {
                    local,
                    field_idx,
                    ic_idx,
                    src,
                    consume_src,
                    expr_dst,
                    is_stored,
                } => {
                    if let Some(r) = self.bc_reg_as_real(&sc.regs, src) {
                        if consume_src && (src as usize) >= bf.num_locals as usize {
                            sc.regs[src as usize] = BcReg::Uninit;
                        }
                        self.bc_set_field_local_real(
                            fn_id, bf, sc, next_birth, local, field_idx, ic_idx, r,
                        )?;
                        if let Some(d) = expr_dst {
                            sc.regs[d as usize] = BcReg::Real(r);
                        }
                    } else if sc.waiting_join.is_none() || !self.bc_finish_join(bf, sc, pc)? {
                        let val = match self.bc_read_reg_value(
                            host,
                            &mut sc.regs,
                            bf,
                            src,
                            consume_src,
                        )? {
                            MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                            other => other,
                        };
                        let ret_val = if expr_dst.is_some() {
                            Some(val.clone())
                        } else {
                            None
                        };
                        self.bc_set_field_local(
                            fn_id, bf, sc, next_birth, local, field_idx, ic_idx, val, is_stored,
                        )?;
                        if let (Some(d), Some(rv)) = (expr_dst, ret_val) {
                            sc.regs[d as usize] = BcReg::from_value(rv);
                        }
                    }
                }
                BcOp::PushFieldLocalShape {
                    local,
                    field_idx,
                    ic_idx,
                } => {
                    if let Some(after) =
                        self.bc_shortcut::<PARALLEL_WORKER>(host, fn_id, bf, sc, pc)?
                    {
                        pc = after;
                        continue;
                    }
                    let shape =
                        self.bc_field_local_shape(fn_id, bf, &sc.regs, local, field_idx, ic_idx)?;
                    sc.shape_stack.push(shape);
                }
                BcOp::GetFieldElemLocal {
                    dst,
                    local,
                    field_idx,
                    ic_idx,
                } => {
                    let (cols, cols_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    let (rows, rows_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    sc.shape_stack.pop().expect("balanced shape_stack");
                    let after = bf.pushed(pc, dst);
                    let val = self.bc_get_field_elem_local(
                        host,
                        fn_id,
                        bf,
                        &sc.regs,
                        local,
                        field_idx,
                        ic_idx,
                        &rows,
                        rows_val,
                        &cols,
                        cols_val,
                        after.is_some(),
                    )?;
                    let Some(val) = val else {
                        let base = self.bc_promote_local(sc, next_birth, bf, local, false)?;
                        let field = bf.field_names[field_idx as usize].as_ref();
                        let base = match bf.bare_this_field_shadow(field_idx) {
                            Some(q) => self.bc_bare_this_field_loc(Loc::slot(base), field, q)?,
                            None => self.member_loc(Loc::slot(base), field)?,
                        };
                        let (rows, cols) = ((rows, rows_val), (cols, cols_val));
                        let at = (pc, after.unwrap_or(pc + 1), dst);
                        pc = self.bc_push_element(host, sc, at, base, rows, cols)?;
                        continue;
                    };
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
                    sc.regs[dst as usize] = val;
                }
                BcOp::EolPushLocal {
                    local,
                    create_if_uninit,
                } => {
                    if let Some(after) =
                        self.bc_shortcut::<PARALLEL_WORKER>(host, fn_id, bf, sc, pc)?
                    {
                        pc = after;
                        continue;
                    }
                    let id = self.bc_promote_local(sc, next_birth, bf, local, create_if_uninit)?;
                    sc.eol_stack
                        .push(BcEol::At(BcLoc::Quick(QuickLoc::slot(id))));
                }
                BcOp::EolPushReg { src, consume_src } => {
                    let v = self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                    sc.eol_stack.push(BcEol::Val(v));
                }
                BcOp::EolPushDeref {
                    ptr_reg,
                    consume_ptr,
                } => {
                    let p = self.bc_read_reg_value(host, &mut sc.regs, bf, ptr_reg, consume_ptr)?;
                    let eol = if let MataValue::Pointer(m) = &p
                        && m.is_scalar()
                        && let MataPointer::Function(name) = &m.as_slice()[0]
                    {
                        BcEol::Val(MataValue::Pointer(Matrix::scalar(MataPointer::Function(
                            Arc::clone(name),
                        ))))
                    } else {
                        BcEol::At(self.pointer_loc(&p)?.into())
                    };
                    sc.eol_stack.push(eol);
                }
                BcOp::EolStepField {
                    field_idx, ic_idx, ..
                } => {
                    let next = match sc.eol_stack.pop().expect("balanced eol_stack") {
                        BcEol::At(at) => {
                            BcEol::At(self.bc_member(fn_id, bf, at, field_idx, ic_idx)?)
                        }
                        BcEol::Val(v) => {
                            let field = bf.field_names[field_idx as usize].as_ref();
                            BcEol::Val(struct_field(&v, field)?)
                        }
                    };
                    sc.eol_stack.push(next);
                }
                BcOp::EolPushShape => {
                    let shape = match sc.eol_stack.last().expect("balanced eol_stack") {
                        BcEol::At(at) => self.bc_node(bf, at)?.shape(),
                        BcEol::Val(v) => v.shape(),
                    };
                    sc.shape_stack.push(shape);
                }
                BcOp::EolStepIndex => {
                    let (cols, cols_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    let (rows, rows_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    sc.shape_stack.pop().expect("balanced shape_stack");
                    let next = match sc.eol_stack.pop().expect("balanced eol_stack") {
                        BcEol::At(at) => {
                            if let Some(element) = self.bc_struct_element(bf, &at, &rows, &cols) {
                                BcEol::At(BcLoc::Quick(element))
                            } else {
                                let base_loc = Self::full_loc(bf, at);
                                self.resolve_index_at_loc_with_validated_bounds(
                                    host, base_loc, &rows, rows_val, &cols, cols_val,
                                )?
                                .into()
                            }
                        }
                        BcEol::Val(MataValue::View(view)) => {
                            BcEol::Val(view_read_dimsel(host, &view, &rows, &cols)?)
                        }
                        BcEol::Val(v) => {
                            let out = select_value_dimsel_with_validated_bounds(
                                &v,
                                &rows,
                                rows_val,
                                &cols,
                                cols_val,
                                Some(&mut self.scratch_pool),
                            )?;
                            if let MataValue::RealMatrix(m) = v {
                                self.recycle_real_matrix_bounded(m);
                            }
                            BcEol::Val(out)
                        }
                    };
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
                    sc.eol_stack.push(next);
                }
                BcOp::EolReadIndex { dst } => {
                    let (cols, cols_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    let (rows, rows_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    sc.shape_stack.pop().expect("balanced shape_stack");
                    if let Some(after) = bf.pushed(pc, dst)
                        && let Some(BcEol::At(base)) = sc.eol_stack.last()
                        && self.bc_node(bf, base)?.is_struct()
                        && let Some(BcEol::At(base)) = sc.eol_stack.pop()
                    {
                        let base = Self::full_loc(bf, base);
                        let (rows, cols) = ((rows, rows_val), (cols, cols_val));
                        let at = (pc, after, dst);
                        pc = self.bc_push_element(host, sc, at, base, rows, cols)?;
                        continue;
                    }
                    if let (&DimSel::One(row), &DimSel::One(col)) = (&rows, &cols)
                        && let Some(BcEol::At(at)) = sc.eol_stack.last()
                        && let Some((value, _)) = self.bc_cell(bf, at, (row, col))
                    {
                        sc.eol_stack.pop();
                        let old = std::mem::replace(&mut sc.regs[dst as usize], BcReg::Real(value));
                        self.bc_recycle_reg(old);
                        pc += 1;
                        continue;
                    }
                    let out = match sc.eol_stack.pop().expect("balanced eol_stack") {
                        BcEol::At(at) => match self.bc_node(bf, &at)? {
                            Node::Value(MataValue::View(view)) => {
                                view_read_dimsel(host, view, &rows, &cols)?
                            }
                            Node::Value(v) => select_value_dimsel_with_validated_bounds(
                                v, &rows, rows_val, &cols, cols_val, None,
                            )?,
                            Node::Elem(s) => select_value_dimsel_with_validated_bounds(
                                &MataValue::structure(s.clone()),
                                &rows,
                                rows_val,
                                &cols,
                                cols_val,
                                None,
                            )?,
                        },
                        BcEol::Val(MataValue::View(view)) => {
                            view_read_dimsel(host, &view, &rows, &cols)?
                        }
                        BcEol::Val(v) => {
                            let out = select_value_dimsel_with_validated_bounds(
                                &v,
                                &rows,
                                rows_val,
                                &cols,
                                cols_val,
                                Some(&mut self.scratch_pool),
                            )?;
                            if let MataValue::RealMatrix(m) = v {
                                self.recycle_real_matrix_bounded(m);
                            }
                            out
                        }
                    };
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
                    recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
                    let old = std::mem::replace(&mut sc.regs[dst as usize], BcReg::from_value(out));
                    self.bc_recycle_reg(old);
                }
                BcOp::EolReadSubmatrix {
                    dst,
                    range,
                    consume_range,
                } => {
                    let rv = self.bc_range_operand(host, sc, bf, range, consume_range)?;
                    let out = match sc.eol_stack.pop().expect("balanced eol_stack") {
                        BcEol::At(at) => {
                            let node = self.bc_node(bf, &at)?;
                            let (rows, cols) = rv.indices(node.shape())?;
                            match node {
                                Node::Value(MataValue::View(view)) => {
                                    view_read_dimsel(host, view, &rows, &cols)?
                                }
                                Node::Value(v) => select_value_dimsel(v, &rows, &cols)?,
                                Node::Elem(s) => select_value_dimsel(
                                    &MataValue::structure(s.clone()),
                                    &rows,
                                    &cols,
                                )?,
                            }
                        }
                        BcEol::Val(b) => {
                            let (rows, cols) = rv.indices(b.shape())?;
                            match &b {
                                MataValue::View(view) => {
                                    view_read_dimsel(host, view, &rows, &cols)?
                                }
                                other => select_value_dimsel(other, &rows, &cols)?,
                            }
                        }
                    };
                    sc.regs[dst as usize] = BcReg::from_value(out);
                }
                BcOp::EolToReg { dst } => {
                    sc.regs[dst as usize] = match sc.eol_stack.pop().expect("balanced eol_stack") {
                        BcEol::At(at) => self.bc_loc_value(host, bf, &at)?,
                        BcEol::Val(v) => {
                            BcReg::from_value(Self::materialize(host, &v)?.into_owned())
                        }
                    };
                }
                BcOp::PlacePushLocal {
                    local,
                    create_if_uninit,
                } => {
                    if let Some(after) =
                        self.bc_shortcut::<PARALLEL_WORKER>(host, fn_id, bf, sc, pc)?
                    {
                        pc = after;
                        continue;
                    }
                    let id = self.bc_promote_local(sc, next_birth, bf, local, create_if_uninit)?;
                    let at = BcLoc::Quick(QuickLoc::slot(id));
                    sc.place_stack.push(BcPlace::unindexed(at));
                }
                BcOp::PlacePushDeref {
                    ptr_reg,
                    consume_ptr,
                } => {
                    let p = self.bc_read_reg_value(host, &mut sc.regs, bf, ptr_reg, consume_ptr)?;
                    let at = self.pointer_loc(&p)?.into();
                    sc.place_stack.push(BcPlace::unindexed(at));
                }
                BcOp::PlacePushArrow {
                    ptr_reg,
                    consume_ptr,
                    field_idx,
                    ic_idx,
                } => {
                    let p = self.bc_read_reg_value(host, &mut sc.regs, bf, ptr_reg, consume_ptr)?;
                    let base = self.pointer_loc(&p)?.into();
                    let at = self.bc_member(fn_id, bf, base, field_idx, ic_idx)?;
                    sc.place_stack.push(BcPlace::unindexed(at));
                }
                BcOp::NotAssignable => {
                    return Err(MataError::type_mismatch("expression is not assignable"));
                }
                BcOp::PlaceStepField { field_idx, ic_idx } => {
                    let BcPlace { at, index, .. } =
                        sc.place_stack.pop().expect("balanced place_stack");
                    let base = match &index {
                        None => at,
                        Some((rows, cols)) => {
                            if let Some(element) = self.bc_struct_element(bf, &at, rows, cols) {
                                BcLoc::Quick(element)
                            } else {
                                let loc = Self::full_loc(bf, at);
                                self.place_instance(Place { loc, index })?.into()
                            }
                        }
                    };
                    let at = self.bc_member(fn_id, bf, base, field_idx, ic_idx)?;
                    sc.place_stack.push(BcPlace::unindexed(at));
                }
                BcOp::PlacePushShape => {
                    let bp = sc.place_stack.last().expect("balanced place_stack");
                    if bp.index.is_some() {
                        return Err(MataError::NotImplemented(
                            "chained subscripted assignment".into(),
                        ));
                    }
                    sc.shape_stack.push(self.bc_node(bf, &bp.at)?.shape());
                }
                BcOp::PlaceStepIndex => {
                    let (cols, cols_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    let (rows, rows_val) = sc.dim_stack.pop().expect("balanced dim_stack");
                    sc.shape_stack.pop().expect("balanced shape_stack");
                    let bp = sc.place_stack.last_mut().expect("balanced place_stack");
                    bp.index = Some((rows, cols));
                    bp.validated_dims = (rows_val, cols_val);
                }
                BcOp::PlaceStepSubmatrix {
                    range,
                    consume_range,
                } => {
                    let rv = self.bc_range_operand(host, sc, bf, range, consume_range)?;
                    let bp = sc.place_stack.last_mut().expect("balanced place_stack");
                    if bp.index.is_some() {
                        return Err(MataError::NotImplemented(
                            "chained subscripted assignment".into(),
                        ));
                    }
                    let shape = self.bc_node(bf, &bp.at)?.shape();
                    let (rows, cols) = rv.indices(shape)?;
                    bp.index = Some((rows, cols));
                    bp.validated_dims = (shape.0, shape.1);
                }
                BcOp::PlaceReadTop { dst } => {
                    let bp = sc.place_stack.last().expect("balanced place_stack");
                    sc.regs[dst as usize] = self.bc_read_place(host, bf, bp)?;
                }
                BcOp::PlaceWritePop {
                    src,
                    consume_src,
                    expr_dst,
                    keep_place,
                    is_stored,
                } => {
                    if sc.waiting_join.is_some() && self.bc_finish_join(bf, sc, pc)? {
                        pc += 1;
                        continue;
                    }
                    let mut bp = sc.place_stack.pop().expect("balanced place_stack");
                    let mut fast_done = false;
                    if let Some(rv) = self.bc_reg_as_real(&sc.regs, src)
                        && let Some(at) = bp.one_element()
                        && self.bc_cell(bf, &bp.at, at).is_some()
                    {
                        if consume_src && (src as usize) >= bf.num_locals as usize {
                            sc.regs[src as usize] = BcReg::Uninit;
                        }
                        self.bc_set_cell(&bp.at, at, rv)?;
                        if let Some(d) = expr_dst {
                            sc.regs[d as usize] = BcReg::Real(rv);
                        }
                        fast_done = true;
                    }
                    if !fast_done {
                        let v = match self.bc_read_reg_value(
                            host,
                            &mut sc.regs,
                            bf,
                            src,
                            consume_src,
                        )? {
                            MataValue::Void => MataValue::RealMatrix(Matrix::empty(0, 0)?),
                            other => other,
                        };
                        let ret = expr_dst.map(|d| (d, v.clone()));
                        if let Err(v) = self.bc_write_real(bf, &bp, v)? {
                            let (loc, index) = (Self::full_loc(bf, bp.at), bp.index);
                            let place = Place { loc, index };
                            if place.index.is_some()
                                || !self.write_stored(&place.loc, &v, is_stored, true)?
                            {
                                let dims = bp.validated_dims;
                                self.write_place_with_validated_bounds(host, &place, dims, v)?;
                            }
                            (bp.at, bp.index) = (place.loc.into(), place.index);
                        }
                        if let Some((d, ret)) = ret {
                            sc.regs[d as usize] = BcReg::from_value(ret);
                        }
                    }
                    if keep_place {
                        sc.place_stack.push(bp);
                    } else if let Some((rows, cols)) = bp.index {
                        recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
                        recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
                    }
                }
                BcOp::PlaceIncDecPop { dst, op } => {
                    let bp = sc.place_stack.pop().expect("balanced place_stack");
                    let delta = if op.is_increment() { 1.0 } else { -1.0 };
                    let whole = bp.index.is_none();
                    if let Some(at) = bp.one_element().or(whole.then_some((0, 0)))
                        && let Some((cur, only_one)) = self.bc_cell(bf, &bp.at, at)
                        && (only_one || !whole)
                    {
                        let new = unary_real(cur, |y| y + delta);
                        self.bc_set_cell(&bp.at, at, new)?;
                        if let Some(d) = dst {
                            sc.regs[d as usize] =
                                BcReg::Real(if op.is_prefix() { new } else { cur });
                        }
                        pc += 1;
                        continue;
                    }
                    let place = Place {
                        loc: Self::full_loc(bf, bp.at),
                        index: bp.index,
                    };
                    let cur = self.read_place(host, &place)?;
                    let new = match &cur {
                        MataValue::RealMatrix(m) => {
                            MataValue::RealMatrix(m.try_map(|x| unary_real(*x, |y| y + delta))?)
                        }
                        other => {
                            return Err(real_required(&format!(
                                "{}{}",
                                op.symbol(),
                                other.type_name()
                            )));
                        }
                    };
                    if let Some(d) = dst {
                        let ret = if op.is_prefix() { new.clone() } else { cur };
                        self.write_place_with_validated_bounds(
                            host,
                            &place,
                            bp.validated_dims,
                            new,
                        )?;
                        sc.regs[d as usize] = BcReg::from_value(ret);
                    } else {
                        self.write_place_with_validated_bounds(
                            host,
                            &place,
                            bp.validated_dims,
                            new,
                        )?;
                    }
                    if let Some((rows, cols)) = place.index {
                        recycle_dimsel_idx(&mut sc.dim_idx_pool, rows, self.scratch_budget_bytes);
                        recycle_dimsel_idx(&mut sc.dim_idx_pool, cols, self.scratch_budget_bytes);
                    }
                }
                BcOp::CallDirectBegin {
                    callee_idx,
                    argc,
                    has_member_arg,
                    args_only_read,
                } => {
                    let takes_values = has_member_arg
                        && !PARALLEL_WORKER
                        && args_only_read
                        && self.callee_only_reads(fn_id, callee_idx);
                    if (!has_member_arg || takes_values)
                        && let Some(mut kit) = self.direct_kit(fn_id, pc, callee_idx, argc as usize)
                    {
                        kit.takes_values = takes_values;
                        pc += 1;
                        if PARALLEL_WORKER {
                            sc.wait_with(kit);
                        } else {
                            pc = self.go_on_with_kit(host, bf, sc, next_birth, kit, pc)?;
                        }
                        continue;
                    }
                    if let Some(after) =
                        self.bc_shortcut::<PARALLEL_WORKER>(host, fn_id, bf, sc, pc)?
                    {
                        pc = after;
                        continue;
                    }
                    if argc == 0
                        && let BcOp::CallExec { dst, .. } = ops[pc + 1]
                        && let Some(made) = self.another_struct(fn_id, callee_idx)
                    {
                        let made = made?;
                        if let Some(d) = dst {
                            sc.regs[d as usize] = BcReg::from_value(made);
                        }
                        pc += 2;
                        continue;
                    }
                    match self.bc_resolve_callee(host, fn_id, bf, callee_idx)? {
                        Some(CachedCallee::ThisNonVirtualMethod {
                            ctx_scope,
                            ctx_class,
                            target,
                            decl_scoped,
                        }) => {
                            let ctx = self.this_ctx().cloned().ok_or_else(|| {
                                MataError::Internal("method call without this_ctx".into())
                            })?;
                            let ((scope, class), target) = if ctx.scope == ctx_scope
                                && ctx.class == ctx_class
                                && (decl_scoped || self.active_ado_scope_arc().is_none())
                                && self
                                    .loc_node(&ctx.loc)?
                                    .instance()
                                    .is_some_and(|s| s.is_class())
                            {
                                target
                            } else {
                                let name = bf.callee_names[callee_idx as usize].as_ref();
                                self.resolve_method_call(
                                    &ctx.loc,
                                    Some((ctx.scope, ctx.class)),
                                    name,
                                    false,
                                    false,
                                )?
                            };
                            self.push_pending_arg_frame();
                            if let Err(e) = self.set_pending_receiver_loc(ctx.loc) {
                                self.discard_pending_arg_frame();
                                return Err(e);
                            }
                            sc.call_stack.push(BcCallFrame::PendingMethod {
                                scope,
                                class,
                                target,
                                tmp_recv_slot: None,
                            });
                        }
                        Some(CachedCallee::ThisMethod) => {
                            let name = bf.callee_names[callee_idx as usize].as_ref();
                            let ctx = self.this_ctx().cloned().ok_or_else(|| {
                                MataError::Internal(format!(
                                    "method call {name}() without this_ctx"
                                ))
                            })?;
                            let known = self.method_site(fn_id, pc, &ctx.loc);
                            let ((scope, class), target) = if let Some(known) = known {
                                known
                            } else {
                                let class = Some((ctx.scope, ctx.class));
                                let found =
                                    self.resolve_method_call(&ctx.loc, class, name, false, false)?;
                                self.keep_method_site(fn_id, pc, &ctx.loc, &found);
                                found
                            };
                            self.push_pending_arg_frame();
                            if let Err(e) = self.set_pending_receiver_loc(ctx.loc) {
                                self.discard_pending_arg_frame();
                                return Err(e);
                            }
                            sc.call_stack.push(BcCallFrame::PendingMethod {
                                scope,
                                class,
                                target,
                                tmp_recv_slot: None,
                            });
                        }
                        Some(CachedCallee::Builtin(entry))
                            if !has_member_arg
                                && entry
                                    .meta
                                    .arg_mode
                                    .mode_for_arity(argc as usize)
                                    .allows_readonly_ref()
                                && !entry
                                    .meta
                                    .effects
                                    .contains(crate::effects::BuiltinEffects::REENTERS_STATA)
                                && !entry
                                    .meta
                                    .effects
                                    .contains(crate::effects::BuiltinEffects::INVOKES_CALLBACK) =>
                        {
                            sc.call_stack.push(BcCallFrame::FastReadOnly {
                                entry,
                                stage_start: sc.stage_args.len(),
                            });
                        }
                        Some(CachedCallee::Builtin(entry)) => {
                            let pf_idx = self.push_pending_arg_frame();
                            sc.call_stack
                                .push(BcCallFrame::PendingBuiltin { entry, pf_idx });
                        }
                        Some(CachedCallee::User(target)) => {
                            self.push_pending_arg_frame();
                            sc.call_stack.push(BcCallFrame::PendingUser { target });
                        }
                        None | Some(CachedCallee::NewStruct(_)) => {
                            let raw_name = bf.callee_names[callee_idx as usize].as_ref();
                            let clean = raw_name.strip_prefix("::").unwrap_or(raw_name);
                            let name: Arc<str> = Arc::from(clean);
                            let is_class = self.lookup_class(name.as_ref()).is_some();
                            if argc == 0
                                && !is_class
                                && let BcOp::CallExec { dst, .. } = ops[pc + 1]
                            {
                                let made = self.construct_matrix_dims(host, clean, 1, 1, false)?;
                                self.keep_new_struct(fn_id, bf, callee_idx, &made);
                                if let Some(d) = dst {
                                    sc.regs[d as usize] = BcReg::from_value(made);
                                }
                                pc += 2;
                                continue;
                            }
                            self.push_pending_arg_frame();
                            sc.call_stack
                                .push(BcCallFrame::PendingCtor { name, is_class });
                        }
                    }
                }
                BcOp::CallMethodBegin { field_idx, argc } => {
                    if let Some(BcEol::At(BcLoc::Quick(obj))) = sc.eol_stack.last()
                        && obj.path.steps().is_empty()
                        && let Some(kit) = self.site_kit(fn_id, pc, obj.slot, argc as usize)
                    {
                        sc.eol_stack.pop();
                        pc += 1;
                        if PARALLEL_WORKER {
                            sc.wait_with(kit);
                        } else {
                            pc = self.go_on_with_kit(host, bf, sc, next_birth, kit, pc)?;
                        }
                        continue;
                    }
                    let name = bf.field_names[field_idx as usize].as_ref();
                    let info = bf.method_call_info(pc as u32);
                    let (obj, tmp_recv_slot) = match sc.eol_stack.pop().expect("balanced eol_stack")
                    {
                        BcEol::At(at) => (Self::full_loc(bf, at), None),
                        BcEol::Val(v) => {
                            let id = self.slots.alloc(v)?;
                            (Loc::slot(id), Some(id))
                        }
                    };
                    let known = self.method_site(fn_id, pc, &obj);
                    let ((scope, class), target) = if let Some(known) = known {
                        known
                    } else {
                        let (static_class, via_super, via_arrow) = match info {
                            Some(BcMethodCallInfo::Super) => {
                                let ctx = self.this_ctx().cloned().ok_or_else(|| {
                                    MataError::Internal("super method call without this_ctx".into())
                                })?;
                                let eval_scope = ctx.scope.as_deref();
                                let Some((parent_scope, parent)) = self
                                    .lookup_class_with_scope(&ctx.class, eval_scope)
                                    .and_then(|(_, d)| {
                                        let pname = d.extends.as_ref()?.name.as_str();
                                        let pscope = self
                                            .lookup_class_with_scope(pname, eval_scope)
                                            .and_then(|(s, _)| s);
                                        Some((pscope, Arc::from(pname)))
                                    })
                                else {
                                    if let Some(id) = tmp_recv_slot
                                        && (self.pinned.is_empty() || !self.pinned.contains(&id))
                                    {
                                        let _ = self.free_raw_slot(id);
                                    }
                                    return Err(MataError::runtime(
                                        3000,
                                        format!("class {} has no parent", ctx.class),
                                    ));
                                };
                                (Some((parent_scope, parent)), true, false)
                            }
                            Some(BcMethodCallInfo::StaticIdent { ident, arrow }) => {
                                let expected_depth = u8::from(*arrow);
                                let sc_opt = self
                                    .static_nominal_of_ident(ident.as_ref(), self.current_scope())
                                    .filter(|n| {
                                        n.kind == NominalKind::Class
                                            && n.ptr_depth == expected_depth
                                    })
                                    .map(|n| (n.scope, n.name));
                                (sc_opt, false, *arrow)
                            }
                            Some(BcMethodCallInfo::StaticChain { root, steps, arrow }) => (
                                self.resolve_bc_static_chain(root.as_ref(), steps, *arrow),
                                false,
                                *arrow,
                            ),
                            Some(BcMethodCallInfo::Arrow) => (None, false, true),
                            None => (None, false, false),
                        };
                        let found = match self.resolve_method_call(
                            &obj,
                            static_class,
                            name,
                            via_super,
                            via_arrow,
                        ) {
                            Ok(pair) => pair,
                            Err(e) => {
                                if let Some(id) = tmp_recv_slot
                                    && (self.pinned.is_empty() || !self.pinned.contains(&id))
                                {
                                    let _ = self.free_raw_slot(id);
                                }
                                return Err(e);
                            }
                        };
                        self.keep_method_site(fn_id, pc, &obj, &found);
                        found
                    };
                    self.push_pending_arg_frame();
                    if let Err(e) = self.set_pending_receiver_loc(obj) {
                        self.discard_pending_arg_frame();
                        if let Some(id) = tmp_recv_slot
                            && (self.pinned.is_empty() || !self.pinned.contains(&id))
                        {
                            let _ = self.free_raw_slot(id);
                        }
                        return Err(e);
                    }
                    sc.call_stack.push(BcCallFrame::PendingMethod {
                        scope,
                        class,
                        target,
                        tmp_recv_slot,
                    });
                }
                BcOp::CallIndirectBegin {
                    fp_reg,
                    consume_fp,
                    argc,
                } => {
                    if let Some(kit) = self.pointer_kit(&sc.regs[fp_reg as usize], argc as usize) {
                        pc += 1;
                        if PARALLEL_WORKER {
                            sc.wait_with(kit);
                        } else {
                            pc = self.go_on_with_kit(host, bf, sc, next_birth, kit, pc)?;
                        }
                        continue;
                    }
                    let p = self.bc_read_reg_value(host, &mut sc.regs, bf, fp_reg, consume_fp)?;
                    let name = match &p {
                        MataValue::Pointer(m) if m.is_scalar() => match &m.as_slice()[0] {
                            MataPointer::Function(name) => Arc::clone(name),
                            MataPointer::Null => {
                                return Err(MataError::NullPointer("call through NULL".into()));
                            }
                            MataPointer::Slot(_) | MataPointer::Path(_) => {
                                return Err(MataError::type_mismatch(
                                    "pointer to a variable called as a function",
                                ));
                            }
                        },
                        _ => {
                            return Err(MataError::TypeMismatch {
                                rc: RC_POINTER_REQUIRED,
                                message: "nonpointer found where function pointer required".into(),
                            });
                        }
                    };
                    if let Some(target) = self.lookup_function(name.as_ref()) {
                        self.push_pending_arg_frame();
                        sc.call_stack.push(BcCallFrame::PendingUser { target });
                    } else if (self.has_any_types()
                        || crate::assoc_class::is_builtin_class(name.as_ref()))
                        && (self.lookup_class(name.as_ref()).is_some()
                            || self
                                .lookup_struct_in(name.as_ref(), self.current_scope())
                                .is_some())
                    {
                        let is_class = self.lookup_class(name.as_ref()).is_some();
                        self.push_pending_arg_frame();
                        sc.call_stack
                            .push(BcCallFrame::PendingCtor { name, is_class });
                    } else if let Some(entry) = crate::stdlib::lookup_builtin(name.as_ref()) {
                        let pf_idx = self.push_pending_arg_frame();
                        sc.call_stack
                            .push(BcCallFrame::PendingBuiltin { entry, pf_idx });
                    } else if self.autoload_symbol(host, name.as_ref())? {
                        if let Some(target) = self.lookup_function(name.as_ref()) {
                            self.push_pending_arg_frame();
                            sc.call_stack.push(BcCallFrame::PendingUser { target });
                        } else if self.lookup_class(name.as_ref()).is_some()
                            || self
                                .lookup_struct_in(name.as_ref(), self.current_scope())
                                .is_some()
                        {
                            let is_class = self.lookup_class(name.as_ref()).is_some();
                            self.push_pending_arg_frame();
                            sc.call_stack
                                .push(BcCallFrame::PendingCtor { name, is_class });
                        } else {
                            return Err(MataError::UnresolvedFunction(name.to_string()));
                        }
                    } else {
                        return Err(MataError::UnresolvedFunction(name.to_string()));
                    }
                }
                BcOp::CallPushLocal { local } => {
                    if matches!(sc.call_stack.last(), Some(BcCallFrame::FastReadOnly { .. })) {
                        let li = local as usize;
                        if sc.regs[li].is_uninit() {
                            if sc.local_birth[li] == 0 {
                                sc.local_birth[li] = *next_birth;
                                *next_birth = next_birth.saturating_add(1);
                            }
                            sc.regs[li] = BcReg::Value(MataValue::default());
                        }
                        sc.stage_args.push(BcStageArg::Local(local));
                    } else if matches!(sc.call_stack.last(), Some(BcCallFrame::PendingCtor { .. }))
                    {
                        // Constructor dimension args evaluate by value (`S(unset)` -> r(3499)).
                        let v = self.bc_read_reg_value(host, &mut sc.regs, bf, local, false)?;
                        self.push_pending_arg(Arg::Temp(v));
                    } else {
                        let id = self.bc_promote_local(sc, next_birth, bf, local, true)?;
                        if let Some(BcCallFrame::Kit(kit)) = sc.call_stack.last_mut() {
                            kit.pass(BcReg::Slot(id));
                        } else {
                            self.push_pending_arg(Arg::Slot(id));
                        }
                    }
                }
                BcOp::CallPushEol => {
                    let eol = sc.eol_stack.pop().expect("balanced eol_stack");
                    if let Some(BcCallFrame::Kit(kit)) = sc.call_stack.last_mut()
                        && kit.takes_values
                        && let Some(x) = self.bc_eol_as_real(bf, &eol)
                    {
                        kit.pass(BcReg::Real(x));
                        pc += 1;
                        continue;
                    }
                    self.bc_without_kit(sc)?;
                    if matches!(sc.call_stack.last(), Some(BcCallFrame::PendingCtor { .. })) {
                        let v = match eol {
                            BcEol::At(at) => self.loc_value(host, &Self::full_loc(bf, at))?,
                            BcEol::Val(v) => Self::materialize(host, &v)?.into_owned(),
                        };
                        self.push_pending_arg(Arg::Temp(v));
                    } else {
                        match eol {
                            BcEol::At(at) => self.push_pending_loc_arg(Self::full_loc(bf, at))?,
                            BcEol::Val(v) => self.push_pending_arg(Arg::Temp(v)),
                        }
                    }
                }
                BcOp::CallPushTemp { src, consume_src } => {
                    if matches!(sc.call_stack.last(), Some(BcCallFrame::FastReadOnly { .. })) {
                        sc.stage_args.push(BcStageArg::Temp {
                            reg: src,
                            consume: consume_src,
                        });
                    } else if let Some(BcCallFrame::Kit(kit)) = sc.call_stack.last_mut()
                        && let BcReg::Real(x) = sc.regs[src as usize]
                    {
                        kit.pass(BcReg::Real(x));
                    } else {
                        let v = self.bc_read_reg_value(host, &mut sc.regs, bf, src, consume_src)?;
                        // `destroy()` of an object needs a variable
                        if bc_is_scalar_class(self, &v) {
                            self.bc_without_kit(sc)?;
                        }
                        if let Some(BcCallFrame::Kit(kit)) = sc.call_stack.last_mut() {
                            kit.pass(BcReg::from_value(v));
                        } else {
                            self.push_pending_arg(Arg::Temp(v));
                        }
                    }
                }
                BcOp::CallExec { dst, .. } => {
                    let val = match sc.call_stack.pop().expect("balanced call_stack") {
                        BcCallFrame::FastReadOnly { entry, stage_start } => {
                            let res = exec_fast_readonly_call(
                                self,
                                host,
                                entry,
                                &sc.regs,
                                &sc.stage_args[stage_start..],
                            );
                            let recycle = res.is_ok();
                            for sa in sc.stage_args.drain(stage_start..) {
                                if let BcStageArg::Temp { reg, consume: true } = sa
                                    && (reg as usize) >= bf.num_locals as usize
                                {
                                    let old = std::mem::replace(
                                        &mut sc.regs[reg as usize],
                                        BcReg::Uninit,
                                    );
                                    if recycle {
                                        self.bc_recycle_reg(old);
                                    }
                                }
                            }
                            res?
                        }
                        BcCallFrame::Kit(kit) => {
                            pc = self.go_on_with_kit(host, bf, sc, next_birth, kit, pc)?;
                            continue;
                        }
                        BcCallFrame::PendingUser { target } => {
                            let (arg_buf, _recv, owned) = self.pop_pending_arg_frame();
                            let res = self.call_user(host, &target, arg_buf, None);
                            self.free_pending_slots(owned);
                            res?
                        }
                        BcCallFrame::PendingBuiltin { entry, pf_idx } => {
                            let res =
                                crate::stdlib::call_builtin_pending(self, host, entry, pf_idx);
                            self.discard_pending_arg_frame();
                            res?
                        }
                        BcCallFrame::PendingCtor { name, is_class } => {
                            let (mut arg_buf, _recv, owned) = self.pop_pending_arg_frame();
                            let res =
                                self.bc_exec_ctor_args(host, name.as_ref(), &arg_buf, is_class);
                            arg_buf.clear();
                            self.arg_buf_pool.push(arg_buf);
                            self.free_pending_slots(owned);
                            res?
                        }
                        BcCallFrame::PendingMethod {
                            scope,
                            class,
                            target,
                            tmp_recv_slot,
                        } => {
                            let (mut arg_buf, receiver, mut owned) = self.pop_pending_arg_frame();
                            let res = match self.finish_pending_receiver_loc(receiver, &mut owned) {
                                Ok(this_loc) => self.call_user(
                                    host,
                                    &target,
                                    arg_buf,
                                    Some(ThisCtx {
                                        loc: this_loc,
                                        class,
                                        scope,
                                    }),
                                ),
                                Err(e) => {
                                    arg_buf.clear();
                                    self.arg_buf_pool.push(arg_buf);
                                    Err(e)
                                }
                            };
                            self.free_pending_slots(owned);
                            if let Some(id) = tmp_recv_slot
                                && (self.pinned.is_empty() || !self.pinned.contains(&id))
                            {
                                let _ = self.free_raw_slot(id);
                            }
                            res?
                        }
                    };
                    if let Some(d) = dst {
                        sc.regs[d as usize] = BcReg::from_value(val);
                    }
                }
                BcOp::TouchLocal { local } => {
                    let li = local as usize;
                    if sc.regs[li].is_uninit() {
                        if sc.local_birth[li] == 0 {
                            sc.local_birth[li] = *next_birth;
                            *next_birth = next_birth.saturating_add(1);
                        }
                        sc.regs[li] = BcReg::Value(MataValue::default());
                    }
                }
                BcOp::JumpIfNotOptBuiltin { callee_idx, target } => {
                    if !matches!(
                        self.bc_resolve_callee(host, fn_id, bf, callee_idx),
                        Ok(Some(CachedCallee::Builtin(_)))
                    ) {
                        pc = target as usize;
                        continue;
                    }
                }
                BcOp::ValidateElemConform { lhs, rhs, op } => {
                    self.bc_validate_elem_conform(host, &sc.regs, bf, lhs, rhs, op)?;
                }
                BcOp::ValidateTransposable { reg } => {
                    self.bc_validate_transposable(host, &sc.regs, bf, reg)?;
                }
                BcOp::ValidateJTile {
                    r,
                    c,
                    v,
                    fallback_dst,
                } => {
                    self.bc_validate_j_tile(host, bf, &mut sc.regs, r, c, v, fallback_dst)?;
                }
                BcOp::FusedTransposeMul {
                    dst,
                    lhs,
                    rhs,
                    transpose_lhs,
                    transpose_rhs,
                    consume_lhs,
                    consume_rhs,
                } => {
                    if let (Some(a), Some(b)) = (
                        Self::bc_reg_real_matrix_ref(
                            &self.slots,
                            self.active_member_args,
                            &self.frames,
                            &self.suspended_frames,
                            &sc.regs,
                            lhs,
                        ),
                        Self::bc_reg_real_matrix_ref(
                            &self.slots,
                            self.active_member_args,
                            &self.frames,
                            &self.suspended_frames,
                            &sc.regs,
                            rhs,
                        ),
                    ) && !a.is_scalar()
                        && !b.is_scalar()
                    {
                        let fast_res: Option<MataResult<(RealMatrix, bool)>> =
                            match (transpose_lhs, transpose_rhs) {
                                (true, false)
                                    if a.rows() == b.rows()
                                        && a.cols() >= 1
                                        && a.rows() >= 1
                                        && b.cols() >= 1 =>
                                {
                                    Some(crate::simd_kernels::matmul_tn_simd(
                                        a,
                                        b,
                                        Some(&mut self.scratch_pool),
                                    ))
                                }
                                (false, true)
                                    if a.cols() == b.cols()
                                        && a.rows() >= 1
                                        && a.cols() >= 1
                                        && b.rows() >= 1 =>
                                {
                                    Some(
                                        crate::simd_kernels::matmul_with_turned_rhs(
                                            a,
                                            b,
                                            false,
                                            Some(&mut self.scratch_pool),
                                        )
                                        .map(|m| (m, false)),
                                    )
                                }
                                (true, true)
                                    if a.rows() == b.cols()
                                        && a.cols() >= 1
                                        && a.rows() >= 1
                                        && b.rows() >= 1 =>
                                {
                                    Some(
                                        crate::simd_kernels::matmul_with_turned_rhs(
                                            a,
                                            b,
                                            true,
                                            Some(&mut self.scratch_pool),
                                        )
                                        .map(|m| (m, false)),
                                    )
                                }
                                _ => None,
                            };
                        if let Some(res) = fast_res {
                            let (out, used_simd) = match res {
                                Ok(pair) => pair,
                                Err(e) => {
                                    if e.stata_rc() == 3900 {
                                        self.scratch_pool.clear();
                                    }
                                    return Err(e);
                                }
                            };
                            self.record_lazy_transpose_op();
                            if used_simd {
                                self.record_simd_op();
                            }
                            let num_locals = bf.num_locals as usize;
                            if lhs == rhs {
                                if consume_lhs || consume_rhs {
                                    self.bc_recycle_consumed_reg(&mut sc.regs, lhs, num_locals);
                                }
                            } else {
                                if consume_lhs {
                                    self.bc_recycle_consumed_reg(&mut sc.regs, lhs, num_locals);
                                }
                                if consume_rhs {
                                    self.bc_recycle_consumed_reg(&mut sc.regs, rhs, num_locals);
                                }
                            }
                            sc.regs[dst as usize] = BcReg::from_value(MataValue::RealMatrix(out));
                            pc += 1;
                            continue;
                        }
                    }
                    let out = self.bc_exec_fused_transpose_mul(
                        host,
                        bf,
                        &mut sc.regs,
                        lhs,
                        rhs,
                        transpose_lhs,
                        transpose_rhs,
                        consume_lhs,
                        consume_rhs,
                    )?;
                    sc.regs[dst as usize] = BcReg::from_value(out);
                }
                BcOp::FusedTransposeReduce {
                    dst,
                    src,
                    consume_src,
                    kind,
                } => {
                    let out = self.bc_exec_fused_transpose_reduce(
                        host,
                        bf,
                        &mut sc.regs,
                        src,
                        consume_src,
                        kind,
                    )?;
                    sc.regs[dst as usize] = BcReg::from_value(out);
                }
                BcOp::FusedTransposeElem {
                    dst,
                    lhs,
                    rhs,
                    op,
                    transpose_lhs,
                    consume_lhs,
                    consume_rhs,
                } => {
                    let out = self.bc_exec_fused_transpose_elem(
                        host,
                        bf,
                        &mut sc.regs,
                        lhs,
                        rhs,
                        op,
                        transpose_lhs,
                        consume_lhs,
                        consume_rhs,
                    )?;
                    sc.regs[dst as usize] = BcReg::from_value(out);
                }
                BcOp::FusedColSumProd {
                    dst,
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                } => {
                    let out = self.bc_exec_fused_colsum_prod(
                        host,
                        bf,
                        &mut sc.regs,
                        lhs,
                        rhs,
                        consume_lhs,
                        consume_rhs,
                    )?;
                    sc.regs[dst as usize] = BcReg::from_value(out);
                }
                BcOp::FusedTileCompare {
                    dst,
                    r,
                    c,
                    v,
                    m,
                    fallback,
                    cmp_op,
                    j_is_lhs,
                    wrap_mean,
                    consume_r,
                    consume_c,
                    consume_v,
                    consume_m,
                } => {
                    let out = self.bc_exec_fused_tile_compare(
                        host,
                        bf,
                        &mut sc.regs,
                        r,
                        c,
                        v,
                        m,
                        fallback,
                        cmp_op,
                        j_is_lhs,
                        wrap_mean,
                        consume_r,
                        consume_c,
                        consume_v,
                        consume_m,
                    )?;
                    sc.regs[dst as usize] = BcReg::from_value(out);
                }
                BcOp::FusedSelectCompare {
                    dst,
                    x,
                    cmp_lhs,
                    cmp_rhs,
                    cmp_op,
                    consume_x,
                    consume_lhs,
                    consume_rhs,
                } => {
                    let out = self.bc_exec_fused_select_compare(
                        host,
                        bf,
                        &mut sc.regs,
                        x,
                        cmp_lhs,
                        cmp_rhs,
                        cmp_op,
                        consume_x,
                        consume_lhs,
                        consume_rhs,
                    )?;
                    sc.regs[dst as usize] = BcReg::from_value(out);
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
                    if let (Some(av), Some(bv), Some(cv)) = (
                        self.bc_reg_as_real(&sc.regs, a),
                        self.bc_reg_as_real(&sc.regs, b),
                        self.bc_reg_as_real(&sc.regs, c),
                    ) && let Some(t1) = scalar_binary_real(op1, av, bv)
                        && let Some(res) = if stage1_on_left {
                            scalar_binary_real(op2, t1, cv)
                        } else {
                            scalar_binary_real(op2, cv, t1)
                        }
                    {
                        let nl = bf.num_locals as usize;
                        if consume_a && (a as usize) >= nl {
                            sc.regs[a as usize] = BcReg::Uninit;
                        }
                        if consume_b && (b as usize) >= nl {
                            sc.regs[b as usize] = BcReg::Uninit;
                        }
                        if consume_c && (c as usize) >= nl {
                            sc.regs[c as usize] = BcReg::Uninit;
                        }
                        sc.regs[dst as usize] = BcReg::Real(res);
                        pc += 1;
                        continue;
                    }
                    let out = self.bc_exec_fused_elem_ternary(
                        host,
                        bf,
                        &mut sc.regs,
                        a,
                        b,
                        c,
                        op1,
                        op2,
                        stage1_on_left,
                        consume_a,
                        consume_b,
                        consume_c,
                    )?;
                    sc.regs[dst as usize] = BcReg::from_value(out);
                }
            }
            pc += 1;
        }
        Ok(MataValue::Void)
    }

    // -- T05 out-of-line helpers (`#[inline(never)]` preserves WASM depth-200 stack headroom) --

    fn bc_inspect_reg_shape_kind(
        &self,
        host: &mut dyn MataHost,
        regs: &[BcReg],
        bf: &BytecodeFunc,
        reg: u16,
    ) -> MataResult<(BcValKind, (usize, usize))> {
        let mut classify = |v: &MataValue| -> MataResult<(BcValKind, (usize, usize))> {
            match v {
                MataValue::RealMatrix(m) => Ok((BcValKind::Real, m.shape())),
                MataValue::Void => Ok((BcValKind::Void, (0, 0))),
                MataValue::ComplexMatrix(m) => Ok((BcValKind::Complex, m.shape())),
                MataValue::StringMatrix(m) => Ok((BcValKind::String, m.shape())),
                MataValue::View(vw) => {
                    // O(1) validity & bounds check matching `Self::materialize` without allocating.
                    let _ = host.view_read_mut(vw, Some(&[]), Some(&[]))?;
                    match vw.kind() {
                        ViewKind::Numeric => Ok((BcValKind::Real, v.shape())),
                        ViewKind::String => Ok((BcValKind::String, v.shape())),
                    }
                }
                MataValue::Pointer(m) => Ok((BcValKind::Pointer, m.shape())),
                MataValue::Struct(m) => Ok((BcValKind::Struct, m.shape())),
                MataValue::AssocArray(_) => Ok((BcValKind::AssocArray, (0, 0))),
            }
        };
        match &regs[reg as usize] {
            BcReg::Uninit => {
                if (reg as usize) < bf.num_locals as usize {
                    Ok((BcValKind::Real, (0, 0)))
                } else {
                    Err(MataError::Internal(format!(
                        "uninitialized temp register r{reg}"
                    )))
                }
            }
            BcReg::Real(_) => Ok((BcValKind::Real, (1, 1))),
            BcReg::Value(v) => classify(v),
            BcReg::Slot(id) => match self.loc_node(&Loc::slot(*id))? {
                Node::Value(v) => classify(v),
                Node::Elem(_) => Ok((BcValKind::Struct, (1, 1))),
            },
        }
    }

    #[inline(never)]
    fn bc_validate_transposable(
        &self,
        host: &mut dyn MataHost,
        regs: &[BcReg],
        bf: &BytecodeFunc,
        reg: u16,
    ) -> MataResult<()> {
        let (kind, _) = self.bc_inspect_reg_shape_kind(host, regs, bf, reg)?;
        match kind {
            BcValKind::Real
            | BcValKind::Complex
            | BcValKind::String
            | BcValKind::Pointer
            | BcValKind::Struct => Ok(()),
            BcValKind::Void | BcValKind::AssocArray => Err(MataError::type_mismatch(format!(
                "{} cannot be transposed",
                kind.type_name()
            ))),
        }
    }

    #[inline(never)]
    fn bc_validate_elem_conform(
        &self,
        host: &mut dyn MataHost,
        regs: &[BcReg],
        bf: &BytecodeFunc,
        lhs: u16,
        rhs: u16,
        op: BinaryOp,
    ) -> MataResult<()> {
        let (lk, ls) = match self.bc_inspect_reg_shape_kind(host, regs, bf, lhs)? {
            (BcValKind::Void, _) => (BcValKind::Real, (0, 0)),
            other => other,
        };
        let (rk, rs) = match self.bc_inspect_reg_shape_kind(host, regs, bf, rhs)? {
            (BcValKind::Void, _) => (BcValKind::Real, (0, 0)),
            other => other,
        };
        let colon = matches!(
            op,
            BinaryOp::ColonAdd | BinaryOp::ColonSub | BinaryOp::ColonMul | BinaryOp::ColonDiv
        );
        let allow_string_add = matches!(op, BinaryOp::Add | BinaryOp::ColonAdd);
        let elem_size = match (lk, rk) {
            (BcValKind::Real, BcValKind::Real) => std::mem::size_of::<MataReal>(),
            (BcValKind::Complex, BcValKind::Complex)
            | (BcValKind::Real, BcValKind::Complex)
            | (BcValKind::Complex, BcValKind::Real) => std::mem::size_of::<MataComplex>(),
            (BcValKind::String, BcValKind::String) if allow_string_add => {
                std::mem::size_of::<crate::value::MataString>()
            }
            (BcValKind::String, BcValKind::Real) | (BcValKind::Real, BcValKind::String)
                if op == BinaryOp::ColonMul =>
            {
                std::mem::size_of::<crate::value::MataString>()
            }
            (BcValKind::Pointer, BcValKind::Real) if !colon && ls == (1, 1) => {
                return Err(MataError::NotImplemented("pointer arithmetic".into()));
            }
            _ if colon => return Err(super::nonreal(op.symbol())),
            _ => {
                return Err(MataError::type_mismatch(format!(
                    "{} {} {}",
                    lk.type_name(),
                    op.symbol(),
                    rk.type_name()
                )));
            }
        };
        if !colon && ls != rs {
            return Err(conformability(format!(
                "{} x {} {} {} x {}",
                ls.0,
                ls.1,
                op.symbol(),
                rs.0,
                rs.1
            )));
        }
        let (or, oc) = colon_shape(ls, rs)?;
        let _ = check_virtual_alloc(or, oc, elem_size)?;
        Ok(())
    }

    /// Validate one count argument of `J(r, c, v)` with the exact error precedence of `Call::count`:
    /// real required (`r(3253)`), scalar required (`r(3204)`), non-missing/non-negative (`r(3300)`),
    /// and representable as `usize` (`r(3900)`).
    fn bc_parse_j_count(val: &MataValue) -> MataResult<usize> {
        let MataValue::RealMatrix(m) = val else {
            return Err(real_required("J()"));
        };
        let s = m.as_scalar_copy().ok_or_else(|| scalar_required("J()"))?;
        let Some(f) = s.value() else {
            return Err(MataError::runtime(3300, "J(): argument out of range"));
        };
        f64_to_count_usize(f, "J()")
    }

    /// Check if validated `(r_cnt, c_cnt, v_val)` qualifies for zero-alloc `J(r, c, v)` tile fusion,
    /// returning `Some((out_r, out_c))` when eligible.
    fn bc_j_tile_eligible_counts(
        r_cnt: usize,
        c_cnt: usize,
        v_val: &MataValue,
    ) -> Option<(usize, usize)> {
        #[cfg(target_arch = "wasm32")]
        const FUSED_J_MAX_ELEMS: usize = 2 * 1024 * 1024;
        #[cfg(not(target_arch = "wasm32"))]
        const FUSED_J_MAX_ELEMS: usize = 8 * 1024 * 1024;

        let MataValue::RealMatrix(vm) = v_val else {
            return None;
        };
        if r_cnt == 0 || c_cnt == 0 {
            return None;
        }
        let (vr, vc) = vm.shape();
        if !(vm.is_scalar() || (c_cnt == 1 && vr == 1 && vc >= 1)) {
            return None;
        }
        let out_r = r_cnt.checked_mul(vr)?;
        let out_c = c_cnt.checked_mul(vc)?;
        let len = check_virtual_alloc(out_r, out_c, std::mem::size_of::<MataReal>()).ok()?;
        if len > FUSED_J_MAX_ELEMS {
            return None;
        }
        Some((out_r, out_c))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_validate_j_tile(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        r: u16,
        c: u16,
        v: u16,
        fallback_dst: u16,
    ) -> MataResult<()> {
        // Mirror `call_builtin_entry` + `b_j` strictly left-to-right: interrupt/trace first, then
        // read & validate `r` (`c.count(0)?`) before reading `c`, validate `c` (`c.count(1)?`)
        // before reading `v`, and only then read `v` (`c.value(2)?`).
        if host.is_interrupted() {
            return Err(MataError::Interrupted);
        }
        let j_entry = crate::stdlib::lookup_builtin("J").expect("J builtin");
        self.trace_builtin_call(host, j_entry.id, j_entry.name);
        let rv = self.bc_read_reg_value(host, regs, bf, r, false)?;
        let r_cnt = Self::bc_parse_j_count(&rv)?;
        let cv = self.bc_read_reg_value(host, regs, bf, c, false)?;
        let c_cnt = Self::bc_parse_j_count(&cv)?;
        let vv = self.bc_read_reg_value(host, regs, bf, v, false)?;
        if Self::bc_j_tile_eligible_counts(r_cnt, c_cnt, &vv).is_some() {
            regs[fallback_dst as usize] = BcReg::Uninit;
            return Ok(());
        }
        // Not eligible for zero-alloc fusion (e.g., impossible shape `J(1e9, 1e9, 0)` -> r(3900),
        // non-real, or zero dim): materialize `J` eagerly BEFORE `M` evaluates without re-tracing.
        let j_val = crate::stdlib::eval_j_counts(self, r_cnt, c_cnt, &vv)?;
        regs[fallback_dst as usize] = BcReg::from_value(j_val);
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_exec_fused_tile_compare(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        r: u16,
        c: u16,
        v: u16,
        m: u16,
        fallback: u16,
        cmp_op: BinaryOp,
        j_is_lhs: bool,
        wrap_mean: bool,
        consume_r: bool,
        consume_c: bool,
        consume_v: bool,
        consume_m: bool,
    ) -> MataResult<MataValue> {
        let simd_cmp = to_simd_cmp_op(cmp_op).expect("FusedTileCompare requires colon cmp op");
        let j_entry = crate::stdlib::lookup_builtin("J").expect("J builtin");
        let mean_entry =
            wrap_mean.then(|| crate::stdlib::lookup_builtin("mean").expect("mean builtin"));
        let num_locals = bf.num_locals as usize;

        if j_is_lhs && !regs[fallback as usize].is_uninit() {
            if consume_r && (r as usize) >= num_locals {
                self.bc_recycle_consumed_reg(regs, r, num_locals);
            }
            if consume_c && (c as usize) >= num_locals {
                self.bc_recycle_consumed_reg(regs, c, num_locals);
            }
            if consume_v && (v as usize) >= num_locals {
                self.bc_recycle_consumed_reg(regs, v, num_locals);
            }
            let j_val = self.bc_read_reg_value(host, regs, bf, fallback, true)?;
            let m_val = self.bc_read_reg_value(host, regs, bf, m, consume_m)?;
            let cmp_val = self.eval_binary_op(cmp_op, j_val, m_val)?;
            return match mean_entry {
                Some(entry) => {
                    crate::stdlib::call_builtin_entry(self, host, entry, &[Arg::Temp(cmp_val)])
                }
                None => Ok(cmp_val),
            };
        }

        // Preserve exact unfused `b_j` argument read/validation order:
        // - `j_is_lhs`: `ValidateJTile` already traced `J` and validated `r, c, v`; read `r, c, v, m`.
        // - `!j_is_lhs`: read `m` first, then interrupt/trace `J`, then validate `r` before reading
        //   `c`, validate `c` before reading `v`, and only then read `v`.
        let (r_cnt, c_cnt, vv, mv) = if j_is_lhs {
            let rv =
                self.bc_read_reg_value(host, regs, bf, r, consume_r && r != c && r != v && r != m)?;
            let r_cnt = Self::bc_parse_j_count(&rv)?;
            let cv = self.bc_read_reg_value(host, regs, bf, c, consume_c && c != v && c != m)?;
            let c_cnt = Self::bc_parse_j_count(&cv)?;
            let vv = self.bc_read_reg_value(host, regs, bf, v, consume_v && v != m)?;
            let mv = self.bc_read_reg_value(host, regs, bf, m, consume_m)?;
            (r_cnt, c_cnt, vv, mv)
        } else {
            let mv = self.bc_read_reg_value(host, regs, bf, m, consume_m)?;
            if host.is_interrupted() {
                return Err(MataError::Interrupted);
            }
            self.trace_builtin_call(host, j_entry.id, j_entry.name);
            let rv = self.bc_read_reg_value(host, regs, bf, r, consume_r && r != c && r != v)?;
            let r_cnt = Self::bc_parse_j_count(&rv)?;
            let cv = self.bc_read_reg_value(host, regs, bf, c, consume_c && c != v)?;
            let c_cnt = Self::bc_parse_j_count(&cv)?;
            let vv = self.bc_read_reg_value(host, regs, bf, v, consume_v)?;
            (r_cnt, c_cnt, vv, mv)
        };

        if let Some((out_r, out_c)) = Self::bc_j_tile_eligible_counts(r_cnt, c_cnt, &vv)
            && let (MataValue::RealMatrix(v_mat), MataValue::RealMatrix(m_mat)) = (&vv, &mv)
            && m_mat.shape() == (out_r, out_c)
        {
            if let Some(entry) = mean_entry {
                if host.is_interrupted() {
                    return Err(MataError::Interrupted);
                }
                self.trace_builtin_call(host, entry.id, entry.name);
                let (out, used_simd) =
                    crate::simd_kernels::mean_tile_compare_simd(v_mat, m_mat, simd_cmp, j_is_lhs)?;
                self.record_fused_op();
                if used_simd {
                    self.record_simd_op();
                }
                if let MataValue::RealMatrix(v_mat) = vv {
                    self.recycle_real_matrix_bounded(v_mat);
                }
                if let MataValue::RealMatrix(m_mat) = mv {
                    self.recycle_real_matrix_bounded(m_mat);
                }
                return Ok(MataValue::RealMatrix(out));
            }
            let (out, used_simd) = crate::simd_kernels::tile_compare_simd(
                v_mat,
                m_mat,
                simd_cmp,
                j_is_lhs,
                Some(&mut self.scratch_pool),
            )?;
            self.record_fused_op();
            if used_simd {
                self.record_simd_op();
            }
            if let MataValue::RealMatrix(v_mat) = vv {
                self.recycle_real_matrix_bounded(v_mat);
            }
            if let MataValue::RealMatrix(m_mat) = mv {
                self.recycle_real_matrix_bounded(m_mat);
            }
            return Ok(MataValue::RealMatrix(out));
        }

        // Exact fallback without double-tracing `J`: both branches already validated `(r_cnt, c_cnt)`.
        let j_val = crate::stdlib::eval_j_counts(self, r_cnt, c_cnt, &vv)?;
        let cmp_val = if j_is_lhs {
            self.eval_binary_op(cmp_op, j_val, mv)?
        } else {
            self.eval_binary_op(cmp_op, mv, j_val)?
        };
        match mean_entry {
            Some(entry) => {
                crate::stdlib::call_builtin_entry(self, host, entry, &[Arg::Temp(cmp_val)])
            }
            None => Ok(cmp_val),
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_exec_fused_transpose_mul(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        lhs: u16,
        rhs: u16,
        transpose_lhs: bool,
        transpose_rhs: bool,
        consume_lhs: bool,
        consume_rhs: bool,
    ) -> MataResult<MataValue> {
        let av = self.bc_read_reg_value(host, regs, bf, lhs, consume_lhs && lhs != rhs)?;
        let bv = self.bc_read_reg_value(host, regs, bf, rhs, consume_rhs)?;
        self.transpose_mul(av, bv, transpose_lhs, transpose_rhs)
    }

    /// `av * bv`, of which one or both are to be transposed first.
    pub(super) fn transpose_mul(
        &mut self,
        av: MataValue,
        bv: MataValue,
        transpose_lhs: bool,
        transpose_rhs: bool,
    ) -> MataResult<MataValue> {
        if let (MataValue::RealMatrix(a), MataValue::RealMatrix(b)) = (&av, &bv)
            && !a.is_scalar()
            && !b.is_scalar()
        {
            match (transpose_lhs, transpose_rhs) {
                (true, false)
                    if a.rows() == b.rows() && a.cols() >= 1 && a.rows() >= 1 && b.cols() >= 1 =>
                {
                    let (out, used_simd) =
                        crate::simd_kernels::matmul_tn_simd(a, b, Some(&mut self.scratch_pool))?;
                    self.record_lazy_transpose_op();
                    if used_simd {
                        self.record_simd_op();
                    }
                    if let MataValue::RealMatrix(a) = av {
                        self.recycle_real_matrix_bounded(a);
                    }
                    if let MataValue::RealMatrix(b) = bv {
                        self.recycle_real_matrix_bounded(b);
                    }
                    return Ok(MataValue::RealMatrix(out));
                }
                (false, true)
                    if a.cols() == b.cols() && a.rows() >= 1 && a.cols() >= 1 && b.rows() >= 1 =>
                {
                    let out = crate::simd_kernels::matmul_with_turned_rhs(
                        a,
                        b,
                        false,
                        Some(&mut self.scratch_pool),
                    )?;
                    self.record_lazy_transpose_op();
                    if let MataValue::RealMatrix(a) = av {
                        self.recycle_real_matrix_bounded(a);
                    }
                    if let MataValue::RealMatrix(b) = bv {
                        self.recycle_real_matrix_bounded(b);
                    }
                    return Ok(MataValue::RealMatrix(out));
                }
                (true, true)
                    if a.rows() == b.cols() && a.cols() >= 1 && a.rows() >= 1 && b.rows() >= 1 =>
                {
                    let out = crate::simd_kernels::matmul_with_turned_rhs(
                        a,
                        b,
                        true,
                        Some(&mut self.scratch_pool),
                    )?;
                    self.record_lazy_transpose_op();
                    if let MataValue::RealMatrix(a) = av {
                        self.recycle_real_matrix_bounded(a);
                    }
                    if let MataValue::RealMatrix(b) = bv {
                        self.recycle_real_matrix_bounded(b);
                    }
                    return Ok(MataValue::RealMatrix(out));
                }
                _ => {}
            }
        }
        let a_eff = if transpose_lhs {
            self.eval_transpose_value(&av)?
        } else {
            av
        };
        let b_eff = if transpose_rhs {
            self.eval_transpose_value(&bv)?
        } else {
            bv
        };
        self.eval_binary_op(BinaryOp::Mul, a_eff, b_eff)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_exec_fused_transpose_reduce(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        src: u16,
        consume_src: bool,
        kind: BcTransposeReduceKind,
    ) -> MataResult<MataValue> {
        let sv = self.bc_read_reg_value(host, regs, bf, src, consume_src)?;
        let name = match kind {
            BcTransposeReduceKind::RowSum => "rowsum",
            BcTransposeReduceKind::ColSum => "colsum",
            BcTransposeReduceKind::Mean => "mean",
        };
        let entry = crate::stdlib::lookup_builtin(name).expect("reduction builtin");
        if let MataValue::RealMatrix(a) = &sv
            && !a.has_missing()
        {
            if host.is_interrupted() {
                return Err(MataError::Interrupted);
            }
            self.trace_builtin_call(host, entry.id, entry.name);
            let (out, used_simd) = match kind {
                BcTransposeReduceKind::RowSum => {
                    let (r, c) = a.shape();
                    if c == 0 {
                        (Matrix::empty(0, 1)?, false)
                    } else if r == 0 {
                        (Matrix::filled(c, 1, MataReal::ZERO)?, false)
                    } else {
                        let (cs, used_simd) = crate::simd_kernels::colsum_finite_simd(a)?;
                        (cs.reshape(c, 1)?, used_simd)
                    }
                }
                BcTransposeReduceKind::ColSum => {
                    crate::simd_kernels::colsum_transpose_finite_simd(a)?
                }
                BcTransposeReduceKind::Mean => crate::simd_kernels::mean_transpose_finite_simd(a)?,
            };
            self.record_lazy_transpose_op();
            if used_simd {
                self.record_simd_op();
            }
            if let MataValue::RealMatrix(a) = sv {
                self.recycle_real_matrix_bounded(a);
            }
            return Ok(MataValue::RealMatrix(out));
        }
        let t = self.eval_transpose_value(&sv)?;
        crate::stdlib::call_builtin_entry(self, host, entry, &[Arg::Temp(t)])
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_exec_fused_transpose_elem(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        lhs: u16,
        rhs: u16,
        op: BinaryOp,
        transpose_lhs: bool,
        consume_lhs: bool,
        consume_rhs: bool,
    ) -> MataResult<MataValue> {
        let av = self.bc_read_reg_value(host, regs, bf, lhs, consume_lhs && lhs != rhs)?;
        let bv = self.bc_read_reg_value(host, regs, bf, rhs, consume_rhs)?;
        if let (MataValue::RealMatrix(a), MataValue::RealMatrix(b)) = (&av, &bv)
            && let Some(stage2_op) = to_fused_stage2_op(op)
        {
            let (tr_mat, other_mat, a_on_left) = if transpose_lhs {
                (a, b, true)
            } else {
                (b, a, false)
            };
            let missing_ok = matches!(stage2_op, FusedStage2Op::Cmp(_))
                || (!tr_mat.has_missing() && !other_mat.has_missing());
            if missing_ok
                && tr_mat.rows() >= 1
                && tr_mat.cols() >= 1
                && other_mat.shape() == (tr_mat.cols(), tr_mat.rows())
            {
                let out = crate::simd_kernels::transpose_elem_finite(
                    tr_mat,
                    other_mat,
                    stage2_op,
                    a_on_left,
                    Some(&mut self.scratch_pool),
                )?;
                self.record_lazy_transpose_op();
                if let MataValue::RealMatrix(a) = av {
                    self.recycle_real_matrix_bounded(a);
                }
                if let MataValue::RealMatrix(b) = bv {
                    self.recycle_real_matrix_bounded(b);
                }
                return Ok(MataValue::RealMatrix(out));
            }
        }
        let (a_eff, b_eff) = if transpose_lhs {
            (self.eval_transpose_value(&av)?, bv)
        } else {
            (av, self.eval_transpose_value(&bv)?)
        };
        self.eval_binary_op(op, a_eff, b_eff)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_exec_fused_colsum_prod(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        lhs: u16,
        rhs: u16,
        consume_lhs: bool,
        consume_rhs: bool,
    ) -> MataResult<MataValue> {
        let av = self.bc_read_reg_value(host, regs, bf, lhs, consume_lhs && lhs != rhs)?;
        let bv = self.bc_read_reg_value(host, regs, bf, rhs, consume_rhs)?;
        let entry = crate::stdlib::lookup_builtin("colsum").expect("colsum builtin");
        if let (MataValue::RealMatrix(x), MataValue::RealMatrix(y)) = (&av, &bv)
            && x.shape() == y.shape()
            && !x.has_missing()
            && !y.has_missing()
        {
            if host.is_interrupted() {
                return Err(MataError::Interrupted);
            }
            self.trace_builtin_call(host, entry.id, entry.name);
            let (out, used_simd) = crate::simd_kernels::colsum_prod_finite_simd(x, y)?;
            self.record_fused_op();
            if used_simd {
                self.record_simd_op();
            }
            if let MataValue::RealMatrix(x) = av {
                self.recycle_real_matrix_bounded(x);
            }
            if let MataValue::RealMatrix(y) = bv {
                self.recycle_real_matrix_bounded(y);
            }
            return Ok(MataValue::RealMatrix(out));
        }
        let prod = self.eval_binary_op(BinaryOp::ColonMul, av, bv)?;
        crate::stdlib::call_builtin_entry(self, host, entry, &[Arg::Temp(prod)])
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_exec_fused_select_compare(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        x: u16,
        cmp_lhs: u16,
        cmp_rhs: u16,
        cmp_op: BinaryOp,
        consume_x: bool,
        consume_lhs: bool,
        consume_rhs: bool,
    ) -> MataResult<MataValue> {
        // Mirror unfused `select(x, cmp_lhs :<cmp> cmp_rhs)` strictly: evaluate and validate the
        // second argument (`cmp_lhs :<cmp> cmp_rhs`) BEFORE reading bare-identifier `x` inside
        // `b_select` (`c.value(0)?`). Non-identifier `x` was already evaluated eagerly before
        // `cmp_lhs`/`cmp_rhs` during compilation.
        let av = self.bc_read_reg_value(
            host,
            regs,
            bf,
            cmp_lhs,
            consume_lhs && cmp_lhs != cmp_rhs && cmp_lhs != x,
        )?;
        let bv = self.bc_read_reg_value(host, regs, bf, cmp_rhs, consume_rhs && cmp_rhs != x)?;
        let entry = crate::stdlib::lookup_builtin("select").expect("select builtin");
        if let (MataValue::RealMatrix(a), MataValue::RealMatrix(b)) = (&av, &bv)
            && let Some(simd_cmp) = to_simd_cmp_op(cmp_op)
            && (a.shape() == b.shape() || a.is_scalar() || b.is_scalar())
        {
            let (vr, vc) = colon_shape(a.shape(), b.shape())?;
            if host.is_interrupted() {
                return Err(MataError::Interrupted);
            }
            self.trace_builtin_call(host, entry.id, entry.name);
            let xv = self.bc_read_reg_value(host, regs, bf, x, consume_x)?;
            let (by_row, by_col) = crate::stdlib::select_direction(xv.shape(), (vr, vc))?;
            let n = vr * vc;
            let a_s = a.as_slice();
            let b_s = b.as_slice();
            let a_sc = a.is_scalar();
            let b_sc = b.is_scalar();
            let mut keep: Vec<usize> = Vec::new();
            for i in 0..n {
                let lhs_d = a_s[if a_sc { 0 } else { i }].to_stata_double();
                let rhs_d = b_s[if b_sc { 0 } else { i }].to_stata_double();
                if crate::simd_kernels::apply_cmp_scalar(simd_cmp, lhs_d, rhs_d) {
                    if keep.len() == keep.capacity() {
                        let grow = keep.len().max(64);
                        if keep.try_reserve(grow).is_err() {
                            if crate::scratch_pool::evict_thread_scratch_pools() {
                                keep.try_reserve(grow).map_err(|_| {
                                    MataError::host(3900, "select(): out of memory")
                                })?;
                            } else {
                                return Err(MataError::host(3900, "select(): out of memory"));
                            }
                        }
                    }
                    keep.push(i);
                }
            }
            self.record_fused_op();
            let keep = &keep[..];
            let out = select_value(&xv, by_row.then_some(keep), by_col.then_some(keep))?;
            if let MataValue::RealMatrix(xm) = xv {
                self.recycle_real_matrix_bounded(xm);
            }
            if let MataValue::RealMatrix(am) = av {
                self.recycle_real_matrix_bounded(am);
            }
            if let MataValue::RealMatrix(bm) = bv {
                self.recycle_real_matrix_bounded(bm);
            }
            return Ok(out);
        }
        let cond = self.eval_binary_op(cmp_op, av, bv)?;
        if host.is_interrupted() {
            return Err(MataError::Interrupted);
        }
        self.trace_builtin_call(host, entry.id, entry.name);
        let xv = self.bc_read_reg_value(host, regs, bf, x, consume_x)?;
        crate::stdlib::call_builtin_entry(self, host, entry, &[Arg::Temp(xv), Arg::Temp(cond)])
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn bc_exec_fused_elem_ternary(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        regs: &mut [BcReg],
        a: u16,
        b: u16,
        c: u16,
        op1: BinaryOp,
        op2: BinaryOp,
        stage1_on_left: bool,
        consume_a: bool,
        consume_b: bool,
        consume_c: bool,
    ) -> MataResult<MataValue> {
        // Preserve exact left-to-right operand read error precedence (`a, b, c` for
        // `(a op1 b) op2 c` vs `c, a, b` for `c op2 (a op1 b)`).
        let (av, bv, cv) = if stage1_on_left {
            let av = self.bc_read_reg_value(host, regs, bf, a, consume_a && a != b && a != c)?;
            let bv = self.bc_read_reg_value(host, regs, bf, b, consume_b && b != a && b != c)?;
            let cv = self.bc_read_reg_value(host, regs, bf, c, consume_c && c != a && c != b)?;
            (av, bv, cv)
        } else {
            let cv = self.bc_read_reg_value(host, regs, bf, c, consume_c && c != a && c != b)?;
            let av = self.bc_read_reg_value(host, regs, bf, a, consume_a && a != b && a != c)?;
            let bv = self.bc_read_reg_value(host, regs, bf, b, consume_b && b != a && b != c)?;
            (av, bv, cv)
        };
        if let (Some(s1), Some(s2)) = (to_simd_bin_op(op1), to_fused_stage2_op(op2))
            && let (MataValue::RealMatrix(am), MataValue::RealMatrix(bm), MataValue::RealMatrix(cm)) =
                (&av, &bv, &cv)
            && am.shape() == bm.shape()
            && am.shape() == cm.shape()
            && !am.has_missing()
            && !bm.has_missing()
            && !cm.has_missing()
        {
            let (MataValue::RealMatrix(am), MataValue::RealMatrix(bm), MataValue::RealMatrix(cm)) =
                (av, bv, cv)
            else {
                unreachable!()
            };
            let allow_scratch = !self.in_parallel_worker
                || self
                    .scratch_pool
                    .retained_bytes()
                    .saturating_add(am.len().saturating_mul(2).max(64).saturating_mul(24))
                    <= self.scratch_budget_bytes;
            let (out, used_simd, cow_reused) = crate::simd_kernels::fused_elem_ternary_owned(
                am,
                bm,
                cm,
                s1,
                s2,
                stage1_on_left,
                allow_scratch.then_some(&mut self.scratch_pool),
            )?;
            if self.in_parallel_worker {
                self.enforce_scratch_budget();
            }
            self.record_fused_op();
            if used_simd {
                self.record_simd_op();
            }
            self.record_cow_outcome(cow_reused);
            return Ok(MataValue::RealMatrix(out));
        }
        let t1 = self.eval_binary_op(op1, av, bv)?;
        if stage1_on_left {
            self.eval_binary_op(op2, t1, cv)
        } else {
            self.eval_binary_op(op2, cv, t1)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn bc_read_indexed_local(
        &mut self,
        host: &mut dyn MataHost,
        regs: &[BcReg],
        _bf: &BytecodeFunc,
        local: u16,
        rows: &DimSel,
        rows_validated_dim: usize,
        cols: &DimSel,
        cols_validated_dim: usize,
    ) -> MataResult<BcReg> {
        let mut read_val =
            |pool: &mut crate::scratch_pool::ScratchPool, v: &MataValue| -> MataResult<BcReg> {
                match v {
                    MataValue::RealMatrix(m) => {
                        if let (DimSel::One(r), DimSel::One(c)) = (rows, cols) {
                            let (mr, mc) = m.shape();
                            if *r >= mr || *c >= mc {
                                return Err(MataError::IndexOutOfBounds(format!(
                                    "[{}, {}] of a {mr} x {mc} matrix",
                                    r + 1,
                                    c + 1
                                )));
                            }
                            return Ok(BcReg::Real(m.as_slice()[*r * mc + *c]));
                        }
                        Ok(BcReg::from_value(MataValue::RealMatrix(
                            select_real_matrix_dimsel_with_validated_bounds(
                                m,
                                rows,
                                rows_validated_dim,
                                cols,
                                cols_validated_dim,
                                Some(pool),
                            )?,
                        )))
                    }
                    MataValue::View(view) => {
                        Ok(BcReg::from_value(view_read_dimsel(host, view, rows, cols)?))
                    }
                    other => Ok(BcReg::from_value(select_value_dimsel(other, rows, cols)?)),
                }
            };
        match &regs[local as usize] {
            BcReg::Uninit => read_val(&mut self.scratch_pool, &MataValue::default()),
            BcReg::Real(r) => read_val(
                &mut self.scratch_pool,
                &MataValue::RealMatrix(Matrix::scalar(*r)),
            ),
            BcReg::Value(v) => read_val(&mut self.scratch_pool, v),
            BcReg::Slot(id) => {
                let id = *id;
                if self.attached_member_loc(id).is_some() {
                    let owned = match self.loc_node(&Loc::slot(id))? {
                        Node::Value(v) => v.clone(),
                        Node::Elem(s) => MataValue::structure(s.clone()),
                    };
                    read_val(&mut self.scratch_pool, &owned)
                } else {
                    let v = self.slots.get(id)?;
                    read_val(&mut self.scratch_pool, v)
                }
            }
        }
    }

    #[inline]
    fn bc_try_cached_field<'a>(
        &self,
        fn_id: u32,
        ic_idx: u16,
        s: &'a crate::value::MataStruct,
    ) -> Option<&'a MataValue> {
        let ic = self
            .bc_field_ics
            .get(fn_id as usize)?
            .get(ic_idx as usize)?;
        let cached_layout = ic.layout.as_ref()?;
        Arc::ptr_eq(cached_layout, s.layout()).then(|| &s.field_values()[ic.field_pos])
    }

    #[inline]
    pub(super) fn bc_store_field_ic(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        ic_idx: u16,
        layout: &Arc<StructLayout>,
        pos: usize,
    ) {
        let fn_i = fn_id as usize;
        if self.bc_field_ics.len() <= fn_i {
            self.bc_field_ics.resize_with(fn_i + 1, Vec::new);
        }
        let table = &mut self.bc_field_ics[fn_i];
        if table.len() < bf.field_ic_count as usize {
            table.resize_with(bf.field_ic_count as usize, FieldIc::default);
        }
        table[ic_idx as usize] = FieldIc {
            layout: Some(Arc::clone(layout)),
            field_pos: pos,
        };
    }

    #[cold]
    pub(super) fn bc_update_field_ic(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        ic_idx: u16,
        s: &crate::value::MataStruct,
        field: &str,
        bare_shadow: Option<Option<&str>>,
    ) -> MataResult<usize> {
        let pos = if let Some(shadow) = bare_shadow {
            shadow
                .and_then(|q| s.layout().field_index(q))
                .or_else(|| s.layout().field_index(field))
        } else {
            s.layout().field_index(field)
        }
        .ok_or_else(|| {
            MataError::runtime(3000, format!("{} has no member {field}", s.type_name()))
        })?;
        if !s.is_class() || bare_shadow.is_some() {
            self.bc_store_field_ic(fn_id, bf, ic_idx, s.layout(), pos);
        }
        Ok(pos)
    }

    #[inline]
    fn member_name(bf: &BytecodeFunc, field_idx: u16, qualified: bool) -> &Arc<str> {
        match bf.bare_this_field_shadows.get(field_idx as usize) {
            Some(Some(Some(name))) if qualified => name,
            _ => &bf.field_names[field_idx as usize],
        }
    }

    /// `at` with its members by name.
    fn full_loc(bf: &BytecodeFunc, at: BcLoc) -> Loc {
        let quick = match at {
            BcLoc::Full(loc) => return loc,
            BcLoc::Quick(quick) => quick,
        };
        let mut path = Vec::with_capacity(quick.path.steps().len());
        path.extend(quick.path.steps().iter().map(|step| match *step {
            QuickStep::Member {
                field_idx,
                qualified,
                ..
            } => PathStep::Field(Arc::clone(Self::member_name(bf, field_idx, qualified))),
            QuickStep::Element(i) => PathStep::Elem(i as usize),
        }));
        Loc {
            slot: quick.slot,
            path,
        }
    }

    /// The node at `at`. `None` if a step does not fit any more, for example because a subscript
    /// has changed the variable: then the walk by name knows what that means.
    #[inline]
    fn quick_node(&self, bf: &BytecodeFunc, at: &QuickLoc) -> Option<Node<'_>> {
        let mut node = self.loc_node_parts(at.slot, &[]).ok()?;
        for step in at.path.steps() {
            node = match (*step, node) {
                (
                    QuickStep::Member {
                        pos,
                        field_idx,
                        qualified,
                    },
                    node,
                ) => {
                    let s = node.into_instance()?;
                    let name = s.field_names().get(pos as usize)?;
                    if **name != **Self::member_name(bf, field_idx, qualified) {
                        return None;
                    }
                    Node::Value(&s.field_values()[pos as usize])
                }
                (QuickStep::Element(i), Node::Value(MataValue::Struct(m))) => {
                    Node::Elem(m.as_slice().get(i as usize)?)
                }
                _ => return None,
            };
        }
        Some(node)
    }

    #[inline]
    fn bc_node(&self, bf: &BytecodeFunc, at: &BcLoc) -> MataResult<Node<'_>> {
        match at {
            BcLoc::Full(loc) => self.loc_node(loc),
            BcLoc::Quick(quick) => match self.quick_node(bf, quick) {
                Some(node) => Ok(node),
                None => self.loc_node(&Self::full_loc(bf, BcLoc::Quick(*quick))),
            },
        }
    }

    /// The number there, if it is a real scalar.
    #[inline]
    fn bc_eol_as_real(&self, bf: &BytecodeFunc, eol: &BcEol) -> Option<MataReal> {
        let value = match eol {
            BcEol::At(at) => match self.bc_node(bf, at).ok()? {
                Node::Value(value) => value,
                Node::Elem(_) => return None,
            },
            BcEol::Val(value) => value,
        };
        match value {
            MataValue::RealMatrix(m) => m.as_scalar_copy(),
            _ => None,
        }
    }

    /// The node that [`quick_node`](Self::quick_node) has just found there.
    #[inline]
    fn quick_node_mut(&mut self, slot: VarSlotId, path: &QuickPath) -> MataResult<NodeMut<'_>> {
        let mut node = self.loc_node_mut_parts(slot, &[])?;
        for step in path.steps() {
            node = match (*step, node) {
                (QuickStep::Element(i), NodeMut::Value(MataValue::Struct(m))) => {
                    NodeMut::Elem(&mut m.try_make_mut()?[i as usize])
                }
                (QuickStep::Member { pos, .. }, node) => {
                    let s = match node {
                        NodeMut::Value(MataValue::Struct(m)) => &mut m.try_make_mut()?[0],
                        NodeMut::Elem(s) => s,
                        NodeMut::Value(_) => unreachable!("an instance, as `quick_node` found"),
                    };
                    let value = s.try_field_mut_by_index(pos as usize)?;
                    NodeMut::Value(value.expect("a member, as `quick_node` found"))
                }
                _ => unreachable!("a struct matrix, as `quick_node` found"),
            };
        }
        Ok(node)
    }

    #[inline]
    fn bc_node_mut(&mut self, at: &BcLoc) -> MataResult<NodeMut<'_>> {
        match at {
            BcLoc::Full(loc) => self.loc_node_mut(loc),
            BcLoc::Quick(quick) => self.quick_node_mut(quick.slot, &quick.path),
        }
    }

    /// Member `field_idx` of the instance at `base`.
    #[inline]
    fn bc_member(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        base: BcLoc,
        field_idx: u16,
        ic_idx: u16,
    ) -> MataResult<BcLoc> {
        if let BcLoc::Quick(quick) = &base
            && let Some(node) = self.quick_node(bf, quick)
            && let Some(s) = node.into_instance()
            && let Some(pos) = self.bc_try_cached_field_pos(fn_id, ic_idx, s)
            && let Ok(at) = u32::try_from(pos)
        {
            let shadow = bf.bare_this_field_shadow(field_idx).flatten();
            let step = QuickStep::Member {
                pos: at,
                field_idx,
                qualified: shadow.is_some_and(|name| s.field_names()[pos] == name),
            };
            if let Some(child) = quick.child(step) {
                return Ok(BcLoc::Quick(child));
            }
        }
        self.bc_member_by_name(fn_id, bf, base, field_idx, ic_idx)
    }

    #[inline(never)]
    fn bc_member_by_name(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        base: BcLoc,
        field_idx: u16,
        ic_idx: u16,
    ) -> MataResult<BcLoc> {
        let quick = match &base {
            BcLoc::Quick(quick) => Some(*quick),
            BcLoc::Full(_) => None,
        };
        let base = Self::full_loc(bf, base);
        let field = bf.field_names[field_idx as usize].as_ref();
        let loc = if let Some(shadow) = bf.bare_this_field_shadow(field_idx) {
            self.bc_bare_this_field_loc(base, field, shadow)?
        } else {
            self.member_loc(base, field)?
        };
        // A static member is a variable of its own, and not a part of the instance
        if let Some(quick) = quick
            && loc.path.len() == quick.path.steps().len() + 1
            && let Some(PathStep::Field(name)) = loc.path.last()
            && let Some(s) = self.quick_node(bf, &quick).and_then(Node::into_instance)
            && let Some(pos) = s.layout().field_index(name)
        {
            let layout = Arc::clone(s.layout());
            self.bc_store_field_ic(fn_id, bf, ic_idx, &layout, pos);
        }
        Ok(loc.into())
    }

    /// The element that two scalar subscripts pick from the struct or class matrix at `at`.
    #[inline]
    fn bc_struct_element(
        &self,
        bf: &BytecodeFunc,
        at: &BcLoc,
        rows: &DimSel,
        cols: &DimSel,
    ) -> Option<QuickLoc> {
        if let BcLoc::Quick(quick) = at
            && let (&DimSel::One(row), &DimSel::One(col)) = (rows, cols)
            && let Some(Node::Value(MataValue::Struct(m))) = self.quick_node(bf, quick)
            && row < m.rows()
            && col < m.cols()
        {
            return quick.child(QuickStep::Element(
                u32::try_from(row * m.cols() + col).ok()?,
            ));
        }
        None
    }

    /// The value of the cell `(row, col)` if a real matrix with that cell is at `at`, and whether it
    /// is the only one.
    #[inline]
    fn bc_cell(
        &self,
        bf: &BytecodeFunc,
        at: &BcLoc,
        (row, col): (usize, usize),
    ) -> Option<(MataReal, bool)> {
        match self.bc_node(bf, at) {
            Ok(Node::Value(MataValue::RealMatrix(m))) if row < m.rows() && col < m.cols() => {
                Some((m.as_slice()[row * m.cols() + col], m.is_scalar()))
            }
            _ => None,
        }
    }

    /// Write a cell that [`bc_cell`](Self::bc_cell) has just found.
    #[inline]
    fn bc_set_cell(
        &mut self,
        at: &BcLoc,
        (row, col): (usize, usize),
        value: MataReal,
    ) -> MataResult<()> {
        match self.bc_node_mut(at)? {
            NodeMut::Value(MataValue::RealMatrix(m)) => m.set_real(row, col, value),
            _ => unreachable!("a real matrix, as `bc_cell` found"),
        }
    }

    /// The value at `at` ([`loc_value`](Self::loc_value)).
    #[inline]
    fn bc_loc_value(
        &self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        at: &BcLoc,
    ) -> MataResult<BcReg> {
        if let Some((value, true)) = self.bc_cell(bf, at, (0, 0)) {
            return Ok(BcReg::Real(value));
        }
        let value = Self::node_value(host, self.bc_node(bf, at)?)?;
        Ok(BcReg::from_value(value))
    }

    /// What a place holds ([`read_place`](Self::read_place)).
    #[inline]
    fn bc_read_place(
        &self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        place: &BcPlace,
    ) -> MataResult<BcReg> {
        if place.index.is_none() {
            return self.bc_loc_value(host, bf, &place.at);
        }
        if let Some(cell) = place.one_element()
            && let Some((value, _)) = self.bc_cell(bf, &place.at, cell)
        {
            return Ok(BcReg::Real(value));
        }
        let node = self.bc_node(bf, &place.at)?;
        Self::read_node(host, node, place.index.as_ref()).map(BcReg::from_value)
    }

    /// Write `value` if it is a real matrix that goes into a real matrix, a member. Every other
    /// case is for [`write_place_with_validated_bounds`](Self::write_place_with_validated_bounds),
    /// and gets `value` back.
    fn bc_write_real(
        &mut self,
        bf: &BytecodeFunc,
        place: &BcPlace,
        value: MataValue,
    ) -> MataResult<Result<(), MataValue>> {
        let is_member = matches!(&place.at, BcLoc::Quick(quick) if !quick.path.steps().is_empty());
        if !is_member
            || self.has_live_member_refs()
            || !matches!(value, MataValue::RealMatrix(_))
            || !matches!(
                self.bc_node(bf, &place.at),
                Ok(Node::Value(MataValue::RealMatrix(_)))
            )
        {
            return Ok(Err(value));
        }
        let NodeMut::Value(target) = self.bc_node_mut(&place.at)? else {
            unreachable!("a value, as seen above");
        };
        let Some((rows, cols)) = &place.index else {
            *target = value;
            return Ok(Ok(()));
        };
        let (rows_val, cols_val) = place.validated_dims;
        assign_elements_dimsel_with_validated_bounds(
            target, rows, rows_val, cols, cols_val, value,
        )?;
        Ok(Ok(()))
    }

    /// Do the run of instructions that starts at `pc` in one step, if there is a
    /// [shortcut](crate::shortcuts) for it and the values are of the usual kind. Returns the
    /// instruction after the run.
    #[inline]
    fn bc_shortcut<const PARALLEL_WORKER: bool>(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        pc: usize,
    ) -> MataResult<Option<usize>> {
        let Some(shortcut) = bf.shortcuts.at(pc) else {
            return Ok(None);
        };
        // The write that a join waits for has to come from the instructions themselves.
        if sc.waiting_join.is_some() {
            return Ok(None);
        }
        let done = match &shortcut.work {
            Work::Cell {
                local,
                steps,
                at,
                purpose,
            } => {
                let part = (*local, steps.as_slice(), at.as_ref());
                if let CellUse::Read { dst } = *purpose {
                    self.bc_read_cell(fn_id, bf, sc, part, dst)
                } else if PARALLEL_WORKER {
                    false // what a worker writes is collected
                } else {
                    self.bc_change_cell(fn_id, bf, sc, part, *purpose)?
                }
            }
            Work::Call {
                callee_idx,
                args,
                dst,
            } => self.bc_call_of_reals(host, fn_id, bf, sc, *callee_idx, args, *dst)?,
        };
        Ok(done.then_some(shortcut.after as usize))
    }

    #[inline]
    fn bc_operand(&self, bf: &BytecodeFunc, regs: &[BcReg], operand: &Operand) -> Option<MataReal> {
        let leaf = |leaf: Leaf| match leaf {
            Leaf::Reg(reg) => self.bc_reg_as_real(regs, reg),
            Leaf::Const(k) => Some(bf.const_reals[k as usize]),
        };
        match *operand {
            Operand::Leaf(only) => leaf(only),
            Operand::Binary(op, a, b) => scalar_binary_real(op, leaf(a)?, leaf(b)?),
        }
    }

    /// Row and column (from 0) of a cell that a matrix of this shape has.
    #[inline]
    fn bc_cell_at(
        &self,
        bf: &BytecodeFunc,
        regs: &[BcReg],
        at: &CellAt,
        (rows, cols): (usize, usize),
    ) -> Option<(usize, usize)> {
        let index = |operand: &Operand, dim: usize| {
            let k = self.bc_operand(bf, regs, operand)?.value()?.trunc();
            (k >= 1.0 && k <= dim as f64).then(|| k as usize - 1)
        };
        match &at.col {
            Some(col) => Some((index(&at.row, rows)?, index(col, cols)?)),
            None if rows == 1 => Some((0, index(&at.row, cols)?)),
            None if cols == 1 => Some((index(&at.row, rows)?, 0)),
            None => None,
        }
    }

    /// The cell that a shortcut is about: the matrix it is in, its row and its column. The steps to
    /// the matrix go to `path`.
    #[inline]
    fn bc_find_cell<'a>(
        &'a self,
        fn_id: u32,
        bf: &BytecodeFunc,
        regs: &'a [BcReg],
        (local, steps, at): (u16, &[Step], Option<&CellAt>),
        path: &mut QuickPath,
    ) -> Option<(&'a RealMatrix, usize, usize)> {
        let mut node = match &regs[local as usize] {
            BcReg::Value(v) => Node::Value(v),
            BcReg::Slot(id) => self.loc_node_parts(*id, &[]).ok()?,
            BcReg::Uninit | BcReg::Real(_) => return None,
        };
        for step in steps {
            let next;
            (node, next) = match step {
                Step::Member { ic_idx } => {
                    let s = node.into_instance()?;
                    let pos = self.bc_try_cached_field_pos(fn_id, *ic_idx, s)?;
                    let next = QuickStep::Member {
                        pos: u32::try_from(pos).ok()?,
                        field_idx: 0,
                        qualified: false,
                    };
                    (Node::Value(&s.field_values()[pos]), next)
                }
                Step::Element(at) => {
                    let Node::Value(MataValue::Struct(m)) = node else {
                        return None;
                    };
                    let (row, col) = self.bc_cell_at(bf, regs, at, m.shape())?;
                    let i = row * m.cols() + col;
                    let next = QuickStep::Element(u32::try_from(i).ok()?);
                    (Node::Elem(&m.as_slice()[i]), next)
                }
            };
            path.push(next)?;
        }
        let Node::Value(MataValue::RealMatrix(m)) = node else {
            return None;
        };
        let (row, col) = match at {
            Some(at) => self.bc_cell_at(bf, regs, at, m.shape())?,
            None => m.is_scalar().then_some((0, 0))?,
        };
        Some((m, row, col))
    }

    #[inline(never)]
    fn bc_read_cell(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        part: (u16, &[Step], Option<&CellAt>),
        dst: u16,
    ) -> bool {
        let mut path = QuickPath::EMPTY;
        let Some((m, row, col)) = self.bc_find_cell(fn_id, bf, &sc.regs, part, &mut path) else {
            return false;
        };
        let value = BcReg::Real(m.as_slice()[row * m.cols() + col]);
        let old = std::mem::replace(&mut sc.regs[dst as usize], value);
        self.bc_recycle_reg(old);
        true
    }

    #[inline(never)]
    fn bc_change_cell(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        part: (u16, &[Step], Option<&CellAt>),
        purpose: CellUse,
    ) -> MataResult<bool> {
        let mut path = QuickPath::EMPTY;
        let Some((m, row, col)) = self.bc_find_cell(fn_id, bf, &sc.regs, part, &mut path) else {
            return Ok(false);
        };
        let (new, dst, result) = match purpose {
            CellUse::Write { src, expr_dst } => match self.bc_reg_as_real(&sc.regs, src) {
                Some(value) => (value, expr_dst, value),
                None => return Ok(false),
            },
            CellUse::IncDec { op, dst } => {
                let old = m.as_slice()[row * m.cols() + col];
                let delta = if op.is_increment() { 1.0 } else { -1.0 };
                let new = unary_real(old, |x| x + delta);
                (new, dst, if op.is_prefix() { new } else { old })
            }
            CellUse::Read { .. } => return Ok(false),
        };
        let target = match &mut sc.regs[part.0 as usize] {
            BcReg::Slot(id) => self.quick_node_mut(*id, &path)?,
            // A member is changed where its variable is, and a register is none
            BcReg::Value(v) if part.1.is_empty() => NodeMut::Value(v),
            _ => return Ok(false),
        };
        let NodeMut::Value(MataValue::RealMatrix(m)) = target else {
            unreachable!("a real matrix, as `bc_find_cell` found");
        };
        m.set_real(row, col, new)?;
        if let Some(d) = dst {
            sc.regs[d as usize] = BcReg::Real(result);
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn bc_call_of_reals(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        callee_idx: u16,
        (x, y): &(Operand, Option<Operand>),
        dst: Option<u16>,
    ) -> MataResult<bool> {
        let callees = self.resolved_callees.get(fn_id as usize);
        let Some(Some(CachedCallee::Builtin(entry))) =
            callees.and_then(|c| c.get(callee_idx as usize))
        else {
            return Ok(false);
        };
        let (id, name) = (entry.id, entry.name);
        let Some(of_reals) = entry.of_scalars(y.is_some()) else {
            return Ok(false);
        };
        let Some(x) = self.bc_operand(bf, &sc.regs, x) else {
            return Ok(false);
        };
        let y = match y {
            Some(y) => match self.bc_operand(bf, &sc.regs, y) {
                Some(y) => Some(y),
                None => return Ok(false),
            },
            None => None,
        };
        let value = of_reals.call(x, y);
        if host.is_interrupted() {
            return Err(MataError::Interrupted);
        }
        self.trace_builtin_call(host, id, name);
        if let Some(d) = dst {
            sc.regs[d as usize] = BcReg::Real(value);
        }
        Ok(true)
    }

    /// Resolve a bare `this` instance field onto `loc` (`shadow_qualified` before `field`,
    /// matching `name_loc` without repeating visibility checks already verified for `ctx.class`).
    fn bc_bare_this_field_loc(
        &self,
        loc: Loc,
        field: &str,
        shadow: Option<&str>,
    ) -> MataResult<Loc> {
        let actual = if let Some(q) = shadow {
            let has_q = if loc.path.is_empty() && self.attached_member_loc(loc.slot).is_none() {
                matches!(
                    self.slots.get(loc.slot)?,
                    MataValue::Struct(m)
                        if m.is_scalar()
                            && m.as_slice()[0].class_chain().len() > 1
                            && m.as_slice()[0].field(q).is_some()
                )
            } else {
                self.loc_node(&loc)?
                    .instance()
                    .is_some_and(|s| s.class_chain().len() > 1 && s.field(q).is_some())
            };
            if has_q { q } else { field }
        } else {
            field
        };
        Ok(loc.child(PathStep::Field(actual.into())))
    }

    /// Borrow the underlying [`MataStruct`] and `is_scalar` flag for a register- or slot-held
    /// (including attached `MemberArg`) local without allocating a `Loc` or hashing field names.
    #[inline]
    fn bc_local_struct_ref<'a>(
        &'a self,
        regs: &'a [BcReg],
        local: u16,
        field: &str,
    ) -> MataResult<(&'a crate::value::MataStruct, bool)> {
        let base_val: &MataValue = match &regs[local as usize] {
            BcReg::Uninit | BcReg::Real(_) => {
                return Err(MataError::type_mismatch(format!(
                    "{field}: real found where struct required"
                )));
            }
            BcReg::Value(v) => v,
            BcReg::Slot(id) => {
                if let Some(attached) = self.attached_member_loc(*id) {
                    match self.loc_node(attached)? {
                        Node::Elem(s) => return Ok((s, true)),
                        Node::Value(v) => v,
                    }
                } else {
                    self.slots.get(*id)?
                }
            }
        };
        let MataValue::Struct(m) = base_val else {
            return Err(MataError::type_mismatch(format!(
                "{field}: {} found where struct required",
                base_val.type_name()
            )));
        };
        let Some(s) = m.as_slice().first() else {
            return Err(scalar_required(field));
        };
        Ok((s, m.is_scalar()))
    }

    #[allow(clippy::too_many_arguments)]
    fn bc_get_field_local(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        regs: &[BcReg],
        local: u16,
        field_idx: u16,
        ic_idx: u16,
    ) -> MataResult<BcReg> {
        let field = bf.field_names[field_idx as usize].as_ref();
        let bare_shadow = bf.bare_this_field_shadow(field_idx);
        let (s, is_scalar) = self.bc_local_struct_ref(regs, local, field)?;
        if (!s.is_class() || is_scalar)
            && let Some(fv) = self.bc_try_cached_field(fn_id, ic_idx, s)
        {
            if let MataValue::RealMatrix(rm) = fv
                && let Some(r) = rm.as_scalar_copy()
            {
                return Ok(BcReg::Real(r));
            }
            return Ok(BcReg::from_value(Self::materialize(host, fv)?.into_owned()));
        }
        if s.is_class() && is_scalar && bare_shadow.is_none() {
            let class = Arc::clone(s.type_name_arc());
            let inst_scope = s.class_scope_arc().cloned();
            let pos_opt = s.layout().field_index(field);
            let is_static = pos_opt.is_none();
            let inst_chain = is_static.then(|| Arc::clone(s.class_chain_arc()));
            let layout = Arc::clone(s.layout());
            let fv_opt = pos_opt.map(|pos| s.field_values()[pos].clone());
            if let Some(sid) = self.resolve_class_member_access(
                &class,
                inst_scope.as_ref(),
                inst_chain.as_deref().unwrap_or(&[]),
                field,
                is_static,
            )? {
                return Ok(BcReg::from_value(self.loc_value(host, &Loc::slot(sid))?));
            }
            let pos = pos_opt.ok_or_else(|| {
                MataError::runtime(3000, format!("{class} has no member {field}"))
            })?;
            self.bc_store_field_ic(fn_id, bf, ic_idx, &layout, pos);
            let fv = fv_opt.expect("pos_opt was Some");
            if let MataValue::RealMatrix(rm) = &fv
                && let Some(r) = rm.as_scalar_copy()
            {
                return Ok(BcReg::Real(r));
            }
            return Ok(BcReg::from_value(
                Self::materialize(host, &fv)?.into_owned(),
            ));
        }
        let s_clone = s.clone();
        let pos = self.bc_update_field_ic(fn_id, bf, ic_idx, &s_clone, field, bare_shadow)?;
        let fv = &s_clone.field_values()[pos];
        if let MataValue::RealMatrix(rm) = fv
            && let Some(r) = rm.as_scalar_copy()
        {
            return Ok(BcReg::Real(r));
        }
        Ok(BcReg::from_value(Self::materialize(host, fv)?.into_owned()))
    }

    fn bc_field_local_shape(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        regs: &[BcReg],
        local: u16,
        field_idx: u16,
        ic_idx: u16,
    ) -> MataResult<(usize, usize)> {
        let field = bf.field_names[field_idx as usize].as_ref();
        let bare_shadow = bf.bare_this_field_shadow(field_idx);
        let (s, is_scalar) = self.bc_local_struct_ref(regs, local, field)?;
        if (!s.is_class() || is_scalar)
            && let Some(fv) = self.bc_try_cached_field(fn_id, ic_idx, s)
        {
            return Ok(fv.shape());
        }
        if s.is_class() && is_scalar && bare_shadow.is_none() {
            let class = Arc::clone(s.type_name_arc());
            let inst_scope = s.class_scope_arc().cloned();
            let pos_opt = s.layout().field_index(field);
            let is_static = pos_opt.is_none();
            let inst_chain = is_static.then(|| Arc::clone(s.class_chain_arc()));
            let layout = Arc::clone(s.layout());
            let shape_opt = pos_opt.map(|pos| s.field_values()[pos].shape());
            if let Some(sid) = self.resolve_class_member_access(
                &class,
                inst_scope.as_ref(),
                inst_chain.as_deref().unwrap_or(&[]),
                field,
                is_static,
            )? {
                return Ok(self.loc_node(&Loc::slot(sid))?.shape());
            }
            let pos = pos_opt.ok_or_else(|| {
                MataError::runtime(3000, format!("{class} has no member {field}"))
            })?;
            self.bc_store_field_ic(fn_id, bf, ic_idx, &layout, pos);
            return Ok(shape_opt.expect("pos_opt was Some"));
        }
        let s_clone = s.clone();
        let pos = self.bc_update_field_ic(fn_id, bf, ic_idx, &s_clone, field, bare_shadow)?;
        Ok(s_clone.field_values()[pos].shape())
    }

    #[allow(clippy::too_many_arguments)]
    fn bc_get_field_elem_local(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        regs: &[BcReg],
        local: u16,
        field_idx: u16,
        ic_idx: u16,
        rows: &DimSel,
        rows_validated_dim: usize,
        cols: &DimSel,
        cols_validated_dim: usize,
        is_pushed: bool,
    ) -> MataResult<Option<BcReg>> {
        let field = bf.field_names[field_idx as usize].as_ref();
        let bare_shadow = bf.bare_this_field_shadow(field_idx);
        let mut read_fv = |fv: &MataValue| -> MataResult<Option<BcReg>> {
            let val = match fv {
                MataValue::Struct(_) if is_pushed => return Ok(None),
                MataValue::RealMatrix(m) => {
                    if let (DimSel::One(r), DimSel::One(c)) = (rows, cols) {
                        let (mr, mc) = m.shape();
                        if *r >= mr || *c >= mc {
                            return Err(MataError::IndexOutOfBounds(format!(
                                "[{}, {}] of a {mr} x {mc} matrix",
                                r + 1,
                                c + 1
                            )));
                        }
                        return Ok(Some(BcReg::Real(m.as_slice()[*r * mc + *c])));
                    }
                    MataValue::RealMatrix(select_real_matrix_dimsel_with_validated_bounds(
                        m,
                        rows,
                        rows_validated_dim,
                        cols,
                        cols_validated_dim,
                        None,
                    )?)
                }
                MataValue::View(view) => view_read_dimsel(host, view, rows, cols)?,
                other => select_value_dimsel(other, rows, cols)?,
            };
            Ok(Some(BcReg::from_value(val)))
        };
        let (s, is_scalar) = self.bc_local_struct_ref(regs, local, field)?;
        if (!s.is_class() || is_scalar)
            && let Some(fv) = self.bc_try_cached_field(fn_id, ic_idx, s)
        {
            return read_fv(fv);
        }
        if s.is_class() && is_scalar && bare_shadow.is_none() {
            let class = Arc::clone(s.type_name_arc());
            let inst_scope = s.class_scope_arc().cloned();
            let pos_opt = s.layout().field_index(field);
            let is_static = pos_opt.is_none();
            let inst_chain = is_static.then(|| Arc::clone(s.class_chain_arc()));
            let layout = Arc::clone(s.layout());
            let fv_opt = pos_opt.map(|pos| s.field_values()[pos].clone());
            if let Some(sid) = self.resolve_class_member_access(
                &class,
                inst_scope.as_ref(),
                inst_chain.as_deref().unwrap_or(&[]),
                field,
                is_static,
            )? {
                return match self.loc_node(&Loc::slot(sid))? {
                    Node::Value(v) => read_fv(v),
                    Node::Elem(es) => read_fv(&MataValue::structure(es.clone())),
                };
            }
            let pos = pos_opt.ok_or_else(|| {
                MataError::runtime(3000, format!("{class} has no member {field}"))
            })?;
            self.bc_store_field_ic(fn_id, bf, ic_idx, &layout, pos);
            let fv = fv_opt.expect("pos_opt was Some");
            return read_fv(&fv);
        }
        let s_clone = s.clone();
        let pos = self.bc_update_field_ic(fn_id, bf, ic_idx, &s_clone, field, bare_shadow)?;
        read_fv(&s_clone.field_values()[pos])
    }

    /// Borrow a slot-held struct/class (including attached `MemberArg`) mutably by validated
    /// `FieldIc` position `pos` with zero `Loc` or `String` allocations.
    #[inline]
    fn bc_slot_field_mut_by_index(
        &mut self,
        id: VarSlotId,
        pos: usize,
    ) -> MataResult<&mut MataValue> {
        if self.active_member_args != 0
            && let Some(attached) = find_attached_member(&self.frames, &self.suspended_frames, id)
        {
            return match walk_mut_node(
                NodeMut::Value(self.slots.get_mut(attached.slot)?),
                &attached.path,
            )? {
                NodeMut::Elem(s) => Ok(s
                    .try_field_mut_by_index(pos)?
                    .expect("field index validated against layout")),
                NodeMut::Value(MataValue::Struct(m)) => Ok(m.try_make_mut()?[0]
                    .try_field_mut_by_index(pos)?
                    .expect("field index validated against layout")),
                NodeMut::Value(_) => unreachable!("validated struct above"),
            };
        }
        let MataValue::Struct(m) = self.slots.get_mut(id)? else {
            unreachable!("validated struct above")
        };
        let elems = m.try_make_mut()?;
        Ok(elems[0]
            .try_field_mut_by_index(pos)?
            .expect("field index validated against layout"))
    }

    #[allow(clippy::too_many_arguments)]
    fn bc_set_field_local_real(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        next_birth: &mut u32,
        local: u16,
        field_idx: u16,
        ic_idx: u16,
        r: MataReal,
    ) -> MataResult<()> {
        let bare_shadow = bf.bare_this_field_shadow(field_idx);
        if let BcReg::Slot(id) = sc.regs[local as usize] {
            let field = bf.field_names[field_idx as usize].as_ref();
            let live_slot = self.attached_member_loc(id).map_or(id, |a| a.slot);
            if let Ok((s, is_scalar)) = self.bc_local_struct_ref(&sc.regs, local, field)
                && (!s.is_class() || is_scalar)
            {
                let fast = if let Some(cached) = self.bc_try_cached_field_pos(fn_id, ic_idx, s) {
                    Some((
                        cached,
                        matches!(s.field_values()[cached], MataValue::Struct(_)),
                    ))
                } else if !s.is_class() || bare_shadow.is_some() {
                    let s_clone = s.clone();
                    let pos =
                        self.bc_update_field_ic(fn_id, bf, ic_idx, &s_clone, field, bare_shadow)?;
                    Some((
                        pos,
                        matches!(s_clone.field_values()[pos], MataValue::Struct(_)),
                    ))
                } else {
                    None
                };
                if let Some((pos, old_is_struct)) = fast
                    && (!old_is_struct || !self.has_live_member_refs_for_slot(live_slot))
                {
                    let slot = self.bc_slot_field_mut_by_index(id, pos)?;
                    if let MataValue::RealMatrix(rm) = slot
                        && rm.is_scalar()
                    {
                        return rm.set_real(0, 0, r);
                    }
                    *slot = MataValue::RealMatrix(Matrix::scalar(r));
                    return Ok(());
                }
            }
        }
        self.bc_set_field_local(
            fn_id,
            bf,
            sc,
            next_birth,
            local,
            field_idx,
            ic_idx,
            MataValue::RealMatrix(Matrix::scalar(r)),
            Some(false),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bc_set_field_local(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        next_birth: &mut u32,
        local: u16,
        field_idx: u16,
        ic_idx: u16,
        mut val: MataValue,
        is_stored: Option<bool>,
    ) -> MataResult<()> {
        let field = bf.field_names[field_idx as usize].as_ref();
        let bare_shadow = bf.bare_this_field_shadow(field_idx);
        let li = local as usize;
        match &sc.regs[li] {
            BcReg::Uninit => {
                if sc.local_birth[li] == 0 {
                    sc.local_birth[li] = *next_birth;
                    *next_birth = next_birth.saturating_add(1);
                }
                sc.regs[li] = BcReg::Value(MataValue::default());
                Err(MataError::type_mismatch(format!(
                    "{field}: real found where struct required"
                )))
            }
            BcReg::Real(_) => Err(MataError::type_mismatch(format!(
                "{field}: real found where struct required"
            ))),
            BcReg::Value(MataValue::Struct(_)) => {
                let is_class = {
                    let BcReg::Value(MataValue::Struct(m)) = &sc.regs[li] else {
                        unreachable!()
                    };
                    let Some(s) = m.as_slice().first() else {
                        return Err(scalar_required(field));
                    };
                    s.is_class()
                };
                if is_class {
                    let id = self.bc_promote_local(sc, next_birth, bf, local, false)?;
                    let loc = if let Some(shadow) = bare_shadow {
                        self.bc_bare_this_field_loc(Loc::slot(id), field, shadow)?
                    } else {
                        self.member_loc(Loc::slot(id), field)?
                    };
                    return self.bc_store(&loc, val, is_stored);
                }
                // Register-held non-class scalar struct: zero live pointers or `MemberArg`s into
                // `local`. Resolve `FieldIc` position before mutable borrow.
                let pos = {
                    let BcReg::Value(MataValue::Struct(m)) = &sc.regs[li] else {
                        unreachable!()
                    };
                    let s = &m.as_slice()[0];
                    if let Some(cached) = self.bc_try_cached_field_pos(fn_id, ic_idx, s) {
                        cached
                    } else {
                        let s_clone = s.clone();
                        self.bc_update_field_ic(fn_id, bf, ic_idx, &s_clone, field, bare_shadow)?
                    }
                };
                let same_obj = {
                    let BcReg::Value(MataValue::Struct(m)) = &sc.regs[li] else {
                        unreachable!()
                    };
                    matches!(
                        (&m.as_slice()[0].field_values()[pos], &val),
                        (MataValue::Struct(old), MataValue::Struct(new))
                            if old.same_struct_storage(new)
                    )
                };
                if same_obj {
                    return Ok(());
                }
                self.prepare_struct_copy(&mut val)?;
                let BcReg::Value(MataValue::Struct(m)) = &mut sc.regs[li] else {
                    unreachable!()
                };
                let elems = m.try_make_mut()?;
                let slot = elems[0]
                    .try_field_mut_by_index(pos)?
                    .expect("field index validated against layout");
                *slot = val;
                Ok(())
            }
            BcReg::Value(other) => Err(MataError::type_mismatch(format!(
                "{field}: {} found where struct required",
                other.type_name()
            ))),
            BcReg::Slot(id) => {
                let id = *id;
                let live_slot = self.attached_member_loc(id).map_or(id, |a| a.slot);
                if let Ok((s, is_scalar)) = self.bc_local_struct_ref(&sc.regs, local, field)
                    && (!s.is_class() || is_scalar)
                {
                    let fast_pos =
                        if let Some(cached) = self.bc_try_cached_field_pos(fn_id, ic_idx, s) {
                            Some(cached)
                        } else if !s.is_class() || bare_shadow.is_some() {
                            let s_clone = s.clone();
                            Some(self.bc_update_field_ic(
                                fn_id,
                                bf,
                                ic_idx,
                                &s_clone,
                                field,
                                bare_shadow,
                            )?)
                        } else {
                            let class = Arc::clone(s.type_name_arc());
                            let inst_scope = s.class_scope_arc().cloned();
                            let pos_opt = s.layout().field_index(field);
                            let is_static = pos_opt.is_none();
                            let inst_chain = is_static.then(|| Arc::clone(s.class_chain_arc()));
                            let layout = Arc::clone(s.layout());
                            if let Some(sid) = self.resolve_class_member_access(
                                &class,
                                inst_scope.as_ref(),
                                inst_chain.as_deref().unwrap_or(&[]),
                                field,
                                is_static,
                            )? {
                                return self.bc_store(&Loc::slot(sid), val, is_stored);
                            }
                            if let Some(pos) = pos_opt {
                                self.bc_store_field_ic(fn_id, bf, ic_idx, &layout, pos);
                                Some(pos)
                            } else {
                                None
                            }
                        };
                    if let Some(pos) = fast_pos {
                        let (old_is_struct, same_obj) =
                            match self.bc_local_struct_ref(&sc.regs, local, field) {
                                Ok((s, _)) => {
                                    let old = &s.field_values()[pos];
                                    (
                                        matches!(old, MataValue::Struct(_)),
                                        matches!(
                                            (old, &val),
                                            (MataValue::Struct(o), MataValue::Struct(n))
                                                if o.same_struct_storage(n)
                                        ),
                                    )
                                }
                                Err(_) => (true, false),
                            };
                        if same_obj {
                            return Ok(());
                        }
                        if !old_is_struct || !self.has_live_member_refs_for_slot(live_slot) {
                            self.prepare_struct_copy(&mut val)?;
                            let slot = self.bc_slot_field_mut_by_index(id, pos)?;
                            *slot = val;
                            return Ok(());
                        }
                    }
                }
                let loc = if let Some(shadow) = bare_shadow {
                    self.bc_bare_this_field_loc(Loc::slot(id), field, shadow)?
                } else {
                    self.member_loc(Loc::slot(id), field)?
                };
                self.bc_store(&loc, val, is_stored)
            }
        }
    }

    fn bc_store(&mut self, loc: &Loc, val: MataValue, is_stored: Option<bool>) -> MataResult<()> {
        if self.write_stored(loc, &val, is_stored, false)? {
            return Ok(());
        }
        self.loc_write(loc, val)
    }

    #[inline]
    pub(super) fn bc_try_cached_field_pos(
        &self,
        fn_id: u32,
        ic_idx: u16,
        s: &crate::value::MataStruct,
    ) -> Option<usize> {
        let ic = self
            .bc_field_ics
            .get(fn_id as usize)?
            .get(ic_idx as usize)?;
        let cached = ic.layout.as_ref()?;
        if Arc::ptr_eq(cached, s.layout()) {
            Some(ic.field_pos)
        } else {
            None
        }
    }

    fn bc_exec_ctor_args(
        &mut self,
        host: &mut dyn MataHost,
        name: &str,
        args: &[Arg<'_>],
        is_class: bool,
    ) -> MataResult<MataValue> {
        let mut dims = Vec::with_capacity(args.len());
        for a in args {
            let v = self.arg_val(host, a)?;
            let n = match v.as_ref() {
                MataValue::RealMatrix(m) if m.is_scalar() => m.as_slice()[0].value(),
                MataValue::RealMatrix(_) => return Err(scalar_required(&format!("{name}()"))),
                other => return Err(real_required(&format!("{name}(): {}", other.type_name()))),
            };
            let n = n.ok_or_else(|| {
                MataError::runtime(3300, format!("{name}(): argument out of range"))
            })?;
            dims.push(crate::value::f64_to_count_usize(n, &format!("{name}()"))?);
        }
        let (r, c) = match dims.as_slice() {
            [] => (1, 1),
            [n] => (1, *n),
            [r, c] => (*r, *c),
            _ => {
                return Err(MataError::runtime(
                    super::RC_ARGS,
                    format!("{name}() expects 0 to 2 arguments"),
                ));
            }
        };
        self.construct_matrix_dims(host, name, r, c, is_class)
    }
}

#[cfg(test)]
mod t04_bytecode_tests {
    use crate::value::TestAllocLimitGuard;
    use crate::vm::tests::{TestHost, scalar};
    use crate::vm::{MataEngineMode, MataVm, RunOptions};

    const ALL_TWO_MODES: [MataEngineMode; 2] = [MataEngineMode::Ast, MataEngineMode::Bytecode];

    #[test]
    fn no_function_lost_compilation_and_default_mode_is_bytecode() {
        let mut vm = MataVm::new();
        assert_eq!(vm.engine_mode(), MataEngineMode::Bytecode);
        let mut host = TestHost::default();
        let src = r#"
real scalar f_loop(real scalar n) {
    real scalar i, s
    s = 0
    for (i = 1; i <= n; i++) s = s + i
    return(s)
}
real scalar f_goto(real scalar n) {
    real scalar i, s
    i = 0; s = 0
L1:
    i++
    if (i > n) goto L2
    s = s + i
    goto L1
L2:
    return(s)
}
real scalar f_opt(real scalar a, | string scalar s, real rowvector v, pointer scalar p, u) {
    return(a + (s == "") + (rows(v) == 1 && cols(v) == 0) + (p == NULL) + (rows(u) == 0 && cols(u) == 0))
}
real scalar f_ext() {
    external real scalar G_T04
    G_T04 = G_T04 + 1
    return(G_T04)
}
struct T04S {
    real scalar x
}
real scalar f_struct(struct T04S scalar s) {
    return(s.x * 2)
}
"#;
        vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
            .unwrap();
        for name in ["f_loop", "f_goto", "f_opt", "f_ext", "f_struct"] {
            let f = vm.lookup_function(name).expect("function defined");
            assert!(
                f.bytecode.is_some(),
                "{name} expected bytecode compilation to succeed"
            );
        }
    }

    #[test]
    fn bytecode_cow_in_place_reuse_zero_unexpected_clones_and_self_aliasing_parity() {
        let prog = r#"
real scalar cow_loop(real scalar n) {
    real matrix A, B
    real scalar i
    A = J(32, 32, 1.5)
    B = J(32, 32, 0.25)
    for (i = 1; i <= n; i++) {
        A = A + B
        A = A - B
        A = A + B
    }
    return(sum(A))
}
real scalar self_alias_suite() {
    real matrix A
    real scalar x, y, a1
    A = (1, 2 \ 3, 4)
    A = A + A
    x = 7
    y = x + 0
    a1 = 5
    a1[1, 1] = a1
    return(sum(A) + y + a1)
}
st_numscalar("out_cow", cow_loop(200))
st_numscalar("out_self", self_alias_suite())
"#;
        let mut expected_cow = None;
        let mut expected_self = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            let cow = scalar(&host, "out_cow").to_bits();
            let sa = scalar(&host, "out_self").to_bits();
            if let Some(ec) = expected_cow {
                assert_eq!(cow, ec, "out_cow bit mismatch on {engine:?}");
                assert_eq!(
                    sa,
                    expected_self.unwrap(),
                    "out_self mismatch on {engine:?}"
                );
            } else {
                expected_cow = Some(cow);
                expected_self = Some(sa);
            }
            if engine == MataEngineMode::Bytecode {
                let c = vm.exec_counters();
                assert!(c.bytecode_calls >= 2 && c.ast_calls == 0);
                assert!(
                    c.cow_in_place_ops >= 600 && c.cow_alloc_ops == 1,
                    "expected >= 600 zero-clone in-place ops in cow_loop and only 1 alloc for A = A + A, got {c:?}"
                );
            }
        }

        // Also verify extended compound `A += B` CoW in-place reuse across all 6 modes.
        let ext_src = r#"
real scalar ext_cow_loop(real scalar n) {
    real matrix A, B
    real scalar i
    A = J(32, 32, 1.5)
    B = J(32, 32, 0.25)
    for (i = 1; i <= n; i++) {
        A += B
    }
    return(sum(A))
}
st_numscalar("out_ext", ext_cow_loop(200))
"#;
        let ext_prog = crate::parser::parse_program_with(
            ext_src.as_bytes(),
            crate::parser::ParseOptions::extended(),
        )
        .unwrap();
        let mut expected_ext = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run_program(&mut host, &ext_prog, &RunOptions::abort())
                .unwrap_or_else(|e| panic!("ext {engine:?}: {e}"));
            let val = scalar(&host, "out_ext").to_bits();
            if let Some(ee) = expected_ext {
                assert_eq!(val, ee, "out_ext bit mismatch on {engine:?}");
            } else {
                expected_ext = Some(val);
            }
            if engine == MataEngineMode::Bytecode {
                let c = vm.exec_counters();
                assert!(
                    c.cow_in_place_ops >= 200 && c.cow_alloc_ops == 0,
                    "expected >= 200 zero-clone in-place ops and 0 clones in A += B loop, got {c:?}"
                );
            }
        }
    }

    const JOIN_TARGETS: &str = r#"
struct box {
    real matrix M
    string matrix T
}
struct box scalar filled() {
    struct box scalar b
    b.M = 1::100
    b.T = J(100, 1, "a")
    return(b)
}
void add(transmorphic matrix x, transmorphic matrix y) x = x \ y
void add_to_member(struct box scalar b, real matrix y) b.M = b.M \ y
void add_to_pointer(pointer(real matrix) scalar p, real matrix y) *p = *p \ y
void add_to_arrow(pointer(struct box scalar) scalar p, real matrix y) p->M = p->M \ y
void add_and_fail(transmorphic matrix x) {
    x = x \ x[1, .]
    x = x \ (x[1, .], x[1, .])
}
b = filled()
v = box(1, 2)
v[1] = b
v[2] = filled()
x = 1::100
r = J(1, 100, 1)
s = J(100, 1, "a")
z = J(100, 1, 1i)
p = J(100, 1, NULL)
q = &x
pb = &b
"#;

    /// Runs `step` after [`JOIN_TARGETS`] and `before`, with `limit` in force for the step only.
    fn join_step(
        engine: MataEngineMode,
        before: &str,
        step: &str,
        limit: impl FnOnce() -> Option<TestAllocLimitGuard>,
    ) -> (MataVm, TestHost, Option<i32>) {
        let mut vm = MataVm::new();
        vm.set_engine_mode(engine);
        let mut host = TestHost::default();
        let setup = format!("{JOIN_TARGETS}{before}\n");
        vm.run(&mut host, setup.as_bytes(), &RunOptions::abort())
            .unwrap_or_else(|e| panic!("{engine:?} {before}: {e}"));
        let result = {
            let _limit = limit();
            vm.run(&mut host, step.as_bytes(), &RunOptions::abort())
        };
        (vm, host, result.err().map(|e| e.stata_rc()))
    }

    fn join_value(vm: &mut MataVm, host: &mut TestHost, expr: &str) -> f64 {
        let src = format!("st_numscalar(\"out\", {expr})");
        vm.run(host, src.as_bytes(), &RunOptions::abort())
            .unwrap_or_else(|e| panic!("{expr}: {e}"));
        scalar(host, "out")
    }

    #[test]
    fn copies_of_class_variables_run_as_bytecode() {
        let program = r#"
class Base {
 public:
 real scalar v
 real rowvector m
 virtual real scalar kind()
}
real scalar Base::kind() return(1)
class Derived extends Base {
 public:
 real scalar w
 virtual real scalar kind()
}
real scalar Derived::kind() return(2)
real rowvector copies() {
 class Base scalar a, b
 a.v = 1
 a.m = (1, 2)
 b = a
 a.v = 5
 b.m[2] = 7
 return((a.v, b.v, a.m, b.m))
}
real rowvector slices() {
 class Derived scalar d
 class Base scalar b
 d.v = 3
 d.w = 4
 b = d
 d.v = 6
 return((b.v, d.v, b.kind(), d.kind()))
}
real rowvector renews() {
 class Base scalar a, b
 pointer(real scalar) scalar p, q
 a.v = 1
 p = &(a.v)
 b = a
 *p = 2
 a = a
 *p = 3
 q = &(a.v)
 *q = 4
 a = b
 *q = 8
 return((a.v, b.v, *p, *q))
}
real scalar repeats(real scalar n) {
 class Base scalar a, b
 real scalar i, s
 s = 0
 a.v = 2
 for (i = 1; i <= n; i++) {
  b = a
  a.v = a.v + 1
  s = s + b.v
 }
 return(s)
}
void take(class Base scalar x, class Base scalar y) {
 x = y
 y.v = 40
}
real rowvector arguments() {
 class Base scalar a
 class Derived scalar d
 a.v = 1
 d.v = 2
 take(a, d)
 return((a.v, d.v, a.kind(), d.kind()))
}
"#;
        // Black-box Stata 19.5
        let calls = [
            ("copies()", "5 1 1 2 1 7"),
            ("slices()", "3 6 1 2"),
            ("renews()", "1 1 3 8"),
            ("repeats(10)", "65"),
            ("arguments()", "2 40 1 2"),
        ];
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, program.as_bytes(), &RunOptions::abort())
                .unwrap();
            for name in ["copies", "slices", "renews", "repeats", "take", "arguments"] {
                let f = vm.lookup_function(name).expect("function defined");
                assert!(f.bytecode.is_some(), "{name} is not compiled");
            }
            for (call, want) in calls {
                let same = format!("invtokens(strofreal({call})) == \"{want}\"");
                assert_eq!(
                    join_value(&mut vm, &mut host, &same),
                    1.0,
                    "{engine:?} {call}"
                );
            }
        }
    }

    #[test]
    fn a_join_grows_its_target_without_a_copy() {
        for engine in ALL_TWO_MODES {
            for (step, size) in [
                ("x = x \\ 7", "rows(x)"),
                ("r = r , 7", "cols(r)"),
                ("s = s \\ \"b\"", "rows(s)"),
                ("z = z \\ 2i", "rows(z)"),
                ("p = p \\ NULL", "rows(p)"),
                ("*q = *q \\ 7", "rows(x)"),
                ("add(x, 7)", "rows(x)"),
                ("add(s, \"b\")", "rows(s)"),
                ("add(*q, 7)", "rows(x)"),
                ("add_to_pointer(q, 7)", "rows(x)"),
            ] {
                // A copy would be the first new block
                let refuse = || Some(TestAllocLimitGuard::fail_on_nth(1));
                let (mut vm, mut host, rc) = join_step(engine, "", step, refuse);
                assert_eq!(rc, None, "{engine:?} {step}");
                assert_eq!(join_value(&mut vm, &mut host, size), 101.0, "{step}");
            }
            // Members, once `v[1]` does not hold those of `b` any more
            for (step, size) in [
                ("add_to_member(b, 7)", "rows(b.M)"),
                ("add_to_arrow(pb, 7)", "rows(b.M)"),
                ("add(b.T, \"b\")", "rows(b.T)"),
                ("b.T = b.T \\ \"b\"", "rows(b.T)"),
                ("b.M = b.M \\ 7", "rows(b.M)"),
                ("pb->M = pb->M \\ 7", "rows(b.M)"),
                ("v[2].M = v[2].M \\ 7", "rows(v[2].M)"),
            ] {
                let refuse = || Some(TestAllocLimitGuard::fail_on_nth(1));
                let (mut vm, mut host, rc) = join_step(engine, "v[1] = box()", step, refuse);
                assert_eq!(rc, None, "{engine:?} {step}");
                assert_eq!(join_value(&mut vm, &mut host, size), 101.0, "{step}");
            }
        }
    }

    #[test]
    fn a_join_changes_nothing_but_its_target() {
        for engine in ALL_TWO_MODES {
            for (before, step, checks) in [
                (
                    "y = x",
                    "x = x \\ 7",
                    &[("rows(x)", 101.0), ("rows(y)", 100.0), ("rows(*q)", 101.0)][..],
                ),
                (
                    "y = s",
                    "s = s \\ \"b\"",
                    &[("rows(s)", 101.0), ("rows(y)", 100.0)],
                ),
                (
                    "c = b",
                    "b.M = b.M \\ 7",
                    &[
                        ("rows(b.M)", 101.0),
                        ("rows(c.M)", 100.0),
                        ("rows(v[1].M)", 100.0),
                    ],
                ),
                (
                    "",
                    "v[1].M = v[1].M \\ 7",
                    &[
                        ("rows(v[1].M)", 101.0),
                        ("rows(b.M)", 100.0),
                        ("rows(v[2].M)", 100.0),
                    ],
                ),
                (
                    "",
                    "x = x \\ x",
                    &[("rows(x)", 200.0), ("sum(x)", 10_100.0)],
                ),
                (
                    "",
                    "add(b.M, b.M)",
                    &[("rows(b.M)", 200.0), ("rows(v[1].M)", 100.0)],
                ),
                (
                    "y = x",
                    "y = x \\ 7",
                    &[("rows(x)", 100.0), ("rows(y)", 101.0)],
                ),
            ] {
                let (mut vm, mut host, rc) = join_step(engine, before, step, || None);
                assert_eq!(rc, None, "{engine:?} {before}; {step}");
                for &(expr, want) in checks {
                    let got = join_value(&mut vm, &mut host, expr);
                    assert_eq!(got, want, "{engine:?} {before}; {step}: {expr}");
                }
            }
        }
    }

    #[test]
    fn a_failed_join_leaves_the_old_value_everywhere() {
        for engine in ALL_TWO_MODES {
            for (step, rc) in [
                ("x = x \\ (1, 2)", 3200),
                ("*q = *q \\ (1, 2)", 3200),
                ("b.M = b.M \\ (1, 2)", 3200),
                ("add(x, (1, 2))", 3200),
                ("add_to_member(b, (1, 2))", 3200),
                ("x = x \\ 7", 3900),
                ("*q = *q \\ 7", 3900),
                ("b.M = b.M \\ 7", 3900),
                ("pb->M = pb->M \\ 7", 3900),
                ("add(x, 7)", 3900),
                ("add_to_member(b, 7)", 3900),
                ("add_to_pointer(q, 7)", 3900),
                ("s = s \\ \"b\"", 3900),
                ("add(s, \"b\")", 3900),
            ] {
                let limit = || (rc == 3900).then(|| TestAllocLimitGuard::new(100));
                let (mut vm, mut host, got) = join_step(engine, "", step, limit);
                assert_eq!(got, Some(rc), "{engine:?} {step}");
                for size in [
                    "rows(x)",
                    "rows(*q)",
                    "rows(b.M)",
                    "rows(v[1].M)",
                    "rows(s)",
                ] {
                    let rows = join_value(&mut vm, &mut host, size);
                    assert_eq!(rows, 100.0, "{engine:?} {step}: {size}");
                }
                assert_eq!(join_value(&mut vm, &mut host, "sum(x)"), 5_050.0);
                assert_eq!(join_value(&mut vm, &mut host, "sum(pb->M)"), 5_050.0);
            }
            // The first join stays, as the caller sees every write of the function
            let (mut vm, mut host, got) = join_step(engine, "", "add_and_fail(x)", || None);
            assert_eq!(got, Some(3200));
            assert_eq!(join_value(&mut vm, &mut host, "rows(x)"), 101.0);
        }
    }

    #[test]
    fn bytecode_six_mode_parity_optional_params_destroy_order_static_fields_and_call_aliasing() {
        let prog = r#"
class T04Drop {
public:
    real scalar tag
    static real scalar sv
    void new()
    void destroy()
}
void T04Drop::new() {
    sv = 42
}
void T04Drop::destroy() {
    external real rowvector t04_dlog
    t04_dlog = (t04_dlog, tag)
}
real scalar t04_bump(real scalar x) {
    x = x + 10
    return(x)
}
real scalar t04_opt(real scalar a, | string scalar s, real scalar r, real rowvector v, pointer scalar p, u) {
    return(a + (s == "") * 2 + missing(r) * 4 + (rows(v) == 1 && cols(v) == 0) * 8 + (p == NULL) * 16 + (rows(u) == 0 && cols(u) == 0) * 32)
}
void t04_untyped_destroy() {
    a = 1
    b = T04Drop()
    b.tag = 2
    a = T04Drop()
    a.tag = 1
    st_numscalar("out_static", a.sv)
}
real scalar t04_eval_order() {
    real scalar x, r1, r2, r3
    real matrix X, Y
    x = 5
    r1 = mod(x, t04_bump(x))
    x = 5
    r2 = mod((x), (x = 99))
    X = (1, 2 \ 3, 4)
    Y = (5, 6 \ 7, 8)
    r3 = sum(cross(X, X + Y))
    return(r1 * 1000 + r2 * 10 + r3)
}
real scalar t04_rows_unset() {
    real scalar n
    n = rows(u)
    return(n + cols(u))
}
t04_dlog = J(1, 0, .)
t04_untyped_destroy()
st_numscalar("out_dlen", cols(t04_dlog))
st_numscalar("out_d1", t04_dlog[1])
st_numscalar("out_d2", t04_dlog[2])
st_numscalar("out_opt", t04_opt(1))
st_numscalar("out_order", t04_eval_order())
st_numscalar("out_unset", t04_rows_unset())
"#;
        let keys = [
            "out_static",
            "out_dlen",
            "out_d1",
            "out_d2",
            "out_opt",
            "out_order",
            "out_unset",
        ];
        let mut baseline: Option<Vec<u64>> = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            let got: Vec<u64> = keys.iter().map(|k| scalar(&host, k).to_bits()).collect();
            if let Some(ref b) = baseline {
                assert_eq!(&got, b, "6-mode mismatch on {engine:?}");
            } else {
                baseline = Some(got);
            }
        }
    }

    #[test]
    fn bytecode_capture_rollback_oom_fail_on_nth_and_depth_200() {
        // 1. Capture rollback preserves by-ref caller matrix on `A = A + B` conformability error.
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
void bad_add(real matrix A) {
    real matrix B
    B = J(3, 3, 1)
    A = A + B
}
G_A = (1, 2 \ 3, 4)
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            let err = vm
                .run(&mut host, b"bad_add(G_A)", &RunOptions::abort())
                .expect_err("must fail with r(3200)");
            assert_eq!(err.stata_rc(), 3200);
            vm.run(
                &mut host,
                b"st_numscalar(\"sum_a\", sum(G_A))",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "sum_a"), 10.0, "G_A corrupted on {engine:?}");
        }

        // 2. Depth 200 succeeds, depth 201 returns r(3003) in Bytecode mode.
        {
            let mut vm = MataVm::new();
            vm.set_engine_mode(MataEngineMode::Bytecode);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                b"real scalar rec(real scalar n) return(n <= 1 ? 1 : 1 + rec(n - 1))\nst_numscalar(\"d200\", rec(200))",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "d200"), 200.0);
            let err = vm
                .run(&mut host, b"x = rec(201)", &RunOptions::abort())
                .expect_err("depth 201 must fail with r(3003)");
            assert_eq!(err.stata_rc(), 3003);
        }

        // 3. Step-by-step `fail_on_nth(1..=12)` OOM fault injection on Bytecode execution leaves
        //    the VM clean and reusable afterwards.
        {
            let mut vm = MataVm::new();
            vm.set_engine_mode(MataEngineMode::Bytecode);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
real scalar oom_work(real scalar n) {
    real matrix A, B, C
    A = J(n, n, 1)
    B = J(n, n, 2)
    C = A * B + A'
    return(sum(C))
}
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            let mut saw_oom = false;
            for nth in 1..=12 {
                let _g = TestAllocLimitGuard::fail_on_nth(nth);
                match vm.run(&mut host, b"r = oom_work(8)", &RunOptions::abort()) {
                    Ok(()) => break,
                    Err(e) => {
                        assert_eq!(e.stata_rc(), 3900, "fail_on_nth({nth}) returned {e}");
                        saw_oom = true;
                    }
                }
            }
            assert!(saw_oom, "expected OOM hit during fail_on_nth sweep");
            // VM must still execute cleanly after OOM unwind!
            vm.run(
                &mut host,
                b"st_numscalar(\"after_oom\", oom_work(4))",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "after_oom"), 144.0);
        }
    }

    #[test]
    fn bytecode_six_mode_audit_edge_cases_submatrix_lvalue_ctor_and_opt_destroy() {
        let prog = r#"
struct T04Box {
    real scalar x
}
struct T04Cfg {
    real scalar r, c
}
class T04OptDrop {
public:
    real scalar tag
    void destroy()
}
void T04OptDrop::destroy() {
    external real rowvector t04_odlog
    t04_odlog = (t04_odlog, tag)
}
void t04_opt_destroy_order(a, | b) {
    a = T04OptDrop(); a.tag = 10
    b = T04OptDrop(); b.tag = 20
}
real scalar t04_mut_cfg(struct T04Cfg scalar cfg) {
    cfg = T04Cfg()
    cfg.r = 9; cfg.c = 9
    return(3)
}
real scalar t04_nested_lval() {
    struct T04Box rowvector arr
    struct T04Box scalar b
    real scalar i, v
    arr = T04Box(1, 2)
    arr[1].x = 10; arr[2].x = 20
    b = T04Box(); b.x = 11
    i = 1
    v = (arr[i++] = b).x++
    return(v * 10000 + i * 1000 + arr[1].x * 10 + arr[2].x)
}
real scalar t04_ctor_member_arg() {
    struct T04Cfg scalar cfg
    struct T04Box matrix m
    cfg = T04Cfg(); cfg.r = 2; cfg.c = 1
    m = T04Box(cfg.r, t04_mut_cfg(cfg))
    return(rows(m) * 10 + cols(m))
}
t04_odlog = J(1, 0, .)
t04_opt_destroy_order(0)
st_numscalar("out_od1", t04_odlog[1])
st_numscalar("out_od2", t04_odlog[2])
st_numscalar("out_nlv", t04_nested_lval())
st_numscalar("out_ctor", t04_ctor_member_arg())
"#;
        let keys = ["out_od1", "out_od2", "out_nlv", "out_ctor"];
        let mut baseline: Option<Vec<u64>> = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            let got: Vec<u64> = keys.iter().map(|k| scalar(&host, k).to_bits()).collect();
            if let Some(ref b) = baseline {
                assert_eq!(&got, b, "audit edge mismatch on {engine:?}");
            } else {
                baseline = Some(got);
            }

            // Black-box StataNow/SE 19.5: an unassigned local starts as `0 x 0` real, so
            // submatrix range side effects execute BEFORE the `0 x 0` bounds error (`r(3301)`).
            vm.run(
                &mut host,
                br#"
real scalar t04_side_eff() {
    external real scalar t04_se
    t04_se = 1
    return(1)
}
real scalar t04_unset_subm() {
    return(unset_mat[|1, 1 \ 1, t04_side_eff()|])
}
real scalar t04_chained_sub() {
    real matrix A
    A = J(2, 2, 1)
    A[1, .][1, 1] = 5
    return(0)
}
t04_se = 0
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            let err_subm = vm
                .run(&mut host, b"x = t04_unset_subm()", &RunOptions::abort())
                .expect_err("0x0 submatrix must error r(3301)");
            assert_eq!(err_subm.stata_rc(), 3301, "{engine:?}");
            vm.run(
                &mut host,
                b"st_numscalar(\"se_after\", t04_se)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(
                scalar(&host, "se_after"),
                1.0,
                "range side effect must run on 0x0 implicit local on {engine:?}"
            );

            let err_chain = vm
                .run(&mut host, b"x = t04_chained_sub()", &RunOptions::abort())
                .expect_err("chained subscript must error r(199)");
            assert_eq!(err_chain.stata_rc(), 199, "{engine:?}");

            // `SetFieldLocal`: polymorphic struct layout switch, self-nested write `s.sub = s`,
            // unset local `u.x = 5` (returns r(3250)), and live pointer preservation on `s.b = s.b`.
            vm.run(
                &mut host,
                br#"
struct T04PA {
    real scalar x
    transmorphic sub
}
struct T04PB {
    real scalar y
    real scalar x
}
real scalar t04_set_field_poly() {
    transmorphic s
    real scalar a, b
    s = T04PA()
    s.x = 10
    s.sub = s
    a = s.x + s.sub.x
    s = T04PB()
    s.x = 25
    b = s.x
    return(a * 100 + b)
}
real scalar t04_unset_field_write() {
    u.x = 5
    return(0)
}
st_numscalar("out_sfp", t04_set_field_poly())
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "out_sfp"), 2025.0, "{engine:?}");
            let err_ufw = vm
                .run(
                    &mut host,
                    b"x = t04_unset_field_write()",
                    &RunOptions::abort(),
                )
                .expect_err("unset local field write must error r(3250)");
            assert_eq!(err_ufw.stata_rc(), 3250, "{engine:?}");

            // Non-scalar struct matrix field read/write -> r(3201); RHS-snapshot before mutating
            // subscript (`a[inc_x(x), 1] = x`, `arr[inc_x(x)].x = x`); dead local after FastReadOnly
            // multi-arg call (`cross(X, X :* w)`).
            vm.run(
                &mut host,
                br#"
real scalar t04_inc_x(real scalar x) {
    x = x + 1
    return(2)
}
real scalar t04_rhs_snap() {
    real matrix a
    struct T04PA rowvector arr
    real scalar x, y
    a = J(2, 2, 0)
    x = 10
    a[t04_inc_x(x), 1] = x
    arr = T04PA(1, 2)
    y = 20
    arr[t04_inc_x(y)].x = y
    return(a[2, 1] * 1000 + x * 10 + arr[2].x)
}
real scalar t04_cross_dead() {
    real matrix X
    X = (1, 2 \ 3, 4)
    return(sum(cross(X, X :* 2)))
}
real scalar t04_vec_first_elem_field() {
    struct T04PA rowvector arr
    arr = T04PA(1, 2)
    arr[1].x = 7
    arr.x = 13
    return(arr[1].x * 100 + arr.x)
}
real scalar t04_empty_struct_field_read() {
    struct T04PA rowvector arr
    arr = T04PA(1, 0)
    return(arr.x)
}
real scalar t04_empty_struct_field_write() {
    struct T04PA rowvector arr
    arr = T04PA(1, 0)
    arr.x = 1
    return(0)
}
st_numscalar("out_rhs_snap", t04_rhs_snap())
st_numscalar("out_cross_dead", t04_cross_dead())
st_numscalar("out_vec_first", t04_vec_first_elem_field())
"#,
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "out_rhs_snap"), 10130.0, "{engine:?}");
            assert_eq!(scalar(&host, "out_cross_dead"), 116.0, "{engine:?}");
            assert_eq!(scalar(&host, "out_vec_first"), 1313.0, "{engine:?}");
            let err_nsr = vm
                .run(
                    &mut host,
                    b"x = t04_empty_struct_field_read()",
                    &RunOptions::abort(),
                )
                .expect_err("empty struct field read must error");
            assert_eq!(err_nsr.stata_rc(), 3204, "{engine:?}");
            let err_nsw = vm
                .run(
                    &mut host,
                    b"x = t04_empty_struct_field_write()",
                    &RunOptions::abort(),
                )
                .expect_err("empty struct field write must error");
            assert_eq!(err_nsw.stata_rc(), 3204, "{engine:?}");
        }
    }

    #[test]
    fn bytecode_step_by_step_nth_alloc_oom_unwinds_cleanly_and_recovers() {
        // Owner Guardrail #2: fail the 1st, 2nd, ..., 16th `alloc_elements` inside a bytecode
        // function exercising matrix allocs, nested calls, member writes, and indexed assigns,
        // proving every failure returns clean `r(3900)` and the VM stays healthy afterwards!
        let setup = r#"
struct T04Oom {
    real matrix m
    real scalar k
}
real scalar t04_oom_helper(real matrix A, real scalar s) {
    real matrix B
    B = A + J(rows(A), cols(A), s)
    return(sum(B))
}
real scalar t04_oom_driver() {
    struct T04Oom scalar box
    real matrix X, Y
    box = T04Oom()
    X = J(8, 8, 2.0)
    Y = J(8, 8, 3.0)
    box.m = X + Y
    box.k = t04_oom_helper(box.m, 1.0)
    return(box.k)
}
"#;
        let mut vm = MataVm::new();
        vm.set_engine_mode(MataEngineMode::Bytecode);
        let mut host = TestHost::default();
        vm.run(&mut host, setup.as_bytes(), &RunOptions::abort())
            .unwrap();
        vm.run(
            &mut host,
            b"st_numscalar(\"oom_ok\", t04_oom_driver())",
            &RunOptions::abort(),
        )
        .unwrap();
        let expected = scalar(&host, "oom_ok");
        assert_eq!(expected, 384.0);

        let mut hit_oom = 0usize;
        for nth in 1..=16 {
            let res = {
                let _g = TestAllocLimitGuard::fail_on_nth(nth);
                vm.run(
                    &mut host,
                    b"st_numscalar(\"oom_res\", t04_oom_driver())",
                    &RunOptions::abort(),
                )
            };
            match res {
                Ok(()) => assert_eq!(scalar(&host, "oom_res"), expected),
                Err(e) => {
                    assert_eq!(e.stata_rc(), 3900, "nth={nth} expected r(3900), got {e:?}");
                    hit_oom += 1;
                }
            }
            // VM must immediately recover cleanly on the next call (zero leaked pending_args /
            // active_member_args / scratch state)!
            vm.run(
                &mut host,
                b"st_numscalar(\"oom_rec\", t04_oom_driver())",
                &RunOptions::abort(),
            )
            .unwrap_or_else(|e| panic!("VM poisoned after nth={nth} OOM unwind: {e:?}"));
            assert_eq!(scalar(&host, "oom_rec"), expected);
        }
        assert!(
            hit_oom >= 3,
            "expected >= 3 distinct OOM injection points, hit {hit_oom}"
        );
    }

    #[test]
    fn every_non_readonly_builtin_under_bytecode_with_register_held_local() {
        // Acceptance criterion: exercise EVERY non-ReadOnly builtin at every declared
        // mutating arity inside a compiled Bytecode function with register-held locals, proving
        // dynamic callee-aware slot promotion prevents any `MataError::Internal` (`r(3498)`).
        use crate::error::MataError;
        use crate::stdlib::all_builtins;

        let mut vm = MataVm::new();
        vm.set_engine_mode(MataEngineMode::Bytecode);
        let mut host = TestHost::default();
        let mut tested = 0usize;

        for entry in all_builtins() {
            let has_non_ro =
                (0..=5).any(|a| !entry.meta.arg_mode.mode_for_arity(a).allows_readonly_ref());
            if !has_non_ro || matches!(entry.name, "optimize" | "_optimize") {
                continue;
            }
            tested += 1;
            for argc in 1..=4 {
                if entry
                    .meta
                    .arg_mode
                    .mode_for_arity(argc)
                    .allows_readonly_ref()
                {
                    continue;
                }
                let a0_init = if entry.name.starts_with("asarray") {
                    "a0 = asarray_create(\"string\", 1)"
                } else if entry.name.starts_with("token") {
                    "a0 = tokeninit()"
                } else if entry.name.starts_with("optimize_") {
                    "a0 = optimize_init()"
                } else if entry.name.starts_with("deriv_") {
                    "a0 = deriv_init()"
                } else {
                    "a0 = (4, 1 \\ 1, 3)"
                };
                let mut decls = format!("    {a0_init}\n");
                let mut call_args = vec!["a0".to_string()];
                for pos in 1..argc {
                    let init =
                        if entry.name.starts_with("asarray") || entry.name.starts_with("token") {
                            format!("    a{pos} = \"k\"\n")
                        } else {
                            format!("    a{pos} = (4, 1 \\ 1, 3)\n")
                        };
                    decls.push_str(&init);
                    call_args.push(format!("a{pos}"));
                }
                let fn_name = format!("bc_nr_{}_{argc}", entry.id);
                let src = format!(
                    "void {fn_name}() {{\n{decls}    (void) {}({})\n}}\n{fn_name}()\n",
                    entry.name,
                    call_args.join(", ")
                );
                if let Err(MataError::Internal(msg)) =
                    vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                {
                    panic!(
                        "Bytecode dynamic slot promotion failed for `{}` (argc={argc}): {msg}",
                        entry.name
                    );
                }
            }
        }
        assert!(
            tested >= 75,
            "expected >= 75 non-ReadOnly builtins tested under Bytecode, got {tested}"
        );
    }

    #[test]
    fn bytecode_r1_fixes_static_field_switch_struct_elem_dtor_and_fallible_liveness() {
        // 1. Effectful subscript on `c.a[flip(c)]` must preserve `member_loc` static-slot binding
        //    BEFORE subscript execution across all 6 modes (`102212`, never `202212`).
        // 2. Overwriting a 1x1 plain struct local via `s[1, 1] = C()` must promote `s` to an owned
        //    slot so `C::destroy()` runs identically across all 6 modes (`d == 1`, never `0`).
        let prog = r#"
class T04CA {
public:
    static real rowvector a
    real rowvector b
}
class T04CB {
public:
    static real rowvector a
    real rowvector b
}
real scalar t04_flip_to_b(transmorphic c) {
    c = T04CB()
    c.a = (201, 202)
    c.b = (211, 212)
    return(2)
}
real scalar t04_static_switch() {
    c = T04CA()
    c.a = (101, 102)
    c.b = (111, 112)
    r1 = c.a[t04_flip_to_b(c)]
    c = T04CA()
    c.a = (101, 102)
    c.b = (111, 112)
    r2 = c.b[t04_flip_to_b(c)]
    return(r1 * 1000 + r2)
}
struct T04PlainS {
    real scalar x
}
class T04ElemDrop {
public:
    real scalar id
    void destroy()
}
void T04ElemDrop::destroy() {
    external real scalar t04_edrop
    t04_edrop = t04_edrop + 1
}
void t04_elem_to_class() {
    s = T04PlainS()
    s[1, 1] = T04ElemDrop()
}
t04_edrop = 0
t04_elem_to_class()
st_numscalar("out_sw", t04_static_switch())
st_numscalar("out_ed", t04_edrop)
"#;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(
                scalar(&host, "out_sw"),
                102212.0,
                "static field switch mismatch on {engine:?}"
            );
            assert_eq!(
                scalar(&host, "out_ed"),
                1.0,
                "struct-elem-to-class destructor missed on {engine:?}"
            );
        }

        // 3. Fallible liveness pass under OOM skips consume flags cleanly without aborting and
        //    still executes bit-identically.
        let mut big = String::from("real scalar t04_big(real scalar x) {\n");
        for i in 0..80 {
            big.push_str(&format!("    if (x == {i}) x = x + 1\n"));
        }
        big.push_str("    return(x)\n}\n");
        let parsed = crate::parser::parse_program(big.as_bytes()).unwrap();
        {
            let _g = TestAllocLimitGuard::fail_on_nth(1);
            let mut vm = MataVm::new();
            vm.set_engine_mode(MataEngineMode::Bytecode);
            let mut host = TestHost::default();
            vm.run_program(&mut host, &parsed, &RunOptions::abort())
                .expect("define_function must not panic/fail when liveness skips on OOM");
        }
        let mut vm = MataVm::new();
        vm.set_engine_mode(MataEngineMode::Bytecode);
        let mut host = TestHost::default();
        vm.run_program(&mut host, &parsed, &RunOptions::abort())
            .unwrap();
        vm.run(
            &mut host,
            b"st_numscalar(\"out_big\", t04_big(10))",
            &RunOptions::abort(),
        )
        .unwrap();
        assert_eq!(scalar(&host, "out_big"), 80.0);
    }

    #[test]
    fn t05_adversarial_lane_masked_fusion_lazy_transpose_and_shadowing_bit_identical() {
        let prog = r#"
real scalar t05_mut_a(real matrix A) {
    A = J(rows(A), cols(A), 99)
    return(1)
}
real matrix t05_suite() {
    real matrix A, B, C, M, Z1, Z2, Z3, R1, R2, R3, S1, S2
    real rowvector v, csum, mtc1, mtc2, mtc_m, rs_t, cs_t, mn_t, mn_tm, v17
    complex matrix CA, CB, CZ
    real colvector acc, c17

    // 1. Overflow-band lane-masked propagation: `(6e307 + 6e307) :* 0` MUST be `.` (never 0.0),
    //    plus overflow -> division, overflow -> comparison, and matrix `+`/`-` stage-1.
    A = (6e307, -6e307, -0.0, 2.0 \ 1e308, -1e308, 0.0, -3.0)
    B = (6e307, -6e307, -0.0, 3.0 \ 1e308, -1e308, -0.0, 4.0)
    C = (0.0, 0.0, 1.0, 5.0 \ 0.0, 0.0, -1.0, 6.0)
    Z1 = (A :+ B) :* C
    Z2 = (A :+ B) :<= J(2, 4, 1)
    Z3 = C :* (A :- B)
    Z1 = Z1 + ((A + B) :* C)
    Z2 = Z2 + ((A + B) :/ (C :+ 1)) + ((C :+ 1) :/ (A + B))

    // 2. `colsum(X :* Y)` with `-0.0` + overflow pairs (must preserve `-0.0` bits and skip `.`)
    csum = colsum(((-0.0, 6e307, 2.0) \ (6e307, -0.0, 3.0)) :* ((1.0, 2.0, 4.0) \ (2.0, 1.0, 5.0)))

    // 3. `#20 rdperm` hot path: `mean(J(B, 1, rowvec) :<= M)` with finite AND missing values
    v = (0.25, -0.5, ., .a, 1.5)
    M = (0.0, -1.0, 0.0, .b, 1.5 \ 0.5, -0.5, ., ., 2.0 \ 0.25, 0.0, .z, .a, 0.0)
    mtc1 = mean(J(3, 1, v) :<= M)
    mtc2 = mean(M :< J(3, 1, v))
    mtc_m = mean(J(3, 5, 0.25) :<= M)

    // 4. Lazy transpose matmul (`A'*B`, `A'*b`, `A*B'`, `A'*B'`), elementwise, reductions, select
    A = (1, 2, 3 \ 4, 5, 6)
    B = (7, 8, 9, 10 \ 11, 12, 13, 14)
    c17 = (1 \ -2)
    v17 = (1, -2, 3)
    R1 = A' * B
    R2 = B * B'
    R3 = A' * c17
    Z3 = (A' :+ (10, 20 \ 30, 40 \ 50, 60)) + ((10, 20 \ 30, 40 \ 50, 60) :- A') + (A' :<= (2, 5 \ 2, 5 \ 2, 5))
    rs_t = rowsum(A')'
    cs_t = colsum(A')
    mn_t = mean(A')
    mn_tm = mean(((1, ., 3) \ (4, 5, 6))')
    S1 = select(A, A[., 1] :> 1)
    S2 = select(A, v17 :>= 1)
    CA = (1 + 2i, 3 - 4i \ 5 + 6i, 7 - 8i)
    CB = (2 - 1i, 4 + 3i \ 6 - 5i, 8 + 7i)
    CZ = CA' * CB

    // 5. Impure operand snapshot: `A' * t05_mut_a(A)` must read pre-mutation `A`
    C = (1, 2 \ 3, 4)
    acc = vec(Z1) \ vec(Z2) \ vec(Z3) \ csum' \ mtc1' \ mtc2' \ mtc_m' \ vec(R1) \ vec(R2) \ vec(R3) \ vec(A' * B') \ rs_t' \ cs_t' \ mn_t' \ mn_tm' \ vec(S1) \ vec(S2) \ vec(Re(CZ)) \ vec(Im(CZ)) \ vec(C' * t05_mut_a(C)) \ vec(C)
    return(acc)
}
RES = t05_suite()
"#;
        // Note: `A' * B'` above needs conformable `A' (3x2) * B' (4x2)` -> use `B' * (1,2,3,4 \ 5,6,7,8)'`!
        let prog = prog.replace("vec(A' * B')", r"vec(A' * (1, 2 \ 3, 4 \ 5, 6)')");
        let mut ref_bits: Option<Vec<u64>> = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            let id = *vm.globals.get("RES").unwrap();
            let crate::value::MataValue::RealMatrix(m) = vm.slots.get(id).unwrap() else {
                panic!("expected RealMatrix");
            };
            let bits: Vec<u64> = m
                .as_slice()
                .iter()
                .map(|x| x.to_stata_double().to_bits())
                .collect();
            if let Some(ref rb) = ref_bits {
                assert_eq!(&bits, rb, "T05 bit-identity mismatch on {engine:?}");
            } else {
                ref_bits = Some(bits);
            }
            if engine == MataEngineMode::Bytecode {
                let c = vm.exec_counters();
                assert!(c.fused_ops > 0, "expected fused_ops > 0, got {c:?}");
                assert!(
                    c.lazy_transpose_ops > 0,
                    "expected lazy_transpose_ops > 0, got {c:?}"
                );
            }
            if engine == MataEngineMode::Ast {
                let c = vm.exec_counters();
                assert_eq!(c.fused_ops, 0, "Ast mode must not run fused fast paths");
                assert_eq!(
                    c.lazy_transpose_ops, 0,
                    "Ast mode must not run lazy transpose"
                );
            }
        }
    }

    /// Statements outside functions, which the tree walker runs, against [`MataEngineMode::Ast`],
    /// which transposes first.
    #[test]
    fn transposed_products_outside_functions_match_the_reference() {
        let setup = r#"
real matrix grow(real matrix A) {
    A = A * 2
    return(A)
}
A = (1, 2.5, -3 \ 4, 5, 6e-3 \ 7, 1e200, 9 \ -0.0, 11, 12)
B = (.5, 1 \ 2, 3 \ 5, 8 \ 13, 21)
M = A
M[2, 2] = .a
E = J(0, 3, 1)
s = 3
Z = C(A, 1)
T = ("a", "b")
"#;
        let products = [
            "A' * A",
            "A * A'",
            "A' * B",
            "B' * A",
            "B * (A' * B)'",
            "(A' * B)' * A'",
            "M' * B",
            "B' * M",
            "M * M'",
            "E' * E",
            "E * E'",
            "s' * s",
            "s' * A",
            "A' * s",
            "Z' * B",
            "B' * Z",
            "A[., 1]' * A[., 2]",
            "A[., 1] * A[., 2]'",
            // The left factor keeps the values it had before the call.
            "A' * grow(A)",
            "grow(A)' * A",
            "A' * A + A' * grow(A)",
            // Errors.
            "A' * B'",
            "B * A'",
            "T' * A",
            "A' * T",
            "T' * grow(A)[1, 9]",
            "A' * nothere",
        ];
        for product in products {
            let run = |engine| {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                vm.set_collect_counters(true);
                let mut host = TestHost::default();
                let options = RunOptions::abort();
                vm.run(&mut host, setup.as_bytes(), &options).unwrap();
                let program = format!("R = {product}\n");
                let outcome = vm.run(&mut host, program.as_bytes(), &options);
                let outcome = outcome
                    .map(|_| ())
                    .map_err(|e| (e.stata_rc(), e.to_string()));
                let bits = |name: &str| {
                    let id = vm.globals.get(name);
                    match id.map(|id| vm.slots.get(*id).unwrap().clone()) {
                        Some(crate::value::MataValue::RealMatrix(m)) => {
                            let cells = m.as_slice().iter();
                            let bits = cells.map(|x| x.to_stata_double().to_bits());
                            format!("{:?} {:?}", m.shape(), bits.collect::<Vec<_>>())
                        }
                        other => format!("{other:?}"),
                    }
                };
                let lazy = vm.exec_counters().lazy_transpose_ops;
                ((outcome, bits("R"), bits("A")), lazy)
            };
            let (expected, none) = run(MataEngineMode::Ast);
            let (got, lazy) = run(MataEngineMode::Bytecode);
            assert_eq!(got, expected, "{product}");
            assert_eq!(none, 0);
            if product == "A' * A" {
                assert_eq!(lazy, 1);
            }
        }
    }

    #[test]
    fn t05_error_before_rng_unset_args_shadowing_and_trace_parity() {
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
real matrix bad_tile_rng() {
    return(mean(J(1e9, 1e9, 0) :<= runiform(1, 1)))
}
rseed(123456)
EXPECTED_U = runiform(1, 1)
rseed(123456)
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            let err = vm
                .run(&mut host, b"Z = bad_tile_rng()", &RunOptions::abort())
                .expect_err("impossible J() tile must return r(3900)");
            assert_eq!(err.stata_rc(), 3900);
            vm.run(
                &mut host,
                b"st_numscalar(\"rng_same\", runiform(1, 1) == EXPECTED_U)\nrseed(123456)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(
                scalar(&host, "rng_same"),
                1.0,
                "RNG changed before impossible J() error on {engine:?}"
            );

            // `(A :+ B) :* runiform(1, 1)` MUST fail r(3200) BEFORE drawing RNG!
            let err_elem = vm
                .run(
                    &mut host,
                    r#"
real matrix bad_elem_rng() {
    real matrix A, B
    A = J(2, 3, 1); B = J(3, 2, 1)
    return((A :+ B) :* runiform(1, 1))
}
Z_E = bad_elem_rng()
"#
                    .as_bytes(),
                    &RunOptions::abort(),
                )
                .expect_err("nonconformable (A :+ B) must fail r(3200)");
            assert_eq!(err_elem.stata_rc(), 3200);
            vm.run(
                &mut host,
                b"st_numscalar(\"rng_same_elem\", runiform(1, 1) == EXPECTED_U)\nrseed(123456)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "rng_same_elem"), 1.0);

            // `assoc' * runiform(1, 1)` MUST fail r(3250) BEFORE drawing RNG!
            let err_tr = vm
                .run(
                    &mut host,
                    r#"
real matrix bad_tr_rng() {
    transmorphic A
    A = asarray_create()
    return(A' * runiform(1, 1))
}
Z_T = bad_tr_rng()
"#
                    .as_bytes(),
                    &RunOptions::abort(),
                )
                .expect_err("non-transposable asarray must fail r(3250)");
            assert_eq!(err_tr.stata_rc(), 3250);
            vm.run(
                &mut host,
                b"st_numscalar(\"rng_same_tr\", runiform(1, 1) == EXPECTED_U)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "rng_same_tr"), 1.0);

            // Unset local args to fused `J(unset_r, 2, 1) :<= M` and `select(unset_x, a :> b)`
            // must touch to `0x0` (r(3204) / r(3200)), NOT r(3499)!
            let err_uj = vm
                .run(
                    &mut host,
                    r#"
real matrix bad_unset_j() {
    real matrix M
    M = J(2, 2, 1)
    return(J(unset_r, 2, 1) :<= M)
}
Z_UJ = bad_unset_j()
"#
                    .as_bytes(),
                    &RunOptions::abort(),
                )
                .expect_err("J(0x0, 2, 1) must fail scalar required r(3204)");
            assert_eq!(err_uj.stata_rc(), 3204);

            let err_us = vm
                .run(
                    &mut host,
                    r#"
real matrix bad_unset_sel() {
    real colvector a
    a = (1 \ 2)
    return(select(unset_x, a :> 0))
}
Z_US = bad_unset_sel()
"#
                    .as_bytes(),
                    &RunOptions::abort(),
                )
                .expect_err("select(0x0, 2x1) must fail conformability r(3200)");
            assert_eq!(err_us.stata_rc(), 3200);
        }

        // Shadowing `mean`, `J`, `colsum`, `rowsum`, `select` (including mid-arg side-effect).
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            let shadow_prog = r#"
real scalar mean(real matrix X) return(sum(X) + 1000)
real scalar bump_once(real scalar c) {
    c = c + 1
    return(c)
}
real scalar run_shadow() {
    real scalar cnt
    real matrix M
    cnt = 0
    M = (1, 2 \ 3, 4)
    return(mean(J(2, 2, bump_once(cnt)) :<= M) * 10 + cnt)
}
st_numscalar("sh_out", run_shadow())
"#;
            vm.run(&mut host, shadow_prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host, "sh_out"), 10041.0);

            let shadow_all = r#"
real matrix J(real scalar r, real scalar c, real scalar v) return((v + 5, v + 5 \ v + 5, v + 5))
real scalar colsum(real matrix X) return(sum(X) + 200)
real scalar rowsum(real matrix X) return(sum(X) + 300)
real scalar select(real matrix X, real matrix C) return(sum(X) + sum(C) + 400)
real scalar run_sh_all() {
    real matrix A, B
    A = (1, 2 \ 3, 4)
    B = (2, 2 \ 2, 2)
    return(sum(mean(J(2, 2, 1) :<= A)) + colsum(A :* B) + rowsum(A') + select(A, A :> 1))
}
st_numscalar("sh_all", run_sh_all())
"#;
            let mut vm2 = MataVm::new();
            vm2.set_engine_mode(engine);
            let mut host2 = TestHost::default();
            vm2.run(&mut host2, shadow_all.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host2, "sh_all"), 1943.0 - 1000.0);
        }

        // Exact `trace_builtin_call` parity between unfused `Ast+Ref` and fused `Bytecode+Opt`.
        let trace_prog = r#"
real scalar run_traced() {
    real matrix A, B, M
    A = (1, 2 \ 3, 4)
    B = (5, 6 \ 7, 8)
    M = (1, 2 \ 3, 4)
    return(sum(mean(J(2, 2, 2) :<= M)) + sum(colsum(A :* B)) + sum(rowsum(A')) + sum(select(A, A[., 1] :> 1)) + sum(J(2, 2, 1) :<= 2))
}
st_numscalar("tr_out", run_traced())
"#;
        let trace_opts = RunOptions {
            source_sha256: Some("t05-trace-sha".into()),
            ..RunOptions::abort()
        };
        let mut ast_vm = MataVm::new();
        ast_vm.set_engine_mode(MataEngineMode::Ast);
        let mut ast_host = TestHost::default();
        ast_vm
            .run(&mut ast_host, trace_prog.as_bytes(), &trace_opts)
            .unwrap();

        let mut bc_vm = MataVm::new();
        bc_vm.set_engine_mode(MataEngineMode::Bytecode);
        let mut bc_host = TestHost::default();
        bc_vm
            .run(&mut bc_host, trace_prog.as_bytes(), &trace_opts)
            .unwrap();

        assert_eq!(
            scalar(&ast_host, "tr_out").to_bits(),
            scalar(&bc_host, "tr_out").to_bits()
        );
        assert!(
            ast_host.trace.len() >= 5,
            "trace parity test must be non-vacuous, got {:?}",
            ast_host.trace
        );
        assert_eq!(
            ast_host.trace, bc_host.trace,
            "fused Bytecode+Opt must record identical builtin traces to Ast+Ref"
        );
    }

    #[test]
    fn t06a_scratch_pool_caps_clone_exclusion_clear_missing_reset_and_oom_eviction() {
        use crate::scratch_pool::{MAX_SCRATCH_BUFFERS, MAX_SCRATCH_BYTES, ScratchPool};
        use crate::value::{MataReal, Matrix, MissingState};

        let mut pool = ScratchPool::default();
        for _ in 0..(MAX_SCRATCH_BUFFERS + 10) {
            let v = vec![MataReal::ZERO; 1024];
            let _ = pool.recycle_vec(v);
        }
        assert!(pool.retained_buffers() <= MAX_SCRATCH_BUFFERS);
        assert!(pool.retained_bytes() <= MAX_SCRATCH_BYTES);

        // Clone starts EMPTY (never duplicates retained scratch memory).
        let cloned = pool.clone();
        assert_eq!(cloned.retained_buffers(), 0);
        assert_eq!(cloned.retained_bytes(), 0);

        // Byte-cap enforcement: recycling 16 × 3 MiB buffers evicts FIFO so retained bytes NEVER
        // exceed 32 MiB, and a single > 32 MiB buffer is rejected cleanly.
        pool.clear();
        for _ in 0..16 {
            let v = vec![MataReal::ZERO; 3 * 1024 * 1024 / std::mem::size_of::<MataReal>()];
            assert!(pool.recycle_vec(v));
            assert!(pool.retained_bytes() <= MAX_SCRATCH_BYTES);
            assert!(pool.retained_buffers() <= MAX_SCRATCH_BUFFERS);
        }
        assert!(pool.retained_bytes() <= MAX_SCRATCH_BYTES);
        assert!(pool.retained_buffers() <= 10);
        assert!(
            !pool.recycle_vec(vec![
                MataReal::ZERO;
                (MAX_SCRATCH_BYTES / std::mem::size_of::<MataReal>())
                    + 1
            ]),
            "buffer larger than MAX_SCRATCH_BYTES must not be retained"
        );
        assert!(pool.retained_bytes() <= MAX_SCRATCH_BYTES);

        // Global 32-buffer cap across distinct size buckets (6 buckets × 6 = 36 > 32)
        // and multi-bucket 32 MiB byte-cap eviction boundary (distinct 4 MiB / 8 MiB / 16 MiB
        // buckets totaling > 32 MiB so evict_one() rotates across buckets).
        pool.clear();
        let multi_sizes = [8usize, 16, 32, 64, 128, 256];
        for &sz in &multi_sizes {
            for _ in 0..6 {
                assert!(pool.recycle_vec(vec![MataReal::ZERO; sz]));
                assert!(pool.retained_buffers() <= MAX_SCRATCH_BUFFERS);
                assert!(pool.retained_bytes() <= MAX_SCRATCH_BYTES);
            }
        }
        assert_eq!(pool.retained_buffers(), MAX_SCRATCH_BUFFERS);

        pool.clear();
        let big_buckets = [
            512 * 1024usize,      // 4 MiB
            1024 * 1024usize,     // 8 MiB
            2 * 1024 * 1024usize, // 16 MiB
            1536 * 1024usize,     // 12 MiB
        ];
        for _ in 0..3 {
            for &elems in &big_buckets {
                assert!(pool.recycle_vec(vec![MataReal::ZERO; elems]));
                assert!(pool.retained_bytes() <= MAX_SCRATCH_BYTES);
                assert!(pool.retained_buffers() <= MAX_SCRATCH_BUFFERS);
            }
        }
        assert!(pool.retained_bytes() > 0 && pool.retained_bytes() <= MAX_SCRATCH_BYTES);
        assert!(pool.retained_buffers() <= MAX_SCRATCH_BUFFERS);

        // `clear()` drops retained bytes to 0.
        pool.clear();
        assert_eq!(pool.retained_buffers(), 0);
        assert_eq!(pool.retained_bytes(), 0);

        // Recycled `RealMatrix` starts with `MissingState::Unknown`, never stale `None`.
        let m_clean = Matrix::filled(8, 8, MataReal::new(1.0)).unwrap();
        assert!(!m_clean.has_missing());
        assert!(pool.recycle_real_matrix(m_clean));
        let (mut buf, hit) = pool.take_reals(8, 8).unwrap();
        assert!(hit, "expected scratch pool hit");
        buf.resize(64, MataReal::MISSING);
        let m_reused = Matrix::from_vec(8, 8, buf).unwrap();
        assert_eq!(m_reused.missing_state(), MissingState::Unknown);
        assert!(
            m_reused.has_missing(),
            "recycled buffer must detect new missing cells!"
        );

        // Tight-heap OOM self-eviction: pooled buffers are cleared before returning r(3900).
        let _ = pool.recycle_vec(vec![MataReal::ZERO; 128]);
        assert_eq!(pool.retained_buffers(), 1);
        let _guard = TestAllocLimitGuard::new(64);
        let err = pool
            .take_reals(16, 16)
            .expect_err("256 > 64 limit must return r(3900)");
        assert_eq!(err.stata_rc(), 3900);
        assert_eq!(pool.retained_buffers(), 0, "pool must self-evict on OOM");
    }

    #[test]
    fn t06a_depth_200_vm_wide_cap_self_matmul_capture_and_alloc_drop() {
        use crate::scratch_pool::{MAX_SCRATCH_BUFFERS, MAX_SCRATCH_BYTES};

        let prog = r#"
real scalar rec_scratch(real scalar d) {
    real matrix A, B
    A = J(16, 16, d)
    B = J(16, 16, 0.5)
    A = A * B
    if (d <= 1) return(sum(A))
    return(rec_scratch(d - 1) + A[1, 1])
}
real scalar tight_loop(real scalar n) {
    real matrix A, B, C
    real scalar i, s
    A = J(16, 16, 1.25)
    B = J(16, 16, 0.75)
    s = 0
    for (i = 1; i <= n; i++) {
        C = A * B
        A = A * B
        s = s + C[1, 1]
    }
    return(s + sum(A))
}
real scalar self_update_err(real matrix X) {
    X = X * J(3, 3, 1)
    return(1)
}
st_numscalar("out_rec", rec_scratch(195))
st_numscalar("out_loop", tight_loop(40))
"#;
        let mut expected = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            let pair = (
                scalar(&host, "out_rec").to_bits(),
                scalar(&host, "out_loop").to_bits(),
            );
            if let Some(exp) = expected {
                assert_eq!(
                    pair, exp,
                    "T06a depth-200/self-matmul mismatch on {engine:?}"
                );
            } else {
                expected = Some(pair);
            }
            assert!(vm.scratch_pool_retained_bytes() <= MAX_SCRATCH_BYTES);
            assert!(vm.scratch_pool_retained_buffers() <= MAX_SCRATCH_BUFFERS);
            if engine == MataEngineMode::Bytecode {
                let (hits, recycles) = vm.scratch_pool_stats();
                assert!(
                    hits >= 60 && recycles >= 60,
                    "expected material scratch-pool reuse on tight matrix loop + depth-195, got hits={hits} recycles={recycles}"
                );
            }

            // Error-rollback preservation: failing `X = X * J(3,3,1)` leaves caller's global `G` intact.
            vm.run(&mut host, b"G = J(2, 2, 7.5)", &RunOptions::abort())
                .unwrap();
            let err = vm
                .run(
                    &mut host,
                    b"R_ERR = self_update_err(G)",
                    &RunOptions::abort(),
                )
                .expect_err("2x2 * 3x3 must fail r(3200)");
            assert_eq!(err.stata_rc(), 3200);
            vm.run(
                &mut host,
                b"st_numscalar(\"g_intact\", sum(G))",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "g_intact"), 30.0);

            // `MataVm::Clone` starts with 0 pooled bytes, and `mata clear` drops retained bytes to 0.
            let cloned = vm.clone();
            assert_eq!(cloned.scratch_pool_retained_bytes(), 0);
            assert_eq!(cloned.scratch_pool_retained_buffers(), 0);

            // Re-entrant `stata("mata: ...")` inside a matrix loop stays bit-identical across all 6 modes.
            let mut rhost = TestHost::default();
            let reent_prog = r#"
real scalar reent_work() {
    external real matrix REENT_TMP
    real matrix A, B, C
    real scalar i, acc
    A = J(12, 12, 1.5)
    B = J(12, 12, 0.25)
    acc = 0
    for (i = 1; i <= 5; i++) {
        C = A * B
        stata("mata: REENT_TMP = J(12, 12, 2.0) * J(12, 12, 0.5)")
        acc = acc + C[1, 1] + sum(REENT_TMP)
        A = C
    }
    return(acc)
}
st_numscalar("reent_out", reent_work())
"#;
            vm.run(&mut rhost, reent_prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("reentrant {engine:?}: {e}"));
            let reent_val = scalar(&rhost, "reent_out");
            // Exact expected sum across 5 iterations:
            // C_1[1,1]=4.5, C_2=13.5, C_3=40.5, C_4=121.5, C_5=364.5 => sum = 544.5;
            // sum(REENT_TMP) = 144 * 12 = 1728 per iter => 5*1728 = 8640; total = 9184.5.
            assert_eq!(reent_val.to_bits(), 9184.5_f64.to_bits());
            assert!(vm.scratch_pool_retained_bytes() <= MAX_SCRATCH_BYTES);
            assert!(vm.scratch_pool_retained_buffers() <= MAX_SCRATCH_BUFFERS);

            // Interrupt (`r(1)`) preservation: interrupting a tight matrix loop leaves global `G` intact.
            let mut ihost = TestHost {
                interrupt_after: Some(25),
                ..TestHost::default()
            };
            let ierr = vm
                .run(
                    &mut ihost,
                    b"real scalar spin_m(real matrix X) { real matrix T, U; U = X * J(2, 2, 1); while (1) { T = U * J(2, 2, 1); U = T; }; return(0); }\nspin_m(G)",
                    &RunOptions::abort(),
                )
                .expect_err("must interrupt with r(1)");
            assert_eq!(ierr, crate::MataError::Interrupted);
            assert!(vm.scratch_pool_retained_bytes() <= MAX_SCRATCH_BYTES);
            vm.run(
                &mut host,
                b"st_numscalar(\"g_after_int\", sum(G))",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "g_after_int"), 30.0);

            vm.clear();
            assert_eq!(vm.scratch_pool_retained_bytes(), 0);
            assert_eq!(vm.scratch_pool_retained_buffers(), 0);
        }
    }

    #[test]
    fn m3_round2_fusion_soundness_and_oom_eviction() {
        // 1. Fused `select` and `J` must NOT snapshot bare-ident args
        //    before later mutating arguments execute (and `st_view`+`st_store` stays live).
        let f2_prog = r#"
real colvector mutx(real matrix X) {
    X = X :* 10
    return(J(rows(X), 1, 1))
}
real matrix r_select() {
    real matrix X
    X = (1, 2 \ 3, 4)
    return(select(X, mutx(X) :> 0))
}
real matrix r_select_t() {
    real matrix X
    X = (1, 2 \ 3, 4)
    return(select(X, mutx(X)' :> 0))
}
real scalar r_select_inc() {
    real scalar x
    x = 2
    return(select(x, x++ :== 2))
}
real scalar mutn(real scalar n) {
    n = n + 1
    return(2)
}
real matrix j_lhs() {
    real scalar n
    n = 1
    return(J(n, mutn(n), 5) :== (5, 5))
}
real matrix j_rhs() {
    real scalar n
    n = 1
    return((5, 5) :== J(n, mutn(n), 5))
}
real scalar j_inc() {
    real scalar x
    x = 1
    return(rows(J(x, x++, 4) :== 4))
}
st_numscalar("s_sel", sum(r_select()))
st_numscalar("s_selt", sum(r_select_t()))
st_numscalar("s_selinc", r_select_inc())
st_numscalar("s_jlhs", rows(j_lhs()) * 10 + sum(j_lhs()))
st_numscalar("s_jrhs", rows(j_rhs()) * 10 + sum(j_rhs()))
st_numscalar("s_jinc", j_inc())
"#;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, f2_prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host, "s_sel"), 100.0, "{engine:?}");
            assert_eq!(scalar(&host, "s_selt"), 100.0, "{engine:?}");
            assert_eq!(scalar(&host, "s_selinc"), 3.0, "{engine:?}");
            assert_eq!(scalar(&host, "s_jlhs"), 24.0, "{engine:?}");
            assert_eq!(scalar(&host, "s_jrhs"), 24.0, "{engine:?}");
            assert_eq!(scalar(&host, "s_jinc"), 2.0, "{engine:?}");
        }

        // 2. Right-hand `J` shadowing & `TouchLocal` order (`x :== J(x,1,1)` and
        //    undeclared `rows(x :== J(1,1,x))`).
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
real scalar J(real scalar x, real scalar y, real scalar z) {
    x = 7
    return(2)
}
real scalar probe_j_shadow() {
    real scalar x
    x = 2
    return((x :== J(x, 1, 1)) * 10 + x)
}
real scalar probe_mean_j_shadow() {
    real scalar x
    x = 2
    return(mean(x :== J(x, 1, 1)) * 10 + x)
}
st_numscalar("p_jsh", probe_j_shadow())
st_numscalar("p_mjsh", probe_mean_j_shadow())
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host, "p_jsh"), 17.0, "{engine:?}");
            assert_eq!(scalar(&host, "p_mjsh"), 17.0, "{engine:?}");

            let mut vm2 = MataVm::new();
            vm2.set_engine_mode(engine);
            let mut host2 = TestHost::default();
            // Black-box StataNow/SE 19.5: inside a function, undeclared `x` starts as `0x0` real,
            // so `x :== J(1, 1, x)` is `0x0 :== 0x0` (`0x0`, `rows == 0`).
            vm2.run(
                &mut host2,
                b"real scalar probe_touch() return(rows(x :== J(1, 1, x)))\nst_numscalar(\"pt_r\", probe_touch())",
                &RunOptions::abort(),
            )
            .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host2, "pt_r"), 0.0, "{engine:?}");
        }

        // 3. Reentrant function redefinition via `stata()` during `colsum(install():*1)`
        //    and `install() :== J(x, 1, 1)`.
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
real scalar install_colsum() {
    stata("mata: real scalar colsum(real matrix X) return(7)")
    return(2)
}
real scalar run_re_colsum() {
    return(colsum(install_colsum() :* 1))
}
st_numscalar("re_cs", run_re_colsum())
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host, "re_cs"), 2.0, "{engine:?}");

            let mut vm2 = MataVm::new();
            vm2.set_engine_mode(engine);
            let mut host2 = TestHost::default();
            vm2.run(
                &mut host2,
                r#"
real scalar install_j() {
    stata("mata: real scalar J(real scalar x, real scalar y, real scalar z) { x = 7; return(2); }")
    return(2)
}
real scalar run_re_j() {
    real scalar x
    x = 2
    return((install_j() :== J(x, 1, 1)) * 10 + x)
}
st_numscalar("re_j", run_re_j())
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host2, "re_j"), 17.0, "{engine:?}");
        }

        // 4. `void()' * runiform(1,1)` / `_error(999)` / `unset_var` must fail r(3250)
        //    BEFORE evaluating RHS (preserving RNG state), and `asarray'` fails r(3250).
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
void nope() return
rseed(777)
EXP_U = runiform(1, 1)
rseed(777)
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            let e1 = vm
                .run(
                    &mut host,
                    b"real matrix pv1() return(nope()' * runiform(1, 1))\nZ = pv1()",
                    &RunOptions::abort(),
                )
                .expect_err("void transpose must fail r(3250)");
            assert_eq!(e1.stata_rc(), 3250, "{engine:?}");
            vm.run(
                &mut host,
                b"st_numscalar(\"rng_ok\", runiform(1, 1) == EXP_U)",
                &RunOptions::abort(),
            )
            .unwrap();
            assert_eq!(scalar(&host, "rng_ok"), 1.0, "{engine:?}");

            let e2 = vm
                .run(
                    &mut host,
                    b"real matrix pv2() return(nope()' * _error(999))\nZ = pv2()",
                    &RunOptions::abort(),
                )
                .expect_err("void transpose must fail r(3250) before _error(999)");
            assert_eq!(e2.stata_rc(), 3250, "{engine:?}");

            let e3 = vm
                .run(
                    &mut host,
                    b"real matrix pv3() return(nope()' * unset_rhs)\nZ = pv3()",
                    &RunOptions::abort(),
                )
                .expect_err("void transpose must fail r(3250) before unset_rhs r(3499)");
            assert_eq!(e3.stata_rc(), 3250, "{engine:?}");
        }

        // 5. Right-nested `x :+ (y :+ 1)` reads `x` before `y` (invalidated external
        //    `x` raises r(3498) before undefined `y` raises r(3499)).
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
GEXT = 1
real scalar drop_and_eval() {
    external GEXT
    stata("mata: mata drop GEXT")
    return(GEXT :+ (unset_y :+ 1))
}
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
            let err = vm
                .run(&mut host, b"Z = drop_and_eval()", &RunOptions::abort())
                .expect_err("invalidated external GEXT must fail before unset_y");
            assert_eq!(err.stata_rc(), 3498, "{engine:?}: {err}");
        }

        // 6. `ValidateElemConform` exact string-repetition & rc parity.
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(
                &mut host,
                r#"
string matrix f1(string matrix s, real scalar n, string matrix t) return((s :* n) :+ t)
string matrix f2(real scalar n, string matrix s, string matrix t) return((n :* s) :+ t)
real matrix g11(real matrix a, string matrix s) return((a :* s) :== s)
st_numscalar("ok_f1", f1(("ab", "c"), 2, ("x", "y")) == ("ababx", "ccy"))
st_numscalar("ok_f2", f2(2, ("ab", "c"), ("x", "y")) == ("ababx", "ccy"))
st_numscalar("ok_g11", g11((2, 3), ("a", "c")) == (0, 0))
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            assert_eq!(scalar(&host, "ok_f1"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "ok_f2"), 1.0, "{engine:?}");
            assert_eq!(scalar(&host, "ok_g11"), 1.0, "{engine:?}");

            for (fn_src, want_rc) in [
                (
                    r#"real matrix e1() { s = "a"; t = "b"; u = "c"; return((s :- t) :+ u); }"#,
                    3251,
                ),
                (
                    r#"real matrix e2() { s = "a"; return((s :+ 1) :+ 2); }"#,
                    3251,
                ),
                (
                    r#"real matrix e3() { s = "a"; t = "b"; return((s :/ t) :+ 1); }"#,
                    3251,
                ),
                (
                    r#"real matrix e4() { p = NULL; return((p :+ 1) :+ 1); }"#,
                    3251,
                ),
                (
                    r#"real matrix e5() { p = NULL; return((p + 1) + 2); }"#,
                    199,
                ),
            ] {
                let name = &fn_src[12..14];
                let code = format!("{fn_src}\nZ = {name}()");
                let err = vm
                    .run(&mut host, code.as_bytes(), &RunOptions::abort())
                    .expect_err("expected error");
                assert_eq!(err.stata_rc(), want_rc, "{engine:?} {fn_src}: got {err}");
            }
        }

        // 7. 24-deep nested `J(...) :== (...)`, `colsum(... :* 1)`,
        //    `colsum(...')`, and `select(A, A :>= ...)` compile linearly with tiny bytecode.
        let build_nested = |depth: usize, open: &str, close: &str, leaf: &str| {
            let mut s = String::new();
            for _ in 0..depth {
                s.push_str(open);
            }
            s.push_str(leaf);
            for _ in 0..depth {
                s.push_str(close);
            }
            s
        };
        let n_j = build_nested(24, "(J(1,1,0) :== ", ")", "A");
        let n_cs = build_nested(24, "colsum(", " :* 1)", "1");
        let n_ct = build_nested(24, "colsum((", ")')", "1");
        let n_sel = build_nested(24, "select(A, A :>= ", ")", "0");
        let nest_prog = format!(
            "real scalar fn_j(real scalar A) return({n_j})\n\
             real scalar fn_cs() return({n_cs})\n\
             real scalar fn_ct() return({n_ct})\n\
             real scalar fn_sel(real scalar A) return({n_sel})\n\
             st_numscalar(\"nj\", fn_j(1))\n\
             st_numscalar(\"ncs\", fn_cs())\n\
             st_numscalar(\"nct\", fn_ct())\n\
             st_numscalar(\"nsel\", fn_sel(1))\n"
        );
        let mut ref_vals: Option<(f64, f64, f64, f64)> = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, nest_prog.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            let got = (
                scalar(&host, "nj"),
                scalar(&host, "ncs"),
                scalar(&host, "nct"),
                scalar(&host, "nsel"),
            );
            if let Some(rv) = ref_vals {
                assert_eq!(got, rv, "nested 24-deep mismatch on {engine:?}");
            } else {
                ref_vals = Some(got);
            }
            if engine == MataEngineMode::Bytecode {
                for fname in ["fn_j", "fn_cs", "fn_ct", "fn_sel"] {
                    let f = vm.lookup_function(fname).unwrap();
                    let bf = f
                        .bytecode
                        .as_ref()
                        .expect("24-deep function must compile cleanly");
                    assert!(
                        bf.ops.len() < 2_000,
                        "exponential blowup on {fname}: {} ops",
                        bf.ops.len()
                    );
                }
            }
        }

        // 8. P2 (3-scalar FusedElemTernary): `runiform`/`rnormal` reuse
        //    pooled scratch buffers in Opt mode, and scalar ternary chains match bit-for-bit.
        let mut vm_opt = MataVm::new();
        vm_opt.set_engine_mode(MataEngineMode::Bytecode);
        let mut host = TestHost::default();
        vm_opt
            .run(
                &mut host,
                r#"
real scalar burn_j() {
    return(sum(J(20, 20, 1)))
}
rseed(42)
_a = burn_j()
_u = runiform(20, 20)
_n = rnormal(20, 20, 0, 1)
"#
                .as_bytes(),
                &RunOptions::abort(),
            )
            .unwrap();
        let (hits, recycles) = vm_opt.scratch_pool.stats();
        assert!(
            hits >= 1 && recycles >= 1,
            "runiform/rnormal should reuse recycled RealMatrix scratch (hits={hits}, recycles={recycles})"
        );

        let scalar_chain_prog = r#"
real matrix sc_chain() {
    real scalar s, i, z1, z2, z3, z4
    s = -0.0
    for (i = 1; i <= 10; i++) {
        s = s + i + 1
    }
    z1 = -0.0 + (-0.0) + (-0.0)
    z2 = (-0.0 + (-0.0)) + 0.0
    z3 = (6e307 + 6e307) :* 0
    z4 = 1 + (.a + 2)
    return((s, z1, z2, z3, z4))
}
RES = sc_chain()
"#;
        let mut ref_bits: Option<Vec<u64>> = None;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut h = TestHost::default();
            vm.run(&mut h, scalar_chain_prog.as_bytes(), &RunOptions::abort())
                .unwrap();
            let id = *vm.globals.get("RES").unwrap();
            let crate::value::MataValue::RealMatrix(m) = vm.slots.get(id).unwrap() else {
                panic!("expected RealMatrix");
            };
            let bits: Vec<u64> = m
                .as_slice()
                .iter()
                .map(|x| x.to_stata_double().to_bits())
                .collect();
            if let Some(ref rb) = ref_bits {
                assert_eq!(&bits, rb, "scalar chain mismatch on {engine:?}");
            } else {
                ref_bits = Some(bits);
            }
        }
    }

    #[test]
    fn m3_round3_read_order_and_alloc_layer_eviction() {
        // 1. Fused `select` and `J`-tile superinstructions must preserve exact
        //    left-to-right argument read & validation order for bare-identifier by-ref arguments
        //    (views / freed externals / unset locals) across all 6 `(Engine x Kernel)` modes.
        let cases: &[(&str, &str, i32)] = &[
            (
                "select_bad_cmp_shape",
                "return(select(GX, (1, 2, 3) :== (1, 2)))",
                3200,
            ),
            (
                "select_unset_cmp_lhs",
                "return(select(GX, unsetc :> 0))",
                3498,
            ),
            (
                "select_bad_cmp_type",
                "return(select(GX, 1 :> \"a\"))",
                3253,
            ),
            (
                "select_valid_cmp_reads_x",
                "return(select(GX, (1 \\ 2) :== (1 \\ 2)))",
                3498,
            ),
            (
                "select_2d_broadcast_reads_x",
                "return(select(GX, ((1, 2) \\ (3, 4)) :== (1, 2)))",
                3498,
            ),
            (
                "select_expr_arg0_eager",
                "return(select(GX + 0, (1, 2, 3) :== (1, 2)))",
                3498,
            ),
            ("j_lhs_neg_r_before_c", "return(J(-1, GX, 1) :== 1)", 3300),
            (
                "j_lhs_unset_r_before_c",
                "return(J(unset_r, GX, 1) :== 1)",
                3204,
            ),
            (
                "j_lhs_str_r_before_c",
                "return(J(\"a\", GX, 1) :== 1)",
                3253,
            ),
            ("j_lhs_miss_r_before_c", "return(J(., GX, 1) :== 1)", 3300),
            ("j_lhs_neg_c_before_v", "return(J(1, -1, GX) :== 1)", 3300),
            (
                "j_lhs_unset_c_before_v",
                "return(J(1, unset_c, GX) :== 1)",
                3204,
            ),
            ("j_rhs_neg_r_before_c", "return(1 :== J(-1, GX, 1))", 3300),
            (
                "j_rhs_unset_r_before_c",
                "return(1 :== J(unset_r, GX, 1))",
                3204,
            ),
            ("j_rhs_neg_c_before_v", "return(1 :== J(1, -1, GX))", 3300),
            ("mean_j_lhs_neg_r", "return(mean(J(-1, GX, 1) :== 1))", 3300),
            (
                "mean_j_rhs_unset_r",
                "return(mean(1 :== J(unset_r, 1, GX)))",
                3204,
            ),
            (
                "mean_m_lhs_before_j",
                "return(mean(GX :== J(-1, 1, 1)))",
                3498,
            ),
            ("j_lhs_ok_then_m_fails", "return(J(1, 1, 1) :== GX)", 3498),
            ("j_lhs_v_before_m", "return(J(1, 1, GX) :== unset_m)", 3498),
        ];

        for &(label, body, expected_rc) in cases {
            let src = format!(
                "real matrix probe() {{\n    external real matrix GX\n    rmexternal(\"GX\")\n    {body}\n}}\nGX = (1 \\ 2)\nZ = probe()\n"
            );
            for engine in ALL_TWO_MODES {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut host = TestHost::default();
                let err = vm
                    .run(&mut host, src.as_bytes(), &RunOptions::abort())
                    .expect_err(&format!("{label} ({engine:?}) must fail"));
                assert_eq!(
                    err.stata_rc(),
                    expected_rc,
                    "{label} ({engine:?}): expected r({expected_rc}), got {err}"
                );
            }
        }

        // 2. Allocation-layer ScratchPool eviction + fallible `MataString::try_from_slice`
        //    + fallible `minindex`/`maxindex` under step-by-step `fail_on_nth`.
        let mut vm = MataVm::new();
        vm.set_engine_mode(MataEngineMode::Bytecode);
        let mut host = TestHost::default();
        vm.run(
            &mut host,
            b"real scalar warm() return(sum(J(200, 200, 1)))\n_w = warm()\n",
            &RunOptions::abort(),
        )
        .unwrap();
        assert!(
            vm.scratch_pool.retained_bytes()
                >= 200 * 200 * std::mem::size_of::<crate::value::MataReal>(),
            "expected warmed scratch pool"
        );
        // Eviction only `try_lock`s the process-wide registry, so it can lose a round to a parallel
        // test that is registering its own pool.
        assert!((0..1_000).any(|_| {
            std::thread::yield_now();
            crate::scratch_pool::evict_thread_scratch_pools()
        }));
        assert_eq!(vm.scratch_pool.retained_bytes(), 0);
        assert_eq!(vm.scratch_pool.retained_buffers(), 0);
        assert!(!crate::scratch_pool::evict_thread_scratch_pools());

        assert_eq!(
            crate::value::MataString::try_from_slice(b"short")
                .unwrap()
                .as_bytes(),
            b"short"
        );
        let long = b"0123456789abcdef_long_string";
        assert_eq!(
            crate::value::MataString::try_from_slice(long)
                .unwrap()
                .as_bytes(),
            long
        );
        {
            let _guard = crate::value::TestAllocLimitGuard::new(8);
            let err = crate::value::MataString::try_from_slice(long).unwrap_err();
            assert_eq!(err.stata_rc(), 3900);
        }

        vm.run(
            &mut host,
            b"V_mm = (3, 1, 2, 1, 4, 2)\nI_mm = .; W_mm = .\n",
            &RunOptions::abort(),
        )
        .unwrap();
        for stmt in [
            "minindex(V_mm, 3, I_mm, W_mm)",
            "maxindex(V_mm, 3, I_mm, W_mm)",
        ] {
            let mut saw_oom = false;
            for nth in 1..=6 {
                let _guard = crate::value::TestAllocLimitGuard::fail_on_nth(nth);
                match vm.run(&mut host, stmt.as_bytes(), &RunOptions::abort()) {
                    Ok(()) => break,
                    Err(e) => {
                        assert_eq!(e.stata_rc(), 3900, "{stmt} fail_on_nth({nth}): {e}");
                        saw_oom = true;
                    }
                }
            }
            assert!(saw_oom, "expected OOM hit on {stmt}");
        }
    }

    #[test]
    fn m6_hoisted_decls_and_implicit_0x0_ast_bc_parallel_parity() {
        // Verify AST == Bytecode (including multi-worker parallel host) on:
        // 1. Loop-carried local decl hoisted out of `for` (must NOT reset per iteration or
        //    mis-parallelize as a loop-private kill).
        // 2. Uninitialized `read_only_local` inside a candidate parallel `for` loop (must fall
        //    back cleanly and evaluate as `0 x 0` real).
        // 3. Hoisted `external` inside untaken `if` and after use + `external` type checks.
        let src = r#"
g_ext_m6 = 31
real colvector f_loop_carry(real scalar n) {
    real colvector out
    real scalar i
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        real scalar acc
        if (i == 1) acc = 10
        else acc = acc + 1
        out[i] = acc
    }
    return(out)
}
real colvector f_uninit_ro(real scalar n) {
    real colvector out
    real scalar i
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        out[i] = rows(uninit_ro) + (uninit_ro == J(0, 0, .)) * i
    }
    return(out)
}
real scalar f_late_ext(real scalar flag) {
    v = g_ext_m6
    if (flag) {
        external real scalar g_ext_m6
    }
    return(v)
}
st_numscalar("lc_sum", sum(f_loop_carry(64)))
st_numscalar("ro_sum", sum(f_uninit_ro(64)))
st_numscalar("le_val", f_late_ext(0))
"#;
        for engine in ALL_TWO_MODES {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            let mut host = TestHost::default();
            vm.run(&mut host, src.as_bytes(), &RunOptions::abort())
                .unwrap_or_else(|e| panic!("{engine:?}: {e}"));
            // sum(10..73) = 64 * (10 + 73) / 2 = 2656
            assert_eq!(scalar(&host, "lc_sum"), 2656.0, "{engine:?}");
            // sum(1..64) = 2080
            assert_eq!(scalar(&host, "ro_sum"), 2080.0, "{engine:?}");
            assert_eq!(scalar(&host, "le_val"), 31.0, "{engine:?}");
        }
    }
}

#[derive(Clone, Copy)]
enum BcValKind {
    Real,
    Complex,
    String,
    Pointer,
    Struct,
    AssocArray,
    Void,
}

impl BcValKind {
    const fn type_name(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::Complex => "complex",
            Self::String => "string",
            Self::Pointer => "pointer",
            Self::Struct => "struct",
            Self::AssocArray => "asarray",
            Self::Void => "void",
        }
    }
}

#[inline]
fn to_simd_bin_op(op: BinaryOp) -> Option<SimdBinOp> {
    match op {
        BinaryOp::Add | BinaryOp::ColonAdd => Some(SimdBinOp::Add),
        BinaryOp::Sub | BinaryOp::ColonSub => Some(SimdBinOp::Sub),
        BinaryOp::ColonMul => Some(SimdBinOp::Mul),
        BinaryOp::ColonDiv => Some(SimdBinOp::Div),
        _ => None,
    }
}

#[inline]
fn to_simd_cmp_op(op: BinaryOp) -> Option<SimdCmpOp> {
    match op {
        BinaryOp::ColonEq => Some(SimdCmpOp::Eq),
        BinaryOp::ColonNe => Some(SimdCmpOp::Ne),
        BinaryOp::ColonLt => Some(SimdCmpOp::Lt),
        BinaryOp::ColonLe => Some(SimdCmpOp::Le),
        BinaryOp::ColonGt => Some(SimdCmpOp::Gt),
        BinaryOp::ColonGe => Some(SimdCmpOp::Ge),
        _ => None,
    }
}

#[inline]
fn to_fused_stage2_op(op: BinaryOp) -> Option<FusedStage2Op> {
    if let Some(b) = to_simd_bin_op(op) {
        Some(FusedStage2Op::Arith(b))
    } else {
        to_simd_cmp_op(op).map(FusedStage2Op::Cmp)
    }
}
