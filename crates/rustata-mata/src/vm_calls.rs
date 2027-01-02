//! The short way of a call of a user's function or method.
//!
//! [`MataVm::call_user`] gives any arguments to any function. Most calls need little of that: the
//! function is compiled, and its arguments are variables, numbers, strings or matrices. For these a
//! [`CallKit`] has the frame, the registers and the answers to all questions that depend on the
//! function alone. It is made once and used again, and the arguments go straight into its registers.
//!
//! Whatever is not plain goes to `call_user`: [`MataVm::call_kit`] asks only questions that change
//! nothing, and if one of the answers is no, it hands over the arguments and `call_user` decides.

use std::sync::Arc;

use super::bc_exec::{BcExecScratch, BcReg, bc_is_scalar_class};
use super::{
    Arg, CachedCallee, ElType, Frame, Loc, LocalSlotLayout, MAX_CALL_DEPTH, MAX_USER_FN_TRACE_HITS,
    MataVm, MethodBcCacheEntry, OrgType, ScopedClassName, ThisCtx, TypeSpec, UserFunction,
    VarSlotId, check_declared, default_for_org, real_scalar_value, scalar_required,
};
use crate::bytecode::{BcOp, BytecodeFunc};
use crate::error::{MataError, MataResult};
use crate::host::MataHost;
use crate::value::{MataPointer, MataReal, MataValue, Matrix};

/// Kits that wait for the next call of one function. Deeper recursion makes its own.
const MAX_KITS: usize = 64;
/// As many lists of subscripts wait as `bc_scratch_pool` keeps.
const MAX_INDEX_POOLS: usize = 16;

/// What the declared type of a function says about its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResultRule {
    Any,
    Void,
    Scalar,
}

impl ResultRule {
    pub(super) fn of(ty: Option<&TypeSpec>) -> Self {
        match ty {
            Some(ty) if matches!(ty.eltype, Some(ElType::Void)) => Self::Void,
            Some(ty) if matches!(ty.orgtype, Some(OrgType::Scalar)) => Self::Scalar,
            _ => Self::Any,
        }
    }

    /// The result of a call of `name`, whose body returned `value`.
    #[inline(always)]
    pub(super) fn apply(self, value: MataValue, name: &str) -> MataResult<MataValue> {
        if let (Self::Scalar, MataValue::RealMatrix(m)) = (self, &value)
            && m.is_scalar()
        {
            return Ok(value);
        }
        match self {
            Self::Any => Ok(value),
            Self::Void => Ok(MataValue::Void),
            Self::Scalar if value.shape() == (1, 1) => Ok(value),
            Self::Scalar => Err(scalar_required(&format!("{name}()"))),
        }
    }
}

/// What is the same in all calls of a function, or of a method on objects of one class.
#[derive(Debug)]
struct CallPlan {
    function: Arc<UserFunction>,
    bytecode: Arc<BytecodeFunc>,
    /// The class whose method this is.
    class: Option<ScopedClassName>,
    /// The fewest arguments for which all others begin with a copy of their value in `unpassed`.
    min_passed: usize,
    unpassed: Vec<Option<MataValue>>,
    /// For each parameter, whether its type takes a real scalar.
    takes_real: Vec<bool>,
    result: ResultRule,
}

impl CallPlan {
    fn new(
        function: &Arc<UserFunction>,
        bytecode: Arc<BytecodeFunc>,
        class: Option<ScopedClassName>,
    ) -> Self {
        let params = &function.def.params;
        let unpassed: Vec<Option<MataValue>> = params
            .iter()
            .map(|param| first_value(param.ty.as_ref()))
            .collect();
        let needed = unpassed.iter().rposition(Option::is_none);
        let number = real_scalar_value(0.0);
        let takes_real = |ty: &TypeSpec| check_declared(ty, &number, "").is_ok();
        Self {
            min_passed: needed
                .map_or(0, |i| i + 1)
                .max(function.def.required_params()),
            unpassed,
            takes_real: params
                .iter()
                .map(|param| param.ty.as_ref().is_none_or(takes_real))
                .collect(),
            result: ResultRule::of(function.def.return_type.as_ref()),
            function: Arc::clone(function),
            bytecode,
            class,
        }
    }

    #[inline]
    fn takes(&self, passed: usize) -> bool {
        self.min_passed <= passed && passed <= self.takes_real.len()
    }
}

/// What a variable of this type begins with. `None`: an object is made for it.
pub(crate) fn first_value(ty: Option<&TypeSpec>) -> Option<MataValue> {
    let Some(ty) = ty else {
        return Some(MataValue::default());
    };
    let (rows, cols) = default_for_org(ty.orgtype);
    let is_object = matches!(ty.eltype, Some(ElType::Struct(_) | ElType::Class(_)));
    if is_object && (rows, cols) == (1, 1) {
        return None;
    }
    MataVm::simple_default_value(ty, rows, cols).ok()
}

/// A call from its first argument to its result.
pub(super) struct CallKit {
    plan: Arc<CallPlan>,
    /// Not here while the function runs.
    frame: Option<Box<Frame>>,
    scratch: BcExecScratch,
    /// The arguments so far, in the first registers of `scratch`.
    passed: usize,
    /// Members that are real scalars are passed as numbers: neither the function nor any argument
    /// changes anything, see [`MataVm::callee_only_reads`].
    pub(super) takes_values: bool,
}

impl CallKit {
    fn new(plan: &Arc<CallPlan>) -> Box<Self> {
        let bytecode = &plan.bytecode;
        let frame = Frame {
            active_bytecode: Some(Arc::clone(bytecode)),
            slot_layout: LocalSlotLayout::Bytecode,
            local_slots: vec![None; bytecode.num_locals as usize],
            ..Frame::new(Arc::clone(&plan.function))
        };
        Box::new(Self {
            plan: Arc::clone(plan),
            frame: Some(Box::new(frame)),
            scratch: BcExecScratch::for_calls_of(bytecode),
            passed: 0,
            takes_values: false,
        })
    }

    /// The object of the method is the variable `this`.
    #[inline]
    fn set_object(&mut self, this: VarSlotId) {
        let (Some(frame), Some((scope, class))) = (&mut self.frame, &self.plan.class) else {
            return;
        };
        match &mut frame.this {
            Some(ctx) => ctx.loc = Loc::slot(this),
            None => {
                frame.this = Some(ThisCtx {
                    loc: Loc::slot(this),
                    class: Arc::clone(class),
                    scope: scope.clone(),
                });
            }
        }
    }

    /// The next argument: the slot of a variable, or a value.
    #[inline(always)]
    pub(super) fn pass(&mut self, arg: BcReg) {
        let i = self.passed;
        if let BcReg::Slot(id) = arg
            && let Some(frame) = &mut self.frame
        {
            frame.local_slots[i] = Some(id);
        }
        self.scratch.regs[i] = arg;
        self.passed += 1;
    }

    /// Takes the arguments out, in the form that `call_user` knows.
    fn take_args(&mut self) -> Vec<Arg<'static>> {
        let passed = std::mem::take(&mut self.passed);
        if let Some(frame) = &mut self.frame {
            frame.local_slots.fill(None);
        }
        let regs = self.scratch.regs[..passed].iter_mut();
        regs.map(|reg| match std::mem::replace(reg, BcReg::Uninit) {
            BcReg::Slot(id) => Arg::Slot(id),
            BcReg::Real(x) => Arg::Temp(MataValue::RealMatrix(Matrix::scalar(x))),
            BcReg::Value(v) => Arg::Temp(v),
            BcReg::Uninit => Arg::Temp(MataValue::default()),
        })
        .collect()
    }

    fn this(&self) -> Option<&ThisCtx> {
        self.frame.as_ref()?.this.as_ref()
    }
}

/// The kits of one function.
#[derive(Default)]
// Boxed so that a call moves a pointer, not the kit.
#[allow(clippy::vec_box)]
struct KitPool {
    plan: Option<Arc<CallPlan>>,
    waiting: Vec<Box<CallKit>>,
}

/// Which function `name` is in the code of the file `scope`.
struct Pointed {
    name: Arc<str>,
    scope: Option<Arc<str>>,
    id: u32,
}

/// Whether a function and all that it calls only read, as far as known.
#[derive(Clone, Copy)]
enum OnlyReads {
    Yes,
    No,
    /// It calls functions that have not run yet. Asked so many times.
    Unknown(u32),
}

/// Functions that one answer may depend on.
const MAX_CALLEES_ASKED: usize = 64;

/// All kits that wait, by function (`Clone` starts empty).
#[derive(Default)]
pub(super) struct CallKits {
    by_function: Vec<KitPool>,
    /// Lists for subscripts, for the next function that runs.
    index_pools: Vec<Vec<Vec<usize>>>,
    /// The function that the last function pointer stood for.
    pointed: Option<Pointed>,
    /// By function.
    only_read: Vec<OnlyReads>,
    /// Every call goes to `call_user`, the judge of the tests.
    #[cfg(test)]
    pub(super) off: bool,
    /// Calls that went the short way.
    #[cfg(test)]
    pub(super) short_calls: u64,
}

impl Clone for CallKits {
    fn clone(&self) -> Self {
        Self {
            #[cfg(test)]
            off: self.off,
            ..Self::default()
        }
    }
}

impl std::fmt::Debug for CallKits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("CallKits")
            .field(&self.by_function.len())
            .finish()
    }
}

impl CallKits {
    /// Forgets all functions. A kit that is in use is not put back after that.
    pub(super) fn clear(&mut self) {
        self.by_function.clear();
        self.index_pools.clear();
        self.pointed = None;
        self.only_read.clear();
    }

    /// A kit for a call of the function `target` with so many arguments.
    #[inline]
    pub(super) fn take(
        &mut self,
        target: &Arc<UserFunction>,
        passed: usize,
    ) -> Option<Box<CallKit>> {
        #[cfg(test)]
        if self.off {
            return None;
        }
        if self.is_planned(target.id) {
            return self.take_planned(target.id, passed);
        }
        let bytecode = target.bytecode.as_ref()?;
        self.make(CallPlan::new(target, Arc::clone(bytecode), None), passed)
    }

    fn is_planned(&self, id: u32) -> bool {
        let pool = self.by_function.get(id as usize);
        pool.is_some_and(|pool| pool.plan.is_some())
    }

    #[inline]
    fn take_planned(&mut self, id: u32, passed: usize) -> Option<Box<CallKit>> {
        let pool = self.by_function.get_mut(id as usize)?;
        let plan = pool.plan.as_ref().filter(|plan| plan.takes(passed))?;
        Some(pool.waiting.pop().unwrap_or_else(|| CallKit::new(plan)))
    }

    /// The same for a method, whose compiled form for `class` is `bytecode`.
    #[inline]
    pub(super) fn take_method(
        &mut self,
        (class, target): (&ScopedClassName, &Arc<UserFunction>),
        bytecode: &Arc<BytecodeFunc>,
        this: VarSlotId,
        passed: usize,
    ) -> Option<Box<CallKit>> {
        #[cfg(test)]
        if self.off {
            return None;
        }
        let pool = self.by_function.get_mut(target.id as usize);
        let kit = if let Some(pool) = pool
            && let Some(plan) = &pool.plan
            && Arc::ptr_eq(&plan.bytecode, bytecode)
            && plan
                .class
                .as_ref()
                .is_some_and(|known| same_class(known, class))
        {
            if !plan.takes(passed) {
                return None;
            }
            Some(pool.waiting.pop().unwrap_or_else(|| CallKit::new(plan)))
        } else {
            let plan = CallPlan::new(target, Arc::clone(bytecode), Some(class.clone()));
            self.make(plan, passed)
        };
        let mut kit = kit?;
        kit.set_object(this);
        Some(kit)
    }

    #[cold]
    #[inline(never)]
    fn make(&mut self, plan: CallPlan, passed: usize) -> Option<Box<CallKit>> {
        let id = plan.function.id as usize;
        if self.by_function.len() <= id {
            self.by_function.resize_with(id + 1, KitPool::default);
        }
        let plan = Arc::new(plan);
        let kit = plan.takes(passed).then(|| CallKit::new(&plan));
        self.by_function[id] = KitPool {
            plan: Some(plan),
            waiting: Vec::new(),
        };
        kit
    }

    /// Keeps an empty kit for the next call, unless its function has changed meanwhile.
    #[inline]
    fn put_back(&mut self, mut kit: Box<CallKit>) {
        kit.takes_values = false;
        if let Some(pool) = self.by_function.get_mut(kit.plan.function.id as usize)
            && let Some(plan) = &pool.plan
            && Arc::ptr_eq(plan, &kit.plan)
            && pool.waiting.len() < MAX_KITS
        {
            pool.waiting.push(kit);
        }
    }

    #[cfg(test)]
    fn waiting(&self) -> usize {
        self.by_function.iter().map(|pool| pool.waiting.len()).sum()
    }

    /// The lists for subscripts go from one function that ran to the next one that runs, as with
    /// `bc_scratch_pool`, so that there are no more of them than functions that ran at a time.
    #[inline]
    fn lend_indices(&mut self, scratch: &mut BcExecScratch) {
        if let Some(pool) = self.index_pools.pop() {
            scratch.dim_idx_pool = pool;
        }
    }

    #[inline]
    fn return_indices(&mut self, scratch: &mut BcExecScratch) {
        if !scratch.dim_idx_pool.is_empty() {
            let pool = std::mem::take(&mut scratch.dim_idx_pool);
            if self.index_pools.len() < MAX_INDEX_POOLS {
                self.index_pools.push(pool);
            }
        }
    }
}

/// The compiled form of the method `function` of `class`, if that is the one of the last call.
fn compiled_for<'a>(
    cache: &'a [Option<MethodBcCacheEntry>],
    class: &ScopedClassName,
    function: &UserFunction,
) -> Option<&'a Arc<BytecodeFunc>> {
    let (scope, name, bytecode) = cache.get(function.id as usize)?.as_ref()?;
    let is_same = *name == class.1 && *scope == class.0;
    bytecode.as_ref().filter(|_| is_same)
}

fn same_class(a: &ScopedClassName, b: &ScopedClassName) -> bool {
    let same = |a: &Arc<str>, b: &Arc<str>| Arc::ptr_eq(a, b) || a == b;
    same(&a.1, &b.1)
        && match (&a.0, &b.0) {
            (None, None) => true,
            (Some(a), Some(b)) => same(a, b),
            _ => false,
        }
}

impl MataVm {
    /// Whether the function that the running one calls by the name `callee_idx` only reads: it, and
    /// each function that it calls, changes none of its parameters, and nothing outside of itself.
    ///
    /// Such a function cannot tell the member of a structure from a copy of its value: nothing
    /// changes the member while it runs, and it takes no address.
    #[inline]
    pub(super) fn callee_only_reads(&mut self, fn_id: u32, callee_idx: u16) -> bool {
        let callees = self.resolved_callees.get(fn_id as usize);
        let Some(Some(CachedCallee::User(target))) =
            callees.and_then(|c| c.get(callee_idx as usize))
        else {
            return false;
        };
        match self.call_kits.only_read.get(target.id as usize) {
            Some(OnlyReads::Yes) => true,
            Some(OnlyReads::No) => false,
            Some(OnlyReads::Unknown(_)) | None => {
                let target = Arc::clone(target);
                self.find_only_reads(&target)
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn find_only_reads(&mut self, target: &Arc<UserFunction>) -> bool {
        let id = target.id as usize;
        let known = &mut self.call_kits.only_read;
        if known.len() <= id {
            known.resize(id + 1, OnlyReads::Unknown(0));
        }
        let OnlyReads::Unknown(asked) = &mut known[id] else {
            return matches!(known[id], OnlyReads::Yes);
        };
        *asked = asked.saturating_add(1);
        // A callee in a branch that never runs stays unknown: ask less and less often.
        if !asked.is_power_of_two() {
            return false;
        }
        let found = self.only_reads(target);
        if let Some(found) = found {
            self.call_kits.only_read[id] = if found { OnlyReads::Yes } else { OnlyReads::No };
        }
        found == Some(true)
    }

    /// `None`: one of the functions that it calls is not known yet.
    fn only_reads(&self, target: &Arc<UserFunction>) -> Option<bool> {
        let mut seen = vec![target.id];
        let mut open = vec![target];
        let mut is_known = true;
        while let Some(function) = open.pop() {
            let Some(bytecode) = &function.bytecode else {
                return Some(false);
            };
            let summary = &bytecode.summary;
            if !summary.structurally_pure || summary.direct_mutated_params != 0 {
                return Some(false);
            }
            let callees = self.resolved_callees.get(function.id as usize);
            for op in &bytecode.ops {
                let &BcOp::CallDirectBegin {
                    callee_idx, argc, ..
                } = op
                else {
                    continue;
                };
                match callees.and_then(|c| c.get(callee_idx as usize)?.as_ref()) {
                    None => is_known = false,
                    Some(CachedCallee::User(callee)) => {
                        if !seen.contains(&callee.id) {
                            if seen.len() == MAX_CALLEES_ASKED {
                                return Some(false);
                            }
                            seen.push(callee.id);
                            open.push(callee);
                        }
                    }
                    Some(CachedCallee::Builtin(entry)) => {
                        let mode = entry.meta.arg_mode.mode_for_arity(argc as usize);
                        if !mode.allows_readonly_ref() || !entry.meta.effects.is_pure() {
                            return Some(false);
                        }
                    }
                    Some(_) => return Some(false),
                }
            }
        }
        is_known.then_some(true)
    }

    /// A kit for the function that the running one calls at `pc` by the name `callee_idx`, if that is
    /// known.
    #[inline]
    pub(super) fn direct_kit(
        &mut self,
        fn_id: u32,
        pc: usize,
        callee_idx: u16,
        passed: usize,
    ) -> Option<Box<CallKit>> {
        let callees = self.resolved_callees.get(fn_id as usize)?;
        match callees.get(callee_idx as usize)?.as_ref()? {
            CachedCallee::User(target) => self.call_kits.take(target, passed),
            CachedCallee::Builtin(_) | CachedCallee::NewStruct(_) => None,
            _ => self.own_method_kit(fn_id, pc, callee_idx, passed),
        }
    }

    /// A new structure of the name `callee_idx`, if the running function has made one before.
    #[inline]
    pub(super) fn another_struct(
        &self,
        fn_id: u32,
        callee_idx: u16,
    ) -> Option<MataResult<MataValue>> {
        let callees = self.resolved_callees.get(fn_id as usize)?;
        match callees.get(callee_idx as usize)?.as_ref()? {
            CachedCallee::NewStruct(first) => Some(first.another().map(MataValue::structure)),
            _ => None,
        }
    }

    /// Keeps the new structure `made` for [`Self::another_struct`].
    #[cold]
    pub(super) fn keep_new_struct(
        &mut self,
        fn_id: u32,
        bf: &BytecodeFunc,
        callee_idx: u16,
        made: &MataValue,
    ) {
        let raw_name = bf.callee_names[callee_idx as usize].as_ref();
        let name = raw_name.strip_prefix("::").unwrap_or(raw_name);
        // What a class or a method of this name hides depends on more than the function.
        if let MataValue::Struct(made) = made
            && let [made] = made.as_slice()
            && !made.has_objects()
            && !bf.is_class_method
            && self.lookup_class_in(name, None).is_none()
            && !self.scoped_classes.values().any(|m| m.contains_key(name))
        {
            let target = CachedCallee::NewStruct(made.clone());
            let names = bf.callee_names.len();
            self.cache_callee(fn_id as usize, names, callee_idx as usize, target);
        }
    }

    /// A kit for the function that `pointer` points to.
    #[inline]
    pub(super) fn pointer_kit(&mut self, pointer: &BcReg, passed: usize) -> Option<Box<CallKit>> {
        let pointer = match pointer {
            BcReg::Value(pointer) => pointer,
            BcReg::Slot(id) if self.attached_member_loc(*id).is_none() => {
                self.slots.get(*id).ok()?
            }
            _ => return None,
        };
        let MataValue::Pointer(pointer) = pointer else {
            return None;
        };
        let [MataPointer::Function(name)] = pointer.as_slice() else {
            return None;
        };
        let scope = match self.frames.last() {
            Some(frame) => &frame.function.scope_arc,
            None => &self.scope_arc,
        };
        if let Some(last) = &self.call_kits.pointed
            && Arc::ptr_eq(&last.name, name)
            && last.scope == *scope
        {
            let id = last.id;
            return self.call_kits.take_planned(id, passed);
        }
        let target = self.lookup_function(name)?;
        let found = Pointed {
            name: Arc::clone(name),
            scope: scope.clone(),
            id: target.id,
        };
        let kit = self.call_kits.take(&target, passed);
        if self.call_kits.is_planned(target.id) {
            self.call_kits.pointed = Some(found);
        }
        kit
    }

    /// A kit for the method call at `pc`, on the object in the variable `this`, if it goes where the
    /// last one there went.
    #[inline]
    pub(super) fn site_kit(
        &mut self,
        fn_id: u32,
        pc: usize,
        this: VarSlotId,
        passed: usize,
    ) -> Option<Box<CallKit>> {
        // A slot behind a pointer can be one that `gc_detached_ptr_slots` frees if the arguments
        // change the pointer: only `call_user` shows it the object.
        if !self.detached_ptr_slots.is_empty() || self.attached_member_loc(this).is_some() {
            return None;
        }
        let MataValue::Struct(object) = self.slots.get(this).ok()? else {
            return None;
        };
        let [object] = object.as_slice() else {
            return None;
        };
        let at = self.known_method_site(fn_id, pc, object.layout())?;
        let Self {
            method_sites,
            bc_method_cache,
            call_kits,
            ..
        } = self;
        let (class, function) = &method_sites[fn_id as usize][at].target;
        let bytecode = compiled_for(bc_method_cache, class, function)?;
        call_kits.take_method((class, function), bytecode, this, passed)
    }

    /// A kit for the method `callee_idx` of the running method's own object, called by its name alone.
    fn own_method_kit(
        &mut self,
        fn_id: u32,
        pc: usize,
        callee_idx: u16,
        passed: usize,
    ) -> Option<Box<CallKit>> {
        let ctx = self.this_ctx().filter(|ctx| ctx.loc.path.is_empty())?;
        let this = ctx.loc.slot;
        let callee = self.resolved_callees[fn_id as usize][callee_idx as usize].as_ref()?;
        let CachedCallee::ThisNonVirtualMethod {
            ctx_scope,
            ctx_class,
            target: (class, target),
            decl_scoped,
        } = callee
        else {
            return self.site_kit(fn_id, pc, this, passed);
        };
        let is_same = ctx.scope == *ctx_scope
            && ctx.class == *ctx_class
            && (*decl_scoped || self.active_ado_scope().is_none())
            && self.detached_ptr_slots.is_empty()
            && self.attached_member_loc(this).is_none()
            && matches!(self.slots.get(this), Ok(value) if bc_is_scalar_class(self, value));
        if !is_same {
            return None;
        }
        let bytecode = compiled_for(&self.bc_method_cache, class, target)?;
        self.call_kits
            .take_method((class, target), bytecode, this, passed)
    }

    /// Puts the arguments of `kit` where `call_user` and a pending call expect them. Returns the
    /// function and, for a method, its class.
    #[cold]
    #[inline(never)]
    pub(super) fn unpack_kit(
        &mut self,
        mut kit: Box<CallKit>,
    ) -> MataResult<(Arc<UserFunction>, Option<ScopedClassName>)> {
        let args = kit.take_args();
        let this = kit.this().map(|this| this.loc.clone());
        let target = (Arc::clone(&kit.plan.function), kit.plan.class.clone());
        self.call_kits.put_back(kit);
        self.push_pending_arg_frame();
        if let Some(this) = this
            && let Err(e) = self.set_pending_receiver_loc(this)
        {
            self.discard_pending_arg_frame();
            return Err(e);
        }
        for arg in args {
            self.push_pending_arg(arg);
        }
        Ok(target)
    }

    /// Whether `call_user` would run the function with these arguments, and do nothing for that which
    /// [`Self::call_kit`] does not do. Changes nothing.
    fn is_plain_call(&self, kit: &CallKit) -> bool {
        let plan = &*kit.plan;
        let function = &*plan.function;
        let id = function.id as usize;
        // The first calls are reported to the host.
        let is_known = function.source_sha256.is_none()
            || self
                .traced_user_fn_counts
                .get(id)
                .is_some_and(|&count| count >= MAX_USER_FN_TRACE_HITS);
        // Another class can have taken the place of this one while the arguments were computed.
        let is_current = plan.class.is_none()
            || matches!(
                self.bc_method_cache.get(id),
                Some(Some((_, _, Some(now)))) if Arc::ptr_eq(now, &plan.bytecode)
            );
        is_known
            && is_current
            && plan.takes(kit.passed)
            && self.base_call_depth + self.frames.len() < MAX_CALL_DEPTH
            // `check_worker_args` has something to find
            && !(self.in_parallel_worker && self.active_member_args > 0)
            && (!function.has_param_type_checks || self.has_declared_types(kit))
    }

    #[inline(always)]
    fn has_declared_types(&self, kit: &CallKit) -> bool {
        for (i, arg) in kit.scratch.regs[..kit.passed].iter().enumerate() {
            let takes_real = kit.plan.takes_real[i];
            let is_right = match arg {
                BcReg::Real(_) => takes_real,
                BcReg::Slot(id) if takes_real && self.bc_slot_as_real(*id).is_some() => true,
                _ => self.has_declared_type(&kit.plan, i, arg),
            };
            if !is_right {
                return false;
            }
        }
        true
    }

    #[inline(never)]
    fn has_declared_type(&self, plan: &CallPlan, i: usize, arg: &BcReg) -> bool {
        let value = match arg {
            BcReg::Value(value) => value,
            BcReg::Slot(id) if self.attached_member_loc(*id).is_none() => {
                let Ok(value) = self.slots.get(*id) else {
                    return false;
                };
                value
            }
            _ => return false,
        };
        let param = &plan.function.def.params[i];
        let ty = param.ty.as_ref();
        ty.is_none_or(|ty| check_declared(ty, value, &param.name.name).is_ok())
    }

    /// Goes on with the call of `kit` at the instruction `pc`, as long as the instructions pass
    /// variables and numbers, and then calls the function. Returns where the next instruction is.
    // Not inlined, so that the stack frame of `exec_bc_loop` stays small.
    #[inline(never)]
    pub(super) fn go_on_with_kit(
        &mut self,
        host: &mut dyn MataHost,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        next_birth: &mut u32,
        mut kit: Box<CallKit>,
        mut pc: usize,
    ) -> MataResult<usize> {
        loop {
            match bf.ops[pc] {
                BcOp::CallPushLocal { local } => {
                    let id = match sc.regs[local as usize] {
                        BcReg::Slot(id) => id,
                        _ => self.bc_promote_local(sc, next_birth, bf, local, true)?,
                    };
                    kit.pass(BcReg::Slot(id));
                }
                BcOp::LoadReal { dst, k } => {
                    sc.regs[dst as usize] = BcReg::Real(bf.const_reals[k as usize]);
                }
                BcOp::CallPushTemp { src, .. } => {
                    let BcReg::Real(x) = sc.regs[src as usize] else {
                        sc.wait_with(kit);
                        return Ok(pc);
                    };
                    kit.pass(BcReg::Real(x));
                }
                BcOp::EolPushLocal { local, .. } if kit.takes_values => {
                    let Some(x) = self.number_in_member(bf, sc, local, pc) else {
                        sc.wait_with(kit);
                        return Ok(pc);
                    };
                    kit.pass(BcReg::Real(x));
                    pc += 2;
                }
                BcOp::CallExec { dst, .. } => {
                    let value = self.call_kit(host, kit)?;
                    if let Some(dst) = dst {
                        sc.regs[dst as usize] = BcReg::from_value(value);
                    }
                    return Ok(pc + 1);
                }
                _ => {
                    sc.wait_with(kit);
                    return Ok(pc);
                }
            }
            pc += 1;
        }
    }

    /// The number that the argument at `pc` is, if it is `s.k` for the variable `s` in `local`, which
    /// has been found there before.
    #[inline]
    fn number_in_member(
        &self,
        bf: &BytecodeFunc,
        sc: &BcExecScratch,
        local: u16,
        pc: usize,
    ) -> Option<MataReal> {
        let &[
            BcOp::EolStepField {
                ic_idx,
                arrow: false,
                ..
            },
            BcOp::CallPushEol,
        ] = bf.ops.get(pc + 1..pc + 3)?
        else {
            return None;
        };
        let BcReg::Slot(id) = sc.regs[local as usize] else {
            return None;
        };
        if self.attached_member_loc(id).is_some() {
            return None;
        }
        let MataValue::Struct(object) = self.slots.get(id).ok()? else {
            return None;
        };
        let [object] = object.as_slice() else {
            return None;
        };
        let at = self.bc_try_cached_field_pos(self.frames.last()?.function.id, ic_idx, object)?;
        match object.field_values().get(at)? {
            MataValue::RealMatrix(m) => m.as_scalar_copy(),
            _ => None,
        }
    }

    /// Calls the function of `kit` with the arguments in it.
    #[inline]
    fn call_kit(
        &mut self,
        host: &mut dyn MataHost,
        mut kit: Box<CallKit>,
    ) -> MataResult<MataValue> {
        if !self.is_plain_call(&kit) {
            let (args, this) = (kit.take_args(), kit.this().cloned());
            let function = Arc::clone(&kit.plan.function);
            self.call_kits.put_back(kit);
            return self.call_user(host, &function, args, this);
        }
        if host.is_interrupted() {
            return Err(MataError::Interrupted);
        }
        #[cfg(test)]
        {
            self.call_kits.short_calls += 1;
        }
        let CallKit {
            plan,
            frame,
            scratch,
            passed,
            takes_values: _,
        } = &mut *kit;
        let mut running = frame.take().expect("the frame of a kit that waits");
        running.nargs = std::mem::take(passed);
        for i in running.nargs..plan.unpassed.len() {
            if let Some(value) = &plan.unpassed[i] {
                scratch.regs[i] = BcReg::from_value(value.clone());
            }
        }
        self.frames.push(running);
        if self.collect_counters {
            self.exec_counters.bytecode_calls += 1;
        }
        self.call_kits.lend_indices(scratch);
        let bytecode = &*plan.bytecode;
        let id = plan.function.id;
        #[cfg(not(target_arch = "wasm32"))]
        let result = stacker::maybe_grow(super::STACK_RED_ZONE, super::STACK_GROWTH, || {
            self.bc_run(host, id, bytecode, scratch)
        });
        #[cfg(target_arch = "wasm32")]
        let result = self.bc_run(host, id, bytecode, scratch);
        self.call_kits.return_indices(scratch);
        let mut done = self.frames.pop().expect("frame pushed above");
        let kept = if done.owned.is_empty() && done.member_args.is_empty() {
            Ok(())
        } else {
            self.release_frame(host, &mut done)
        };
        done.local_slots.fill(None);
        // `call_user` empties these tables. Here they stay empty: all variables of a compiled
        // function have a place in `local_slots`.
        debug_assert!(done.locals.is_empty() && done.nominal_types.is_empty());
        debug_assert!(done.owned.is_empty() && done.member_args.is_empty());
        *frame = Some(done);
        let result = result.and_then(|value| {
            kept?;
            plan.result.apply(value, &plan.function.def.name.name)
        });
        self.call_kits.put_back(kit);
        result
    }
}

#[cfg(test)]
#[path = "vm_calls_tests.rs"]
mod tests;
