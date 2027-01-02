//! Backend-agnostic flat register bytecode IR (`BytecodeFunc`) and compiler from Mata AST.
//!
//! Compiles eligible non-class Mata functions directly from [`FunctionDef`] into a flat
//! `Vec<BcOp>` over `u16`-indexed registers, constants, callees, fields, and struct inline caches,
//! plus structured loop metadata ([`BcLoopMeta`]) for downstream fusion (`T05`) and JIT (`T08`).
//!
//! # Soundness invariants
//! - Every free function without `class T` locals, duplicate parameters, static literal type
//!   errors, or more than `u16::MAX` locals compiles to flat register bytecode (if a pathological
//!   function with more than 65,535 registers or constants overflows checked `u16` tables,
//!   compilation cleanly returns `None` and execution falls back to AST).
//! - All binary operators (including `&`/`&&` and `|`/`||`) evaluate both operands eagerly left
//!   to right; only ternary `c ? a : b` short-circuits.
//! - Left-to-right operand timing snapshots any local `lhs` into a temporary register whenever
//!   `rhs` is not a pure leaf (literal or local), preserving `x + bump(x)` and `x + (x = 5)`.
//! - Lexical `goto`/label scoping matches `vm.rs` (innermost enclosing block first;
//!   unresolved targets emit `BcOp::UnresolvedGoto` so unreachable gotos never fail compile time).
//! - Backward fixed-point CFG liveness annotates `consume_*` flags and `KillReg` strictly on
//!   expression temporaries (`r >= num_locals`) and, when `!has_goto`, on dead named locals
//!   (`r < num_locals`); runtime `BcReg::Slot(_)` values are NEVER consumed or killed.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::ast::{
    AssignOp, BinaryOp, Block, Expr, ExprKind, FunctionDef, IncDecOp, Lvalue, LvalueKind, Stmt,
    StmtKind, Subscript, TypeSpec, UnaryOp,
};
use crate::value::{MataReal, MataString, MataValue};
use crate::vm::{
    DeclaredNominal, NominalKind, check_static_types_deep, declared_nominal, first_value, is_stored,
};

/// Structured loop kind emitted into [`BcLoopMeta`] for Track 2 / Follow-up A lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BcLoopKind {
    For,
    While,
    DoWhile,
}

/// Natural loop boundaries in PC coordinates inside [`BytecodeFunc::ops`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BcLoopMeta {
    pub(crate) kind: BcLoopKind,
    /// PC of [`BcOp::TryParallelFor`] right before `header_pc` for `For` loops (`== header_pc`
    /// for `While` / `DoWhile`).
    pub(crate) entry_pc: u32,
    pub(crate) header_pc: u32,
    pub(crate) body_pc: u32,
    pub(crate) latch_pc: u32,
    pub(crate) exit_pc: u32,
}

/// Declaration group executed by [`BcOp::DeclLocals`].
#[derive(Debug, Clone)]
pub(crate) struct BcDeclGroup {
    pub(crate) external: bool,
    /// True for an `external` declaration inside a class method that is shadowed by a visible
    /// class member variable (global is still created/checked, local slot is not bound).
    pub(crate) shadowed_by_field: bool,
    pub(crate) ty: Option<TypeSpec>,
    /// What the variables begin with. `None`: an object is made for each.
    pub(crate) first: Option<MataValue>,
    pub(crate) locals: Vec<(u16, Arc<str>)>,
}

/// One step along a static nominal receiver chain (`a.b`, `a->b`, `*p`, `&x`).
#[derive(Debug, Clone)]
pub(crate) enum BcNominalStep {
    Member { field: Arc<str>, arrow: bool },
    Deref,
    AddrOf,
}

/// Compile-time metadata for a [`BcOp::CallMethodBegin`] site needing `super`, `arrow`, or
/// static nominal class dispatch (stored out-of-line in [`BytecodeFunc::method_call_sites`] so
/// [`BcOp`] stays compact and untouched).
#[derive(Debug, Clone)]
pub(crate) enum BcMethodCallInfo {
    /// `super.m(args)` inside a class method (`via_super = true`).
    Super,
    /// `ident.m(args)` or `ident->m(args)` where `static_nominal_of_ident(ident)` applies.
    StaticIdent { ident: Arc<str>, arrow: bool },
    /// Chained receiver (`this.sub.m()`, `a[i].b.m()`, `p->sub.m()`) resolved via
    /// `static_nominal_of_ident` + `member_nominal_in` / deref / addr-of steps.
    StaticChain {
        root: Arc<str>,
        steps: Box<[BcNominalStep]>,
        arrow: bool,
    },
    /// `p->m(args)` without a static nominal identifier (`via_arrow = true`).
    Arrow,
}

/// Compile-time class-member classification passed when compiling a class method body against a
/// concrete `(scope, class)` field table.
pub(crate) struct ClassMethodCompileCtx {
    /// Visible instance fields of the declaring class: `name -> shadow_qualified` (`Owner::name`).
    pub(crate) instance_fields: HashMap<String, Option<Arc<str>>>,
    /// Visible static-only member variables (not also visible instance fields).
    pub(crate) static_fields: HashSet<String>,
    /// Declared or defined method names along `ctx.class`'s inheritance chain (used to distinguish
    /// nominal-returning bare method calls from constructors/free functions).
    pub(crate) method_names: HashSet<String>,
}

/// Flat register-bytecode instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BcOp {
    // -- Constants & register movement --------------------------------------------------------
    LoadReal {
        dst: u16,
        k: u16,
    },
    LoadImag {
        dst: u16,
        k: u16,
    },
    LoadString {
        dst: u16,
        k: u16,
    },
    LoadNull {
        dst: u16,
    },
    LoadVoid {
        dst: u16,
    },
    /// Prints the value of an expression statement, unless it is void.
    Display {
        src: u16,
    },
    LoadFuncAddr {
        dst: u16,
        name_idx: u16,
    },
    /// Read named local `local` into temporary `dst` (`Uninit` -> implicit `0x0` real).
    LoadLocal {
        dst: u16,
        local: u16,
    },
    /// Write `src` into named local `local` (`Void -> 0x0`, preserves `BcReg::Slot`, promotes
    /// scalar class instances, tracks `birth_seq`).
    StoreLocal {
        local: u16,
        src: u16,
        consume_src: bool,
        /// Optional register receiving the stored value (when assignment is used as an expr).
        expr_dst: Option<u16>,
        /// See [`is_stored`].
        is_stored: Option<bool>,
    },
    /// `b = a` with two variables that are declared as classes: what becomes of the value of `a`,
    /// in the temporary `value`, before [`Self::StoreLocal`] writes it to `target`.
    CopyClass {
        value: u16,
        from: u16,
        target: u16,
    },

    // -- Declarations -------------------------------------------------------------------------
    DeclLocals {
        decl_idx: u16,
    },

    // -- Arithmetic, unary, binary, inc/dec ---------------------------------------------------
    Unary {
        dst: u16,
        op: UnaryOp,
        src: u16,
        consume_src: bool,
    },
    /// Fast path for `local'` without cloning the local into a temp first.
    TransposeLocal {
        dst: u16,
        local: u16,
    },
    /// `&local`: promotes `local` to a pinned `BcReg::Slot` (creating `0x0` if `Uninit`).
    AddrOfLocal {
        dst: u16,
        local: u16,
    },
    /// `&expr` where `expr` was evaluated onto `eol_stack` via `ExprOrLoc` ops.
    AddrOfExprOrLoc {
        dst: u16,
    },
    /// `&rvalue` where `rvalue` is in register `src`: allocates a pinned slot for its value.
    AddrOfTemp {
        dst: u16,
        src: u16,
        consume_src: bool,
    },
    Binary {
        dst: u16,
        op: BinaryOp,
        lhs: u16,
        rhs: u16,
        consume_lhs: bool,
        consume_rhs: bool,
    },
    /// Compound local assignment `local <op>= rhs` where `cur` was already read before `rhs`
    /// into `cur_reg` (preserving `x += bump(x)` exact left-to-right semantics).
    AssignLocalCompound {
        local: u16,
        op: BinaryOp,
        cur: u16,
        rhs: u16,
        consume_cur: bool,
        consume_rhs: bool,
        expr_dst: Option<u16>,
    },
    IncDecLocal {
        dst: Option<u16>,
        local: u16,
        op: IncDecOp,
    },

    // -- Dimension selection (`dim_stack`) & local indexing/submatrix -------------------------
    /// Verify top of `shape_stack` is a vector (`r == 1 || c == 1`) BEFORE evaluating a
    /// `Subscript::Single(i)` expression (preserving `M[bump()]` error-before-side-effect order!).
    RequireVectorShape,
    /// Push `DimSel::All` onto `dim_stack`.
    DimSelAll,
    /// Evaluate dim selection from `reg` against axis length on `shape_stack` (top) and push
    /// onto `dim_stack`. `axis`: 0 = row, 1 = col, 2 = single (expands to `(rows, cols)`).
    DimSelReg {
        reg: u16,
        consume_reg: bool,
        axis: u8,
    },
    /// Zero-alloc range `lhs..rhs` or `lhs::rhs` directly into `dim_stack`.
    DimSelRange {
        lhs: u16,
        rhs: u16,
        consume_lhs: bool,
        consume_rhs: bool,
        col_range: bool,
        axis: u8,
    },
    /// Inspect `local`'s shape (must be initialized -> `r(3499)` if `Uninit`) and push onto
    /// `shape_stack` before evaluating subscripts.
    PushLocalShape {
        local: u16,
    },
    /// Inspect `local`'s shape for `AssignIndexLocal` (`touch_local` first ONLY if `compound`).
    PushLocalShapeForAssign {
        local: u16,
        compound: bool,
    },
    /// Pop `(cols, rows)` from `dim_stack` + top `shape_stack`, read `local[rows, cols]` into `dst`.
    IndexLocalRead {
        dst: u16,
        local: u16,
    },
    /// Peek (do NOT pop) `(rows, cols)` on `dim_stack` and read `local[rows, cols]` into `dst`
    /// (for compound `A[sub] += rhs` so `cur` is read BEFORE `rhs` executes!).
    IndexLocalPeekRead {
        dst: u16,
        local: u16,
    },
    /// Pop `(cols, rows)` from `dim_stack` + top `shape_stack`, write `rhs` into `local[rows, cols]`.
    AssignIndexLocal {
        local: u16,
        rhs: u16,
        consume_rhs: bool,
    },
    /// Read `local[|range|]` into `dst`.
    SubmatrixLocalRead {
        dst: u16,
        local: u16,
        range: u16,
        consume_range: bool,
    },

    // -- Zero-alloc struct field access (with `Arc<StructLayout>` inline cache) ---------------
    GetFieldLocal {
        dst: u16,
        local: u16,
        field_idx: u16,
        ic_idx: u16,
    },
    /// Zero-alloc plain struct field write (`s.x = rhs`) using `Arc<StructLayout>` inline cache;
    /// falls back transparently for classes, attached `MemberArg`s, and slots with live pointers.
    SetFieldLocal {
        local: u16,
        field_idx: u16,
        ic_idx: u16,
        src: u16,
        consume_src: bool,
        expr_dst: Option<u16>,
        /// See [`is_stored`].
        is_stored: Option<bool>,
    },
    /// Borrowing `s.M[rows, cols]` directly from `s`'s field slice without cloning `s.M`.
    PushFieldLocalShape {
        local: u16,
        field_idx: u16,
        ic_idx: u16,
    },
    GetFieldElemLocal {
        dst: u16,
        local: u16,
        field_idx: u16,
        ic_idx: u16,
    },

    // -- General `ExprOrLoc` (`eol_stack`) & `Place` (`place_stack`) --------------------------
    /// Push `ExprOrLoc::Loc(Loc::slot(promote(local)))` (for `Member`/`Index`/`Method` bases).
    EolPushLocal {
        local: u16,
        create_if_uninit: bool,
    },
    /// Push `ExprOrLoc::Val(regs[src])`.
    EolPushReg {
        src: u16,
        consume_src: bool,
    },
    /// Pop `eol_stack` top `p`, push `ExprOrLoc::Loc(pointer_loc(p))`.
    EolPushDeref {
        ptr_reg: u16,
        consume_ptr: bool,
    },
    /// Resolve `top.field` (or `top->field`) in place on `eol_stack`.
    EolStepField {
        field_idx: u16,
        ic_idx: u16,
        arrow: bool,
    },
    /// Push top of `eol_stack`'s shape onto `shape_stack` before evaluating subscripts.
    EolPushShape,
    /// Pop top of `eol_stack` + `(cols, rows)` + `shape_stack`, push indexed `ExprOrLoc` (keeping
    /// `Loc(child(Elem(idx)))` for struct matrices so `arr[i].x` and `arr[i].m()` preserve Loc!).
    EolStepIndex,
    /// Pop top of `eol_stack` + `range`, read submatrix into `dst`.
    EolReadSubmatrix {
        dst: u16,
        range: u16,
        consume_range: bool,
    },
    /// Pop top of `eol_stack` + `(cols, rows)` + `shape_stack`, read indexed value into `dst`.
    EolReadIndex {
        dst: u16,
    },
    /// Pop top of `eol_stack`, materialize view if needed, store into `dst`.
    EolToReg {
        dst: u16,
    },

    /// Push `Place` rooted at `local` (promoting to slot; `create_if_uninit` true on plain `=`).
    PlacePushLocal {
        local: u16,
        create_if_uninit: bool,
    },
    /// Push `Place` rooted at `*ptr_reg`.
    PlacePushDeref {
        ptr_reg: u16,
        consume_ptr: bool,
    },
    /// Push `Place` rooted at `ptr_reg->field`.
    PlacePushArrow {
        ptr_reg: u16,
        consume_ptr: bool,
        field_idx: u16,
        ic_idx: u16,
    },
    /// Error emitted for a non-assignable `LvalueKind::Expr` after evaluating the expression.
    NotAssignable,
    /// Step top of `place_stack` into `.field`.
    PlaceStepField {
        field_idx: u16,
        ic_idx: u16,
    },
    /// Push top of `place_stack`'s live shape onto `shape_stack` before evaluating subscripts.
    PlacePushShape,
    /// Step top of `place_stack` into `[rows, cols]` (popping `(cols, rows)` + `shape_stack`).
    PlaceStepIndex,
    /// Step top of `place_stack` into `[|range|]`.
    PlaceStepSubmatrix {
        range: u16,
        consume_range: bool,
    },
    /// Read current value of top of `place_stack` into `dst` (keeps `Place` on stack for RMW!).
    PlaceReadTop {
        dst: u16,
    },
    /// Write `src` into top of `place_stack`, optionally storing written value in `expr_dst`;
    /// pops `place_stack` unless `keep_place` is `true` (for nested `(arr[i++] = b).x++`!).
    PlaceWritePop {
        src: u16,
        consume_src: bool,
        expr_dst: Option<u16>,
        keep_place: bool,
        /// See [`is_stored`].
        is_stored: Option<bool>,
    },
    /// Pop top of `place_stack`, apply `IncDecOp`, optionally store result in `dst`.
    PlaceIncDecPop {
        dst: Option<u16>,
        op: IncDecOp,
    },

    // -- Two-stage calls (`call_stack`) -------------------------------------------------------
    /// Begin direct call `callee(args...)`: chooses `FastReadOnly` vs `Pending` frame.
    CallDirectBegin {
        callee_idx: u16,
        argc: u16,
        has_member_arg: bool,
        /// Whether all arguments only read: none can change what another one stands for.
        args_only_read: bool,
    },
    /// Begin method call `recv.field(args...)`: pops `eol_stack` receiver into `Pending` frame.
    CallMethodBegin {
        field_idx: u16,
        argc: u16,
    },
    /// Begin indirect call `(*fp)(args...)`: inspects `fp_reg`, pushes `Pending` frame.
    CallIndirectBegin {
        fp_reg: u16,
        consume_fp: bool,
        argc: u16,
    },
    /// Push a syntactic `Local(local)` argument (`TouchLocal` in `FastReadOnly`, promote in `Pending`).
    CallPushLocal {
        local: u16,
    },
    /// Push an `ExprOrLoc` argument popped from `eol_stack` (`Member` arg, always in `Pending`).
    CallPushEol,
    /// Push a temporary expression register argument (`fleeting = true`).
    CallPushTemp {
        src: u16,
        consume_src: bool,
    },
    /// Execute the active call on top of `call_stack` and store return value in `dst`.
    /// `local_uses_start..local_uses_start+local_uses_len` indexes into
    /// `BytecodeFunc::call_local_uses` so CFG liveness keeps every `CallPushLocal` live until
    /// `CallExec` (preventing e.g. `cross(X, X + Y)` from consuming `X` before `CallExec`!).
    CallExec {
        dst: Option<u16>,
        local_uses_start: u32,
        local_uses_len: u16,
    },

    // -- Control flow -------------------------------------------------------------------------
    /// Attempt deterministic multi-core auto-parallel execution of the `for` loop starting at
    /// `pc + 1` (`plan_idx == u16::MAX` means the loop is not parallelizable and falls straight
    /// through to `header_pc` with zero per-iteration overhead).
    TryParallelFor {
        plan_idx: u16,
    },
    Jump {
        target: u32,
    },
    /// Backward jump (loops and backward `goto`): polls `host.is_interrupted()` before jumping!
    JumpBack {
        target: u32,
    },
    JumpIfFalse {
        cond: u16,
        consume_cond: bool,
        target: u32,
    },
    Return {
        src: Option<u16>,
        consume_src: bool,
    },
    /// Runtime error when a reachable `goto` targeted a label missing in all enclosing blocks.
    UnresolvedGoto {
        name_idx: u16,
    },
    BreakOutsideLoop,
    ContinueOutsideLoop,

    // -- T05: Lane-masked fusion & expression-level lazy transpose ----------------------------
    /// Transition an `Uninit` local to `0x0` `RealMatrix` (matching `CallPushLocal` semantics
    /// for bare-ident arguments to fused builtins like `J(r, c, v)` and `select(X, ...)`).
    TouchLocal {
        local: u16,
    },
    /// Jump to `target` (the unfused fallback sequence) if `kernel_mode == Ref` OR `callee_idx`
    /// does not resolve to a builtin (e.g., shadowed by a user function or constructor).
    JumpIfNotOptBuiltin {
        callee_idx: u16,
        target: u32,
    },
    /// Validate that `(lhs, rhs)` are type/shape/alloc-valid for `op` BEFORE evaluating a later
    /// side-effecting operand `c` in `(a op1 b) op2 c` (preserving error-before-RNG order).
    ValidateElemConform {
        lhs: u16,
        rhs: u16,
        op: BinaryOp,
    },
    /// Validate that `reg` is transposable BEFORE evaluating a later operand in `A' * B` / `A' :<op> B`.
    ValidateTransposable {
        reg: u16,
    },
    /// Validate `J(r, c, v)` BEFORE evaluating `M` in `J(r, c, v) :<cmp> M` / `mean(J(...) :<cmp> M)`.
    /// Sets `fallback_dst` to `BcReg::Uninit` when zero-alloc fusion is eligible (recording `J`'s
    /// trace here), or materializes `J(r, c, v)` eagerly into `fallback_dst` before `M` evaluates.
    ValidateJTile {
        r: u16,
        c: u16,
        v: u16,
        fallback_dst: u16,
    },
    /// Lazy-transpose matrix product: `A' * B`, `A * B'`, `A' * B'`.
    FusedTransposeMul {
        dst: u16,
        lhs: u16,
        rhs: u16,
        transpose_lhs: bool,
        transpose_rhs: bool,
        consume_lhs: bool,
        consume_rhs: bool,
    },
    /// Lazy-transpose 1-arg reduction: `rowsum(A')`, `colsum(A')`, `mean(A')`.
    FusedTransposeReduce {
        dst: u16,
        src: u16,
        consume_src: bool,
        kind: BcTransposeReduceKind,
    },
    /// Lazy-transpose elementwise arithmetic/comparison: `A' :<op> B` or `B :<op> A'`.
    FusedTransposeElem {
        dst: u16,
        lhs: u16,
        rhs: u16,
        op: BinaryOp,
        transpose_lhs: bool,
        consume_lhs: bool,
        consume_rhs: bool,
    },
    /// Fused 1-arg `colsum(X :* Y)` without allocating the intermediate product matrix.
    FusedColSumProd {
        dst: u16,
        lhs: u16,
        rhs: u16,
        consume_lhs: bool,
        consume_rhs: bool,
    },
    /// Fused `J(r, c, v) :<cmp> M`, `M :<cmp> J(r, c, v)`, `mean(J(...) :<cmp> M)`, `mean(M :<cmp> J(...))`.
    FusedTileCompare {
        dst: u16,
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
    },
    /// Fused 2-arg `select(X, cmp_lhs :<cmp> cmp_rhs)` without materializing boolean mask.
    FusedSelectCompare {
        dst: u16,
        x: u16,
        cmp_lhs: u16,
        cmp_rhs: u16,
        cmp_op: BinaryOp,
        consume_x: bool,
        consume_lhs: bool,
        consume_rhs: bool,
    },
    /// Lane-masked 2-op elementwise fusion `(a op1 b) op2 c` / `c op2 (a op1 b)`.
    FusedElemTernary {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
        op1: BinaryOp,
        op2: BinaryOp,
        stage1_on_left: bool,
        consume_a: bool,
        consume_b: bool,
        consume_c: bool,
    },
}

/// 1-arg reduction kind for [`BcOp::FusedTransposeReduce`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BcTransposeReduceKind {
    RowSum,
    ColSum,
    Mean,
}

/// Compiled flat register bytecode for one Mata user function or class method.
#[derive(Debug, Clone)]
pub(crate) struct BytecodeFunc {
    pub(crate) num_params: u16,
    pub(crate) num_locals: u16,
    pub(crate) num_regs: u16,
    pub(crate) local_names: Vec<Arc<str>>,
    pub(crate) const_reals: Vec<MataReal>,
    pub(crate) const_imags: Vec<f64>,
    pub(crate) const_strings: Vec<MataString>,
    pub(crate) callee_names: Vec<Arc<str>>,
    pub(crate) field_names: Vec<Arc<str>>,
    /// Parallel to `field_names`: `Some(shadow_qualified)` marks a bare `this` instance-field
    /// reference inside a class method (already visibility-checked for `ctx.class`; looks up
    /// `shadow_qualified` before `field_name` in `s.layout()`, matching `name_loc`); `None` marks
    /// an explicit `.field` / `->field` access (`member_loc`).
    pub(crate) bare_this_field_shadows: Vec<Option<Option<Arc<str>>>>,
    pub(crate) unresolved_labels: Vec<Arc<str>>,
    pub(crate) decl_groups: Vec<BcDeclGroup>,
    /// Flat slices of local register indices passed via `CallPushLocal` for each `CallExec`,
    /// read by the liveness pass so register-held locals stay live across all later arguments.
    pub(crate) call_local_uses: Vec<u16>,
    pub(crate) field_ic_count: u16,
    pub(crate) has_goto: bool,
    pub(crate) is_class_method: bool,
    /// Dedicated synthetic local register holding `BcReg::Slot(ctx.loc.slot)` for class methods.
    pub(crate) this_local: Option<u16>,
    /// Static member variables referenced by bare name inside a class method: `(local_reg, name)`.
    pub(crate) static_field_locals: Vec<(u16, Arc<str>)>,
    /// Declared nominal types of parameters and locals (`class T` / `struct S` / pointers).
    pub(crate) declared_nominals: Vec<(Arc<str>, DeclaredNominal)>,
    /// Sorted `(pc, BcMethodCallInfo)` side table for `CallMethodBegin` sites requiring `super`,
    /// `arrow`, or static nominal dispatch.
    pub(crate) method_call_sites: Vec<(u32, BcMethodCallInfo)>,
    /// One bit per op: a `,` or `\` whose only reader is another join or a range subscript, so that
    /// a small result can stay beside the registers.
    pub(crate) kept_literals: Vec<u64>,
    pub(crate) loops: Vec<BcLoopMeta>,
    /// Compile-time function purity & call summary for transitive auto-parallel checks.
    pub(crate) summary: crate::parallel::BcFuncSummary,
    /// Statically verified candidate auto-parallel `for` loops, indexed by
    /// [`BcOp::TryParallelFor::plan_idx`].
    pub(crate) parallel_loops: Vec<crate::parallel::ParallelLoopPlan>,
    pub(crate) shortcuts: crate::shortcuts::Shortcuts,
    pub(crate) number_loops: crate::number_loops::NumberLoops,
    pub(crate) ops: Vec<BcOp>,
}

impl BytecodeFunc {
    /// If the register `dst`, which the instruction at `pc` sets, goes straight to a call as an argument:
    /// the instruction after the one that pushes it. For `f(c ? s[1] : s[2])` that is behind a jump.
    #[inline]
    pub(crate) fn pushed(&self, pc: usize, dst: u16) -> Option<usize> {
        let mut next = pc + 1;
        while let Some(&BcOp::Jump { target }) = self.ops.get(next)
            && target as usize > next
        {
            next = target as usize;
        }
        let push = self.ops.get(next);
        matches!(push, Some(&BcOp::CallPushTemp { src, .. }) if src == dst).then_some(next + 1)
    }

    #[inline]
    pub(crate) fn local_name(&self, idx: u16) -> &str {
        &self.local_names[idx as usize]
    }

    #[inline]
    pub(crate) fn local_index(&self, name: &str) -> Option<u16> {
        self.local_names
            .iter()
            .position(|n| n.as_ref() == name)
            .map(|i| i as u16)
    }

    #[inline]
    pub(crate) fn bare_this_field_shadow(&self, field_idx: u16) -> Option<Option<&str>> {
        self.bare_this_field_shadows
            .get(field_idx as usize)?
            .as_ref()
            .map(|opt| opt.as_deref())
    }

    #[inline]
    pub(crate) fn keeps_literal(&self, pc: usize) -> bool {
        let word = self.kept_literals.get(pc / 64).copied().unwrap_or(0);
        (word >> (pc % 64)) & 1 != 0
    }

    #[inline]
    pub(crate) fn method_call_info(&self, pc: u32) -> Option<&BcMethodCallInfo> {
        if self.method_call_sites.is_empty() {
            return None;
        }
        self.method_call_sites
            .binary_search_by_key(&pc, |&(p, _)| p)
            .ok()
            .map(|idx| &self.method_call_sites[idx].1)
    }

    /// True if `name` is a function-local variable in this compiled bytecode frame (formal
    /// parameter, hoisted declaration, or undeclared local — including one colliding with an
    /// inaccessible ancestor `private` member), excluding `this` and visible static class fields.
    #[inline]
    pub(crate) fn is_non_member_local(&self, name: &str) -> bool {
        let Some(idx) = self.local_index(name) else {
            return false;
        };
        self.this_local != Some(idx) && !self.static_field_locals.iter().any(|(r, _)| *r == idx)
    }
}

/// The variables in `block`.
pub(crate) fn variables_in(block: &Block) -> Vec<String> {
    let mut c = BcCompiler::new(None);
    c.prescan_block(block);
    c.local_names.iter().map(ToString::to_string).collect()
}

/// Compile free function `def` directly into [`BytecodeFunc`].
pub(crate) fn compile_bytecode(def: &FunctionDef) -> Option<BytecodeFunc> {
    if def.class.is_some() {
        return None;
    }
    compile_bytecode_with_class(def, None)
}

/// Compile `def` (free function when `method_ctx` is `None`, or class method when `Some`) into
/// [`BytecodeFunc`]. Falls back cleanly (`None`) on duplicate parameters, static literal type
/// errors, direct `this` reassignment, value-class assignment from anything but another variable
/// (preserving `slice_to_declared`), complex non-identifier method receivers under nominal types, or
/// `u16`/`u32` table overflow.
pub(crate) fn compile_bytecode_with_class(
    def: &FunctionDef,
    method_ctx: Option<&ClassMethodCompileCtx>,
) -> Option<BytecodeFunc> {
    let mut c = BcCompiler::new(method_ctx);
    let mut has_dup_params = false;
    for p in &def.params {
        if let Some(nom) = p.ty.as_ref().and_then(declared_nominal) {
            match nom.kind {
                NominalKind::Class => {
                    c.has_class_types = true;
                    if nom.ptr_depth == 0 {
                        c.class_value_locals.insert(p.name.name.clone());
                    }
                }
                NominalKind::Struct => c.has_struct_types = true,
            }
            c.declared_nominals
                .push((Arc::from(p.name.name.as_str()), nom));
        }
        let prev = c.local_names.len();
        c.intern_local(&p.name.name);
        if c.local_names.len() == prev {
            has_dup_params = true;
        }
        c.declared_local_names.insert(p.name.name.clone());
    }
    if has_dup_params {
        return None;
    }
    c.num_params = c.local_names.len() as u16;

    // Collect hoisted declarations before Pass 1 so `declared_local_names` and
    // `class_value_locals` are complete before prescanning bare identifiers in `def.body`.
    let hoisted = crate::vm::collect_hoisted_decls(def);
    for d in &hoisted {
        let shadowed = d.external
            && c.method_ctx.is_some_and(|m| {
                m.instance_fields.contains_key(&d.name) || m.static_fields.contains(&d.name)
            });
        if shadowed {
            continue;
        }
        c.intern_local(&d.name);
        c.declared_local_names.insert(d.name.clone());
        if let Some(nom) = d.ty.as_ref().and_then(declared_nominal) {
            match nom.kind {
                NominalKind::Class => {
                    c.has_class_types = true;
                    if nom.ptr_depth == 0 {
                        c.class_value_locals.insert(d.name.clone());
                    }
                }
                NominalKind::Struct => c.has_struct_types = true,
            }
            c.declared_nominals.push((Arc::from(d.name.as_str()), nom));
        }
    }
    if method_ctx.is_some() {
        c.this_local = Some(c.intern_local("\0this"));
    }

    // Pass 1: discover ALL named locals and validate static types/class eligibility across the
    // entire function body BEFORE emitting bytecode so `0..num_locals` is fixed before allocating
    // temporary registers `num_locals..num_regs`.
    c.prescan_block(&def.body);
    if c.assigns_this
        || c.has_class_value_assign
        || ((c.this_local.is_some() || c.has_class_types || c.has_struct_types)
            && c.has_non_ident_method_call)
        || c.has_static_type_err
        || c.overflow
    {
        return None;
    }
    c.num_locals = c.local_names.len() as u16;
    c.next_temp = c.num_locals;
    c.max_regs = c.num_locals;

    // Prologue: emit hoisted function-scoped declarations once at function entry (matching
    // `vm.rs`'s `exec_hoisted_decls`: `external` bindings first, then local initializations).
    c.emit_hoisted_decls(&hoisted);

    // Pass 2: emit flat `BcOp` stream with lexical block-stack goto resolution and `BcLoopMeta`.
    c.compile_block(&def.body);
    // Implicit void return at end of function body.
    c.emit(BcOp::Return {
        src: None,
        consume_src: false,
    });
    if c.overflow {
        return None;
    }

    let mut func = BytecodeFunc {
        num_params: c.num_params,
        num_locals: c.num_locals,
        num_regs: c.max_regs,
        local_names: c.local_names,
        const_reals: c.const_reals,
        const_imags: c.const_imags,
        const_strings: c.const_strings,
        callee_names: c.callee_names,
        field_names: c.field_names,
        bare_this_field_shadows: c.bare_this_field_shadows,
        unresolved_labels: c.unresolved_labels,
        decl_groups: c.decl_groups,
        call_local_uses: c.call_local_uses,
        field_ic_count: c.field_ic_count,
        has_goto: c.has_goto,
        is_class_method: c.this_local.is_some(),
        this_local: c.this_local,
        static_field_locals: c.static_field_locals,
        declared_nominals: c.declared_nominals,
        method_call_sites: c.method_call_sites,
        kept_literals: c.kept_literals,
        loops: c.loops,
        summary: crate::parallel::BcFuncSummary::default(),
        parallel_loops: Vec::new(),
        shortcuts: crate::shortcuts::Shortcuts::default(),
        number_loops: crate::number_loops::NumberLoops::default(),
        ops: c.ops,
    };

    // Pass 3: backward fixed-point CFG liveness to annotate `consume_*` flags safely and collect
    // live locals at every `for` loop's `exit_pc`.
    let exit_live_locals = run_liveness_pass(&mut func, &[]);

    // Pass 4: static loop purity, disjoint-output, ordered-reduction, and fixed-draw
    // `mt64` RNG analysis; patch `TryParallelFor` entries for admitted loops (free functions only).
    if !func.is_class_method {
        let (summary, mut plans) =
            crate::parallel::analyze_function(&func, exit_live_locals.as_ref());
        func.summary = summary;
        // Arguments are references, which no instruction uses up. A worker holds the value itself
        // and hands the last one back, so there it must not be used up either, whatever the
        // function does with the argument after the loop.
        let mut handed_back: Vec<(u32, u16)> = Vec::new();
        for plan in &plans {
            let arguments = plan
                .live_out_privates
                .iter()
                .filter(|l| **l < func.num_params);
            handed_back.extend(arguments.map(|l| (plan.exit_pc, *l)));
        }
        if !handed_back.is_empty() && run_liveness_pass(&mut func, &handed_back).is_none() {
            plans.clear();
        }
        for plan in plans {
            if func.parallel_loops.len() < u16::MAX as usize {
                let plan_idx = func.parallel_loops.len() as u16;
                let entry = plan.entry_pc as usize;
                if let Some(BcOp::TryParallelFor { plan_idx: slot }) = func.ops.get_mut(entry) {
                    *slot = plan_idx;
                    func.parallel_loops.push(plan);
                }
            }
        }
    }

    func.shortcuts = crate::shortcuts::Shortcuts::find(&func);
    func.number_loops = crate::number_loops::NumberLoops::find(&func);

    debug_assert!(
        validate_bytecode(&func),
        "compiled bytecode failed invariant validation"
    );
    Some(func)
}

/// Mirror of `vm.rs::static_nominal_of`: returns `true` only if `e` can possibly evaluate to
/// `Some(StaticNominal)` at runtime (exhaustive against every `ExprKind` arm in `static_nominal_of`).
fn expr_may_have_static_nominal(e: &Expr, method_ctx: Option<&ClassMethodCompileCtx>) -> bool {
    match &e.kind {
        ExprKind::Ident(_)
        | ExprKind::Member { .. }
        | ExprKind::Index { .. }
        | ExprKind::Submatrix { .. }
        | ExprKind::Ternary { .. }
        | ExprKind::Assign { .. } => true,
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::Member { .. } => true,
            ExprKind::Ident(name) => {
                !name.starts_with("::")
                    && method_ctx.is_some_and(|m| m.method_names.contains(name.as_str()))
            }
            _ => false,
        },
        ExprKind::Unary { op, operand } => {
            matches!(op, UnaryOp::AddrOf | UnaryOp::Deref | UnaryOp::Transpose)
                && expr_may_have_static_nominal(operand, method_ctx)
        }
        ExprKind::Binary { op, lhs, rhs } => {
            matches!(op, BinaryOp::RowJoin | BinaryOp::ColJoin)
                && expr_may_have_static_nominal(lhs, method_ctx)
                && expr_may_have_static_nominal(rhs, method_ctx)
        }
        _ => false,
    }
}

/// Extract a linear static-nominal chain (`Ident` + `Member`/`Index`/`Submatrix`/`Deref`/`AddrOf`/
/// `Transpose`) for a method-call receiver. Returns:
/// - `Ok(Some((root, steps)))` when statically resolvable in `vm_bc.rs`
/// - `Ok(None)` when `static_nominal_of(e)` is guaranteed `None` (e.g., free-function `foo().m()`)
/// - `Err(())` for assign, nominal-returning call, join, or ternary receivers requiring AST fallback.
type BcNominalChain = (Arc<str>, Vec<BcNominalStep>);

fn extract_static_nominal_chain(
    e: &Expr,
    method_ctx: Option<&ClassMethodCompileCtx>,
) -> Result<Option<BcNominalChain>, ()> {
    match &e.kind {
        ExprKind::Ident(name) => Ok(Some((Arc::from(name.as_str()), Vec::new()))),
        ExprKind::Index { base, .. }
        | ExprKind::Submatrix { base, .. }
        | ExprKind::Unary {
            op: UnaryOp::Transpose,
            operand: base,
        } => extract_static_nominal_chain(base, method_ctx),
        ExprKind::Unary {
            op: UnaryOp::Deref,
            operand,
        } => match extract_static_nominal_chain(operand, method_ctx)? {
            Some((root, mut steps)) => {
                steps.push(BcNominalStep::Deref);
                Ok(Some((root, steps)))
            }
            None => Ok(None),
        },
        ExprKind::Unary {
            op: UnaryOp::AddrOf,
            operand,
        } => match extract_static_nominal_chain(operand, method_ctx)? {
            Some((root, mut steps)) => {
                steps.push(BcNominalStep::AddrOf);
                Ok(Some((root, steps)))
            }
            None => Ok(None),
        },
        ExprKind::Member { base, field, arrow } => {
            match extract_static_nominal_chain(base, method_ctx)? {
                Some((root, mut steps)) => {
                    steps.push(BcNominalStep::Member {
                        field: Arc::from(field.name.as_str()),
                        arrow: *arrow,
                    });
                    Ok(Some((root, steps)))
                }
                None => Ok(None),
            }
        }
        ExprKind::Assign { .. } => Err(()),
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::Member { .. } => Err(()),
            ExprKind::Ident(name)
                if !name.starts_with("::")
                    && method_ctx.is_some_and(|m| m.method_names.contains(name.as_str())) =>
            {
                Err(())
            }
            _ => Ok(None),
        },
        ExprKind::Binary {
            op: BinaryOp::RowJoin | BinaryOp::ColJoin,
            lhs,
            rhs,
        } => {
            if expr_may_have_static_nominal(lhs, method_ctx)
                && expr_may_have_static_nominal(rhs, method_ctx)
            {
                Err(())
            } else {
                Ok(None)
            }
        }
        ExprKind::Ternary {
            then_expr,
            else_expr,
            ..
        } => {
            if expr_may_have_static_nominal(then_expr, method_ctx)
                && expr_may_have_static_nominal(else_expr, method_ctx)
            {
                Err(())
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

fn validate_bytecode(func: &BytecodeFunc) -> bool {
    let n_ops = func.ops.len() as u32;
    for lm in &func.loops {
        let ok_kind = matches!(
            lm.kind,
            BcLoopKind::For | BcLoopKind::While | BcLoopKind::DoWhile
        );
        if !ok_kind
            || lm.entry_pc > lm.header_pc
            || lm.header_pc > lm.body_pc
            || lm.body_pc > lm.latch_pc
            || lm.latch_pc > lm.exit_pc
            || lm.exit_pc > n_ops
        {
            return false;
        }
    }
    for op in &func.ops {
        let mut uses = [0u16; 5];
        let mut n_use = 0usize;
        let mut defs = [0u16; 2];
        let mut n_def = 0usize;
        op_use_def(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
        if uses[..n_use].iter().any(|&r| r >= func.num_regs)
            || defs[..n_def].iter().any(|&r| r >= func.num_regs)
        {
            return false;
        }
        match *op {
            BcOp::Jump { target }
            | BcOp::JumpBack { target }
            | BcOp::JumpIfFalse { target, .. }
            | BcOp::JumpIfNotOptBuiltin { target, .. }
                if target >= n_ops =>
            {
                return false;
            }
            BcOp::TryParallelFor { plan_idx }
                if plan_idx != u16::MAX && (plan_idx as usize) >= func.parallel_loops.len() =>
            {
                return false;
            }
            BcOp::JumpIfNotOptBuiltin { callee_idx, .. }
                if (callee_idx as usize) >= func.callee_names.len() =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

struct LoopCtx {
    continue_patches: Vec<usize>,
    break_patches: Vec<usize>,
    /// Set once `latch_pc` is known (e.g. `while` header is known upfront); `None` for `for`/`do`.
    continue_target: Option<u32>,
}

struct BlockLabelScope {
    /// Label name -> PC of first occurrence in this lexical block.
    labels: HashMap<String, u32>,
    /// Unresolved gotos emitted inside this block (or its children): `(op_index, label_name)`.
    pending_gotos: Vec<(usize, String)>,
}

struct BcCompiler<'m> {
    method_ctx: Option<&'m ClassMethodCompileCtx>,
    this_local: Option<u16>,
    declared_local_names: HashSet<String>,
    class_value_locals: HashSet<String>,
    declared_nominals: Vec<(Arc<str>, DeclaredNominal)>,
    static_field_locals: Vec<(u16, Arc<str>)>,
    static_field_seen: HashSet<String>,
    bare_this_field_shadows: Vec<Option<Option<Arc<str>>>>,
    bare_this_field_map: HashMap<String, u16>,
    method_call_sites: Vec<(u32, BcMethodCallInfo)>,
    kept_literals: Vec<u64>,
    num_params: u16,
    num_locals: u16,
    next_temp: u16,
    max_regs: u16,
    local_names: Vec<Arc<str>>,
    local_map: HashMap<String, u16>,
    const_reals: Vec<MataReal>,
    const_real_map: HashMap<u64, u16>,
    const_imags: Vec<f64>,
    const_strings: Vec<MataString>,
    callee_names: Vec<Arc<str>>,
    callee_map: HashMap<String, u16>,
    field_names: Vec<Arc<str>>,
    field_map: HashMap<String, u16>,
    unresolved_labels: Vec<Arc<str>>,
    decl_groups: Vec<BcDeclGroup>,
    call_local_uses: Vec<u16>,
    field_ic_count: u16,
    has_goto: bool,
    has_class_types: bool,
    has_struct_types: bool,
    has_non_ident_method_call: bool,
    has_class_value_assign: bool,
    assigns_this: bool,
    has_static_type_err: bool,
    overflow: bool,
    allow_fusion: bool,
    loops: Vec<BcLoopMeta>,
    loop_stack: Vec<LoopCtx>,
    label_scopes: Vec<BlockLabelScope>,
    ops: Vec<BcOp>,
}

impl<'m> BcCompiler<'m> {
    fn new(method_ctx: Option<&'m ClassMethodCompileCtx>) -> Self {
        Self {
            method_ctx,
            this_local: None,
            declared_local_names: HashSet::new(),
            class_value_locals: HashSet::new(),
            declared_nominals: Vec::new(),
            static_field_locals: Vec::new(),
            static_field_seen: HashSet::new(),
            bare_this_field_shadows: Vec::new(),
            bare_this_field_map: HashMap::new(),
            method_call_sites: Vec::new(),
            kept_literals: Vec::new(),
            num_params: 0,
            num_locals: 0,
            next_temp: 0,
            max_regs: 0,
            local_names: Vec::new(),
            local_map: HashMap::new(),
            const_reals: Vec::new(),
            const_real_map: HashMap::new(),
            const_imags: Vec::new(),
            const_strings: Vec::new(),
            callee_names: Vec::new(),
            callee_map: HashMap::new(),
            field_names: Vec::new(),
            field_map: HashMap::new(),
            unresolved_labels: Vec::new(),
            decl_groups: Vec::new(),
            call_local_uses: Vec::new(),
            field_ic_count: 0,
            has_goto: false,
            has_class_types: false,
            has_struct_types: false,
            has_non_ident_method_call: false,
            has_class_value_assign: false,
            assigns_this: false,
            has_static_type_err: false,
            overflow: false,
            allow_fusion: true,
            loops: Vec::new(),
            loop_stack: Vec::new(),
            label_scopes: Vec::new(),
            ops: Vec::new(),
        }
    }

    /// If `name` is an unshadowed visible instance field of `this`, return `Some((this_local, field_idx))`.
    fn bare_this_field(&mut self, name: &str) -> Option<(u16, u16)> {
        let this_local = self.this_local?;
        if name == "this" || self.declared_local_names.contains(name) {
            return None;
        }
        let shadow = self.method_ctx?.instance_fields.get(name)?.clone();
        if let Some(&idx) = self.bare_this_field_map.get(name) {
            return Some((this_local, idx));
        }
        if self.field_names.len() >= u16::MAX as usize {
            self.overflow = true;
            return Some((this_local, 0));
        }
        let idx = self.field_names.len() as u16;
        self.field_names.push(Arc::from(name));
        self.bare_this_field_shadows.push(Some(shadow));
        self.bare_this_field_map.insert(name.to_string(), idx);
        Some((this_local, idx))
    }

    /// The name of a variable that is declared as a class, if `value` is one.
    fn class_variable<'e>(&self, value: &'e Expr) -> Option<&'e str> {
        match &value.kind {
            ExprKind::Ident(name) if self.class_value_locals.contains(name) => Some(name),
            _ => None,
        }
    }

    /// True if `name` is an unshadowed visible instance field of `this` (read-only predicate).
    fn is_bare_this_field(&self, name: &str) -> bool {
        self.this_local.is_some()
            && name != "this"
            && !self.declared_local_names.contains(name)
            && self
                .method_ctx
                .is_some_and(|m| m.instance_fields.contains_key(name))
    }

    /// Resolve a non-instance-field bare identifier (`"this"` maps to `this_local`, static fields
    /// are recorded in `static_field_locals`, ordinary variables intern normally).
    fn resolve_local(&mut self, name: &str) -> u16 {
        if let Some(tl) = self.this_local
            && name == "this"
            && !self.declared_local_names.contains("this")
        {
            return tl;
        }
        let local = self.intern_local(name);
        if self.this_local.is_some()
            && !self.declared_local_names.contains(name)
            && self
                .method_ctx
                .is_some_and(|m| m.static_fields.contains(name))
            && self.static_field_seen.insert(name.to_string())
        {
            self.static_field_locals.push((local, Arc::from(name)));
        }
        local
    }

    fn pc(&self) -> u32 {
        u32::try_from(self.ops.len()).unwrap_or(u32::MAX)
    }

    fn emit(&mut self, op: BcOp) -> usize {
        /// Hard upper bound on emitted ops per function so pathological deeply nested ASTs fall
        /// back cleanly to the AST interpreter instead of allocating unbounded bytecode buffers.
        const MAX_BC_OPS: usize = 262_144;
        if self.overflow {
            return 0;
        }
        let idx = self.ops.len();
        if idx >= MAX_BC_OPS {
            self.overflow = true;
            return 0;
        }
        self.ops.push(op);
        idx
    }

    fn alloc_temp(&mut self) -> u16 {
        if self.next_temp == u16::MAX {
            self.overflow = true;
            return 0;
        }
        let r = self.next_temp;
        self.next_temp += 1;
        if self.next_temp > self.max_regs {
            self.max_regs = self.next_temp;
        }
        r
    }

    fn intern_local(&mut self, name: &str) -> u16 {
        if let Some(&idx) = self.local_map.get(name) {
            return idx;
        }
        if self.local_names.len() >= u16::MAX as usize {
            self.overflow = true;
            return 0;
        }
        let idx = self.local_names.len() as u16;
        self.local_names.push(Arc::from(name));
        self.local_map.insert(name.to_string(), idx);
        idx
    }

    fn intern_real(&mut self, r: MataReal) -> u16 {
        let bits = r.to_stata_double().to_bits();
        if let Some(&idx) = self.const_real_map.get(&bits) {
            return idx;
        }
        if self.const_reals.len() >= u16::MAX as usize {
            self.overflow = true;
            return 0;
        }
        let idx = self.const_reals.len() as u16;
        self.const_reals.push(r);
        self.const_real_map.insert(bits, idx);
        idx
    }

    fn intern_imag(&mut self, v: f64) -> u16 {
        if self.const_imags.len() >= u16::MAX as usize {
            self.overflow = true;
            return 0;
        }
        let idx = self.const_imags.len() as u16;
        self.const_imags.push(v);
        idx
    }

    fn intern_string(&mut self, s: &MataString) -> u16 {
        if self.const_strings.len() >= u16::MAX as usize {
            self.overflow = true;
            return 0;
        }
        let idx = self.const_strings.len() as u16;
        self.const_strings.push(s.clone());
        idx
    }

    fn intern_callee(&mut self, name: &str) -> u16 {
        if let Some(&idx) = self.callee_map.get(name) {
            return idx;
        }
        if self.callee_names.len() >= u16::MAX as usize {
            self.overflow = true;
            return 0;
        }
        let idx = self.callee_names.len() as u16;
        self.callee_names.push(Arc::from(name));
        self.callee_map.insert(name.to_string(), idx);
        idx
    }

    fn intern_field(&mut self, name: &str) -> u16 {
        if let Some(&idx) = self.field_map.get(name) {
            return idx;
        }
        if self.field_names.len() >= u16::MAX as usize {
            self.overflow = true;
            return 0;
        }
        let idx = self.field_names.len() as u16;
        self.field_names.push(Arc::from(name));
        self.bare_this_field_shadows.push(None);
        self.field_map.insert(name.to_string(), idx);
        idx
    }

    fn alloc_field_ic(&mut self) -> u16 {
        if self.field_ic_count == u16::MAX {
            self.overflow = true;
            return 0;
        }
        let id = self.field_ic_count;
        self.field_ic_count += 1;
        id
    }

    fn intern_unresolved_label(&mut self, name: &str) -> u16 {
        if self.unresolved_labels.len() >= u16::MAX as usize {
            self.overflow = true;
            return 0;
        }
        let idx = self.unresolved_labels.len() as u16;
        self.unresolved_labels.push(Arc::from(name));
        idx
    }

    // -- Pass 1: prescan all locals, class types, static literal errors -----------------------

    fn prescan_block(&mut self, block: &Block) {
        for s in &block.stmts {
            self.prescan_stmt(s);
        }
    }

    fn prescan_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Expr(e) => {
                if check_static_types_deep(e).is_err() {
                    self.has_static_type_err = true;
                }
                self.prescan_expr(e);
            }
            StmtKind::Decl(_) => {
                // Hoisted declarations were already processed before Pass 1.
            }
            StmtKind::Block(b) => self.prescan_block(b),
            StmtKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.prescan_expr(cond);
                self.prescan_stmt(then_branch);
                if let Some(el) = else_branch {
                    self.prescan_stmt(el);
                }
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(e) = init {
                    self.prescan_expr(e);
                }
                if let Some(e) = cond {
                    self.prescan_expr(e);
                }
                if let Some(e) = step {
                    self.prescan_expr(e);
                }
                self.prescan_stmt(body);
            }
            StmtKind::While { cond, body } | StmtKind::DoWhile { body, cond } => {
                self.prescan_expr(cond);
                self.prescan_stmt(body);
            }
            StmtKind::Return(e) => {
                if let Some(e) = e {
                    self.prescan_expr(e);
                }
            }
            StmtKind::Goto(_) => {
                self.has_goto = true;
            }
            StmtKind::Label(_)
            | StmtKind::Break
            | StmtKind::Continue
            | StmtKind::Pragma { .. }
            | StmtKind::Version(_)
            | StmtKind::Empty => {}
        }
    }

    fn prescan_lvalue(&mut self, lv: &Lvalue) {
        match &lv.kind {
            LvalueKind::Var(name) => {
                if !self.is_bare_this_field(name) {
                    self.resolve_local(name);
                }
            }
            LvalueKind::Index { base, subscript } => {
                self.prescan_lvalue(base);
                self.prescan_subscript(subscript);
            }
            LvalueKind::Submatrix { base, range } => {
                self.prescan_lvalue(base);
                self.prescan_expr(range);
            }
            LvalueKind::Field { base, .. } => self.prescan_lvalue(base),
            LvalueKind::Arrow { pointer, .. } => self.prescan_expr(pointer),
            LvalueKind::Deref(e) | LvalueKind::Expr(e) => self.prescan_expr(e),
        }
    }

    fn prescan_subscript(&mut self, sub: &Subscript) {
        match sub {
            Subscript::Single(e) => self.prescan_expr(e),
            Subscript::Pair(r, c) => {
                if !r.is_missing_dot() {
                    self.prescan_expr(r);
                }
                if !c.is_missing_dot() {
                    self.prescan_expr(c);
                }
            }
        }
    }

    fn prescan_expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Ident(name) => {
                if !self.is_bare_this_field(name) {
                    self.resolve_local(name);
                }
            }
            ExprKind::Unary { operand, .. } => self.prescan_expr(operand),
            ExprKind::IncDec { target, .. } => {
                if let LvalueKind::Var(name) = &target.kind
                    && self.this_local.is_some()
                    && name == "this"
                    && !self.declared_local_names.contains("this")
                {
                    self.assigns_this = true;
                }
                self.prescan_lvalue(target);
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.prescan_expr(lhs);
                self.prescan_expr(rhs);
            }
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                self.prescan_expr(cond);
                self.prescan_expr(then_expr);
                self.prescan_expr(else_expr);
            }
            ExprKind::Assign { op, target, value } => {
                if let LvalueKind::Var(name) = &target.kind {
                    if self.this_local.is_some()
                        && name == "this"
                        && !self.declared_local_names.contains("this")
                    {
                        self.assigns_this = true;
                    }
                    if op.binary_op().is_none()
                        && self.class_value_locals.contains(name)
                        && self.class_variable(value).is_none()
                        && expr_may_have_static_nominal(value, self.method_ctx)
                    {
                        self.has_class_value_assign = true;
                    }
                }
                self.prescan_lvalue(target);
                self.prescan_expr(value);
            }
            ExprKind::Call { callee, args } => {
                match &callee.kind {
                    ExprKind::Ident(_) => {}
                    ExprKind::Member { base, arrow, .. } => {
                        let is_super = self.this_local.is_some()
                            && !arrow
                            && matches!(&base.kind, ExprKind::Ident(b) if b == "super");
                        if !is_super {
                            if extract_static_nominal_chain(base, self.method_ctx).is_err() {
                                self.has_non_ident_method_call = true;
                            }
                            self.prescan_expr(base);
                        }
                    }
                    _ => self.prescan_expr(callee),
                }
                for a in args {
                    self.prescan_expr(a);
                }
            }
            ExprKind::Index { base, subscript } => {
                self.prescan_expr(base);
                self.prescan_subscript(subscript);
            }
            ExprKind::Submatrix { base, range } => {
                self.prescan_expr(base);
                self.prescan_expr(range);
            }
            ExprKind::Member { base, .. } => self.prescan_expr(base),
            ExprKind::Real(_)
            | ExprKind::Imaginary(_)
            | ExprKind::Missing(_)
            | ExprKind::String { .. }
            | ExprKind::Null
            | ExprKind::FuncAddr(_) => {}
        }
    }

    // -- Pass 2: bytecode emission ------------------------------------------------------------

    fn compile_block(&mut self, block: &Block) {
        self.label_scopes.push(BlockLabelScope {
            labels: HashMap::new(),
            pending_gotos: Vec::new(),
        });
        for stmt in &block.stmts {
            let saved_temp = self.next_temp;
            self.compile_stmt(stmt);
            self.next_temp = saved_temp;
        }
        let scope = self.label_scopes.pop().expect("balanced label scope");
        let mut unresolved = Vec::new();
        for (op_idx, label) in scope.pending_gotos {
            if let Some(&target_pc) = scope.labels.get(&label) {
                let is_back = (target_pc as usize) <= op_idx;
                self.ops[op_idx] = if is_back {
                    BcOp::JumpBack { target: target_pc }
                } else {
                    BcOp::Jump { target: target_pc }
                };
            } else {
                unresolved.push((op_idx, label));
            }
        }
        if let Some(parent) = self.label_scopes.last_mut() {
            parent.pending_gotos.extend(unresolved);
        } else {
            for (op_idx, label) in unresolved {
                let name_idx = self.intern_unresolved_label(&label);
                self.ops[op_idx] = BcOp::UnresolvedGoto { name_idx };
            }
        }
    }

    fn patch_jump(&mut self, op_idx: usize, target: u32) {
        if self.overflow || op_idx >= self.ops.len() {
            return;
        }
        match &mut self.ops[op_idx] {
            BcOp::Jump { target: t }
            | BcOp::JumpBack { target: t }
            | BcOp::JumpIfFalse { target: t, .. }
            | BcOp::JumpIfNotOptBuiltin { target: t, .. } => *t = target,
            _ => unreachable!("patch_jump on non-jump op"),
        }
    }

    fn emit_hoisted_decls(&mut self, hoisted: &[crate::vm::HoistedDecl]) {
        for d in hoisted {
            let shadowed_by_field = d.external
                && self.method_ctx.is_some_and(|m| {
                    m.instance_fields.contains_key(&d.name) || m.static_fields.contains(&d.name)
                });
            let local = if shadowed_by_field {
                0
            } else {
                self.intern_local(&d.name)
            };
            let name: Arc<str> = Arc::from(d.name.as_str());
            if let Some(last) = self.decl_groups.last_mut()
                && last.external == d.external
                && last.shadowed_by_field == shadowed_by_field
                && last.ty == d.ty
            {
                last.locals.push((local, name));
                continue;
            }
            if self.decl_groups.len() >= u16::MAX as usize {
                self.overflow = true;
                return;
            }
            let decl_idx = self.decl_groups.len() as u16;
            self.decl_groups.push(BcDeclGroup {
                external: d.external,
                shadowed_by_field,
                ty: d.ty.clone(),
                first: first_value(d.ty.as_ref()),
                locals: vec![(local, name)],
            });
            self.emit(BcOp::DeclLocals { decl_idx });
        }
    }

    fn compile_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Expr(e) if crate::display::is_displayed(e) => {
                let src = self.compile_expr_operand(e);
                self.emit(BcOp::Display { src });
            }
            StmtKind::Expr(e) => self.compile_discard_expr(e),
            StmtKind::Decl(_) => {
                // Function-scoped declarations are hoisted and emitted once in the prologue.
            }
            StmtKind::Block(b) => self.compile_block(b),
            StmtKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let saved = self.next_temp;
                let cond_reg = self.compile_expr_operand(cond);
                let j_false = self.emit(BcOp::JumpIfFalse {
                    cond: cond_reg,
                    consume_cond: false,
                    target: 0,
                });
                self.next_temp = saved;
                self.compile_stmt(then_branch);
                if let Some(el) = else_branch {
                    let j_end = self.emit(BcOp::Jump { target: 0 });
                    let else_pc = self.pc();
                    self.patch_jump(j_false, else_pc);
                    self.compile_stmt(el);
                    let end_pc = self.pc();
                    self.patch_jump(j_end, end_pc);
                } else {
                    let end_pc = self.pc();
                    self.patch_jump(j_false, end_pc);
                }
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(init_e) = init {
                    let saved = self.next_temp;
                    self.compile_discard_expr(init_e);
                    self.next_temp = saved;
                }
                let entry_pc = self.pc();
                self.emit(BcOp::TryParallelFor { plan_idx: u16::MAX });
                let header_pc = self.pc();
                let j_exit = if let Some(cond_e) = cond {
                    let saved = self.next_temp;
                    let cr = self.compile_expr_operand(cond_e);
                    let j = self.emit(BcOp::JumpIfFalse {
                        cond: cr,
                        consume_cond: false,
                        target: 0,
                    });
                    self.next_temp = saved;
                    Some(j)
                } else {
                    None
                };
                let body_pc = self.pc();
                self.loop_stack.push(LoopCtx {
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    continue_target: None,
                });
                self.compile_stmt(body);
                let latch_pc = self.pc();
                let ctx = self.loop_stack.pop().expect("balanced loop stack");
                for p in ctx.continue_patches {
                    self.patch_jump(p, latch_pc);
                }
                if let Some(step_e) = step {
                    let saved = self.next_temp;
                    self.compile_discard_expr(step_e);
                    self.next_temp = saved;
                }
                self.emit(BcOp::JumpBack { target: header_pc });
                let exit_pc = self.pc();
                if let Some(j) = j_exit {
                    self.patch_jump(j, exit_pc);
                }
                for p in ctx.break_patches {
                    self.patch_jump(p, exit_pc);
                }
                self.loops.push(BcLoopMeta {
                    kind: BcLoopKind::For,
                    entry_pc,
                    header_pc,
                    body_pc,
                    latch_pc,
                    exit_pc,
                });
            }
            StmtKind::While { cond, body } => {
                let header_pc = self.pc();
                let saved = self.next_temp;
                let cr = self.compile_expr_operand(cond);
                let j_exit = self.emit(BcOp::JumpIfFalse {
                    cond: cr,
                    consume_cond: false,
                    target: 0,
                });
                self.next_temp = saved;
                let body_pc = self.pc();
                self.loop_stack.push(LoopCtx {
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    continue_target: Some(header_pc),
                });
                self.compile_stmt(body);
                let latch_pc = self.pc();
                self.emit(BcOp::JumpBack { target: header_pc });
                let exit_pc = self.pc();
                let ctx = self.loop_stack.pop().expect("balanced loop stack");
                self.patch_jump(j_exit, exit_pc);
                for p in ctx.break_patches {
                    self.patch_jump(p, exit_pc);
                }
                self.loops.push(BcLoopMeta {
                    kind: BcLoopKind::While,
                    entry_pc: header_pc,
                    header_pc,
                    body_pc,
                    latch_pc,
                    exit_pc,
                });
            }
            StmtKind::DoWhile { body, cond } => {
                let header_pc = self.pc();
                let body_pc = header_pc;
                self.loop_stack.push(LoopCtx {
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    continue_target: None,
                });
                self.compile_stmt(body);
                let latch_pc = self.pc();
                let ctx = self.loop_stack.pop().expect("balanced loop stack");
                for p in ctx.continue_patches {
                    self.patch_jump(p, latch_pc);
                }
                let saved = self.next_temp;
                let cr = self.compile_expr_operand(cond);
                let j_exit = self.emit(BcOp::JumpIfFalse {
                    cond: cr,
                    consume_cond: false,
                    target: 0,
                });
                self.next_temp = saved;
                self.emit(BcOp::JumpBack { target: header_pc });
                let exit_pc = self.pc();
                self.patch_jump(j_exit, exit_pc);
                for p in ctx.break_patches {
                    self.patch_jump(p, exit_pc);
                }
                self.loops.push(BcLoopMeta {
                    kind: BcLoopKind::DoWhile,
                    entry_pc: header_pc,
                    header_pc,
                    body_pc,
                    latch_pc,
                    exit_pc,
                });
            }
            StmtKind::Break => {
                if self.loop_stack.is_empty() {
                    self.emit(BcOp::BreakOutsideLoop);
                } else {
                    let idx = self.emit(BcOp::Jump { target: 0 });
                    self.loop_stack
                        .last_mut()
                        .expect("non-empty loop stack")
                        .break_patches
                        .push(idx);
                }
            }
            StmtKind::Continue => {
                if let Some(ctx) = self.loop_stack.last_mut() {
                    if let Some(target) = ctx.continue_target {
                        self.emit(BcOp::JumpBack { target });
                    } else {
                        let idx = self.emit(BcOp::Jump { target: 0 });
                        self.loop_stack
                            .last_mut()
                            .expect("non-empty loop stack")
                            .continue_patches
                            .push(idx);
                    }
                } else {
                    self.emit(BcOp::ContinueOutsideLoop);
                }
            }
            StmtKind::Return(e) => {
                let src = e.as_ref().map(|x| self.compile_expr_operand(x));
                self.emit(BcOp::Return {
                    src,
                    consume_src: false,
                });
            }
            StmtKind::Goto(label) => {
                let idx = self.emit(BcOp::Jump { target: 0 });
                if let Some(scope) = self.label_scopes.last_mut() {
                    scope.pending_gotos.push((idx, label.name.clone()));
                }
            }
            StmtKind::Label(label) => {
                let here = self.pc();
                if let Some(scope) = self.label_scopes.last_mut() {
                    scope.labels.entry(label.name.clone()).or_insert(here);
                }
            }
            StmtKind::Pragma { .. } | StmtKind::Version(_) | StmtKind::Empty => {}
        }
    }

    fn compile_discard_expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Assign { op, target, value } => match &target.kind {
                LvalueKind::Var(name) => {
                    if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                        if op.binary_op().is_none() {
                            let rhs = self.compile_expr_operand(value);
                            let ic_idx = self.alloc_field_ic();
                            self.emit(BcOp::SetFieldLocal {
                                local: this_local,
                                field_idx,
                                ic_idx,
                                src: rhs,
                                consume_src: false,
                                expr_dst: None,
                                is_stored: is_stored(value),
                            });
                        } else {
                            self.compile_assign_general(target, *op, value, None, false);
                        }
                    } else {
                        let local = self.resolve_local(name);
                        self.compile_assign_local(local, *op, value, None);
                    }
                }
                LvalueKind::Index { base, subscript }
                    if matches!(base.kind, LvalueKind::Var(_)) =>
                {
                    let LvalueKind::Var(name) = &base.kind else {
                        unreachable!()
                    };
                    if self.is_bare_this_field(name) {
                        self.compile_assign_general(target, *op, value, None, false);
                    } else {
                        let local = self.resolve_local(name);
                        self.compile_assign_index_local(local, subscript, *op, value);
                    }
                }
                _ => {
                    self.compile_assign_general(target, *op, value, None, false);
                }
            },
            ExprKind::IncDec { op, target } => match &target.kind {
                LvalueKind::Var(name) if !self.is_bare_this_field(name) => {
                    let local = self.resolve_local(name);
                    self.emit(BcOp::IncDecLocal {
                        dst: None,
                        local,
                        op: *op,
                    });
                }
                _ => {
                    self.compile_place_rmw(target);
                    self.emit(BcOp::PlaceIncDecPop { dst: None, op: *op });
                }
            },
            ExprKind::Call { callee, args } => {
                self.compile_call(callee, args, None);
            }
            ExprKind::Unary {
                op: UnaryOp::Void,
                operand,
            } => {
                self.compile_discard_expr(operand);
            }
            _ => {
                let _ = self.compile_expr_operand(e);
            }
        }
    }

    fn compile_assign_local(
        &mut self,
        local: u16,
        op: AssignOp,
        value: &Expr,
        expr_dst: Option<u16>,
    ) {
        if op.binary_op().is_none()
            && (self.class_value_locals).contains(&*self.local_names[local as usize])
            && let Some(from) = self.class_variable(value)
        {
            let from = self.resolve_local(from);
            let value = self.alloc_temp();
            self.emit(BcOp::LoadLocal {
                dst: value,
                local: from,
            });
            self.emit(BcOp::CopyClass {
                value,
                from,
                target: local,
            });
            self.emit(BcOp::StoreLocal {
                local,
                src: value,
                consume_src: false,
                expr_dst,
                is_stored: Some(true),
            });
            return;
        }
        match op.binary_op() {
            None => {
                // Fast direct-destination lowering for `x = expr` when `expr` is a direct binary
                // or unary op without aliasing issues, or standard `src -> StoreLocal`.
                let src = self.compile_expr_operand(value);
                self.emit(BcOp::StoreLocal {
                    local,
                    src,
                    consume_src: false,
                    expr_dst,
                    is_stored: is_stored(value),
                });
            }
            Some(bop) => {
                // Compound `x += rhs`: read current `x` BEFORE evaluating `rhs` (`x += bump(x)`).
                let cur = if is_pure_leaf(value) {
                    local
                } else {
                    let tmp = self.alloc_temp();
                    self.emit(BcOp::LoadLocal { dst: tmp, local });
                    tmp
                };
                let rhs = self.compile_expr_operand(value);
                self.emit(BcOp::AssignLocalCompound {
                    local,
                    op: bop,
                    cur,
                    rhs,
                    consume_cur: false,
                    consume_rhs: false,
                    expr_dst,
                });
            }
        }
    }

    fn compile_assign_index_local(
        &mut self,
        local: u16,
        sub: &Subscript,
        op: AssignOp,
        value: &Expr,
    ) {
        if let Some(bop) = op.binary_op() {
            // Compound `A[i, j] += rhs`: resolve target & read `cur` FIRST, then evaluate `rhs`,
            // then combine and write back to the SAME resolved `(rows, cols)`!
            self.emit(BcOp::PushLocalShapeForAssign {
                local,
                compound: true,
            });
            self.compile_subscript_onto_stack(sub);
            let cur = self.alloc_temp();
            self.emit(BcOp::IndexLocalPeekRead { dst: cur, local });
            let rhs = self.compile_expr_operand(value);
            let combined = self.alloc_temp();
            self.emit(BcOp::Binary {
                dst: combined,
                op: bop,
                lhs: cur,
                rhs,
                consume_lhs: false,
                consume_rhs: false,
            });
            self.emit(BcOp::AssignIndexLocal {
                local,
                rhs: combined,
                consume_rhs: false,
            });
        } else {
            // Plain `A[i, j] = rhs`: evaluate `rhs` FIRST (matching `vm.rs`
            // unset-local `r(3499)` & side-effect order!), then target shape & subscripts!
            let mut rhs = self.compile_expr_operand(value);
            if rhs < self.num_locals && !is_pure_subscript(sub) {
                let tmp = self.alloc_temp();
                self.emit(BcOp::LoadLocal {
                    dst: tmp,
                    local: rhs,
                });
                rhs = tmp;
            }
            self.emit(BcOp::PushLocalShapeForAssign {
                local,
                compound: false,
            });
            self.compile_subscript_onto_stack(sub);
            self.emit(BcOp::AssignIndexLocal {
                local,
                rhs,
                consume_rhs: false,
            });
        }
    }

    fn compile_assign_general(
        &mut self,
        target: &Lvalue,
        op: AssignOp,
        value: &Expr,
        expr_dst: Option<u16>,
        keep_place: bool,
    ) {
        if let Some(bop) = op.binary_op() {
            self.compile_place_rmw(target);
            let cur = self.alloc_temp();
            self.emit(BcOp::PlaceReadTop { dst: cur });
            let rhs = self.compile_expr_operand(value);
            let res = self.alloc_temp();
            self.emit(BcOp::Binary {
                dst: res,
                op: bop,
                lhs: cur,
                rhs,
                consume_lhs: false,
                consume_rhs: false,
            });
            self.emit(BcOp::PlaceWritePop {
                src: res,
                consume_src: false,
                expr_dst,
                keep_place,
                is_stored: Some(false),
            });
        } else {
            // Plain `=`: evaluate RHS before resolving target (matching `vm.rs`).
            if !keep_place
                && let LvalueKind::Field { base, field } = &target.kind
                && let LvalueKind::Var(name) = &base.kind
                && !self.is_bare_this_field(name)
            {
                let rhs = self.compile_expr_operand(value);
                let local = self.resolve_local(name);
                let field_idx = self.intern_field(&field.name);
                let ic_idx = self.alloc_field_ic();
                self.emit(BcOp::SetFieldLocal {
                    local,
                    field_idx,
                    ic_idx,
                    src: rhs,
                    consume_src: false,
                    expr_dst,
                    is_stored: is_stored(value),
                });
                return;
            }
            let mut rhs = self.compile_expr_operand(value);
            if rhs < self.num_locals {
                let tmp = self.alloc_temp();
                self.emit(BcOp::LoadLocal {
                    dst: tmp,
                    local: rhs,
                });
                rhs = tmp;
            }
            self.compile_place_write(target);
            self.emit(BcOp::PlaceWritePop {
                src: rhs,
                consume_src: false,
                expr_dst,
                keep_place,
                is_stored: is_stored(value),
            });
        }
    }

    /// Evaluate expression `e`, returning a register holding its value (reusing a local register
    /// directly without copying when `e` is a non-field `ExprKind::Ident`).
    fn compile_expr_operand(&mut self, e: &Expr) -> u16 {
        if let ExprKind::Ident(name) = &e.kind
            && !self.is_bare_this_field(name)
        {
            return self.resolve_local(name);
        }
        let dst = self.alloc_temp();
        self.compile_expr_into(e, dst);
        dst
    }

    /// Evaluate operand `e` and snapshot it into a temp register if it is a bare local and any
    /// later expression in `later` can perform side effects (preserving left-to-right order).
    fn compile_operand_before(&mut self, e: &Expr, later: &[&Expr]) -> u16 {
        let reg = self.compile_expr_operand(e);
        if reg < self.num_locals && later.iter().any(|l| !is_pure_leaf(l)) {
            let tmp = self.alloc_temp();
            self.emit(BcOp::LoadLocal {
                dst: tmp,
                local: reg,
            });
            tmp
        } else {
            reg
        }
    }

    /// Evaluate `e` and always snapshot a bare local into a temp register so a subsequent
    /// `TouchLocal` or potentially-mutating call on the RHS cannot initialize or alter it.
    fn compile_operand_snapshot(&mut self, e: &Expr) -> u16 {
        let reg = self.compile_expr_operand(e);
        if reg < self.num_locals {
            let tmp = self.alloc_temp();
            self.emit(BcOp::LoadLocal {
                dst: tmp,
                local: reg,
            });
            tmp
        } else {
            reg
        }
    }

    /// Evaluate a side-effect-free direct argument to a fused builtin (`J`, `select`): bare
    /// `Ident` args are touched (`Uninit` -> `0x0`, matching `CallPushLocal`). Caller guarantees
    /// all sibling arguments are side-effect-free, so no early snapshotting is needed.
    fn compile_fused_builtin_arg(&mut self, arg: &Expr) -> u16 {
        if let ExprKind::Ident(name) = &arg.kind
            && !self.is_bare_this_field(name)
        {
            let local = self.resolve_local(name);
            self.emit(BcOp::TouchLocal { local });
            local
        } else {
            self.compile_expr_operand(arg)
        }
    }

    fn compile_binary_unfused(&mut self, op: BinaryOp, lhs: &Expr, rhs: &Expr, dst: u16) {
        let join = matches!(op, BinaryOp::ColJoin | BinaryOp::RowJoin);
        let lhs_reg = self.compile_operand_before(lhs, &[rhs]);
        if join {
            self.keep_literal(lhs_reg);
        }
        let rhs_reg = self.compile_expr_operand(rhs);
        if join {
            self.keep_literal(rhs_reg);
        }
        self.emit(BcOp::Binary {
            dst,
            op,
            lhs: lhs_reg,
            rhs: rhs_reg,
            consume_lhs: false,
            consume_rhs: false,
        });
    }

    /// `reg` is read next by a join or a range subscript: if a join gave it, mark that one.
    fn keep_literal(&mut self, reg: u16) {
        if let Some(BcOp::Binary {
            dst,
            op: BinaryOp::ColJoin | BinaryOp::RowJoin,
            ..
        }) = self.ops.last()
            && *dst == reg
        {
            let pc = self.ops.len() - 1;
            let words = self.kept_literals.len().max(pc / 64 + 1);
            self.kept_literals.resize(words, 0);
            self.kept_literals[pc / 64] |= 1 << (pc % 64);
        }
    }

    fn compile_range(&mut self, range: &Expr) -> u16 {
        let reg = self.compile_expr_operand(range);
        self.keep_literal(reg);
        reg
    }

    /// Attempt to lower a binary expression into a T05 fused / lazy-transpose superinstruction.
    fn try_compile_fused_binary(&mut self, op: BinaryOp, lhs: &Expr, rhs: &Expr, dst: u16) -> bool {
        if !self.allow_fusion || self.overflow {
            return false;
        }
        // 1. Lazy-transpose matrix multiply: `A' * B`, `A * B'`, `A' * B'`.
        // When deferring `A'` past `B`, require `B` to be side-effect-free so `A'` errors/OOM
        // cannot be reordered past RNG draws, host writes, or mutations.
        if op == BinaryOp::Mul {
            let lhs_t = unwrap_transpose(lhs);
            let rhs_t = unwrap_transpose(rhs);
            if lhs_t.is_some() || rhs_t.is_some() {
                let a_expr = lhs_t.unwrap_or(lhs);
                let b_expr = rhs_t.unwrap_or(rhs);
                if lhs_t.is_none() || is_side_effect_free_expr(b_expr) {
                    let a_reg = self.compile_operand_before(a_expr, &[b_expr]);
                    if lhs_t.is_some() {
                        self.emit(BcOp::ValidateTransposable { reg: a_reg });
                    }
                    let b_reg = self.compile_expr_operand(b_expr);
                    self.emit(BcOp::FusedTransposeMul {
                        dst,
                        lhs: a_reg,
                        rhs: b_reg,
                        transpose_lhs: lhs_t.is_some(),
                        transpose_rhs: rhs_t.is_some(),
                        consume_lhs: false,
                        consume_rhs: false,
                    });
                    return true;
                }
            }
        }

        // 2. Fused tile compare: `J(r, c, v) :<cmp> M` or `M :<cmp> J(r, c, v)`.
        // Require side-effect-free operands so call-arg by-ref mutations, `st_view`+`st_store`,
        // reentrant `stata()` redefinitions, and RNG-vs-OOM ordering remain 100% exact.
        if is_colon_cmp_op(op) {
            if let Some((j_args, j_name)) = unwrap_j_call(lhs) {
                if j_args.iter().all(is_side_effect_free_expr) && is_side_effect_free_expr(rhs) {
                    return self
                        .compile_fused_tile_compare(j_args, j_name, rhs, op, true, None, dst);
                }
            } else if let Some((j_args, j_name)) = unwrap_j_call(rhs)
                && is_side_effect_free_expr(lhs)
                && j_args.iter().all(is_side_effect_free_expr)
            {
                return self.compile_fused_tile_compare(j_args, j_name, lhs, op, false, None, dst);
            }
        }

        // 3. Lazy-transpose elementwise: `A' :<op> B` or `B :<op> A'` (one side transposed).
        if is_fused_stage2_op(op) {
            let lhs_t = unwrap_transpose(lhs);
            let rhs_t = unwrap_transpose(rhs);
            if let (Some(a_expr), None) = (lhs_t, rhs_t)
                && is_side_effect_free_expr(rhs)
            {
                let a_reg = self.compile_operand_before(a_expr, &[rhs]);
                self.emit(BcOp::ValidateTransposable { reg: a_reg });
                let b_reg = self.compile_expr_operand(rhs);
                self.emit(BcOp::FusedTransposeElem {
                    dst,
                    lhs: a_reg,
                    rhs: b_reg,
                    op,
                    transpose_lhs: true,
                    consume_lhs: false,
                    consume_rhs: false,
                });
                return true;
            }
            if let (None, Some(b_expr)) = (lhs_t, rhs_t) {
                let a_reg = self.compile_operand_before(lhs, &[b_expr]);
                let b_reg = self.compile_expr_operand(b_expr);
                self.emit(BcOp::FusedTransposeElem {
                    dst,
                    lhs: a_reg,
                    rhs: b_reg,
                    op,
                    transpose_lhs: false,
                    consume_lhs: false,
                    consume_rhs: false,
                });
                return true;
            }
        }

        // 4. Lane-masked 2-op elementwise fusion: `(a op1 b) op2 c` or `c op2 (a op1 b)`.
        if is_fused_stage2_op(op) {
            if let ExprKind::Binary {
                op: op1,
                lhs: a,
                rhs: b,
            } = &lhs.kind
                && is_fused_stage1_op(*op1)
                && is_side_effect_free_expr(rhs)
            {
                let a_reg = self.compile_operand_before(a, &[b, rhs]);
                let b_reg = self.compile_operand_before(b, &[rhs]);
                self.emit(BcOp::ValidateElemConform {
                    lhs: a_reg,
                    rhs: b_reg,
                    op: *op1,
                });
                let c_reg = self.compile_expr_operand(rhs);
                self.emit(BcOp::FusedElemTernary {
                    dst,
                    a: a_reg,
                    b: b_reg,
                    c: c_reg,
                    op1: *op1,
                    op2: op,
                    stage1_on_left: true,
                    consume_a: false,
                    consume_b: false,
                    consume_c: false,
                });
                return true;
            }
            if let ExprKind::Binary {
                op: op1,
                lhs: a,
                rhs: b,
            } = &rhs.kind
                && is_fused_stage1_op(*op1)
            {
                let c_reg = self.compile_operand_before(lhs, &[a, b]);
                let a_reg = self.compile_operand_before(a, &[b]);
                let b_reg = self.compile_expr_operand(b);
                self.emit(BcOp::FusedElemTernary {
                    dst,
                    a: a_reg,
                    b: b_reg,
                    c: c_reg,
                    op1: *op1,
                    op2: op,
                    stage1_on_left: false,
                    consume_a: false,
                    consume_b: false,
                    consume_c: false,
                });
                return true;
            }
        }

        false
    }

    /// Attempt to lower a direct builtin call into a T05 fused / lazy-transpose superinstruction.
    fn try_compile_fused_call(&mut self, callee: &Expr, args: &[Expr], dst: u16) -> bool {
        if !self.allow_fusion || self.overflow {
            return false;
        }
        let ExprKind::Ident(raw_name) = &callee.kind else {
            return false;
        };
        let clean = raw_name.strip_prefix("::").unwrap_or(raw_name);

        // 1. `mean(J(r, c, v) :<cmp> M)` and `mean(M :<cmp> J(r, c, v))` (`#20 rdperm` hot path).
        if clean == "mean"
            && args.len() == 1
            && let ExprKind::Binary { op, lhs, rhs } = &args[0].kind
            && is_colon_cmp_op(*op)
        {
            if let Some((j_args, j_name)) = unwrap_j_call(lhs) {
                if j_args.iter().all(is_side_effect_free_expr) && is_side_effect_free_expr(rhs) {
                    return self.compile_fused_tile_compare(
                        j_args,
                        j_name,
                        rhs,
                        *op,
                        true,
                        Some((callee, args, raw_name)),
                        dst,
                    );
                }
            } else if let Some((j_args, j_name)) = unwrap_j_call(rhs)
                && is_side_effect_free_expr(lhs)
                && j_args.iter().all(is_side_effect_free_expr)
            {
                return self.compile_fused_tile_compare(
                    j_args,
                    j_name,
                    lhs,
                    *op,
                    false,
                    Some((callee, args, raw_name)),
                    dst,
                );
            }
        }

        // 2. Lazy-transpose 1-arg reductions: `rowsum(A')`, `colsum(A')`, `mean(A')`.
        let reduce_kind = match (clean, args.len()) {
            ("rowsum", 1) => Some(BcTransposeReduceKind::RowSum),
            ("colsum", 1) => Some(BcTransposeReduceKind::ColSum),
            ("mean", 1) => Some(BcTransposeReduceKind::Mean),
            _ => None,
        };
        if let Some(kind) = reduce_kind
            && let Some(inner) = unwrap_transpose(&args[0])
            && is_side_effect_free_expr(inner)
        {
            let callee_idx = self.intern_callee(raw_name);
            let j_unfused = self.emit(BcOp::JumpIfNotOptBuiltin {
                callee_idx,
                target: 0,
            });
            let src = self.compile_expr_operand(inner);
            self.emit(BcOp::FusedTransposeReduce {
                dst,
                src,
                consume_src: false,
                kind,
            });
            let j_done = self.emit(BcOp::Jump { target: 0 });
            let unfused_pc = self.pc();
            self.patch_jump(j_unfused, unfused_pc);
            let prev = self.allow_fusion;
            self.allow_fusion = false;
            self.compile_call(callee, args, Some(dst));
            self.allow_fusion = prev;
            let done_pc = self.pc();
            self.patch_jump(j_done, done_pc);
            return true;
        }

        // 3. Fused 1-arg `colsum(X :* Y)`.
        if clean == "colsum"
            && args.len() == 1
            && let ExprKind::Binary {
                op: BinaryOp::ColonMul,
                lhs,
                rhs,
            } = &args[0].kind
            && is_side_effect_free_expr(lhs)
            && is_side_effect_free_expr(rhs)
        {
            let callee_idx = self.intern_callee(raw_name);
            let j_unfused = self.emit(BcOp::JumpIfNotOptBuiltin {
                callee_idx,
                target: 0,
            });
            let lhs_reg = self.compile_operand_before(lhs, &[rhs]);
            let rhs_reg = self.compile_expr_operand(rhs);
            self.emit(BcOp::FusedColSumProd {
                dst,
                lhs: lhs_reg,
                rhs: rhs_reg,
                consume_lhs: false,
                consume_rhs: false,
            });
            let j_done = self.emit(BcOp::Jump { target: 0 });
            let unfused_pc = self.pc();
            self.patch_jump(j_unfused, unfused_pc);
            let prev = self.allow_fusion;
            self.allow_fusion = false;
            self.compile_call(callee, args, Some(dst));
            self.allow_fusion = prev;
            let done_pc = self.pc();
            self.patch_jump(j_done, done_pc);
            return true;
        }

        // 4. Fused 2-arg `select(X, cmp_lhs :<cmp> cmp_rhs)`.
        if clean == "select"
            && args.len() == 2
            && let ExprKind::Binary {
                op: cmp_op,
                lhs: cmp_lhs,
                rhs: cmp_rhs,
            } = &args[1].kind
            && is_colon_cmp_op(*cmp_op)
            && is_side_effect_free_expr(&args[0])
            && is_side_effect_free_expr(cmp_lhs)
            && is_side_effect_free_expr(cmp_rhs)
        {
            let select_callee_idx = self.intern_callee(raw_name);
            let j_unfused = self.emit(BcOp::JumpIfNotOptBuiltin {
                callee_idx: select_callee_idx,
                target: 0,
            });
            let x_reg = self.compile_fused_builtin_arg(&args[0]);
            let lhs_reg = self.compile_operand_before(cmp_lhs, &[cmp_rhs]);
            let rhs_reg = self.compile_expr_operand(cmp_rhs);
            self.emit(BcOp::FusedSelectCompare {
                dst,
                x: x_reg,
                cmp_lhs: lhs_reg,
                cmp_rhs: rhs_reg,
                cmp_op: *cmp_op,
                consume_x: false,
                consume_lhs: false,
                consume_rhs: false,
            });
            let j_done = self.emit(BcOp::Jump { target: 0 });
            let unfused_pc = self.pc();
            self.patch_jump(j_unfused, unfused_pc);
            let prev = self.allow_fusion;
            self.allow_fusion = false;
            self.compile_call(callee, args, Some(dst));
            self.allow_fusion = prev;
            let done_pc = self.pc();
            self.patch_jump(j_done, done_pc);
            return true;
        }

        false
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_fused_tile_compare(
        &mut self,
        j_args: &[Expr],
        j_name: &str,
        m_expr: &Expr,
        cmp_op: BinaryOp,
        j_is_lhs: bool,
        mean_outer: Option<(&Expr, &[Expr], &str)>,
        dst: u16,
    ) -> bool {
        let j_callee_idx = self.intern_callee(j_name);
        let mean_callee_idx = mean_outer.map(|(_, _, name)| self.intern_callee(name));

        let j_unfused_mean = mean_callee_idx.map(|idx| {
            self.emit(BcOp::JumpIfNotOptBuiltin {
                callee_idx: idx,
                target: 0,
            })
        });
        let j_unfused_j = self.emit(BcOp::JumpIfNotOptBuiltin {
            callee_idx: j_callee_idx,
            target: 0,
        });

        let fallback = self.alloc_temp();
        let (r_reg, c_reg, v_reg, m_reg) = if j_is_lhs {
            let r_reg = self.compile_fused_builtin_arg(&j_args[0]);
            let c_reg = self.compile_fused_builtin_arg(&j_args[1]);
            let v_reg = self.compile_fused_builtin_arg(&j_args[2]);
            self.emit(BcOp::ValidateJTile {
                r: r_reg,
                c: c_reg,
                v: v_reg,
                fallback_dst: fallback,
            });
            let m_reg = self.compile_expr_operand(m_expr);
            (r_reg, c_reg, v_reg, m_reg)
        } else {
            // Always snapshot bare-local `m_expr` before `TouchLocal` on `J(...)` arguments so
            // `x :== J(1, 1, x)` with unset `x` raises `r(3499)` before `TouchLocal(x)`.
            let m_reg = self.compile_operand_snapshot(m_expr);
            let r_reg = self.compile_fused_builtin_arg(&j_args[0]);
            let c_reg = self.compile_fused_builtin_arg(&j_args[1]);
            let v_reg = self.compile_fused_builtin_arg(&j_args[2]);
            self.emit(BcOp::LoadVoid { dst: fallback });
            (r_reg, c_reg, v_reg, m_reg)
        };

        self.emit(BcOp::FusedTileCompare {
            dst,
            r: r_reg,
            c: c_reg,
            v: v_reg,
            m: m_reg,
            fallback,
            cmp_op,
            j_is_lhs,
            wrap_mean: mean_outer.is_some(),
            consume_r: false,
            consume_c: false,
            consume_v: false,
            consume_m: false,
        });
        let j_done = self.emit(BcOp::Jump { target: 0 });

        let unfused_pc = self.pc();
        if let Some(jm) = j_unfused_mean {
            self.patch_jump(jm, unfused_pc);
        }
        self.patch_jump(j_unfused_j, unfused_pc);
        let prev = self.allow_fusion;
        self.allow_fusion = false;
        if let Some((outer_callee, outer_args, _)) = mean_outer {
            self.compile_call(outer_callee, outer_args, Some(dst));
        } else {
            // Reconstruct the exact unfused `J(r,c,v) :<cmp> M` or `M :<cmp> J(r,c,v)`.
            if j_is_lhs {
                let j_tmp = self.alloc_temp();
                let j_ident = Expr::new(ExprKind::Ident(j_name.to_string()), j_args[0].span);
                self.compile_call(&j_ident, j_args, Some(j_tmp));
                let m_r = self.compile_expr_operand(m_expr);
                self.emit(BcOp::Binary {
                    dst,
                    op: cmp_op,
                    lhs: j_tmp,
                    rhs: m_r,
                    consume_lhs: false,
                    consume_rhs: false,
                });
            } else {
                // Always snapshot bare-local `m_expr` before calling potentially-shadowed `J(...)`
                // so `x :== J(x, 1, 1)` reads pre-call `x` even if user `J` mutates `x`.
                let m_r = self.compile_operand_snapshot(m_expr);
                let j_tmp = self.alloc_temp();
                let j_ident = Expr::new(ExprKind::Ident(j_name.to_string()), j_args[0].span);
                self.compile_call(&j_ident, j_args, Some(j_tmp));
                self.emit(BcOp::Binary {
                    dst,
                    op: cmp_op,
                    lhs: m_r,
                    rhs: j_tmp,
                    consume_lhs: false,
                    consume_rhs: false,
                });
            }
        }
        self.allow_fusion = prev;
        let done_pc = self.pc();
        self.patch_jump(j_done, done_pc);
        true
    }

    /// Evaluate expression `e` into concrete register `dst`.
    fn compile_expr_into(&mut self, e: &Expr, dst: u16) {
        match &e.kind {
            ExprKind::Real(n) => {
                let k = self.intern_real(MataReal::new(n.value));
                self.emit(BcOp::LoadReal { dst, k });
            }
            ExprKind::Imaginary(n) => {
                let k = self.intern_imag(n.value);
                self.emit(BcOp::LoadImag { dst, k });
            }
            ExprKind::Missing(tag) => {
                let k = self.intern_real(MataReal::missing(*tag));
                self.emit(BcOp::LoadReal { dst, k });
            }
            ExprKind::String { value, .. } => {
                let k = self.intern_string(value);
                self.emit(BcOp::LoadString { dst, k });
            }
            ExprKind::Null => {
                self.emit(BcOp::LoadNull { dst });
            }
            ExprKind::Ident(name) => {
                if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::GetFieldLocal {
                        dst,
                        local: this_local,
                        field_idx,
                        ic_idx,
                    });
                } else {
                    let local = self.resolve_local(name);
                    self.emit(BcOp::LoadLocal { dst, local });
                }
            }
            ExprKind::FuncAddr(id) => {
                let name_idx = self.intern_callee(&id.name);
                self.emit(BcOp::LoadFuncAddr { dst, name_idx });
            }
            ExprKind::Unary { op, operand } => match op {
                UnaryOp::Void => {
                    self.compile_discard_expr(operand);
                    self.emit(BcOp::LoadVoid { dst });
                }
                UnaryOp::Plus => {
                    self.compile_expr_into(operand, dst);
                }
                UnaryOp::Transpose => {
                    if let ExprKind::Ident(name) = &operand.kind
                        && !self.is_bare_this_field(name)
                    {
                        let local = self.resolve_local(name);
                        self.emit(BcOp::TransposeLocal { dst, local });
                    } else {
                        let src = self.compile_expr_operand(operand);
                        self.emit(BcOp::Unary {
                            dst,
                            op: UnaryOp::Transpose,
                            src,
                            consume_src: false,
                        });
                    }
                }
                UnaryOp::AddrOf => match &operand.kind {
                    ExprKind::Ident(name) => {
                        if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                            self.emit(BcOp::EolPushLocal {
                                local: this_local,
                                create_if_uninit: false,
                            });
                            let ic_idx = self.alloc_field_ic();
                            self.emit(BcOp::EolStepField {
                                field_idx,
                                ic_idx,
                                arrow: false,
                            });
                            self.emit(BcOp::AddrOfExprOrLoc { dst });
                        } else {
                            let local = self.resolve_local(name);
                            self.emit(BcOp::AddrOfLocal { dst, local });
                        }
                    }
                    ExprKind::Member { .. } | ExprKind::Index { .. } => {
                        self.compile_expr_or_loc(operand);
                        self.emit(BcOp::AddrOfExprOrLoc { dst });
                    }
                    _ => {
                        let src = self.compile_expr_operand(operand);
                        self.emit(BcOp::AddrOfTemp {
                            dst,
                            src,
                            consume_src: false,
                        });
                    }
                },
                _ => {
                    let src = self.compile_expr_operand(operand);
                    self.emit(BcOp::Unary {
                        dst,
                        op: *op,
                        src,
                        consume_src: false,
                    });
                }
            },
            ExprKind::IncDec { op, target } => match &target.kind {
                LvalueKind::Var(name) if !self.is_bare_this_field(name) => {
                    let local = self.resolve_local(name);
                    self.emit(BcOp::IncDecLocal {
                        dst: Some(dst),
                        local,
                        op: *op,
                    });
                }
                _ => {
                    self.compile_place_rmw(target);
                    self.emit(BcOp::PlaceIncDecPop {
                        dst: Some(dst),
                        op: *op,
                    });
                }
            },
            ExprKind::Binary { op, lhs, rhs } => {
                if self.try_compile_fused_binary(*op, lhs, rhs, dst) {
                    return;
                }
                self.compile_binary_unfused(*op, lhs, rhs, dst);
            }
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let cr = self.compile_expr_operand(cond);
                let j_false = self.emit(BcOp::JumpIfFalse {
                    cond: cr,
                    consume_cond: false,
                    target: 0,
                });
                self.compile_expr_into(then_expr, dst);
                let j_end = self.emit(BcOp::Jump { target: 0 });
                let else_pc = self.pc();
                self.patch_jump(j_false, else_pc);
                self.compile_expr_into(else_expr, dst);
                let end_pc = self.pc();
                self.patch_jump(j_end, end_pc);
            }
            ExprKind::Assign { op, target, value } => match &target.kind {
                LvalueKind::Var(name) => {
                    if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                        if op.binary_op().is_none() {
                            let rhs = self.compile_expr_operand(value);
                            let ic_idx = self.alloc_field_ic();
                            self.emit(BcOp::SetFieldLocal {
                                local: this_local,
                                field_idx,
                                ic_idx,
                                src: rhs,
                                consume_src: false,
                                expr_dst: Some(dst),
                                is_stored: is_stored(value),
                            });
                        } else {
                            self.compile_assign_general(target, *op, value, Some(dst), false);
                        }
                    } else {
                        let local = self.resolve_local(name);
                        self.compile_assign_local(local, *op, value, Some(dst));
                    }
                }
                _ => {
                    self.compile_assign_general(target, *op, value, Some(dst), false);
                }
            },
            ExprKind::Call { callee, args } => {
                if self.try_compile_fused_call(callee, args, dst) {
                    return;
                }
                self.compile_call(callee, args, Some(dst));
            }
            ExprKind::Index { base, subscript } => match &base.kind {
                ExprKind::Ident(name) => {
                    if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                        let ic_idx = self.alloc_field_ic();
                        self.emit(BcOp::PushFieldLocalShape {
                            local: this_local,
                            field_idx,
                            ic_idx,
                        });
                        self.compile_subscript_onto_stack(subscript);
                        self.emit(BcOp::GetFieldElemLocal {
                            dst,
                            local: this_local,
                            field_idx,
                            ic_idx,
                        });
                    } else {
                        let local = self.resolve_local(name);
                        self.emit(BcOp::PushLocalShape { local });
                        self.compile_subscript_onto_stack(subscript);
                        self.emit(BcOp::IndexLocalRead { dst, local });
                    }
                }
                ExprKind::Member {
                    base: sbase,
                    field,
                    arrow: false,
                } if matches!(&sbase.kind, ExprKind::Ident(n) if !self.is_bare_this_field(n))
                    && is_pure_subscript(subscript) =>
                {
                    let ExprKind::Ident(name) = &sbase.kind else {
                        unreachable!()
                    };
                    let local = self.resolve_local(name);
                    let field_idx = self.intern_field(&field.name);
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::PushFieldLocalShape {
                        local,
                        field_idx,
                        ic_idx,
                    });
                    self.compile_subscript_onto_stack(subscript);
                    self.emit(BcOp::GetFieldElemLocal {
                        dst,
                        local,
                        field_idx,
                        ic_idx,
                    });
                }
                _ => {
                    if matches!(
                        base.kind,
                        ExprKind::Member { .. }
                            | ExprKind::Unary {
                                op: UnaryOp::Deref,
                                ..
                            }
                    ) {
                        self.compile_expr_or_loc(base);
                    } else {
                        let b = self.compile_expr_operand(base);
                        self.emit(BcOp::EolPushReg {
                            src: b,
                            consume_src: false,
                        });
                    }
                    self.emit(BcOp::EolPushShape);
                    self.compile_subscript_onto_stack(subscript);
                    self.emit(BcOp::EolReadIndex { dst });
                }
            },
            ExprKind::Submatrix { base, range } => {
                if let ExprKind::Ident(name) = &base.kind
                    && !self.is_bare_this_field(name)
                {
                    let local = self.resolve_local(name);
                    let r = self.compile_range(range);
                    self.emit(BcOp::SubmatrixLocalRead {
                        dst,
                        local,
                        range: r,
                        consume_range: false,
                    });
                } else {
                    if matches!(
                        base.kind,
                        ExprKind::Member { .. }
                            | ExprKind::Unary {
                                op: UnaryOp::Deref,
                                ..
                            }
                    ) || matches!(&base.kind, ExprKind::Ident(n) if self.is_bare_this_field(n))
                    {
                        self.compile_expr_or_loc(base);
                    } else {
                        let b = self.compile_expr_operand(base);
                        self.emit(BcOp::EolPushReg {
                            src: b,
                            consume_src: false,
                        });
                    }
                    let r = self.compile_range(range);
                    self.emit(BcOp::EolReadSubmatrix {
                        dst,
                        range: r,
                        consume_range: false,
                    });
                }
            }
            ExprKind::Member { base, field, arrow } => {
                if !*arrow
                    && let ExprKind::Ident(name) = &base.kind
                    && !self.is_bare_this_field(name)
                {
                    let local = self.resolve_local(name);
                    let field_idx = self.intern_field(&field.name);
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::GetFieldLocal {
                        dst,
                        local,
                        field_idx,
                        ic_idx,
                    });
                } else {
                    self.compile_expr_or_loc(e);
                    self.emit(BcOp::EolToReg { dst });
                }
            }
        }
    }

    fn compile_subscript_onto_stack(&mut self, sub: &Subscript) {
        match sub {
            Subscript::Single(i) => {
                self.emit(BcOp::RequireVectorShape);
                self.compile_dim_sel(i, 2);
            }
            Subscript::Pair(r, c) => {
                if r.is_missing_dot() {
                    self.emit(BcOp::DimSelAll);
                } else {
                    self.compile_dim_sel(r, 0);
                }
                if c.is_missing_dot() {
                    self.emit(BcOp::DimSelAll);
                } else {
                    self.compile_dim_sel(c, 1);
                }
            }
        }
    }

    fn compile_dim_sel(&mut self, e: &Expr, axis: u8) {
        if let ExprKind::Binary {
            op: op @ (BinaryOp::RowRange | BinaryOp::ColRange),
            lhs,
            rhs,
        } = &e.kind
        {
            let lhs_reg = if let ExprKind::Ident(name) = &lhs.kind
                && !self.is_bare_this_field(name)
            {
                let local = self.resolve_local(name);
                if is_pure_leaf(rhs) {
                    local
                } else {
                    let tmp = self.alloc_temp();
                    self.emit(BcOp::LoadLocal { dst: tmp, local });
                    tmp
                }
            } else {
                self.compile_expr_operand(lhs)
            };
            let rhs_reg = self.compile_expr_operand(rhs);
            self.emit(BcOp::DimSelRange {
                lhs: lhs_reg,
                rhs: rhs_reg,
                consume_lhs: false,
                consume_rhs: false,
                col_range: *op == BinaryOp::ColRange,
                axis,
            });
            return;
        }
        let reg = self.compile_expr_operand(e);
        self.emit(BcOp::DimSelReg {
            reg,
            consume_reg: false,
            axis,
        });
    }

    fn compile_expr_or_loc(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Ident(name) => {
                if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                    self.emit(BcOp::EolPushLocal {
                        local: this_local,
                        create_if_uninit: false,
                    });
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::EolStepField {
                        field_idx,
                        ic_idx,
                        arrow: false,
                    });
                } else {
                    let local = self.resolve_local(name);
                    self.emit(BcOp::EolPushLocal {
                        local,
                        create_if_uninit: false,
                    });
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let ptr_reg = self.compile_expr_operand(operand);
                self.emit(BcOp::EolPushDeref {
                    ptr_reg,
                    consume_ptr: false,
                });
            }
            ExprKind::Member { base, field, arrow } => {
                let field_idx = self.intern_field(&field.name);
                if *arrow {
                    let ptr_reg = self.compile_expr_operand(base);
                    self.emit(BcOp::EolPushDeref {
                        ptr_reg,
                        consume_ptr: false,
                    });
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::EolStepField {
                        field_idx,
                        ic_idx,
                        arrow: true,
                    });
                } else {
                    self.compile_expr_or_loc(base);
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::EolStepField {
                        field_idx,
                        ic_idx,
                        arrow: false,
                    });
                }
            }
            ExprKind::Index { base, subscript } => {
                self.compile_expr_or_loc(base);
                self.emit(BcOp::EolPushShape);
                self.compile_subscript_onto_stack(subscript);
                self.emit(BcOp::EolStepIndex);
            }
            _ => {
                let src = self.compile_expr_operand(e);
                self.emit(BcOp::EolPushReg {
                    src,
                    consume_src: false,
                });
            }
        }
    }

    fn compile_place_rmw(&mut self, lv: &Lvalue) {
        if let LvalueKind::Var(name) = &lv.kind {
            if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                self.emit(BcOp::PlacePushLocal {
                    local: this_local,
                    create_if_uninit: false,
                });
                let ic_idx = self.alloc_field_ic();
                self.emit(BcOp::PlaceStepField { field_idx, ic_idx });
            } else {
                let local = self.resolve_local(name);
                self.emit(BcOp::PlacePushLocal {
                    local,
                    create_if_uninit: false,
                });
            }
            return;
        }
        self.compile_place_write(lv);
    }

    fn compile_place_write(&mut self, lv: &Lvalue) {
        match &lv.kind {
            LvalueKind::Var(name) => {
                if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                    self.emit(BcOp::PlacePushLocal {
                        local: this_local,
                        create_if_uninit: false,
                    });
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::PlaceStepField { field_idx, ic_idx });
                } else {
                    let local = self.resolve_local(name);
                    self.emit(BcOp::PlacePushLocal {
                        local,
                        create_if_uninit: true,
                    });
                }
            }
            LvalueKind::Deref(ptr) => {
                let ptr_reg = self.compile_expr_operand(ptr);
                self.emit(BcOp::PlacePushDeref {
                    ptr_reg,
                    consume_ptr: false,
                });
            }
            LvalueKind::Arrow { pointer, field } => {
                let ptr_reg = self.compile_expr_operand(pointer);
                let field_idx = self.intern_field(&field.name);
                let ic_idx = self.alloc_field_ic();
                self.emit(BcOp::PlacePushArrow {
                    ptr_reg,
                    consume_ptr: false,
                    field_idx,
                    ic_idx,
                });
            }
            LvalueKind::Field { base, field } => {
                self.compile_place_write(base);
                let field_idx = self.intern_field(&field.name);
                let ic_idx = self.alloc_field_ic();
                self.emit(BcOp::PlaceStepField { field_idx, ic_idx });
            }
            LvalueKind::Index { base, subscript } => {
                self.compile_place_write(base);
                self.emit(BcOp::PlacePushShape);
                self.compile_subscript_onto_stack(subscript);
                self.emit(BcOp::PlaceStepIndex);
            }
            LvalueKind::Submatrix { base, range } => {
                self.compile_place_write(base);
                let r = self.compile_range(range);
                self.emit(BcOp::PlaceStepSubmatrix {
                    range: r,
                    consume_range: false,
                });
            }
            LvalueKind::Expr(e) => match &e.kind {
                ExprKind::Assign { op, target, value } => match &target.kind {
                    LvalueKind::Var(name) if !self.is_bare_this_field(name) => {
                        let local = self.resolve_local(name);
                        self.compile_assign_local(local, *op, value, None);
                        self.emit(BcOp::PlacePushLocal {
                            local,
                            create_if_uninit: true,
                        });
                    }
                    _ => {
                        self.compile_assign_general(target, *op, value, None, true);
                    }
                },
                _ => {
                    self.compile_discard_expr(e);
                    self.emit(BcOp::NotAssignable);
                }
            },
        }
    }

    fn compile_call(&mut self, callee: &Expr, args: &[Expr], dst: Option<u16>) {
        let Ok(argc) = u16::try_from(args.len()) else {
            self.overflow = true;
            return;
        };
        match &callee.kind {
            ExprKind::Ident(name) => {
                let callee_idx = self.intern_callee(name);
                let has_member_arg = any_branch(args, &|a| {
                    matches!(
                        a.kind,
                        ExprKind::Member { .. }
                            | ExprKind::Unary {
                                op: UnaryOp::Deref,
                                ..
                            }
                    ) || matches!(&a.kind, ExprKind::Ident(n) if self.is_bare_this_field(n))
                        || matches!(
                            &a.kind,
                            ExprKind::Assign { target, .. }
                                if matches!(&target.kind, LvalueKind::Var(n) if self.is_bare_this_field(n))
                        )
                });
                self.emit(BcOp::CallDirectBegin {
                    callee_idx,
                    argc,
                    has_member_arg,
                    args_only_read: args.iter().all(only_reads),
                });
            }
            ExprKind::Member { base, field, arrow } => {
                let field_idx = self.intern_field(&field.name);
                let is_super = !*arrow
                    && self.this_local.is_some()
                    && matches!(&base.kind, ExprKind::Ident(b) if b == "super");
                if is_super {
                    let tl = self.this_local.expect("checked above");
                    self.emit(BcOp::EolPushLocal {
                        local: tl,
                        create_if_uninit: false,
                    });
                    let call_pc = self.pc();
                    self.method_call_sites
                        .push((call_pc, BcMethodCallInfo::Super));
                    self.emit(BcOp::CallMethodBegin { field_idx, argc });
                } else {
                    if *arrow {
                        let ptr_reg = self.compile_expr_operand(base);
                        self.emit(BcOp::EolPushDeref {
                            ptr_reg,
                            consume_ptr: false,
                        });
                    } else {
                        self.compile_expr_or_loc(base);
                    }
                    let call_pc = self.pc();
                    if self.this_local.is_some() || self.has_class_types || self.has_struct_types {
                        match extract_static_nominal_chain(base, self.method_ctx) {
                            Ok(Some((root, steps))) if steps.is_empty() => {
                                self.method_call_sites.push((
                                    call_pc,
                                    BcMethodCallInfo::StaticIdent {
                                        ident: root,
                                        arrow: *arrow,
                                    },
                                ));
                            }
                            Ok(Some((root, steps))) => {
                                self.method_call_sites.push((
                                    call_pc,
                                    BcMethodCallInfo::StaticChain {
                                        root,
                                        steps: steps.into_boxed_slice(),
                                        arrow: *arrow,
                                    },
                                ));
                            }
                            Ok(None) | Err(()) => {
                                if *arrow {
                                    self.method_call_sites
                                        .push((call_pc, BcMethodCallInfo::Arrow));
                                }
                            }
                        }
                    } else if *arrow {
                        self.method_call_sites
                            .push((call_pc, BcMethodCallInfo::Arrow));
                    }
                    self.emit(BcOp::CallMethodBegin { field_idx, argc });
                }
            }
            _ => {
                let fp_reg = self.compile_expr_operand(callee);
                self.emit(BcOp::CallIndirectBegin {
                    fp_reg,
                    consume_fp: false,
                    argc,
                });
            }
        }

        let mut pushed_locals: Vec<u16> = Vec::new();
        for a in args {
            self.compile_arg(a, &mut pushed_locals);
        }
        let Ok(local_uses_start) = u32::try_from(self.call_local_uses.len()) else {
            self.overflow = true;
            return;
        };
        let Ok(local_uses_len) = u16::try_from(pushed_locals.len()) else {
            self.overflow = true;
            return;
        };
        self.call_local_uses.extend_from_slice(&pushed_locals);
        self.emit(BcOp::CallExec {
            dst,
            local_uses_start,
            local_uses_len,
        });
    }

    fn compile_arg(&mut self, a: &Expr, pushed_locals: &mut Vec<u16>) {
        let is_place = |e: &Expr| {
            matches!(
                e.kind,
                ExprKind::Ident(_)
                    | ExprKind::Assign { .. }
                    | ExprKind::Member { .. }
                    | ExprKind::Unary {
                        op: UnaryOp::Deref,
                        ..
                    }
            )
        };
        match &a.kind {
            // Black-box Stata 19.5: `f(c ? a : b)` passes `a` or `b` by reference
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } if any_branch(std::slice::from_ref(a), &is_place) => {
                let cond = self.compile_expr_operand(cond);
                let j_false = self.emit(BcOp::JumpIfFalse {
                    cond,
                    consume_cond: false,
                    target: 0,
                });
                self.compile_arg(then_expr, pushed_locals);
                let j_end = self.emit(BcOp::Jump { target: 0 });
                let else_pc = self.pc();
                self.patch_jump(j_false, else_pc);
                self.compile_arg(else_expr, pushed_locals);
                let end_pc = self.pc();
                self.patch_jump(j_end, end_pc);
            }
            ExprKind::Ident(name) => {
                if self.is_bare_this_field(name) {
                    self.compile_expr_or_loc(a);
                    self.emit(BcOp::CallPushEol);
                } else {
                    let local = self.resolve_local(name);
                    pushed_locals.push(local);
                    self.emit(BcOp::CallPushLocal { local });
                }
            }
            ExprKind::Assign { op, target, value } if matches!(target.kind, LvalueKind::Var(_)) => {
                let LvalueKind::Var(name) = &target.kind else {
                    unreachable!()
                };
                if let Some((this_local, field_idx)) = self.bare_this_field(name) {
                    if op.binary_op().is_none() {
                        let rhs = self.compile_expr_operand(value);
                        let ic_idx = self.alloc_field_ic();
                        self.emit(BcOp::SetFieldLocal {
                            local: this_local,
                            field_idx,
                            ic_idx,
                            src: rhs,
                            consume_src: false,
                            expr_dst: None,
                            is_stored: is_stored(value),
                        });
                    } else {
                        self.compile_assign_general(target, *op, value, None, false);
                    }
                    self.emit(BcOp::EolPushLocal {
                        local: this_local,
                        create_if_uninit: false,
                    });
                    let ic_idx = self.alloc_field_ic();
                    self.emit(BcOp::EolStepField {
                        field_idx,
                        ic_idx,
                        arrow: false,
                    });
                    self.emit(BcOp::CallPushEol);
                } else {
                    let local = self.resolve_local(name);
                    self.compile_assign_local(local, *op, value, None);
                    pushed_locals.push(local);
                    self.emit(BcOp::CallPushLocal { local });
                }
            }
            ExprKind::Member { .. }
            | ExprKind::Unary {
                op: UnaryOp::Deref, ..
            } => {
                self.compile_expr_or_loc(a);
                self.emit(BcOp::CallPushEol);
            }
            _ => {
                let mut src = self.compile_expr_operand(a);
                // Ensure temp args never lazily point to a named local register that a
                // subsequent argument expression could overwrite before `CallExec`!
                if src < self.num_locals {
                    let tmp = self.alloc_temp();
                    self.emit(BcOp::LoadLocal {
                        dst: tmp,
                        local: src,
                    });
                    src = tmp;
                }
                self.emit(BcOp::CallPushTemp {
                    src,
                    consume_src: false,
                });
            }
        }
    }
}

/// Whether `f` holds for one of the arguments, where `c ? a : b` stands for both `a` and `b`.
fn any_branch(args: &[Expr], f: &dyn Fn(&Expr) -> bool) -> bool {
    args.iter().any(|a| match &a.kind {
        ExprKind::Ternary {
            then_expr,
            else_expr,
            ..
        } => [then_expr, else_expr]
            .iter()
            .any(|e| any_branch(std::slice::from_ref(&***e), f)),
        _ => f(a),
    })
}

/// Whether evaluating `e` changes nothing at all: names, literals, members, cells and operators.
fn only_reads(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Member { base, .. } => only_reads(base),
        ExprKind::Unary { op, operand } => {
            !matches!(op, UnaryOp::AddrOf | UnaryOp::Void) && only_reads(operand)
        }
        ExprKind::Binary { lhs, rhs, .. } => only_reads(lhs) && only_reads(rhs),
        ExprKind::Index { base, subscript } => {
            only_reads(base)
                && match subscript {
                    Subscript::Single(i) => only_reads(i),
                    Subscript::Pair(i, j) => only_reads(i) && only_reads(j),
                }
        }
        _ => is_pure_leaf(e),
    }
}

/// Whether evaluating `e` cannot mutate any local variable or cause side effects.
fn is_pure_leaf(e: &Expr) -> bool {
    matches!(
        e.kind,
        ExprKind::Real(_)
            | ExprKind::Imaginary(_)
            | ExprKind::Missing(_)
            | ExprKind::String { .. }
            | ExprKind::Null
            | ExprKind::Ident(_)
    )
}

fn is_pure_dim_expr(e: &Expr) -> bool {
    if is_pure_leaf(e) {
        return true;
    }
    matches!(
        &e.kind,
        ExprKind::Binary {
            op: BinaryOp::RowRange | BinaryOp::ColRange,
            lhs,
            rhs,
        } if is_pure_leaf(lhs) && is_pure_leaf(rhs)
    )
}

fn is_pure_subscript(sub: &Subscript) -> bool {
    match sub {
        Subscript::Single(e) => is_pure_dim_expr(e),
        Subscript::Pair(r, c) => {
            (r.is_missing_dot() || is_pure_dim_expr(r))
                && (c.is_missing_dot() || is_pure_dim_expr(c))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Pass 3: Backward fixed-point CFG liveness & consume-flag annotation
// ---------------------------------------------------------------------------------------------

/// Maximum `u64` words per flat liveness bitset table (2 MiB per table, 8 MiB across all 4).
/// Pathologically huge functions exceeding this budget (or hitting OOM under memory limits)
/// gracefully skip liveness annotation, leaving `consume_* = false` (100% sound).
const MAX_LIVENESS_TABLE_WORDS: usize = 262_144;

/// Marks the last use of every register. `wanted` lists instructions, usually the first ones after
/// a loop, with a local that is still needed there, even if the function sets it again later.
fn run_liveness_pass(
    func: &mut BytecodeFunc,
    wanted: &[(u32, u16)],
) -> Option<HashMap<u32, Vec<u16>>> {
    let n_ops = func.ops.len();
    let n_regs = func.num_regs as usize;
    if n_ops == 0 || n_regs == 0 {
        return Some(HashMap::new());
    }

    // Identify basic-block leaders using fallible allocations so memory-limited runs never abort.
    let Ok(mut is_leader) = crate::value::alloc_filled(1, n_ops, false) else {
        return None;
    };
    is_leader[0] = true;
    for &(pc, _) in wanted {
        if let Some(lead) = is_leader.get_mut(pc as usize) {
            *lead = true;
        }
    }
    for (pc, op) in func.ops.iter().enumerate() {
        match *op {
            BcOp::Jump { target } | BcOp::JumpBack { target } => {
                if (target as usize) < n_ops {
                    is_leader[target as usize] = true;
                }
                if pc + 1 < n_ops {
                    is_leader[pc + 1] = true;
                }
            }
            BcOp::JumpIfFalse { target, .. } | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                if (target as usize) < n_ops {
                    is_leader[target as usize] = true;
                }
                if pc + 1 < n_ops {
                    is_leader[pc + 1] = true;
                }
            }
            BcOp::Return { .. }
            | BcOp::UnresolvedGoto { .. }
            | BcOp::BreakOutsideLoop
            | BcOp::ContinueOutsideLoop => {
                if pc + 1 < n_ops {
                    is_leader[pc + 1] = true;
                }
            }
            _ => {}
        }
    }

    let n_bb = is_leader.iter().filter(|&&b| b).count();
    let words = n_regs.div_ceil(64);
    let total_words = n_bb.checked_mul(words)?;
    if total_words > MAX_LIVENESS_TABLE_WORDS {
        return None;
    }

    let Ok(mut block_starts) = crate::value::alloc_elements::<usize>(1, n_bb) else {
        return None;
    };
    let Ok(mut pc_to_bb) = crate::value::alloc_filled(1, n_ops, 0usize) else {
        return None;
    };
    for (pc, &lead) in is_leader.iter().enumerate() {
        if lead {
            block_starts.push(pc);
        }
        pc_to_bb[pc] = block_starts.len() - 1;
    }
    drop(is_leader);

    let Ok(mut bb_use) = crate::value::alloc_filled(1, total_words, 0u64) else {
        return None;
    };
    let Ok(mut bb_def) = crate::value::alloc_filled(1, total_words, 0u64) else {
        return None;
    };
    // Each basic block has at most 2 CFG successors; store flat `(s0, s1, len)` with zero per-BB Vecs.
    let Ok(mut bb_succs) = crate::value::alloc_filled(1, n_bb, (0usize, 0usize, 0u8)) else {
        return None;
    };

    for bb in 0..n_bb {
        let start = block_starts[bb];
        let end = if bb + 1 < n_bb {
            block_starts[bb + 1]
        } else {
            n_ops
        };
        let row_base = bb * words;
        for pc in start..end {
            let mut uses = [0u16; 5];
            let mut n_use = 0usize;
            let mut defs = [0u16; 2];
            let mut n_def = 0usize;
            op_use_def(&func.ops[pc], &mut uses, &mut n_use, &mut defs, &mut n_def);
            if let BcOp::CallExec {
                local_uses_start,
                local_uses_len,
                ..
            } = func.ops[pc]
            {
                let s = local_uses_start as usize;
                let e = s + local_uses_len as usize;
                for &r in &func.call_local_uses[s..e] {
                    let ri = r as usize;
                    if (bb_def[row_base + ri / 64] & (1u64 << (ri % 64))) == 0 {
                        bb_use[row_base + ri / 64] |= 1u64 << (ri % 64);
                    }
                }
            }
            for &r in &uses[..n_use] {
                let ri = r as usize;
                if (bb_def[row_base + ri / 64] & (1u64 << (ri % 64))) == 0 {
                    bb_use[row_base + ri / 64] |= 1u64 << (ri % 64);
                }
            }
            for &r in &defs[..n_def] {
                let ri = r as usize;
                bb_def[row_base + ri / 64] |= 1u64 << (ri % 64);
            }
        }
        let last_pc = end - 1;
        match func.ops[last_pc] {
            BcOp::Jump { target } | BcOp::JumpBack { target } => {
                if (target as usize) < n_ops {
                    bb_succs[bb] = (pc_to_bb[target as usize], 0, 1);
                }
            }
            BcOp::JumpIfFalse { target, .. } | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                let mut s0 = 0usize;
                let mut s1 = 0usize;
                let mut len = 0u8;
                if (target as usize) < n_ops {
                    s0 = pc_to_bb[target as usize];
                    len = 1;
                }
                if end < n_ops {
                    if len == 0 {
                        s0 = pc_to_bb[end];
                    } else {
                        s1 = pc_to_bb[end];
                    }
                    len += 1;
                }
                bb_succs[bb] = (s0, s1, len);
            }
            BcOp::Return { .. }
            | BcOp::UnresolvedGoto { .. }
            | BcOp::BreakOutsideLoop
            | BcOp::ContinueOutsideLoop => {}
            _ => {
                if end < n_ops {
                    bb_succs[bb] = (pc_to_bb[end], 0, 1);
                }
            }
        }
    }
    let Ok(mut at_end) = crate::value::alloc_filled(1, words, 0u64) else {
        return None;
    };
    for &(pc, local) in wanted {
        let (word, bit) = (usize::from(local) / 64, 1u64 << (local % 64));
        match pc_to_bb.get(pc as usize) {
            Some(bb) => bb_use[bb * words + word] |= bit,
            None => at_end[word] |= bit,
        }
    }
    drop(pc_to_bb);

    // Fixed-point backward liveness over basic blocks.
    let Ok(mut live_in) = crate::value::alloc_filled(1, total_words, 0u64) else {
        return None;
    };
    let Ok(mut live_out) = crate::value::alloc_filled(1, total_words, 0u64) else {
        return None;
    };
    let mut changed = true;
    while changed {
        changed = false;
        for bb in (0..n_bb).rev() {
            let row_base = bb * words;
            let (s0, s1, n_s) = bb_succs[bb];
            for w in 0..words {
                let mut out_w = if n_s == 0 { at_end[w] } else { 0 };
                if n_s >= 1 {
                    out_w |= live_in[s0 * words + w];
                }
                if n_s >= 2 {
                    out_w |= live_in[s1 * words + w];
                }
                let in_w = bb_use[row_base + w] | (out_w & !bb_def[row_base + w]);
                if out_w != live_out[row_base + w] || in_w != live_in[row_base + w] {
                    live_out[row_base + w] = out_w;
                    live_in[row_base + w] = in_w;
                    changed = true;
                }
            }
        }
    }

    // Walk each basic block backwards to set `consume_*` flags on dead sources.
    // Rule: temps (`r >= num_locals`) may always be consumed at last use; named locals
    // (`r < num_locals`) may be consumed ONLY when `!func.has_goto` and strictly dead after the
    // instruction (and for Binary/AssignLocalCompound, never when `lhs == rhs`).
    let num_locals = func.num_locals;
    let allow_local_consume = !func.has_goto;
    let can_consume = |r: u16, live_after: &[u64]| -> bool {
        if r < num_locals && !allow_local_consume {
            return false;
        }
        let ri = r as usize;
        (live_after[ri / 64] & (1u64 << (ri % 64))) == 0
    };

    let Ok(mut live) = crate::value::alloc_filled(1, words, 0u64) else {
        return None;
    };
    // Capture live locals at every `For` loop's `exit_pc` for parallel-loop analysis
    // using fallible reservations so pathological functions degrade cleanly on OOM.
    let mut wanted_exits: HashMap<u32, Vec<u16>> = HashMap::new();
    let n_for_loops = func
        .loops
        .iter()
        .filter(|lm| lm.kind == BcLoopKind::For)
        .count();
    if wanted_exits.try_reserve(n_for_loops).is_err() {
        return None;
    }
    for lm in &func.loops {
        if lm.kind == BcLoopKind::For {
            wanted_exits.entry(lm.exit_pc).or_default();
        }
    }
    for bb in 0..n_bb {
        let start = block_starts[bb];
        let end = if bb + 1 < n_bb {
            block_starts[bb + 1]
        } else {
            n_ops
        };
        let row_base = bb * words;
        live.copy_from_slice(&live_out[row_base..row_base + words]);
        for pc in (start..end).rev() {
            match &mut func.ops[pc] {
                BcOp::Unary {
                    src, consume_src, ..
                }
                | BcOp::AddrOfTemp {
                    src, consume_src, ..
                }
                | BcOp::EolPushReg {
                    src, consume_src, ..
                }
                | BcOp::PlaceWritePop {
                    src, consume_src, ..
                }
                | BcOp::CallPushTemp {
                    src, consume_src, ..
                } => {
                    *consume_src = can_consume(*src, &live);
                }
                BcOp::StoreLocal {
                    local,
                    src,
                    consume_src,
                    ..
                } => {
                    if *src != *local {
                        *consume_src = can_consume(*src, &live);
                    }
                }
                BcOp::Binary {
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                    ..
                } => {
                    if *lhs != *rhs {
                        *consume_lhs = can_consume(*lhs, &live);
                        *consume_rhs = can_consume(*rhs, &live);
                    }
                }
                BcOp::AssignLocalCompound {
                    local,
                    cur,
                    rhs,
                    consume_cur,
                    consume_rhs,
                    ..
                } => {
                    if *cur != *rhs {
                        *consume_cur = if *cur == *local {
                            allow_local_consume
                        } else {
                            can_consume(*cur, &live)
                        };
                        *consume_rhs = can_consume(*rhs, &live);
                    }
                }
                BcOp::AssignIndexLocal {
                    local,
                    rhs,
                    consume_rhs,
                } => {
                    if *rhs != *local {
                        *consume_rhs = can_consume(*rhs, &live);
                    }
                }
                BcOp::DimSelReg {
                    reg, consume_reg, ..
                } => {
                    *consume_reg = can_consume(*reg, &live);
                }
                BcOp::DimSelRange {
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                    ..
                } => {
                    if *lhs != *rhs {
                        *consume_lhs = can_consume(*lhs, &live);
                        *consume_rhs = can_consume(*rhs, &live);
                    }
                }
                BcOp::SubmatrixLocalRead {
                    local,
                    range,
                    consume_range,
                    ..
                } => {
                    if *range != *local {
                        *consume_range = can_consume(*range, &live);
                    }
                }
                BcOp::EolReadSubmatrix {
                    range,
                    consume_range,
                    ..
                }
                | BcOp::PlaceStepSubmatrix {
                    range,
                    consume_range,
                    ..
                } => {
                    *consume_range = can_consume(*range, &live);
                }
                BcOp::EolPushDeref {
                    ptr_reg,
                    consume_ptr,
                }
                | BcOp::PlacePushDeref {
                    ptr_reg,
                    consume_ptr,
                }
                | BcOp::PlacePushArrow {
                    ptr_reg,
                    consume_ptr,
                    ..
                } => {
                    *consume_ptr = can_consume(*ptr_reg, &live);
                }
                BcOp::CallIndirectBegin {
                    fp_reg, consume_fp, ..
                } => {
                    *consume_fp = can_consume(*fp_reg, &live);
                }
                BcOp::JumpIfFalse {
                    cond, consume_cond, ..
                } => {
                    *consume_cond = can_consume(*cond, &live);
                }
                BcOp::SetFieldLocal {
                    local,
                    src,
                    consume_src,
                    ..
                } => {
                    if *src != *local {
                        *consume_src = can_consume(*src, &live);
                    }
                }
                BcOp::Return {
                    src: Some(src),
                    consume_src,
                } => {
                    *consume_src = can_consume(*src, &live);
                }
                BcOp::FusedTransposeReduce {
                    src, consume_src, ..
                } => {
                    *consume_src = can_consume(*src, &live);
                }
                BcOp::FusedTransposeMul {
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                    ..
                }
                | BcOp::FusedTransposeElem {
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                    ..
                }
                | BcOp::FusedColSumProd {
                    lhs,
                    rhs,
                    consume_lhs,
                    consume_rhs,
                    ..
                } => {
                    if *lhs != *rhs {
                        *consume_lhs = can_consume(*lhs, &live);
                        *consume_rhs = can_consume(*rhs, &live);
                    }
                }
                BcOp::FusedTileCompare {
                    r,
                    c,
                    v,
                    m,
                    consume_r,
                    consume_c,
                    consume_v,
                    consume_m,
                    ..
                } => {
                    *consume_r = *r != *c && *r != *v && *r != *m && can_consume(*r, &live);
                    *consume_c = *c != *r && *c != *v && *c != *m && can_consume(*c, &live);
                    *consume_v = *v != *r && *v != *c && *v != *m && can_consume(*v, &live);
                    *consume_m = *m != *r && *m != *c && *m != *v && can_consume(*m, &live);
                }
                BcOp::FusedSelectCompare {
                    x,
                    cmp_lhs,
                    cmp_rhs,
                    consume_x,
                    consume_lhs,
                    consume_rhs,
                    ..
                } => {
                    *consume_x = *x != *cmp_lhs && *x != *cmp_rhs && can_consume(*x, &live);
                    *consume_lhs =
                        *cmp_lhs != *x && *cmp_lhs != *cmp_rhs && can_consume(*cmp_lhs, &live);
                    *consume_rhs =
                        *cmp_rhs != *x && *cmp_rhs != *cmp_lhs && can_consume(*cmp_rhs, &live);
                }
                BcOp::FusedElemTernary {
                    a,
                    b,
                    c,
                    consume_a,
                    consume_b,
                    consume_c,
                    ..
                } => {
                    *consume_a = *a != *b && *a != *c && can_consume(*a, &live);
                    *consume_b = *b != *a && *b != *c && can_consume(*b, &live);
                    *consume_c = *c != *a && *c != *b && can_consume(*c, &live);
                }
                _ => {}
            }

            // Update `live` backwards across `func.ops[pc]`: `live = use | (live \ def)`.
            let mut uses = [0u16; 5];
            let mut n_use = 0usize;
            let mut defs = [0u16; 2];
            let mut n_def = 0usize;
            op_use_def(&func.ops[pc], &mut uses, &mut n_use, &mut defs, &mut n_def);
            for &r in &defs[..n_def] {
                let ri = r as usize;
                live[ri / 64] &= !(1u64 << (ri % 64));
            }
            for &r in &uses[..n_use] {
                let ri = r as usize;
                live[ri / 64] |= 1u64 << (ri % 64);
            }
            if let BcOp::CallExec {
                local_uses_start,
                local_uses_len,
                ..
            } = func.ops[pc]
            {
                let s = local_uses_start as usize;
                let e = s + local_uses_len as usize;
                for &r in &func.call_local_uses[s..e] {
                    let ri = r as usize;
                    live[ri / 64] |= 1u64 << (ri % 64);
                }
            }
            if let Some(out_locals) = wanted_exits.get_mut(&(pc as u32)) {
                out_locals.clear();
                let mut live_cnt = 0usize;
                for l in 0..num_locals {
                    let li = l as usize;
                    if (live[li / 64] & (1u64 << (li % 64))) != 0 {
                        live_cnt += 1;
                    }
                }
                if out_locals.try_reserve(live_cnt).is_err() {
                    return None;
                }
                for l in 0..num_locals {
                    let li = l as usize;
                    if (live[li / 64] & (1u64 << (li % 64))) != 0 {
                        out_locals.push(l);
                    }
                }
            }
        }
    }
    Some(wanted_exits)
}

/// Test-only helper to recompute live locals at every `For` loop's `exit_pc` on a compiled
/// [`BytecodeFunc`] for `parallel::diagnose_for_loop` unit tests.
#[cfg(test)]
pub(crate) fn compute_loop_exit_live_locals(func: &BytecodeFunc) -> Option<HashMap<u32, Vec<u16>>> {
    let mut copy = func.clone();
    run_liveness_pass(&mut copy, &[])
}

pub(crate) fn op_use_def(
    op: &BcOp,
    uses: &mut [u16; 5],
    n_use: &mut usize,
    defs: &mut [u16; 2],
    n_def: &mut usize,
) {
    let mut add_use = |r: u16| {
        uses[*n_use] = r;
        *n_use += 1;
    };
    let mut add_def = |r: u16| {
        defs[*n_def] = r;
        *n_def += 1;
    };
    match *op {
        BcOp::LoadReal { dst, .. }
        | BcOp::LoadImag { dst, .. }
        | BcOp::LoadString { dst, .. }
        | BcOp::LoadNull { dst }
        | BcOp::LoadVoid { dst }
        | BcOp::LoadFuncAddr { dst, .. }
        | BcOp::AddrOfExprOrLoc { dst }
        | BcOp::EolReadIndex { dst, .. }
        | BcOp::EolToReg { dst }
        | BcOp::PlaceReadTop { dst } => add_def(dst),
        BcOp::LoadLocal { dst, local } | BcOp::TransposeLocal { dst, local } => {
            add_use(local);
            add_def(dst);
        }
        BcOp::Unary { dst, src, .. } | BcOp::AddrOfTemp { dst, src, .. } => {
            add_use(src);
            add_def(dst);
        }
        BcOp::StoreLocal {
            local,
            src,
            expr_dst,
            ..
        } => {
            add_use(src);
            add_def(local);
            if let Some(d) = expr_dst {
                add_def(d);
            }
        }
        BcOp::CopyClass {
            value,
            from,
            target,
        } => {
            add_use(value);
            add_use(from);
            add_use(target);
            add_def(value);
        }
        BcOp::AddrOfLocal { dst, local } => {
            add_use(local);
            add_def(dst);
        }
        BcOp::Binary { dst, lhs, rhs, .. } => {
            add_use(lhs);
            add_use(rhs);
            add_def(dst);
        }
        BcOp::AssignLocalCompound {
            local,
            cur,
            rhs,
            expr_dst,
            ..
        } => {
            add_use(cur);
            add_use(rhs);
            add_def(local);
            if let Some(d) = expr_dst {
                add_def(d);
            }
        }
        BcOp::IncDecLocal { dst, local, .. } => {
            add_use(local);
            add_def(local);
            if let Some(d) = dst {
                add_def(d);
            }
        }
        BcOp::DimSelReg { reg, .. } => add_use(reg),
        BcOp::DimSelRange { lhs, rhs, .. } => {
            add_use(lhs);
            add_use(rhs);
        }
        BcOp::PushLocalShape { local }
        | BcOp::PushLocalShapeForAssign { local, .. }
        | BcOp::PushFieldLocalShape { local, .. }
        | BcOp::EolPushLocal { local, .. }
        | BcOp::PlacePushLocal { local, .. }
        | BcOp::CallPushLocal { local } => add_use(local),
        BcOp::IndexLocalRead { dst, local, .. }
        | BcOp::IndexLocalPeekRead { dst, local, .. }
        | BcOp::GetFieldLocal { dst, local, .. }
        | BcOp::GetFieldElemLocal { dst, local, .. } => {
            add_use(local);
            add_def(dst);
        }
        BcOp::SetFieldLocal {
            local,
            src,
            expr_dst,
            ..
        } => {
            add_use(local);
            add_use(src);
            if let Some(d) = expr_dst {
                add_def(d);
            }
        }
        BcOp::AssignIndexLocal { local, rhs, .. } => {
            add_use(local);
            add_use(rhs);
        }
        BcOp::SubmatrixLocalRead {
            dst, local, range, ..
        } => {
            add_use(local);
            add_use(range);
            add_def(dst);
        }
        BcOp::EolReadSubmatrix { dst, range, .. } => {
            add_use(range);
            add_def(dst);
        }
        BcOp::EolPushReg { src, .. } | BcOp::CallPushTemp { src, .. } => add_use(src),
        BcOp::EolPushDeref { ptr_reg, .. }
        | BcOp::PlacePushDeref { ptr_reg, .. }
        | BcOp::PlacePushArrow { ptr_reg, .. } => add_use(ptr_reg),
        BcOp::PlaceStepSubmatrix { range, .. } => add_use(range),
        BcOp::PlaceWritePop { src, expr_dst, .. } => {
            add_use(src);
            if let Some(d) = expr_dst {
                add_def(d);
            }
        }
        BcOp::PlaceIncDecPop { dst: Some(d), .. } | BcOp::CallExec { dst: Some(d), .. } => {
            add_def(d)
        }
        BcOp::CallIndirectBegin { fp_reg, .. } => add_use(fp_reg),
        BcOp::JumpIfFalse { cond, .. } => add_use(cond),
        BcOp::Return { src: Some(src), .. } | BcOp::Display { src } => add_use(src),
        BcOp::TouchLocal { local } => add_use(local),
        BcOp::ValidateTransposable { reg } => add_use(reg),
        BcOp::ValidateElemConform { lhs, rhs, .. } => {
            add_use(lhs);
            add_use(rhs);
        }
        BcOp::ValidateJTile {
            r,
            c,
            v,
            fallback_dst,
            ..
        } => {
            add_use(r);
            add_use(c);
            add_use(v);
            add_def(fallback_dst);
        }
        BcOp::FusedTransposeReduce { dst, src, .. } => {
            add_use(src);
            add_def(dst);
        }
        BcOp::FusedTransposeMul { dst, lhs, rhs, .. }
        | BcOp::FusedTransposeElem { dst, lhs, rhs, .. }
        | BcOp::FusedColSumProd { dst, lhs, rhs, .. } => {
            add_use(lhs);
            add_use(rhs);
            add_def(dst);
        }
        BcOp::FusedTileCompare {
            dst,
            r,
            c,
            v,
            m,
            fallback,
            ..
        } => {
            add_use(r);
            add_use(c);
            add_use(v);
            add_use(m);
            add_use(fallback);
            add_def(dst);
        }
        BcOp::FusedSelectCompare {
            dst,
            x,
            cmp_lhs,
            cmp_rhs,
            ..
        } => {
            add_use(x);
            add_use(cmp_lhs);
            add_use(cmp_rhs);
            add_def(dst);
        }
        BcOp::FusedElemTernary { dst, a, b, c, .. } => {
            add_use(a);
            add_use(b);
            add_use(c);
            add_def(dst);
        }
        BcOp::DeclLocals { .. }
        | BcOp::RequireVectorShape
        | BcOp::DimSelAll
        | BcOp::EolStepField { .. }
        | BcOp::EolPushShape
        | BcOp::EolStepIndex
        | BcOp::NotAssignable
        | BcOp::PlaceStepField { .. }
        | BcOp::PlacePushShape
        | BcOp::PlaceStepIndex
        | BcOp::PlaceIncDecPop { dst: None, .. }
        | BcOp::CallDirectBegin { .. }
        | BcOp::CallMethodBegin { .. }
        | BcOp::CallPushEol
        | BcOp::CallExec { dst: None, .. }
        | BcOp::TryParallelFor { .. }
        | BcOp::Jump { .. }
        | BcOp::JumpBack { .. }
        | BcOp::JumpIfNotOptBuiltin { .. }
        | BcOp::Return { src: None, .. }
        | BcOp::UnresolvedGoto { .. }
        | BcOp::BreakOutsideLoop
        | BcOp::ContinueOutsideLoop => {}
    }
}

fn unwrap_transpose(e: &Expr) -> Option<&Expr> {
    match &e.kind {
        ExprKind::Unary {
            op: UnaryOp::Transpose,
            operand,
        } => Some(operand),
        _ => None,
    }
}

fn unwrap_j_call(e: &Expr) -> Option<(&[Expr], &str)> {
    if let ExprKind::Call { callee, args } = &e.kind
        && args.len() == 3
        && let ExprKind::Ident(raw) = &callee.kind
    {
        let clean = raw.strip_prefix("::").unwrap_or(raw);
        if clean == "J" {
            return Some((args, raw.as_str()));
        }
    }
    None
}

/// Recursively true iff evaluating `e` cannot mutate locals/externals/structs/views/host state,
/// cannot advance RNG, and cannot re-enter `stata()` or invoke arbitrary callees.
fn is_side_effect_free_expr(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Real(_)
        | ExprKind::Imaginary(_)
        | ExprKind::Missing(_)
        | ExprKind::String { .. }
        | ExprKind::Null
        | ExprKind::Ident(_) => true,
        ExprKind::Unary { op, operand } => {
            !matches!(op, UnaryOp::AddrOf | UnaryOp::Deref) && is_side_effect_free_expr(operand)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            is_side_effect_free_expr(lhs) && is_side_effect_free_expr(rhs)
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            is_side_effect_free_expr(cond)
                && is_side_effect_free_expr(then_expr)
                && is_side_effect_free_expr(else_expr)
        }
        ExprKind::Index { base, subscript } => {
            is_side_effect_free_expr(base)
                && match subscript {
                    Subscript::Single(i) => is_side_effect_free_expr(i),
                    Subscript::Pair(r, c) => {
                        is_side_effect_free_expr(r) && is_side_effect_free_expr(c)
                    }
                }
        }
        ExprKind::Submatrix { base, range } => {
            is_side_effect_free_expr(base) && is_side_effect_free_expr(range)
        }
        ExprKind::Member { base, arrow, .. } => !arrow && is_side_effect_free_expr(base),
        ExprKind::IncDec { .. }
        | ExprKind::Assign { .. }
        | ExprKind::Call { .. }
        | ExprKind::FuncAddr(_) => false,
    }
}

fn is_colon_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::ColonEq
            | BinaryOp::ColonNe
            | BinaryOp::ColonLt
            | BinaryOp::ColonLe
            | BinaryOp::ColonGt
            | BinaryOp::ColonGe
    )
}

fn is_fused_stage1_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::ColonAdd
            | BinaryOp::ColonSub
            | BinaryOp::ColonMul
            | BinaryOp::ColonDiv
    )
}

fn is_fused_stage2_op(op: BinaryOp) -> bool {
    is_fused_stage1_op(op) || is_colon_cmp_op(op)
}
