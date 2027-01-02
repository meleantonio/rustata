//! Deterministic auto-parallel Mata `for` loop analysis and execution.
//!
//! # Architecture & Soundness Contract
//! - **Fail-closed static analysis (`M1`):** At bytecode compile time, every `BcLoopKind::For` loop
//!   is analyzed directly on its flat `BcOp` CFG. Loops are admitted into `BytecodeFunc::parallel_loops`
//!   ONLY when static analysis proves:
//!   1. Counted induction variable (`iv`) with strictly read-only header/latch, exact bound &
//!      nonzero integer step, never modified inside the loop body or header/latch prefix.
//!   2. Single-entry/single-exit loop body in a goto-free function (`!bf.has_goto`), with an
//!      exhaustive `BcOp` classification (no wildcard catch-all), zero `external` globals (declared
//!      anywhere in the function and touched by the loop), zero pointers/derefs/arrow-derefs, zero
//!      pre-loop address-taken locals written in the loop, zero method/indirect calls, zero
//!      `break`/`return`/`goto` escaping the loop, and zero class/struct/pointer local declarations.
//!   3. Every local touched in the loop body falls into one of five disjoint roles:
//!      - `InductionVar` (`iv`),
//!      - `ReadOnly` (loop-invariant input; verified initialized, owned-safe, non-aliased, and
//!        non-View at runtime),
//!      - `Private` (must-defined before any use on every path; note `DeclLocals` is a full kill
//!        because `vm_bc.rs` unconditionally rewrites its default on every execution; if live-out
//!        after `exit_pc` OR a by-reference formal `0..num_params`, must be must-defined at
//!        `latch_pc`; any non-live-out private must NOT be an already-promoted `BcReg::Slot(_)`,
//!        and any private touched outside `[header_pc, exit_pc)` must already be initialized at
//!        entry so `local_birth` class destructor order is 100% invariant),
//!      - `DisjointOutput` (write-only indexed assignment `res[affine(iv)] = ...`,
//!        `res[affine(iv), col] = ...`, or `res[row, affine(iv)] = ...` with consistent axis &
//!        exact-AST injective affine expression across all writes to `res`),
//!      - `OrderedReduction` (`s = s <op> rhs`, `s++`, `acc = acc \ row`, or extended-syntax
//!        `s += rhs`, never read elsewhere, never mutated between snapshot load and update, and
//!        never inside an inner loop; deltas are folded sequentially in exact ascending iteration
//!        order `0..N` on thread 0 so every floating-point bit matches `1T`).
//! - **Transitive callee purity & fixed-draw `mt64` RNG pre-draw (`M1`):**
//!   Before parallel dispatch, every direct callee in the loop (and transitively in user helpers)
//!   is verified against [`crate::effects::BuiltinMeta::parallel_safety`] and [`BcFuncSummary`],
//!   with acyclic DAG caching, pre-expansion visit & schedule-node budgets, RNG-helper parameter
//!   aliasing checks, and inner-loop induction mutation checks.
//!   RNG-using loops are admitted ONLY when every `DRAWS_RNG` call uses an audited fixed-draw
//!   contract (`runiform`/`uniform` arities `2 | 4`, `rnormal`, `unorder`, `jumble`/`_jumble`,
//!   `rdiscrete`) on an unconditional backbone (or inside an unconditional fixed-trip-count inner
//!   `for` loop) with statically provable loop-invariant draw counts.
//! - **Parallel execution & deterministic recovery contract (`M2`):**
//!   - Dispatches only on non-WASM hosts with `host.processors() > 1`, `!vm.in_parallel_worker`
//!     (disabling nested `TryParallelFor` in workers and callees), and above an adaptive work
//!     threshold so tiny loops pay zero thread-wake overhead.
//!   - Re-validates transitive purity and [`validate_loop_runtime_preconditions`] on every dispatch.
//!   - Executes in bounded batches (`<= MAX_ITERS_PER_BATCH`, `<= MAX_PREDRAW_FLOATS_PER_BATCH`):
//!     thread 0 snapshots `host.rng_state()` and sequentially pre-draws `PreDrawnRng`, spawns up to
//!     `W` persistent worker VMs via `host.try_run_in_pool` (each capping `ScratchPool` retention
//!     to `MAX_SCRATCH_BYTES / W` and inheriting `base_call_depth` for exact `r(3003)`), polls
//!     `host.cancel_poll()`, verifies exact per-iteration consumed RNG draw counts, and commits
//!     iterations `0..commit_limit` atomically in strict ascending order on thread 0.
//!   - On any error, OOM, interrupt, or defense-in-depth RNG mismatch at earliest iteration `k`:
//!     commits `0..k`, restores `saved_rng_state` and replays `PreDrawnRng::advance_host_only` for
//!     `k` iterations, sets `iv = start + k * step`, and either returns `Err(Interrupted)` or falls
//!     straight through to `header_pc` serially so iteration `k`'s exact error, partial state, and
//!     post-error `c(rngstate)` are 100% bit-identical to `threads = 1`.

#[cfg(not(target_arch = "wasm32"))]
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use crate::ast::{BinaryOp, ElType, IncDecOp, UnaryOp};
use crate::bytecode::{BcLoopKind, BcLoopMeta, BcOp, BytecodeFunc};
use crate::effects::{BuiltinParallelSafety, BuiltinRngContract};
use crate::error::{MataError, MataResult};
#[cfg(not(target_arch = "wasm32"))]
use crate::fast_ir::{DimSel, assign_elements_dimsel};
use crate::host::MataHost;
#[cfg(not(target_arch = "wasm32"))]
use crate::host::{
    AddVarType, ExecStataOptions, MatrixStripe, ObsSpec, SelectVar, VarRef, VarSpec,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::sort_order::SortStream;
#[cfg(not(target_arch = "wasm32"))]
use crate::value::Matrix;
use crate::value::{
    MataReal, MataValue, VarSlotId, alloc_elements, alloc_filled, f64_to_count_usize,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::vm::{BcExecScratch, WorkerTraceEvent};
use crate::vm::{BcReg, MataVm, scalar_binary_real, unary_real};

/// Maximum basic blocks analyzed per loop or function summary.
const MAX_ANALYZE_BBS: usize = 1024;

/// Maximum aggregate bytecode ops scanned across all `for` loops in one function (prevents
/// superlinear compile-time blowup on loop-dense generated functions).
const MAX_FUNC_ANALYSIS_OPS: usize = 64_000;

/// Maximum recursion depth when checking transitive user-function purity / RNG schedules.
const MAX_CALLEE_ANALYSIS_DEPTH: usize = 32;

/// Maximum total callee visits per `resolve_loop_purity` invocation.
const MAX_TOTAL_CALLEE_VISITS: usize = 512;

/// Maximum symbolic RNG schedule nodes allowed per loop or function summary (enforced BEFORE
/// substitution and retention).
const MAX_RNG_SCHEDULE_NODES: usize = 256;

/// Maximum tree nodes / depth for any [`SymScalar`] or [`AffineIvExpr`].
const MAX_SYM_NODES: u16 = 32;
const MAX_SYM_DEPTH: u8 = 8;

/// Maximum nodes visited by [`is_parallel_safe_value`] (prevents exponential traversal on shared
/// CoW struct DAGs or deep chains).
const MAX_VALUE_CHECK_NODES: usize = 4096;

/// Maximum exact integer magnitude accepted for induction start/bound/step leaves (`2^50`).
const MAX_EXACT_INT_F64: f64 = 1_125_899_906_842_624.0; // 2^50

/// Maximum exact integer magnitude allowed at ANY intermediate arithmetic step (`2^52`).
const MAX_EXACT_INT_I128: i128 = 1i128 << 52;

/// Maximum constant multiplier accepted on `AffineIvExpr::MulConst` (`2^20`).
const MAX_AFFINE_SCALE_CONST: i64 = 1i64 << 20;

/// Maximum `f64` elements pre-drawn in a single batch (`16 MiB` = `2,097,152` doubles).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) const MAX_PREDRAW_FLOATS_PER_BATCH: usize = 2 * 1024 * 1024;

/// Maximum iterations buffered in a single parallel batch (bounds `Vec<IterOutput>` memory even
/// for huge multi-million-iteration zero-RNG loops).
#[cfg(not(target_arch = "wasm32"))]
const MAX_ITERS_PER_BATCH: usize = 16_384;

/// Maximum captured output bytes (disjoint writes + reduction deltas + live-out privates + traces)
/// buffered across all workers in one parallel batch (`16 MiB`), enforcing recoverable-OOM safety
/// under tight `ulimit -v` and capping peak RSS on matrix-valued reductions / live-outs.
#[cfg(not(target_arch = "wasm32"))]
const MAX_CAPTURE_BYTES_PER_BATCH: usize = 16 * 1024 * 1024;

/// Maximum wall-clock duration of a single isolated 75%-index dry-run probe used to detect
/// growing-cost loops (syntax-agnostic across `for`, `while`, helper calls, and growing slices)
/// whose early serial pilot iterations looked cheap.
#[cfg(not(target_arch = "wasm32"))]
const DRY_RUN_PROBE_TIMEOUT: Duration = Duration::from_millis(2);

/// Minimum trip count to attempt the isolated 75%-index growing-cost dry-run probe (keeps small
/// hot loops such as `h_tri(64)` and `d_hot(48)` strictly on the fast serial pilot path).
#[cfg(not(target_arch = "wasm32"))]
const DRY_RUN_MIN_TRIPS: usize = 128;

/// Elapsed-time safety valve applied ONLY when an iteration in the current batch has pushed an
/// unvalidated deferred reduction delta (e.g. shape-widening `s = s :+ ...` or `s = s * "x"`),
/// preventing unreachable infinite loops after a deferred reduction error from stalling.
#[cfg(not(target_arch = "wasm32"))]
const UNVALIDATED_REDUCTION_TIME_BUDGET: Duration = Duration::from_millis(50);

/// Serial pilot thresholds: a candidate parallel loop measures up to `PILOT_MAX_ITERS` serial
/// iterations on thread 0 (stopping after 1 iteration if already `>= 200 us`, or `>= 50 us` after
/// `>= 2` iterations) and dispatches in parallel ONLY when both per-iteration work AND remaining
/// total work comfortably exceed thread-pool dispatch + capture/merge overhead.
#[cfg(not(target_arch = "wasm32"))]
const PILOT_MAX_ITERS: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const PILOT_STOP_FIRST_NS: u128 = 200_000;
#[cfg(not(target_arch = "wasm32"))]
const PILOT_STOP_WARM_NS: u128 = 50_000;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_ITER_DISJOINT_NS: u128 = 1_500;
/// The pilot goes on this long if translated loops ([`crate::number_loops`]) run in it, for up to an
/// eighth of the trips: their first passes take much longer than the later ones, and the loops of
/// the first trips may be short.
#[cfg(not(target_arch = "wasm32"))]
const PILOT_STOP_TRANSLATED_NS: u128 = 1_000_000;
/// What a worker needs for a pass of a loop that writes to an output, in addition to the time in the
/// translation: it runs such a loop as bytecode and collects what it writes.
#[cfg(not(target_arch = "wasm32"))]
const COLLECTED_PASS_NS: f64 = 300.0;
/// And what it takes, on one thread, to put what such a pass has written to its place.
#[cfg(not(target_arch = "wasm32"))]
const MERGED_PASS_NS: f64 = 100.0;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_ITER_RNG_NS: u128 = 2_000;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_ITER_REDUCTION_NS: u128 = 2_500;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_TOTAL_BASE_NS: u128 = 300_000;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_TOTAL_PER_WORKER_NS: u128 = 30_000;

/// Periodic cancellation poll interval during sequential pre-draw / replay loops.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
const RNG_POLL_STRIDE: usize = 4096;

// ---------------------------------------------------------------------------------------------
// Bounded, Arc-shared symbolic scalar & exact-AST affine IR
// ---------------------------------------------------------------------------------------------

/// Scalar binary operator supported in loop-invariant / affine symbolic expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SymBinOp {
    Add,
    Sub,
    Mul,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SymScalarKind {
    Const(u64),
    Local(u16),
    RowsOf(u16),
    ColsOf(u16),
    LengthOf(u16),
    Bin {
        op: SymBinOp,
        lhs: SymScalar,
        rhs: SymScalar,
    },
    Neg(SymScalar),
}

/// Bounded, `Arc`-shared symbolic scalar expression (`O(1)` clone, hard node & depth limits).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SymScalar {
    kind: Arc<SymScalarKind>,
    nodes: u16,
    depth: u8,
}

impl SymScalar {
    fn leaf(kind: SymScalarKind) -> Self {
        Self {
            kind: Arc::new(kind),
            nodes: 1,
            depth: 1,
        }
    }

    fn const_bits(bits: u64) -> Self {
        Self::leaf(SymScalarKind::Const(bits))
    }

    fn const_f64(v: f64) -> Self {
        Self::const_bits(MataReal::new(v).to_stata_double().to_bits())
    }

    fn local(l: u16) -> Self {
        Self::leaf(SymScalarKind::Local(l))
    }

    fn rows_of(l: u16) -> Self {
        Self::leaf(SymScalarKind::RowsOf(l))
    }

    fn cols_of(l: u16) -> Self {
        Self::leaf(SymScalarKind::ColsOf(l))
    }

    fn length_of(l: u16) -> Self {
        Self::leaf(SymScalarKind::LengthOf(l))
    }

    fn try_neg(inner: Self) -> Option<Self> {
        let nodes = 1u16.checked_add(inner.nodes)?;
        let depth = 1u8.checked_add(inner.depth)?;
        if nodes > MAX_SYM_NODES || depth > MAX_SYM_DEPTH {
            return None;
        }
        Some(Self {
            kind: Arc::new(SymScalarKind::Neg(inner)),
            nodes,
            depth,
        })
    }

    fn try_bin(op: SymBinOp, lhs: Self, rhs: Self) -> Option<Self> {
        let nodes = 1u16.checked_add(lhs.nodes)?.checked_add(rhs.nodes)?;
        let depth = 1u8.checked_add(lhs.depth.max(rhs.depth))?;
        if nodes > MAX_SYM_NODES || depth > MAX_SYM_DEPTH {
            return None;
        }
        Some(Self {
            kind: Arc::new(SymScalarKind::Bin { op, lhs, rhs }),
            nodes,
            depth,
        })
    }

    fn as_exact_const_i64(&self) -> Option<i64> {
        let v = self.eval_exact_i128_checked(&|_| None, &|_| None)?;
        i64::try_from(v).ok()
    }

    pub(crate) fn collect_locals(&self, out: &mut Vec<u16>) {
        match self.kind.as_ref() {
            SymScalarKind::Const(_) => {}
            SymScalarKind::Local(l)
            | SymScalarKind::RowsOf(l)
            | SymScalarKind::ColsOf(l)
            | SymScalarKind::LengthOf(l) => {
                if !out.contains(l) {
                    out.push(*l);
                }
            }
            SymScalarKind::Neg(inner) => inner.collect_locals(out),
            SymScalarKind::Bin { lhs, rhs, .. } => {
                lhs.collect_locals(out);
                rhs.collect_locals(out);
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn substitute_params(&self, param_args: &[CallArgSpec]) -> Option<Self> {
        match self.kind.as_ref() {
            SymScalarKind::Const(b) => Some(Self::const_bits(*b)),
            SymScalarKind::Local(p) => match param_args.get(*p as usize)? {
                CallArgSpec::Local { sym: Some(s), .. } | CallArgSpec::Temp { sym: Some(s) } => {
                    Some(s.clone())
                }
                _ => None,
            },
            SymScalarKind::RowsOf(p) => match param_args.get(*p as usize)? {
                CallArgSpec::Local {
                    mat_source: Some(src),
                    ..
                } => Some(Self::rows_of(*src)),
                _ => None,
            },
            SymScalarKind::ColsOf(p) => match param_args.get(*p as usize)? {
                CallArgSpec::Local {
                    mat_source: Some(src),
                    ..
                } => Some(Self::cols_of(*src)),
                _ => None,
            },
            SymScalarKind::LengthOf(p) => match param_args.get(*p as usize)? {
                CallArgSpec::Local {
                    mat_source: Some(src),
                    ..
                } => Some(Self::length_of(*src)),
                _ => None,
            },
            SymScalarKind::Neg(inner) => Self::try_neg(inner.substitute_params(param_args)?),
            SymScalarKind::Bin { op, lhs, rhs } => Self::try_bin(
                *op,
                lhs.substitute_params(param_args)?,
                rhs.substitute_params(param_args)?,
            ),
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn eval_real(
        &self,
        get_scalar: &impl Fn(u16) -> Option<MataReal>,
        get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
    ) -> Option<MataReal> {
        match self.kind.as_ref() {
            SymScalarKind::Const(bits) => Some(MataReal::from_stata_double(f64::from_bits(*bits))),
            SymScalarKind::Local(l) => get_scalar(*l),
            SymScalarKind::RowsOf(l) => {
                let (r, _) = get_shape(*l)?;
                Some(MataReal::new(r as f64))
            }
            SymScalarKind::ColsOf(l) => {
                let (_, c) = get_shape(*l)?;
                Some(MataReal::new(c as f64))
            }
            SymScalarKind::LengthOf(l) => {
                let (r, c) = get_shape(*l)?;
                let len = r.checked_mul(c)?;
                Some(MataReal::new(len as f64))
            }
            SymScalarKind::Neg(inner) => {
                let v = inner.eval_real(get_scalar, get_shape)?;
                Some(unary_real(v, |x| -x))
            }
            SymScalarKind::Bin { op, lhs, rhs } => {
                let a = lhs.eval_real(get_scalar, get_shape)?;
                let b = rhs.eval_real(get_scalar, get_shape)?;
                let bop = match op {
                    SymBinOp::Add => BinaryOp::Add,
                    SymBinOp::Sub => BinaryOp::Sub,
                    SymBinOp::Mul => BinaryOp::Mul,
                };
                scalar_binary_real(bop, a, b)
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn eval_count(
        &self,
        get_scalar: &impl Fn(u16) -> Option<MataReal>,
        get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
    ) -> Option<usize> {
        let r = self.eval_real(get_scalar, get_shape)?;
        let f = r.value()?;
        f64_to_count_usize(f, "parallel rng count").ok()
    }

    pub(crate) fn eval_exact_i128_checked(
        &self,
        get_scalar: &impl Fn(u16) -> Option<MataReal>,
        get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
    ) -> Option<i128> {
        let v = match self.kind.as_ref() {
            SymScalarKind::Const(bits) => {
                let r = MataReal::from_stata_double(f64::from_bits(*bits));
                i128::from(exact_i64_from_real(r)?)
            }
            SymScalarKind::Local(l) => i128::from(exact_i64_from_real(get_scalar(*l)?)?),
            SymScalarKind::RowsOf(l) => {
                let (r, _) = get_shape(*l)?;
                i128::try_from(r).ok()?
            }
            SymScalarKind::ColsOf(l) => {
                let (_, c) = get_shape(*l)?;
                i128::try_from(c).ok()?
            }
            SymScalarKind::LengthOf(l) => {
                let (r, c) = get_shape(*l)?;
                let len = r.checked_mul(c)?;
                i128::try_from(len).ok()?
            }
            SymScalarKind::Neg(inner) => inner
                .eval_exact_i128_checked(get_scalar, get_shape)?
                .checked_neg()?,
            SymScalarKind::Bin { op, lhs, rhs } => {
                let a = lhs.eval_exact_i128_checked(get_scalar, get_shape)?;
                let b = rhs.eval_exact_i128_checked(get_scalar, get_shape)?;
                match op {
                    SymBinOp::Add => a.checked_add(b)?,
                    SymBinOp::Sub => a.checked_sub(b)?,
                    SymBinOp::Mul => a.checked_mul(b)?,
                }
            }
        };
        if v.abs() > MAX_EXACT_INT_I128 {
            return None;
        }
        Some(v)
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn eval_exact_i64(
        &self,
        get_scalar: &impl Fn(u16) -> Option<MataReal>,
        get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
    ) -> Option<i64> {
        let v = self.eval_exact_i128_checked(get_scalar, get_shape)?;
        if v.unsigned_abs() > (1u128 << 50) {
            return None;
        }
        i64::try_from(v).ok()
    }
}

/// Convert a [`MataReal`] to an exact integer in `[-2^50, 2^50]` (rejecting missing, fractional,
/// `-0.0`, and out-of-range values).
#[inline]
pub(crate) fn exact_i64_from_real(r: MataReal) -> Option<i64> {
    let f = r.value()?;
    if f.fract() != 0.0 || f.abs() > MAX_EXACT_INT_F64 {
        return None;
    }
    if f == 0.0 && f.is_sign_negative() {
        return None;
    }
    Some(f as i64)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AffineIvExprKind {
    Iv,
    Neg(AffineIvExpr),
    AddInv { inner: AffineIvExpr, rhs: SymScalar },
    SubInv { inner: AffineIvExpr, rhs: SymScalar },
    InvSub { lhs: SymScalar, inner: AffineIvExpr },
    MulConst { inner: AffineIvExpr, k: i64 },
}

/// Exact-AST injective affine expression over the loop induction variable `iv`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AffineIvExpr {
    kind: Arc<AffineIvExprKind>,
    nodes: u16,
    depth: u8,
}

impl AffineIvExpr {
    fn iv() -> Self {
        Self {
            kind: Arc::new(AffineIvExprKind::Iv),
            nodes: 1,
            depth: 1,
        }
    }

    #[inline]
    fn is_bare_iv(&self) -> bool {
        matches!(self.kind.as_ref(), AffineIvExprKind::Iv)
    }

    fn try_neg(inner: Self) -> Option<Self> {
        let nodes = 1u16.checked_add(inner.nodes)?;
        let depth = 1u8.checked_add(inner.depth)?;
        if nodes > MAX_SYM_NODES || depth > MAX_SYM_DEPTH {
            return None;
        }
        Some(Self {
            kind: Arc::new(AffineIvExprKind::Neg(inner)),
            nodes,
            depth,
        })
    }

    fn try_add_inv(inner: Self, rhs: SymScalar) -> Option<Self> {
        let nodes = 1u16.checked_add(inner.nodes)?.checked_add(rhs.nodes)?;
        let depth = 1u8.checked_add(inner.depth.max(rhs.depth))?;
        if nodes > MAX_SYM_NODES || depth > MAX_SYM_DEPTH {
            return None;
        }
        Some(Self {
            kind: Arc::new(AffineIvExprKind::AddInv { inner, rhs }),
            nodes,
            depth,
        })
    }

    fn try_sub_inv(inner: Self, rhs: SymScalar) -> Option<Self> {
        let nodes = 1u16.checked_add(inner.nodes)?.checked_add(rhs.nodes)?;
        let depth = 1u8.checked_add(inner.depth.max(rhs.depth))?;
        if nodes > MAX_SYM_NODES || depth > MAX_SYM_DEPTH {
            return None;
        }
        Some(Self {
            kind: Arc::new(AffineIvExprKind::SubInv { inner, rhs }),
            nodes,
            depth,
        })
    }

    fn try_inv_sub(lhs: SymScalar, inner: Self) -> Option<Self> {
        let nodes = 1u16.checked_add(lhs.nodes)?.checked_add(inner.nodes)?;
        let depth = 1u8.checked_add(lhs.depth.max(inner.depth))?;
        if nodes > MAX_SYM_NODES || depth > MAX_SYM_DEPTH {
            return None;
        }
        Some(Self {
            kind: Arc::new(AffineIvExprKind::InvSub { lhs, inner }),
            nodes,
            depth,
        })
    }

    fn try_mul_const(inner: Self, k: i64) -> Option<Self> {
        if k == 0 || k.abs() > MAX_AFFINE_SCALE_CONST {
            return None;
        }
        let nodes = 1u16.checked_add(inner.nodes)?;
        let depth = 1u8.checked_add(inner.depth)?;
        if nodes > MAX_SYM_NODES || depth > MAX_SYM_DEPTH {
            return None;
        }
        Some(Self {
            kind: Arc::new(AffineIvExprKind::MulConst { inner, k }),
            nodes,
            depth,
        })
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn validate_exact_interval(
        &self,
        iv_min: i128,
        iv_max: i128,
        get_scalar: &impl Fn(u16) -> Option<MataReal>,
        get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
    ) -> Option<(i128, i128)> {
        if iv_min > iv_max || iv_min.abs() > MAX_EXACT_INT_I128 || iv_max.abs() > MAX_EXACT_INT_I128
        {
            return None;
        }
        let (lo, hi) = match self.kind.as_ref() {
            AffineIvExprKind::Iv => (iv_min, iv_max),
            AffineIvExprKind::Neg(inner) => {
                let (a, b) =
                    inner.validate_exact_interval(iv_min, iv_max, get_scalar, get_shape)?;
                (b.checked_neg()?, a.checked_neg()?)
            }
            AffineIvExprKind::AddInv { inner, rhs } => {
                let (a, b) =
                    inner.validate_exact_interval(iv_min, iv_max, get_scalar, get_shape)?;
                let c = rhs.eval_exact_i128_checked(get_scalar, get_shape)?;
                (a.checked_add(c)?, b.checked_add(c)?)
            }
            AffineIvExprKind::SubInv { inner, rhs } => {
                let (a, b) =
                    inner.validate_exact_interval(iv_min, iv_max, get_scalar, get_shape)?;
                let c = rhs.eval_exact_i128_checked(get_scalar, get_shape)?;
                (a.checked_sub(c)?, b.checked_sub(c)?)
            }
            AffineIvExprKind::InvSub { lhs, inner } => {
                let c = lhs.eval_exact_i128_checked(get_scalar, get_shape)?;
                let (a, b) =
                    inner.validate_exact_interval(iv_min, iv_max, get_scalar, get_shape)?;
                (c.checked_sub(b)?, c.checked_sub(a)?)
            }
            AffineIvExprKind::MulConst { inner, k } => {
                let (a, b) =
                    inner.validate_exact_interval(iv_min, iv_max, get_scalar, get_shape)?;
                let k128 = i128::from(*k);
                let p1 = a.checked_mul(k128)?;
                let p2 = b.checked_mul(k128)?;
                (p1.min(p2), p1.max(p2))
            }
        };
        if lo.abs() > MAX_EXACT_INT_I128 || hi.abs() > MAX_EXACT_INT_I128 {
            return None;
        }
        Some((lo, hi))
    }
}

// ---------------------------------------------------------------------------------------------
// Loop plan & function summary structures
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopCmpOp {
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParallelLoopInduction {
    pub(crate) iv_local: u16,
    pub(crate) cmp: LoopCmpOp,
    pub(crate) bound: SymScalar,
    pub(crate) step: SymScalar,
    /// Precomputed constant integer bound/step when `bound`/`step` is a `Const` literal (enables
    /// ~1.5 ns `trips < 16` short-circuit on hot micro-loops like `for (j = 1; j <= 3; j++)`).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) const_bound: Option<i64>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) const_step: Option<i64>,
    /// Dimension builtins executed in the loop header, in exact header PC order (for trace parity).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) header_dim_builtins: Vec<u16>,
    /// Dimension builtins executed in the loop latch, in exact latch PC order (for trace parity).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) latch_dim_builtins: Vec<u16>,
    /// Combined header + latch dimension builtins (for shadowing/purity resolution).
    pub(crate) required_dim_builtins: Vec<u16>,
    pub(crate) header_latch_read_locals: Vec<u16>,
}

impl ParallelLoopInduction {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn compute_trip_count(
        &self,
        start_real: MataReal,
        get_scalar: &impl Fn(u16) -> Option<MataReal>,
        get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
    ) -> Option<(usize, i64, i64)> {
        let start = exact_i64_from_real(start_real)?;
        let bound = self.bound.eval_exact_i64(get_scalar, get_shape)?;
        let step = self.step.eval_exact_i64(get_scalar, get_shape)?;
        compute_counted_trips(start, bound, step, self.cmp).map(|n| (n, start, step))
    }
}

/// Pure integer trip-count computation for `for (iv = start; iv <cmp> bound; iv += step)`.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn compute_counted_trips(
    start: i64,
    bound: i64,
    step: i64,
    cmp: LoopCmpOp,
) -> Option<usize> {
    if step == 0 {
        return None;
    }
    let trips_i128: i128 = if step > 0 {
        let s = i128::from(start);
        let b = i128::from(bound);
        let st = i128::from(step);
        match cmp {
            LoopCmpOp::Le => {
                if s > b {
                    0
                } else {
                    (b - s) / st + 1
                }
            }
            LoopCmpOp::Lt => {
                if s >= b {
                    0
                } else {
                    (b - 1 - s) / st + 1
                }
            }
            LoopCmpOp::Ge | LoopCmpOp::Gt => return None,
        }
    } else {
        let s = i128::from(start);
        let b = i128::from(bound);
        let abs_st = i128::from(step).checked_neg()?;
        match cmp {
            LoopCmpOp::Ge => {
                if s < b {
                    0
                } else {
                    (s - b) / abs_st + 1
                }
            }
            LoopCmpOp::Gt => {
                if s <= b {
                    0
                } else {
                    (s - b - 1) / abs_st + 1
                }
            }
            LoopCmpOp::Le | LoopCmpOp::Lt => return None,
        }
    };
    let trips = usize::try_from(trips_i128).ok()?;
    let end_val = i128::from(start).checked_add(trips_i128.checked_mul(i128::from(step))?)?;
    if end_val.unsigned_abs() > (1u128 << 52) {
        return None;
    }
    Some(trips)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DisjointAxis {
    Single,
    Row,
    Col,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DisjointOutputInfo {
    pub(crate) local: u16,
    pub(crate) axis: DisjointAxis,
    pub(crate) index: AffineIvExpr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderedReductionOp {
    Add,
    Sub,
    Mul,
    ColonAdd,
    ColonSub,
    ColonMul,
    VJoin,
    HJoin,
}

impl OrderedReductionOp {
    fn from_binary(op: BinaryOp) -> Option<Self> {
        match op {
            BinaryOp::Add => Some(Self::Add),
            BinaryOp::Sub => Some(Self::Sub),
            BinaryOp::Mul => Some(Self::Mul),
            BinaryOp::ColonAdd => Some(Self::ColonAdd),
            BinaryOp::ColonSub => Some(Self::ColonSub),
            BinaryOp::ColonMul => Some(Self::ColonMul),
            BinaryOp::RowJoin => Some(Self::VJoin),
            BinaryOp::ColJoin => Some(Self::HJoin),
            _ => None,
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) const fn to_binary_op(self) -> BinaryOp {
        match self {
            Self::Add => BinaryOp::Add,
            Self::Sub => BinaryOp::Sub,
            Self::Mul => BinaryOp::Mul,
            Self::ColonAdd => BinaryOp::ColonAdd,
            Self::ColonSub => BinaryOp::ColonSub,
            Self::ColonMul => BinaryOp::ColonMul,
            Self::VJoin => BinaryOp::RowJoin,
            Self::HJoin => BinaryOp::ColJoin,
        }
    }

    const fn family(self) -> u8 {
        match self {
            Self::VJoin => 1,
            Self::HJoin => 2,
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::ColonAdd
            | Self::ColonSub
            | Self::ColonMul => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ReductionSiteKind {
    IncDec {
        op: IncDecOp,
    },
    Compound {
        load_pc: Option<u32>,
        rhs_reg: u16,
        op: OrderedReductionOp,
    },
    BinaryStore {
        load_pc: Option<u32>,
        binary_pc: u32,
        rhs_reg: u16,
        op: OrderedReductionOp,
    },
    FusedTernaryStore {
        load_pc: Option<u32>,
        fused_pc: u32,
        a_reg: u16,
        b_reg: u16,
        op1: BinaryOp,
        op2: OrderedReductionOp,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReductionSite {
    pub(crate) op_pc: u32,
    pub(crate) kind: ReductionSiteKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OrderedReductionInfo {
    pub(crate) local: u16,
    pub(crate) sites: Vec<ReductionSite>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CallArgSpec {
    Local {
        local: u16,
        sym: Option<SymScalar>,
        mat_source: Option<u16>,
    },
    Temp {
        sym: Option<SymScalar>,
    },
    Eol {
        base_local: Option<u16>,
    },
}

impl CallArgSpec {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn sym(&self) -> Option<&SymScalar> {
        match self {
            Self::Local { sym, .. } | Self::Temp { sym } => sym.as_ref(),
            Self::Eol { .. } => None,
        }
    }

    pub(crate) fn mat_source(&self) -> Option<u16> {
        match self {
            Self::Local { mat_source, .. } => *mat_source,
            _ => None,
        }
    }

    pub(crate) fn base_local(&self) -> Option<u16> {
        match self {
            Self::Local { local, .. } => Some(*local),
            Self::Eol { base_local } => *base_local,
            Self::Temp { .. } => None,
        }
    }
}

/// Frame-local descriptor of an enclosing fixed-trip-count inner `for` loop (used inside the
/// defining function to verify inner IV/bound/step are never mutated by callees).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FixedInnerLoopTrip {
    pub(crate) iv_local: u16,
    pub(crate) header_pc: u32,
    pub(crate) exit_pc: u32,
    pub(crate) start: SymScalar,
    pub(crate) cmp: LoopCmpOp,
    pub(crate) bound: SymScalar,
    pub(crate) step: SymScalar,
    pub(crate) required_dim_builtins: Vec<u16>,
}

/// Frame-independent trip-count specification stored in [`SymRngNode::RepeatInner`] (never mixes
/// callee PCs or callee `iv_local` into caller frames).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EvalFixedTrip {
    pub(crate) start: SymScalar,
    pub(crate) cmp: LoopCmpOp,
    pub(crate) bound: SymScalar,
    pub(crate) step: SymScalar,
}

impl From<&FixedInnerLoopTrip> for EvalFixedTrip {
    fn from(t: &FixedInnerLoopTrip) -> Self {
        Self {
            start: t.start.clone(),
            cmp: t.cmp,
            bound: t.bound.clone(),
            step: t.step.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BcCallSiteInfo {
    pub(crate) exec_pc: u32,
    pub(crate) callee_idx: u16,
    pub(crate) argc: u16,
    pub(crate) args: Vec<CallArgSpec>,
    pub(crate) unconditional_once: bool,
    pub(crate) enclosing_fixed_loops: Option<Vec<FixedInnerLoopTrip>>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct BcFuncSummary {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) structurally_pure: bool,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) direct_mutated_params: u32,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) call_sites: Vec<BcCallSiteInfo>,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) required_dim_builtins: Vec<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParallelLoopPlan {
    pub(crate) entry_pc: u32,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) header_pc: u32,
    pub(crate) body_pc: u32,
    pub(crate) latch_pc: u32,
    pub(crate) exit_pc: u32,
    pub(crate) induction: ParallelLoopInduction,
    pub(crate) read_only_locals: Vec<u16>,
    pub(crate) private_locals: Vec<u16>,
    pub(crate) live_out_privates: Vec<u16>,
    /// Subset of `private_locals` written or passed by ref/EOL outside `[header_pc, exit_pc)`
    /// (must already be initialized at loop entry so `local_birth` class destructor order is
    /// 100% invariant).
    pub(crate) reused_private_locals: Vec<u16>,
    pub(crate) disjoint_outputs: Vec<DisjointOutputInfo>,
    pub(crate) reductions: Vec<OrderedReductionInfo>,
    pub(crate) writable_locals: Vec<u16>,
    pub(crate) all_touched_locals: Vec<u16>,
    pub(crate) call_sites: Vec<BcCallSiteInfo>,
    pub(crate) required_dim_builtins: Vec<u16>,
    pub(crate) has_inner_loop: bool,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidatedLoopEntry {
    pub(crate) trips: usize,
    pub(crate) start_i64: i64,
    pub(crate) step_i64: i64,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParallelRejectReason {
    LivenessUnavailable,
    NonCountedFor,
    TooManyBasicBlocks,
    ExternalGlobalAccess,
    PointerOrDerefOp,
    DynamicOrMethodCall,
    EarlyExitOrEscapingJump,
    UnreachableLatch,
    InductionVarModifiedInBody,
    CarriedDependency(u16),
    InconsistentDisjointOutput(u16),
    MixedOrNestedReduction(u16),
    LiveOutMayDefPrivate(u16),
    UnsupportedWriteTarget(u16),
    UnbalancedCallOrSubscriptStack,
    // Runtime / transitive purity rejections:
    UnresolvedOrShadowedCallee(String),
    ImpureBuiltin(String),
    ImpureUserFunction(String),
    MutatedNonPrivateArg { callee: String, arg_pos: usize },
    RecursiveRngFunction(String),
    ConditionalOrDynamicRng(String),
    NonInvariantRngCount(String),
    CalleeAnalysisBudgetExceeded,
    InvalidRngCountValue,
    UnsupportedRngState,
    PredrawMemoryLimit,
    Interrupted,
    // Runtime precondition rejections:
    UninitializedInput(u16),
    UnsafeRuntimeValue(u16),
    AliasedOrEscapingSlot(u16),
    InvalidRuntimePrecondition,
}

// ---------------------------------------------------------------------------------------------
// Internal sub-CFG, dominator, post-dominator & dataflow helpers (all fallibly allocated)
// ---------------------------------------------------------------------------------------------

struct SubCfg {
    bb_starts: Vec<u32>,
    bb_ends: Vec<u32>,
    pc_to_bb: Vec<usize>,
    succs: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    exit_bb: usize,
    dom: Vec<Vec<u64>>,
    post_dom: Vec<Vec<u64>>,
    reachable: Vec<bool>,
    can_reach_exit: Vec<bool>,
    in_cycle_bb: Vec<bool>,
}

fn try_vec_filled<T: Clone>(len: usize, val: T) -> Option<Vec<T>> {
    alloc_filled(1, len, val).ok()
}

fn try_bit_matrix(rows: usize, words: usize, fill: u64, last_mask: u64) -> Option<Vec<Vec<u64>>> {
    let mut out = alloc_elements::<Vec<u64>>(1, rows).ok()?;
    for _ in 0..rows {
        let mut row = alloc_filled(1, words, fill).ok()?;
        if words > 0 {
            row[words - 1] &= last_mask;
        }
        out.push(row);
    }
    Some(out)
}

impl SubCfg {
    fn build(ops: &[BcOp], start_pc: u32, end_pc: u32, allow_return_to_exit: bool) -> Option<Self> {
        let start = start_pc as usize;
        let end = end_pc as usize;
        if start > end || end > ops.len() {
            return None;
        }
        let len = end - start;
        if len == 0 {
            return Some(Self {
                bb_starts: vec![],
                bb_ends: vec![],
                pc_to_bb: vec![],
                succs: vec![vec![]],
                preds: vec![vec![]],
                exit_bb: 0,
                dom: vec![vec![1]],
                post_dom: vec![vec![1]],
                reachable: vec![true],
                can_reach_exit: vec![true],
                in_cycle_bb: vec![false],
            });
        }
        let mut is_leader = try_vec_filled(len, false)?;
        is_leader[0] = true;
        for (off, op) in ops[start..end].iter().enumerate() {
            let pc = start + off;
            match *op {
                BcOp::Jump { target }
                | BcOp::JumpBack { target }
                | BcOp::JumpIfFalse { target, .. }
                | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                    let t = target as usize;
                    if t >= start && t < end {
                        is_leader[t - start] = true;
                    }
                    if pc + 1 < end {
                        is_leader[pc + 1 - start] = true;
                    }
                }
                BcOp::Return { .. }
                | BcOp::UnresolvedGoto { .. }
                | BcOp::BreakOutsideLoop
                | BcOp::ContinueOutsideLoop => {
                    if pc + 1 < end {
                        is_leader[pc + 1 - start] = true;
                    }
                }
                _ => {}
            }
        }

        let mut bb_starts = Vec::new();
        let mut pc_to_bb = try_vec_filled(len, 0usize)?;
        for (off, &lead) in is_leader.iter().enumerate() {
            if lead {
                if bb_starts.len() + 1 >= MAX_ANALYZE_BBS {
                    return None;
                }
                bb_starts.push((start + off) as u32);
            }
            pc_to_bb[off] = bb_starts.len() - 1;
        }
        let n_bb = bb_starts.len();
        if n_bb + 1 > MAX_ANALYZE_BBS {
            return None;
        }
        let mut bb_ends = alloc_elements::<u32>(1, n_bb).ok()?;
        for bb in 0..n_bb {
            let e = if bb + 1 < n_bb {
                bb_starts[bb + 1]
            } else {
                end_pc
            };
            bb_ends.push(e);
        }

        let exit_bb = n_bb;
        let total = n_bb + 1;
        let mut succs = try_vec_filled(total, Vec::new())?;
        let mut preds = try_vec_filled(total, Vec::new())?;
        let add_edge = |u: usize, v: usize, succs: &mut [Vec<usize>], preds: &mut [Vec<usize>]| {
            if !succs[u].contains(&v) {
                succs[u].push(v);
                preds[v].push(u);
            }
        };

        for (bb, &bb_end) in bb_ends.iter().enumerate() {
            let last_pc = bb_end as usize - 1;
            let fallthrough_bb = if bb + 1 < n_bb { bb + 1 } else { exit_bb };
            match ops[last_pc] {
                BcOp::Jump { target } | BcOp::JumpBack { target } => {
                    let t = target as usize;
                    if t == end {
                        add_edge(bb, exit_bb, &mut succs, &mut preds);
                    } else if t >= start && t < end {
                        add_edge(bb, pc_to_bb[t - start], &mut succs, &mut preds);
                    } else {
                        return None;
                    }
                }
                BcOp::JumpIfFalse { target, .. } | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                    let t = target as usize;
                    if t == end {
                        add_edge(bb, exit_bb, &mut succs, &mut preds);
                    } else if t >= start && t < end {
                        add_edge(bb, pc_to_bb[t - start], &mut succs, &mut preds);
                    } else {
                        return None;
                    }
                    add_edge(bb, fallthrough_bb, &mut succs, &mut preds);
                }
                BcOp::Return { .. } => {
                    if allow_return_to_exit {
                        add_edge(bb, exit_bb, &mut succs, &mut preds);
                    } else {
                        return None;
                    }
                }
                BcOp::UnresolvedGoto { .. }
                | BcOp::BreakOutsideLoop
                | BcOp::ContinueOutsideLoop => {
                    return None;
                }
                _ => {
                    add_edge(bb, fallthrough_bb, &mut succs, &mut preds);
                }
            }
        }

        let mut reachable = try_vec_filled(total, false)?;
        let mut stack = vec![0usize];
        reachable[0] = true;
        while let Some(u) = stack.pop() {
            for &v in &succs[u] {
                if !reachable[v] {
                    reachable[v] = true;
                    stack.push(v);
                }
            }
        }

        let mut can_reach_exit = try_vec_filled(total, false)?;
        let mut rstack = vec![exit_bb];
        can_reach_exit[exit_bb] = true;
        while let Some(u) = rstack.pop() {
            for &p in &preds[u] {
                if !can_reach_exit[p] {
                    can_reach_exit[p] = true;
                    rstack.push(p);
                }
            }
        }

        let words = total.div_ceil(64);
        let rem = total % 64;
        let last_mask = if rem == 0 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };

        let mut dom = try_bit_matrix(total, words, u64::MAX, last_mask)?;
        dom[0].fill(0);
        set_bit(&mut dom[0], 0);
        let mut scratch = try_vec_filled(words, 0u64)?;
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..total {
                if !reachable[b] {
                    continue;
                }
                let mut first = true;
                scratch.fill(0);
                for &p in &preds[b] {
                    if !reachable[p] {
                        continue;
                    }
                    if first {
                        scratch.copy_from_slice(&dom[p]);
                        first = false;
                    } else {
                        for w in 0..words {
                            scratch[w] &= dom[p][w];
                        }
                    }
                }
                set_bit(&mut scratch, b);
                if scratch != dom[b] {
                    dom[b].copy_from_slice(&scratch);
                    changed = true;
                }
            }
        }

        let mut post_dom = try_bit_matrix(total, words, u64::MAX, last_mask)?;
        post_dom[exit_bb].fill(0);
        set_bit(&mut post_dom[exit_bb], exit_bb);
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n_bb).rev() {
                if !can_reach_exit[b] {
                    continue;
                }
                let mut first = true;
                scratch.fill(0);
                for &s in &succs[b] {
                    if !can_reach_exit[s] {
                        continue;
                    }
                    if first {
                        scratch.copy_from_slice(&post_dom[s]);
                        first = false;
                    } else {
                        for w in 0..words {
                            scratch[w] &= post_dom[s][w];
                        }
                    }
                }
                set_bit(&mut scratch, b);
                if scratch != post_dom[b] {
                    post_dom[b].copy_from_slice(&scratch);
                    changed = true;
                }
            }
        }

        let in_cycle_bb = find_cycle_nodes(total, &succs)?;

        Some(Self {
            bb_starts,
            bb_ends,
            pc_to_bb,
            succs,
            preds,
            exit_bb,
            dom,
            post_dom,
            reachable,
            can_reach_exit,
            in_cycle_bb,
        })
    }

    fn is_unconditional_once(&self, bb: usize) -> bool {
        if !self.reachable[self.exit_bb] || !self.can_reach_exit[0] {
            return false;
        }
        if !self.reachable[bb] || !self.can_reach_exit[bb] || self.in_cycle_bb[bb] {
            return false;
        }
        has_bit(&self.dom[self.exit_bb], bb) && has_bit(&self.post_dom[0], bb)
    }

    fn bb_of_pc(&self, pc: u32, start_pc: u32) -> usize {
        self.pc_to_bb[(pc - start_pc) as usize]
    }
}

fn find_cycle_nodes(n: usize, succs: &[Vec<usize>]) -> Option<Vec<bool>> {
    let mut index = 0usize;
    let mut indices = try_vec_filled(n, None)?;
    let mut lowlink = try_vec_filled(n, 0usize)?;
    let mut on_stack = try_vec_filled(n, false)?;
    let mut stack = alloc_elements::<usize>(1, n).ok()?;
    let mut in_cycle = try_vec_filled(n, false)?;

    struct Frame {
        v: usize,
        edge_idx: usize,
    }
    let mut call_stack = alloc_elements::<Frame>(1, n).ok()?;
    let mut comp = alloc_elements::<usize>(1, n).ok()?;

    for root in 0..n {
        if indices[root].is_some() {
            continue;
        }
        call_stack.clear();
        call_stack.push(Frame {
            v: root,
            edge_idx: 0,
        });
        indices[root] = Some(index);
        lowlink[root] = index;
        index += 1;
        stack.push(root);
        on_stack[root] = true;

        while let Some(top) = call_stack.last_mut() {
            let v = top.v;
            if top.edge_idx < succs[v].len() {
                let w = succs[v][top.edge_idx];
                top.edge_idx += 1;
                if indices[w].is_none() {
                    indices[w] = Some(index);
                    lowlink[w] = index;
                    index += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call_stack.push(Frame { v: w, edge_idx: 0 });
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w].unwrap());
                }
            } else {
                call_stack.pop();
                if let Some(parent) = call_stack.last() {
                    lowlink[parent.v] = lowlink[parent.v].min(lowlink[v]);
                }
                if lowlink[v] == indices[v].unwrap() {
                    comp.clear();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    if comp.len() > 1 || succs[v].contains(&v) {
                        for &u in &comp {
                            in_cycle[u] = true;
                        }
                    }
                }
            }
        }
    }
    Some(in_cycle)
}

#[inline]
fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx / 64] |= 1u64 << (idx % 64);
}

#[inline]
fn has_bit(bits: &[u64], idx: usize) -> bool {
    (bits[idx / 64] & (1u64 << (idx % 64))) != 0
}

// ---------------------------------------------------------------------------------------------
// Straight-line symbolic tracker over `BcOp` registers
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum TrackedVal {
    Unknown,
    Inv(SymScalar),
    Affine(AffineIvExpr),
}

impl TrackedVal {
    fn as_inv(&self) -> Option<&SymScalar> {
        match self {
            Self::Inv(s) => Some(s),
            _ => None,
        }
    }

    fn as_affine(&self) -> Option<&AffineIvExpr> {
        match self {
            Self::Affine(a) => Some(a),
            _ => None,
        }
    }
}

fn combine_tracked_binary(op: BinaryOp, lhs: &TrackedVal, rhs: &TrackedVal) -> TrackedVal {
    match op {
        BinaryOp::Add => match (lhs, rhs) {
            (TrackedVal::Inv(a), TrackedVal::Inv(b)) => {
                SymScalar::try_bin(SymBinOp::Add, a.clone(), b.clone())
                    .map_or(TrackedVal::Unknown, TrackedVal::Inv)
            }
            (TrackedVal::Affine(a), TrackedVal::Inv(b))
            | (TrackedVal::Inv(b), TrackedVal::Affine(a)) => {
                AffineIvExpr::try_add_inv(a.clone(), b.clone())
                    .map_or(TrackedVal::Unknown, TrackedVal::Affine)
            }
            _ => TrackedVal::Unknown,
        },
        BinaryOp::Sub => match (lhs, rhs) {
            (TrackedVal::Inv(a), TrackedVal::Inv(b)) => {
                SymScalar::try_bin(SymBinOp::Sub, a.clone(), b.clone())
                    .map_or(TrackedVal::Unknown, TrackedVal::Inv)
            }
            (TrackedVal::Affine(a), TrackedVal::Inv(b)) => {
                AffineIvExpr::try_sub_inv(a.clone(), b.clone())
                    .map_or(TrackedVal::Unknown, TrackedVal::Affine)
            }
            (TrackedVal::Inv(a), TrackedVal::Affine(b)) => {
                AffineIvExpr::try_inv_sub(a.clone(), b.clone())
                    .map_or(TrackedVal::Unknown, TrackedVal::Affine)
            }
            _ => TrackedVal::Unknown,
        },
        BinaryOp::Mul => match (lhs, rhs) {
            (TrackedVal::Inv(a), TrackedVal::Inv(b)) => {
                SymScalar::try_bin(SymBinOp::Mul, a.clone(), b.clone())
                    .map_or(TrackedVal::Unknown, TrackedVal::Inv)
            }
            (TrackedVal::Affine(a), TrackedVal::Inv(b))
            | (TrackedVal::Inv(b), TrackedVal::Affine(a)) => {
                if let Some(k) = b.as_exact_const_i64() {
                    AffineIvExpr::try_mul_const(a.clone(), k)
                        .map_or(TrackedVal::Unknown, TrackedVal::Affine)
                } else {
                    TrackedVal::Unknown
                }
            }
            _ => TrackedVal::Unknown,
        },
        _ => TrackedVal::Unknown,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PendingCallArg {
    Local(u16),
    Temp { sym: Option<SymScalar> },
    Eol { base_local: Option<u16> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingCallFrame {
    begin_pc: u32,
    callee_idx: u16,
    argc: u16,
    args: Vec<PendingCallArg>,
}

#[derive(Debug, Clone, Default)]
struct SymStacksSnapshot {
    call_stack: Vec<PendingCallFrame>,
    eol_base_stack: Vec<Option<u16>>,
    place_root_stack: Vec<Option<u16>>,
}

impl SymStacksSnapshot {
    fn is_empty(&self) -> bool {
        self.call_stack.is_empty()
            && self.eol_base_stack.is_empty()
            && self.place_root_stack.is_empty()
    }

    fn merge_from(&mut self, src: &Self) -> Result<(), ParallelRejectReason> {
        if self.call_stack.len() != src.call_stack.len()
            || self.eol_base_stack != src.eol_base_stack
            || self.place_root_stack != src.place_root_stack
        {
            return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack);
        }
        for (dst_f, src_f) in self.call_stack.iter_mut().zip(src.call_stack.iter()) {
            if dst_f.begin_pc != src_f.begin_pc
                || dst_f.callee_idx != src_f.callee_idx
                || dst_f.argc != src_f.argc
                || dst_f.args.len() != src_f.args.len()
            {
                return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack);
            }
            for (da, sa) in dst_f.args.iter_mut().zip(src_f.args.iter()) {
                if da != sa {
                    match (da, sa) {
                        (PendingCallArg::Temp { sym: dst_sym }, PendingCallArg::Temp { .. }) => {
                            *dst_sym = None;
                        }
                        _ => return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack),
                    }
                }
            }
        }
        Ok(())
    }
}

struct SymTracker<'a> {
    bf: &'a BytecodeFunc,
    regs: Vec<TrackedVal>,
    mat_alias: Vec<Option<u16>>,
    iv_local: Option<u16>,
    invariant_locals: &'a [bool],
    required_dim_builtins: Vec<u16>,
    call_stack: Vec<PendingCallFrame>,
    eol_base_stack: Vec<Option<u16>>,
    place_root_stack: Vec<Option<u16>>,
}

impl<'a> SymTracker<'a> {
    fn new(bf: &'a BytecodeFunc, iv_local: Option<u16>, invariant_locals: &'a [bool]) -> Self {
        let n_regs = bf.num_regs as usize;
        let mut regs = vec![TrackedVal::Unknown; n_regs];
        let mut mat_alias = vec![None; n_regs];
        for (l, &is_inv) in invariant_locals.iter().enumerate() {
            if is_inv {
                regs[l] = TrackedVal::Inv(SymScalar::local(l as u16));
                mat_alias[l] = Some(l as u16);
            }
        }
        if let Some(iv) = iv_local {
            regs[iv as usize] = TrackedVal::Affine(AffineIvExpr::iv());
            mat_alias[iv as usize] = None;
        }
        Self {
            bf,
            regs,
            mat_alias,
            iv_local,
            invariant_locals,
            required_dim_builtins: Vec::new(),
            call_stack: Vec::new(),
            eol_base_stack: Vec::new(),
            place_root_stack: Vec::new(),
        }
    }

    fn reset_non_invariants(&mut self) {
        let n_locals = self.bf.num_locals as usize;
        for r in 0..self.regs.len() {
            if r < n_locals && self.invariant_locals[r] {
                self.regs[r] = TrackedVal::Inv(SymScalar::local(r as u16));
                self.mat_alias[r] = Some(r as u16);
            } else if Some(r as u16) == self.iv_local {
                self.regs[r] = TrackedVal::Affine(AffineIvExpr::iv());
                self.mat_alias[r] = None;
            } else {
                self.regs[r] = TrackedVal::Unknown;
                self.mat_alias[r] = None;
            }
        }
        self.call_stack.clear();
        self.eol_base_stack.clear();
        self.place_root_stack.clear();
    }

    fn restore_stacks(&mut self, snap: &SymStacksSnapshot) {
        self.call_stack = snap.call_stack.clone();
        self.eol_base_stack = snap.eol_base_stack.clone();
        self.place_root_stack = snap.place_root_stack.clone();
    }

    fn snapshot_stacks(&self) -> SymStacksSnapshot {
        SymStacksSnapshot {
            call_stack: self.call_stack.clone(),
            eol_base_stack: self.eol_base_stack.clone(),
            place_root_stack: self.place_root_stack.clone(),
        }
    }

    fn record_dim_builtin(&mut self, callee_idx: u16) {
        if !self.required_dim_builtins.contains(&callee_idx) {
            self.required_dim_builtins.push(callee_idx);
        }
    }

    #[allow(clippy::type_complexity)]
    fn step(
        &mut self,
        pc: u32,
        op: &BcOp,
    ) -> Result<Option<(u32, u32, u16, u16, Vec<CallArgSpec>)>, ()> {
        match *op {
            BcOp::LoadReal { dst, k } => {
                let bits = self.bf.const_reals[k as usize].to_stata_double().to_bits();
                self.regs[dst as usize] = TrackedVal::Inv(SymScalar::const_bits(bits));
                self.mat_alias[dst as usize] = None;
            }
            BcOp::LoadLocal { dst, local } => {
                self.regs[dst as usize] = self.regs[local as usize].clone();
                self.mat_alias[dst as usize] = self.mat_alias[local as usize];
            }
            BcOp::StoreLocal {
                local,
                src,
                expr_dst,
                ..
            } => {
                let val = self.regs[src as usize].clone();
                let alias = self.mat_alias[src as usize];
                self.regs[local as usize] = val.clone();
                self.mat_alias[local as usize] = alias;
                if let Some(d) = expr_dst {
                    self.regs[d as usize] = val;
                    self.mat_alias[d as usize] = alias;
                }
            }
            BcOp::Unary { dst, op, src, .. } => {
                self.regs[dst as usize] = if op == UnaryOp::Neg {
                    match &self.regs[src as usize] {
                        TrackedVal::Inv(s) => SymScalar::try_neg(s.clone())
                            .map_or(TrackedVal::Unknown, TrackedVal::Inv),
                        TrackedVal::Affine(a) => AffineIvExpr::try_neg(a.clone())
                            .map_or(TrackedVal::Unknown, TrackedVal::Affine),
                        TrackedVal::Unknown => TrackedVal::Unknown,
                    }
                } else {
                    TrackedVal::Unknown
                };
                self.mat_alias[dst as usize] = None;
            }
            BcOp::Binary {
                dst, op, lhs, rhs, ..
            } => {
                let v =
                    combine_tracked_binary(op, &self.regs[lhs as usize], &self.regs[rhs as usize]);
                self.regs[dst as usize] = v;
                self.mat_alias[dst as usize] = None;
            }
            BcOp::FusedElemTernary {
                dst,
                a,
                b,
                c,
                op1,
                op2,
                stage1_on_left,
                ..
            } => {
                let s1 =
                    combine_tracked_binary(op1, &self.regs[a as usize], &self.regs[b as usize]);
                let v = if stage1_on_left {
                    combine_tracked_binary(op2, &s1, &self.regs[c as usize])
                } else {
                    combine_tracked_binary(op2, &self.regs[c as usize], &s1)
                };
                self.regs[dst as usize] = v;
                self.mat_alias[dst as usize] = None;
            }
            BcOp::CallDirectBegin {
                callee_idx, argc, ..
            } => {
                self.call_stack.push(PendingCallFrame {
                    begin_pc: pc,
                    callee_idx,
                    argc,
                    args: Vec::with_capacity(argc as usize),
                });
            }
            BcOp::CallPushLocal { local } => {
                let frame = self.call_stack.last_mut().ok_or(())?;
                frame.args.push(PendingCallArg::Local(local));
            }
            BcOp::CallPushTemp { src, .. } => {
                let sym = self.regs[src as usize].as_inv().cloned();
                let frame = self.call_stack.last_mut().ok_or(())?;
                frame.args.push(PendingCallArg::Temp { sym });
            }
            BcOp::CallPushEol => {
                let base_local = self.eol_base_stack.pop().flatten();
                let frame = self.call_stack.last_mut().ok_or(())?;
                frame.args.push(PendingCallArg::Eol { base_local });
            }
            BcOp::CallExec { dst, .. } => {
                let frame = self.call_stack.pop().ok_or(())?;
                let mut resolved_args = Vec::with_capacity(frame.args.len());
                for pending in frame.args {
                    match pending {
                        PendingCallArg::Local(local) => {
                            let sym = self.regs[local as usize].as_inv().cloned();
                            let mat_source = self.mat_alias[local as usize];
                            resolved_args.push(CallArgSpec::Local {
                                local,
                                sym,
                                mat_source,
                            });
                        }
                        PendingCallArg::Temp { sym } => {
                            resolved_args.push(CallArgSpec::Temp { sym });
                        }
                        PendingCallArg::Eol { base_local } => {
                            resolved_args.push(CallArgSpec::Eol { base_local });
                        }
                    }
                }
                for arg in &resolved_args {
                    if let Some(l) = arg.base_local()
                        && !self.invariant_locals[l as usize]
                        && Some(l) != self.iv_local
                    {
                        self.regs[l as usize] = TrackedVal::Unknown;
                        self.mat_alias[l as usize] = None;
                    }
                }
                if let Some(d) = dst {
                    let mut out_val = TrackedVal::Unknown;
                    if frame.argc == 1 {
                        let name = self.bf.callee_names[frame.callee_idx as usize].as_ref();
                        if matches!(name, "rows" | "cols" | "length")
                            && let Some(mat_l) = resolved_args[0].mat_source()
                        {
                            self.record_dim_builtin(frame.callee_idx);
                            out_val = TrackedVal::Inv(match name {
                                "rows" => SymScalar::rows_of(mat_l),
                                "cols" => SymScalar::cols_of(mat_l),
                                "length" => SymScalar::length_of(mat_l),
                                _ => unreachable!(),
                            });
                        }
                    }
                    self.regs[d as usize] = out_val;
                    self.mat_alias[d as usize] = None;
                }
                return Ok(Some((
                    frame.begin_pc,
                    pc,
                    frame.callee_idx,
                    frame.argc,
                    resolved_args,
                )));
            }
            BcOp::EolPushLocal { local, .. } => {
                self.eol_base_stack.push(Some(local));
            }
            BcOp::EolPushReg { .. } => {
                self.eol_base_stack.push(None);
            }
            BcOp::EolReadIndex { dst }
            | BcOp::EolReadSubmatrix { dst, .. }
            | BcOp::EolToReg { dst } => {
                let _ = self.eol_base_stack.pop();
                self.regs[dst as usize] = TrackedVal::Unknown;
                self.mat_alias[dst as usize] = None;
            }
            BcOp::PlacePushLocal { local, .. } => {
                self.place_root_stack.push(Some(local));
                self.regs[local as usize] = TrackedVal::Unknown;
                self.mat_alias[local as usize] = None;
            }
            BcOp::PlacePushDeref { .. } | BcOp::PlacePushArrow { .. } => {
                self.place_root_stack.push(None);
            }
            BcOp::PlaceWritePop {
                expr_dst,
                keep_place,
                ..
            } => {
                let root = if keep_place {
                    self.place_root_stack.last().copied().ok_or(())?
                } else {
                    self.place_root_stack.pop().ok_or(())?
                };
                if let Some(l) = root {
                    self.regs[l as usize] = TrackedVal::Unknown;
                    self.mat_alias[l as usize] = None;
                }
                if let Some(d) = expr_dst {
                    self.regs[d as usize] = TrackedVal::Unknown;
                    self.mat_alias[d as usize] = None;
                }
            }
            BcOp::PlaceIncDecPop { dst, .. } => {
                let root = self.place_root_stack.pop().ok_or(())?;
                if let Some(l) = root {
                    self.regs[l as usize] = TrackedVal::Unknown;
                    self.mat_alias[l as usize] = None;
                }
                if let Some(d) = dst {
                    self.regs[d as usize] = TrackedVal::Unknown;
                    self.mat_alias[d as usize] = None;
                }
            }
            BcOp::DeclLocals { decl_idx } => {
                for &(idx, _) in &self.bf.decl_groups[decl_idx as usize].locals {
                    self.regs[idx as usize] = TrackedVal::Unknown;
                    self.mat_alias[idx as usize] = None;
                }
            }
            _ => {
                let mut defs = [0u16; 2];
                let mut n_def = 0usize;
                collect_op_defs(op, &mut defs, &mut n_def);
                for &d in &defs[..n_def] {
                    self.regs[d as usize] = TrackedVal::Unknown;
                    self.mat_alias[d as usize] = None;
                }
                if let BcOp::AssignIndexLocal { local, .. } | BcOp::SetFieldLocal { local, .. } =
                    *op
                {
                    self.regs[local as usize] = TrackedVal::Unknown;
                    self.mat_alias[local as usize] = None;
                }
            }
        }
        Ok(None)
    }
}

fn collect_op_defs(op: &BcOp, defs: &mut [u16; 2], n_def: &mut usize) {
    let mut uses = [0u16; 5];
    let mut n_use = 0usize;
    crate::bytecode::op_use_def(op, &mut uses, &mut n_use, defs, n_def);
}

fn collect_op_uses_and_defs(
    op: &BcOp,
    uses: &mut [u16; 5],
    n_use: &mut usize,
    defs: &mut [u16; 2],
    n_def: &mut usize,
) {
    crate::bytecode::op_use_def(op, uses, n_use, defs, n_def);
}

fn record_op_local_writes(bf: &BytecodeFunc, op: &BcOp, written: &mut [bool]) {
    let n_locals = written.len();
    let mut defs = [0u16; 2];
    let mut n_def = 0usize;
    collect_op_defs(op, &mut defs, &mut n_def);
    for &d in &defs[..n_def] {
        if (d as usize) < n_locals {
            written[d as usize] = true;
        }
    }
    match *op {
        BcOp::AssignIndexLocal { local, .. }
        | BcOp::SetFieldLocal { local, .. }
        | BcOp::PlacePushLocal { local, .. } => {
            if (local as usize) < n_locals {
                written[local as usize] = true;
            }
        }
        BcOp::DeclLocals { decl_idx } => {
            for &(l, _) in &bf.decl_groups[decl_idx as usize].locals {
                if (l as usize) < n_locals {
                    written[l as usize] = true;
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------------------------
// Counted `for` loop header & latch parser (strict read-only expression whitelist)
// ---------------------------------------------------------------------------------------------

fn is_pure_header_expr_op(op: &BcOp, bf: &BytecodeFunc) -> bool {
    let n_locals = bf.num_locals;
    match *op {
        BcOp::LoadReal { dst, .. }
        | BcOp::LoadLocal { dst, .. }
        | BcOp::Unary {
            dst,
            op: UnaryOp::Neg,
            ..
        }
        | BcOp::Binary {
            dst,
            op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul,
            ..
        }
        | BcOp::FusedElemTernary {
            dst,
            op1: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul,
            op2: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul,
            ..
        } => dst >= n_locals,
        // `ValidateElemConform` preceding a left-associated `FusedElemTernary` (`(n + 1) - 1`)
        // is pure; runtime scalar exactness guarantees conformity.
        BcOp::ValidateElemConform {
            op: BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul,
            ..
        } => true,
        BcOp::CallDirectBegin {
            callee_idx,
            argc: 1,
            has_member_arg: false,
            ..
        } => matches!(
            bf.callee_names[callee_idx as usize].as_ref(),
            "rows" | "cols" | "length"
        ),
        BcOp::CallPushLocal { .. } | BcOp::CallPushTemp { .. } => true,
        BcOp::CallExec { dst: Some(d), .. } => d >= n_locals,
        _ => false,
    }
}

fn collect_named_local_uses(ops: &[BcOp], n_locals: u16, iv_local: u16, out: &mut Vec<u16>) {
    for op in ops {
        let mut uses = [0u16; 5];
        let mut n_use = 0usize;
        let mut defs = [0u16; 2];
        let mut n_def = 0usize;
        collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
        for &r in &uses[..n_use] {
            if r < n_locals && r != iv_local && !out.contains(&r) {
                out.push(r);
            }
        }
    }
}

fn parse_counted_for_induction(
    bf: &BytecodeFunc,
    lm: &BcLoopMeta,
    body_written_locals: &[bool],
) -> Option<ParallelLoopInduction> {
    if lm.kind != BcLoopKind::For {
        return None;
    }
    let header = lm.header_pc as usize;
    let body = lm.body_pc as usize;
    let latch = lm.latch_pc as usize;
    let exit = lm.exit_pc as usize;
    if header >= body || latch >= exit || exit > bf.ops.len() {
        return None;
    }
    if !matches!(bf.ops[exit - 1], BcOp::JumpBack { target } if target == lm.header_pc) {
        return None;
    }
    let latch_ops = &bf.ops[latch..exit - 1];
    if latch_ops.is_empty() {
        return None;
    }
    let (iv_local, step, latch_dim_builtins, mut header_latch_reads) =
        parse_latch_step(bf, latch_ops, body_written_locals)?;
    if body_written_locals[iv_local as usize] {
        return None;
    }

    let BcOp::JumpIfFalse { cond, target, .. } = bf.ops[body - 1] else {
        return None;
    };
    if target != lm.exit_pc || body < header + 2 {
        return None;
    }
    let header_ops = &bf.ops[header..body - 1];
    let BcOp::Binary {
        dst,
        op: raw_cmp,
        lhs,
        rhs,
        ..
    } = *header_ops.last()?
    else {
        return None;
    };
    if dst != cond || dst < bf.num_locals {
        return None;
    }
    if !matches!(
        raw_cmp,
        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
    ) {
        return None;
    }
    let header_prefix = &header_ops[..header_ops.len() - 1];
    for op in header_prefix {
        if !is_pure_header_expr_op(op, bf) {
            return None;
        }
    }

    collect_named_local_uses(header_ops, bf.num_locals, iv_local, &mut header_latch_reads);
    for &l in &header_latch_reads {
        if body_written_locals[l as usize] {
            return None;
        }
    }

    let mut inv_mask = vec![false; bf.num_locals as usize];
    for l in 0..bf.num_locals as usize {
        inv_mask[l] = !body_written_locals[l] && (l as u16) != iv_local;
    }
    let mut tracker = SymTracker::new(bf, Some(iv_local), &inv_mask);
    for (idx, op) in header_prefix.iter().enumerate() {
        let pc = (header + idx) as u32;
        if let Some((_, _, callee_idx, argc, _)) = tracker.step(pc, op).ok()? {
            let name = bf.callee_names[callee_idx as usize].as_ref();
            if argc != 1 || !matches!(name, "rows" | "cols" | "length") {
                return None;
            }
        }
    }
    if !tracker.call_stack.is_empty()
        || !tracker.eol_base_stack.is_empty()
        || !tracker.place_root_stack.is_empty()
    {
        return None;
    }

    let lhs_v = &tracker.regs[lhs as usize];
    let rhs_v = &tracker.regs[rhs as usize];
    let is_plain_iv = |v: &TrackedVal| matches!(v, TrackedVal::Affine(a) if a.is_bare_iv());
    let (cmp, bound) = if is_plain_iv(lhs_v) {
        let b = rhs_v.as_inv()?.clone();
        let c = match raw_cmp {
            BinaryOp::Lt => LoopCmpOp::Lt,
            BinaryOp::Le => LoopCmpOp::Le,
            BinaryOp::Gt => LoopCmpOp::Gt,
            BinaryOp::Ge => LoopCmpOp::Ge,
            _ => unreachable!(),
        };
        (c, b)
    } else if is_plain_iv(rhs_v) {
        let b = lhs_v.as_inv()?.clone();
        let c = match raw_cmp {
            BinaryOp::Lt => LoopCmpOp::Gt,
            BinaryOp::Le => LoopCmpOp::Ge,
            BinaryOp::Gt => LoopCmpOp::Lt,
            BinaryOp::Ge => LoopCmpOp::Le,
            _ => unreachable!(),
        };
        (c, b)
    } else {
        return None;
    };

    let header_dim_builtins = tracker.required_dim_builtins;
    let mut req_dims = header_dim_builtins.clone();
    for &idx in &latch_dim_builtins {
        if !req_dims.contains(&idx) {
            req_dims.push(idx);
        }
    }
    header_latch_reads.sort_unstable();
    let const_i64 = |s: &SymScalar| match s.kind.as_ref() {
        SymScalarKind::Const(bits) => exact_i64_from_real(MataReal::new(f64::from_bits(*bits))),
        _ => None,
    };
    let const_bound = const_i64(&bound);
    let const_step = const_i64(&step);
    Some(ParallelLoopInduction {
        iv_local,
        cmp,
        bound,
        step,
        const_bound,
        const_step,
        header_dim_builtins,
        latch_dim_builtins,
        required_dim_builtins: req_dims,
        header_latch_read_locals: header_latch_reads,
    })
}

#[allow(clippy::type_complexity)]
fn parse_latch_step(
    bf: &BytecodeFunc,
    latch_ops: &[BcOp],
    body_written_locals: &[bool],
) -> Option<(u16, SymScalar, Vec<u16>, Vec<u16>)> {
    if latch_ops.len() == 1
        && let BcOp::IncDecLocal {
            dst: None,
            local,
            op,
        } = latch_ops[0]
    {
        let step = if op.is_increment() {
            SymScalar::const_f64(1.0)
        } else {
            SymScalar::const_f64(-1.0)
        };
        return Some((local, step, Vec::new(), Vec::new()));
    }

    let (iv_local, step_op, cur_reg, rhs_reg, prefix_len) = match latch_ops.last()? {
        BcOp::AssignLocalCompound {
            local,
            op: op @ (BinaryOp::Add | BinaryOp::Sub),
            cur,
            rhs,
            expr_dst: None,
            ..
        } => (*local, *op, *cur, *rhs, latch_ops.len() - 1),
        BcOp::StoreLocal {
            local,
            src,
            expr_dst: None,
            ..
        } if latch_ops.len() >= 2 => {
            let BcOp::Binary {
                dst,
                op: op @ (BinaryOp::Add | BinaryOp::Sub),
                lhs,
                rhs,
                ..
            } = latch_ops[latch_ops.len() - 2]
            else {
                return None;
            };
            if dst != *src || dst < bf.num_locals {
                return None;
            }
            (*local, op, lhs, rhs, latch_ops.len() - 2)
        }
        _ => return None,
    };

    let prefix = &latch_ops[..prefix_len];
    for op in prefix {
        if !is_pure_header_expr_op(op, bf) {
            return None;
        }
    }

    let mut latch_reads = Vec::new();
    collect_named_local_uses(latch_ops, bf.num_locals, iv_local, &mut latch_reads);
    for &l in &latch_reads {
        if body_written_locals[l as usize] {
            return None;
        }
    }

    let mut inv_mask = vec![false; bf.num_locals as usize];
    for l in 0..bf.num_locals as usize {
        inv_mask[l] = !body_written_locals[l] && (l as u16) != iv_local;
    }
    let mut tracker = SymTracker::new(bf, Some(iv_local), &inv_mask);
    for (idx, op) in prefix.iter().enumerate() {
        if let Some((_, _, callee_idx, argc, _)) = tracker.step(idx as u32, op).ok()? {
            let name = bf.callee_names[callee_idx as usize].as_ref();
            if argc != 1 || !matches!(name, "rows" | "cols" | "length") {
                return None;
            }
        }
    }
    if !tracker.call_stack.is_empty()
        || !tracker.eol_base_stack.is_empty()
        || !tracker.place_root_stack.is_empty()
    {
        return None;
    }
    let is_plain_iv = |v: &TrackedVal| matches!(v, TrackedVal::Affine(a) if a.is_bare_iv());
    let cur_v = &tracker.regs[cur_reg as usize];
    let rhs_v = &tracker.regs[rhs_reg as usize];
    let raw_step = if is_plain_iv(cur_v) {
        rhs_v.as_inv()?.clone()
    } else if step_op == BinaryOp::Add && is_plain_iv(rhs_v) {
        cur_v.as_inv()?.clone()
    } else {
        return None;
    };
    let step = if step_op == BinaryOp::Sub {
        SymScalar::try_neg(raw_step)?
    } else {
        raw_step
    };
    Some((iv_local, step, tracker.required_dim_builtins, latch_reads))
}

// ---------------------------------------------------------------------------------------------
// Function-wide O(N) pre-scan, summary & per-loop static analysis
// ---------------------------------------------------------------------------------------------

/// Function-wide facts computed ONCE per `BytecodeFunc` in `O(bf.ops.len())` (eliminates
/// quadratic `loops * ops` scanning on loop-dense functions).
struct FuncPreScan {
    external_locals: Vec<bool>,
    addr_taken_locals: Vec<bool>,
    /// `(target_pc, src_pc)` sorted by `target_pc` for `O(log J)` external-entry jump checks.
    jumps_by_target: Vec<(u32, u32)>,
    /// Earliest PC where local `l` is written or passed by ref/EOL (`u32::MAX` if never).
    first_touch_pc: Vec<u32>,
    /// Latest PC where local `l` is written or passed by ref/EOL (`0` if never).
    last_touch_pc: Vec<u32>,
}

impl FuncPreScan {
    fn build(bf: &BytecodeFunc) -> Option<Self> {
        let n_locals = bf.num_locals as usize;
        let mut external_locals = try_vec_filled(n_locals, false)?;
        let mut addr_taken_locals = try_vec_filled(n_locals, false)?;
        let mut first_touch_pc = try_vec_filled(n_locals, u32::MAX)?;
        let mut last_touch_pc = try_vec_filled(n_locals, 0u32)?;
        let mut jumps_by_target: Vec<(u32, u32)> = Vec::new();
        let mut has_addr_of_eol = false;

        let mark_touch = |l: u16, pc: u32, first: &mut [u32], last: &mut [u32]| {
            let li = l as usize;
            if li < first.len() {
                if pc < first[li] {
                    first[li] = pc;
                }
                if pc > last[li] {
                    last[li] = pc;
                }
            }
        };

        for (pc, op) in bf.ops.iter().enumerate() {
            let pc_u32 = pc as u32;
            match *op {
                BcOp::Jump { target }
                | BcOp::JumpBack { target }
                | BcOp::JumpIfFalse { target, .. }
                | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                    jumps_by_target.push((target, pc_u32));
                }
                BcOp::DeclLocals { decl_idx } => {
                    let grp = &bf.decl_groups[decl_idx as usize];
                    for &(l, _) in &grp.locals {
                        if grp.external && (l as usize) < n_locals {
                            external_locals[l as usize] = true;
                        }
                        mark_touch(l, pc_u32, &mut first_touch_pc, &mut last_touch_pc);
                    }
                }
                BcOp::AddrOfLocal { local, .. } => {
                    if (local as usize) < n_locals {
                        addr_taken_locals[local as usize] = true;
                    }
                    mark_touch(local, pc_u32, &mut first_touch_pc, &mut last_touch_pc);
                }
                BcOp::AddrOfExprOrLoc { .. } => {
                    has_addr_of_eol = true;
                }
                BcOp::CallPushLocal { local }
                | BcOp::EolPushLocal { local, .. }
                | BcOp::TouchLocal { local }
                | BcOp::StoreLocal { local, .. }
                | BcOp::AssignLocalCompound { local, .. }
                | BcOp::IncDecLocal { local, .. }
                | BcOp::AssignIndexLocal { local, .. }
                | BcOp::SetFieldLocal { local, .. }
                | BcOp::PlacePushLocal { local, .. } => {
                    mark_touch(local, pc_u32, &mut first_touch_pc, &mut last_touch_pc);
                }
                _ => {}
            }
        }
        if has_addr_of_eol {
            for op in &bf.ops {
                if let BcOp::EolPushLocal { local, .. } = *op
                    && (local as usize) < n_locals
                {
                    addr_taken_locals[local as usize] = true;
                }
            }
        }
        jumps_by_target.sort_unstable();
        Some(Self {
            external_locals,
            addr_taken_locals,
            jumps_by_target,
            first_touch_pc,
            last_touch_pc,
        })
    }

    /// True iff any jump outside `[header_pc, exit_pc)` targets `(header_pc, exit_pc)`.
    fn has_external_jump_into(&self, header_pc: u32, exit_pc: u32) -> bool {
        let start = self
            .jumps_by_target
            .partition_point(|&(tgt, _)| tgt <= header_pc);
        for &(tgt, src) in &self.jumps_by_target[start..] {
            if tgt >= exit_pc {
                break;
            }
            if src < header_pc || src >= exit_pc {
                return true;
            }
        }
        false
    }

    fn touched_outside_loop(&self, local: u16, header_pc: u32, exit_pc: u32) -> bool {
        let li = local as usize;
        self.first_touch_pc[li] < header_pc || self.last_touch_pc[li] >= exit_pc
    }
}

/// Analyze all `BcLoopKind::For` loops and build the [`BcFuncSummary`] for `bf`.
pub(crate) fn analyze_function(
    bf: &BytecodeFunc,
    exit_live_locals: Option<&HashMap<u32, Vec<u16>>>,
) -> (BcFuncSummary, Vec<ParallelLoopPlan>) {
    let summary = build_func_summary(bf);
    let mut plans = Vec::new();
    let Some(live_map) = exit_live_locals else {
        return (summary, plans);
    };
    if bf.has_goto {
        return (summary, plans);
    }
    let has_any_for = bf.loops.iter().any(|lm| lm.kind == BcLoopKind::For);
    if !has_any_for {
        return (summary, plans);
    }
    let Some(prescan) = FuncPreScan::build(bf) else {
        return (summary, plans);
    };
    let mut ops_budget = MAX_FUNC_ANALYSIS_OPS;
    for lm in &bf.loops {
        if lm.kind != BcLoopKind::For {
            continue;
        }
        let span = lm.exit_pc.saturating_sub(lm.header_pc) as usize;
        if span > ops_budget {
            break;
        }
        ops_budget -= span;
        let live_at_exit = live_map.get(&lm.exit_pc).map(Vec::as_slice);
        if let Ok(plan) = diagnose_for_loop_with_prescan(bf, lm, live_at_exit, &prescan) {
            plans.push(plan);
        }
    }
    (summary, plans)
}

fn is_disallowed_decl_type(ty: Option<&crate::ast::TypeSpec>) -> bool {
    ty.is_some_and(|t| {
        matches!(
            t.eltype,
            Some(ElType::Class(_) | ElType::Struct(_) | ElType::Pointer(_))
        )
    })
}

fn has_backward_non_loop_jump(ops: &[BcOp], start: usize, end: usize) -> bool {
    for (off, op) in ops[start..end].iter().enumerate() {
        let pc = (start + off) as u32;
        match *op {
            BcOp::Jump { target }
            | BcOp::JumpIfFalse { target, .. }
            | BcOp::JumpIfNotOptBuiltin { target, .. }
                if target <= pc =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Exhaustive op purity check for helper summaries (no wildcard arm: adding a new `BcOp` forces
/// an explicit compile-time decision!).
fn classify_summary_op(bf: &BytecodeFunc, op: &BcOp, direct_mutated_params: &mut u32) -> bool {
    match *op {
        // Pure / register / arithmetic / indexing / call-staging / control-flow ops:
        BcOp::LoadReal { .. }
        | BcOp::LoadImag { .. }
        | BcOp::LoadString { .. }
        | BcOp::LoadNull { .. }
        | BcOp::LoadVoid { .. }
        | BcOp::Display { .. }
        | BcOp::LoadLocal { .. }
        | BcOp::TransposeLocal { .. }
        | BcOp::Binary { .. }
        | BcOp::RequireVectorShape
        | BcOp::DimSelAll
        | BcOp::DimSelReg { .. }
        | BcOp::DimSelRange { .. }
        | BcOp::PushLocalShape { .. }
        | BcOp::PushLocalShapeForAssign { .. }
        | BcOp::IndexLocalRead { .. }
        | BcOp::IndexLocalPeekRead { .. }
        | BcOp::SubmatrixLocalRead { .. }
        | BcOp::GetFieldLocal { .. }
        | BcOp::PushFieldLocalShape { .. }
        | BcOp::GetFieldElemLocal { .. }
        | BcOp::EolPushLocal { .. }
        | BcOp::EolPushReg { .. }
        | BcOp::EolStepField { arrow: false, .. }
        | BcOp::EolPushShape
        | BcOp::EolStepIndex
        | BcOp::EolReadSubmatrix { .. }
        | BcOp::EolReadIndex { .. }
        | BcOp::EolToReg { .. }
        | BcOp::PlaceStepField { .. }
        | BcOp::PlacePushShape
        | BcOp::PlaceStepIndex
        | BcOp::PlaceStepSubmatrix { .. }
        | BcOp::PlaceReadTop { .. }
        | BcOp::PlaceWritePop { .. }
        | BcOp::PlaceIncDecPop { .. }
        | BcOp::CallDirectBegin { .. }
        | BcOp::CallPushLocal { .. }
        | BcOp::CallPushEol
        | BcOp::CallPushTemp { .. }
        | BcOp::CallExec { .. }
        | BcOp::TryParallelFor { .. }
        | BcOp::Jump { .. }
        | BcOp::JumpBack { .. }
        | BcOp::JumpIfFalse { .. }
        | BcOp::Return { .. }
        | BcOp::TouchLocal { .. }
        | BcOp::JumpIfNotOptBuiltin { .. }
        | BcOp::ValidateElemConform { .. }
        | BcOp::ValidateTransposable { .. }
        | BcOp::ValidateJTile { .. }
        | BcOp::FusedTransposeMul { .. }
        | BcOp::FusedTransposeReduce { .. }
        | BcOp::FusedTransposeElem { .. }
        | BcOp::FusedColSumProd { .. }
        | BcOp::FusedTileCompare { .. }
        | BcOp::FusedSelectCompare { .. }
        | BcOp::FusedElemTernary { .. } => true,

        BcOp::Unary { op: u_op, .. } => u_op != UnaryOp::Deref,

        // Direct/partial writes to named locals (track formal mutations):
        BcOp::StoreLocal { local, .. }
        | BcOp::AssignLocalCompound { local, .. }
        | BcOp::IncDecLocal { local, .. }
        | BcOp::AssignIndexLocal { local, .. }
        | BcOp::SetFieldLocal { local, .. }
        | BcOp::PlacePushLocal { local, .. } => {
            if local < bf.num_params {
                *direct_mutated_params |= 1u32 << local;
            }
            true
        }

        BcOp::DeclLocals { decl_idx } => {
            let grp = &bf.decl_groups[decl_idx as usize];
            if grp.external || is_disallowed_decl_type(grp.ty.as_ref()) {
                return false;
            }
            for &(l, _) in &grp.locals {
                if l < bf.num_params {
                    *direct_mutated_params |= 1u32 << l;
                }
            }
            true
        }

        // Statically disqualifying ops (pointers, derefs, method/indirect calls, invalid control):
        BcOp::LoadFuncAddr { .. }
        | BcOp::AddrOfLocal { .. }
        | BcOp::AddrOfExprOrLoc { .. }
        | BcOp::AddrOfTemp { .. }
        | BcOp::EolPushDeref { .. }
        | BcOp::EolStepField { arrow: true, .. }
        | BcOp::PlacePushDeref { .. }
        | BcOp::PlacePushArrow { .. }
        | BcOp::NotAssignable
        | BcOp::CopyClass { .. }
        | BcOp::CallMethodBegin { .. }
        | BcOp::CallIndirectBegin { .. }
        | BcOp::UnresolvedGoto { .. }
        | BcOp::BreakOutsideLoop
        | BcOp::ContinueOutsideLoop => false,
    }
}

/// Build the compile-time purity & call summary for a user function.
fn build_func_summary(bf: &BytecodeFunc) -> BcFuncSummary {
    if bf.has_goto
        || bf.num_params > 16
        || bf.ops.is_empty()
        || has_backward_non_loop_jump(&bf.ops, 0, bf.ops.len())
    {
        return BcFuncSummary::default();
    }
    let mut direct_mutated_params: u32 = 0;
    for op in &bf.ops {
        if !classify_summary_op(bf, op, &mut direct_mutated_params) {
            return BcFuncSummary::default();
        }
    }

    let Some(cfg) = SubCfg::build(&bf.ops, 0, bf.ops.len() as u32, true) else {
        return BcFuncSummary::default();
    };
    let mut param_inv = vec![false; bf.num_locals as usize];
    for (p, slot) in param_inv
        .iter_mut()
        .enumerate()
        .take(bf.num_params as usize)
    {
        if (direct_mutated_params & (1u32 << p)) == 0 {
            *slot = true;
        }
    }
    let Ok((call_sites, required_dim_builtins)) =
        extract_call_sites_in_range(bf, &cfg, 0, None, &param_inv, &bf.loops)
    else {
        return BcFuncSummary::default();
    };

    BcFuncSummary {
        structurally_pure: true,
        direct_mutated_params,
        call_sites,
        required_dim_builtins,
    }
}

/// Analyze a single `BcLoopKind::For` loop and return either a sound [`ParallelLoopPlan`] or an
/// exact [`ParallelRejectReason`] (used by tests and `analyze_function`).
#[cfg(test)]
pub(crate) fn diagnose_for_loop(
    bf: &BytecodeFunc,
    lm: &BcLoopMeta,
    live_at_exit: Option<&[u16]>,
) -> Result<ParallelLoopPlan, ParallelRejectReason> {
    let prescan = FuncPreScan::build(bf).ok_or(ParallelRejectReason::TooManyBasicBlocks)?;
    diagnose_for_loop_with_prescan(bf, lm, live_at_exit, &prescan)
}

fn diagnose_for_loop_with_prescan(
    bf: &BytecodeFunc,
    lm: &BcLoopMeta,
    live_at_exit: Option<&[u16]>,
    prescan: &FuncPreScan,
) -> Result<ParallelLoopPlan, ParallelRejectReason> {
    let Some(live_at_exit) = live_at_exit else {
        return Err(ParallelRejectReason::LivenessUnavailable);
    };
    if lm.kind != BcLoopKind::For {
        return Err(ParallelRejectReason::NonCountedFor);
    }
    if bf.has_goto {
        return Err(ParallelRejectReason::EarlyExitOrEscapingJump);
    }
    let body_start = lm.body_pc as usize;
    let body_end = lm.latch_pc as usize;
    let n_locals = bf.num_locals as usize;
    if body_start > body_end || (lm.exit_pc as usize) > bf.ops.len() {
        return Err(ParallelRejectReason::NonCountedFor);
    }
    if has_backward_non_loop_jump(&bf.ops, lm.header_pc as usize, lm.exit_pc as usize) {
        return Err(ParallelRejectReason::EarlyExitOrEscapingJump);
    }
    if prescan.has_external_jump_into(lm.header_pc, lm.exit_pc) {
        return Err(ParallelRejectReason::EarlyExitOrEscapingJump);
    }

    // Scan `[body_pc, latch_pc)` with an EXHAUSTIVE match over all `BcOp` variants (no wildcard!).
    let mut body_written = vec![false; n_locals];
    let mut body_read = vec![false; n_locals];
    let mut has_inner_loop = false;
    for inner in &bf.loops {
        if inner.header_pc >= lm.body_pc && inner.exit_pc <= lm.latch_pc {
            has_inner_loop = true;
        }
    }

    for op in &bf.ops[body_start..body_end] {
        match *op {
            // Explicitly admitted pure/register/arithmetic/indexing/call-staging ops:
            BcOp::LoadReal { .. }
            | BcOp::LoadImag { .. }
            | BcOp::LoadString { .. }
            | BcOp::LoadNull { .. }
            | BcOp::LoadVoid { .. }
            | BcOp::Display { .. }
            | BcOp::LoadLocal { .. }
            | BcOp::StoreLocal { .. }
            | BcOp::TransposeLocal { .. }
            | BcOp::Binary { .. }
            | BcOp::AssignLocalCompound { .. }
            | BcOp::IncDecLocal { .. }
            | BcOp::RequireVectorShape
            | BcOp::DimSelAll
            | BcOp::DimSelReg { .. }
            | BcOp::DimSelRange { .. }
            | BcOp::PushLocalShape { .. }
            | BcOp::PushLocalShapeForAssign { .. }
            | BcOp::IndexLocalRead { .. }
            | BcOp::IndexLocalPeekRead { .. }
            | BcOp::AssignIndexLocal { .. }
            | BcOp::SubmatrixLocalRead { .. }
            | BcOp::GetFieldLocal { .. }
            | BcOp::SetFieldLocal { .. }
            | BcOp::PushFieldLocalShape { .. }
            | BcOp::GetFieldElemLocal { .. }
            | BcOp::EolPushLocal { .. }
            | BcOp::EolPushReg { .. }
            | BcOp::EolStepField { arrow: false, .. }
            | BcOp::EolPushShape
            | BcOp::EolStepIndex
            | BcOp::EolReadSubmatrix { .. }
            | BcOp::EolReadIndex { .. }
            | BcOp::EolToReg { .. }
            | BcOp::PlacePushLocal { .. }
            | BcOp::PlaceStepField { .. }
            | BcOp::PlacePushShape
            | BcOp::PlaceStepIndex
            | BcOp::PlaceStepSubmatrix { .. }
            | BcOp::PlaceReadTop { .. }
            | BcOp::PlaceWritePop { .. }
            | BcOp::PlaceIncDecPop { .. }
            | BcOp::CallDirectBegin { .. }
            | BcOp::CallPushLocal { .. }
            | BcOp::CallPushEol
            | BcOp::CallPushTemp { .. }
            | BcOp::CallExec { .. }
            | BcOp::TryParallelFor { .. }
            | BcOp::TouchLocal { .. }
            | BcOp::ValidateElemConform { .. }
            | BcOp::ValidateTransposable { .. }
            | BcOp::ValidateJTile { .. }
            | BcOp::FusedTransposeMul { .. }
            | BcOp::FusedTransposeReduce { .. }
            | BcOp::FusedTransposeElem { .. }
            | BcOp::FusedColSumProd { .. }
            | BcOp::FusedTileCompare { .. }
            | BcOp::FusedSelectCompare { .. }
            | BcOp::FusedElemTernary { .. } => {}

            BcOp::Unary { op: u_op, .. } => {
                if u_op == UnaryOp::Deref {
                    return Err(ParallelRejectReason::PointerOrDerefOp);
                }
            }
            BcOp::DeclLocals { decl_idx } => {
                let grp = &bf.decl_groups[decl_idx as usize];
                if grp.external {
                    return Err(ParallelRejectReason::ExternalGlobalAccess);
                }
                if is_disallowed_decl_type(grp.ty.as_ref()) {
                    return Err(ParallelRejectReason::PointerOrDerefOp);
                }
            }
            BcOp::LoadFuncAddr { .. }
            | BcOp::AddrOfLocal { .. }
            | BcOp::AddrOfExprOrLoc { .. }
            | BcOp::AddrOfTemp { .. }
            | BcOp::EolPushDeref { .. }
            | BcOp::EolStepField { arrow: true, .. }
            | BcOp::PlacePushDeref { .. }
            | BcOp::PlacePushArrow { .. }
            | BcOp::CopyClass { .. }
            | BcOp::NotAssignable => {
                return Err(ParallelRejectReason::PointerOrDerefOp);
            }
            BcOp::CallMethodBegin { .. } | BcOp::CallIndirectBegin { .. } => {
                return Err(ParallelRejectReason::DynamicOrMethodCall);
            }
            BcOp::Return { .. }
            | BcOp::UnresolvedGoto { .. }
            | BcOp::BreakOutsideLoop
            | BcOp::ContinueOutsideLoop => {
                return Err(ParallelRejectReason::EarlyExitOrEscapingJump);
            }
            BcOp::Jump { target }
            | BcOp::JumpBack { target }
            | BcOp::JumpIfFalse { target, .. }
            | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                if target < lm.body_pc || target > lm.latch_pc {
                    return Err(ParallelRejectReason::EarlyExitOrEscapingJump);
                }
            }
        }

        let mut uses = [0u16; 5];
        let mut n_use = 0usize;
        let mut defs = [0u16; 2];
        let mut n_def = 0usize;
        collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
        match *op {
            BcOp::PushLocalShapeForAssign {
                compound: false, ..
            } => {}
            BcOp::AssignIndexLocal { local, rhs, .. } => {
                if (rhs as usize) < n_locals {
                    body_read[rhs as usize] = true;
                }
                body_written[local as usize] = true;
            }
            _ => {
                for &r in &uses[..n_use] {
                    if (r as usize) < n_locals {
                        body_read[r as usize] = true;
                    }
                }
            }
        }
        record_op_local_writes(bf, op, &mut body_written);
    }

    let induction = parse_counted_for_induction(bf, lm, &body_written)
        .ok_or(ParallelRejectReason::NonCountedFor)?;
    let iv_local = induction.iv_local;
    if body_written[iv_local as usize] {
        return Err(ParallelRejectReason::InductionVarModifiedInBody);
    }

    // Reject if ANY `external` global is touched anywhere in `[header_pc, exit_pc)` or ANY
    // address-taken local is written in `[header_pc, exit_pc)`.
    if prescan.external_locals[iv_local as usize] {
        return Err(ParallelRejectReason::ExternalGlobalAccess);
    }
    if prescan.addr_taken_locals[iv_local as usize] {
        return Err(ParallelRejectReason::PointerOrDerefOp);
    }
    for &l in &induction.header_latch_read_locals {
        if prescan.external_locals[l as usize] {
            return Err(ParallelRejectReason::ExternalGlobalAccess);
        }
    }
    for l in 0..n_locals {
        if prescan.external_locals[l] && (body_read[l] || body_written[l]) {
            return Err(ParallelRejectReason::ExternalGlobalAccess);
        }
        if prescan.addr_taken_locals[l] && body_written[l] {
            return Err(ParallelRejectReason::PointerOrDerefOp);
        }
    }

    let cfg = SubCfg::build(&bf.ops, lm.body_pc, lm.latch_pc, false)
        .ok_or(ParallelRejectReason::TooManyBasicBlocks)?;
    if !cfg.reachable[cfg.exit_bb] || !cfg.can_reach_exit[0] {
        return Err(ParallelRejectReason::UnreachableLatch);
    }

    let (upward_exposed_use, must_def_at_latch) = compute_must_def_and_upward_uses(bf, &cfg)
        .ok_or(ParallelRejectReason::TooManyBasicBlocks)?;

    let mut invariant_locals = vec![false; n_locals];
    for l in 0..n_locals {
        invariant_locals[l] = !body_written[l] && (l as u16) != iv_local;
    }

    let mut private_locals = Vec::new();
    let mut live_out_privates = Vec::new();
    let mut reused_private_locals = Vec::new();
    let mut candidate_disjoint = Vec::new();
    let mut candidate_reduction = Vec::new();

    for l in 0..n_locals {
        if !body_written[l] {
            continue;
        }
        let lu = l as u16;
        if !upward_exposed_use[l] {
            private_locals.push(lu);
            if prescan.touched_outside_loop(lu, lm.header_pc, lm.exit_pc) {
                reused_private_locals.push(lu);
            }
            let is_live_out = live_at_exit.contains(&lu) || lu < bf.num_params;
            if is_live_out {
                if must_def_at_latch[l] {
                    live_out_privates.push(lu);
                } else {
                    return Err(ParallelRejectReason::LiveOutMayDefPrivate(lu));
                }
            }
        } else if !body_read[l] {
            candidate_disjoint.push(lu);
        } else {
            candidate_reduction.push(lu);
        }
    }

    let mut disjoint_outputs = Vec::new();
    let mut disjoint_dim_builtins = Vec::new();
    if !candidate_disjoint.is_empty() {
        disjoint_outputs = analyze_disjoint_outputs(
            bf,
            &cfg,
            lm,
            iv_local,
            &invariant_locals,
            &candidate_disjoint,
            &mut disjoint_dim_builtins,
        )?;
    }

    let mut reductions = Vec::new();
    if !candidate_reduction.is_empty() {
        reductions = analyze_ordered_reductions(bf, &cfg, lm, &candidate_reduction)?;
    }

    let mut header_latch_locals = induction.header_latch_read_locals.clone();
    induction.bound.collect_locals(&mut header_latch_locals);
    induction.step.collect_locals(&mut header_latch_locals);
    for d in &disjoint_outputs {
        if header_latch_locals.contains(&d.local) {
            return Err(ParallelRejectReason::InconsistentDisjointOutput(d.local));
        }
    }
    for r in &reductions {
        if header_latch_locals.contains(&r.local) {
            return Err(ParallelRejectReason::MixedOrNestedReduction(r.local));
        }
    }

    let mut read_only_locals = Vec::new();
    for &l in &header_latch_locals {
        if l != iv_local && !read_only_locals.contains(&l) {
            read_only_locals.push(l);
        }
    }
    for l in 0..n_locals {
        let lu = l as u16;
        if invariant_locals[l] && body_read[l] && !read_only_locals.contains(&lu) {
            read_only_locals.push(lu);
        }
    }
    read_only_locals.sort_unstable();

    let inner_loops: Vec<BcLoopMeta> = bf
        .loops
        .iter()
        .copied()
        .filter(|inner| inner.header_pc >= lm.body_pc && inner.exit_pc <= lm.latch_pc)
        .collect();
    let (call_sites, call_dim_builtins) = extract_call_sites_in_range(
        bf,
        &cfg,
        lm.body_pc,
        Some(iv_local),
        &invariant_locals,
        &inner_loops,
    )?;

    let disjoint_set: HashSet<u16> = disjoint_outputs.iter().map(|d| d.local).collect();
    let reduction_set: HashSet<u16> = reductions.iter().map(|r| r.local).collect();
    for site in &call_sites {
        for arg in &site.args {
            if let Some(l) = arg.base_local() {
                if disjoint_set.contains(&l) {
                    return Err(ParallelRejectReason::InconsistentDisjointOutput(l));
                }
                if reduction_set.contains(&l) {
                    return Err(ParallelRejectReason::MixedOrNestedReduction(l));
                }
            }
        }
    }

    let mut required_dim_builtins = induction.required_dim_builtins.clone();
    for idx in disjoint_dim_builtins
        .into_iter()
        .chain(call_dim_builtins.into_iter())
    {
        if !required_dim_builtins.contains(&idx) {
            required_dim_builtins.push(idx);
        }
    }

    let mut writable_locals = vec![iv_local];
    for &l in &live_out_privates {
        writable_locals.push(l);
    }
    for d in &disjoint_outputs {
        writable_locals.push(d.local);
    }
    for r in &reductions {
        writable_locals.push(r.local);
    }
    writable_locals.sort_unstable();
    writable_locals.dedup();

    let mut all_touched_locals = writable_locals.clone();
    all_touched_locals.extend_from_slice(&read_only_locals);
    all_touched_locals.extend_from_slice(&private_locals);
    all_touched_locals.sort_unstable();
    all_touched_locals.dedup();

    Ok(ParallelLoopPlan {
        entry_pc: lm.entry_pc,
        header_pc: lm.header_pc,
        body_pc: lm.body_pc,
        latch_pc: lm.latch_pc,
        exit_pc: lm.exit_pc,
        induction,
        read_only_locals,
        private_locals,
        live_out_privates,
        reused_private_locals,
        disjoint_outputs,
        reductions,
        writable_locals,
        all_touched_locals,
        call_sites,
        required_dim_builtins,
        has_inner_loop,
    })
}

/// Forward must-def dataflow + upward-exposed use analysis over `cfg` (all fallibly allocated).
///
/// NOTE: `BcOp::DeclLocals` is treated as a full overwrite (kill) ONLY because `vm_bc.rs`
/// unconditionally overwrites each declared local with its type default on every execution
/// (`BcOp::DeclLocals` calls `bc_write_local(..., default)`).
fn compute_must_def_and_upward_uses(
    bf: &BytecodeFunc,
    cfg: &SubCfg,
) -> Option<(Vec<bool>, Vec<bool>)> {
    let n_locals = bf.num_locals as usize;
    let n_bb = cfg.bb_starts.len();
    let total = n_bb + 1;
    let words = n_locals.div_ceil(64).max(1);
    let rem = n_locals % 64;
    let last_mask = if n_locals == 0 {
        0u64
    } else if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    };

    let mut bb_gen = try_bit_matrix(total, words, 0u64, u64::MAX)?;
    for (bb, gen_row) in bb_gen.iter_mut().enumerate().take(n_bb) {
        let s = cfg.bb_starts[bb] as usize;
        let e = cfg.bb_ends[bb] as usize;
        for op in &bf.ops[s..e] {
            match *op {
                BcOp::StoreLocal { local, .. } => {
                    set_bit(gen_row, local as usize);
                }
                BcOp::DeclLocals { decl_idx } => {
                    for &(l, _) in &bf.decl_groups[decl_idx as usize].locals {
                        set_bit(gen_row, l as usize);
                    }
                }
                _ => {}
            }
        }
    }

    let mut md_in = try_bit_matrix(total, words, 0u64, u64::MAX)?;
    let mut md_out = try_bit_matrix(total, words, u64::MAX, last_mask)?;
    md_out[0].copy_from_slice(&bb_gen[0]);
    let mut new_in = try_vec_filled(words, 0u64)?;
    let mut new_out = try_vec_filled(words, 0u64)?;
    let mut changed = true;
    while changed {
        changed = false;
        for bb in 0..total {
            if !cfg.reachable[bb] {
                continue;
            }
            if bb == 0 {
                new_in.fill(0);
            } else {
                new_in.fill(u64::MAX);
                new_in[words - 1] &= last_mask;
                let mut any = false;
                for &p in &cfg.preds[bb] {
                    if !cfg.reachable[p] {
                        continue;
                    }
                    any = true;
                    for w in 0..words {
                        new_in[w] &= md_out[p][w];
                    }
                }
                if !any {
                    new_in.fill(0);
                }
            }
            for w in 0..words {
                new_out[w] = new_in[w] | bb_gen[bb][w];
            }
            if new_in != md_in[bb] || new_out != md_out[bb] {
                md_in[bb].copy_from_slice(&new_in);
                md_out[bb].copy_from_slice(&new_out);
                changed = true;
            }
        }
    }

    let mut upward_exposed = try_vec_filled(n_locals, false)?;
    let mut cur = try_vec_filled(words, 0u64)?;
    for (bb, in_row) in md_in.iter().enumerate().take(n_bb) {
        if !cfg.reachable[bb] {
            continue;
        }
        cur.copy_from_slice(in_row);
        let s = cfg.bb_starts[bb] as usize;
        let e = cfg.bb_ends[bb] as usize;
        for op in &bf.ops[s..e] {
            let mut uses = [0u16; 5];
            let mut n_use = 0usize;
            let mut defs = [0u16; 2];
            let mut n_def = 0usize;
            collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
            for &r in &uses[..n_use] {
                if (r as usize) < n_locals && !has_bit(&cur, r as usize) {
                    upward_exposed[r as usize] = true;
                }
            }
            match *op {
                BcOp::AssignIndexLocal { local, .. }
                | BcOp::SetFieldLocal { local, .. }
                | BcOp::PlacePushLocal { local, .. } => {
                    if !has_bit(&cur, local as usize) {
                        upward_exposed[local as usize] = true;
                    }
                }
                _ => {}
            }
            match *op {
                BcOp::StoreLocal { local, .. } => {
                    set_bit(&mut cur, local as usize);
                }
                BcOp::DeclLocals { decl_idx } => {
                    for &(l, _) in &bf.decl_groups[decl_idx as usize].locals {
                        set_bit(&mut cur, l as usize);
                    }
                }
                _ => {}
            }
        }
    }

    let mut must_def_at_latch = try_vec_filled(n_locals, false)?;
    for (l, slot) in must_def_at_latch.iter_mut().enumerate() {
        *slot = has_bit(&md_in[cfg.exit_bb], l);
    }
    Some((upward_exposed, must_def_at_latch))
}

fn analyze_disjoint_outputs(
    bf: &BytecodeFunc,
    cfg: &SubCfg,
    lm: &BcLoopMeta,
    iv_local: u16,
    invariant_locals: &[bool],
    candidates: &[u16],
    required_dim_builtins: &mut Vec<u16>,
) -> Result<Vec<DisjointOutputInfo>, ParallelRejectReason> {
    let cand_set: HashSet<u16> = candidates.iter().copied().collect();
    let mut infos: HashMap<u16, DisjointOutputInfo> = HashMap::new();

    let body_start = lm.body_pc as usize;
    let body_end = lm.latch_pc as usize;
    for op in &bf.ops[body_start..body_end] {
        match *op {
            BcOp::StoreLocal { local, .. }
            | BcOp::AssignLocalCompound { local, .. }
            | BcOp::IncDecLocal { local, .. }
            | BcOp::SetFieldLocal { local, .. }
            | BcOp::PlacePushLocal { local, .. }
                if cand_set.contains(&local) =>
            {
                return Err(ParallelRejectReason::UnsupportedWriteTarget(local));
            }
            BcOp::PushLocalShapeForAssign {
                local,
                compound: true,
            } if cand_set.contains(&local) => {
                return Err(ParallelRejectReason::InconsistentDisjointOutput(local));
            }
            BcOp::DeclLocals { decl_idx } => {
                for &(l, _) in &bf.decl_groups[decl_idx as usize].locals {
                    if cand_set.contains(&l) {
                        return Err(ParallelRejectReason::UnsupportedWriteTarget(l));
                    }
                }
            }
            _ => {}
        }
    }

    #[derive(Clone, PartialEq, Eq)]
    enum SymDimSel {
        All,
        SingleReg(TrackedVal),
        Range,
        Other,
    }
    #[derive(Clone, PartialEq, Eq)]
    struct ShapeEntry {
        assign_target: Option<(u16, u32)>,
    }
    #[derive(Clone, Default)]
    struct DisjointBlockState {
        sym: SymStacksSnapshot,
        shape_stack: Vec<ShapeEntry>,
        dim_stack: Vec<SymDimSel>,
        single_axis_flag: Vec<bool>,
    }
    impl DisjointBlockState {
        fn is_empty(&self) -> bool {
            self.sym.is_empty()
                && self.shape_stack.is_empty()
                && self.dim_stack.is_empty()
                && self.single_axis_flag.is_empty()
        }
        fn merge_from(&mut self, src: &Self) -> Result<(), ParallelRejectReason> {
            self.sym.merge_from(&src.sym)?;
            if self.shape_stack != src.shape_stack
                || self.single_axis_flag != src.single_axis_flag
                || self.dim_stack.len() != src.dim_stack.len()
            {
                return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack);
            }
            for (dd, sd) in self.dim_stack.iter_mut().zip(src.dim_stack.iter()) {
                if dd != sd {
                    *dd = SymDimSel::Other;
                }
            }
            Ok(())
        }
    }

    let n_bb = cfg.bb_starts.len();
    let mut bb_entry: Vec<Option<DisjointBlockState>> = vec![None; n_bb];
    if n_bb > 0 {
        bb_entry[0] = Some(DisjointBlockState::default());
    }

    let mut tracker = SymTracker::new(bf, Some(iv_local), invariant_locals);
    for bb in 0..n_bb {
        if !cfg.reachable[bb] {
            continue;
        }
        tracker.reset_non_invariants();
        let state = bb_entry[bb].take().unwrap_or_default();
        tracker.restore_stacks(&state.sym);
        let mut shape_stack = state.shape_stack;
        let mut dim_stack = state.dim_stack;
        let mut single_axis_flag = state.single_axis_flag;

        let s = cfg.bb_starts[bb] as usize;
        let e = cfg.bb_ends[bb] as usize;
        for (off, op) in bf.ops[s..e].iter().enumerate() {
            let pc = (s + off) as u32;
            match *op {
                BcOp::PushLocalShape { .. }
                | BcOp::PushFieldLocalShape { .. }
                | BcOp::EolPushShape
                | BcOp::PlacePushShape => {
                    shape_stack.push(ShapeEntry {
                        assign_target: None,
                    });
                    single_axis_flag.push(false);
                }
                BcOp::PushLocalShapeForAssign { local, compound } => {
                    shape_stack.push(ShapeEntry {
                        assign_target: (!compound && cand_set.contains(&local))
                            .then_some((local, pc)),
                    });
                    single_axis_flag.push(false);
                }
                BcOp::RequireVectorShape => {
                    if let Some(flag) = single_axis_flag.last_mut() {
                        *flag = true;
                    }
                }
                BcOp::DimSelAll => dim_stack.push(SymDimSel::All),
                BcOp::DimSelReg { reg, axis, .. } => {
                    let v = tracker.regs[reg as usize].clone();
                    if axis == 2 {
                        dim_stack.push(SymDimSel::SingleReg(v.clone()));
                        dim_stack.push(SymDimSel::SingleReg(v));
                    } else {
                        dim_stack.push(SymDimSel::SingleReg(v));
                    }
                }
                BcOp::DimSelRange { axis, .. } => {
                    if axis == 2 {
                        dim_stack.push(SymDimSel::Range);
                        dim_stack.push(SymDimSel::Range);
                    } else {
                        dim_stack.push(SymDimSel::Range);
                    }
                }
                BcOp::IndexLocalRead { .. }
                | BcOp::GetFieldElemLocal { .. }
                | BcOp::EolStepIndex
                | BcOp::EolReadIndex { .. }
                | BcOp::PlaceStepIndex => {
                    let _ = dim_stack.pop();
                    let _ = dim_stack.pop();
                    let _ = shape_stack.pop();
                    let _ = single_axis_flag.pop();
                }
                BcOp::AssignIndexLocal { local, .. } => {
                    let cols = dim_stack.pop();
                    let rows = dim_stack.pop();
                    let shape = shape_stack.pop();
                    let is_single = single_axis_flag.pop().unwrap_or(false);
                    if cand_set.contains(&local) {
                        let (
                            Some(rows),
                            Some(cols),
                            Some(ShapeEntry {
                                assign_target: Some((tgt_local, _)),
                            }),
                        ) = (rows, cols, shape)
                        else {
                            return Err(ParallelRejectReason::InconsistentDisjointOutput(local));
                        };
                        if tgt_local != local {
                            return Err(ParallelRejectReason::InconsistentDisjointOutput(local));
                        }
                        let (axis, affine) = if is_single {
                            let SymDimSel::SingleReg(v) = rows else {
                                return Err(ParallelRejectReason::InconsistentDisjointOutput(
                                    local,
                                ));
                            };
                            let Some(aff) = v.as_affine().cloned() else {
                                return Err(ParallelRejectReason::InconsistentDisjointOutput(
                                    local,
                                ));
                            };
                            (DisjointAxis::Single, aff)
                        } else {
                            let row_aff = match &rows {
                                SymDimSel::SingleReg(v) => v.as_affine().cloned(),
                                _ => None,
                            };
                            let col_aff = match &cols {
                                SymDimSel::SingleReg(v) => v.as_affine().cloned(),
                                _ => None,
                            };
                            let existing_axis = infos.get(&local).map(|info| info.axis);
                            match (existing_axis, row_aff, col_aff) {
                                (Some(DisjointAxis::Col), _, Some(ca)) => (DisjointAxis::Col, ca),
                                (_, Some(ra), _) => (DisjointAxis::Row, ra),
                                (_, None, Some(ca)) => (DisjointAxis::Col, ca),
                                _ => {
                                    return Err(ParallelRejectReason::InconsistentDisjointOutput(
                                        local,
                                    ));
                                }
                            }
                        };
                        match infos.get_mut(&local) {
                            Some(info) => {
                                if info.axis != axis || info.index != affine {
                                    return Err(ParallelRejectReason::InconsistentDisjointOutput(
                                        local,
                                    ));
                                }
                            }
                            None => {
                                infos.insert(
                                    local,
                                    DisjointOutputInfo {
                                        local,
                                        axis,
                                        index: affine,
                                    },
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
            if tracker.step(pc, op).is_err() {
                return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack);
            }
        }

        let out_state = DisjointBlockState {
            sym: tracker.snapshot_stacks(),
            shape_stack,
            dim_stack,
            single_axis_flag,
        };
        for &succ in &cfg.succs[bb] {
            if succ == cfg.exit_bb {
                if let Some(l) = out_state
                    .shape_stack
                    .iter()
                    .find_map(|s| s.assign_target.map(|(l, _)| l))
                {
                    return Err(ParallelRejectReason::InconsistentDisjointOutput(l));
                }
                if !out_state.is_empty() {
                    return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack);
                }
                continue;
            }
            if succ <= bb {
                if !out_state.is_empty() {
                    return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack);
                }
                continue;
            }
            match bb_entry[succ].as_mut() {
                None => bb_entry[succ] = Some(out_state.clone()),
                Some(prev) => prev.merge_from(&out_state)?,
            }
        }
    }

    for &idx in &tracker.required_dim_builtins {
        if !required_dim_builtins.contains(&idx) {
            required_dim_builtins.push(idx);
        }
    }

    let mut out = Vec::with_capacity(candidates.len());
    for &c in candidates {
        let Some(info) = infos.remove(&c) else {
            return Err(ParallelRejectReason::InconsistentDisjointOutput(c));
        };
        out.push(info);
    }
    Ok(out)
}

/// Verify all `OrderedReduction` candidates in a single indexed pass over `[body_pc, latch_pc)`.
fn analyze_ordered_reductions(
    bf: &BytecodeFunc,
    cfg: &SubCfg,
    lm: &BcLoopMeta,
    candidates: &[u16],
) -> Result<Vec<OrderedReductionInfo>, ParallelRejectReason> {
    let body_start = lm.body_pc as usize;
    let body_end = lm.latch_pc as usize;
    let cand_set: HashSet<u16> = candidates.iter().copied().collect();

    // Index every PC mentioning each candidate local ONCE in O(body_ops) (eliminates O(C * body)).
    let mut mentions_by_cand: HashMap<u16, Vec<u32>> = HashMap::with_capacity(candidates.len());
    let mut cand_loads_by_local: HashMap<u16, Vec<(u16, u32)>> =
        HashMap::with_capacity(candidates.len());
    for (off, op) in bf.ops[body_start..body_end].iter().enumerate() {
        let pc = (body_start + off) as u32;
        let mut uses = [0u16; 5];
        let mut n_use = 0usize;
        let mut defs = [0u16; 2];
        let mut n_def = 0usize;
        collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
        if let BcOp::LoadLocal { dst, local: src_l } = *op
            && dst >= bf.num_locals
            && cand_set.contains(&src_l)
        {
            cand_loads_by_local
                .entry(src_l)
                .or_default()
                .push((dst, pc));
        }
        for &r in uses[..n_use].iter().chain(defs[..n_def].iter()) {
            if cand_set.contains(&r) {
                let v = mentions_by_cand.entry(r).or_default();
                if v.last().copied() != Some(pc) {
                    v.push(pc);
                }
            }
        }
        match *op {
            BcOp::DeclLocals { decl_idx } => {
                for &(l, _) in &bf.decl_groups[decl_idx as usize].locals {
                    if cand_set.contains(&l) {
                        let v = mentions_by_cand.entry(l).or_default();
                        if v.last().copied() != Some(pc) {
                            v.push(pc);
                        }
                    }
                }
            }
            BcOp::CallExec {
                local_uses_start,
                local_uses_len,
                ..
            } => {
                let s = local_uses_start as usize;
                let e = s + local_uses_len as usize;
                for &l in &bf.call_local_uses[s..e] {
                    if cand_set.contains(&l) {
                        let v = mentions_by_cand.entry(l).or_default();
                        if v.last().copied() != Some(pc) {
                            v.push(pc);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Exact CFG dominance check (`bb_a` dominates `bb_b` from entry BB 0).
    let n_bbs = cfg.bb_starts.len();
    let bb_dominates = |bb_a: usize, bb_b: usize| -> bool {
        if bb_a == bb_b || bb_a == 0 {
            return true;
        }
        let mut seen = vec![false; n_bbs];
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(u) = stack.pop() {
            if u == bb_b {
                return false;
            }
            for &v in &cfg.succs[u] {
                if v < n_bbs && v != bb_a && !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        true
    };

    // Exact CFG liveness check: returns `true` iff `reg` is NEVER used on any path starting at
    // `(start_bb, start_pc)` before being redefined (or exiting the loop body).
    let reg_is_dead_after = |start_bb: usize, start_pc: usize, reg: u16| -> bool {
        let scan_slice = |ops_slice: &[BcOp]| -> Option<bool> {
            for op in ops_slice {
                let mut uses = [0u16; 5];
                let mut n_use = 0usize;
                let mut defs = [0u16; 2];
                let mut n_def = 0usize;
                collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
                if uses[..n_use].contains(&reg) {
                    return Some(false);
                }
                if defs[..n_def].contains(&reg) {
                    return Some(true);
                }
            }
            None
        };
        let end_first = cfg.bb_ends[start_bb] as usize;
        if let Some(dead) = scan_slice(&bf.ops[start_pc..end_first]) {
            return dead;
        }
        let mut seen = vec![false; n_bbs];
        let mut stack: Vec<usize> = cfg.succs[start_bb]
            .iter()
            .copied()
            .filter(|&v| v < n_bbs)
            .collect();
        while let Some(bb) = stack.pop() {
            if seen[bb] {
                continue;
            }
            seen[bb] = true;
            let s = cfg.bb_starts[bb] as usize;
            let e = cfg.bb_ends[bb] as usize;
            match scan_slice(&bf.ops[s..e]) {
                Some(false) => return false,
                Some(true) => continue,
                None => {
                    for &nxt in &cfg.succs[bb] {
                        if nxt < n_bbs && !seen[nxt] {
                            stack.push(nxt);
                        }
                    }
                }
            }
        }
        true
    };

    let resolve_cross_block_load =
        |local: u16, reg: u16, use_pc: u32, use_bb: usize, mentioned_pcs: &[u32]| -> Option<u32> {
            if reg < bf.num_locals {
                return None;
            }
            let loads = cand_loads_by_local.get(&local)?;
            // Find the latest `LoadLocal { dst: reg, local }` strictly before `use_pc`.
            let lpc = loads
                .iter()
                .rev()
                .find(|&&(d, p)| d == reg && p < use_pc)
                .map(|&(_, p)| p)?;
            let load_bb = cfg.bb_of_pc(lpc, lm.body_pc);
            if load_bb == use_bb
                || !cfg.reachable[load_bb]
                || cfg.in_cycle_bb[load_bb]
                || !bb_dominates(load_bb, use_bb)
            {
                return None;
            }
            // Every path from `load_bb` must reach `use_bb` without reading/writing `reg`, touching
            // `local`, or escaping around `use_bb`.
            let next_idx = mentioned_pcs.partition_point(|&mpc| mpc <= lpc);
            if mentioned_pcs.get(next_idx).is_some_and(|&mpc| mpc < use_pc) {
                return None;
            }
            for op in &bf.ops[(lpc as usize + 1)..(use_pc as usize)] {
                let mut uses = [0u16; 5];
                let mut n_use = 0usize;
                let mut defs = [0u16; 2];
                let mut n_def = 0usize;
                collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
                if uses[..n_use].contains(&reg) || defs[..n_def].contains(&reg) {
                    return None;
                }
            }
            // Verify `use_bb` post-dominates `load_bb` (no branch from `load_bb` bypasses `use_bb`
            // to exit the body), and `reg` is dead immediately after `use_pc`.
            let mut seen = vec![false; n_bbs];
            let mut stack = vec![load_bb];
            seen[load_bb] = true;
            while let Some(u) = stack.pop() {
                if u == use_bb {
                    continue;
                }
                if cfg.succs[u].is_empty() {
                    return None;
                }
                for &v in &cfg.succs[u] {
                    if v >= n_bbs {
                        return None;
                    }
                    if v != use_bb && !seen[v] {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
            if !reg_is_dead_after(use_bb, (use_pc as usize) + 1, reg) {
                return None;
            }
            Some(lpc)
        };

    let mut results = Vec::with_capacity(candidates.len());
    for &local in candidates {
        let mut sites: Vec<ReductionSite> = Vec::new();
        let mut accounted_pcs: HashSet<u32> = HashSet::new();
        let mut family: Option<u8> = None;

        // Only inspect basic blocks that actually mention `local`!
        let mentioned_pcs = mentions_by_cand
            .get(&local)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if mentioned_pcs.is_empty() {
            return Err(ParallelRejectReason::CarriedDependency(local));
        }
        let mut touched_bbs: Vec<usize> = Vec::new();
        for &mpc in mentioned_pcs {
            let bb = cfg.bb_of_pc(mpc, lm.body_pc);
            if cfg.reachable[bb] && touched_bbs.last().copied() != Some(bb) {
                touched_bbs.push(bb);
            }
        }

        for bb in touched_bbs {
            let s = cfg.bb_starts[bb] as usize;
            let e = cfg.bb_ends[bb] as usize;
            let mut snap_loads: HashMap<u16, u32> = HashMap::new();
            let mut snap_uses: HashMap<u16, usize> = HashMap::new();

            for pc_usize in s..e {
                let pc = pc_usize as u32;
                let op = &bf.ops[pc_usize];
                let mut uses = [0u16; 5];
                let mut n_use = 0usize;
                let mut defs = [0u16; 2];
                let mut n_def = 0usize;
                collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
                for &r in &uses[..n_use] {
                    if let Some(cnt) = snap_uses.get_mut(&r) {
                        *cnt += 1;
                    }
                }

                match *op {
                    BcOp::LoadLocal { dst, local: src_l }
                        if src_l == local && dst >= bf.num_locals =>
                    {
                        snap_loads.insert(dst, pc);
                        snap_uses.insert(dst, 0);
                    }
                    BcOp::IncDecLocal {
                        dst: None,
                        local: tgt,
                        op: inc_op,
                    } if tgt == local => {
                        if cfg.in_cycle_bb[bb] {
                            return Err(ParallelRejectReason::MixedOrNestedReduction(local));
                        }
                        let op_fam = OrderedReductionOp::Add.family();
                        if family.is_some_and(|f| f != op_fam) {
                            return Err(ParallelRejectReason::MixedOrNestedReduction(local));
                        }
                        family = Some(op_fam);
                        accounted_pcs.insert(pc);
                        sites.push(ReductionSite {
                            op_pc: pc,
                            kind: ReductionSiteKind::IncDec { op: inc_op },
                        });
                    }
                    BcOp::AssignLocalCompound {
                        local: tgt,
                        op: bop,
                        cur,
                        rhs,
                        expr_dst: None,
                        ..
                    } if tgt == local => {
                        if cfg.in_cycle_bb[bb] || rhs == local {
                            return Err(ParallelRejectReason::MixedOrNestedReduction(local));
                        }
                        let Some(red_op) = OrderedReductionOp::from_binary(bop) else {
                            return Err(ParallelRejectReason::MixedOrNestedReduction(local));
                        };
                        let op_fam = red_op.family();
                        if family.is_some_and(|f| f != op_fam) {
                            return Err(ParallelRejectReason::MixedOrNestedReduction(local));
                        }
                        let load_pc = if cur == local {
                            None
                        } else if let Some(&lpc) = snap_loads.get(&cur)
                            && snap_uses.get(&cur).copied() == Some(1)
                            && rhs != cur
                        {
                            Some(lpc)
                        } else if rhs != cur
                            && let Some(lpc) =
                                resolve_cross_block_load(local, cur, pc, bb, mentioned_pcs)
                        {
                            Some(lpc)
                        } else {
                            return Err(ParallelRejectReason::CarriedDependency(local));
                        };
                        family = Some(op_fam);
                        if let Some(lpc) = load_pc {
                            accounted_pcs.insert(lpc);
                            snap_loads.remove(&cur);
                        }
                        accounted_pcs.insert(pc);
                        sites.push(ReductionSite {
                            op_pc: pc,
                            kind: ReductionSiteKind::Compound {
                                load_pc,
                                rhs_reg: rhs,
                                op: red_op,
                            },
                        });
                    }
                    BcOp::StoreLocal {
                        local: tgt,
                        src,
                        expr_dst: None,
                        ..
                    } if tgt == local => {
                        if cfg.in_cycle_bb[bb] {
                            return Err(ParallelRejectReason::MixedOrNestedReduction(local));
                        }
                        if pc_usize == s {
                            return Err(ParallelRejectReason::CarriedDependency(local));
                        }
                        let prev_pc = pc - 1;
                        match bf.ops[pc_usize - 1] {
                            BcOp::Binary {
                                dst,
                                op: bop,
                                lhs,
                                rhs,
                                ..
                            } if dst == src && src >= bf.num_locals && rhs != local => {
                                let Some(red_op) = OrderedReductionOp::from_binary(bop) else {
                                    return Err(ParallelRejectReason::CarriedDependency(local));
                                };
                                let op_fam = red_op.family();
                                if family.is_some_and(|f| f != op_fam) {
                                    return Err(ParallelRejectReason::MixedOrNestedReduction(
                                        local,
                                    ));
                                }
                                let load_pc = if lhs == local {
                                    None
                                } else if let Some(&lpc) = snap_loads.get(&lhs)
                                    && snap_uses.get(&lhs).copied() == Some(1)
                                    && rhs != lhs
                                {
                                    Some(lpc)
                                } else if rhs != lhs
                                    && let Some(lpc) = resolve_cross_block_load(
                                        local,
                                        lhs,
                                        prev_pc,
                                        bb,
                                        mentioned_pcs,
                                    )
                                {
                                    Some(lpc)
                                } else {
                                    return Err(ParallelRejectReason::CarriedDependency(local));
                                };
                                if !reg_is_dead_after(bb, pc_usize + 1, dst) {
                                    return Err(ParallelRejectReason::CarriedDependency(local));
                                }
                                family = Some(op_fam);
                                if let Some(lpc) = load_pc {
                                    accounted_pcs.insert(lpc);
                                    snap_loads.remove(&lhs);
                                }
                                accounted_pcs.insert(prev_pc);
                                accounted_pcs.insert(pc);
                                sites.push(ReductionSite {
                                    op_pc: pc,
                                    kind: ReductionSiteKind::BinaryStore {
                                        load_pc,
                                        binary_pc: prev_pc,
                                        rhs_reg: rhs,
                                        op: red_op,
                                    },
                                });
                            }
                            BcOp::FusedElemTernary {
                                dst,
                                a,
                                b,
                                c,
                                op1,
                                op2,
                                stage1_on_left: false,
                                ..
                            } if dst == src && src >= bf.num_locals && a != local && b != local => {
                                let Some(red_op) = OrderedReductionOp::from_binary(op2) else {
                                    return Err(ParallelRejectReason::CarriedDependency(local));
                                };
                                let op_fam = red_op.family();
                                if family.is_some_and(|f| f != op_fam) {
                                    return Err(ParallelRejectReason::MixedOrNestedReduction(
                                        local,
                                    ));
                                }
                                let load_pc = if c == local {
                                    None
                                } else if let Some(&lpc) = snap_loads.get(&c)
                                    && snap_uses.get(&c).copied() == Some(1)
                                    && a != c
                                    && b != c
                                {
                                    Some(lpc)
                                } else if a != c
                                    && b != c
                                    && let Some(lpc) = resolve_cross_block_load(
                                        local,
                                        c,
                                        prev_pc,
                                        bb,
                                        mentioned_pcs,
                                    )
                                {
                                    Some(lpc)
                                } else {
                                    return Err(ParallelRejectReason::CarriedDependency(local));
                                };
                                if !reg_is_dead_after(bb, pc_usize + 1, dst) {
                                    return Err(ParallelRejectReason::CarriedDependency(local));
                                }
                                family = Some(op_fam);
                                if let Some(lpc) = load_pc {
                                    accounted_pcs.insert(lpc);
                                    snap_loads.remove(&c);
                                }
                                accounted_pcs.insert(prev_pc);
                                accounted_pcs.insert(pc);
                                sites.push(ReductionSite {
                                    op_pc: pc,
                                    kind: ReductionSiteKind::FusedTernaryStore {
                                        load_pc,
                                        fused_pc: prev_pc,
                                        a_reg: a,
                                        b_reg: b,
                                        op1,
                                        op2: red_op,
                                    },
                                });
                            }
                            _ => return Err(ParallelRejectReason::CarriedDependency(local)),
                        }
                    }
                    _ => {
                        for &d in &defs[..n_def] {
                            snap_loads.remove(&d);
                            snap_uses.remove(&d);
                        }
                    }
                }
            }
        }

        if sites.is_empty() {
            return Err(ParallelRejectReason::CarriedDependency(local));
        }

        // O(mentions): verify EVERY mention of `local` is accounted for.
        for &mpc in mentioned_pcs {
            if !accounted_pcs.contains(&mpc) {
                return Err(ParallelRejectReason::CarriedDependency(local));
            }
        }

        // Verify ZERO intervening mentions of `local` in `(lpc, consume_start_pc)` via O(log M)
        // binary search over `mentioned_pcs`, and zero post-site uses of snapshot temp.
        for site in &sites {
            let (load_pc, consume_start_pc) = match site.kind {
                ReductionSiteKind::Compound { load_pc, .. } => (load_pc, site.op_pc),
                ReductionSiteKind::BinaryStore {
                    load_pc, binary_pc, ..
                } => (load_pc, binary_pc),
                ReductionSiteKind::FusedTernaryStore {
                    load_pc, fused_pc, ..
                } => (load_pc, fused_pc),
                ReductionSiteKind::IncDec { .. } => (None, site.op_pc),
            };
            if let Some(lpc) = load_pc {
                let idx = mentioned_pcs.partition_point(|&p| p <= lpc);
                if let Some(&next_m) = mentioned_pcs.get(idx)
                    && next_m < consume_start_pc
                {
                    return Err(ParallelRejectReason::CarriedDependency(local));
                }
                if let BcOp::LoadLocal { dst, .. } = bf.ops[lpc as usize] {
                    let bb = cfg.bb_of_pc(lpc, lm.body_pc);
                    let end_bb = cfg.bb_ends[bb] as usize;
                    let after = (site.op_pc as usize) + 1;
                    if after < end_bb && reg_used_in_range(&bf.ops[after..end_bb], dst) {
                        return Err(ParallelRejectReason::CarriedDependency(local));
                    }
                }
            }
        }

        sites.sort_by_key(|s| s.op_pc);
        results.push(OrderedReductionInfo { local, sites });
    }
    Ok(results)
}

fn reg_used_in_range(ops: &[BcOp], reg: u16) -> bool {
    for op in ops {
        let mut uses = [0u16; 5];
        let mut n_use = 0usize;
        let mut defs = [0u16; 2];
        let mut n_def = 0usize;
        collect_op_uses_and_defs(op, &mut uses, &mut n_use, &mut defs, &mut n_def);
        if uses[..n_use].contains(&reg) {
            return true;
        }
        if defs[..n_def].contains(&reg) {
            return false;
        }
    }
    false
}

fn extract_call_sites_in_range(
    bf: &BytecodeFunc,
    cfg: &SubCfg,
    start_pc: u32,
    iv_local: Option<u16>,
    invariant_locals: &[bool],
    inner_loops: &[BcLoopMeta],
) -> Result<(Vec<BcCallSiteInfo>, Vec<u16>), ParallelRejectReason> {
    let fixed_inner =
        analyze_fixed_inner_loops(bf, cfg, start_pc, iv_local, invariant_locals, inner_loops);

    let mut sites = Vec::new();
    let mut required_dim_builtins = Vec::new();
    for fi in &fixed_inner {
        for &d in &fi.trip.required_dim_builtins {
            if !required_dim_builtins.contains(&d) {
                required_dim_builtins.push(d);
            }
        }
    }

    let n_bb = cfg.bb_starts.len();
    let mut bb_entry: Vec<Option<SymStacksSnapshot>> = vec![None; n_bb];
    if n_bb > 0 {
        bb_entry[0] = Some(SymStacksSnapshot::default());
    }

    let mut tracker = SymTracker::new(bf, iv_local, invariant_locals);
    for bb in 0..n_bb {
        if !cfg.reachable[bb] {
            continue;
        }
        tracker.reset_non_invariants();
        if let Some(snap) = bb_entry[bb].take() {
            tracker.restore_stacks(&snap);
        }
        let s = cfg.bb_starts[bb] as usize;
        let e = cfg.bb_ends[bb] as usize;
        for (off, op) in bf.ops[s..e].iter().enumerate() {
            let pc = (s + off) as u32;
            let completed = tracker
                .step(pc, op)
                .map_err(|()| ParallelRejectReason::UnbalancedCallOrSubscriptStack)?;
            if let Some((_, exec_pc, callee_idx, argc, args)) = completed {
                let exec_bb = cfg.bb_of_pc(exec_pc, start_pc);
                let unconditional_once = cfg.is_unconditional_once(exec_bb);
                let enclosing_fixed_loops = if unconditional_once {
                    Some(Vec::new())
                } else {
                    find_enclosing_fixed_loops(exec_pc, &fixed_inner)
                };
                sites.push(BcCallSiteInfo {
                    exec_pc,
                    callee_idx,
                    argc,
                    args,
                    unconditional_once,
                    enclosing_fixed_loops,
                });
            }
        }
        let out_snap = tracker.snapshot_stacks();
        for &succ in &cfg.succs[bb] {
            if succ == cfg.exit_bb || succ <= bb {
                if !out_snap.is_empty() {
                    return Err(ParallelRejectReason::UnbalancedCallOrSubscriptStack);
                }
                continue;
            }
            match bb_entry[succ].as_mut() {
                None => bb_entry[succ] = Some(out_snap.clone()),
                Some(prev) => prev.merge_from(&out_snap)?,
            }
        }
    }

    for idx in tracker.required_dim_builtins {
        if !required_dim_builtins.contains(&idx) {
            required_dim_builtins.push(idx);
        }
    }
    sites.sort_by_key(|s| s.exec_pc);
    Ok((sites, required_dim_builtins))
}

struct AnalyzedFixedInner {
    body_pc: u32,
    latch_pc: u32,
    inner_cfg: SubCfg,
    trip: FixedInnerLoopTrip,
}

fn analyze_fixed_inner_loops(
    bf: &BytecodeFunc,
    outer_cfg: &SubCfg,
    start_pc: u32,
    iv_local: Option<u16>,
    invariant_locals: &[bool],
    inner_loops: &[BcLoopMeta],
) -> Vec<AnalyzedFixedInner> {
    let mut out = Vec::new();
    for inner in inner_loops {
        if inner.kind != BcLoopKind::For {
            continue;
        }
        let nested_in_other = inner_loops.iter().any(|other| {
            other.header_pc != inner.header_pc
                && other.header_pc <= inner.header_pc
                && inner.exit_pc <= other.exit_pc
        });
        if nested_in_other || inner.entry_pc < start_pc {
            continue;
        }
        let entry_bb = outer_cfg.bb_of_pc(inner.entry_pc, start_pc);
        if !outer_cfg.is_unconditional_once(entry_bb) {
            continue;
        }
        let has_nested = inner_loops.iter().any(|other| {
            other.header_pc != inner.header_pc
                && inner.body_pc <= other.header_pc
                && other.exit_pc <= inner.latch_pc
        });
        if has_nested {
            continue;
        }
        let mut inner_written = vec![false; bf.num_locals as usize];
        let mut bad = false;
        for op in &bf.ops[inner.body_pc as usize..inner.latch_pc as usize] {
            match *op {
                BcOp::Jump { target }
                | BcOp::JumpBack { target }
                | BcOp::JumpIfFalse { target, .. }
                | BcOp::JumpIfNotOptBuiltin { target, .. } => {
                    if target < inner.body_pc || target >= inner.latch_pc {
                        bad = true;
                        break;
                    }
                }
                BcOp::Return { .. } => {
                    bad = true;
                    break;
                }
                _ => {}
            }
            record_op_local_writes(bf, op, &mut inner_written);
        }
        if bad {
            continue;
        }
        let Some(ind) = parse_counted_for_induction(bf, inner, &inner_written) else {
            continue;
        };
        let mut bound_step_locals = Vec::new();
        ind.bound.collect_locals(&mut bound_step_locals);
        ind.step.collect_locals(&mut bound_step_locals);
        if !bound_step_locals
            .iter()
            .all(|&l| invariant_locals[l as usize])
        {
            continue;
        }
        let mut tracker = SymTracker::new(bf, iv_local, invariant_locals);
        let bb_start = outer_cfg.bb_starts[entry_bb] as usize;
        let mut step_ok = true;
        for pc_usize in bb_start..inner.entry_pc as usize {
            if tracker.step(pc_usize as u32, &bf.ops[pc_usize]).is_err() {
                step_ok = false;
                break;
            }
        }
        if !step_ok {
            continue;
        }
        let Some(start) = tracker.regs[ind.iv_local as usize].as_inv().cloned() else {
            continue;
        };
        let mut start_locals = Vec::new();
        start.collect_locals(&mut start_locals);
        if !start_locals.iter().all(|&l| invariant_locals[l as usize]) {
            continue;
        }
        let Some(inner_cfg) = SubCfg::build(&bf.ops, inner.body_pc, inner.latch_pc, false) else {
            continue;
        };
        if !inner_cfg.reachable[inner_cfg.exit_bb] || !inner_cfg.can_reach_exit[0] {
            continue;
        }
        let mut req_dims = ind.required_dim_builtins;
        for d in tracker.required_dim_builtins {
            if !req_dims.contains(&d) {
                req_dims.push(d);
            }
        }
        out.push(AnalyzedFixedInner {
            body_pc: inner.body_pc,
            latch_pc: inner.latch_pc,
            inner_cfg,
            trip: FixedInnerLoopTrip {
                iv_local: ind.iv_local,
                header_pc: inner.header_pc,
                exit_pc: inner.exit_pc,
                start,
                cmp: ind.cmp,
                bound: ind.bound,
                step: ind.step,
                required_dim_builtins: req_dims,
            },
        });
    }
    out
}

fn find_enclosing_fixed_loops(
    exec_pc: u32,
    fixed_inner: &[AnalyzedFixedInner],
) -> Option<Vec<FixedInnerLoopTrip>> {
    for fi in fixed_inner {
        if exec_pc >= fi.body_pc && exec_pc < fi.latch_pc {
            let inner_bb = fi.inner_cfg.bb_of_pc(exec_pc, fi.body_pc);
            if fi.inner_cfg.is_unconditional_once(inner_bb) {
                return Some(vec![fi.trip.clone()]);
            }
            return None;
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Transitive purity + exact fixed-draw `mt64` RNG schedule & pre-draw engine
// ---------------------------------------------------------------------------------------------

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RngDrawKind {
    Uniform,
    Normal,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SymRngNode {
    Draw {
        kind: RngDrawKind,
        r_count: SymScalar,
        c_count: Option<SymScalar>,
        multiplier: usize,
    },
    RepeatInner {
        trip: EvalFixedTrip,
        body: Vec<SymRngNode>,
    },
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RngScheduleNode {
    Draw {
        kind: RngDrawKind,
        count: usize,
    },
    Repeat {
        trips: usize,
        body: Vec<RngScheduleNode>,
    },
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct FixedRngSchedule {
    pub(crate) nodes: Vec<RngScheduleNode>,
    pub(crate) uniforms_per_iter: usize,
    pub(crate) normals_per_iter: usize,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
impl FixedRngSchedule {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.uniforms_per_iter == 0 && self.normals_per_iter == 0
    }

    #[inline]
    pub(crate) fn total_per_iter(&self) -> usize {
        self.uniforms_per_iter.saturating_add(self.normals_per_iter)
    }

    fn from_nodes(nodes: Vec<RngScheduleNode>) -> Option<Self> {
        let mut uniforms_per_iter = 0usize;
        let mut normals_per_iter = 0usize;
        accumulate_node_counts(&nodes, 1, &mut uniforms_per_iter, &mut normals_per_iter)?;
        Some(Self {
            nodes,
            uniforms_per_iter,
            normals_per_iter,
        })
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn accumulate_node_counts(
    nodes: &[RngScheduleNode],
    mult: usize,
    uniforms: &mut usize,
    normals: &mut usize,
) -> Option<()> {
    for node in nodes {
        match node {
            RngScheduleNode::Draw { kind, count } => {
                let total = count.checked_mul(mult)?;
                match kind {
                    RngDrawKind::Uniform => *uniforms = uniforms.checked_add(total)?,
                    RngDrawKind::Normal => *normals = normals.checked_add(total)?,
                }
            }
            RngScheduleNode::Repeat { trips, body } => {
                let inner_mult = mult.checked_mul(*trips)?;
                accumulate_node_counts(body, inner_mult, uniforms, normals)?;
            }
        }
    }
    Some(())
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct ResolvedLoopPurity {
    pub(crate) sym_rng: Vec<SymRngNode>,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
struct ResolvedUserFn {
    mutated_params: u32,
    sym_rng: Vec<SymRngNode>,
    /// Precomputed total tree node count of `sym_rng` so callers charge the schedule budget
    /// in `O(1)` BEFORE substituting or cloning a single node!
    rng_node_count: usize,
    has_cycle: bool,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Default)]
struct ResolveBudget {
    visits: usize,
    rng_nodes: usize,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
impl ResolveBudget {
    fn tick(&mut self) -> Result<(), ParallelRejectReason> {
        self.visits += 1;
        if self.visits > MAX_TOTAL_CALLEE_VISITS {
            return Err(ParallelRejectReason::CalleeAnalysisBudgetExceeded);
        }
        Ok(())
    }

    fn charge_rng_nodes(&mut self, n: usize) -> Result<(), ParallelRejectReason> {
        self.rng_nodes = self.rng_nodes.saturating_add(n);
        if self.rng_nodes > MAX_RNG_SCHEDULE_NODES {
            return Err(ParallelRejectReason::CalleeAnalysisBudgetExceeded);
        }
        Ok(())
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn verify_fixed_inner_unmutated(
    trip: &FixedInnerLoopTrip,
    resolved_sites: &[(&BcCallSiteInfo, u32)],
    fn_name: &str,
) -> Result<(), ParallelRejectReason> {
    let mut protected = vec![trip.iv_local];
    trip.bound.collect_locals(&mut protected);
    trip.step.collect_locals(&mut protected);
    for &(site, mut_mask) in resolved_sites {
        if mut_mask == 0 || site.exec_pc < trip.header_pc || site.exec_pc >= trip.exit_pc {
            continue;
        }
        for (arg_pos, arg) in site.args.iter().enumerate() {
            if arg_pos >= 32 || (mut_mask & (1u32 << arg_pos)) != 0 {
                match arg {
                    CallArgSpec::Temp { .. } => {}
                    CallArgSpec::Local { local, .. } => {
                        if protected.contains(local) {
                            return Err(ParallelRejectReason::ConditionalOrDynamicRng(
                                fn_name.to_string(),
                            ));
                        }
                    }
                    CallArgSpec::Eol { base_local } => {
                        if base_local.is_none_or(|l| protected.contains(&l)) {
                            return Err(ParallelRejectReason::ConditionalOrDynamicRng(
                                fn_name.to_string(),
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Reject overlapping by-reference actual arguments whenever an RNG-bearing user helper can
/// mutate at least one of the aliased formals (seals constant-propagated aliasing like
/// `a = 2; b = 1; runiform(a, 1)` called as `draw(k, k)` AND aliased inner-loop IVs!).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn check_no_rng_helper_param_aliasing(
    callee_name: &str,
    mutated_params: u32,
    has_rng: bool,
    args: &[CallArgSpec],
) -> Result<(), ParallelRejectReason> {
    if !has_rng || mutated_params == 0 {
        return Ok(());
    }
    for p1 in 0..args.len() {
        let m1 = p1 >= 32 || (mutated_params & (1u32 << p1)) != 0;
        if m1 && matches!(args[p1], CallArgSpec::Eol { base_local: None }) {
            return Err(ParallelRejectReason::NonInvariantRngCount(
                callee_name.to_string(),
            ));
        }
        if matches!(args[p1], CallArgSpec::Temp { .. }) {
            continue;
        }
        let b1 = args[p1].base_local();
        for (p2, arg2) in args.iter().enumerate().skip(p1 + 1) {
            let m2 = p2 >= 32 || (mutated_params & (1u32 << p2)) != 0;
            if !m1 && !m2 {
                continue;
            }
            if matches!(arg2, CallArgSpec::Temp { .. }) {
                continue;
            }
            let b2 = arg2.base_local();
            if b1.is_none() || b2.is_none() || b1 == b2 {
                return Err(ParallelRejectReason::NonInvariantRngCount(
                    callee_name.to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Verify transitive purity and build the exact symbolic fixed-draw RNG schedule for `plan`
/// against the live definitions in `vm`.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn resolve_loop_purity(
    vm: &MataVm,
    bf: &BytecodeFunc,
    plan: &ParallelLoopPlan,
    scope: Option<&str>,
) -> Result<ResolvedLoopPurity, ParallelRejectReason> {
    for &c_idx in &plan.required_dim_builtins {
        let name = bf.callee_names[c_idx as usize].as_ref();
        if !vm.is_unshadowed_builtin_in_scope(name, scope) {
            return Err(ParallelRejectReason::UnresolvedOrShadowedCallee(
                name.to_string(),
            ));
        }
    }

    let private_set: HashSet<u16> = plan.private_locals.iter().copied().collect();
    let mut fn_cache: HashMap<u32, ResolvedUserFn> = HashMap::new();
    let mut visiting: Vec<u32> = Vec::new();
    let mut budget = ResolveBudget::default();

    let mut resolved_all: Vec<(&BcCallSiteInfo, u32, Vec<SymRngNode>)> =
        Vec::with_capacity(plan.call_sites.len());
    let mut site_mut_masks: Vec<(&BcCallSiteInfo, u32)> = Vec::with_capacity(plan.call_sites.len());

    for site in &plan.call_sites {
        let name = bf.callee_names[site.callee_idx as usize].as_ref();
        let (mutated_mask, site_rng, _has_cycle) = resolve_call_site(
            vm,
            name,
            scope,
            site,
            &mut fn_cache,
            &mut visiting,
            &mut budget,
            0,
        )?;

        for (arg_pos, arg) in site.args.iter().enumerate() {
            if arg_pos >= 32 || (mutated_mask & (1u32 << arg_pos)) != 0 {
                match arg {
                    CallArgSpec::Temp { .. } => {}
                    CallArgSpec::Local { local, .. } => {
                        if !private_set.contains(local) {
                            return Err(ParallelRejectReason::MutatedNonPrivateArg {
                                callee: name.to_string(),
                                arg_pos,
                            });
                        }
                    }
                    CallArgSpec::Eol { base_local } => {
                        if !base_local.is_some_and(|l| private_set.contains(&l)) {
                            return Err(ParallelRejectReason::MutatedNonPrivateArg {
                                callee: name.to_string(),
                                arg_pos,
                            });
                        }
                    }
                }
            }
        }
        site_mut_masks.push((site, mutated_mask));
        resolved_all.push((site, mutated_mask, site_rng));
    }

    let mut sym_rng: Vec<SymRngNode> = Vec::new();
    let mut active_inner: Option<(FixedInnerLoopTrip, Vec<SymRngNode>)> = None;

    let flush_inner = |active: &mut Option<(FixedInnerLoopTrip, Vec<SymRngNode>)>,
                       out: &mut Vec<SymRngNode>| {
        if let Some((trip, body)) = active.take()
            && !body.is_empty()
        {
            out.push(SymRngNode::RepeatInner {
                trip: EvalFixedTrip::from(&trip),
                body,
            });
        }
    };

    for (site, _mut_mask, site_rng) in resolved_all {
        if site_rng.is_empty() {
            continue;
        }
        let name = bf.callee_names[site.callee_idx as usize].as_ref();
        if site.unconditional_once {
            flush_inner(&mut active_inner, &mut sym_rng);
            sym_rng.extend(site_rng);
        } else if let Some(enclosing) = &site.enclosing_fixed_loops
            && enclosing.len() == 1
        {
            let trip = &enclosing[0];
            verify_fixed_inner_unmutated(trip, &site_mut_masks, name)?;
            let same = active_inner
                .as_ref()
                .is_some_and(|(cur, _)| cur.header_pc == trip.header_pc);
            if !same {
                flush_inner(&mut active_inner, &mut sym_rng);
                budget.charge_rng_nodes(1)?;
                active_inner = Some((trip.clone(), Vec::new()));
            }
            if let Some((_, body)) = active_inner.as_mut() {
                body.extend(site_rng);
            }
        } else {
            return Err(ParallelRejectReason::ConditionalOrDynamicRng(
                name.to_string(),
            ));
        }
    }
    flush_inner(&mut active_inner, &mut sym_rng);

    let ro_set: HashSet<u16> = plan.read_only_locals.iter().copied().collect();
    let mut rng_locals = Vec::new();
    collect_sym_rng_locals(&sym_rng, &mut rng_locals);
    for l in rng_locals {
        if !ro_set.contains(&l) {
            return Err(ParallelRejectReason::NonInvariantRngCount(
                bf.local_name(l).to_string(),
            ));
        }
    }

    Ok(ResolvedLoopPurity { sym_rng })
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn collect_sym_rng_locals(nodes: &[SymRngNode], out: &mut Vec<u16>) {
    for node in nodes {
        match node {
            SymRngNode::Draw {
                r_count, c_count, ..
            } => {
                r_count.collect_locals(out);
                if let Some(c) = c_count {
                    c.collect_locals(out);
                }
            }
            SymRngNode::RepeatInner { trip, body } => {
                trip.start.collect_locals(out);
                trip.bound.collect_locals(out);
                trip.step.collect_locals(out);
                collect_sym_rng_locals(body, out);
            }
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn resolve_call_site(
    vm: &MataVm,
    name: &str,
    scope: Option<&str>,
    site: &BcCallSiteInfo,
    fn_cache: &mut HashMap<u32, ResolvedUserFn>,
    visiting: &mut Vec<u32>,
    budget: &mut ResolveBudget,
    depth: usize,
) -> Result<(u32, Vec<SymRngNode>, bool), ParallelRejectReason> {
    budget.tick()?;
    if depth > MAX_CALLEE_ANALYSIS_DEPTH {
        return Err(ParallelRejectReason::ImpureUserFunction(name.to_string()));
    }
    if let Some(user_fn) = vm.lookup_function_in_scope(name, scope) {
        let argc = site.argc as usize;
        if argc < user_fn.def.required_params() || argc > user_fn.def.params.len() {
            return Err(ParallelRejectReason::ImpureUserFunction(name.to_string()));
        }
        let res = resolve_user_function(vm, &user_fn, fn_cache, visiting, budget, depth + 1)?;
        check_no_rng_helper_param_aliasing(
            name,
            res.mutated_params,
            !res.sym_rng.is_empty(),
            &site.args,
        )?;
        // Enforce aggregate RNG node budget BEFORE allocating/substituting `res.sym_rng`!
        if res.rng_node_count > 0 {
            budget.charge_rng_nodes(res.rng_node_count)?;
        }
        let mut mapped_rng = Vec::with_capacity(res.sym_rng.len());
        for node in &res.sym_rng {
            let Some(sub) = substitute_sym_rng_node(node, &site.args) else {
                return Err(ParallelRejectReason::NonInvariantRngCount(name.to_string()));
            };
            mapped_rng.push(sub);
        }
        return Ok((res.mutated_params, mapped_rng, res.has_cycle));
    }
    if vm.is_struct_or_class_in_scope(name, scope) {
        return Err(ParallelRejectReason::UnresolvedOrShadowedCallee(
            name.to_string(),
        ));
    }
    let Some(entry) = crate::stdlib::lookup_builtin(name) else {
        return Err(ParallelRejectReason::UnresolvedOrShadowedCallee(
            name.to_string(),
        ));
    };
    match entry.meta.parallel_safety(entry.name, site.argc as usize) {
        BuiltinParallelSafety::Pure { mutated_arg_mask } => {
            Ok((mutated_arg_mask, Vec::new(), false))
        }
        BuiltinParallelSafety::FixedRng {
            mutated_arg_mask,
            rng,
        } => {
            budget.charge_rng_nodes(1)?;
            let node = build_builtin_rng_node(name, rng, &site.args)?;
            Ok((mutated_arg_mask, vec![node], false))
        }
        BuiltinParallelSafety::Disallowed => {
            Err(ParallelRejectReason::ImpureBuiltin(name.to_string()))
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn build_builtin_rng_node(
    name: &str,
    contract: BuiltinRngContract,
    args: &[CallArgSpec],
) -> Result<SymRngNode, ParallelRejectReason> {
    let err = || ParallelRejectReason::NonInvariantRngCount(name.to_string());
    match contract {
        BuiltinRngContract::UniformMatrix { r_arg, c_arg } => {
            let r = args
                .get(r_arg as usize)
                .and_then(CallArgSpec::sym)
                .ok_or_else(err)?
                .clone();
            let c = args
                .get(c_arg as usize)
                .and_then(CallArgSpec::sym)
                .ok_or_else(err)?
                .clone();
            Ok(SymRngNode::Draw {
                kind: RngDrawKind::Uniform,
                r_count: r,
                c_count: Some(c),
                multiplier: 1,
            })
        }
        BuiltinRngContract::NormalMatrix { r_arg, c_arg } => {
            let r = args
                .get(r_arg as usize)
                .and_then(CallArgSpec::sym)
                .ok_or_else(err)?
                .clone();
            let c = args
                .get(c_arg as usize)
                .and_then(CallArgSpec::sym)
                .ok_or_else(err)?
                .clone();
            Ok(SymRngNode::Draw {
                kind: RngDrawKind::Normal,
                r_count: r,
                c_count: Some(c),
                multiplier: 1,
            })
        }
        BuiltinRngContract::UniformCount { n_arg } => {
            let n = args
                .get(n_arg as usize)
                .and_then(CallArgSpec::sym)
                .ok_or_else(err)?
                .clone();
            Ok(SymRngNode::Draw {
                kind: RngDrawKind::Uniform,
                r_count: n,
                c_count: None,
                multiplier: 1,
            })
        }
        BuiltinRngContract::UniformRowsOf { mat_arg } => {
            let mat = args
                .get(mat_arg as usize)
                .and_then(CallArgSpec::mat_source)
                .ok_or_else(err)?;
            Ok(SymRngNode::Draw {
                kind: RngDrawKind::Uniform,
                r_count: SymScalar::rows_of(mat),
                c_count: None,
                multiplier: 1,
            })
        }
        BuiltinRngContract::UniformDoubleMatrix { r_arg, c_arg } => {
            let r = args
                .get(r_arg as usize)
                .and_then(CallArgSpec::sym)
                .ok_or_else(err)?
                .clone();
            let c = args
                .get(c_arg as usize)
                .and_then(CallArgSpec::sym)
                .ok_or_else(err)?
                .clone();
            Ok(SymRngNode::Draw {
                kind: RngDrawKind::Uniform,
                r_count: r,
                c_count: Some(c),
                multiplier: 2,
            })
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn substitute_sym_rng_node(node: &SymRngNode, param_args: &[CallArgSpec]) -> Option<SymRngNode> {
    match node {
        SymRngNode::Draw {
            kind,
            r_count,
            c_count,
            multiplier,
        } => Some(SymRngNode::Draw {
            kind: *kind,
            r_count: r_count.substitute_params(param_args)?,
            c_count: match c_count {
                Some(c) => Some(c.substitute_params(param_args)?),
                None => None,
            },
            multiplier: *multiplier,
        }),
        SymRngNode::RepeatInner { trip, body } => {
            let start = trip.start.substitute_params(param_args)?;
            let bound = trip.bound.substitute_params(param_args)?;
            let step = trip.step.substitute_params(param_args)?;
            let mut sub_body = Vec::with_capacity(body.len());
            for child in body {
                sub_body.push(substitute_sym_rng_node(child, param_args)?);
            }
            Some(SymRngNode::RepeatInner {
                trip: EvalFixedTrip {
                    start,
                    cmp: trip.cmp,
                    bound,
                    step,
                },
                body: sub_body,
            })
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn count_sym_rng_nodes(nodes: &[SymRngNode]) -> usize {
    let mut total = 0usize;
    for node in nodes {
        total = total.saturating_add(1);
        if let SymRngNode::RepeatInner { body, .. } = node {
            total = total.saturating_add(count_sym_rng_nodes(body));
        }
    }
    total
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn resolve_user_function(
    vm: &MataVm,
    user_fn: &crate::vm::UserFunction,
    fn_cache: &mut HashMap<u32, ResolvedUserFn>,
    visiting: &mut Vec<u32>,
    budget: &mut ResolveBudget,
    depth: usize,
) -> Result<ResolvedUserFn, ParallelRejectReason> {
    if let Some(cached) = fn_cache.get(&user_fn.id) {
        return Ok(cached.clone());
    }
    let fn_name = user_fn.def.name.name.as_str();
    let Some(bf) = user_fn.bytecode.as_deref() else {
        return Err(ParallelRejectReason::ImpureUserFunction(
            fn_name.to_string(),
        ));
    };
    let summary = &bf.summary;
    if !summary.structurally_pure {
        return Err(ParallelRejectReason::ImpureUserFunction(
            fn_name.to_string(),
        ));
    }
    for param in &user_fn.def.params {
        if let Some(ty) = &param.ty {
            match ty.eltype {
                Some(ElType::Class(_) | ElType::Pointer(_)) => {
                    return Err(ParallelRejectReason::ImpureUserFunction(
                        fn_name.to_string(),
                    ));
                }
                Some(ElType::Struct(_)) if param.optional => {
                    return Err(ParallelRejectReason::ImpureUserFunction(
                        fn_name.to_string(),
                    ));
                }
                _ => {}
            }
        }
    }
    let fn_scope = user_fn.scope.as_deref();
    for &c_idx in &summary.required_dim_builtins {
        let bname = bf.callee_names[c_idx as usize].as_ref();
        if !vm.is_unshadowed_builtin_in_scope(bname, fn_scope) {
            return Err(ParallelRejectReason::UnresolvedOrShadowedCallee(
                bname.to_string(),
            ));
        }
    }
    if visiting.contains(&user_fn.id) {
        return Ok(ResolvedUserFn {
            mutated_params: if bf.num_params == 0 {
                0
            } else {
                (1u32 << bf.num_params) - 1
            },
            sym_rng: Vec::new(),
            rng_node_count: 0,
            has_cycle: true,
        });
    }

    visiting.push(user_fn.id);
    let mut mutated_params = summary.direct_mutated_params;
    let mut has_cycle = false;

    // Resolve with a local helper-node budget so a single helper's own schedule never exceeds
    // `MAX_RNG_SCHEDULE_NODES`, while sharing the global `visits` counter.
    let mut fn_budget = ResolveBudget {
        visits: budget.visits,
        rng_nodes: 0,
    };
    let mut resolved_sites: Vec<(&BcCallSiteInfo, u32, Vec<SymRngNode>)> =
        Vec::with_capacity(summary.call_sites.len());
    let mut site_mut_masks: Vec<(&BcCallSiteInfo, u32)> =
        Vec::with_capacity(summary.call_sites.len());

    for site in &summary.call_sites {
        let callee_name = bf.callee_names[site.callee_idx as usize].as_ref();
        let res = resolve_call_site(
            vm,
            callee_name,
            fn_scope,
            site,
            fn_cache,
            visiting,
            &mut fn_budget,
            depth,
        );
        budget.visits = fn_budget.visits;
        let (callee_mut_mask, site_rng, callee_has_cycle) = match res {
            Ok(triple) => triple,
            Err(e) => {
                visiting.pop();
                return Err(e);
            }
        };
        has_cycle |= callee_has_cycle;
        for (arg_pos, arg) in site.args.iter().enumerate() {
            if arg_pos >= 32 || (callee_mut_mask & (1u32 << arg_pos)) != 0 {
                if let Some(l) = arg.base_local()
                    && l < bf.num_params
                {
                    mutated_params |= 1u32 << l;
                } else if matches!(arg, CallArgSpec::Eol { base_local: None }) {
                    visiting.pop();
                    return Err(ParallelRejectReason::ImpureUserFunction(
                        fn_name.to_string(),
                    ));
                }
            }
        }
        site_mut_masks.push((site, callee_mut_mask));
        resolved_sites.push((site, callee_mut_mask, site_rng));
    }

    let mut sym_rng: Vec<SymRngNode> = Vec::new();
    let mut active_inner: Option<(FixedInnerLoopTrip, Vec<SymRngNode>)> = None;
    let flush_inner = |active: &mut Option<(FixedInnerLoopTrip, Vec<SymRngNode>)>,
                       out: &mut Vec<SymRngNode>| {
        if let Some((trip, body)) = active.take()
            && !body.is_empty()
        {
            out.push(SymRngNode::RepeatInner {
                trip: EvalFixedTrip::from(&trip),
                body,
            });
        }
    };

    for (site, _mut_mask, site_rng) in resolved_sites {
        if site_rng.is_empty() {
            continue;
        }
        let callee_name = bf.callee_names[site.callee_idx as usize].as_ref();
        if site.unconditional_once {
            flush_inner(&mut active_inner, &mut sym_rng);
            sym_rng.extend(site_rng);
        } else if let Some(enclosing) = &site.enclosing_fixed_loops
            && enclosing.len() == 1
        {
            let trip = &enclosing[0];
            if let Err(e) = verify_fixed_inner_unmutated(trip, &site_mut_masks, callee_name) {
                visiting.pop();
                return Err(e);
            }
            let same = active_inner
                .as_ref()
                .is_some_and(|(cur, _)| cur.header_pc == trip.header_pc);
            if !same {
                flush_inner(&mut active_inner, &mut sym_rng);
                if let Err(e) = fn_budget.charge_rng_nodes(1) {
                    visiting.pop();
                    return Err(e);
                }
                active_inner = Some((trip.clone(), Vec::new()));
            }
            if let Some((_, body)) = active_inner.as_mut() {
                body.extend(site_rng);
            }
        } else {
            visiting.pop();
            return Err(ParallelRejectReason::ConditionalOrDynamicRng(
                callee_name.to_string(),
            ));
        }
    }
    flush_inner(&mut active_inner, &mut sym_rng);
    visiting.pop();

    if has_cycle && !sym_rng.is_empty() {
        return Err(ParallelRejectReason::RecursiveRngFunction(
            fn_name.to_string(),
        ));
    }

    let mut rng_params = Vec::new();
    collect_sym_rng_locals(&sym_rng, &mut rng_params);
    for p in rng_params {
        if p >= bf.num_params || (mutated_params & (1u32 << p)) != 0 {
            return Err(ParallelRejectReason::NonInvariantRngCount(
                fn_name.to_string(),
            ));
        }
    }

    let rng_node_count = count_sym_rng_nodes(&sym_rng);
    let resolved = ResolvedUserFn {
        mutated_params,
        sym_rng,
        rng_node_count,
        has_cycle,
    };
    if !has_cycle {
        fn_cache.insert(user_fn.id, resolved.clone());
    }
    Ok(resolved)
}

/// Evaluate symbolic per-iteration RNG nodes against concrete loop-entry invariant values,
/// pruning zero-count draws, zero-trip repeats, and recursively empty repeat bodies so a
/// zero-draw inner loop (`for (j = 1; j <= 1e12; j++) runiform(0, 1)`) never spins pre-draw!
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn evaluate_rng_schedule(
    sym_nodes: &[SymRngNode],
    get_scalar: &impl Fn(u16) -> Option<MataReal>,
    get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
) -> Result<FixedRngSchedule, ParallelRejectReason> {
    let nodes = eval_sym_rng_nodes(sym_nodes, get_scalar, get_shape)
        .ok_or(ParallelRejectReason::InvalidRngCountValue)?;
    FixedRngSchedule::from_nodes(nodes).ok_or(ParallelRejectReason::InvalidRngCountValue)
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn eval_sym_rng_nodes(
    sym_nodes: &[SymRngNode],
    get_scalar: &impl Fn(u16) -> Option<MataReal>,
    get_shape: &impl Fn(u16) -> Option<(usize, usize)>,
) -> Option<Vec<RngScheduleNode>> {
    let mut out = Vec::with_capacity(sym_nodes.len());
    for node in sym_nodes {
        match node {
            SymRngNode::Draw {
                kind,
                r_count,
                c_count,
                multiplier,
            } => {
                let r = r_count.eval_count(get_scalar, get_shape)?;
                let c = match c_count {
                    Some(ce) => ce.eval_count(get_scalar, get_shape)?,
                    None => 1,
                };
                let count = r.checked_mul(c)?.checked_mul(*multiplier)?;
                if count > 0 {
                    out.push(RngScheduleNode::Draw { kind: *kind, count });
                }
            }
            SymRngNode::RepeatInner { trip, body } => {
                let start = trip.start.eval_exact_i64(get_scalar, get_shape)?;
                let bound = trip.bound.eval_exact_i64(get_scalar, get_shape)?;
                let step = trip.step.eval_exact_i64(get_scalar, get_shape)?;
                let trips = compute_counted_trips(start, bound, step, trip.cmp)?;
                let sub = eval_sym_rng_nodes(body, get_scalar, get_shape)?;
                if trips > 0 && !sub.is_empty() {
                    out.push(RngScheduleNode::Repeat { trips, body: sub });
                }
            }
        }
    }
    Some(out)
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct PreDrawnRng {
    pub(crate) uniforms: Vec<f64>,
    pub(crate) normals: Vec<f64>,
    pub(crate) uniforms_per_iter: usize,
    pub(crate) normals_per_iter: usize,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
impl PreDrawnRng {
    /// Pre-draw `batch_iters` iterations of `schedule` sequentially from `host` on thread 0.
    ///
    /// On error returns `(reason, any_drawn)` so the caller only restores `saved_rng_state` when
    /// at least one draw mutated `host` (leaving unsupported/foreign RNG states completely
    /// untouched when draw 0 fails with `NaN`).
    pub(crate) fn pre_draw(
        host: &mut dyn MataHost,
        batch_iters: usize,
        schedule: &FixedRngSchedule,
    ) -> Result<Self, (ParallelRejectReason, bool)> {
        let total_u = batch_iters
            .checked_mul(schedule.uniforms_per_iter)
            .ok_or((ParallelRejectReason::PredrawMemoryLimit, false))?;
        let total_n = batch_iters
            .checked_mul(schedule.normals_per_iter)
            .ok_or((ParallelRejectReason::PredrawMemoryLimit, false))?;
        let total_all = total_u
            .checked_add(total_n)
            .ok_or((ParallelRejectReason::PredrawMemoryLimit, false))?;
        if total_all > MAX_PREDRAW_FLOATS_PER_BATCH {
            return Err((ParallelRejectReason::PredrawMemoryLimit, false));
        }
        let mut uniforms = alloc_elements::<f64>(1, total_u)
            .map_err(|_| (ParallelRejectReason::PredrawMemoryLimit, false))?;
        let mut normals = alloc_elements::<f64>(1, total_n)
            .map_err(|_| (ParallelRejectReason::PredrawMemoryLimit, false))?;

        let mut draws_done = 0usize;
        for _ in 0..batch_iters {
            pre_draw_nodes(
                host,
                &schedule.nodes,
                &mut uniforms,
                &mut normals,
                &mut draws_done,
            )
            .map_err(|r| (r, draws_done > 0))?;
        }
        debug_assert_eq!(uniforms.len(), total_u);
        debug_assert_eq!(normals.len(), total_n);
        Ok(Self {
            uniforms,
            normals,
            uniforms_per_iter: schedule.uniforms_per_iter,
            normals_per_iter: schedule.normals_per_iter,
        })
    }

    pub(crate) fn advance_host_only(
        host: &mut dyn MataHost,
        n_iters: usize,
        schedule: &FixedRngSchedule,
    ) -> MataResult<()> {
        let mut draws_done = 0usize;
        for _ in 0..n_iters {
            advance_nodes(host, &schedule.nodes, &mut draws_done)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn slice_for_iter(&self, iter_idx: usize) -> (&[f64], &[f64]) {
        let u_start = iter_idx * self.uniforms_per_iter;
        let u_end = u_start + self.uniforms_per_iter;
        let n_start = iter_idx * self.normals_per_iter;
        let n_end = n_start + self.normals_per_iter;
        (
            &self.uniforms[u_start..u_end],
            &self.normals[n_start..n_end],
        )
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn pre_draw_nodes(
    host: &mut dyn MataHost,
    nodes: &[RngScheduleNode],
    uniforms: &mut Vec<f64>,
    normals: &mut Vec<f64>,
    draws_done: &mut usize,
) -> Result<(), ParallelRejectReason> {
    for node in nodes {
        match node {
            RngScheduleNode::Draw { kind, count } => match kind {
                RngDrawKind::Uniform => {
                    for _ in 0..*count {
                        if (*draws_done & (RNG_POLL_STRIDE - 1)) == 0 && host.is_interrupted() {
                            return Err(ParallelRejectReason::Interrupted);
                        }
                        let u = host.rng_uniform();
                        if u.is_nan() {
                            return Err(ParallelRejectReason::UnsupportedRngState);
                        }
                        uniforms.push(u);
                        *draws_done += 1;
                    }
                }
                RngDrawKind::Normal => {
                    for _ in 0..*count {
                        if (*draws_done & (RNG_POLL_STRIDE - 1)) == 0 && host.is_interrupted() {
                            return Err(ParallelRejectReason::Interrupted);
                        }
                        let z = host.rng_normal();
                        if z.is_nan() {
                            return Err(ParallelRejectReason::UnsupportedRngState);
                        }
                        normals.push(z);
                        *draws_done += 1;
                    }
                }
            },
            RngScheduleNode::Repeat { trips, body } => {
                for _ in 0..*trips {
                    pre_draw_nodes(host, body, uniforms, normals, draws_done)?;
                }
            }
        }
    }
    Ok(())
}

/// Mandatory non-interruptible RNG state reconciliation advancing `host` by the exact draws of
/// `committed` already-committed iterations (never aborts on `host.is_interrupted()` so cancelled
/// runs leave `c(rngstate)` 100% consistent with the committed prefix!).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn advance_nodes(
    host: &mut dyn MataHost,
    nodes: &[RngScheduleNode],
    draws_done: &mut usize,
) -> MataResult<()> {
    for node in nodes {
        match node {
            RngScheduleNode::Draw { kind, count } => match kind {
                RngDrawKind::Uniform => {
                    for _ in 0..*count {
                        let u = host.rng_uniform();
                        if u.is_nan() {
                            return Err(MataError::NotImplemented(
                                "unsupported RNG state during parallel replay".into(),
                            ));
                        }
                        *draws_done += 1;
                    }
                }
                RngDrawKind::Normal => {
                    for _ in 0..*count {
                        let z = host.rng_normal();
                        if z.is_nan() {
                            return Err(MataError::NotImplemented(
                                "unsupported RNG state during parallel replay".into(),
                            ));
                        }
                        *draws_done += 1;
                    }
                }
            },
            RngScheduleNode::Repeat { trips, body } => {
                for _ in 0..*trips {
                    advance_nodes(host, body, draws_done)?;
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Runtime entry precondition contract
// ---------------------------------------------------------------------------------------------

/// Bounded iterative check whether a [`MataValue`] is safe to share read-only across parallel
/// worker threads (no live dataset views, no pointers, no class instances, no pointer-keyed
/// `AssocArray`). Deduplicates shared CoW struct backing storage and enforces a hard
/// [`MAX_VALUE_CHECK_NODES`] visit budget so shared DAGs and deep chains never blow stack or time.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn is_parallel_safe_value(root: &MataValue) -> bool {
    let mut stack: Vec<&MataValue> = vec![root];
    let mut seen_structs: HashSet<usize> = HashSet::new();
    let mut visited = 0usize;

    while let Some(v) = stack.pop() {
        visited += 1;
        if visited > MAX_VALUE_CHECK_NODES {
            return false;
        }
        match v {
            MataValue::RealMatrix(_)
            | MataValue::ComplexMatrix(_)
            | MataValue::StringMatrix(_)
            | MataValue::Void => {}
            MataValue::View(_) | MataValue::Pointer(_) => return false,
            MataValue::Struct(m) => {
                let slice = m.as_slice();
                if slice.is_empty() {
                    continue;
                }
                let ptr = slice.as_ptr() as usize;
                if !seen_structs.insert(ptr) {
                    continue;
                }
                for s in slice {
                    if s.is_class() {
                        return false;
                    }
                    for (_, fv) in s.fields() {
                        stack.push(fv);
                    }
                }
            }
            MataValue::AssocArray(a) => {
                if matches!(a.key_type(), crate::value::AssocKeyType::Pointer) {
                    return false;
                }
                stack.push(a.not_found());
                for (_, fv) in a.iter() {
                    stack.push(fv);
                }
            }
        }
    }
    true
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
enum RegValRef<'a> {
    Real(MataReal),
    Val(&'a MataValue),
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
impl<'a> RegValRef<'a> {
    fn as_scalar_real(&self) -> Option<MataReal> {
        match *self {
            Self::Real(r) => Some(r),
            Self::Val(MataValue::RealMatrix(m)) => m.as_scalar_copy(),
            Self::Val(_) => None,
        }
    }

    fn matrix_shape(&self) -> Option<(usize, usize)> {
        match *self {
            Self::Real(_) => Some((1, 1)),
            Self::Val(MataValue::RealMatrix(m)) => Some((m.rows(), m.cols())),
            Self::Val(MataValue::ComplexMatrix(m)) => Some((m.rows(), m.cols())),
            Self::Val(MataValue::StringMatrix(m)) => Some((m.rows(), m.cols())),
            Self::Val(MataValue::Struct(m)) => Some((m.rows(), m.cols())),
            Self::Val(_) => None,
        }
    }

    fn is_dense_matrix(&self) -> bool {
        matches!(
            self,
            Self::Real(_)
                | Self::Val(
                    MataValue::RealMatrix(_)
                        | MataValue::ComplexMatrix(_)
                        | MataValue::StringMatrix(_)
                )
        )
    }

    fn is_parallel_safe(&self) -> bool {
        match *self {
            Self::Real(_) => true,
            Self::Val(v) => is_parallel_safe_value(v),
        }
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn inspect_reg<'a>(
    vm: &'a MataVm,
    regs: &'a [BcReg],
    local: u16,
) -> Option<(Option<RegValRef<'a>>, Option<VarSlotId>)> {
    let reg = regs.get(local as usize)?;
    match reg {
        BcReg::Uninit => Some((None, None)),
        BcReg::Real(r) => Some((Some(RegValRef::Real(*r)), None)),
        BcReg::Value(v) => Some((Some(RegValRef::Val(v)), None)),
        BcReg::Slot(id) => Some((vm.slot_raw_value(*id).map(RegValRef::Val), Some(*id))),
    }
}

/// Validate ALL runtime entry preconditions for executing `plan` in parallel against `regs`.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn validate_loop_runtime_preconditions(
    vm: &MataVm,
    plan: &ParallelLoopPlan,
    regs: &[BcReg],
) -> Result<ValidatedLoopEntry, ParallelRejectReason> {
    for &l in &plan.all_touched_locals {
        let Some((val_opt, slot_opt)) = inspect_reg(vm, regs, l) else {
            return Err(ParallelRejectReason::InvalidRuntimePrecondition);
        };
        if let Some(id) = slot_opt
            && (val_opt.is_none() || vm.slot_is_attached_member(id))
        {
            return Err(ParallelRejectReason::AliasedOrEscapingSlot(l));
        }
        if let Some(ref vr) = val_opt
            && !vr.is_parallel_safe()
        {
            return Err(ParallelRejectReason::UnsafeRuntimeValue(l));
        }
    }

    for &l in &plan.private_locals {
        if !plan.live_out_privates.contains(&l)
            && let BcReg::Slot(id) = regs[l as usize]
        {
            let aliases_other = regs
                .iter()
                .enumerate()
                .any(|(idx, r)| idx != l as usize && matches!(r, BcReg::Slot(oid) if *oid == id));
            if aliases_other || !vm.slot_is_unaliased_frame_private(id) {
                return Err(ParallelRejectReason::AliasedOrEscapingSlot(l));
            }
        }
    }

    // Any private local reused outside `[header_pc, exit_pc)` MUST already be initialized before
    // entering the loop so `local_birth` class destructor order stays 100% identical to serial!
    for &l in &plan.reused_private_locals {
        if matches!(regs[l as usize], BcReg::Uninit) {
            return Err(ParallelRejectReason::UninitializedInput(l));
        }
    }

    for &w in &plan.writable_locals {
        if let BcReg::Slot(wid) = regs[w as usize] {
            if vm.slot_has_live_path_ptrs(wid) {
                return Err(ParallelRejectReason::AliasedOrEscapingSlot(w));
            }
            for &other in &plan.all_touched_locals {
                if other != w
                    && let BcReg::Slot(oid) = regs[other as usize]
                    && oid == wid
                {
                    return Err(ParallelRejectReason::AliasedOrEscapingSlot(w));
                }
            }
        }
    }

    for &l in &plan.read_only_locals {
        let Some((Some(_), _)) = inspect_reg(vm, regs, l) else {
            return Err(ParallelRejectReason::UninitializedInput(l));
        };
    }

    for d in &plan.disjoint_outputs {
        let Some((Some(vr), _)) = inspect_reg(vm, regs, d.local) else {
            return Err(ParallelRejectReason::UninitializedInput(d.local));
        };
        if !vr.is_dense_matrix() {
            return Err(ParallelRejectReason::UnsafeRuntimeValue(d.local));
        }
        if d.axis == DisjointAxis::Single {
            let Some((r, c)) = vr.matrix_shape() else {
                return Err(ParallelRejectReason::InvalidRuntimePrecondition);
            };
            if r != 1 && c != 1 {
                return Err(ParallelRejectReason::InvalidRuntimePrecondition);
            }
        }
    }

    for r in &plan.reductions {
        let Some((Some(vr), _)) = inspect_reg(vm, regs, r.local) else {
            return Err(ParallelRejectReason::UninitializedInput(r.local));
        };
        if !vr.is_dense_matrix() {
            return Err(ParallelRejectReason::UnsafeRuntimeValue(r.local));
        }
    }

    let iv = plan.induction.iv_local;
    let Some((Some(iv_vr), _)) = inspect_reg(vm, regs, iv) else {
        return Err(ParallelRejectReason::UninitializedInput(iv));
    };
    let start_real = iv_vr
        .as_scalar_real()
        .ok_or(ParallelRejectReason::InvalidRuntimePrecondition)?;

    let get_scalar = |l: u16| -> Option<MataReal> {
        let (val_opt, _) = inspect_reg(vm, regs, l)?;
        val_opt?.as_scalar_real()
    };
    let get_shape = |l: u16| -> Option<(usize, usize)> {
        let (val_opt, _) = inspect_reg(vm, regs, l)?;
        val_opt?.matrix_shape()
    };

    let (trips, start_i64, step_i64) = plan
        .induction
        .compute_trip_count(start_real, &get_scalar, &get_shape)
        .ok_or(ParallelRejectReason::InvalidRuntimePrecondition)?;

    if trips > 0 {
        let span = i128::try_from(trips - 1)
            .ok()
            .and_then(|t| t.checked_mul(i128::from(step_i64)))
            .ok_or(ParallelRejectReason::InvalidRuntimePrecondition)?;
        let last_iv = i128::from(start_i64)
            .checked_add(span)
            .ok_or(ParallelRejectReason::InvalidRuntimePrecondition)?;
        let iv_min = i128::from(start_i64).min(last_iv);
        let iv_max = i128::from(start_i64).max(last_iv);
        for d in &plan.disjoint_outputs {
            if d.index
                .validate_exact_interval(iv_min, iv_max, &get_scalar, &get_shape)
                .is_none()
            {
                return Err(ParallelRejectReason::InvalidRuntimePrecondition);
            }
        }
    }

    Ok(ValidatedLoopEntry {
        trips,
        start_i64,
        step_i64,
    })
}

// ---------------------------------------------------------------------------------------------
// M2 Parallel Execution Engine (worker capture, worker host, deterministic ordered merge)
// ---------------------------------------------------------------------------------------------

/// Element-type tag of a verified `DisjointOutput` container.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DisjointContainerKind {
    Real,
    Complex,
    String,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum DisjointWriteVal {
    RealScalar(MataReal),
    Value(MataValue),
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) struct DisjointWrite {
    pub(crate) local: u16,
    pub(crate) rows: DimSel,
    pub(crate) cols: DimSel,
    pub(crate) val: DisjointWriteVal,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum ReductionDeltaVal {
    RealScalar(MataReal),
    Value(MataValue),
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) enum ReductionDeltaKind {
    IncDec(IncDecOp),
    Binary(OrderedReductionOp, ReductionDeltaVal),
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) struct ReductionDelta {
    pub(crate) local: u16,
    pub(crate) kind: ReductionDeltaKind,
}

/// Per-PC intercept action inside `exec_bc_loop::<true>` for `OrderedReduction` sites.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum ReductionPcAction {
    SkipLoad,
    IncDec {
        local: u16,
        op: IncDecOp,
    },
    Compound {
        local: u16,
        rhs_reg: u16,
        op: OrderedReductionOp,
    },
    BinaryStore {
        local: u16,
        rhs_reg: u16,
        op: OrderedReductionOp,
    },
    FusedTernaryStore {
        local: u16,
        a_reg: u16,
        b_reg: u16,
        op1: BinaryOp,
        op2: OrderedReductionOp,
    },
}

/// Fallible `Vec::try_reserve` with a single `ScratchPool` eviction retry (zero abort on OOM).
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn try_reserve_fallible<T>(v: &mut Vec<T>, extra: usize) -> bool {
    if v.try_reserve(extra).is_ok() {
        return true;
    }
    if crate::scratch_pool::evict_thread_scratch_pools() {
        return v.try_reserve(extra).is_ok();
    }
    false
}

/// Bounded payload byte estimate for a [`MataValue`] buffered in parallel worker capture.
#[cfg(not(target_arch = "wasm32"))]
fn estimate_mata_value_bytes(root: &MataValue) -> usize {
    const OVER_BUDGET: usize = MAX_CAPTURE_BYTES_PER_BATCH + 1;
    match root {
        MataValue::RealMatrix(m) => m.len().saturating_mul(std::mem::size_of::<MataReal>()),
        MataValue::ComplexMatrix(m) => m
            .len()
            .saturating_mul(std::mem::size_of::<crate::value::MataComplex>()),
        MataValue::StringMatrix(m) => {
            let mut total = m
                .len()
                .saturating_mul(std::mem::size_of::<crate::value::MataString>());
            for s in m.as_slice() {
                total = total.saturating_add(s.len());
            }
            total
        }
        MataValue::Pointer(p) => p
            .len()
            .saturating_mul(std::mem::size_of::<crate::value::MataPointer>())
            .max(std::mem::size_of::<MataValue>()),
        MataValue::Void | MataValue::View(_) => std::mem::size_of::<MataValue>(),
        MataValue::Struct(_) | MataValue::AssocArray(_) => {
            let mut stack: Vec<&MataValue> = Vec::new();
            if !try_reserve_fallible(&mut stack, 8) {
                return OVER_BUDGET;
            }
            stack.push(root);
            let mut seen_structs: Vec<usize> = Vec::new();
            let mut visited = 0usize;
            let mut total = 0usize;
            while let Some(v) = stack.pop() {
                visited += 1;
                if visited > MAX_VALUE_CHECK_NODES || total >= OVER_BUDGET {
                    return OVER_BUDGET;
                }
                match v {
                    MataValue::RealMatrix(_)
                    | MataValue::ComplexMatrix(_)
                    | MataValue::StringMatrix(_)
                    | MataValue::Pointer(_)
                    | MataValue::Void
                    | MataValue::View(_) => {
                        total = total.saturating_add(estimate_mata_value_bytes(v));
                    }
                    MataValue::Struct(m) => {
                        let slice = m.as_slice();
                        total = total.saturating_add(
                            slice
                                .len()
                                .saturating_mul(std::mem::size_of::<crate::value::MataStruct>()),
                        );
                        let ptr = slice.as_ptr() as usize;
                        if !slice.is_empty() && !seen_structs.contains(&ptr) {
                            if !try_reserve_fallible(&mut seen_structs, 1) {
                                return OVER_BUDGET;
                            }
                            seen_structs.push(ptr);
                            for s in slice {
                                let fvals = s.field_values();
                                total = total.saturating_add(
                                    fvals.len().saturating_mul(std::mem::size_of::<MataValue>()),
                                );
                                if !try_reserve_fallible(&mut stack, fvals.len()) {
                                    return OVER_BUDGET;
                                }
                                for fv in fvals {
                                    stack.push(fv);
                                }
                            }
                        }
                    }
                    MataValue::AssocArray(a) => {
                        total = total
                            .saturating_add(std::mem::size_of::<crate::value::AssocArray>())
                            .saturating_add(a.len().saturating_mul(64));
                        if !try_reserve_fallible(&mut stack, 1) {
                            return OVER_BUDGET;
                        }
                        stack.push(a.not_found());
                        let is_string_key = a.key_type() == crate::value::AssocKeyType::String;
                        for (k, ev) in a.iter() {
                            // `AssocArray` retains every `AssocKey` twice (`order` + `entries`).
                            let atoms = k.atoms();
                            let mut k_bytes = std::mem::size_of::<crate::value::AssocKey>()
                                .saturating_add(
                                    atoms.len().saturating_mul(std::mem::size_of::<
                                        crate::value::AssocKeyAtom,
                                    >(
                                    )),
                                );
                            if is_string_key {
                                if atoms.len() > MAX_VALUE_CHECK_NODES {
                                    return OVER_BUDGET;
                                }
                                for atom in atoms {
                                    if let crate::value::AssocKeyAtom::String(s) = atom {
                                        k_bytes = k_bytes.saturating_add(s.len());
                                    }
                                }
                            }
                            total = total.saturating_add(k_bytes.saturating_mul(2));
                            if total >= OVER_BUDGET {
                                return OVER_BUDGET;
                            }
                            if !try_reserve_fallible(&mut stack, 1) {
                                return OVER_BUDGET;
                            }
                            stack.push(ev);
                        }
                    }
                }
            }
            total
        }
    }
}

/// Accumulator type/shape metadata snapshotted after the serial pilot for worker-side early
/// reduction validation (prevents deferred reduction errors from stalling in unreachable loops).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReductionAccKind {
    Real,
    Complex,
    String,
    Other,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReductionAccMeta {
    pub(crate) local: u16,
    pub(crate) kind: ReductionAccKind,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// True iff all reduction sites on `local` preserve `(rows, cols)` across iterations.
    pub(crate) shape_invariant: bool,
    /// True iff all reduction sites on `local` preserve `kind` within `Real|Complex` or `String`
    /// (no `Real :* String` / `Real * String` widening or mixed `IncDec` + `Binary` widening).
    pub(crate) kind_invariant: bool,
    /// True iff every reduction site on `local` is `VJoin` (`\`): in `vm.rs::join_values`, `\`
    /// preserves `cols` and type class across ALL iterations (even when `rows == 0`), and any
    /// delta with `dc != cols` (including `0 x 0` against `cols > 0`) is guaranteed `r(3200)`.
    pub(crate) only_vjoin: bool,
    /// True iff every reduction site on `local` is `HJoin` (`,`): preserves `rows` and type class
    /// across ALL iterations (even when `cols == 0`), and any delta with `dr != rows` is `r(3200)`.
    pub(crate) only_hjoin: bool,
    /// True iff `local` has any `IncDec` (`++`/`--`) reduction site (requires `Real`).
    pub(crate) has_inc_dec: bool,
    /// True iff `local` has any `VJoin`/`HJoin` site.
    pub(crate) has_join: bool,
    /// True iff `local` has any `Mul` (`*`) site.
    pub(crate) has_mul: bool,
    /// True iff `local` has any `ColonMul` (`:*`) site.
    pub(crate) has_colon_mul: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn mata_value_kind_shape(v: &MataValue) -> (ReductionAccKind, usize, usize) {
    match v {
        MataValue::RealMatrix(m) => (ReductionAccKind::Real, m.rows(), m.cols()),
        MataValue::ComplexMatrix(m) => (ReductionAccKind::Complex, m.rows(), m.cols()),
        MataValue::StringMatrix(m) => (ReductionAccKind::String, m.rows(), m.cols()),
        MataValue::Void => (ReductionAccKind::Real, 0, 0),
        _ => (ReductionAccKind::Other, v.rows(), v.cols()),
    }
}

/// Validate a deferred reduction delta on the worker against `meta` (snapshotted at batch start).
///
/// - Returns `Err(e)` ONLY when the error is 100% guaranteed for any valid preceding reduction
///   state (e.g. `2x2 + 3x3`, `1x2 \ 0x0`, or guaranteed type mismatch).
/// - Returns `Ok(true)` iff the delta is guaranteed conformable, type-valid, AND invariant-
///   preserving against `meta` (so if all preceding deltas in the batch also returned `Ok(true)`,
///   no merge-time type/conformability error can occur and the 50 ms valve stays disarmed).
/// - Returns `Ok(false)` iff this delta can legally change the accumulator's shape or type class
///   (advances `batch_unvalidated_red` so iterations at/after it get the 50 ms safety valve).
#[cfg(not(target_arch = "wasm32"))]
fn validate_reduction_delta(
    meta: &ReductionAccMeta,
    kind: &ReductionDeltaKind,
) -> MataResult<bool> {
    let is_num =
        |k: ReductionAccKind| matches!(k, ReductionAccKind::Real | ReductionAccKind::Complex);
    match kind {
        ReductionDeltaKind::IncDec(op) => {
            if meta.kind != ReductionAccKind::Real {
                return Err(MataError::runtime(
                    3253,
                    format!("{}: real required", op.symbol()),
                ));
            }
            // `IncDec` on `Real` always succeeds and preserves `(Real, rows, cols)`; any sibling
            // `Binary` delta emitting `Complex` or `String` returns `Ok(false)` and arms the valve.
            Ok(true)
        }
        ReductionDeltaKind::Binary(red_op, delta_val) => {
            let (dkind, dr, dc) = match delta_val {
                ReductionDeltaVal::RealScalar(_) => (ReductionAccKind::Real, 1, 1),
                ReductionDeltaVal::Value(v) => mata_value_kind_shape(v),
            };
            let real_if_inc_dec = !meta.has_inc_dec || dkind == ReductionAccKind::Real;
            match red_op {
                OrderedReductionOp::Add | OrderedReductionOp::Sub => {
                    let allow_str = matches!(red_op, OrderedReductionOp::Add);
                    let type_ok = (is_num(meta.kind) && is_num(dkind))
                        || (allow_str
                            && meta.kind == ReductionAccKind::String
                            && dkind == ReductionAccKind::String);
                    if meta.kind_invariant {
                        if !type_ok {
                            return Err(MataError::type_mismatch(format!(
                                "reduction {}",
                                red_op.to_binary_op().symbol()
                            )));
                        }
                    } else if dkind == ReductionAccKind::Other {
                        return Err(MataError::type_mismatch(format!(
                            "reduction {}",
                            red_op.to_binary_op().symbol()
                        )));
                    }
                    if meta.shape_invariant && (dr, dc) != (meta.rows, meta.cols) {
                        return Err(MataError::Conformability(format!(
                            "{} x {} {} {} x {}",
                            meta.rows,
                            meta.cols,
                            red_op.to_binary_op().symbol(),
                            dr,
                            dc
                        )));
                    }
                    Ok(type_ok
                        && real_if_inc_dec
                        && !meta.has_join
                        && !meta.has_mul
                        && !meta.has_colon_mul
                        && (dr, dc) == (meta.rows, meta.cols))
                }
                OrderedReductionOp::ColonAdd | OrderedReductionOp::ColonSub => {
                    let allow_str = matches!(red_op, OrderedReductionOp::ColonAdd);
                    let type_ok = (is_num(meta.kind) && is_num(dkind))
                        || (allow_str
                            && meta.kind == ReductionAccKind::String
                            && dkind == ReductionAccKind::String);
                    if meta.kind_invariant {
                        if !type_ok {
                            return Err(MataError::type_mismatch(format!(
                                "reduction {}",
                                red_op.to_binary_op().symbol()
                            )));
                        }
                    } else if dkind == ReductionAccKind::Other {
                        return Err(MataError::type_mismatch(format!(
                            "reduction {}",
                            red_op.to_binary_op().symbol()
                        )));
                    }
                    if !meta.has_join && !meta.has_mul {
                        // Guaranteed c-conformability failure even under legal prior broadcasts:
                        // - 2D `(r>1, c>1)` shape never widens;
                        // - row vector `(1, c>1)` can only widen rows `(M, c)`, so `dc` must be 1 or `c`;
                        // - col vector `(r>1, 1)` can only widen cols `(r, N)`, so `dr` must be 1 or `r`.
                        let impossible = if meta.shape_invariant {
                            crate::vm::colon_shape((meta.rows, meta.cols), (dr, dc)).is_err()
                        } else if meta.rows == 1 && meta.cols > 1 {
                            dc != 1 && dc != meta.cols
                        } else if meta.cols == 1 && meta.rows > 1 {
                            dr != 1 && dr != meta.rows
                        } else {
                            false
                        };
                        if impossible {
                            return Err(MataError::Conformability(format!(
                                "{} x {} {} {} x {}",
                                meta.rows,
                                meta.cols,
                                red_op.to_binary_op().symbol(),
                                dr,
                                dc
                            )));
                        }
                    }
                    if type_ok && real_if_inc_dec {
                        if dr == 1 && dc == 1 {
                            return Ok(true);
                        }
                        if !meta.has_join
                            && !meta.has_mul
                            && crate::vm::colon_shape((meta.rows, meta.cols), (dr, dc))
                                == Ok((meta.rows, meta.cols))
                        {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
                OrderedReductionOp::ColonMul => {
                    if dkind == ReductionAccKind::Other || meta.kind == ReductionAccKind::Other {
                        return Err(MataError::type_mismatch("reduction :*"));
                    }
                    if !meta.has_join && !meta.has_mul {
                        let impossible = if meta.shape_invariant {
                            crate::vm::colon_shape((meta.rows, meta.cols), (dr, dc)).is_err()
                        } else if meta.rows == 1 && meta.cols > 1 {
                            dc != 1 && dc != meta.cols
                        } else if meta.cols == 1 && meta.rows > 1 {
                            dr != 1 && dr != meta.rows
                        } else {
                            false
                        };
                        if impossible {
                            return Err(MataError::Conformability(format!(
                                "{} x {} :* {} x {}",
                                meta.rows, meta.cols, dr, dc
                            )));
                        }
                    }
                    if is_num(meta.kind) && is_num(dkind) && real_if_inc_dec {
                        if dr == 1 && dc == 1 {
                            return Ok(true);
                        }
                        if !meta.has_join
                            && !meta.has_mul
                            && crate::vm::colon_shape((meta.rows, meta.cols), (dr, dc))
                                == Ok((meta.rows, meta.cols))
                        {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
                OrderedReductionOp::Mul => {
                    if dkind == ReductionAccKind::Other || meta.kind == ReductionAccKind::Other {
                        return Err(MataError::type_mismatch("reduction *"));
                    }
                    if is_num(meta.kind) && is_num(dkind) && real_if_inc_dec {
                        // Multiplying any numeric matrix/scalar by a numeric scalar `1x1` (or
                        // square `k x k` by `k x k` when no join reshapes the accumulator) is
                        // invariant-preserving; any sibling non-numeric/reshaping delta in the
                        // batch advances `batch_unvalidated_red`.
                        if (dr == 1 && dc == 1)
                            || (!meta.has_join
                                && meta.rows == meta.cols
                                && meta.rows > 1
                                && dr == meta.rows
                                && dc == meta.cols)
                        {
                            return Ok(true);
                        }
                    }
                    if meta.kind_invariant
                        && is_num(meta.kind)
                        && dkind == ReductionAccKind::String
                        && (meta.rows != 1 || meta.cols != 1)
                    {
                        return Err(MataError::type_mismatch("reduction *"));
                    }
                    Ok(false)
                }
                OrderedReductionOp::VJoin => {
                    let type_ok = (is_num(meta.kind) && is_num(dkind))
                        || (meta.kind == ReductionAccKind::String
                            && dkind == ReductionAccKind::String);
                    if meta.only_vjoin {
                        // Exact `vm.rs::join_values` / `vjoin` contract: type class and `cols` are
                        // strictly invariant across ALL iterations (including `0 x k` accumulators
                        // and `0 x 0` deltas, where `(1, 2) \ J(0, 0, .)` is ALWAYS `r(3200)`!).
                        if !type_ok {
                            return Err(MataError::type_mismatch("reduction \\"));
                        }
                        if dc != meta.cols {
                            return Err(MataError::Conformability(format!(
                                "{} x {} \\ {} x {}",
                                meta.rows, meta.cols, dr, dc
                            )));
                        }
                        return Ok(true);
                    }
                    if meta.kind_invariant && !type_ok {
                        return Err(MataError::type_mismatch("reduction \\"));
                    }
                    Ok(false)
                }
                OrderedReductionOp::HJoin => {
                    let type_ok = (is_num(meta.kind) && is_num(dkind))
                        || (meta.kind == ReductionAccKind::String
                            && dkind == ReductionAccKind::String);
                    if meta.only_hjoin {
                        // Exact `vm.rs::join_values` / `hjoin` contract: type class and `rows` are
                        // strictly invariant across ALL iterations (including `k x 0` accumulators
                        // and `0 x 0` deltas, where `(1 \ 2) , J(0, 0, .)` is ALWAYS `r(3200)`!).
                        if !type_ok {
                            return Err(MataError::type_mismatch("reduction ,"));
                        }
                        if dr != meta.rows {
                            return Err(MataError::Conformability(format!(
                                "{} x {} , {} x {}",
                                meta.rows, meta.cols, dr, dc
                            )));
                        }
                        return Ok(true);
                    }
                    if meta.kind_invariant && !type_ok {
                        return Err(MataError::type_mismatch("reduction ,"));
                    }
                    Ok(false)
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn dimsel_same_coalesce_target(a: &DimSel, b: &DimSel) -> bool {
    matches!(
        (a, b),
        (DimSel::All, DimSel::All) | (DimSel::One(_), DimSel::One(_))
    ) && match (a, b) {
        (DimSel::One(x), DimSel::One(y)) => x == y,
        _ => true,
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl DisjointWrite {
    #[inline]
    fn payload_bytes(&self) -> usize {
        let sel_bytes = |s: &DimSel| match s {
            DimSel::List(v) => v.len().saturating_mul(std::mem::size_of::<usize>()),
            _ => 0,
        };
        let val_bytes = match &self.val {
            DisjointWriteVal::RealScalar(_) => 0,
            DisjointWriteVal::Value(v) => estimate_mata_value_bytes(v),
        };
        sel_bytes(&self.rows)
            .saturating_add(sel_bytes(&self.cols))
            .saturating_add(val_bytes)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ReductionDelta {
    #[inline]
    fn payload_bytes(&self) -> usize {
        match &self.kind {
            ReductionDeltaKind::IncDec(_) => 0,
            ReductionDeltaKind::Binary(_, ReductionDeltaVal::RealScalar(_)) => 0,
            ReductionDeltaKind::Binary(_, ReductionDeltaVal::Value(v)) => {
                estimate_mata_value_bytes(v)
            }
        }
    }
}

/// Per-iteration side-effect capture buffer passed into `exec_bc_loop::<true>`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct ParallelIterCapture<'a> {
    disjoint_targets: &'a [(u16, usize, usize, DisjointContainerKind)],
    reduction_metas: &'a [ReductionAccMeta],
    reduction_pc_map: &'a [Option<ReductionPcAction>],
    body_pc: usize,
    capture_bytes: &'a AtomicUsize,
    capture_limit: usize,
    batch_unvalidated_red: &'a AtomicUsize,
    current_iter: usize,
    pub(crate) budget_exceeded: bool,
    pub(crate) disjoint_writes: Vec<DisjointWrite>,
    pub(crate) reduction_deltas: Vec<ReductionDelta>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> ParallelIterCapture<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        disjoint_targets: &'a [(u16, usize, usize, DisjointContainerKind)],
        reduction_metas: &'a [ReductionAccMeta],
        reduction_pc_map: &'a [Option<ReductionPcAction>],
        body_pc: usize,
        capture_bytes: &'a AtomicUsize,
        capture_limit: usize,
        batch_unvalidated_red: &'a AtomicUsize,
        current_iter: usize,
    ) -> Self {
        Self {
            disjoint_targets,
            reduction_metas,
            reduction_pc_map,
            body_pc,
            capture_bytes,
            capture_limit,
            batch_unvalidated_red,
            current_iter,
            budget_exceeded: false,
            disjoint_writes: Vec::new(),
            reduction_deltas: Vec::new(),
        }
    }

    #[inline]
    fn charge_bytes(&mut self, bytes: usize) -> MataResult<()> {
        let prev = self.capture_bytes.fetch_add(bytes, Ordering::Relaxed);
        if prev.saturating_add(bytes) > self.capture_limit {
            self.budget_exceeded = true;
            return Err(MataError::host(
                3900,
                "parallel capture memory budget exceeded",
            ));
        }
        Ok(())
    }

    /// Fallibly reserve & budget the `live_out_privates` output vector before extracting values
    /// (prevents infallible `Vec::reserve` aborts under tight `ulimit -v`).
    pub(crate) fn try_alloc_live_outs(
        &mut self,
        count: usize,
    ) -> MataResult<Vec<(u16, MataValue)>> {
        let hdr_bytes = count.saturating_mul(std::mem::size_of::<(u16, MataValue)>());
        self.charge_bytes(hdr_bytes)?;
        let mut out: Vec<(u16, MataValue)> = Vec::new();
        if !try_reserve_fallible(&mut out, count) {
            self.budget_exceeded = true;
            return Err(MataError::host(
                3900,
                "parallel capture memory budget exceeded",
            ));
        }
        Ok(out)
    }

    /// Charge the complete estimated backing bytes of one extracted live-out value.
    pub(crate) fn charge_live_out_value(&mut self, v: &MataValue) -> MataResult<()> {
        self.charge_bytes(estimate_mata_value_bytes(v))
    }

    /// Record a validated disjoint write with same-target overwrite coalescing (keeps repeated
    /// writes like `for (k=1; k<=30000; k++) out[i] = k` strictly `O(1)` in memory!) and fallible
    /// byte-budgeted growth.
    pub(crate) fn push_disjoint_write(&mut self, w: DisjointWrite) -> MataResult<()> {
        let coalescible = matches!(
            (&w.rows, &w.cols),
            (DimSel::One(_), DimSel::One(_))
                | (DimSel::One(_), DimSel::All)
                | (DimSel::All, DimSel::One(_))
        );
        if coalescible {
            let start = self.disjoint_writes.len().saturating_sub(8);
            let mut matched = None;
            for (off, existing) in self.disjoint_writes[start..].iter().enumerate().rev() {
                if existing.local != w.local {
                    continue;
                }
                if dimsel_same_coalesce_target(&existing.rows, &w.rows)
                    && dimsel_same_coalesce_target(&existing.cols, &w.cols)
                {
                    matched = Some((start + off, existing.payload_bytes()));
                    break;
                }
                // Only scan past another write to the same container when BOTH writes are single-cell
                // `(One, One)` selectors (provably disjoint since they are not the same target).
                // Never cross an intervening row/col/range/list write to the same container!
                let both_single_cell = matches!(
                    (&existing.rows, &existing.cols, &w.rows, &w.cols),
                    (
                        DimSel::One(_),
                        DimSel::One(_),
                        DimSel::One(_),
                        DimSel::One(_)
                    )
                );
                if !both_single_cell {
                    break;
                }
            }
            if let Some((idx, old_bytes)) = matched {
                let new_bytes = w.payload_bytes();
                if new_bytes > old_bytes {
                    self.charge_bytes(new_bytes - old_bytes)?;
                }
                self.disjoint_writes[idx].val = w.val;
                return Ok(());
            }
        }
        let bytes = std::mem::size_of::<DisjointWrite>().saturating_add(w.payload_bytes());
        self.charge_bytes(bytes)?;
        if !try_reserve_fallible(&mut self.disjoint_writes, 1) {
            self.budget_exceeded = true;
            return Err(MataError::host(
                3900,
                "parallel capture memory budget exceeded",
            ));
        }
        self.disjoint_writes.push(w);
        Ok(())
    }

    /// Validate & record a reduction delta with fallible byte-budgeted growth. Guaranteed shape or
    /// type errors fail immediately inside the worker (setting `earliest_err` before any later
    /// loop); unvalidated shape-changing deltas arm the `50 ms` speculative elapsed-time guard.
    pub(crate) fn push_reduction_delta(&mut self, d: ReductionDelta) -> MataResult<()> {
        if let Some(meta) = self.reduction_metas.iter().find(|m| m.local == d.local) {
            let fully_validated = validate_reduction_delta(meta, &d.kind)?;
            if !fully_validated {
                self.batch_unvalidated_red
                    .fetch_min(self.current_iter, Ordering::AcqRel);
            }
        } else {
            self.batch_unvalidated_red
                .fetch_min(self.current_iter, Ordering::AcqRel);
        }
        let bytes = std::mem::size_of::<ReductionDelta>().saturating_add(d.payload_bytes());
        self.charge_bytes(bytes)?;
        if !try_reserve_fallible(&mut self.reduction_deltas, 1) {
            self.budget_exceeded = true;
            return Err(MataError::host(
                3900,
                "parallel capture memory budget exceeded",
            ));
        }
        self.reduction_deltas.push(d);
        Ok(())
    }

    #[inline]
    pub(crate) fn reduction_action(&self, pc: usize) -> Option<ReductionPcAction> {
        self.reduction_pc_map
            .get(pc.wrapping_sub(self.body_pc))
            .copied()
            .flatten()
    }

    #[inline]
    pub(crate) fn disjoint_shape(&self, local: u16) -> Option<(usize, usize)> {
        self.disjoint_targets
            .iter()
            .find(|&&(l, _, _, _)| l == local)
            .map(|&(_, r, c, _)| (r, c))
    }

    #[inline]
    pub(crate) fn disjoint_target(
        &self,
        local: u16,
    ) -> Option<(usize, usize, DisjointContainerKind)> {
        self.disjoint_targets
            .iter()
            .find(|&&(l, _, _, _)| l == local)
            .map(|&(_, r, c, k)| (r, c, k))
    }
}

/// Dummy zero-sized stub for `wasm32` so `exec_bc_loop<const PARALLEL_WORKER: bool>` compiles
/// cleanly on `wasm32` with zero thread/capture code!
#[cfg(target_arch = "wasm32")]
pub(crate) struct ParallelIterCapture<'a>(std::marker::PhantomData<&'a ()>);

#[cfg(target_arch = "wasm32")]
#[allow(dead_code)]
impl<'a> ParallelIterCapture<'a> {
    #[inline]
    pub(crate) fn reduction_action(&self, _pc: usize) -> Option<ReductionPcAction> {
        None
    }

    #[inline]
    pub(crate) fn disjoint_shape(&self, _local: u16) -> Option<(usize, usize)> {
        None
    }

    #[inline]
    pub(crate) fn disjoint_target(
        &self,
        _local: u16,
    ) -> Option<(usize, usize, DisjointContainerKind)> {
        None
    }
}

/// Worker-side conformability & type validation matching [`assign_elements_dimsel`] 100% so any
/// shape or type error on iteration `k` fires immediately inside the worker.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_disjoint_write(
    tr: usize,
    tc: usize,
    kind: DisjointContainerKind,
    rows: &DimSel,
    cols: &DimSel,
    val: &MataValue,
) -> MataResult<()> {
    let check_bounds = |sel: &DimSel, dim: usize, label: &str| -> MataResult<()> {
        match sel {
            DimSel::All => Ok(()),
            DimSel::One(i) => {
                if *i >= dim {
                    Err(MataError::IndexOutOfBounds(format!(
                        "{label} {} of {dim}",
                        i + 1
                    )))
                } else {
                    Ok(())
                }
            }
            DimSel::Range(a, b) => {
                if *b > dim || *a > *b {
                    Err(MataError::IndexOutOfBounds(format!(
                        "{label} range of {dim}"
                    )))
                } else {
                    Ok(())
                }
            }
            DimSel::List(idxs) => {
                for &i in idxs {
                    if i >= dim {
                        return Err(MataError::IndexOutOfBounds(format!(
                            "{label} {} of {dim}",
                            i + 1
                        )));
                    }
                }
                Ok(())
            }
        }
    };
    check_bounds(rows, tr, "row")?;
    check_bounds(cols, tc, "column")?;
    let nr = rows.len(tr);
    let nc = cols.len(tc);
    if val.shape() != (nr, nc) {
        return Err(MataError::Conformability(format!(
            "assignment of {} x {} into {nr} x {nc}",
            val.rows(),
            val.cols()
        )));
    }
    match (kind, val) {
        (DisjointContainerKind::Real, MataValue::RealMatrix(_))
        | (DisjointContainerKind::String, MataValue::StringMatrix(_))
        | (
            DisjointContainerKind::Complex,
            MataValue::ComplexMatrix(_) | MataValue::RealMatrix(_),
        ) => Ok(()),
        (DisjointContainerKind::Real, _) => Err(MataError::runtime(
            3253,
            "subscripted assignment: real required",
        )),
        (DisjointContainerKind::String, _) => Err(MataError::runtime(
            3254,
            "subscripted assignment: string required",
        )),
        (DisjointContainerKind::Complex, _) => Err(MataError::type_mismatch(
            "subscripted assignment into complex",
        )),
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum RoSnapshot {
    Real(MataReal),
    Value(MataValue),
}

#[cfg(not(target_arch = "wasm32"))]
struct IterOutput {
    disjoint_writes: Vec<DisjointWrite>,
    reduction_deltas: Vec<ReductionDelta>,
    live_out_privates: Vec<(u16, MataValue)>,
    traces: Vec<WorkerTraceEvent>,
    counters: crate::vm::MataExecCounters,
    sorted_rows: usize,
}

#[cfg(not(target_arch = "wasm32"))]
enum WorkerErr {
    Mata(MataError),
    RngCountMismatch,
    CaptureBudgetExceeded,
    SpeculativeFallback,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct WorkerBatchResult {
    outputs: Vec<(usize, IterOutput)>,
    earliest_err: Option<(usize, WorkerErr)>,
    exec_ns: u128,
}

/// Isolated host adapter handed to each parallel worker VM:
/// - Serves exact deterministic pre-drawn `mt64` slices (`uniforms`, `normals`).
/// - Polls the parent host's thread-safe `cancel_poll` and earlier-iteration `earliest_err`.
/// - Enforces [`UNVALIDATED_REDUCTION_TIME_BUDGET`] (`50 ms`) ONLY when this iteration has already
///   pushed an unvalidated deferred reduction delta (zero ceiling on legitimate heavy iterations!).
/// - Fails closed on any unexpected host call.
#[cfg(not(target_arch = "wasm32"))]
struct ParallelWorkerHost<'a> {
    uniforms: &'a [f64],
    normals: &'a [f64],
    u_cursor: usize,
    n_cursor: usize,
    rng_overflow: bool,
    cancel_poll: Option<&'a (dyn Fn() -> bool + Send + Sync)>,
    earliest_err: &'a AtomicUsize,
    current_iter: usize,
    batch_unvalidated_red: &'a AtomicUsize,
    probe_deadline: Option<Instant>,
    iter_start: Cell<Option<Instant>>,
    speculative_abort: Cell<bool>,
    user_cancelled: Cell<bool>,
    /// The rows that `sort()` and others sorted in this iteration.
    sorted_rows: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl<'a> ParallelWorkerHost<'a> {
    fn new(
        cancel_poll: Option<&'a (dyn Fn() -> bool + Send + Sync)>,
        earliest_err: &'a AtomicUsize,
        batch_unvalidated_red: &'a AtomicUsize,
    ) -> Self {
        Self {
            uniforms: &[],
            normals: &[],
            u_cursor: 0,
            n_cursor: 0,
            rng_overflow: false,
            cancel_poll,
            earliest_err,
            current_iter: 0,
            batch_unvalidated_red,
            probe_deadline: None,
            iter_start: Cell::new(None),
            speculative_abort: Cell::new(false),
            user_cancelled: Cell::new(false),
            sorted_rows: 0,
        }
    }

    fn reset_for_iter(&mut self, iter_idx: usize, uniforms: &'a [f64], normals: &'a [f64]) {
        self.uniforms = uniforms;
        self.normals = normals;
        self.u_cursor = 0;
        self.n_cursor = 0;
        self.rng_overflow = false;
        self.current_iter = iter_idx;
        self.iter_start.set(None);
        self.speculative_abort.set(false);
        self.user_cancelled.set(false);
        self.sorted_rows = 0;
    }

    #[inline]
    fn consumed_exact(&self) -> bool {
        !self.rng_overflow
            && self.u_cursor == self.uniforms.len()
            && self.n_cursor == self.normals.len()
    }

    #[inline]
    fn poll_user_cancelled(&self) -> bool {
        if self.user_cancelled.get() {
            return true;
        }
        if self.cancel_poll.is_some_and(|poll| poll()) {
            self.user_cancelled.set(true);
            return true;
        }
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl MataHost for ParallelWorkerHost<'_> {
    fn dataset_revision(&self) -> u64 {
        0
    }
    fn structural_revision(&self) -> u64 {
        0
    }
    fn st_nobs(&self) -> usize {
        0
    }
    fn st_nvar(&self) -> usize {
        0
    }
    fn st_data(
        &self,
        _: &ObsSpec,
        _: &VarSpec,
        _: Option<&SelectVar>,
    ) -> MataResult<crate::value::RealMatrix> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_sdata(
        &self,
        _: &ObsSpec,
        _: &VarSpec,
        _: Option<&SelectVar>,
    ) -> MataResult<crate::value::StringMatrix> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_store(
        &mut self,
        _: &ObsSpec,
        _: &VarSpec,
        _: Option<&SelectVar>,
        _: &crate::value::RealMatrix,
    ) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_sstore(
        &mut self,
        _: &ObsSpec,
        _: &VarSpec,
        _: Option<&SelectVar>,
        _: &crate::value::StringMatrix,
    ) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_view(
        &self,
        _: &ObsSpec,
        _: &VarSpec,
        _: Option<&SelectVar>,
    ) -> MataResult<crate::value::ViewHandle> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_sview(
        &self,
        _: &ObsSpec,
        _: &VarSpec,
        _: Option<&SelectVar>,
    ) -> MataResult<crate::value::ViewHandle> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn view_read(
        &self,
        _: &crate::value::ViewHandle,
        _: Option<&[usize]>,
        _: Option<&[usize]>,
    ) -> MataResult<MataValue> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn view_write(
        &mut self,
        _: &crate::value::ViewHandle,
        _: Option<&[usize]>,
        _: Option<&[usize]>,
        _: &MataValue,
    ) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_addvar(&mut self, _: &[AddVarType], _: &[String], _: bool) -> MataResult<Vec<usize>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_addobs(&mut self, _: usize, _: bool) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_varindex(&self, _: &str, _: bool) -> MataResult<Option<usize>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_varname(&self, _: usize) -> MataResult<String> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_isnumvar(&self, _: &VarRef) -> MataResult<bool> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_isstrvar(&self, _: &VarRef) -> MataResult<bool> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_matrix(&self, _: &str) -> MataResult<Option<crate::value::RealMatrix>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_matrix_set(&mut self, _: &str, _: Option<&crate::value::RealMatrix>) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_replacematrix(&mut self, _: &str, _: &crate::value::RealMatrix) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_matrixrowstripe(&self, _: &str) -> MataResult<Option<MatrixStripe>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_matrixcolstripe(&self, _: &str) -> MataResult<Option<MatrixStripe>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_matrixrowstripe_set(
        &mut self,
        _: &str,
        _: Option<&[(String, String)]>,
    ) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_matrixcolstripe_set(
        &mut self,
        _: &str,
        _: Option<&[(String, String)]>,
    ) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_numscalar(&self, _: &str) -> MataResult<Option<MataReal>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_numscalar_set(&mut self, _: &str, _: Option<MataReal>) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_strscalar(&self, _: &str) -> MataResult<Option<Vec<u8>>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_strscalar_set(&mut self, _: &str, _: Option<&[u8]>) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_local(&self, _: &str) -> MataResult<Vec<u8>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_local_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_global(&self, _: &str) -> MataResult<Vec<u8>> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn st_global_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn exec_stata(&mut self, _: &str, _: ExecStataOptions) -> MataResult<i32> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn write_output(&mut self, _: &str) {}
    /// A loop that prints a value goes on serially.
    fn display_line_size(&mut self) -> MataResult<Option<usize>> {
        self.speculative_abort.set(true);
        Err(MataError::Interrupted)
    }
    fn record_mata_fn_trace(&mut self, _: &str, _: &str) {}
    fn is_interrupted(&self) -> bool {
        if self.poll_user_cancelled() {
            return true;
        }
        if self.current_iter >= self.earliest_err.load(Ordering::Acquire) {
            self.speculative_abort.set(true);
            return true;
        }
        if let Some(deadline) = self.probe_deadline
            && Instant::now() >= deadline
        {
            self.speculative_abort.set(true);
            return true;
        }
        if self.current_iter >= self.batch_unvalidated_red.load(Ordering::Acquire) {
            let start = match self.iter_start.get() {
                Some(t) => t,
                None => {
                    let now = Instant::now();
                    self.iter_start.set(Some(now));
                    now
                }
            };
            if start.elapsed() >= UNVALIDATED_REDUCTION_TIME_BUDGET {
                self.speculative_abort.set(true);
                return true;
            }
        }
        false
    }
    fn resolve_path(&self, _: &str) -> MataResult<std::path::PathBuf> {
        Err(MataError::NotImplemented(
            "disallowed host call in parallel Mata worker".into(),
        ))
    }
    fn fs_is_file(&self, _: &std::path::Path) -> bool {
        false
    }
    /// The numbers depend on how many rows the iterations before sorted, which a worker does not
    /// know. Where they are needed, the loop goes on serially.
    fn sort_numbers(&mut self, rows: usize, needed: bool) -> MataResult<SortStream> {
        if needed {
            self.speculative_abort.set(true);
            return Err(MataError::Interrupted);
        }
        self.sorted_rows += rows;
        Ok(SortStream::default())
    }
    fn rng_uniform(&mut self) -> f64 {
        if let Some(&u) = self.uniforms.get(self.u_cursor) {
            self.u_cursor += 1;
            u
        } else {
            self.rng_overflow = true;
            f64::NAN
        }
    }
    fn rng_normal(&mut self) -> f64 {
        if let Some(&z) = self.normals.get(self.n_cursor) {
            self.n_cursor += 1;
            z
        } else {
            self.rng_overflow = true;
            f64::NAN
        }
    }
    fn rng_set_seed(&mut self, _: u64) -> MataResult<()> {
        Err(MataError::NotImplemented(
            "disallowed rng_set_seed in parallel Mata worker".into(),
        ))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn build_reduction_pc_map(plan: &ParallelLoopPlan) -> Option<Vec<Option<ReductionPcAction>>> {
    let body_pc = plan.body_pc as usize;
    let body_len = (plan.latch_pc - plan.body_pc) as usize;
    let mut map: Vec<Option<ReductionPcAction>> = Vec::new();
    if !try_reserve_fallible(&mut map, body_len) {
        return None;
    }
    map.resize(body_len, None);
    for red in &plan.reductions {
        for site in &red.sites {
            match site.kind {
                ReductionSiteKind::IncDec { op } => {
                    map[(site.op_pc as usize) - body_pc] = Some(ReductionPcAction::IncDec {
                        local: red.local,
                        op,
                    });
                }
                ReductionSiteKind::Compound {
                    load_pc,
                    rhs_reg,
                    op,
                } => {
                    if let Some(lpc) = load_pc {
                        map[(lpc as usize) - body_pc] = Some(ReductionPcAction::SkipLoad);
                    }
                    map[(site.op_pc as usize) - body_pc] = Some(ReductionPcAction::Compound {
                        local: red.local,
                        rhs_reg,
                        op,
                    });
                }
                ReductionSiteKind::BinaryStore {
                    load_pc,
                    binary_pc,
                    rhs_reg,
                    op,
                } => {
                    if let Some(lpc) = load_pc {
                        map[(lpc as usize) - body_pc] = Some(ReductionPcAction::SkipLoad);
                    }
                    map[(binary_pc as usize) - body_pc] = Some(ReductionPcAction::BinaryStore {
                        local: red.local,
                        rhs_reg,
                        op,
                    });
                }
                ReductionSiteKind::FusedTernaryStore {
                    load_pc,
                    fused_pc,
                    a_reg,
                    b_reg,
                    op1,
                    op2,
                } => {
                    if let Some(lpc) = load_pc {
                        map[(lpc as usize) - body_pc] = Some(ReductionPcAction::SkipLoad);
                    }
                    map[(fused_pc as usize) - body_pc] =
                        Some(ReductionPcAction::FusedTernaryStore {
                            local: red.local,
                            a_reg,
                            b_reg,
                            op1,
                            op2,
                        });
                }
            }
        }
    }
    Some(map)
}

#[cfg(not(target_arch = "wasm32"))]
fn snapshot_reduction_metas(
    vm: &MataVm,
    regs: &[BcReg],
    plan: &ParallelLoopPlan,
) -> Option<Vec<ReductionAccMeta>> {
    let mut metas: Vec<ReductionAccMeta> = Vec::new();
    if !try_reserve_fallible(&mut metas, plan.reductions.len()) {
        return None;
    }
    for red in &plan.reductions {
        let (kind, rows, cols) = match &regs[red.local as usize] {
            BcReg::Real(_) => (ReductionAccKind::Real, 1, 1),
            BcReg::Value(v) => mata_value_kind_shape(v),
            BcReg::Slot(id) => mata_value_kind_shape(vm.slot_raw_value(*id)?),
            BcReg::Uninit => return None,
        };
        let mut has_inc_dec = false;
        let mut has_binary = false;
        let mut has_colon = false;
        let mut has_colon_mul = false;
        let mut has_mul = false;
        let mut has_vjoin = false;
        let mut has_hjoin = false;
        let mut has_other_op = false;
        for site in &red.sites {
            match site.kind {
                ReductionSiteKind::IncDec { .. } => {
                    has_inc_dec = true;
                    has_other_op = true;
                }
                ReductionSiteKind::Compound { op, .. }
                | ReductionSiteKind::BinaryStore { op, .. }
                | ReductionSiteKind::FusedTernaryStore { op2: op, .. } => {
                    has_binary = true;
                    match op {
                        OrderedReductionOp::Add | OrderedReductionOp::Sub => has_other_op = true,
                        OrderedReductionOp::ColonAdd | OrderedReductionOp::ColonSub => {
                            has_colon = true;
                            has_other_op = true;
                        }
                        OrderedReductionOp::ColonMul => {
                            has_colon = true;
                            has_colon_mul = true;
                            has_other_op = true;
                        }
                        OrderedReductionOp::Mul => {
                            has_mul = true;
                            has_other_op = true;
                        }
                        OrderedReductionOp::VJoin => has_vjoin = true,
                        OrderedReductionOp::HJoin => has_hjoin = true,
                    }
                }
            }
        }
        let has_join = has_vjoin || has_hjoin;
        // `Add`/`Sub`/`IncDec` never broadcast or reshape; `Colon*` preserves shape when `r>1 && c>1`.
        let shape_invariant = !has_join && !has_mul && (!has_colon || (rows > 1 && cols > 1));
        // `ColonMul`/`Mul` can turn `Real` into `String`; mixing `IncDec` with `Binary` can widen
        // `Real` to `Complex`; `VJoin`/`HJoin` NEVER change type class in `vm.rs::join_values`.
        let kind_invariant = !(has_colon_mul || has_mul || (has_inc_dec && has_binary));
        let only_vjoin = has_vjoin && !has_hjoin && !has_other_op;
        let only_hjoin = has_hjoin && !has_vjoin && !has_other_op;
        metas.push(ReductionAccMeta {
            local: red.local,
            kind,
            rows,
            cols,
            shape_invariant,
            kind_invariant,
            only_vjoin,
            only_hjoin,
            has_inc_dec,
            has_join,
            has_mul,
            has_colon_mul,
        });
    }
    Some(metas)
}

#[cfg(not(target_arch = "wasm32"))]
fn replay_dim_builtin_traces(
    vm: &mut MataVm,
    host: &mut dyn MataHost,
    bf: &BytecodeFunc,
    callee_indices: &[u16],
) {
    for &c_idx in callee_indices {
        let name = bf.callee_names[c_idx as usize].as_ref();
        if let Some(entry) = crate::stdlib::lookup_builtin(name) {
            vm.trace_builtin_call(host, entry.id, entry.name);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn reconcile_rng_after_commit(
    host: &mut dyn MataHost,
    saved_rng_state: Option<String>,
    committed: usize,
    schedule: &FixedRngSchedule,
) -> MataResult<()> {
    if let Some(saved) = saved_rng_state {
        if !host.parallel_rng_restore(&saved) {
            return Err(MataError::runtime(3300, "parallel RNG restore failed"));
        }
        if committed > 0 {
            PreDrawnRng::advance_host_only(host, committed, schedule)?;
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn write_iv_register(
    vm: &mut MataVm,
    sc: &mut BcExecScratch,
    next_birth: &mut u32,
    iv_local: u16,
    iv_val: i128,
) -> MataResult<()> {
    let r = MataReal::new(iv_val as f64);
    let li = iv_local as usize;
    match sc.regs[li] {
        BcReg::Slot(id) => vm.write_scalar_slot_fast(id, r),
        _ => {
            if sc.local_birth[li] == 0 {
                sc.local_birth[li] = *next_birth;
                *next_birth = next_birth.saturating_add(1);
            }
            let old = std::mem::replace(&mut sc.regs[li], BcReg::Real(r));
            vm.bc_recycle_reg(old);
            Ok(())
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_disjoint_unique(vm: &mut MataVm, regs: &mut [BcReg], local: u16) -> MataResult<()> {
    let li = local as usize;
    match &mut regs[li] {
        BcReg::Real(_) | BcReg::Uninit => Ok(()),
        BcReg::Value(v) => ensure_value_unique(v),
        BcReg::Slot(id) => {
            let id = *id;
            let v = vm.slot_raw_value_mut(id)?;
            ensure_value_unique(v)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_value_unique(v: &mut MataValue) -> MataResult<()> {
    match v {
        MataValue::RealMatrix(m) => {
            let _ = m.try_make_mut()?;
            Ok(())
        }
        MataValue::ComplexMatrix(m) => {
            let _ = m.try_make_mut()?;
            Ok(())
        }
        MataValue::StringMatrix(m) => {
            let _ = m.try_make_mut()?;
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn apply_disjoint_write_on_parent(
    vm: &mut MataVm,
    regs: &mut [BcReg],
    w: DisjointWrite,
) -> MataResult<()> {
    let li = w.local as usize;
    match w.val {
        DisjointWriteVal::RealScalar(x) => {
            if let (DimSel::One(r), DimSel::One(c)) = (&w.rows, &w.cols) {
                match &mut regs[li] {
                    BcReg::Real(cur) if *r == 0 && *c == 0 => {
                        *cur = x;
                        return Ok(());
                    }
                    BcReg::Value(MataValue::RealMatrix(m)) => {
                        m.set_real(*r, *c, x)?;
                        return Ok(());
                    }
                    BcReg::Slot(id) => {
                        let id = *id;
                        if let MataValue::RealMatrix(m) = vm.slot_raw_value_mut(id)? {
                            m.set_real(*r, *c, x)?;
                            return Ok(());
                        }
                    }
                    _ => {}
                }
            }
            let val = MataValue::RealMatrix(Matrix::scalar(x));
            apply_disjoint_value_on_parent(vm, regs, w.local, &w.rows, &w.cols, val)
        }
        DisjointWriteVal::Value(val) => {
            apply_disjoint_value_on_parent(vm, regs, w.local, &w.rows, &w.cols, val)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn apply_disjoint_value_on_parent(
    vm: &mut MataVm,
    regs: &mut [BcReg],
    local: u16,
    rows: &DimSel,
    cols: &DimSel,
    val: MataValue,
) -> MataResult<()> {
    let li = local as usize;
    if let BcReg::Real(old) = regs[li] {
        regs[li] = BcReg::Value(MataValue::RealMatrix(Matrix::scalar(old)));
    }
    match &mut regs[li] {
        BcReg::Value(target) => assign_elements_dimsel(target, rows, cols, val),
        BcReg::Slot(id) => {
            let id = *id;
            let target = vm.slot_raw_value_mut(id)?;
            assign_elements_dimsel(target, rows, cols, val)
        }
        BcReg::Real(_) | BcReg::Uninit => Err(MataError::Internal(
            "unexpected register state in parallel disjoint commit".into(),
        )),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_parent_reduction_val(vm: &MataVm, regs: &[BcReg], local: u16) -> MataResult<MataValue> {
    match &regs[local as usize] {
        BcReg::Real(r) => Ok(MataValue::RealMatrix(Matrix::scalar(*r))),
        BcReg::Value(v) => Ok(v.clone()),
        BcReg::Slot(id) => vm
            .slot_raw_value(*id)
            .cloned()
            .ok_or_else(|| MataError::Internal("missing reduction slot".into())),
        BcReg::Uninit => Err(MataError::Internal("uninitialized reduction local".into())),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn apply_single_reduction_delta(
    vm: &mut MataVm,
    cur: MataValue,
    kind: ReductionDeltaKind,
) -> MataResult<MataValue> {
    match kind {
        ReductionDeltaKind::IncDec(op) => {
            let delta = if op.is_increment() { 1.0 } else { -1.0 };
            match cur {
                MataValue::RealMatrix(m) => Ok(MataValue::RealMatrix(
                    m.try_map_owned(|x| unary_real(x, |y| y + delta))?,
                )),
                other => Err(MataError::runtime(
                    3253,
                    format!("{}{}: real required", op.symbol(), other.type_name()),
                )),
            }
        }
        ReductionDeltaKind::Binary(red_op, delta_val) => {
            let bop = red_op.to_binary_op();
            match (cur, delta_val) {
                (MataValue::RealMatrix(m), ReductionDeltaVal::RealScalar(r))
                    if m.is_scalar()
                        && !matches!(
                            red_op,
                            OrderedReductionOp::VJoin | OrderedReductionOp::HJoin
                        ) =>
                {
                    if let Some(res) = scalar_binary_real(bop, m.as_slice()[0], r) {
                        Ok(MataValue::RealMatrix(Matrix::scalar(res)))
                    } else {
                        vm.eval_binary_op(
                            bop,
                            MataValue::RealMatrix(m),
                            MataValue::RealMatrix(Matrix::scalar(r)),
                        )
                    }
                }
                (cur_v, ReductionDeltaVal::RealScalar(r)) => {
                    vm.eval_binary_op(bop, cur_v, MataValue::RealMatrix(Matrix::scalar(r)))
                }
                (cur_v, ReductionDeltaVal::Value(rv)) => vm.eval_binary_op(bop, cur_v, rv),
            }
        }
    }
}

/// Ultra-fast (~1.5–4 ns) pre-check rejecting tiny `trips < 16` counted loops (such as nested
/// `for (j = 1; j <= 3; j++)`, `for (j = 1; j <= k; j++)`, or `for (j = 1; j <= cols(X); j++)`
/// where `k`/`X` may live in either a register or a `BcReg::Slot`) BEFORE running full
/// `validate_loop_runtime_preconditions`. Only returns `true` when `trips < 16` is guaranteed.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn fast_trip_count_under_min(vm: &MataVm, plan: &ParallelLoopPlan, regs: &[BcReg]) -> bool {
    let start_r = match regs[plan.induction.iv_local as usize] {
        BcReg::Real(r) => r,
        BcReg::Slot(id) => {
            let Some(MataValue::RealMatrix(m)) = vm.slot_raw_value(id) else {
                return false;
            };
            let Some(r) = m.as_scalar_copy() else {
                return false;
            };
            r
        }
        _ => return false,
    };
    if start_r.is_missing() {
        return false;
    }
    let eval_fast = |expr: &SymScalar| -> Option<i64> {
        match expr.kind.as_ref() {
            SymScalarKind::Const(bits) => exact_i64_from_real(MataReal::new(f64::from_bits(*bits))),
            SymScalarKind::Local(l) => match regs[*l as usize] {
                BcReg::Real(r) => exact_i64_from_real(r),
                BcReg::Slot(id) => match vm.slot_raw_value(id) {
                    Some(MataValue::RealMatrix(m)) => {
                        m.as_scalar_copy().and_then(exact_i64_from_real)
                    }
                    _ => None,
                },
                _ => None,
            },
            SymScalarKind::RowsOf(l) => match &regs[*l as usize] {
                BcReg::Value(v) => RegValRef::Val(v)
                    .matrix_shape()
                    .and_then(|(r, _)| i64::try_from(r).ok()),
                BcReg::Real(_) => Some(1),
                BcReg::Slot(id) => vm
                    .slot_raw_value(*id)
                    .and_then(|v| RegValRef::Val(v).matrix_shape())
                    .and_then(|(r, _)| i64::try_from(r).ok()),
                _ => None,
            },
            SymScalarKind::ColsOf(l) => match &regs[*l as usize] {
                BcReg::Value(v) => RegValRef::Val(v)
                    .matrix_shape()
                    .and_then(|(_, c)| i64::try_from(c).ok()),
                BcReg::Real(_) => Some(1),
                BcReg::Slot(id) => vm
                    .slot_raw_value(*id)
                    .and_then(|v| RegValRef::Val(v).matrix_shape())
                    .and_then(|(_, c)| i64::try_from(c).ok()),
                _ => None,
            },
            _ => None,
        }
    };
    let bound = plan
        .induction
        .const_bound
        .or_else(|| eval_fast(&plan.induction.bound));
    let step = plan
        .induction
        .const_step
        .or_else(|| eval_fast(&plan.induction.step));
    let (Some(b), Some(s)) = (bound, step) else {
        return false;
    };
    // Fast 2-comparison unit-step path (zero `i128` division).
    if b.abs() <= (1i64 << 52) {
        let sf = start_r.to_stata_double();
        if s == 1 && matches!(plan.induction.cmp, LoopCmpOp::Le | LoopCmpOp::Lt) {
            return sf >= ((b - 14) as f64);
        }
        if s == -1 && matches!(plan.induction.cmp, LoopCmpOp::Ge | LoopCmpOp::Gt) {
            return sf <= ((b + 14) as f64);
        }
    }
    let Some(start) = exact_i64_from_real(start_r) else {
        return false;
    };
    matches!(
        compute_counted_trips(start, b, s, plan.induction.cmp),
        Some(t) if t < 16
    )
}

#[cfg(not(target_arch = "wasm32"))]
struct ParallelExecSnapshots {
    disjoint_targets: Vec<(u16, usize, usize, DisjointContainerKind)>,
    reduction_metas: Vec<ReductionAccMeta>,
    ro_snapshots: Vec<(u16, RoSnapshot)>,
    reduction_pc_map: Vec<Option<ReductionPcAction>>,
    est_capture_per_iter: usize,
}

#[cfg(not(target_arch = "wasm32"))]
fn build_parallel_exec_snapshots(
    vm: &MataVm,
    regs: &[BcReg],
    plan: &ParallelLoopPlan,
) -> Option<ParallelExecSnapshots> {
    let mut disjoint_targets: Vec<(u16, usize, usize, DisjointContainerKind)> = Vec::new();
    if !try_reserve_fallible(&mut disjoint_targets, plan.disjoint_outputs.len()) {
        return None;
    }
    for d in &plan.disjoint_outputs {
        let (r, c, kind) = match &regs[d.local as usize] {
            BcReg::Real(_) => (1, 1, DisjointContainerKind::Real),
            BcReg::Value(MataValue::RealMatrix(m)) => {
                (m.rows(), m.cols(), DisjointContainerKind::Real)
            }
            BcReg::Value(MataValue::ComplexMatrix(m)) => {
                (m.rows(), m.cols(), DisjointContainerKind::Complex)
            }
            BcReg::Value(MataValue::StringMatrix(m)) => {
                (m.rows(), m.cols(), DisjointContainerKind::String)
            }
            BcReg::Slot(id) => match vm.slot_raw_value(*id) {
                Some(MataValue::RealMatrix(m)) => (m.rows(), m.cols(), DisjointContainerKind::Real),
                Some(MataValue::ComplexMatrix(m)) => {
                    (m.rows(), m.cols(), DisjointContainerKind::Complex)
                }
                Some(MataValue::StringMatrix(m)) => {
                    (m.rows(), m.cols(), DisjointContainerKind::String)
                }
                _ => return None,
            },
            _ => return None,
        };
        disjoint_targets.push((d.local, r, c, kind));
    }

    let reduction_metas = if plan.reductions.is_empty() {
        Vec::new()
    } else {
        snapshot_reduction_metas(vm, regs, plan)?
    };

    let mut est_capture_per_iter = std::mem::size_of::<(usize, IterOutput)>();
    for d in &plan.disjoint_outputs {
        if let Some(&(_, r, c, kind)) = disjoint_targets.iter().find(|&&(l, _, _, _)| l == d.local)
        {
            let elem_bytes = match kind {
                DisjointContainerKind::Real => std::mem::size_of::<MataReal>(),
                DisjointContainerKind::Complex => std::mem::size_of::<crate::value::MataComplex>(),
                DisjointContainerKind::String => std::mem::size_of::<crate::value::MataString>(),
            };
            let slice_elems = match d.axis {
                DisjointAxis::Row => c,
                DisjointAxis::Col => r,
                DisjointAxis::Single => 1,
            };
            let per_target = if plan.has_inner_loop && slice_elems > 1 {
                slice_elems.saturating_mul(std::mem::size_of::<DisjointWrite>())
            } else {
                std::mem::size_of::<DisjointWrite>()
                    .saturating_add(slice_elems.saturating_mul(elem_bytes))
            };
            est_capture_per_iter = est_capture_per_iter.saturating_add(per_target);
        }
    }
    for m in &reduction_metas {
        if !m.only_vjoin && !m.only_hjoin {
            let elem_bytes = match m.kind {
                ReductionAccKind::Real => std::mem::size_of::<MataReal>(),
                ReductionAccKind::Complex => std::mem::size_of::<crate::value::MataComplex>(),
                ReductionAccKind::String => std::mem::size_of::<crate::value::MataString>(),
                ReductionAccKind::Other => std::mem::size_of::<MataValue>(),
            };
            let mat_bytes = m.rows.saturating_mul(m.cols).saturating_mul(elem_bytes);
            est_capture_per_iter = est_capture_per_iter
                .saturating_add(std::mem::size_of::<ReductionDelta>())
                .saturating_add(mat_bytes);
        }
    }

    let mut ro_snapshots: Vec<(u16, RoSnapshot)> = Vec::new();
    if !try_reserve_fallible(&mut ro_snapshots, plan.read_only_locals.len()) {
        return None;
    }
    for &l in &plan.read_only_locals {
        let snap = match &regs[l as usize] {
            BcReg::Real(r) => RoSnapshot::Real(*r),
            BcReg::Value(v) => {
                if let MataValue::RealMatrix(m) = v {
                    let _ = m.has_missing();
                }
                RoSnapshot::Value(v.clone())
            }
            BcReg::Slot(id) => {
                let v = vm.slot_raw_value(*id)?;
                if let MataValue::RealMatrix(m) = v {
                    let _ = m.has_missing();
                }
                RoSnapshot::Value(v.clone())
            }
            BcReg::Uninit => return None,
        };
        ro_snapshots.push((l, snap));
    }

    let reduction_pc_map = if plan.reductions.is_empty() {
        Vec::new()
    } else {
        build_reduction_pc_map(plan)?
    };

    Some(ParallelExecSnapshots {
        disjoint_targets,
        reduction_metas,
        ro_snapshots,
        reduction_pc_map,
        est_capture_per_iter,
    })
}

/// Outcome of the syntax-agnostic isolated 75%-index dry-run probe.
#[cfg(not(target_arch = "wasm32"))]
enum MidProbeOutcome {
    /// Probed iteration(s) completed cleanly (or hit the 2 ms heavy ceiling) with measured `ns`.
    Measured(u128),
    /// Probed iteration errored, hit capture budget, or could not allocate -> stay serial without
    /// marking the site permanently cheap.
    StaySerial,
}

/// Execute 1 (or 2 to filter single-iter jitter) side-effect-free, 2 ms-bounded dry-run worker
/// iteration(s) at `done + (remaining * 3) / 4` to detect growing-cost loops regardless of syntax
/// (`for` up/down/shifted, `while`, helper calls, or growing matrix slices).
///
/// Guarantees:
/// - Zero mutation to parent VM, registers, traces, counters, or host RNG (RNG is snapshot ->
///   pre-draw 1 iter -> restored BEFORE any worker code executes).
/// - Strict 2 ms wall-clock cap so unreachable infinite loops never stall.
/// - Fallible allocation throughout (never panics/aborts under `ulimit -v`).
///
/// If one thread makes the early trips faster than so many workers (`translated`), the time is that
/// of the later trip on one thread, or 0 if workers would not gain from it either.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn probe_mid_iter_cost(
    vm: &MataVm,
    host: &mut dyn MataHost,
    fn_id: u32,
    bf: &BytecodeFunc,
    plan: &ParallelLoopPlan,
    entry: ValidatedLoopEntry,
    done: usize,
    remaining: usize,
    schedule: &FixedRngSchedule,
    snaps: &ParallelExecSnapshots,
    min_iter_ns: u128,
    translated: Option<(TranslatedIter, usize)>,
) -> MataResult<MidProbeOutcome> {
    let probe_local_0 = (remaining * 3) / 4;
    if probe_local_0 >= remaining {
        return Ok(MidProbeOutcome::StaySerial);
    }
    let pre_probe = if schedule.is_empty() {
        None
    } else {
        let Some(saved) = host.parallel_rng_snapshot() else {
            return Ok(MidProbeOutcome::StaySerial);
        };
        let draw_res = PreDrawnRng::pre_draw(host, 1, schedule);
        let any_drawn = match &draw_res {
            Ok(_) => true,
            Err((_, drawn)) => *drawn,
        };
        if any_drawn && !host.parallel_rng_restore(&saved) {
            return Err(MataError::runtime(3300, "parallel RNG restore failed"));
        }
        match draw_res {
            Ok(pre) => Some(pre),
            Err((ParallelRejectReason::Interrupted, _)) => return Err(MataError::Interrupted),
            Err(_) => return Ok(MidProbeOutcome::StaySerial),
        }
    };

    let num_regs = bf.num_regs as usize;
    let num_locals = bf.num_locals as usize;
    let mut w_vm = vm.spawn_parallel_worker(crate::scratch_pool::MAX_SCRATCH_BYTES / 4, num_locals);
    let mut w_sc = BcExecScratch::default();
    if !try_reserve_fallible(&mut w_sc.regs, num_regs)
        || !try_reserve_fallible(&mut w_sc.local_birth, num_locals)
    {
        return Ok(MidProbeOutcome::StaySerial);
    }
    w_sc.regs.resize_with(num_regs, || BcReg::Uninit);
    w_sc.local_birth.resize(num_locals, 0);

    let cancel_poll = host.cancel_poll();
    let earliest_err = AtomicUsize::new(usize::MAX);
    let batch_unval = AtomicUsize::new(usize::MAX);
    let mut w_host = ParallelWorkerHost::new(cancel_poll.as_deref(), &earliest_err, &batch_unval);
    let body_pc = plan.body_pc as usize;
    let latch_pc = plan.latch_pc as usize;
    let iv_local = plan.induction.iv_local as usize;
    let live_out_slice = plan.live_out_privates.as_slice();
    let (us, ns) = match &pre_probe {
        Some(pre) => pre.slice_for_iter(0),
        None => (&[][..], &[][..]),
    };

    let mut run_one = |local_i: usize| -> MataResult<Option<ProbedIter>> {
        for (l, snap) in &snaps.ro_snapshots {
            w_sc.regs[*l as usize] = match snap {
                RoSnapshot::Real(r) => BcReg::Real(*r),
                RoSnapshot::Value(v) => BcReg::Value(v.clone()),
            };
        }
        let global_i = done + local_i;
        let iv_i128 = i128::from(entry.start_i64) + (global_i as i128) * i128::from(entry.step_i64);
        w_sc.regs[iv_local] = BcReg::Real(MataReal::new(iv_i128 as f64));
        w_host.reset_for_iter(0, us, ns);
        w_host.probe_deadline = Some(Instant::now() + DRY_RUN_PROBE_TIMEOUT);

        let capture_bytes = AtomicUsize::new(0);
        let mut cap = ParallelIterCapture::new(
            &snaps.disjoint_targets,
            &snaps.reduction_metas,
            &snaps.reduction_pc_map,
            body_pc,
            &capture_bytes,
            MAX_CAPTURE_BYTES_PER_BATCH,
            &batch_unval,
            0,
        );
        let t0 = Instant::now();
        let res = w_vm.exec_bc_parallel_iter(
            &mut w_host,
            fn_id,
            bf,
            &mut w_sc,
            body_pc,
            latch_pc,
            live_out_slice,
            &mut cap,
        );
        let elapsed_ns = t0.elapsed().as_nanos();
        w_vm.reclaim_parallel_worker_slots();
        w_sc.regs.fill_with(|| BcReg::Uninit);
        w_sc.local_birth.fill(0);
        if w_host.poll_user_cancelled() {
            return Err(MataError::Interrupted);
        }
        match res {
            Ok(_) => {
                if !w_host.consumed_exact() {
                    Ok(None)
                } else {
                    Ok(Some(ProbedIter {
                        ns: elapsed_ns,
                        hit_cap: false,
                        writes: cap.disjoint_writes.len(),
                    }))
                }
            }
            Err(_) if !cap.budget_exceeded && w_host.speculative_abort.get() => {
                // Hit the 2 ms heavy-iteration probe ceiling cleanly.
                Ok(Some(ProbedIter {
                    ns: elapsed_ns.max(DRY_RUN_PROBE_TIMEOUT.as_nanos()),
                    hit_cap: true,
                    writes: cap.disjoint_writes.len(),
                }))
            }
            Err(_) => Ok(None),
        }
    };

    if let Some((best, workers)) = translated {
        // The first run of a worker takes longer.
        let (Some(first), Some(early), Some(later)) =
            (run_one(0)?, run_one(0)?, run_one(probe_local_0)?)
        else {
            return Ok(MidProbeOutcome::StaySerial);
        };
        let early = if first.ns < early.ns { first } else { early };
        let later = best.later(early, later);
        let is_worth_it = later.gains_from(workers);
        return Ok(MidProbeOutcome::Measured(if is_worth_it {
            later.ns
        } else {
            0
        }));
    }

    let Some(ProbedIter {
        ns: t1, hit_cap, ..
    }) = run_one(probe_local_0)?
    else {
        return Ok(MidProbeOutcome::StaySerial);
    };
    if hit_cap || t1 < min_iter_ns.saturating_mul(2) {
        return Ok(MidProbeOutcome::Measured(t1));
    }
    // Second confirmation sample at an adjacent index filters single-iter cache/scheduler spikes.
    let probe_local_1 = if probe_local_0 + 1 < remaining {
        probe_local_0 + 1
    } else {
        probe_local_0.saturating_sub(1)
    };
    let Some(ProbedIter { ns: t2, .. }) = run_one(probe_local_1)? else {
        return Ok(MidProbeOutcome::StaySerial);
    };
    Ok(MidProbeOutcome::Measured(t1.min(t2)))
}

/// A trip that a probe has made as a worker does.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy)]
struct ProbedIter {
    ns: u128,
    /// It takes longer than a probe may.
    hit_cap: bool,
    /// How often it wrote to an output.
    writes: usize,
}

/// The iteration of the pilot in which translated loops took the least time per pass.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy)]
struct TranslatedIter {
    ns: u128,
    passes: u128,
    /// The passes of loops that write to an output.
    collected: u128,
}

#[cfg(not(target_arch = "wasm32"))]
impl TranslatedIter {
    /// Whether so many workers are faster although they collect what the loops write. A fifth of
    /// them is lost to other work.
    fn gains_from(self, workers: usize) -> bool {
        let (ns, collected) = (self.ns as f64, self.collected as f64);
        let shared = (ns + collected * COLLECTED_PASS_NS) / (0.8 * workers as f64);
        self.collected == 0 || ns > 1.1 * (shared + collected * MERGED_PASS_NS)
    }

    /// A later trip on one thread. Workers run loops that write as bytecode, and only `early`, a trip
    /// like this one, tells how much longer that takes for each time that they write.
    fn later(self, early: ProbedIter, later: ProbedIter) -> Self {
        let more_per_write = early.ns.saturating_sub(self.ns) as f64 / early.writes.max(1) as f64;
        let ns = later.ns as f64 - 1.25 * more_per_write * later.writes as f64;
        Self {
            ns: ns.max(0.0) as u128,
            passes: later.writes as u128,
            collected: later.writes as u128,
        }
    }
}

/// Attempt deterministic multi-core auto-parallel execution of the `for` loop identified by
/// `plan_idx`.
///
/// Returns:
/// - `Ok(Some(exit_pc))`: all iterations completed in parallel with 100% `1T` bit-identity;
///   caller jumps straight to `exit_pc`.
/// - `Ok(None)`: loop was ineligible, below threshold, pool unavailable (`RLIMIT_NPROC=1`), or
///   rolled back cleanly to iteration `done` after an error/OOM/mismatch (with `0..done` committed,
///   `iv = start + done * step`, and `host` RNG state exact at iteration `done`); caller falls
///   through to `header_pc` (`pc + 1`) serially!
/// - `Err(MataError::Interrupted)`: user cancellation occurred; state is rolled back cleanly to
///   `0..done` with exact RNG state and `iv`.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_exec_parallel_for(
    vm: &mut MataVm,
    host: &mut dyn MataHost,
    fn_id: u32,
    bf: &BytecodeFunc,
    plan_idx: u16,
    sc: &mut BcExecScratch,
    next_birth: &mut u32,
) -> MataResult<Option<usize>> {
    let threads = host.processors();
    if threads <= 1 || vm.in_parallel_worker || vm.suppress_parallel_dispatch {
        return Ok(None);
    }
    let Some(plan) = bf.parallel_loops.get(plan_idx as usize) else {
        return Ok(None);
    };

    // 0. Ultra-fast `trips < 16` short-circuit (avoids full precondition scan on hot nested
    //    micro-loops like `for (j = 1; j <= 3; j++)`, `j <= k`, or `j <= cols(X)`).
    if fast_trip_count_under_min(vm, plan, &sc.regs) {
        return Ok(None);
    }

    // 1. Validate runtime preconditions (init, owned values, must-not-alias, exact affine intervals).
    let Ok(entry) = validate_loop_runtime_preconditions(vm, plan, &sc.regs) else {
        return Ok(None);
    };
    if entry.trips < 16 {
        return Ok(None);
    }
    #[cfg(test)]
    let force_dispatch = vm.parallel_force_dispatch;
    #[cfg(not(test))]
    let force_dispatch = false;

    // 2. Cached transitive callee purity & symbolic fixed-draw RNG schedule (invalidated on any
    //    function/struct/class/scope mutation via `MataVm::invalidate_call_cache`).
    let Ok(purity) = vm.cached_parallel_purity(fn_id, plan_idx, bf, plan) else {
        return Ok(None);
    };

    // 3. Evaluate concrete fixed-draw RNG schedule (pruning zero-draw subtrees).
    let schedule = if purity.sym_rng.is_empty() {
        FixedRngSchedule::default()
    } else {
        let get_scalar = |l: u16| -> Option<MataReal> {
            let (val_opt, _) = inspect_reg(vm, &sc.regs, l)?;
            val_opt?.as_scalar_real()
        };
        let get_shape = |l: u16| -> Option<(usize, usize)> {
            let (val_opt, _) = inspect_reg(vm, &sc.regs, l)?;
            val_opt?.matrix_shape()
        };
        let Ok(sched) = evaluate_rng_schedule(&purity.sym_rng, &get_scalar, &get_shape) else {
            return Ok(None);
        };
        sched
    };

    let mut max_batch_iters = if !schedule.is_empty() {
        let per_iter = schedule.total_per_iter();
        let by_mem = MAX_PREDRAW_FLOATS_PER_BATCH / per_iter;
        if by_mem < 2 {
            return Ok(None);
        }
        by_mem.min(MAX_ITERS_PER_BATCH)
    } else if !plan.reductions.is_empty() || !plan.live_out_privates.is_empty() {
        4096.min(MAX_ITERS_PER_BATCH)
    } else {
        MAX_ITERS_PER_BATCH
    };

    let total_trips = entry.trips;
    let mut done: usize = 0;
    let mut par_done: usize = 0;
    let mut traced_header_dims = false;
    let mut traced_latch_dims = false;

    let mut grew_at_probe = false;
    let mut cached_snaps: Option<ParallelExecSnapshots> = None;

    // 4. Adaptive serial pilot + syntax-agnostic 75% growing-cost dry-run probe:
    //    - On `PilotCheap` / `BatchSlow` sites, runs a near-free 1-iteration serial probe so
    //      heavier calls at the same site (e.g. `sim(64, 100000)` right after `sim(64, 5)`) wake
    //      up immediately!
    //    - Otherwise measures 1..=PILOT_MAX_ITERS real serial iterations on thread 0.
    //    - If the serial pilot rejects on a loop with `total_trips >= DRY_RUN_MIN_TRIPS` (and not
    //      already probed cheap or backed off at `<= 2x` trips), runs one isolated, side-effect-
    //      free, 2 ms-capped dry-run at 75% (`done + remaining * 3 / 4`) to catch growing-cost
    //      loops regardless of syntax (`j <= i`, `j >= 1`, helper call, shifted start, slices).
    if !force_dispatch {
        if host.is_interrupted() {
            return Err(MataError::Interrupted);
        }
        let backoff = vm.parallel_site_backoff_state(fn_id, plan_idx);
        let single_probe_only = matches!(
            backoff,
            Some(crate::vm::ParallelSiteBackoff::PilotCheap { .. })
                | Some(crate::vm::ParallelSiteBackoff::BatchSlow {
                    skip_remaining: 1..,
                    ..
                })
        );
        let pilot_max = if single_probe_only {
            1
        } else {
            (total_trips / 4).clamp(1, PILOT_MAX_ITERS)
        };
        let body_pc = plan.body_pc as usize;
        let latch_pc = plan.latch_pc as usize;
        let is_output = |local| plan.disjoint_outputs.iter().any(|to| to.local == local);
        let made = || (bf.number_loops).made_between(body_pc..latch_pc, is_output);
        let pilot_start = Instant::now();
        let mut elapsed_ns = 0;
        let mut translated: Option<TranslatedIter> = None;
        for p in 0..pilot_max.max(total_trips / 8) {
            let made_before = made();
            if p == 0 {
                replay_dim_builtin_traces(vm, host, bf, &plan.induction.header_dim_builtins);
                traced_header_dims = true;
            } else if host.is_interrupted() {
                return Err(MataError::Interrupted);
            }
            vm.exec_bc_serial_pilot(host, fn_id, bf, sc, next_birth, body_pc, latch_pc)?;
            if p == 0 {
                replay_dim_builtin_traces(vm, host, bf, &plan.induction.latch_dim_builtins);
                traced_latch_dims = true;
            }
            done += 1;
            let next_iv = i128::from(entry.start_i64) + (done as i128) * i128::from(entry.step_i64);
            write_iv_register(vm, sc, next_birth, plan.induction.iv_local, next_iv)?;
            let before_ns = std::mem::replace(&mut elapsed_ns, pilot_start.elapsed().as_nanos());
            let made = made();
            let iter = TranslatedIter {
                ns: elapsed_ns - before_ns,
                passes: made.all.wrapping_sub(made_before.all).into(),
                collected: made.writing.wrapping_sub(made_before.writing).into(),
            };
            if iter.passes > 0
                && translated.is_none_or(|best| iter.ns * best.passes < best.ns * iter.passes)
            {
                translated = Some(iter);
            }
            let is_enough = if translated.is_some() {
                elapsed_ns >= PILOT_STOP_TRANSLATED_NS
            } else {
                done >= pilot_max
                    || (done == 1 && elapsed_ns >= PILOT_STOP_FIRST_NS)
                    || (done >= 2 && elapsed_ns >= PILOT_STOP_WARM_NS)
            };
            if is_enough {
                break;
            }
        }
        let pilot_ns_per_iter =
            translated.map_or_else(|| elapsed_ns / (done as u128), |best| best.ns);
        let remaining = total_trips - done;
        let est_rem_ns = pilot_ns_per_iter.saturating_mul(remaining as u128);
        let min_iter_ns = if !plan.reductions.is_empty() {
            MIN_PARALLEL_ITER_REDUCTION_NS
        } else if !schedule.is_empty() {
            MIN_PARALLEL_ITER_RNG_NS
        } else {
            MIN_PARALLEL_ITER_DISJOINT_NS
        };
        let n_workers_est = threads.min(remaining).max(1);
        let min_total_ns = MIN_PARALLEL_TOTAL_BASE_NS.saturating_add(
            (n_workers_est as u128).saturating_mul(MIN_PARALLEL_TOTAL_PER_WORKER_NS),
        );
        if remaining < 2 {
            return Ok(None);
        }

        // One thread is faster, unless later trips take longer.
        let stays = translated.filter(|best| !best.gains_from(n_workers_est));

        let (pilot_accepted, allow_mid_probe, is_active_slow_skip) = match backoff {
            Some(crate::vm::ParallelSiteBackoff::BatchSlow {
                skip_remaining,
                last_trips,
                last_iter_ns,
                ..
            }) if skip_remaining > 0 => {
                let trips_grew = total_trips >= last_trips.saturating_mul(2);
                let iter_grew = pilot_ns_per_iter > last_iter_ns.saturating_mul(2)
                    && pilot_ns_per_iter >= min_iter_ns
                    && est_rem_ns >= min_total_ns;
                let ok = iter_grew
                    || (trips_grew
                        && pilot_ns_per_iter >= min_iter_ns
                        && est_rem_ns >= min_total_ns);
                (ok, trips_grew && total_trips >= DRY_RUN_MIN_TRIPS, true)
            }
            Some(crate::vm::ParallelSiteBackoff::PilotCheap { last_trips, .. }) => {
                let ok = pilot_ns_per_iter >= min_iter_ns && est_rem_ns >= min_total_ns;
                let trips_grew = total_trips >= last_trips.saturating_mul(2);
                (ok, trips_grew && total_trips >= DRY_RUN_MIN_TRIPS, false)
            }
            _ => {
                let ok = pilot_ns_per_iter >= min_iter_ns && est_rem_ns >= min_total_ns;
                (ok, total_trips >= DRY_RUN_MIN_TRIPS, false)
            }
        };

        if !pilot_accepted || stays.is_some() {
            let mut probe_passed = false;
            let mut probe_errored = false;
            let mut probed_trips: usize = 0;
            if allow_mid_probe && remaining >= 4 {
                if let Some(snaps) = build_parallel_exec_snapshots(vm, &sc.regs, plan) {
                    match probe_mid_iter_cost(
                        vm,
                        host,
                        fn_id,
                        bf,
                        plan,
                        entry,
                        done,
                        remaining,
                        &schedule,
                        &snaps,
                        min_iter_ns,
                        stays.map(|best| (best, n_workers_est)),
                    )? {
                        MidProbeOutcome::Measured(probe_ns) => {
                            probed_trips = total_trips;
                            let avg_est_ns = probe_ns / 2;
                            let rem_est_ns = avg_est_ns.saturating_mul(remaining as u128);
                            if probe_ns >= min_iter_ns.saturating_mul(2)
                                && rem_est_ns >= min_total_ns
                            {
                                probe_passed = true;
                                grew_at_probe = true;
                                cached_snaps = Some(snaps);
                            }
                        }
                        MidProbeOutcome::StaySerial => {
                            probe_errored = true;
                        }
                    }
                } else {
                    probe_errored = true;
                }
            }
            if !probe_passed {
                if is_active_slow_skip {
                    vm.parallel_site_consume_slow_skip(fn_id, plan_idx);
                } else if !probe_errored || stays.is_some() {
                    vm.parallel_site_mark_pilot_cheap(fn_id, plan_idx, probed_trips);
                }
                return Ok(None);
            }
        }
    }

    // 5. Reuse or fallibly build disjoint targets, post-pilot reduction metadata, and read-only
    //    inputs (pre-caching `has_missing()` on `RealMatrix`s).
    let snaps = match cached_snaps {
        Some(s) => s,
        None => {
            let Some(s) = build_parallel_exec_snapshots(vm, &sc.regs, plan) else {
                return Ok(None);
            };
            s
        }
    };
    let ParallelExecSnapshots {
        disjoint_targets,
        mut reduction_metas,
        ro_snapshots,
        reduction_pc_map,
        est_capture_per_iter,
    } = snaps;

    // Proactively cap initial `max_batch_iters` against the 16 MiB capture budget using known
    // output row/col sizes and post-pilot reduction matrix sizes (targets 75% = 12 MiB so wide
    // dense/triangular fills never waste work or fall back to serial at 8T/16T!).
    if est_capture_per_iter > 0 {
        let target_bytes = (MAX_CAPTURE_BYTES_PER_BATCH * 3) / 4;
        let by_cap = (target_bytes / est_capture_per_iter).max(2);
        max_batch_iters = max_batch_iters.min(by_cap);
    }
    let rng_or_hard_max_batch = if !schedule.is_empty() {
        (MAX_PREDRAW_FLOATS_PER_BATCH / schedule.total_per_iter()).min(MAX_ITERS_PER_BATCH)
    } else if !plan.reductions.is_empty() || !plan.live_out_privates.is_empty() {
        4096.min(MAX_ITERS_PER_BATCH)
    } else {
        MAX_ITERS_PER_BATCH
    };

    let cancel_poll = host.cancel_poll();
    let mut batches_run: usize = 0;
    let mut checked_batch_timing = false;
    let mut retried_after_unval = false;

    // 6. Execute remaining iterations in bounded, memory-capped deterministic batches.
    while done < total_trips {
        if host.is_interrupted() {
            if par_done > 0 {
                vm.record_parallel_loop(par_done);
            }
            return Err(MataError::Interrupted);
        }
        let remaining = total_trips - done;
        if remaining < 2 {
            break;
        }
        if batches_run > 0 && !plan.reductions.is_empty() {
            let Some(metas) = snapshot_reduction_metas(vm, &sc.regs, plan) else {
                break;
            };
            reduction_metas = metas;
        }
        let batch_len = remaining.min(max_batch_iters);
        let n_workers = threads.min(batch_len).max(1);
        let per_worker_scratch = crate::scratch_pool::MAX_SCRATCH_BYTES / n_workers;
        let batch_start = Instant::now();

        // Pre-draw exact `mt64` variates sequentially on thread 0 if this loop uses RNG.
        let mut saved_rng_state: Option<String> = None;
        let pre_drawn: Option<PreDrawnRng> = if schedule.is_empty() {
            None
        } else {
            let Some(saved) = host.parallel_rng_snapshot() else {
                break;
            };
            match PreDrawnRng::pre_draw(host, batch_len, &schedule) {
                Ok(pre) => {
                    saved_rng_state = Some(saved);
                    Some(pre)
                }
                Err((ParallelRejectReason::Interrupted, any_drawn)) => {
                    if any_drawn && !host.parallel_rng_restore(&saved) {
                        return Err(MataError::runtime(3300, "parallel RNG restore failed"));
                    }
                    if par_done > 0 {
                        vm.record_parallel_loop(par_done);
                    }
                    return Err(MataError::Interrupted);
                }
                Err((_, any_drawn)) => {
                    if any_drawn && !host.parallel_rng_restore(&saved) {
                        return Err(MataError::runtime(3300, "parallel RNG restore failed"));
                    }
                    break;
                }
            }
        };

        // Ensure `parent + W * per_worker_scratch <= 32 MiB` before launching workers.
        vm.scratch_pool.clear();

        let next_iter = AtomicUsize::new(0);
        let earliest_err = AtomicUsize::new(batch_len);
        let batch_unvalidated_red = AtomicUsize::new(batch_len);
        let capture_bytes = AtomicUsize::new(0);
        let tile = (batch_len / (n_workers * 8)).clamp(1, 64);
        let mut worker_slots: Vec<Mutex<WorkerBatchResult>> = Vec::new();
        if !try_reserve_fallible(&mut worker_slots, n_workers) {
            reconcile_rng_after_commit(host, saved_rng_state, 0, &schedule)?;
            break;
        }
        worker_slots.resize_with(n_workers, || Mutex::new(WorkerBatchResult::default()));

        let vm_ref: &MataVm = vm;
        let ro_ref = ro_snapshots.as_slice();
        let disjoint_ref = disjoint_targets.as_slice();
        let red_meta_ref = reduction_metas.as_slice();
        let red_map_ref = reduction_pc_map.as_slice();
        let pre_ref = pre_drawn.as_ref();
        let cancel_ref = cancel_poll.as_deref();
        let body_pc = plan.body_pc as usize;
        let latch_pc = plan.latch_pc as usize;
        let iv_local = plan.induction.iv_local as usize;
        let live_out_slice = plan.live_out_privates.as_slice();
        let num_regs = bf.num_regs as usize;
        let num_locals = bf.num_locals as usize;

        // Guard pool execution against panics so pre-drawn host RNG state is ALWAYS restored
        // cleanly before unwinding propagates.
        let pool_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            host.try_run_in_pool(n_workers, &|wid| {
                let mut w_vm = vm_ref.spawn_parallel_worker(per_worker_scratch, num_locals);
                let mut w_sc = BcExecScratch::default();
                let mut local_outputs: Vec<(usize, IterOutput)> = Vec::new();
                let mut local_err: Option<(usize, WorkerErr)> = None;
                let mut worker_exec_ns: u128 = 0;
                if !try_reserve_fallible(&mut w_sc.regs, num_regs)
                    || !try_reserve_fallible(&mut w_sc.local_birth, num_locals)
                {
                    earliest_err.fetch_min(0, Ordering::AcqRel);
                    local_err = Some((0, WorkerErr::SpeculativeFallback));
                } else {
                    w_sc.regs.resize_with(num_regs, || BcReg::Uninit);
                    w_sc.local_birth.resize(num_locals, 0);
                    let mut w_host =
                        ParallelWorkerHost::new(cancel_ref, &earliest_err, &batch_unvalidated_red);
                    let worker_loop_start = Instant::now();

                    loop {
                        let err_bound = earliest_err.load(Ordering::Acquire);
                        let t_start = next_iter.fetch_add(tile, Ordering::Relaxed);
                        if t_start >= batch_len || t_start >= err_bound {
                            break;
                        }
                        let t_end = (t_start + tile).min(batch_len);
                        let mut aborted = false;

                        for local_i in t_start..t_end {
                            if local_i >= earliest_err.load(Ordering::Acquire) {
                                aborted = true;
                                break;
                            }
                            if w_host.poll_user_cancelled() {
                                earliest_err.fetch_min(local_i, Ordering::AcqRel);
                                local_err =
                                    Some((local_i, WorkerErr::Mata(MataError::Interrupted)));
                                aborted = true;
                                break;
                            }
                            // Populate read-only snapshots (O(1) `Arc::clone`) & exact `iv`.
                            for (l, snap) in ro_ref {
                                w_sc.regs[*l as usize] = match snap {
                                    RoSnapshot::Real(r) => BcReg::Real(*r),
                                    RoSnapshot::Value(v) => BcReg::Value(v.clone()),
                                };
                            }
                            let global_i = done + local_i;
                            let iv_i128 = i128::from(entry.start_i64)
                                + (global_i as i128) * i128::from(entry.step_i64);
                            w_sc.regs[iv_local] = BcReg::Real(MataReal::new(iv_i128 as f64));

                            if let Some(pre) = pre_ref {
                                let (us, ns) = pre.slice_for_iter(local_i);
                                w_host.reset_for_iter(local_i, us, ns);
                            } else {
                                w_host.reset_for_iter(local_i, &[], &[]);
                            }

                            let mut cap = ParallelIterCapture::new(
                                disjoint_ref,
                                red_meta_ref,
                                red_map_ref,
                                body_pc,
                                &capture_bytes,
                                MAX_CAPTURE_BYTES_PER_BATCH,
                                &batch_unvalidated_red,
                                local_i,
                            );
                            let _ = w_vm.take_worker_trace_events();
                            let _ = w_vm.take_exec_counters();
                            match w_vm.exec_bc_parallel_iter(
                                &mut w_host,
                                fn_id,
                                bf,
                                &mut w_sc,
                                body_pc,
                                latch_pc,
                                live_out_slice,
                                &mut cap,
                            ) {
                                Ok(live_outs) => {
                                    let traces = w_vm.take_worker_trace_events();
                                    let iter_counters = w_vm.take_exec_counters();
                                    if !w_host.consumed_exact() {
                                        earliest_err.fetch_min(local_i, Ordering::AcqRel);
                                        local_err = Some((local_i, WorkerErr::RngCountMismatch));
                                        aborted = true;
                                        break;
                                    }
                                    if w_host.poll_user_cancelled() {
                                        earliest_err.fetch_min(local_i, Ordering::AcqRel);
                                        local_err = Some((
                                            local_i,
                                            WorkerErr::Mata(MataError::Interrupted),
                                        ));
                                        aborted = true;
                                        break;
                                    }
                                    // Live-out storage & payload bytes were already charged inside
                                    // `exec_bc_parallel_iter`; charge remaining `IterOutput` &
                                    // trace wrapper overhead here.
                                    let extra_bytes = std::mem::size_of::<(usize, IterOutput)>()
                                        .saturating_add(traces.len().saturating_mul(
                                            std::mem::size_of::<WorkerTraceEvent>() + 96,
                                        ));
                                    let prev_bytes =
                                        capture_bytes.fetch_add(extra_bytes, Ordering::Relaxed);
                                    if prev_bytes.saturating_add(extra_bytes)
                                        > MAX_CAPTURE_BYTES_PER_BATCH
                                        || !try_reserve_fallible(&mut local_outputs, 1)
                                    {
                                        earliest_err.fetch_min(local_i, Ordering::AcqRel);
                                        local_err =
                                            Some((local_i, WorkerErr::CaptureBudgetExceeded));
                                        aborted = true;
                                        break;
                                    }
                                    local_outputs.push((
                                        local_i,
                                        IterOutput {
                                            disjoint_writes: cap.disjoint_writes,
                                            reduction_deltas: cap.reduction_deltas,
                                            live_out_privates: live_outs,
                                            traces,
                                            counters: iter_counters,
                                            sorted_rows: w_host.sorted_rows,
                                        },
                                    ));
                                }
                                Err(e) => {
                                    let _ = w_vm.take_worker_trace_events();
                                    let _ = w_vm.take_exec_counters();
                                    let w_err = if cap.budget_exceeded {
                                        WorkerErr::CaptureBudgetExceeded
                                    } else if matches!(e, MataError::Interrupted)
                                        && w_host.speculative_abort.get()
                                        && !w_host.user_cancelled.get()
                                    {
                                        WorkerErr::SpeculativeFallback
                                    } else {
                                        WorkerErr::Mata(e)
                                    };
                                    earliest_err.fetch_min(local_i, Ordering::AcqRel);
                                    local_err = Some((local_i, w_err));
                                    aborted = true;
                                    break;
                                }
                            }
                        }
                        if aborted {
                            break;
                        }
                    }
                    worker_exec_ns = worker_loop_start.elapsed().as_nanos();
                }

                w_vm.scratch_pool.clear();
                if let Some(slot) = worker_slots.get(wid) {
                    let mut guard = slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.outputs = local_outputs;
                    guard.earliest_err = local_err;
                    guard.exec_ns = worker_exec_ns;
                }
            })
        }));

        let ran = match pool_outcome {
            Ok(ran) => ran,
            Err(payload) => {
                if let Some(saved) = saved_rng_state {
                    let _ = host.parallel_rng_restore(&saved);
                }
                std::panic::resume_unwind(payload);
            }
        };

        if !ran {
            reconcile_rng_after_commit(host, saved_rng_state, 0, &schedule)?;
            break;
        }
        batches_run += 1;

        // 7. Deterministic thread-0 ordered merge over `0..commit_limit`.
        let err_idx = earliest_err.load(Ordering::Acquire).min(batch_len);
        let mut earliest_err_kind: Option<WorkerErr> = None;
        let mut ordered: Vec<Option<IterOutput>> = Vec::new();
        if !try_reserve_fallible(&mut ordered, err_idx) {
            drop(worker_slots);
            reconcile_rng_after_commit(host, saved_rng_state, 0, &schedule)?;
            break;
        }
        ordered.resize_with(err_idx, || None);

        let mut total_worker_ns: u128 = 0;
        let mut total_completed_in_batch: usize = 0;
        for slot in worker_slots {
            let mut res = slot
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            total_worker_ns = total_worker_ns.saturating_add(res.exec_ns);
            total_completed_in_batch = total_completed_in_batch.saturating_add(res.outputs.len());
            if let Some((ei, err)) = res.earliest_err.take()
                && ei == err_idx
            {
                earliest_err_kind = Some(err);
            }
            for (idx, out) in res.outputs {
                if idx < err_idx {
                    ordered[idx] = Some(out);
                }
            }
        }

        let commit_limit = ordered.iter().take_while(|o| o.is_some()).count();
        let mut committed = 0usize;
        let mut merge_cancelled = false;
        let mut last_live_outs: Vec<(u16, MataValue)> = Vec::new();

        // Pre-ensure unique CoW ownership of every written `DisjointOutput` BEFORE mutating any
        // element of the batch so OOM on CoW clone leaves `0` iterations partially mutated!
        let mut cow_ok = true;
        if commit_limit > 0 && !plan.disjoint_outputs.is_empty() {
            for d in &plan.disjoint_outputs {
                let any_write = ordered[..commit_limit].iter().any(|o| {
                    o.as_ref()
                        .is_some_and(|io| io.disjoint_writes.iter().any(|w| w.local == d.local))
                });
                if any_write && ensure_disjoint_unique(vm, &mut sc.regs, d.local).is_err() {
                    cow_ok = false;
                    break;
                }
            }
        }

        if cow_ok {
            for item in ordered.iter_mut().take(commit_limit) {
                if host.is_interrupted() {
                    merge_cancelled = true;
                    break;
                }
                let mut out = item.take().expect("contiguous prefix");

                // Atomic step 0: pre-prepare & detach any live-out struct shells BEFORE mutating
                // parent registers (if `prepare_struct_copy` hits OOM or a live-out is a scalar
                // class, break with zero partial mutation so serial fallback reproduces exact rc,
                // outputs, `iv`, and RNG state!).
                let mut live_out_ok = true;
                for (l, lv) in &mut out.live_out_privates {
                    match vm.bc_prepare_live_out(&sc.regs[*l as usize], lv) {
                        Ok(true) => {}
                        Ok(false) | Err(_) => {
                            live_out_ok = false;
                            break;
                        }
                    }
                }
                if !live_out_ok {
                    break;
                }

                // Atomic step 1: compute ALL reduction updates for this iteration into temporary
                // values BEFORE mutating any parent register!
                let mut staged_reds: Vec<(u16, MataValue)> = Vec::new();
                let mut red_err = false;
                if !out.reduction_deltas.is_empty() {
                    for delta in out.reduction_deltas {
                        let existing_pos = staged_reds.iter().position(|&(l, _)| l == delta.local);
                        let cur_val = if let Some(pos) = existing_pos {
                            std::mem::replace(&mut staged_reds[pos].1, MataValue::Void)
                        } else {
                            match read_parent_reduction_val(vm, &sc.regs, delta.local) {
                                Ok(v) => v,
                                Err(_) => {
                                    red_err = true;
                                    break;
                                }
                            }
                        };
                        match apply_single_reduction_delta(vm, cur_val, delta.kind) {
                            Ok(next_val) => {
                                if let Some(pos) = existing_pos {
                                    staged_reds[pos].1 = next_val;
                                } else if try_reserve_fallible(&mut staged_reds, 1) {
                                    staged_reds.push((delta.local, next_val));
                                } else {
                                    red_err = true;
                                    break;
                                }
                            }
                            Err(_) => {
                                red_err = true;
                                break;
                            }
                        }
                    }
                }
                if red_err {
                    break;
                }

                // Atomic step 2: apply staged reductions & disjoint writes for this iteration,
                // saving prior reduction values so any write error restores cleanly before serial
                // replay of iteration `committed`.
                let mut prev_reds: Vec<(u16, MataValue)> = Vec::new();
                let mut write_failed = !try_reserve_fallible(&mut prev_reds, staged_reds.len());
                if !write_failed {
                    for &(rl, _) in &staged_reds {
                        match read_parent_reduction_val(vm, &sc.regs, rl) {
                            Ok(v) => prev_reds.push((rl, v)),
                            Err(_) => {
                                write_failed = true;
                                break;
                            }
                        }
                    }
                }
                if !write_failed {
                    for (rl, rv) in staged_reds {
                        if vm
                            .bc_write_local(
                                &mut sc.regs,
                                &mut sc.local_birth,
                                &mut sc.owned_births,
                                next_birth,
                                rl,
                                rv,
                            )
                            .is_err()
                        {
                            write_failed = true;
                            break;
                        }
                    }
                }
                if !write_failed {
                    for w in out.disjoint_writes {
                        if apply_disjoint_write_on_parent(vm, &mut sc.regs, w).is_err() {
                            write_failed = true;
                            break;
                        }
                    }
                }
                if write_failed {
                    for (rl, old_v) in prev_reds {
                        let _ = vm.bc_write_local(
                            &mut sc.regs,
                            &mut sc.local_birth,
                            &mut sc.owned_births,
                            next_birth,
                            rl,
                            old_v,
                        );
                    }
                    break;
                }
                // Trace replay in exact serial execution order: header -> body_0 -> latch!
                if !traced_header_dims {
                    traced_header_dims = true;
                    replay_dim_builtin_traces(vm, host, bf, &plan.induction.header_dim_builtins);
                }
                for ev in out.traces {
                    vm.replay_worker_trace_event(host, ev);
                }
                if !traced_latch_dims {
                    traced_latch_dims = true;
                    replay_dim_builtin_traces(vm, host, bf, &plan.induction.latch_dim_builtins);
                }
                if !out.live_out_privates.is_empty() {
                    last_live_outs = out.live_out_privates;
                }
                vm.merge_worker_counters(&out.counters);
                if out.sorted_rows > 0 {
                    host.sort_numbers(out.sorted_rows, false)?;
                }
                committed += 1;
            }
        }
        // Release batch capture buffers immediately before continuing or reconciling.
        drop(ordered);
        drop(pre_drawn);

        // Infallibly write pre-prepared live-out privates for the last committed iteration.
        if committed > 0 && !last_live_outs.is_empty() {
            for (l, v) in last_live_outs {
                vm.bc_write_prepared_live_out(&mut sc.regs, &mut sc.local_birth, next_birth, l, v);
            }
        }

        done += committed;
        par_done += committed;
        if committed > 0 {
            let next_iv = i128::from(entry.start_i64) + (done as i128) * i128::from(entry.step_i64);
            if let Err(e) = write_iv_register(vm, sc, next_birth, plan.induction.iv_local, next_iv)
            {
                let _ = reconcile_rng_after_commit(host, saved_rng_state, committed, &schedule);
                return Err(e);
            }
        }

        // Self-regulating first full-batch timing check: compare actual batch wall time against
        // summed worker CPU time (`total_worker_ns` — exact serial work of THIS batch, completely
        // immune to non-uniform or growing per-iteration cost!). Require `< 0.80x` wall/worker
        // ratio (`>= 1.25x` worker speedup) so capture-heavy cheap fills at 2T back off cleanly.
        // For growing-cost loops detected by the 75% dry-run (`grew_at_probe`), defer the decision
        // until a batch performs meaningful work (`>= 2 ms` worker CPU or `done >= total_trips / 2`
        // or final batch).
        let mut batch_slow = false;
        let ready_for_batch_check = !grew_at_probe
            || total_worker_ns >= 2_000_000
            || done >= total_trips / 2
            || done == total_trips;
        if !force_dispatch
            && !checked_batch_timing
            && ready_for_batch_check
            && committed == batch_len
            && committed >= 2
        {
            checked_batch_timing = true;
            let batch_elapsed_ns = batch_start.elapsed().as_nanos();
            batch_slow = total_worker_ns > 0
                && batch_elapsed_ns.saturating_mul(10) >= total_worker_ns.saturating_mul(8);
            if batch_slow {
                let avg_iter_ns = total_worker_ns / (committed as u128);
                vm.parallel_site_record_batch_outcome(
                    fn_id,
                    plan_idx,
                    Some((total_trips, avg_iter_ns)),
                );
            } else {
                vm.parallel_site_record_batch_outcome(fn_id, plan_idx, None);
            }
        }

        if committed == batch_len && !merge_cancelled {
            if done == total_trips && host.is_interrupted() {
                if par_done > 0 {
                    vm.record_parallel_loop(par_done);
                }
                return Err(MataError::Interrupted);
            }
            if batch_slow && done < total_trips {
                break;
            }
            // If proactive inner-loop capture estimation was overly conservative on a uniform-cost
            // loop (e.g. an inner loop filling a local vector then writing 1 row slice `D[i,.] = v`),
            // calibrate `max_batch_iters` upward from observed capture bytes so later batches run wide.
            if batches_run == 1 && !grew_at_probe && done < total_trips && committed >= 2 {
                let obs_bytes = capture_bytes.load(Ordering::Relaxed);
                if obs_bytes < MAX_CAPTURE_BYTES_PER_BATCH / 4 {
                    let per_iter_obs =
                        (obs_bytes / committed).max(std::mem::size_of::<(usize, IterOutput)>());
                    let target_bytes = (MAX_CAPTURE_BYTES_PER_BATCH * 3) / 4;
                    let grown =
                        (target_bytes / per_iter_obs).clamp(max_batch_iters, rng_or_hard_max_batch);
                    max_batch_iters = grown;
                }
            }
            continue;
        }

        // Reconcile host RNG state deterministically to `saved + committed` draws (non-interruptible).
        reconcile_rng_after_commit(host, saved_rng_state, committed, &schedule)?;
        if merge_cancelled
            || (committed == err_idx
                && matches!(
                    earliest_err_kind,
                    Some(WorkerErr::Mata(MataError::Interrupted))
                ))
        {
            if par_done > 0 {
                vm.record_parallel_loop(par_done);
            }
            return Err(MataError::Interrupted);
        }
        // If we stopped strictly because the 16 MiB capture budget filled up and at least 2
        // iterations fit across all workers (`total_completed_in_batch >= 2`), resize
        // `max_batch_iters` to 75% of observed batch capacity and continue in parallel!
        if committed == err_idx
            && matches!(earliest_err_kind, Some(WorkerErr::CaptureBudgetExceeded))
            && total_completed_in_batch >= 2
            && done < total_trips
        {
            let target_iters = ((total_completed_in_batch * 3) / 4).max(2);
            let next_cap = target_iters.min(max_batch_iters.saturating_sub(1)).max(2);
            if next_cap < max_batch_iters || committed >= 2 {
                max_batch_iters = next_cap;
                continue;
            }
        }
        // One-shot continuation when a genuinely shape-widening reduction delta committed cleanly
        // (e.g. scalar `s = 0` widened to `1 x 3` on a later iteration after a skipped pilot):
        // the next batch re-snapshots `reduction_metas` with the stabilized shape and runs wide!
        if !retried_after_unval
            && committed > 0
            && committed == err_idx
            && matches!(earliest_err_kind, Some(WorkerErr::SpeculativeFallback))
            && batch_unvalidated_red.load(Ordering::Acquire) < batch_len
            && done < total_trips
        {
            retried_after_unval = true;
            continue;
        }
        // Fall through cleanly to `header_pc` serially at iteration `done`!
        break;
    }

    if done == total_trips {
        if par_done > 0 {
            vm.record_parallel_loop(par_done);
        }
        Ok(Some(plan.exit_pc as usize))
    } else {
        if par_done > 0 {
            vm.record_parallel_loop(par_done);
        }
        Ok(None)
    }
}

// ---------------------------------------------------------------------------------------------
// M1 & M2 unit, adversarial static-analysis, precondition & parallel execution test suite
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{Matrix, RealMatrix, StringMatrix, ViewHandle};
    use crate::vm::RunOptions;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicBool;

    /// Deterministic SplitMix64-backed mock host supporting both single-thread and genuine
    /// multi-threaded `std::thread::scope` execution, cancellation, and pool-failure simulation!
    struct ParallelMockHost {
        state: u64,
        unsupported: bool,
        procs: usize,
        fail_pool: bool,
        panic_in_pool: bool,
        cancel_after_pool_join: bool,
        cancel_after_polls: Option<usize>,
        poll_hits: Arc<AtomicUsize>,
        cancelled: Arc<AtomicBool>,
        traces: Vec<(String, String)>,
    }

    impl ParallelMockHost {
        fn new(seed: u64, procs: usize) -> Self {
            Self {
                state: seed,
                unsupported: false,
                procs,
                fail_pool: false,
                panic_in_pool: false,
                cancel_after_pool_join: false,
                cancel_after_polls: None,
                poll_hits: Arc::new(AtomicUsize::new(0)),
                cancelled: Arc::new(AtomicBool::new(false)),
                traces: Vec::new(),
            }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    impl MataHost for ParallelMockHost {
        fn dataset_revision(&self) -> u64 {
            0
        }
        fn structural_revision(&self) -> u64 {
            0
        }
        fn st_nobs(&self) -> usize {
            0
        }
        fn st_nvar(&self) -> usize {
            0
        }
        fn st_data(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<RealMatrix> {
            Err(MataError::NotImplemented("st_data".into()))
        }
        fn st_sdata(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<StringMatrix> {
            Err(MataError::NotImplemented("st_sdata".into()))
        }
        fn st_store(
            &mut self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
            _: &RealMatrix,
        ) -> MataResult<()> {
            Err(MataError::NotImplemented("st_store".into()))
        }
        fn st_sstore(
            &mut self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
            _: &StringMatrix,
        ) -> MataResult<()> {
            Err(MataError::NotImplemented("st_sstore".into()))
        }
        fn st_view(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<ViewHandle> {
            Err(MataError::NotImplemented("st_view".into()))
        }
        fn st_sview(
            &self,
            _: &ObsSpec,
            _: &VarSpec,
            _: Option<&SelectVar>,
        ) -> MataResult<ViewHandle> {
            Err(MataError::NotImplemented("st_sview".into()))
        }
        fn view_read(
            &self,
            _: &ViewHandle,
            _: Option<&[usize]>,
            _: Option<&[usize]>,
        ) -> MataResult<MataValue> {
            Err(MataError::NotImplemented("view_read".into()))
        }
        fn view_write(
            &mut self,
            _: &ViewHandle,
            _: Option<&[usize]>,
            _: Option<&[usize]>,
            _: &MataValue,
        ) -> MataResult<()> {
            Err(MataError::NotImplemented("view_write".into()))
        }
        fn st_addvar(&mut self, _: &[AddVarType], _: &[String], _: bool) -> MataResult<Vec<usize>> {
            Err(MataError::NotImplemented("st_addvar".into()))
        }
        fn st_addobs(&mut self, _: usize, _: bool) -> MataResult<()> {
            Err(MataError::NotImplemented("st_addobs".into()))
        }
        fn st_varindex(&self, _: &str, _: bool) -> MataResult<Option<usize>> {
            Ok(None)
        }
        fn st_varname(&self, _: usize) -> MataResult<String> {
            Err(MataError::NotImplemented("st_varname".into()))
        }
        fn st_isnumvar(&self, _: &VarRef) -> MataResult<bool> {
            Ok(false)
        }
        fn st_isstrvar(&self, _: &VarRef) -> MataResult<bool> {
            Ok(false)
        }
        fn st_matrix(&self, _: &str) -> MataResult<Option<RealMatrix>> {
            Ok(None)
        }
        fn st_matrix_set(&mut self, _: &str, _: Option<&RealMatrix>) -> MataResult<()> {
            Err(MataError::NotImplemented("st_matrix_set".into()))
        }
        fn st_replacematrix(&mut self, _: &str, _: &RealMatrix) -> MataResult<()> {
            Err(MataError::NotImplemented("st_replacematrix".into()))
        }
        fn st_matrixrowstripe(&self, _: &str) -> MataResult<Option<MatrixStripe>> {
            Ok(None)
        }
        fn st_matrixcolstripe(&self, _: &str) -> MataResult<Option<MatrixStripe>> {
            Ok(None)
        }
        fn st_matrixrowstripe_set(
            &mut self,
            _: &str,
            _: Option<&[(String, String)]>,
        ) -> MataResult<()> {
            Err(MataError::NotImplemented("st_matrixrowstripe_set".into()))
        }
        fn st_matrixcolstripe_set(
            &mut self,
            _: &str,
            _: Option<&[(String, String)]>,
        ) -> MataResult<()> {
            Err(MataError::NotImplemented("st_matrixcolstripe_set".into()))
        }
        fn st_numscalar(&self, _: &str) -> MataResult<Option<MataReal>> {
            Ok(None)
        }
        fn st_numscalar_set(&mut self, _: &str, _: Option<MataReal>) -> MataResult<()> {
            Err(MataError::NotImplemented("st_numscalar_set".into()))
        }
        fn st_strscalar(&self, _: &str) -> MataResult<Option<Vec<u8>>> {
            Ok(None)
        }
        fn st_strscalar_set(&mut self, _: &str, _: Option<&[u8]>) -> MataResult<()> {
            Err(MataError::NotImplemented("st_strscalar_set".into()))
        }
        fn st_local(&self, _: &str) -> MataResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn st_local_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
            Ok(())
        }
        fn st_global(&self, _: &str) -> MataResult<Vec<u8>> {
            Ok(Vec::new())
        }
        fn st_global_set(&mut self, _: &str, _: &[u8]) -> MataResult<()> {
            Ok(())
        }
        fn exec_stata(&mut self, _: &str, _: ExecStataOptions) -> MataResult<i32> {
            Ok(0)
        }
        fn write_output(&mut self, _: &str) {}
        fn record_mata_fn_trace(&mut self, name: &str, sha: &str) {
            self.traces.push((name.to_string(), sha.to_string()));
        }
        fn is_interrupted(&self) -> bool {
            self.cancelled.load(Ordering::Relaxed)
        }
        fn resolve_path(&self, path: &str) -> MataResult<PathBuf> {
            Ok(PathBuf::from(path))
        }
        fn fs_is_file(&self, _: &Path) -> bool {
            false
        }
        fn rng_uniform(&mut self) -> f64 {
            if self.unsupported {
                return f64::NAN;
            }
            ((self.next_u64() >> 12) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
        }
        fn rng_normal(&mut self) -> f64 {
            if self.unsupported {
                return f64::NAN;
            }
            let u1 = self.rng_uniform();
            let u2 = self.rng_uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
        fn rng_set_seed(&mut self, seed: u64) -> MataResult<()> {
            self.state = seed;
            Ok(())
        }
        fn rng_state(&self) -> MataResult<String> {
            Ok(format!("{:016x}", self.state))
        }
        fn rng_set_state(&mut self, state: &str) -> MataResult<()> {
            self.state = u64::from_str_radix(state, 16)
                .map_err(|_| MataError::runtime(3300, "bad mock state"))?;
            Ok(())
        }
        fn parallel_rng_snapshot(&self) -> Option<String> {
            (!self.unsupported).then(|| format!("{:016x}", self.state))
        }
        fn parallel_rng_restore(&mut self, state: &str) -> bool {
            if let Ok(v) = u64::from_str_radix(state, 16) {
                self.state = v;
                true
            } else {
                false
            }
        }
        fn processors(&self) -> usize {
            self.procs
        }
        fn cancel_poll(&self) -> Option<Arc<dyn Fn() -> bool + Send + Sync>> {
            let flag = Arc::clone(&self.cancelled);
            let hits = Arc::clone(&self.poll_hits);
            let limit = self.cancel_after_polls;
            Some(Arc::new(move || {
                if flag.load(Ordering::Relaxed) {
                    return true;
                }
                if let Some(n) = limit
                    && hits.fetch_add(1, Ordering::Relaxed) + 1 >= n
                {
                    flag.store(true, Ordering::Relaxed);
                    return true;
                }
                false
            }))
        }
        fn try_run_in_pool(&self, n_workers: usize, worker: &(dyn Fn(usize) + Sync)) -> bool {
            if self.fail_pool || self.procs <= 1 {
                return false;
            }
            if self.panic_in_pool {
                panic!("injected parallel worker panic");
            }
            let threads = self.procs.min(n_workers);
            if threads <= 1 {
                return false;
            }
            std::thread::scope(|s| {
                for wid in 1..threads {
                    s.spawn(move || worker(wid));
                }
                worker(0);
            });
            if self.cancel_after_pool_join {
                self.cancelled.store(true, Ordering::Relaxed);
            }
            true
        }
    }

    fn define_vm(src: &str) -> MataVm {
        let mut vm = MataVm::new();
        let mut host = ParallelMockHost::new(1, 1);
        vm.run(&mut host, src, &RunOptions::abort())
            .unwrap_or_else(|e| panic!("failed to define Mata source:\n{src}\nerr: {e}"));
        vm
    }

    fn compile_and_diagnose(
        src: &str,
        fn_name: &str,
    ) -> (
        MataVm,
        Arc<BytecodeFunc>,
        Vec<Result<ParallelLoopPlan, ParallelRejectReason>>,
    ) {
        let vm = define_vm(src);
        let ufn = vm
            .lookup_function_in_scope(fn_name, None)
            .unwrap_or_else(|| panic!("missing function {fn_name}"));
        let bf = ufn
            .bytecode
            .clone()
            .unwrap_or_else(|| panic!("{fn_name} did not compile to bytecode"));
        let exit_live = crate::bytecode::compute_loop_exit_live_locals(&bf).unwrap();
        let diags = bf
            .loops
            .iter()
            .filter(|l| l.kind == BcLoopKind::For)
            .map(|lm| diagnose_for_loop(&bf, lm, exit_live.get(&lm.exit_pc).map(Vec::as_slice)))
            .collect();
        (vm, bf, diags)
    }

    fn assert_values_bit_identical(a: &MataValue, b: &MataValue, ctx: &str) {
        match (a, b) {
            (MataValue::RealMatrix(ma), MataValue::RealMatrix(mb)) => {
                assert_eq!(ma.shape(), mb.shape(), "{ctx}: shape mismatch");
                for (idx, (xa, xb)) in ma.as_slice().iter().zip(mb.as_slice()).enumerate() {
                    assert_eq!(
                        xa.to_stata_double().to_bits(),
                        xb.to_stata_double().to_bits(),
                        "{ctx}: RealMatrix bit mismatch at cell {idx}: {xa:?} vs {xb:?}"
                    );
                }
            }
            (MataValue::ComplexMatrix(ma), MataValue::ComplexMatrix(mb)) => {
                assert_eq!(ma.shape(), mb.shape(), "{ctx}: complex shape mismatch");
                for (idx, (xa, xb)) in ma.as_slice().iter().zip(mb.as_slice()).enumerate() {
                    assert_eq!(
                        (
                            xa.re.to_stata_double().to_bits(),
                            xa.im.to_stata_double().to_bits()
                        ),
                        (
                            xb.re.to_stata_double().to_bits(),
                            xb.im.to_stata_double().to_bits()
                        ),
                        "{ctx}: ComplexMatrix bit mismatch at cell {idx}"
                    );
                }
            }
            (MataValue::StringMatrix(ma), MataValue::StringMatrix(mb)) => {
                assert_eq!(ma.shape(), mb.shape(), "{ctx}: string shape mismatch");
                assert_eq!(ma.as_slice(), mb.as_slice(), "{ctx}: string mismatch");
            }
            _ => assert_eq!(a, b, "{ctx}: value mismatch"),
        }
    }

    fn run_parity_1t_vs_nt(
        src: &str,
        globals: &[&str],
        seed: u64,
        threads: usize,
        expect_parallel: bool,
    ) {
        let mut vm1 = MataVm::new();
        vm1.set_collect_counters(true);
        let mut h1 = ParallelMockHost::new(seed, 1);
        vm1.run(&mut h1, src, &RunOptions::abort())
            .unwrap_or_else(|e| panic!("1T failed: {e}"));

        let mut vmn = MataVm::new();
        vmn.set_collect_counters(true);
        vmn.set_parallel_force_dispatch(expect_parallel);
        let mut hn = ParallelMockHost::new(seed, threads);
        vmn.run(&mut hn, src, &RunOptions::abort())
            .unwrap_or_else(|e| panic!("{threads}T failed: {e}"));

        assert_eq!(
            vm1.exec_counters().parallel_loops,
            0,
            "1T must not dispatch"
        );
        if expect_parallel {
            assert!(
                vmn.exec_counters().parallel_loops > 0,
                "expected {threads}T to dispatch at least one parallel loop"
            );
        }
        assert_eq!(
            h1.rng_state().unwrap(),
            hn.rng_state().unwrap(),
            "post-run RNG state mismatch between 1T and {threads}T"
        );
        for &g in globals {
            let v1 = vm1
                .global(g)
                .unwrap_or_else(|| panic!("missing 1T global {g}"));
            let vn = vmn
                .global(g)
                .unwrap_or_else(|| panic!("missing {threads}T global {g}"));
            assert_values_bit_identical(v1, vn, g);
        }
    }

    #[test]
    fn accepts_disjoint_row_col_single_affine_fused_header_and_ternary_rhs_writes() {
        let src = r#"
real matrix f_row(real matrix X) {
    real matrix res
    real scalar i
    res = J(rows(X), cols(X), .)
    for (i = 1; i <= rows(X); i++) {
        res[i, .] = X[i, .] :* 2
    }
    return(res)
}
real matrix f_col(real matrix X) {
    real matrix res
    real scalar j
    res = J(rows(X), cols(X), .)
    for (j = 1; j <= cols(X); j++) {
        res[., j] = X[., j] :+ 1
    }
    return(res)
}
real colvector f_single_affine(real matrix X, real scalar off) {
    real colvector res
    real scalar i
    res = J(rows(X) + off, 1, .)
    for (i = 1; i <= rows(X); i++) {
        res[i + off] = sum(X[i, .])
    }
    return(res)
}
real colvector f_left_fused_header(real scalar n) {
    real colvector res
    real scalar i
    res = J(n, 1, .)
    for (i = 1; i <= (n + 1) - 1; i++) {
        res[i] = i
    }
    return(res)
}
real colvector f_ternary_call_rhs(real matrix X, real matrix Y) {
    real colvector res
    real scalar i
    res = J(rows(X), 1, .)
    for (i = 1; i <= rows(X); i++) {
        res[i] = sum(i > 2 ? X[i, .] : Y[i, .])
    }
    return(res)
}
real colvector f_ternary_abs_rhs(real scalar n) {
    real colvector out
    real scalar i
    out = J(n, 1, .)
    for (i = 1; i <= n; i++) {
        out[i] = abs(i == 1 ? -1 : 2)
    }
    return(out)
}
"#;
        for (name, expected_axis) in [
            ("f_row", DisjointAxis::Row),
            ("f_col", DisjointAxis::Col),
            ("f_single_affine", DisjointAxis::Single),
            ("f_left_fused_header", DisjointAxis::Single),
            ("f_ternary_call_rhs", DisjointAxis::Single),
            ("f_ternary_abs_rhs", DisjointAxis::Single),
        ] {
            let (vm, bf, diags) = compile_and_diagnose(src, name);
            assert_eq!(diags.len(), 1, "{name}");
            let plan = diags[0]
                .as_ref()
                .unwrap_or_else(|e| panic!("{name} rejected unexpectedly: {e:?}"));
            assert_eq!(plan.disjoint_outputs.len(), 1, "{name}");
            assert_eq!(plan.disjoint_outputs[0].axis, expected_axis, "{name}");
            let purity = resolve_loop_purity(&vm, &bf, plan, None)
                .unwrap_or_else(|e| panic!("{name} purity failed: {e:?}"));
            assert!(purity.sym_rng.is_empty(), "{name}");
        }
    }

    #[test]
    fn accepts_ordered_reductions_and_fixed_draw_rng_and_prunes_zero_draw_inner() {
        let src = r#"
real scalar helper_draw(real matrix Y) {
    real colvector idx
    real matrix Z
    idx = ceil(runiform(rows(Y), 1) :* rows(Y))
    Z = rnormal(rows(Y), cols(Y), 0, 1)
    return(sum(Y[idx, .] :+ Z))
}
real colvector f_perm_interleaved(real matrix Y, real scalar B, real scalar K) {
    real colvector out
    real matrix P
    real scalar b, j, acc
    out = J(B, 1, .)
    for (b = 1; b <= B; b++) {
        P = jumble(Y)
        acc = 0
        for (j = 1; j <= K; j++) {
            acc = acc + sum(runiform(3, 1)) + sum(rnormal(2, 1, 0, 1))
        }
        out[b] = acc + sum(P) + sum(unorder(rows(Y)))
    }
    return(out)
}
real colvector f_zero_draw_trillion(real scalar B) {
    real colvector out
    real scalar b, j, x
    out = J(B, 1, 0)
    for (b = 1; b <= B; b++) {
        x = sum(runiform(1, 1))
        for (j = 1; j <= 1000000000000; j++) {
            (void) runiform(0, 1)
        }
        out[b] = x
    }
    return(out)
}
"#;
        let (vm, bf, diags) = compile_and_diagnose(src, "f_perm_interleaved");
        let outer = diags.last().unwrap().as_ref().expect("outer accepted");
        let purity = resolve_loop_purity(&vm, &bf, outer, None).expect("purity");
        let y_idx = bf.local_index("Y").unwrap();
        let k_idx = bf.local_index("K").unwrap();
        let sched = evaluate_rng_schedule(
            &purity.sym_rng,
            &|l| (l == k_idx).then_some(MataReal::new(4.0)),
            &|l| (l == y_idx).then_some((7, 2)),
        )
        .expect("sched");
        assert_eq!(sched.uniforms_per_iter, 26);
        assert_eq!(sched.normals_per_iter, 8);

        let mut h_pre = ParallelMockHost::new(20261214, 1);
        let pre = PreDrawnRng::pre_draw(&mut h_pre, 12, &sched).expect("pre_draw");
        let mut h_ser = ParallelMockHost::new(20261214, 1);
        for iter in 0..12 {
            let (us, ns) = pre.slice_for_iter(iter);
            let mut ui = 0;
            let mut ni = 0;
            for _ in 0..7 {
                assert_eq!(us[ui].to_bits(), h_ser.rng_uniform().to_bits());
                ui += 1;
            }
            for _ in 0..4 {
                for _ in 0..3 {
                    assert_eq!(us[ui].to_bits(), h_ser.rng_uniform().to_bits());
                    ui += 1;
                }
                for _ in 0..2 {
                    assert_eq!(ns[ni].to_bits(), h_ser.rng_normal().to_bits());
                    ni += 1;
                }
            }
            for _ in 0..7 {
                assert_eq!(us[ui].to_bits(), h_ser.rng_uniform().to_bits());
                ui += 1;
            }
            assert_eq!((ui, ni), (26, 8));
        }
        assert_eq!(h_pre.rng_state().unwrap(), h_ser.rng_state().unwrap());

        // Zero-draw 1e12 inner loop prunes cleanly and pre-draws in microseconds!
        let (vmz, bfz, dz) = compile_and_diagnose(src, "f_zero_draw_trillion");
        let planz = dz.last().unwrap().as_ref().expect("zero-draw plan");
        let purityz = resolve_loop_purity(&vmz, &bfz, planz, None).expect("zero-draw purity");
        let schedz = evaluate_rng_schedule(&purityz.sym_rng, &|_| None, &|_| None).unwrap();
        assert_eq!(schedz.uniforms_per_iter, 1);
        assert_eq!(schedz.nodes.len(), 1); // 1e12 zero-draw inner loop pruned!
        let mut hz = ParallelMockHost::new(7, 1);
        let prez = PreDrawnRng::pre_draw(&mut hz, 4, &schedz).expect("fast pre_draw");
        assert_eq!(prez.uniforms.len(), 4);
    }

    #[test]
    fn rejects_adversarial_m1_r1_and_r2_soundness_and_budget_counterexamples() {
        // 1. Constant-propagated aliased RNG helper params — direct, wrapper, inner IV!
        for (name, body) in [
            (
                "f_const_alias_direct",
                r#"
real scalar draw_const_alias(real scalar a, real scalar b) {
    a = 2
    b = 1
    return(sum(runiform(a, 1)))
}
real colvector f_const_alias_direct(real scalar n) {
    real colvector out
    real scalar i, k
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        k = 1
        out[i] = draw_const_alias(k, k)
    }
    return(out)
}
"#,
            ),
            (
                "f_const_alias_wrap",
                r#"
real scalar draw_const_alias2(real scalar a, real scalar b) {
    a = 2
    b = 1
    return(sum(runiform(a, 1)))
}
real scalar wrap_const_alias2(real scalar x, real scalar y) {
    return(draw_const_alias2(x, y))
}
real colvector f_const_alias_wrap(real scalar n) {
    real colvector out
    real scalar i, k
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        k = 1
        out[i] = wrap_const_alias2(k, k)
    }
    return(out)
}
"#,
            ),
            (
                "f_alias_inner_iv",
                r#"
real scalar inner_iv_alias(real scalar j, real scalar b) {
    real scalar s
    s = 0
    for (j = 1; j <= 4; j++) {
        b = b + 1
        s = s + sum(runiform(1, 1))
    }
    return(s)
}
real colvector f_alias_inner_iv(real scalar n) {
    real colvector out
    real scalar i, k
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        k = 1
        out[i] = inner_iv_alias(k, k)
    }
    return(out)
}
"#,
            ),
        ] {
            let (vm, bf, d) = compile_and_diagnose(body, name);
            assert!(
                matches!(
                    resolve_loop_purity(&vm, &bf, d[0].as_ref().unwrap(), None),
                    Err(ParallelRejectReason::NonInvariantRngCount(_))
                ),
                "{name} must reject aliased mutated RNG helper args"
            );
        }

        // 2. Pre-expansion RNG node budget blocks 490 * h8!
        let mut h_src = String::from("real scalar h0() {\nreturn(sum(runiform(1, 1)))\n}\n");
        for k in 1..=8 {
            h_src.push_str(&format!(
                "real scalar h{k}() {{\nreturn(h{p}() + h{p}())\n}}\n",
                p = k - 1
            ));
        }
        h_src.push_str("real colvector f_boom(real scalar n) {\nreal colvector out\nreal scalar i, s\nout = J(n, 1, 0)\nfor (i = 1; i <= n; i++) {\ns = 0\n");
        for _ in 0..40 {
            h_src.push_str("s = s + h8()\n");
        }
        h_src.push_str("out[i] = s\n}\nreturn(out)\n}\n");
        let (vm_b, bf_b, d_b) = compile_and_diagnose(&h_src, "f_boom");
        assert_eq!(
            resolve_loop_purity(&vm_b, &bf_b, d_b[0].as_ref().unwrap(), None).unwrap_err(),
            ParallelRejectReason::CalleeAnalysisBudgetExceeded
        );

        // 3. Shared CoW 40-level struct DAG + deep chain in `is_parallel_safe_value`!
        let mut vm_dag = MataVm::new();
        let mut h_dag = ParallelMockHost::new(1, 1);
        vm_dag
            .run(
                &mut h_dag,
                r#"
struct Pair {
    transmorphic a
    transmorphic b
}
struct Pair scalar mk_dag() {
    struct Pair scalar cur, next
    real scalar k
    cur = Pair()
    cur.a = 1
    cur.b = 2
    for (k = 1; k <= 40; k++) {
        next = Pair()
        next.a = cur
        next.b = cur
        cur = next
    }
    return(cur)
}
P = mk_dag()
"#,
                &RunOptions::abort(),
            )
            .unwrap();
        let p_val = vm_dag.global("P").unwrap();
        // Finishes instantaneously (O(40) unique structs via backing-ptr dedup, NOT 2^40)!
        assert!(is_parallel_safe_value(p_val));

        // 4. Dead private reused after loop (`local_birth` destructor order):
        let (vm_d, bf_d, d_d) = compile_and_diagnose(
            r#"
real colvector f_dead_birth(real scalar n) {
    real colvector out
    real scalar i
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        if (i == 1) a = 1
        out[i] = i
    }
    a = 99
    return(out)
}
"#,
            "f_dead_birth",
        );
        let plan_d = d_d[0].as_ref().expect("plan ok");
        let a_idx = bf_d.local_index("a").unwrap();
        assert!(plan_d.reused_private_locals.contains(&a_idx));
        let mut regs_d: Vec<BcReg> = (0..bf_d.num_regs).map(|_| BcReg::Uninit).collect();
        regs_d[bf_d.local_index("n").unwrap() as usize] = BcReg::Real(MataReal::new(4.0));
        regs_d[bf_d.local_index("i").unwrap() as usize] = BcReg::Real(MataReal::new(1.0));
        regs_d[bf_d.local_index("out").unwrap() as usize] = BcReg::Value(MataValue::RealMatrix(
            RealMatrix::from_vec(4, 1, vec![MataReal::new(0.0); 4]).unwrap(),
        ));
        // Untyped `a` is `Uninit` at loop entry -> rejected to preserve `local_birth`!
        assert_eq!(
            validate_loop_runtime_preconditions(&vm_d, plan_d, &regs_d),
            Err(ParallelRejectReason::UninitializedInput(a_idx))
        );
        // Once `a` is already initialized before the loop, `local_birth` is already fixed -> accepted!
        regs_d[a_idx as usize] = BcReg::Real(MataReal::MISSING);
        assert!(validate_loop_runtime_preconditions(&vm_d, plan_d, &regs_d).is_ok());

        // 5. Large sequential-loop compile stress test: 250 sequential loops
        //    compile fast under `MAX_FUNC_ANALYSIS_OPS` without quadratic blowup!
        let mut seq_src = String::from(
            "real colvector f_many_loops(real scalar n) {\nreal colvector out\nreal scalar i\nout = J(n, 1, 0)\n",
        );
        for _ in 0..250 {
            seq_src.push_str("for (i = 1; i <= n; i++) {\n    out[i] = i\n}\n");
        }
        seq_src.push_str("return(out)\n}\n");
        let vm_seq = define_vm(&seq_src);
        let ufn_seq = vm_seq
            .lookup_function_in_scope("f_many_loops", None)
            .unwrap();
        assert!(!ufn_seq.bytecode.as_ref().unwrap().parallel_loops.is_empty());
    }

    #[test]
    fn m2_parallel_1t_vs_4t_bit_identical_disjoint_reductions_liveout_and_fixed_rng() {
        // 1. Disjoint row/col/single/affine outputs + ordered reductions (`+`, `\`, conditional
        //    `cnt++`, fused ternary) + live-out must-def private + helpers!
        let src = r#"
real scalar work_helper(real matrix row, real scalar k) {
    return(sum(row :* k) + mean(row') - min(row))
}
void run_all(
    real matrix OUT_ROW,
    real matrix OUT_COL,
    real colvector OUT_SINGLE,
    real colvector OUT_AFF,
    real scalar SUM_S,
    real scalar FUSED_S,
    real scalar COND_CNT,
    real matrix OUT_VJOIN,
    real scalar LAST_V,
    real scalar FINAL_I
) {
    real matrix X
    real scalar n, i, tmp
    n = 120
    X = J(n, 4, 0)
    for (i = 1; i <= n; i++) {
        X[i, 1] = sin(i * 0.13)
        X[i, 2] = cos(i * 0.27)
        X[i, 3] = (mod(i, 7) == 0 ? .a : i * 0.5)
        X[i, 4] = (mod(i, 11) == 0 ? -0.0 : -i * 0.25)
    }
    OUT_ROW = J(n, 4, .)
    for (i = 1; i <= n; i++) {
        OUT_ROW[i, .] = X[i, .] :* (1.5 + sin(i))
    }
    OUT_COL = J(4, n, .)
    for (i = 1; i <= n; i++) {
        OUT_COL[., i] = (X[i, .]') :+ cos(i)
    }
    OUT_SINGLE = J(n, 1, .)
    OUT_AFF = J(n + 5, 1, 0)
    SUM_S = 0
    FUSED_S = 0
    COND_CNT = 0
    LAST_V = 0
    OUT_VJOIN = J(0, 2, .)
    for (i = 1; i <= n; i++) {
        tmp = work_helper(X[i, 1..2], i)
        OUT_SINGLE[i] = tmp
        OUT_AFF[i + 5] = tmp * 0.5
        SUM_S = SUM_S + tmp
        FUSED_S = FUSED_S + (X[i, 1] * X[i, 2])
        if (mod(i, 3) == 0) COND_CNT++
        OUT_VJOIN = OUT_VJOIN \ (i, tmp)
        LAST_V = tmp
    }
    FINAL_I = i
}
OUT_ROW = . ; OUT_COL = . ; OUT_SINGLE = . ; OUT_AFF = .
SUM_S = . ; FUSED_S = . ; COND_CNT = . ; OUT_VJOIN = . ; LAST_V = . ; FINAL_I = .
run_all(OUT_ROW, OUT_COL, OUT_SINGLE, OUT_AFF, SUM_S, FUSED_S, COND_CNT, OUT_VJOIN, LAST_V, FINAL_I)
"#;
        run_parity_1t_vs_nt(
            src,
            &[
                "OUT_ROW",
                "OUT_COL",
                "OUT_SINGLE",
                "OUT_AFF",
                "SUM_S",
                "FUSED_S",
                "COND_CNT",
                "OUT_VJOIN",
                "LAST_V",
                "FINAL_I",
            ],
            42,
            4,
            true,
        );

        // 2. Fixed-draw `mt64` RNG loops: `runiform`, `rnormal`, `unorder`, `jumble`, `_jumble`,
        //    `rdiscrete`, helper calls, and interleaved inner fixed-trip loops!
        let rng_src = r#"
real scalar boot_draw(real matrix Y, real colvector probs) {
    real colvector idx
    real matrix Z, tmp
    idx = ceil(runiform(rows(Y), 1) :* rows(Y))
    Z = rnormal(rows(Y), cols(Y), 0, 1)
    tmp = Y
    _jumble(tmp)
    return(sum(Y[idx, .] :+ Z) + sum(tmp) + sum(rdiscrete(3, 2, probs)))
}
void run_rng(real colvector OUT_BOOT, real colvector OUT_INTER) {
    real matrix Y, P
    real colvector probs
    real scalar B, b, j, acc
    B = 80
    Y = J(12, 3, 1.25)
    probs = (0.2 \ 0.3 \ 0.5)
    OUT_BOOT = J(B, 1, .)
    for (b = 1; b <= B; b++) {
        OUT_BOOT[b] = boot_draw(Y, probs)
    }
    OUT_INTER = J(B, 1, .)
    for (b = 1; b <= B; b++) {
        P = jumble(Y)
        acc = 0
        for (j = 1; j <= 3; j++) {
            acc = acc + sum(runiform(4, 1)) + sum(rnormal(2, 1, 0, 1))
        }
        OUT_INTER[b] = acc + sum(P) + sum(unorder(rows(Y)))
    }
}
OUT_BOOT = . ; OUT_INTER = .
run_rng(OUT_BOOT, OUT_INTER)
"#;
        run_parity_1t_vs_nt(rng_src, &["OUT_BOOT", "OUT_INTER"], 20261214, 4, true);
    }

    #[test]
    fn m2_deterministic_error_ordering_partial_state_rng_replay_cancel_and_pool_fallback() {
        // 1. Multiple iterations error (`i = 17` and `i = 45`): 4T MUST report iteration 17's EXACT
        //    error, commit EXACTLY iterations 1..16 (and partial pre-error writes on 17 via serial
        //    replay), leave 18..N untouched, and leave EXACT `1T` RNG state!
        let err_src = r#"
real colvector f_err_k(real scalar n, real colvector out, real scalar acc) {
    real colvector probe
    real scalar i, u
    probe = J(10, 1, 1)
    for (i = 1; i <= n; i++) {
        u = sum(runiform(3, 1))
        acc = acc + u
        if (i == 17) u = u + probe[9999]
        if (i == 45) u = u + probe[8888]
        out[i] = u
    }
    return(out)
}
OUT = J(64, 1, 0)
ACC = 0
(void) f_err_k(64, OUT, ACC)
"#;
        let mut vm1 = MataVm::new();
        let mut h1 = ParallelMockHost::new(999, 1);
        let e1 = vm1.run(&mut h1, err_src, &RunOptions::abort()).unwrap_err();

        let mut vm4 = MataVm::new();
        vm4.set_collect_counters(true);
        vm4.set_parallel_force_dispatch(true);
        let mut h4 = ParallelMockHost::new(999, 4);
        let e4 = vm4.run(&mut h4, err_src, &RunOptions::abort()).unwrap_err();

        assert!(
            vm4.exec_counters().parallel_loops > 0,
            "f_err_k must actually execute iterations 1..16 in parallel before replaying 17"
        );
        assert_eq!(vm4.exec_counters().parallel_loop_iters, 16);
        assert_eq!(e1.stata_rc(), e4.stata_rc());
        assert_eq!(format!("{e1}"), format!("{e4}"));
        assert_values_bit_identical(
            vm1.global("OUT").unwrap(),
            vm4.global("OUT").unwrap(),
            "OUT",
        );
        assert_values_bit_identical(
            vm1.global("ACC").unwrap(),
            vm4.global("ACC").unwrap(),
            "ACC",
        );
        assert_eq!(h1.rng_state().unwrap(), h4.rng_state().unwrap());

        // 1b. Reduction merge-time conformability error on `i = 23` rolls back cleanly to serial
        //     replay at `i = 23` with zero partial corruption!
        let red_err_src = r#"
real matrix f_red_err(real scalar n, real colvector out, real matrix acc) {
    real scalar i, u
    for (i = 1; i <= n; i++) {
        u = sum(runiform(2, 1))
        out[i] = u
        acc = acc \ (i == 23 ? (1, 2, 3) : (i, u))
    }
    return(acc)
}
OUT_R = J(64, 1, 0)
ACC_R = J(0, 2, .)
(void) f_red_err(64, OUT_R, ACC_R)
"#;
        let mut vr1 = MataVm::new();
        let mut hr1 = ParallelMockHost::new(777, 1);
        let er1 = vr1
            .run(&mut hr1, red_err_src, &RunOptions::abort())
            .unwrap_err();

        let mut vr4 = MataVm::new();
        vr4.set_collect_counters(true);
        vr4.set_parallel_force_dispatch(true);
        let mut hr4 = ParallelMockHost::new(777, 4);
        let er4 = vr4
            .run(&mut hr4, red_err_src, &RunOptions::abort())
            .unwrap_err();

        assert_eq!(vr4.exec_counters().parallel_loop_iters, 22);
        assert_eq!(er1.stata_rc(), er4.stata_rc());
        assert_values_bit_identical(
            vr1.global("OUT_R").unwrap(),
            vr4.global("OUT_R").unwrap(),
            "OUT_R",
        );
        assert_values_bit_identical(
            vr1.global("ACC_R").unwrap(),
            vr4.global("ACC_R").unwrap(),
            "ACC_R",
        );
        assert_eq!(hr1.rng_state().unwrap(), hr4.rng_state().unwrap());

        // 2. Pool failure (`RLIMIT_NPROC=1` simulation) falls back cleanly to serial with 100%
        //    identical outputs and RNG state!
        let fb_src = r#"
real colvector f_fb(real scalar n) {
    real colvector out
    real scalar i
    out = J(n, 1, .)
    for (i = 1; i <= n; i++) {
        out[i] = sum(runiform(4, 1)) + sum(rnormal(2, 1, 0, 1))
    }
    return(out)
}
OUT = f_fb(64)
"#;
        let mut vm_s = MataVm::new();
        let mut hs = ParallelMockHost::new(12345, 1);
        vm_s.run(&mut hs, fb_src, &RunOptions::abort()).unwrap();

        let mut vm_f = MataVm::new();
        vm_f.set_collect_counters(true);
        let mut hf = ParallelMockHost::new(12345, 4);
        hf.fail_pool = true;
        vm_f.run(&mut hf, fb_src, &RunOptions::abort()).unwrap();
        assert_eq!(vm_f.exec_counters().parallel_loops, 0);
        assert_values_bit_identical(
            vm_s.global("OUT").unwrap(),
            vm_f.global("OUT").unwrap(),
            "OUT",
        );
        assert_eq!(hs.rng_state().unwrap(), hf.rng_state().unwrap());

        // 4. Parent recursion depth `MAX_CALL_DEPTH = 200` matches `1T` vs `4T` identically!
        let depth_src = r#"
real scalar dive(real scalar d) {
    if (d <= 0) return(1)
    return(dive(d - 1))
}
real colvector enter_loop(real scalar d) {
    real colvector out
    real scalar i
    if (d > 0) return(enter_loop(d - 1))
    out = J(16, 1, 0)
    for (i = 1; i <= 16; i++) {
        out[i] = dive(10)
    }
    return(out)
}
OUT = enter_loop(194)
"#;
        let mut vd1 = MataVm::new();
        let mut hd1 = ParallelMockHost::new(1, 1);
        let ed1 = vd1
            .run(&mut hd1, depth_src, &RunOptions::abort())
            .unwrap_err();
        let mut vd4 = MataVm::new();
        let mut hd4 = ParallelMockHost::new(1, 4);
        let ed4 = vd4
            .run(&mut hd4, depth_src, &RunOptions::abort())
            .unwrap_err();
        assert_eq!(ed1.stata_rc(), 3003);
        assert_eq!(ed1.stata_rc(), ed4.stata_rc());

        // 5. Bounded scratch pool: spawning a worker with `MAX_SCRATCH_BYTES / 4` never exceeds
        //    its per-worker ceiling even across large matrix intermediates!
        let mut w_vm = vm_s.spawn_parallel_worker(crate::scratch_pool::MAX_SCRATCH_BYTES / 4, 0);
        for _ in 0..8 {
            // 3 MiB matrix each: 3 * 3 MiB = 9 MiB > 8 MiB per-worker budget!
            let big = RealMatrix::from_vec(512, 768, vec![MataReal::new(1.0); 512 * 768]).unwrap();
            w_vm.recycle_real_matrix_bounded(big);
            assert!(
                w_vm.scratch_pool_retained_bytes() <= crate::scratch_pool::MAX_SCRATCH_BYTES / 4
            );
        }
    }

    #[test]
    fn m2_randomized_iteration_order_and_4t_bit_identity_oracle() {
        // Durable randomized oracle generating pure & fixed-draw RNG loops with disjoint outputs,
        // reductions, branches, and helper calls, asserting 100% `to_bits()` parity `1T` vs `4T`!
        let mut rng_state: u64 = 0xA1E1_5855_2026_1214;
        let mut next = || -> u64 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for case in 0..24 {
            let n = 64 + (next() % 48) as usize;
            let use_rng = (next() & 1) == 1;
            let use_red = (next() & 1) == 1;
            let step = if (next() & 1) == 1 { 1 } else { 2 };
            let dir_down = (next() & 1) == 1;
            let rng_expr = if use_rng {
                "sum(runiform(2, 1)) + sum(rnormal(1, 1, 0, 1))"
            } else {
                "oracle_pure_work(i)"
            };
            let loop_hdr = if dir_down {
                format!("for (i = {n}; i >= 1; i = i - {step})")
            } else {
                format!("for (i = 1; i <= {n}; i = i + {step})")
            };
            let red_stmt = if use_red {
                "ACC = ACC + (mod(i, 2) == 0 ? val : -val)"
            } else {
                "ACC = ACC + 0"
            };
            let src = format!(
                "real scalar oracle_pure_work(real scalar x) {{\n\
                     return(sin(x * 0.17) + cos(x * 0.31))\n\
                 }}\n\
                 void f_oracle_{case}(real colvector OUT, real scalar ACC) {{\n\
                 real scalar i, val\n\
                 OUT = J({n}, 1, 0)\n\
                 ACC = 0\n\
                 {loop_hdr} {{\n\
                     val = ({rng_expr}) * (i + 1)\n\
                     OUT[i] = val\n\
                     {red_stmt}\n\
                 }}\n\
                 }}\n\
                 OUT = . ; ACC = .\n\
                 f_oracle_{case}(OUT, ACC)\n"
            );
            run_parity_1t_vs_nt(&src, &["OUT", "ACC"], 1000 + case as u64, 4, true);
        }
    }

    #[test]
    fn m2_r1_review_regressions_capture_budget_cancel_rng_speculative_hang_panic_trace_threshold_scratch()
     {
        // (a) 30,000 repeated writes to the same cell coalesce to O(1) memory, and
        //     large live-out matrices respect the 16 MiB capture budget via batch shrinking!
        let coalesce_src = r#"
real colvector f_coal(real scalar n) {
    real colvector out
    real scalar i, k
    out = J(32, 1, 0)
    for (i = 1; i <= 32; i++) {
        for (k = 1; k <= n; k++) {
            out[i] = k + i
        }
    }
    return(out)
}
OUT = f_coal(5000)
"#;
        run_parity_1t_vs_nt(coalesce_src, &["OUT"], 11, 4, true);

        // Coalescing must never reorder across an intervening overlapping row/col write!
        let overlap_coal_src = r#"
real matrix f_overlap_coal(real scalar n) {
    real matrix R
    real scalar i
    R = J(n, 3, 0)
    for (i = 1; i <= n; i++) {
        R[i, 1] = i + sum(runiform(1, 1))
        R[i, .] = J(1, 3, 20 + i)
        R[i, 1] = 30 + i
    }
    return(R)
}
OUT = f_overlap_coal(64)
"#;
        run_parity_1t_vs_nt(overlap_coal_src, &["OUT"], 12, 4, true);

        let large_live_src = r#"
real matrix f_large_live(real scalar n) {
    real matrix last
    real colvector out
    real scalar i
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        last = J(128, 256, i * 0.25)
        out[i] = sum(last) + sum(runiform(1, 1))
    }
    return(last :+ out[n])
}
OUT = f_large_live(96)
"#;
        run_parity_1t_vs_nt(large_live_src, &["OUT"], 22, 4, true);

        // (b) Large matrix-valued reduction `S = S + (u[i]^2) * (X[i,.]' * X[i,.])`
        //     exceeds 16 MiB raw capture (`200 * 115 KiB = 23 MiB`), shrinks batches & stays exact!
        let mat_red_src = r#"
real matrix f_mat_red(real matrix X, real colvector u) {
    real matrix S
    real scalar i, n
    n = rows(X)
    S = J(cols(X), cols(X), 0)
    for (i = 1; i <= n; i++) {
        S = S + (u[i]^2 + sum(runiform(1, 1)) * 0) * (X[i, .]' * X[i, .])
    }
    return(S)
}
X = rnormal(180, 120, 0, 1)
U = rnormal(180, 1, 0, 1)
OUT = f_mat_red(X, U)
"#;
        run_parity_1t_vs_nt(mat_red_src, &["OUT"], 33, 4, true);

        // (c) Mid-worker cancellation commits a prefix AND leaves RNG state at EXACTLY
        //     `seed + committed * draws_per_iter` (never rewound back to initial seed!).
        let cancel_rng_src = r#"
void f_mid_cancel(real scalar n, real colvector out) {
    real scalar i
    for (i = 1; i <= n; i++) {
        out[i] = sum(runiform(2, 1))
    }
}
OUT = J(256, 1, .)
f_mid_cancel(256, OUT)
"#;
        let mut vm_mc = MataVm::new();
        vm_mc.set_parallel_force_dispatch(true);
        let mut h_mc = ParallelMockHost::new(4242, 4);
        h_mc.cancel_after_polls = Some(48);
        let err_mc = vm_mc
            .run(&mut h_mc, cancel_rng_src, &RunOptions::abort())
            .unwrap_err();
        assert!(matches!(err_mc, MataError::Interrupted));
        let committed_iters = match vm_mc.global("OUT").unwrap() {
            MataValue::RealMatrix(m) => m.as_slice().iter().take_while(|x| !x.is_missing()).count(),
            _ => panic!("expected RealMatrix"),
        };
        let mut h_ref = ParallelMockHost::new(4242, 1);
        for _ in 0..(committed_iters * 2) {
            let _ = h_ref.rng_uniform();
        }
        assert_eq!(
            h_mc.rng_state().unwrap(),
            h_ref.rng_state().unwrap(),
            "mid-worker cancel with committed={committed_iters} corrupted RNG state"
        );

        // (d) Speculative execution MUST NOT hang on deferred reduction errors or
        //     later-iteration infinite loops when an earlier iteration errors!
        let hang_red_src = r#"
real matrix f_hang_red() {
    real matrix s
    real scalar i, k
    s = J(2, 2, 0)
    for (i = 1; i <= 32; i++) {
        k = 0
        s = s + J(3, 3, 1)
        while (i == 1) k++
    }
    return(s)
}
OUT = f_hang_red()
"#;
        let mut vm_hr = MataVm::new();
        vm_hr.set_parallel_force_dispatch(true);
        let mut h_hr = ParallelMockHost::new(1, 4);
        let err_hr = vm_hr
            .run(&mut h_hr, hang_red_src, &RunOptions::abort())
            .unwrap_err();
        assert_eq!(err_hr.stata_rc(), 3200);

        let hang_later_src = r#"
real colvector f_hang_later() {
    real colvector out, probe
    real scalar i, k
    out = J(32, 1, 0)
    probe = J(4, 1, 1)
    for (i = 1; i <= 32; i++) {
        k = 0
        if (i == 1) out[i] = probe[9999]
        while (i > 1) k++
        out[i] = i
    }
    return(out)
}
OUT = f_hang_later()
"#;
        let mut vm_hl = MataVm::new();
        vm_hl.set_parallel_force_dispatch(true);
        let mut h_hl = ParallelMockHost::new(1, 4);
        let err_hl = vm_hl
            .run(&mut h_hl, hang_later_src, &RunOptions::abort())
            .unwrap_err();
        assert_eq!(err_hl.stata_rc(), 3301);

        // (e) Cancellation arriving right after pool join MUST return `Interrupted`!
        let mut vm_mj = MataVm::new();
        vm_mj.set_parallel_force_dispatch(true);
        let mut h_mj = ParallelMockHost::new(5151, 4);
        h_mj.cancel_after_pool_join = true;
        let err_mj = vm_mj
            .run(&mut h_mj, cancel_rng_src, &RunOptions::abort())
            .unwrap_err();
        assert!(matches!(err_mj, MataError::Interrupted));
        let h_mj_ref = ParallelMockHost::new(5151, 1);
        assert_eq!(h_mj.rng_state().unwrap(), h_mj_ref.rng_state().unwrap());

        // (f) Panic inside worker pool restores parent RNG state before unwinding!
        let mut vm_pn = MataVm::new();
        vm_pn.set_parallel_force_dispatch(true);
        let mut h_pn = ParallelMockHost::new(6262, 4);
        let expected_seed_state = h_pn.rng_state().unwrap();
        h_pn.panic_in_pool = true;
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = vm_pn.run(&mut h_pn, cancel_rng_src, &RunOptions::abort());
        }));
        assert!(panic_res.is_err(), "injected panic must propagate");
        assert_eq!(
            h_pn.rng_state().unwrap(),
            expected_seed_state,
            "worker panic leaked pre-drawn RNG state"
        );

        // (g) Calibrated threshold keeps tiny scalar & narrow row loops serial,
        //     dispatches wide row loops (`512 x 200`), and backs off repeated tiny helpers!
        let thresh_src = r#"
real colvector f_tiny_sqrt(real colvector x) {
    real colvector r
    real scalar j, n
    n = rows(x)
    r = J(n, 1, 0)
    for (j = 1; j <= n; j++) {
        r[j] = sqrt(x[j])
    }
    return(r)
}
real matrix f_row200(real matrix X) {
    real matrix R
    real scalar i, n
    n = rows(X)
    R = J(n, cols(X), 0)
    for (i = 1; i <= n; i++) {
        R[i, .] = X[i, .] :* 1.5
    }
    return(R)
}
real scalar tiny_h(real scalar x) return(x + 1)
real colvector f_tiny_helper(real scalar n) {
    real colvector r
    real scalar i
    r = J(n, 1, 0)
    for (i = 1; i <= n; i++) r[i] = tiny_h(i)
    return(r)
}
"#;
        // The pilot measures wall time, so on a busy host a preempted pilot overestimates the loop
        // (never the reverse). The row loop is cheap enough when one attempt on a fresh VM, which
        // has no back-off state, stays serial; a threshold that is too low dispatches every one.
        let attempt = || {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            let mut host = ParallelMockHost::new(1, 4);
            let mut run = |src: &str| {
                vm.run(&mut host, src, &RunOptions::abort()).unwrap();
                vm.exec_counters().parallel_loops
            };
            run(thresh_src);
            let sqrt_loops = run("X12 = (1::12); R12 = f_tiny_sqrt(X12)");
            assert_eq!(sqrt_loops, 0, "12-trip sqrt must stay serial");
            let row_loops = run("M64 = J(64, 200, 1); R64 = f_row200(M64)");
            (row_loops == 0).then_some((vm, host))
        };
        let (mut vm_t, mut h_t) = (0..20)
            .find_map(|_| attempt())
            .expect("64x200 row loop must stay serial");
        vm_t.run(
            &mut h_t,
            "M512 = J(512, 1000, 1); R512 = f_row200(M512)",
            &RunOptions::abort(),
        )
        .unwrap();
        assert_eq!(
            vm_t.exec_counters().parallel_loops,
            1,
            "512x1000 row loop must dispatch in parallel"
        );
        let before_bo = vm_t.exec_counters().parallel_loops;
        vm_t.run(
            &mut h_t,
            "for (k = 1; k <= 120; k++) { _ = f_tiny_helper(24); }",
            &RunOptions::abort(),
        )
        .unwrap();
        let added_bo = vm_t.exec_counters().parallel_loops - before_bo;
        assert!(
            added_bo < 10,
            "adaptive back-off must stop dispatching tiny hot helper loop, got {added_bo} dispatches"
        );

        // (h) Source-SHA trace dedup is 100% identical across 1T & 4T
        //     (exact 8 helper hits, exact 1 `sin`, exact 1 `rows` header trace, zero growth!).
        let trace_src = r#"
real scalar tr_helper(real scalar x) {
    return(sin(x) + 1)
}
real colvector tr_loop(real colvector X) {
    real colvector out
    real scalar i
    out = J(rows(X), 1, 0)
    for (i = 1; i <= rows(X); i++) {
        out[i] = tr_helper(X[i])
    }
    return(out)
}
"#;
        let run_trace = |procs: usize| -> Vec<(String, String)> {
            let mut vm = MataVm::new();
            if procs > 1 {
                vm.set_parallel_force_dispatch(true);
            }
            let mut host = ParallelMockHost::new(1, procs);
            let opts = RunOptions {
                source_sha256: Some("deadbeef".to_string()),
                ..RunOptions::abort()
            };
            vm.run(&mut host, trace_src, &opts).unwrap();
            vm.run(
                &mut host,
                "X = (1::256); for (k = 1; k <= 10; k++) { OUT = tr_loop(X); }",
                &opts,
            )
            .unwrap();
            host.traces
        };
        let t1 = run_trace(1);
        let t4 = run_trace(4);
        let helper_hits_1 = t1.iter().filter(|(n, _)| n == "tr_helper").count();
        let helper_hits_4 = t4.iter().filter(|(n, _)| n == "tr_helper").count();
        let sin_hits_4 = t4.iter().filter(|(n, _)| n == "sin").count();
        let rows_hits_4 = t4.iter().filter(|(n, _)| n == "rows").count();
        assert_eq!(helper_hits_1, 8);
        assert_eq!(
            helper_hits_4, 8,
            "4T must cap user fn trace at 8 (got {t4:?})"
        );
        assert_eq!(sin_hits_4, 1, "4T must trace `sin` once (got {t4:?})");
        assert_eq!(
            rows_hits_4, 1,
            "4T must preserve header `rows` trace once (got {t4:?})"
        );
        assert_eq!(t1, t4, "1T vs 4T traces must match identically");

        // (i) `eval_binary_op` respects `retained_bytes + operand_bytes <= budget`!
        let vm_sc = MataVm::new();
        let budget = crate::scratch_pool::MAX_SCRATCH_BYTES / 4; // 8 MiB
        let mut w_vm = vm_sc.spawn_parallel_worker(budget, 0);
        // Seed pool with 6 MiB (`786,432` reals).
        let seed_m = RealMatrix::from_vec(768, 1024, vec![MataReal::new(1.0); 768 * 1024]).unwrap();
        w_vm.recycle_real_matrix_bounded(seed_m);
        assert!(w_vm.scratch_pool_retained_bytes() <= budget);
        // Binary add on two 2 MiB matrices (`6 + 2 + 2 = 10 > 8 MiB`) MUST NOT exceed `budget`!
        let a = MataValue::RealMatrix(
            RealMatrix::from_vec(512, 512, vec![MataReal::new(2.0); 512 * 512]).unwrap(),
        );
        let b = MataValue::RealMatrix(
            RealMatrix::from_vec(512, 512, vec![MataReal::new(3.0); 512 * 512]).unwrap(),
        );
        let _ = w_vm.eval_binary_op(BinaryOp::Add, a, b).unwrap();
        assert!(
            w_vm.scratch_pool_retained_bytes() <= budget,
            "worker scratch retained {} > budget {}",
            w_vm.scratch_pool_retained_bytes(),
            budget
        );
    }

    #[test]
    fn m2_r2_review_regressions_all_fable_and_astra_findings() {
        // (1) `estimate_mata_value_bytes` accounts for PointerMatrix and
        //     AssocArray key storage (both numeric and string keys).
        let ptr_mat =
            MataValue::Pointer(Matrix::filled(1, 32_768, crate::value::MataPointer::Null).unwrap());
        assert!(
            estimate_mata_value_bytes(&ptr_mat)
                >= 32_768 * std::mem::size_of::<crate::value::MataPointer>(),
            "PointerMatrix bytes must reflect element count"
        );
        let mut aa =
            crate::value::AssocArray::new(crate::value::AssocKeyType::Real, 16_384).unwrap();
        let atoms = vec![crate::value::AssocKeyAtom::Real(MataReal::new(1.0)); 16_384];
        aa.insert(crate::value::AssocKey::new(atoms), MataValue::real(1.0))
            .unwrap();
        let aa_val = MataValue::AssocArray(Box::new(aa));
        assert!(
            estimate_mata_value_bytes(&aa_val)
                >= 2 * 16_384 * std::mem::size_of::<crate::value::AssocKeyAtom>(),
            "AssocArray bytes must account for both order & map key copies"
        );

        // (2) `try_alloc_live_outs` respects capture budget & never panics on cap!
        let cap_bytes = AtomicUsize::new(MAX_CAPTURE_BYTES_PER_BATCH - 16);
        let unval = AtomicUsize::new(usize::MAX);
        let mut cap = ParallelIterCapture::new(
            &[],
            &[],
            &[],
            0,
            &cap_bytes,
            MAX_CAPTURE_BYTES_PER_BATCH,
            &unval,
            0,
        );
        let err = cap.try_alloc_live_outs(64).unwrap_err();
        assert_eq!(err.stata_rc(), 3900);
        assert!(cap.budget_exceeded);

        // (3) Failed live-out `prepare_struct_copy` (under `TestAllocLimitGuard`)
        //     must produce exact 1T rc, 0 rows written, `iv = 1`, and identical RNG state!
        let live_oom_src = r#"
struct r2_box {
    real scalar x
}
void f_live_oom(struct r2_box matrix S, real colvector out, real scalar last_iv) {
    struct r2_box matrix tmp
    real scalar i
    for (i = 1; i <= 32; i++) {
        tmp = S
        out[i] = sum(runiform(2, 1))
        last_iv = i
    }
    if (rows(tmp) < 0) out[1] = 0
}
"#;
        let run_live_oom = |procs: usize, limit: usize| -> (i32, usize, f64, String) {
            let mut vm = MataVm::new();
            if procs > 1 {
                vm.set_parallel_force_dispatch(true);
            }
            let mut host = ParallelMockHost::new(1, procs);
            vm.run(&mut host, live_oom_src, &RunOptions::abort())
                .unwrap();
            vm.run(
                &mut host,
                "S = r2_box(128, 1); P = &S[1].x; OUT = J(32, 1, .); LAST_IV = 0",
                &RunOptions::abort(),
            )
            .unwrap();
            let _guard = crate::value::TestAllocLimitGuard::new(limit);
            let res = vm.run(
                &mut host,
                "f_live_oom(S, OUT, LAST_IV)",
                &RunOptions::abort(),
            );
            drop(_guard);
            let rc = match res {
                Ok(()) => 0,
                Err(e) => e.stata_rc(),
            };
            let written = match vm.global("OUT").unwrap() {
                MataValue::RealMatrix(m) => m.as_slice().iter().filter(|x| !x.is_missing()).count(),
                _ => panic!("expected OUT"),
            };
            let iv_end = match vm.global("LAST_IV").unwrap() {
                MataValue::RealMatrix(m) => m.as_slice()[0].to_stata_double(),
                _ => panic!("expected LAST_IV"),
            };
            (rc, written, iv_end, host.rng_state().unwrap())
        };
        let oom_1t = run_live_oom(1, 64);
        let oom_4t = run_live_oom(4, 64);
        assert_eq!(oom_1t.0, 3900);
        assert_eq!(
            oom_1t, oom_4t,
            "failed live-out write-back diverged: 1T={oom_1t:?} 4T={oom_4t:?}"
        );
        let ok_1t = run_live_oom(1, 4096);
        let ok_4t = run_live_oom(4, 4096);
        assert_eq!(ok_1t.0, 0);
        assert_eq!(ok_1t, ok_4t);

        // (4) Dead body `rows(X)` is NEVER fabricated, and header -> body -> latch
        //     trace order (`rows, h, cols`) matches 1T identically under both force & pilot modes!
        let trace_order_src = r#"
real scalar r2_h(real scalar x) return(x + 1)
real colvector f_dead_rows(real colvector X) {
    real colvector out
    real scalar i
    out = J(32, 1, 0)
    for (i = 1; i <= 32; i++) {
        if (i < 0) out[i] = rows(X)
        out[i] = r2_h(i)
    }
    return(out)
}
real colvector f_hdr_latch(real colvector X) {
    real colvector out
    real scalar i
    out = J(32, 1, 0)
    for (i = 1; i <= rows(X); i = i + cols(X)) {
        out[i] = r2_h(i)
    }
    return(out)
}
"#;
        for (call_expr, expected_no_rows) in [
            ("X = J(32, 1, 1); R = f_dead_rows(X)", true),
            ("X = J(32, 1, 1); R = f_hdr_latch(X)", false),
        ] {
            let run_t = |procs: usize, force: bool| {
                let mut vm = MataVm::new();
                if force {
                    vm.set_parallel_force_dispatch(true);
                }
                let mut host = ParallelMockHost::new(1, procs);
                let opts = RunOptions {
                    source_sha256: Some("r2trace".to_string()),
                    ..RunOptions::abort()
                };
                vm.run(&mut host, trace_order_src, &opts).unwrap();
                vm.run(&mut host, call_expr, &opts).unwrap();
                host.traces
            };
            let t1 = run_t(1, false);
            let t4_force = run_t(4, true);
            let t4_pilot = run_t(4, false);
            assert_eq!(t1, t4_force, "force trace mismatch for {call_expr}");
            assert_eq!(t1, t4_pilot, "pilot trace mismatch for {call_expr}");
            if expected_no_rows {
                assert!(
                    !t4_force.iter().any(|(n, _)| n == "rows"),
                    "must not fabricate dead body `rows` trace: {t4_force:?}"
                );
            } else {
                let names: Vec<&str> = t4_force.iter().map(|(n, _)| n.as_str()).collect();
                let pos_rows = names.iter().position(|&n| n == "rows").unwrap();
                let pos_h = names.iter().position(|&n| n == "r2_h").unwrap();
                let pos_cols = names.iter().position(|&n| n == "cols").unwrap();
                assert!(
                    pos_rows < pos_h && pos_h < pos_cols,
                    "expected rows < r2_h < cols, got {names:?}"
                );
            }
        }

        // (5) Expensive unreachable `while` loop after a
        //     deferred reduction error (`invsym(A)` on 32x32) fails IMMEDIATELY in worker (zero
        //     stall), AND unvalidated shape-widening reduction hits the 50 ms safety valve!
        let hang_exp_src = r#"
real matrix f_hang_exp(real matrix A) {
    real matrix s, M
    real scalar i, k
    s = J(2, 2, 0)
    for (i = 1; i <= 32; i++) {
        k = 0
        s = s + J(3, 3, 1)
        while (i == 1) {
            M = invsym(A)
            k++
        }
    }
    return(s)
}
OUT = f_hang_exp(I(32) :+ 0.001)
"#;
        let t_start = Instant::now();
        let mut vm_he = MataVm::new();
        vm_he.set_parallel_force_dispatch(true);
        let mut h_he = ParallelMockHost::new(1, 4);
        let err_he = vm_he
            .run(&mut h_he, hang_exp_src, &RunOptions::abort())
            .unwrap_err();
        assert_eq!(err_he.stata_rc(), 3200);
        assert!(
            t_start.elapsed() < Duration::from_secs(30),
            "worker-side reduction validation must reject immediately, took {:?}",
            t_start.elapsed()
        );

        let hang_unval_src = r#"
real matrix f_hang_unval(real matrix A) {
    real matrix s, M
    real scalar i, k
    s = 0
    for (i = 1; i <= 32; i++) {
        k = 0
        if (i == 1) s = s :+ J(2, 2, 1)
        else {
            s = s :+ J(3, 3, 1)
            while (i == 2) {
                M = invsym(A)
                k++
            }
        }
    }
    return(s)
}
OUT = f_hang_unval(I(24) :+ 0.001)
"#;
        let t_u = Instant::now();
        let mut vm_hu = MataVm::new();
        vm_hu.set_parallel_force_dispatch(true);
        let mut h_hu = ParallelMockHost::new(1, 4);
        let err_hu = vm_hu
            .run(&mut h_hu, hang_unval_src, &RunOptions::abort())
            .unwrap_err();
        assert_eq!(err_hu.stata_rc(), 3200);
        assert!(
            t_u.elapsed() < Duration::from_secs(30),
            "50ms unvalidated reduction valve must prevent stall, took {:?}",
            t_u.elapsed()
        );

        // (6) Heavy legitimate loop (> 500k polls per iter) is NEVER aborted by
        //     any poll ceiling — all iterations run in parallel!
        let heavy_polls_src = r#"
real scalar heavy_one(real scalar b, real scalar K) {
    real scalar k, s
    s = 0
    k = 1
    while (k <= K) {
        s = s + (k + b) * 0.0001
        k++
    }
    return(s)
}
real colvector f_heavy_polls(real scalar B, real scalar K) {
    real colvector out
    real scalar b
    out = J(B, 1, 0)
    for (b = 1; b <= B; b++) {
        out[b] = heavy_one(b, K)
    }
    return(out)
}
OUT = f_heavy_polls(16, 15000)
"#;
        let mut vm_hp = MataVm::new();
        vm_hp.set_collect_counters(true);
        let mut h_hp = ParallelMockHost::new(1, 4);
        vm_hp
            .run(&mut h_hp, heavy_polls_src, &RunOptions::abort())
            .unwrap();
        assert!(
            vm_hp.exec_counters().parallel_loop_iters >= 12,
            "heavy loop must execute remaining iterations in parallel, got {}",
            vm_hp.exec_counters().parallel_loop_iters
        );

        // (7) Capacity-exact scratch recycling (`ColJoin` of two 1 MiB matrices
        //     backed by 1.25 MiB buffers under an 8 MiB worker budget with 6 MiB already retained)
        //     accepts only the first 1.25 MiB buffer (`7.25 MiB <= 8 MiB`) and NEVER overshoots or
        //     wipes the pool!
        let vm_cap = MataVm::new();
        let budget = crate::scratch_pool::MAX_SCRATCH_BYTES / 4; // 8 MiB
        let mut w_vm = vm_cap.spawn_parallel_worker(budget, 0);
        let seed_6m =
            RealMatrix::from_vec(768, 1024, vec![MataReal::new(1.0); 768 * 1024]).unwrap();
        w_vm.recycle_real_matrix_bounded(seed_6m);
        let retained_before = w_vm.scratch_pool_retained_bytes();
        assert_eq!(retained_before, 6 * 1024 * 1024);
        let (_, recycles_before) = w_vm.scratch_pool_stats();
        let make_overcap_1m = || {
            let mut v = Vec::with_capacity(163_840); // 1.25 MiB capacity (163,840 * 8 = 1,310,720 B)
            v.resize(131_072, MataReal::new(2.0)); // 1.00 MiB len
            MataValue::RealMatrix(RealMatrix::from_vec(256, 512, v).unwrap())
        };
        let _ = w_vm
            .eval_binary_op(BinaryOp::ColJoin, make_overcap_1m(), make_overcap_1m())
            .unwrap();
        let retained_after = w_vm.scratch_pool_retained_bytes();
        let (_, recycles_after) = w_vm.scratch_pool_stats();
        assert!(
            retained_after <= budget && retained_after > retained_before,
            "expected capacity-exact single recycle (7.25 MiB <= 8 MiB) without wiping pool, got {retained_after}"
        );
        assert_eq!(
            recycles_after - recycles_before,
            1,
            "second 1.25 MiB buffer must be rejected by capacity check before entering pool"
        );
    }

    #[test]
    fn m2_r3_production_dispatch_reentry_valve_growing_poison_and_dense() {
        let eval_prod = |src: &str, procs: usize| {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            let mut host = ParallelMockHost::new(42, procs);
            vm.run(&mut host, src, &RunOptions::abort()).unwrap();
            let out = vm.global("OUT").unwrap().clone();
            (out, vm.exec_counters().clone())
        };

        // (1) Re-entered loop passing private `xi` to user helper runs in parallel
        //     on ALL 4 outer iterations (not just the first entry before `xi` is slot-promoted!).
        let reentry_src = r#"
real scalar r3_score(real rowvector xi, real scalar K) {
    real scalar k, s
    s = 0
    for (k = 1; k <= K; k++) s = s + sqrt(k + xi[1])
    return(s + sum(xi))
}
real colvector r3_reentry(real matrix X, real scalar K) {
    real colvector g, hist
    real rowvector xi
    real scalar i, it
    g = J(rows(X), 1, 0)
    hist = J(4, 1, 0)
    for (it = 1; it <= 4; it++) {
        for (i = 1; i <= rows(X); i++) {
            xi = X[i, .]
            g[i] = r3_score(xi, K)
        }
        hist[it] = sum(g)
    }
    return(hist)
}
rseed(7)
OUT = r3_reentry(runiform(32, 4), 2500)
"#;
        let (re_1t, _) = eval_prod(reentry_src, 1);
        // Deterministic precondition check across all 4 re-entries (immune to 3x OS CPU load):
        let (re_4t_det, re_det_cnt) = {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            vm.set_parallel_force_dispatch(true);
            let mut host = ParallelMockHost::new(42, 4);
            vm.run(&mut host, reentry_src, &RunOptions::abort())
                .unwrap();
            (
                vm.global("OUT").unwrap().clone(),
                vm.exec_counters().clone(),
            )
        };
        assert_values_bit_identical(&re_1t, &re_4t_det, "r3 reentry det 1T vs 4T");
        assert_eq!(
            re_det_cnt.parallel_loops, 4,
            "all 4 re-entries must satisfy runtime preconditions, got {re_det_cnt:?}"
        );
        // Production (non-forced) path: asserts bit-identity and parallel dispatch without
        // requiring zero OS scheduling jitter across consecutive batches.
        let (re_4t, re_cnt) = eval_prod(reentry_src, 4);
        assert_values_bit_identical(&re_1t, &re_4t, "r3 reentry prod 1T vs 4T");
        assert!(
            re_cnt.parallel_loops >= 1 && re_cnt.parallel_loop_iters >= 24,
            "production re-entry must dispatch in parallel, got {re_cnt:?}"
        );

        // (2) `VJoin` (`\`) and scalar `Mul` (`*`) reductions before heavy work
        //     validate as invariant-preserving (never arming the 50 ms speculative valve), while
        //     an adversarial cross-iteration `Real * String` widening still triggers the valve
        //     and matches 1T error code in < 2s!
        let valve_ok_src = r#"
real scalar r3_work(real scalar b, real scalar K) {
    real scalar k, s
    s = 0
    k = 1
    while (k <= K) {
        s = s + sqrt(k + b)
        k++
    }
    return(s)
}
real matrix r3_vjoin_and_mul(real scalar B, real scalar K) {
    real matrix ids
    real colvector out
    real scalar b, w
    ids = J(0, 1, .)
    out = J(B, 1, 0)
    w = 1
    for (b = 1; b <= B; b++) {
        ids = ids \ b
        w = w * (1 + b * 1e-9)
        out[b] = r3_work(b, K)
    }
    return((ids, out :* w))
}
OUT = r3_vjoin_and_mul(24, 3000)
"#;
        let (v_1t, _) = eval_prod(valve_ok_src, 1);
        let (v_4t, v_cnt) = eval_prod(valve_ok_src, 4);
        assert_values_bit_identical(&v_1t, &v_4t, "r3 vjoin+mul 1T vs 4T");
        assert!(
            v_cnt.parallel_loop_iters >= 16,
            "vjoin + scalar mul before work must dispatch in parallel, got {v_cnt:?}"
        );

        let adv_mul_str_src = r#"
transmorphic scalar r3_adv_mul_str(real matrix A) {
    transmorphic scalar s
    real matrix M
    real scalar i
    s = 1
    for (i = 1; i <= 32; i++) {
        if (i == 1) s = s * 2
        else if (i == 2) s = s * "x"
        else {
            s = s * 1i
            while (i == 3) {
                M = invsym(A)
            }
        }
    }
    return(s)
}
OUT = r3_adv_mul_str(I(24) :+ 0.001)
"#;
        let run_err = |procs: usize, force: bool| {
            let mut vm = MataVm::new();
            if force {
                vm.set_parallel_force_dispatch(true);
            }
            let mut host = ParallelMockHost::new(1, procs);
            vm.run(&mut host, adv_mul_str_src, &RunOptions::abort())
                .unwrap_err()
                .stata_rc()
        };
        let rc_1t = run_err(1, false);
        let t_adv = Instant::now();
        let rc_4t = run_err(4, true);
        assert_eq!(rc_1t, rc_4t);
        assert!(
            t_adv.elapsed() < Duration::from_secs(30),
            "cross-iter Real*String widening must arm batch valve, took {:?}",
            t_adv.elapsed()
        );

        // (3) Growing triangular loops dispatch in parallel, although their first passes are cheap.
        //     The loop is long enough that a later pass costs several times the limit for using
        //     threads, also on an idle machine.
        let tri_src = r#"
real scalar r3_trisum(real scalar n) {
    real scalar i, j, s, tot
    tot = 0
    for (i = 1; i <= n; i++) {
        s = 0
        for (j = 1; j <= i; j++) s = s + sqrt(i * j)
        tot = tot + s
    }
    return(tot)
}
OUT = r3_trisum(2600)
"#;
        let (tri_1t, _) = eval_prod(tri_src, 1);
        let (tri_4t, tri_cnt) = eval_prod(tri_src, 4);
        assert_values_bit_identical(&tri_1t, &tri_4t, "r3 trisum 1T vs 4T");
        assert!(
            tri_cnt.parallel_loop_iters >= 200,
            "growing triangular loop must dispatch in parallel, got {tri_cnt:?}"
        );

        // (4) Tiny call `sim(32, 2)` must NEVER poison the next heavy call
        //     `sim(32, 5000)` at the exact same loop site and trip count!
        let poison_src = r#"
real scalar r3_rep(real scalar b, real scalar P) {
    real scalar k, s
    s = 0
    k = 1
    while (k <= P) {
        s = s + sqrt(k + b)
        k++
    }
    return(s)
}
real colvector r3_sim(real scalar B, real scalar P) {
    real colvector out
    real scalar b
    out = J(B, 1, 0)
    for (b = 1; b <= B; b++) out[b] = r3_rep(b, P)
    return(out)
}
OUT = r3_sim(32, 2)
"#;
        // The pilot measures wall time, so on a busy host the tiny call can look heavy and run in
        // parallel too. Judge the heavy call after a tiny one that stayed serial. Without what only
        // tests do for a loop: run it twice, and in blocks from its first pass on.
        crate::number_loops::tests::RUNS_TWICE.set(false);
        crate::number_loops::tests::STARTS_WITH_BLOCKS.set(false);
        let warmed = |procs: usize| {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            let mut host = ParallelMockHost::new(42, procs);
            vm.run(&mut host, poison_src, &RunOptions::abort()).unwrap();
            (vm.exec_counters().parallel_loops == 0).then_some((vm, host))
        };
        let heavy = |(mut vm, mut host): (MataVm, ParallelMockHost)| {
            vm.run(&mut host, "OUT = r3_sim(32, 5000)", &RunOptions::abort())
                .unwrap();
            let out = vm.global("OUT").unwrap().clone();
            (out, vm.exec_counters().clone())
        };
        let (p_1t, _) = heavy(warmed(1).expect("one thread never dispatches"));
        let (p_4t, p_cnt) = heavy(
            (0..20)
                .find_map(|_| warmed(4))
                .expect("the tiny call must stay serial"),
        );
        assert_values_bit_identical(&p_1t, &p_4t, "r3 poison 1T vs 4T");
        assert_eq!(
            p_cnt.parallel_loops, 1,
            "heavy call right after tiny warm-up must wake up immediately, got {p_cnt:?}"
        );
        assert!(
            p_cnt.parallel_loop_iters >= 24,
            "heavy call must execute in parallel, got {p_cnt:?}"
        );

        // (5) Wide dense element-by-element fill sizes batches proactively against
        //     the 16 MiB capture budget and completes cleanly in parallel! (By itself such a loop
        //     stays serial, where its translation is faster than workers that collect each cell.)
        let dense_src = r#"
real matrix r3_dense_elem(real scalar n) {
    real matrix D
    real scalar i, j
    D = J(n, n, 0)
    for (i = 1; i <= n; i++) {
        for (j = 1; j <= n; j++) D[i, j] = sqrt(i * j) + ln(i + j)
    }
    return(D)
}
OUT = sum(r3_dense_elem(160))
"#;
        let (d_1t, _) = eval_prod(dense_src, 1);
        let (d_4t, d_cnt) = {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            vm.set_parallel_force_dispatch(true);
            let mut host = ParallelMockHost::new(42, 4);
            vm.run(&mut host, dense_src, &RunOptions::abort()).unwrap();
            (
                vm.global("OUT").unwrap().clone(),
                vm.exec_counters().clone(),
            )
        };
        assert_values_bit_identical(&d_1t, &d_4t, "r3 dense_elem 1T vs 4T");
        assert!(
            d_cnt.parallel_loop_iters >= 140,
            "dense_elem must run cleanly in parallel without budget fallback, got {d_cnt:?}"
        );
    }

    #[test]
    fn m2_r4_review_regressions_join00_valve_growing_shapes_and_slot_micro() {
        // (1) Appending `J(0, 0, .)` to a non-empty `\` or `,` accumulator MUST
        //     immediately return `r(3200)` in workers without hanging when a later (or same-iter
        //     earlier) iteration spins, in both forced and production pilot paths!
        for (op, init, ok_expr, spin_before) in [
            ("\\", "(0, 0)", "(b, M[1, 1])", false),
            ("\\", "(0, 0)", "(b, M[1, 1])", true),
            (",", "(0 \\ 0)", "(b \\ M[1, 1])", false),
            (",", "(0 \\ 0)", "(b \\ M[1, 1])", true),
        ] {
            let body = if spin_before {
                format!("its[b] = r4_spin(b, A)\nres = res {op} r4_est(b, A)")
            } else {
                format!("res = res {op} r4_est(b, A)\nits[b] = r4_spin(b, A)")
            };
            let src = format!(
                r#"
real matrix r4_est(real scalar b, real matrix A) {{
    real matrix M
    M = invsym(A :+ b * 1e-6)
    if (b == 10) return(J(0, 0, .))
    return({ok_expr})
}}
real scalar r4_spin(real scalar b, real matrix A) {{
    real matrix M
    real scalar it
    it = 0
    while (b == 12) {{
        M = invsym(A)
        it++
    }}
    return(it)
}}
real matrix r4_collect(real matrix A) {{
    real matrix res
    real colvector its
    real scalar b
    res = {init}
    its = J(32, 1, 0)
    for (b = 1; b <= 32; b++) {{
        {body}
    }}
    return(res)
}}
OUT = r4_collect(I(24) :+ 0.001)
"#
            );
            for (procs, force) in [(1, false), (4, true), (4, false)] {
                let t0 = Instant::now();
                let mut vm = MataVm::new();
                if force {
                    vm.set_parallel_force_dispatch(true);
                }
                let mut host = ParallelMockHost::new(1, procs);
                let rc = vm
                    .run(&mut host, &src, &RunOptions::abort())
                    .unwrap_err()
                    .stata_rc();
                assert_eq!(
                    rc, 3200,
                    "op={op} spin_before={spin_before} procs={procs} force={force}"
                );
                assert!(
                    t0.elapsed() < Duration::from_secs(30),
                    "0x0 join must fail immediately without hang (op={op} spin_before={spin_before} procs={procs} force={force}), took {:?}",
                    t0.elapsed()
                );
            }
        }

        // (2) Exact `validate_reduction_delta` invariants for empty-start `\`/`,`,
        //     `0x0` rejection, vector `:+`/`:-`/`:*`, and `IncDec` + `Binary`.
        let vjoin_empty_meta = ReductionAccMeta {
            local: 0,
            kind: ReductionAccKind::Real,
            rows: 0,
            cols: 2,
            shape_invariant: false,
            kind_invariant: true,
            only_vjoin: true,
            only_hjoin: false,
            has_inc_dec: false,
            has_join: true,
            has_mul: false,
            has_colon_mul: false,
        };
        let row2 =
            MataValue::RealMatrix(RealMatrix::from_vec(1, 2, vec![MataReal::new(1.0); 2]).unwrap());
        let empty00 = MataValue::RealMatrix(Matrix::empty(0, 0).unwrap());
        assert!(
            validate_reduction_delta(
                &vjoin_empty_meta,
                &ReductionDeltaKind::Binary(
                    OrderedReductionOp::VJoin,
                    ReductionDeltaVal::Value(row2)
                )
            )
            .unwrap()
        );
        assert_eq!(
            validate_reduction_delta(
                &vjoin_empty_meta,
                &ReductionDeltaKind::Binary(
                    OrderedReductionOp::VJoin,
                    ReductionDeltaVal::Value(empty00)
                )
            )
            .unwrap_err()
            .stata_rc(),
            3200
        );
        let row3_meta = ReductionAccMeta {
            local: 0,
            kind: ReductionAccKind::Real,
            rows: 1,
            cols: 3,
            shape_invariant: false,
            kind_invariant: true,
            only_vjoin: false,
            only_hjoin: false,
            has_inc_dec: false,
            has_join: false,
            has_mul: false,
            has_colon_mul: false,
        };
        let row3 =
            MataValue::RealMatrix(RealMatrix::from_vec(1, 3, vec![MataReal::new(1.0); 3]).unwrap());
        let row4 =
            MataValue::RealMatrix(RealMatrix::from_vec(1, 4, vec![MataReal::new(1.0); 4]).unwrap());
        assert!(
            validate_reduction_delta(
                &row3_meta,
                &ReductionDeltaKind::Binary(
                    OrderedReductionOp::ColonAdd,
                    ReductionDeltaVal::Value(row3.clone())
                )
            )
            .unwrap()
        );
        assert!(
            validate_reduction_delta(
                &row3_meta,
                &ReductionDeltaKind::Binary(
                    OrderedReductionOp::ColonMul,
                    ReductionDeltaVal::Value(row3)
                )
            )
            .unwrap()
        );
        assert_eq!(
            validate_reduction_delta(
                &row3_meta,
                &ReductionDeltaKind::Binary(
                    OrderedReductionOp::ColonAdd,
                    ReductionDeltaVal::Value(row4)
                )
            )
            .unwrap_err()
            .stata_rc(),
            3200
        );

        // End-to-end production-path check on `q_colon`, `q_cond` (pilot skipped!), and `q_cmul`:
        let q1_src = r#"
real scalar r4_rep(real scalar b, real scalar K) {
    real scalar k, s
    s = 0; k = 1
    while (k <= K) {
        s = s + sqrt(k + b)
        k++
    }
    return(s)
}
real rowvector r4_q_colon(real scalar B, real scalar K) {
    real rowvector acc
    real scalar b, v
    acc = J(1, 3, 0)
    for (b = 1; b <= B; b++) {
        v = r4_rep(b, K)
        acc = acc :+ (v, v * v, 1)
    }
    return(acc)
}
real matrix r4_q_cond(real scalar B, real scalar K) {
    real matrix res
    real scalar b, v
    res = J(0, 2, .)
    for (b = 1; b <= B; b++) {
        v = r4_rep(b, K)
        if (mod(b, 5) != 1) res = res \ (b, v)
    }
    return(res)
}
real rowvector r4_q_cmul(real scalar B, real scalar K) {
    real rowvector acc
    real scalar b, v
    acc = J(1, 3, 1)
    for (b = 1; b <= B; b++) {
        v = r4_rep(b, K)
        acc = acc :* (1 + v * 1e-12, 1, 1)
    }
    return(acc)
}
OUT = (sum(r4_q_colon(24, 2500)), sum(r4_q_cond(24, 2500)), sum(r4_q_cmul(24, 2500)))
"#;
        let eval_prod = |src: &str, procs: usize| {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            let mut host = ParallelMockHost::new(42, procs);
            vm.run(&mut host, src, &RunOptions::abort()).unwrap();
            (
                vm.global("OUT").unwrap().clone(),
                vm.exec_counters().clone(),
            )
        };
        let (q1_1t, _) = eval_prod(q1_src, 1);
        let (q1_4t, q1_cnt) = eval_prod(q1_src, 4);
        assert_values_bit_identical(&q1_1t, &q1_4t, "r4 q1_valve 1T vs 4T");
        assert!(
            q1_cnt.parallel_loops >= 3 && q1_cnt.parallel_loop_iters >= 48,
            "q_colon, q_cond, and q_cmul must all dispatch in parallel, got {q1_cnt:?}"
        );

        // (3) Syntax-agnostic 75% dry-run probe catches ALL growing-cost shapes:
        //     `for` countdown, helper call, shifted start, and growing matrix slice!
        //     The loops are long enough that a pass at 75% costs several times the limit for
        //     using threads. The first passes stay cheap, so only the dry run can find them.
        let q2_src = r#"
real scalar r4_g_down(real scalar n) {
    real scalar i, j, s, tot
    tot = 0
    for (i = 1; i <= n; i++) {
        s = 0
        for (j = i; j >= 1; j--) s = s + sqrt(i * j)
        tot = tot + s
    }
    return(tot)
}
real scalar r4_g_row(real scalar i) {
    real scalar j, s
    s = 0
    for (j = 1; j <= i; j++) s = s + sqrt(i * j)
    return(s)
}
real scalar r4_g_call(real scalar n) {
    real scalar i, tot
    tot = 0
    for (i = 1; i <= n; i++) tot = tot + r4_g_row(i)
    return(tot)
}
real scalar r4_g_shift(real scalar n) {
    real scalar i, j, s, tot
    tot = 0
    for (i = 1; i <= n; i++) {
        s = 0
        for (j = n - i + 1; j <= n; j++) s = s + sqrt(i * j)
        tot = tot + s
    }
    return(tot)
}
real colvector r4_g_slice(real colvector x) {
    real colvector out
    real scalar t
    out = J(rows(x), 1, 0)
    for (t = 1; t <= rows(x); t++) out[t] = sum(x[|1 \ t|] :^ 2) / t
    return(out)
}
rseed(5)
X = rnormal(4000, 1, 0, 1)
OUT = (r4_g_down(2600), r4_g_call(2600), r4_g_shift(2600), sum(r4_g_slice(X)))
"#;
        let (q2_1t, _) = eval_prod(q2_src, 1);
        let (q2_4t, q2_cnt) = eval_prod(q2_src, 4);
        assert_values_bit_identical(&q2_1t, &q2_4t, "r4 q2_grow all shapes 1T vs 4T");
        assert!(
            q2_cnt.parallel_loops >= 4,
            "all 4 growing-cost shapes must dispatch in parallel, got {q2_cnt:?}"
        );

        // (4) `BatchSlow` escalation persists across intervening `PilotCheap`!
        let mut vm_bo = MataVm::new();
        vm_bo.parallel_site_record_batch_outcome(7, 0, Some((100, 5000)));
        assert!(matches!(
            vm_bo.parallel_site_backoff_state(7, 0),
            Some(crate::vm::ParallelSiteBackoff::BatchSlow { level: 8, .. })
        ));
        vm_bo.parallel_site_mark_pilot_cheap(7, 0, 100);
        vm_bo.parallel_site_record_batch_outcome(7, 0, Some((100, 5000)));
        assert!(matches!(
            vm_bo.parallel_site_backoff_state(7, 0),
            Some(crate::vm::ParallelSiteBackoff::BatchSlow { level: 16, .. })
        ));
        vm_bo.parallel_site_record_batch_outcome(7, 0, None);
        assert!(vm_bo.parallel_site_backoff_state(7, 0).is_none());

        // (5) Creeping / expanding / exact-doubling call sequences at a single
        //     growing-cost site must NEVER ratchet `PilotCheap.last_trips` on unprobed rejects!
        let creep_src = r#"
real scalar r5_tri(real colvector x, real scalar n) {
    real colvector out
    real scalar i, j, s
    out = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        s = 0
        for (j = 1; j <= i; j++) s = s + sqrt(i + j) * (x[i] > x[j])
        out[i] = s
    }
    return(sum(out))
}
real rowvector r5_driver(real colvector x) {
    real scalar a, b, c, t
    a = 0
    for (t = 100; t <= 900; t = t + 50) a = 0.5 * a + r5_tri(x, t)
    b = 0
    t = 200
    while (t <= 1600) {
        b = 0.5 * b + r5_tri(x, t)
        t = t * 2
    }
    c = r5_tri(x, 1600)
    return((a, b, c))
}
rseed(5)
X = rnormal(1600, 1, 0, 1)
OUT = r5_driver(X)
"#;
        let (cr_1t, _) = eval_prod(creep_src, 1);
        let (cr_4t, cr_cnt) = eval_prod(creep_src, 4);
        assert_values_bit_identical(&cr_1t, &cr_4t, "r5 creeping/doubling sequence 1T vs 4T");
        assert!(
            cr_cnt.parallel_loops >= 3 && cr_cnt.parallel_loop_iters >= 2400,
            "expanding + exact-doubling sequence must wake up and run large calls in parallel, got {cr_cnt:?}"
        );
    }

    #[test]
    fn counted_trip_count_handles_all_directions_steps_and_edge_cases() {
        assert_eq!(compute_counted_trips(1, 5, 1, LoopCmpOp::Le), Some(5));
        assert_eq!(compute_counted_trips(1, 5, 1, LoopCmpOp::Lt), Some(4));
        assert_eq!(compute_counted_trips(1, 5, 2, LoopCmpOp::Le), Some(3));
        assert_eq!(compute_counted_trips(1, 5, 2, LoopCmpOp::Lt), Some(2));
        assert_eq!(compute_counted_trips(5, 1, 1, LoopCmpOp::Le), Some(0));
        assert_eq!(compute_counted_trips(5, 5, 1, LoopCmpOp::Lt), Some(0));
        assert_eq!(compute_counted_trips(10, 3, -3, LoopCmpOp::Ge), Some(3));
        assert_eq!(compute_counted_trips(10, 4, -3, LoopCmpOp::Gt), Some(2));
        assert_eq!(compute_counted_trips(3, 10, -1, LoopCmpOp::Ge), Some(0));
        assert_eq!(compute_counted_trips(1, 5, 0, LoopCmpOp::Le), None);
        assert_eq!(compute_counted_trips(1, 5, -1, LoopCmpOp::Le), None);
        assert_eq!(compute_counted_trips(1, 5, 1, LoopCmpOp::Ge), None);
        assert_eq!(exact_i64_from_real(MataReal::new(-0.0)), None);
        assert_eq!(exact_i64_from_real(MataReal::new(1.5)), None);
        assert_eq!(exact_i64_from_real(MataReal::MISSING), None);
        assert_eq!(exact_i64_from_real(MataReal::new(0.0)), Some(0));
    }

    #[test]
    fn loops_that_write_outputs_need_a_clear_gain() {
        let iter = |ns, collected| TranslatedIter {
            ns,
            passes: 1_000,
            collected,
        };
        // Per pass: a sum, a normal distribution, two of `t`, and an inverse distribution
        assert!(!iter(5_000, 1_000).gains_from(32));
        assert!(!iter(40_000, 1_000).gains_from(32));
        assert!(!iter(300_000, 1_000).gains_from(4));
        assert!(iter(300_000, 1_000).gains_from(8));
        assert!(iter(1_500_000, 1_000).gains_from(2));
        // A short loop next to other work, and a loop that writes to no output
        assert!(iter(100_000, 5).gains_from(4));
        assert!(iter(5_000, 0).gains_from(2));

        // 1,000 cheap passes, which a worker needs 100 times longer for: the later trip is as cheap,
        // has 5 times as many passes, or calls a slow function.
        let probe = |ns, writes| ProbedIter {
            ns,
            hit_cap: false,
            writes,
        };
        let (pilot, early) = (iter(4_000, 1_000), probe(400_000, 1_000));
        assert!(!pilot.later(early, probe(390_000, 1_000)).gains_from(32));
        assert!(!pilot.later(early, probe(480_000, 1_000)).gains_from(32));
        assert!(!pilot.later(early, probe(2_000_000, 5_000)).gains_from(32));
        let slow = pilot.later(early, probe(1_500_000, 1_000));
        assert_eq!((slow.ns, slow.collected), (1_005_000, 1_000));
        assert!(slow.gains_from(4));
    }

    const NESTED: &str = r#"
void cells(real matrix X, real matrix Y) {
    real scalar i, j
    for (i = 1; i <= rows(X); i++) {
        for (j = 1; j <= cols(X); j++) Y[i, j] = X[i, j] + 1
    }
}
real colvector below(real colvector x) {
    real scalar i, j, s
    real colvector y
    y = J(rows(x), 1, 0)
    for (i = 1; i <= rows(x); i++) {
        s = 0
        for (j = 1; j <= i; j++) s = s + x[j] * i
        y[i] = s
    }
    return(y)
}
real scalar close(real colvector x) {
    real scalar i, j, s, t
    t = 0
    for (i = 1; i <= rows(x); i++) {
        s = 0
        for (j = 1; j <= rows(x); j++) {
            if (!missing(x[j]) & abs(x[i] - x[j]) < .25) s = s + exp(x[j])
        }
        t = t + s
    }
    return(t)
}
real matrix held(real colvector x) {
    real scalar i, j
    real rowvector r
    real matrix M
    M = J(rows(x), 5, 0)
    for (i = 1; i <= rows(x); i++) {
        r = J(1, 5, i)
        for (j = 2; j <= 5; j++) r[j] = r[j - 1] * .5 + x[i]
        M[i, .] = r
    }
    return(M)
}
X = J(400, 400, 1)
Y = J(400, 400, 0)
x = sin(1::700)
x[33] = .
"#;

    /// The caller sees what a loop left in an argument, also where the loop itself used the value
    /// up last.
    #[test]
    fn an_argument_keeps_its_last_value_after_a_loop_on_threads() {
        let src = r#"
void each_row(real matrix X, real colvector b, real colvector out, real rowvector d, real colvector t)
{
    real scalar i
    for (i = 1; i <= rows(X); i++) {
        d = X[i, .] * 2
        t = d' :+ i
        out[i] = d * b + sum(t :* t)
    }
}
void twice(real matrix X, real colvector out, real rowvector d)
{
    real scalar i
    for (i = 1; i <= rows(X); i++) {
        d = X[i, .] :^ 2
        out[i] = sum(d :+ 1)
    }
    for (i = 1; i <= rows(X); i++) {
        d = X[i, .] :- 3
        out[i] = out[i] + sum(d :* d)
    }
}
void set_later(real matrix X, real colvector b, real colvector out, real rowvector d, real rowvector e)
{
    real scalar i
    for (i = 1; i <= rows(X); i++) {
        d = X[i, .] * 2
        out[i] = d * b
    }
    out[1] = sum(e)
    d = (9, 9, 9)
}
void look(real colvector out)
{
    external real rowvector seen
    out[2] = sum(seen)
}
void set_after_a_look(real matrix X, real colvector b, real colvector out, real rowvector d)
{
    real scalar i
    for (i = 1; i <= rows(X); i++) {
        d = X[i, .] * 3
        out[i] = d * b
    }
    look(out)
    d = (8, 8, 8)
}
c = (1::400)
X = (c, sqrt(c), c:^2)
b = (1 \ 2 \ 3)
out = second = third = fourth = J(400, 1, 0)
d = J(1, 3, 1)
e = f = seen = d
t = J(0, 1, 0)
each_row(X, b, out, d, t)
twice(X, second, e)
set_later(X, b, third, f, f)
set_after_a_look(X, b, fourth, seen)
"#;
        let results = [
            "out", "d", "t", "second", "e", "third", "f", "fourth", "seen",
        ];
        run_parity_1t_vs_nt(src, &results, 7, 4, true);
    }

    /// An error in a late pass leaves the caller with the values of the last whole pass.
    #[test]
    fn an_argument_keeps_its_value_when_a_later_pass_fails() {
        let src = r#"
void fails_late(real matrix X, real colvector b, real colvector first, real colvector out, real colvector at, real rowvector d)
{
    real scalar i
    for (i = 1; i <= rows(X); i++) {
        first[i] = X[at[i], 1]
        d = X[i, .] * 2
        out[i] = d * b
    }
    d = (9, 9, 9)
}
at = c = (1::4000)
at[3990] = 4001
X = (c, sqrt(c), c:^2)
b = (1 \ 2 \ 3)
first = out = J(4000, 1, 0)
d = J(1, 3, 1)
"#;
        let of = |threads: usize| {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            vm.set_parallel_force_dispatch(threads > 1);
            let mut host = ParallelMockHost::new(7, threads);
            vm.run(&mut host, src, &RunOptions::abort()).unwrap();
            let call = "fails_late(X, b, first, out, at, d)";
            let failed = vm.run(&mut host, call, &RunOptions::abort()).unwrap_err();
            assert_eq!(vm.exec_counters().parallel_loops > 0, threads > 1);
            (vm, failed.to_string())
        };
        let (one, error) = of(1);
        for threads in [2, 4, 16] {
            let (many, same_error) = of(threads);
            assert_eq!(error, same_error);
            for name in ["first", "out", "d"] {
                let (expected, found) = (one.global(name).unwrap(), many.global(name).unwrap());
                assert_values_bit_identical(expected, found, name);
            }
        }
    }

    #[test]
    fn workers_run_translated_loops_with_the_same_numbers() {
        let of = |workers: Option<usize>| {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            vm.set_parallel_force_dispatch(workers.is_some());
            let mut host = ParallelMockHost::new(1, workers.unwrap_or(1));
            vm.run(&mut host, NESTED, &RunOptions::abort()).unwrap();
            let calls = "O = below(x); P = close(x); Q = held(x); cells(X, Y)";
            for _ in 0..2 {
                vm.run(&mut host, calls, &RunOptions::abort()).unwrap();
            }
            let values = ["O", "P", "Q", "Y"].map(|name| vm.global(name).unwrap().clone());
            (values, vm.exec_counters().parallel_loops)
        };
        let (alone, none) = of(None);
        assert_eq!(none, 0);
        for workers in [2, 5] {
            let (values, loops) = of(Some(workers));
            assert_eq!(loops, 8, "each loop, both times");
            for (value, alone) in values.iter().zip(&alone) {
                assert_values_bit_identical(alone, value, "one thread and more");
            }
        }
    }

    /// Loops whose first trips are cheap: threads take them if later trips are slow, and only then.
    #[test]
    fn threads_take_a_loop_whose_later_trips_are_slow() {
        const LATE: &str = r#"
real matrix late(real scalar n, real scalar from) {
    real matrix Y
    real scalar i, j
    Y = J(n, 60, 0)
    for (i = 1; i <= n; i++) {
        for (j = 1; j <= 60; j++) {
            if (i > from) Y[i, j] = invchi2(3, mod(i + j, 99) / 100 + .005) + invchi2(4, mod(i, 99) / 100 + .005)
            else Y[i, j] = i + j
        }
    }
    return(Y)
}
"#;
        crate::number_loops::tests::RUNS_TWICE.set(false);
        let of = |threads, call: &str| {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            let mut host = ParallelMockHost::new(1, threads);
            vm.run(&mut host, LATE, &RunOptions::abort()).unwrap();
            vm.run(&mut host, call, &RunOptions::abort()).unwrap();
            let loops = vm.exec_counters().parallel_loops;
            (vm.global("Y").unwrap().clone(), loops)
        };
        for (call, is_shared) in [
            ("Y = late(400, 90)", true),
            ("Y = late(400, 400)", false),
            // The same loop again: the first call had no later trips.
            ("Y = late(150, 150); Y = late(400, 90)", true),
        ] {
            // The trips are timed, and on a busy machine a cheap one takes long now and then. A
            // wrong rule decides wrongly each time.
            let (alone, _) = of(1, call);
            let decides_well = (0..50).any(|_| {
                let (values, loops) = of(4, call);
                assert_values_bit_identical(&alone, &values, call);
                (loops > 0) == is_shared
            });
            assert!(decides_well, "{call}");
        }
    }

    /// The same number gives the same loop on every machine.
    struct Nested(u64);

    impl Nested {
        fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
            self.0 = (self.0)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            from[(self.0 >> 33) as usize % from.len()]
        }

        fn value(&mut self) -> String {
            let one = &[
                "x[j]",
                "x[i]",
                "s",
                "t",
                "j",
                "i",
                "X[i, 2]",
                "X[j, 3]",
                "x[i] - x[j]",
                "r[2]",
                "n",
                "x[mod(j, 7) + 1]",
                "exp(-abs(x[j]))",
                "missing(x[j])",
                "max((x[j], .2))",
                ".5",
            ];
            let (a, b) = (self.pick(one), self.pick(one));
            let how = self.pick(&["+", "-", "*", "/", "+", "*"]);
            format!("({a}) {how} ({b})")
        }

        /// A statement of the inner loop.
        fn step(&mut self) -> String {
            let value = self.value();
            match self.pick(&[
                "sum", "sum", "sum", "if", "if", "set", "cell", "out", "far", "end",
            ]) {
                "sum" => format!("s = s + {value}"),
                "if" => format!(
                    "if (x[j] {} .3) s = s + {value}",
                    self.pick(&["<", ">", "!="])
                ),
                "set" => format!("t = {value}"),
                "cell" => format!("r[mod(j, 5) + 1] = {value}"),
                "out" => format!("M[i, mod(j, 4) + 1] = {value}"),
                "far" if self.pick(&["0", "0", "0", "1"]) == "1" => "t = x[i + j]".into(),
                "end" => "if (s > 40) break".into(),
                _ => "s = s * .75".into(),
            }
        }

        fn function(&mut self) -> String {
            let limit = self.pick(&["i", "n", "n", "12", "3", "cols(X)", "n - i"]);
            let steps: Vec<_> = (0..1 + self.0 % 3).map(|_| self.step()).collect();
            let more = self.value().replace("[j", "[i");
            let again = self.pick(&["", "", "for (j = 1; j <= 4; j++) t = t + r[j] / j\n"]);
            format!(
                "void f(x, X, y, M, z) {{
real scalar i, j, n, s, t
real rowvector r
n = rows(x)
for (i = 1; i <= n; i++) {{
s = 1
t = 0
j = 1
r = J(1, 5, i)
for (j = 1; j <= {limit}; j++) {{
{}
}}
{again}y[i] = s + t + r[3]
z = z + {}
}}
}}
",
                steps.join("\n"),
                more.replace("[j", "[i")
            )
        }
    }

    #[test]
    fn random_nested_loops_give_the_same_numbers_in_workers() {
        let setting = |name, or: u64| std::env::var(name).map_or(or, |n| n.parse().unwrap());
        let (first, count) = (setting("FIRST_LOOP", 0), setting("LOOPS", 200));
        let (mut dispatched, mut failed) = (0, 0);
        for number in first..first + count {
            let function = Nested(number.wrapping_mul(0x9E37_79B9_7F4A_7C15)).function();
            let of = |workers: Option<usize>| {
                let mut vm = MataVm::new();
                vm.set_collect_counters(true);
                vm.set_parallel_force_dispatch(workers.is_some());
                let mut host = ParallelMockHost::new(1, workers.unwrap_or(1));
                let data = "x = sin(1::40)\nx[17] = .b\nX = cos((1::40) * (1..5))\n\
                            y = J(40, 1, 0)\nM = J(40, 4, 0)\nz = 0\n";
                let setup = format!("{function}{data}");
                vm.run(&mut host, &setup, &RunOptions::abort()).unwrap();
                // Twice: the second call finds the translation.
                let ends = [0, 1].map(|_| {
                    vm.run(&mut host, "f(x, X, y, M, z)", &RunOptions::abort())
                        .map_err(|e| e.stata_rc())
                        .err()
                });
                let values = ["y", "M", "z"].map(|name| vm.global(name).unwrap().clone());
                (ends, values, vm.exec_counters().parallel_loops)
            };
            let (ends, values, _) = of(None);
            let (worker_ends, worker_values, loops) = of(Some(3));
            assert_eq!(ends, worker_ends, "{function}");
            for (alone, value) in values.iter().zip(&worker_values) {
                assert_values_bit_identical(alone, value, &function);
            }
            dispatched += loops;
            failed += u64::from(ends[0].is_some());
        }
        println!("ran in workers, ended with an error: [{dispatched}, {failed}]");
        assert!(dispatched > count, "only {dispatched} loops ran in workers");
    }

    #[test]
    fn loops_that_write_cells_stay_on_one_thread() {
        crate::number_loops::tests::RUNS_TWICE.set(false);
        // The pilot measures time, so on a busy host a loop can look slower than it is.
        let attempt = || {
            let mut vm = MataVm::new();
            vm.set_collect_counters(true);
            let mut host = ParallelMockHost::new(1, 4);
            let mut run = |src: &str| {
                vm.run(&mut host, src, &RunOptions::abort()).unwrap();
                vm.exec_counters().parallel_loops
            };
            run(NESTED);
            // Again, because a loop remembers what was found out
            run("cells(X, Y); cells(X, Y)") == 0
        };
        assert!((0..20).any(|_| attempt()), "loops stay on one thread");
    }
}
