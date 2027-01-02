//! 100% safe, 100% bit-identical (`to_bits()`) `pulp` SIMD kernels and `MissingState::None` fast
//! paths for native x86-64/ARM64 and Browser WASM `+simd128`.
//!
//! Numerical parity invariants (`docs/adr/2026-12-12-mata-numerical-parity-contract.md`):
//! - Zero `unsafe` code (`#[forbid(unsafe_code)]` enforced on module declaration).
//! - Zero floating-point reassociation (no horizontal SIMD sum reductions; every dot product,
//!   `matmul`, `cross`, `colsum`, `rowsum`, `sum`, and `mean` accumulates in exact left-to-right /
//!   top-to-bottom order starting from `+0.0`).
//! - Zero FMA across separate operations (always `simd.add_f64s(acc, simd.mul_f64s(a, b))`, never
//!   `mul_add_f64s`).
//! - Every arithmetic output lane checks `|v| <= MAX_MATA_DOUBLE`, maps out-of-range/NaN/±Inf to
//!   [`MataReal::MISSING`], and certifies exact [`crate::value::MissingState`] on the resulting
//!   [`RealMatrix`].
//! - All allocations are fallible (`r(3900)` on OOM) via [`alloc_filled`] / [`RealMatrixBuilder`].

use std::sync::OnceLock;

use pulp::{Arch, Simd, WithSimd};

use crate::error::MataResult;
use crate::linalg::{CrossSide, QuadSum};
use crate::scratch_pool::ScratchPool;
use crate::value::{
    ComplexMatrix, MAX_MATA_DOUBLE, MataComplex, MataReal, Matrix, RealMatrix, RealMatrixBuilder,
    alloc_elements, alloc_filled,
};
use crate::vm::colon_shape;

/// Output buffer for a kernel that writes every one of its `rows * cols` cells.
#[inline]
fn take_overwritten_reals(
    scratch: Option<&mut ScratchPool>,
    rows: usize,
    cols: usize,
) -> MataResult<Vec<MataReal>> {
    match scratch {
        Some(pool) => pool.take_overwritten_reals(rows, cols),
        None => alloc_filled(rows, cols, MataReal::ZERO),
    }
}

#[inline]
fn take_empty_reals(
    scratch: Option<&mut ScratchPool>,
    rows: usize,
    cols: usize,
) -> MataResult<Vec<MataReal>> {
    match scratch {
        Some(pool) => pool.take_reals(rows, cols).map(|(v, _)| v),
        None => alloc_elements::<MataReal>(rows, cols),
    }
}

const MISSING_F64: f64 = MataReal::MISSING.to_stata_double();
/// Stack row accumulator capacity (256 × 8 B = 2 KiB), covering `#25 sdid` (`m = 104..112`) and
/// `community_11_sdid` (`m = 19..33`) with zero intermediate `Vec<f64>` allocation.
const STACK_ACC_CAP: usize = 256;

#[inline(always)]
fn arch() -> Arch {
    static ARCH: OnceLock<Arch> = OnceLock::new();
    *ARCH.get_or_init(Arch::new)
}

#[inline(always)]
fn mask_has_any_false<S: Simd>(simd: S, all_ok: S::m64s) -> bool {
    // Called once after the SIMD loop finishes. Using `select_f64s` into `S::f64s` avoids
    // `pulp`'s `S::M64_LANES` pitfall (where `size_of::<m64s>() < size_of::<m64>()` yields `0`
    // on `pulp::Scalar` and AVX-512) and is 100% portable across every `Simd` backend.
    let flags = simd.select_f64s(all_ok, simd.splat_f64s(0.0), simd.splat_f64s(1.0));
    let lanes: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&flags));
    lanes.iter().any(|&x| x != 0.0)
}

#[inline(always)]
fn canonicalize_vec<S: Simd>(
    simd: S,
    v: S::f64s,
    max_v: S::f64s,
    miss_v: S::f64s,
    all_ok: &mut S::m64s,
) -> S::f64s {
    let ok = simd.less_than_or_equal_f64s(simd.abs_f64s(v), max_v);
    *all_ok = simd.and_m64s(*all_ok, ok);
    simd.select_f64s(ok, v, miss_v)
}

#[inline(always)]
fn canonicalize_f64_into_reals<S: Simd>(simd: S, src: &[f64], dst: &mut [MataReal]) -> bool {
    debug_assert_eq!(src.len(), dst.len());
    let (src_chunks, src_tail) = S::as_simd_f64s(src);
    let (dst_prefix, dst_tail) = dst.split_at_mut(src_chunks.len() * S::F64_LANES);
    let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
    let miss_v = simd.splat_f64s(MISSING_F64);
    let zero_v = simd.splat_f64s(0.0);
    let mut all_ok = simd.equal_f64s(zero_v, zero_v);

    for (&v, dst_chunk) in src_chunks
        .iter()
        .zip(dst_prefix.chunks_exact_mut(S::F64_LANES))
    {
        let out_v = canonicalize_vec(simd, v, max_v, miss_v, &mut all_ok);
        RealMatrix::write_canonical_lanes(
            dst_chunk,
            bytemuck::cast_slice(core::slice::from_ref(&out_v)),
        );
    }

    let mut has_missing = mask_has_any_false(simd, all_ok);
    for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
        let cell = MataReal::new(s);
        if cell.is_missing() {
            has_missing = true;
        }
        *d = cell;
    }
    has_missing
}

#[inline(always)]
fn axpy_row<S: Simd>(simd: S, acc: &mut [f64], scalar: f64, rhs: &[f64]) {
    debug_assert_eq!(acc.len(), rhs.len());
    let (acc_chunks, acc_tail) = S::as_mut_simd_f64s(acc);
    let (rhs_chunks, rhs_tail) = S::as_simd_f64s(rhs);
    let sv = simd.splat_f64s(scalar);
    for (o, &r) in acc_chunks.iter_mut().zip(rhs_chunks) {
        // Explicit separate mul + add (NO FMA) for 100% bit-identity across all ISAs.
        *o = simd.add_f64s(*o, simd.mul_f64s(sv, r));
    }
    for (o, &r) in acc_tail.iter_mut().zip(rhs_tail) {
        *o += scalar * r;
    }
}

#[inline(always)]
fn add_row_into<S: Simd>(simd: S, acc: &mut [f64], rhs: &[f64]) {
    debug_assert_eq!(acc.len(), rhs.len());
    let (acc_chunks, acc_tail) = S::as_mut_simd_f64s(acc);
    let (rhs_chunks, rhs_tail) = S::as_simd_f64s(rhs);
    for (o, &r) in acc_chunks.iter_mut().zip(rhs_chunks) {
        *o = simd.add_f64s(*o, r);
    }
    for (o, &r) in acc_tail.iter_mut().zip(rhs_tail) {
        *o += r;
    }
}

/// Bit-exact 5-op SIMD Neumaier compensated addition matching [`crate::linalg::QuadSum::add`]
/// lane-by-lane across every ISA (`Scalar`, SSE2, AVX2, AVX-512, NEON, WASM `+simd128`), with zero
/// FMA and exact IEEE-754 ordered `>=` semantics for `NaN`/`Inf`/`-0.0`.
#[inline(always)]
fn quad_add_vec<S: Simd>(simd: S, sum: S::f64s, comp: S::f64s, x: S::f64s) -> (S::f64s, S::f64s) {
    let t = simd.add_f64s(sum, x);
    let ge = simd.greater_than_or_equal_f64s(simd.abs_f64s(sum), simd.abs_f64s(x));
    let c_ge = simd.add_f64s(simd.sub_f64s(sum, t), x);
    let c_lt = simd.add_f64s(simd.sub_f64s(x, t), sum);
    let new_comp = simd.add_f64s(comp, simd.select_f64s(ge, c_ge, c_lt));
    (t, new_comp)
}

#[inline(always)]
fn quad_add_scalar(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

#[inline(always)]
fn quad_add_row_into<S: Simd>(simd: S, sum: &mut [f64], comp: &mut [f64], rhs: &[f64]) {
    debug_assert_eq!(sum.len(), rhs.len());
    debug_assert_eq!(comp.len(), rhs.len());
    let (sum_chunks, sum_tail) = S::as_mut_simd_f64s(sum);
    let (comp_chunks, comp_tail) = S::as_mut_simd_f64s(comp);
    let (rhs_chunks, rhs_tail) = S::as_simd_f64s(rhs);
    for ((s, c), &r) in sum_chunks
        .iter_mut()
        .zip(comp_chunks.iter_mut())
        .zip(rhs_chunks)
    {
        let (ns, nc) = quad_add_vec(simd, *s, *c, r);
        *s = ns;
        *c = nc;
    }
    for ((s, c), &r) in sum_tail.iter_mut().zip(comp_tail.iter_mut()).zip(rhs_tail) {
        quad_add_scalar(s, c, r);
    }
}

#[inline(always)]
fn quad_axpy_row<S: Simd>(simd: S, sum: &mut [f64], comp: &mut [f64], scalar: f64, rhs: &[f64]) {
    debug_assert_eq!(sum.len(), rhs.len());
    debug_assert_eq!(comp.len(), rhs.len());
    let (sum_chunks, sum_tail) = S::as_mut_simd_f64s(sum);
    let (comp_chunks, comp_tail) = S::as_mut_simd_f64s(comp);
    let (rhs_chunks, rhs_tail) = S::as_simd_f64s(rhs);
    let sv = simd.splat_f64s(scalar);
    for ((s, c), &r) in sum_chunks
        .iter_mut()
        .zip(comp_chunks.iter_mut())
        .zip(rhs_chunks)
    {
        // Explicit separate mul + Neumaier add (NO FMA) for 100% bit-identity across all ISAs.
        let prod = simd.mul_f64s(sv, r);
        let (ns, nc) = quad_add_vec(simd, *s, *c, prod);
        *s = ns;
        *c = nc;
    }
    for ((s, c), &r) in sum_tail.iter_mut().zip(comp_tail.iter_mut()).zip(rhs_tail) {
        quad_add_scalar(s, c, scalar * r);
    }
}

// ---------------------------------------------------------------------------------------------
// 1. SIMD `has_missing()` scan (`abs(x) <= MAX_MATA_DOUBLE`)
// ---------------------------------------------------------------------------------------------

struct HasMissingOp<'a>(&'a [f64]);

impl WithSimd for HasMissingOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let (chunks, tail) = S::as_simd_f64s(self.0);
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let zero_v = simd.splat_f64s(0.0);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        for &c in chunks {
            all_ok = simd.and_m64s(
                all_ok,
                simd.less_than_or_equal_f64s(simd.abs_f64s(c), max_v),
            );
        }
        if mask_has_any_false(simd, all_ok) {
            return true;
        }
        !tail.iter().all(|&x| x.abs() <= MAX_MATA_DOUBLE)
    }
}

/// SIMD check for whether any element of `slice` is missing (`|x| > MAX_MATA_DOUBLE` or NaN/±Inf).
#[inline]
pub(crate) fn slice_has_missing(slice: &[MataReal]) -> bool {
    if slice.len() < 4 {
        return !slice
            .iter()
            .all(|x| x.to_stata_double().abs() <= MAX_MATA_DOUBLE);
    }
    arch().dispatch(HasMissingOp(RealMatrix::raw_slice_as_f64(slice)))
}

// ---------------------------------------------------------------------------------------------
// 2. Elementwise binary ops (`+`, `-`, `:*`, `:/`) & all 7 broadcast layouts
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

const BINOP_ADD: u8 = 0;
const BINOP_SUB: u8 = 1;
const BINOP_MUL: u8 = 2;
const BINOP_DIV: u8 = 3;

#[inline(always)]
fn apply_binop_vec_const<S: Simd, const OP: u8>(simd: S, a: S::f64s, b: S::f64s) -> S::f64s {
    match OP {
        BINOP_ADD => simd.add_f64s(a, b),
        BINOP_SUB => simd.sub_f64s(a, b),
        BINOP_MUL => simd.mul_f64s(a, b),
        _ => simd.div_f64s(a, b),
    }
}

#[inline(always)]
fn apply_binop_scalar_const<const OP: u8>(a: f64, b: f64) -> f64 {
    match OP {
        BINOP_ADD => a + b,
        BINOP_SUB => a - b,
        BINOP_MUL => a * b,
        // For any finite `a` and `b == ±0.0`, `a / b` is ±Inf or NaN, which `MataReal::new`
        // canonicalizes to `MataReal::MISSING` identically to `if b == 0.0 { f64::NAN } else { a / b }`.
        _ => a / b,
    }
}

#[inline(always)]
fn apply_binop_vec<S: Simd>(simd: S, op: SimdBinOp, a: S::f64s, b: S::f64s) -> S::f64s {
    match op {
        SimdBinOp::Add => simd.add_f64s(a, b),
        SimdBinOp::Sub => simd.sub_f64s(a, b),
        SimdBinOp::Mul => simd.mul_f64s(a, b),
        SimdBinOp::Div => simd.div_f64s(a, b),
    }
}

#[inline(always)]
fn apply_binop_scalar(op: SimdBinOp, a: f64, b: f64) -> f64 {
    match op {
        SimdBinOp::Add => a + b,
        SimdBinOp::Sub => a - b,
        SimdBinOp::Mul => a * b,
        SimdBinOp::Div => a / b,
    }
}

#[inline(always)]
fn binop_slice_slice<S: Simd, const OP: u8>(
    simd: S,
    a: &[f64],
    b: &[f64],
    dst: &mut [MataReal],
    all_ok: &mut S::m64s,
    tail_missing: &mut bool,
) {
    let (a_chunks, a_tail) = S::as_simd_f64s(a);
    let (b_chunks, b_tail) = S::as_simd_f64s(b);
    let (dst_prefix, dst_tail) = dst.split_at_mut(a_chunks.len() * S::F64_LANES);
    let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
    let miss_v = simd.splat_f64s(MISSING_F64);

    for ((&av, &bv), dst_chunk) in a_chunks
        .iter()
        .zip(b_chunks)
        .zip(dst_prefix.chunks_exact_mut(S::F64_LANES))
    {
        let res = apply_binop_vec_const::<S, OP>(simd, av, bv);
        let out_v = canonicalize_vec(simd, res, max_v, miss_v, all_ok);
        RealMatrix::write_canonical_lanes(
            dst_chunk,
            bytemuck::cast_slice(core::slice::from_ref(&out_v)),
        );
    }

    for ((&as_, &bs_), d) in a_tail.iter().zip(b_tail).zip(dst_tail) {
        let cell = MataReal::new(apply_binop_scalar_const::<OP>(as_, bs_));
        if cell.is_missing() {
            *tail_missing = true;
        }
        *d = cell;
    }
}

#[derive(Clone, Copy)]
enum ScalarSide {
    Lhs(f64),
    Rhs(f64),
}

#[inline(always)]
fn binop_scalar_slice<S: Simd, const OP: u8>(
    simd: S,
    scalar: ScalarSide,
    vec: &[f64],
    dst: &mut [MataReal],
    all_ok: &mut S::m64s,
    tail_missing: &mut bool,
) {
    let (v_chunks, v_tail) = S::as_simd_f64s(vec);
    let (dst_prefix, dst_tail) = dst.split_at_mut(v_chunks.len() * S::F64_LANES);
    let (s_val, scalar_on_lhs) = match scalar {
        ScalarSide::Lhs(v) => (v, true),
        ScalarSide::Rhs(v) => (v, false),
    };
    let sv = simd.splat_f64s(s_val);
    let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
    let miss_v = simd.splat_f64s(MISSING_F64);

    for (&vv, dst_chunk) in v_chunks
        .iter()
        .zip(dst_prefix.chunks_exact_mut(S::F64_LANES))
    {
        let res = if scalar_on_lhs {
            apply_binop_vec_const::<S, OP>(simd, sv, vv)
        } else {
            apply_binop_vec_const::<S, OP>(simd, vv, sv)
        };
        let out_v = canonicalize_vec(simd, res, max_v, miss_v, all_ok);
        RealMatrix::write_canonical_lanes(
            dst_chunk,
            bytemuck::cast_slice(core::slice::from_ref(&out_v)),
        );
    }

    for (&vs, d) in v_tail.iter().zip(dst_tail) {
        let res = if scalar_on_lhs {
            apply_binop_scalar_const::<OP>(s_val, vs)
        } else {
            apply_binop_scalar_const::<OP>(vs, s_val)
        };
        let cell = MataReal::new(res);
        if cell.is_missing() {
            *tail_missing = true;
        }
        *d = cell;
    }
}

#[inline(always)]
fn binop_in_place_same_op<S: Simd, const OP: u8>(
    simd: S,
    dst: &mut [MataReal],
    other: &[f64],
    other_on_lhs: bool,
) -> bool {
    let (other_chunks, other_tail) = S::as_simd_f64s(other);
    let (dst_prefix, dst_tail) = dst.split_at_mut(other_chunks.len() * S::F64_LANES);
    let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
    let miss_v = simd.splat_f64s(MISSING_F64);
    let zero_v = simd.splat_f64s(0.0);
    let mut all_ok = simd.equal_f64s(zero_v, zero_v);

    for (dst_chunk, &ov) in dst_prefix
        .chunks_exact_mut(S::F64_LANES)
        .zip(other_chunks.iter())
    {
        let dv = S::as_simd_f64s(RealMatrix::raw_slice_as_f64(dst_chunk)).0[0];
        let res = if other_on_lhs {
            apply_binop_vec_const::<S, OP>(simd, ov, dv)
        } else {
            apply_binop_vec_const::<S, OP>(simd, dv, ov)
        };
        let out_v = canonicalize_vec(simd, res, max_v, miss_v, &mut all_ok);
        RealMatrix::write_canonical_lanes(
            dst_chunk,
            bytemuck::cast_slice(core::slice::from_ref(&out_v)),
        );
    }

    let mut has_missing = mask_has_any_false(simd, all_ok);
    for (d, &os) in dst_tail.iter_mut().zip(other_tail) {
        let ds = d.to_stata_double();
        let res = if other_on_lhs {
            apply_binop_scalar_const::<OP>(os, ds)
        } else {
            apply_binop_scalar_const::<OP>(ds, os)
        };
        let cell = MataReal::new(res);
        if cell.is_missing() {
            has_missing = true;
        }
        *d = cell;
    }
    has_missing
}

struct BinOpInPlaceSame<'a> {
    op: SimdBinOp,
    dst: &'a mut [MataReal],
    other: &'a [f64],
    /// When `false`: `dst[i] = op(dst[i], other[i])`.
    /// When `true`: `dst[i] = op(other[i], dst[i])` (reusing uniquely-owned RHS storage when LHS is shared).
    other_on_lhs: bool,
}

impl WithSimd for BinOpInPlaceSame<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        match self.op {
            SimdBinOp::Add => binop_in_place_same_op::<S, BINOP_ADD>(
                simd,
                self.dst,
                self.other,
                self.other_on_lhs,
            ),
            SimdBinOp::Sub => binop_in_place_same_op::<S, BINOP_SUB>(
                simd,
                self.dst,
                self.other,
                self.other_on_lhs,
            ),
            SimdBinOp::Mul => binop_in_place_same_op::<S, BINOP_MUL>(
                simd,
                self.dst,
                self.other,
                self.other_on_lhs,
            ),
            SimdBinOp::Div => binop_in_place_same_op::<S, BINOP_DIV>(
                simd,
                self.dst,
                self.other,
                self.other_on_lhs,
            ),
        }
    }
}

#[inline(always)]
fn binop_in_place_scalar_op<S: Simd, const OP: u8>(
    simd: S,
    dst: &mut [MataReal],
    scalar: f64,
    scalar_on_lhs: bool,
) -> bool {
    let full_chunks = dst.len() / S::F64_LANES;
    let (dst_prefix, dst_tail) = dst.split_at_mut(full_chunks * S::F64_LANES);
    let sv = simd.splat_f64s(scalar);
    let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
    let miss_v = simd.splat_f64s(MISSING_F64);
    let zero_v = simd.splat_f64s(0.0);
    let mut all_ok = simd.equal_f64s(zero_v, zero_v);

    for dst_chunk in dst_prefix.chunks_exact_mut(S::F64_LANES) {
        let vv = S::as_simd_f64s(RealMatrix::raw_slice_as_f64(dst_chunk)).0[0];
        let res = if scalar_on_lhs {
            apply_binop_vec_const::<S, OP>(simd, sv, vv)
        } else {
            apply_binop_vec_const::<S, OP>(simd, vv, sv)
        };
        let out_v = canonicalize_vec(simd, res, max_v, miss_v, &mut all_ok);
        RealMatrix::write_canonical_lanes(
            dst_chunk,
            bytemuck::cast_slice(core::slice::from_ref(&out_v)),
        );
    }

    let mut has_missing = mask_has_any_false(simd, all_ok);
    for d in dst_tail {
        let res = if scalar_on_lhs {
            apply_binop_scalar_const::<OP>(scalar, d.to_stata_double())
        } else {
            apply_binop_scalar_const::<OP>(d.to_stata_double(), scalar)
        };
        let cell = MataReal::new(res);
        if cell.is_missing() {
            has_missing = true;
        }
        *d = cell;
    }
    has_missing
}

struct BinOpInPlaceScalar<'a> {
    op: SimdBinOp,
    dst: &'a mut [MataReal],
    scalar: f64,
    scalar_on_lhs: bool,
}

impl WithSimd for BinOpInPlaceScalar<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        match self.op {
            SimdBinOp::Add => binop_in_place_scalar_op::<S, BINOP_ADD>(
                simd,
                self.dst,
                self.scalar,
                self.scalar_on_lhs,
            ),
            SimdBinOp::Sub => binop_in_place_scalar_op::<S, BINOP_SUB>(
                simd,
                self.dst,
                self.scalar,
                self.scalar_on_lhs,
            ),
            SimdBinOp::Mul => binop_in_place_scalar_op::<S, BINOP_MUL>(
                simd,
                self.dst,
                self.scalar,
                self.scalar_on_lhs,
            ),
            SimdBinOp::Div => binop_in_place_scalar_op::<S, BINOP_DIV>(
                simd,
                self.dst,
                self.scalar,
                self.scalar_on_lhs,
            ),
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn binop_out_op<S: Simd, const OP: u8>(
    simd: S,
    sa: (usize, usize),
    sb: (usize, usize),
    cols: usize,
    a: &[f64],
    b: &[f64],
    out: &mut [MataReal],
) -> bool {
    let zero_v = simd.splat_f64s(0.0);
    let mut all_ok = simd.equal_f64s(zero_v, zero_v);
    let mut tail_missing = false;

    if sa == sb {
        binop_slice_slice::<S, OP>(simd, a, b, out, &mut all_ok, &mut tail_missing);
    } else if sa == (1, 1) {
        binop_scalar_slice::<S, OP>(
            simd,
            ScalarSide::Lhs(a[0]),
            b,
            out,
            &mut all_ok,
            &mut tail_missing,
        );
    } else if sb == (1, 1) {
        binop_scalar_slice::<S, OP>(
            simd,
            ScalarSide::Rhs(b[0]),
            a,
            out,
            &mut all_ok,
            &mut tail_missing,
        );
    } else if sa.0 == 1 {
        debug_assert_eq!(
            sa.1, cols,
            "row×col outer broadcast excluded by colon_shape"
        );
        for (out_row, b_row) in out.chunks_exact_mut(cols).zip(b.chunks_exact(cols)) {
            binop_slice_slice::<S, OP>(simd, a, b_row, out_row, &mut all_ok, &mut tail_missing);
        }
    } else if sb.0 == 1 {
        debug_assert_eq!(
            sb.1, cols,
            "row×col outer broadcast excluded by colon_shape"
        );
        for (out_row, a_row) in out.chunks_exact_mut(cols).zip(a.chunks_exact(cols)) {
            binop_slice_slice::<S, OP>(simd, a_row, b, out_row, &mut all_ok, &mut tail_missing);
        }
    } else if sa.1 == 1 {
        debug_assert_eq!(sb.1, cols);
        for ((out_row, &av), b_row) in out.chunks_exact_mut(cols).zip(a).zip(b.chunks_exact(cols)) {
            binop_scalar_slice::<S, OP>(
                simd,
                ScalarSide::Lhs(av),
                b_row,
                out_row,
                &mut all_ok,
                &mut tail_missing,
            );
        }
    } else {
        debug_assert_eq!(sb.1, 1);
        debug_assert_eq!(sa.1, cols);
        for ((out_row, a_row), &bv) in out.chunks_exact_mut(cols).zip(a.chunks_exact(cols)).zip(b) {
            binop_scalar_slice::<S, OP>(
                simd,
                ScalarSide::Rhs(bv),
                a_row,
                out_row,
                &mut all_ok,
                &mut tail_missing,
            );
        }
    }

    tail_missing || mask_has_any_false(simd, all_ok)
}

struct BinOpOut<'a> {
    op: SimdBinOp,
    sa: (usize, usize),
    sb: (usize, usize),
    cols: usize,
    a: &'a [f64],
    b: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for BinOpOut<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        match self.op {
            SimdBinOp::Add => binop_out_op::<S, BINOP_ADD>(
                simd, self.sa, self.sb, self.cols, self.a, self.b, self.out,
            ),
            SimdBinOp::Sub => binop_out_op::<S, BINOP_SUB>(
                simd, self.sa, self.sb, self.cols, self.a, self.b, self.out,
            ),
            SimdBinOp::Mul => binop_out_op::<S, BINOP_MUL>(
                simd, self.sa, self.sb, self.cols, self.a, self.b, self.out,
            ),
            SimdBinOp::Div => binop_out_op::<S, BINOP_DIV>(
                simd, self.sa, self.sb, self.cols, self.a, self.b, self.out,
            ),
        }
    }
}

/// SIMD elementwise binary op on two missing-free [`RealMatrix`] values, reusing uniquely owned
/// storage in place when shapes permit (`sa == sb` on either `a` or `b`, `sb == (1,1)` on `a`, or
/// `sa == (1,1)` on `b`), with optional [`ScratchPool`] recycling for non-reused outputs/operands.
///
/// Returns `(result, used_simd, reused_in_place)` where `reused_in_place` is `Some(true)` on
/// zero-allocation CoW reuse, `Some(false)` when a fresh/pooled dense output matrix was written,
/// and `None` for scalar/empty results.
pub(crate) fn elementwise_binop_owned_tracked_with_scratch(
    mut a: RealMatrix,
    mut b: RealMatrix,
    op: SimdBinOp,
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<(RealMatrix, bool, Option<bool>)> {
    debug_assert!(!a.has_missing() && !b.has_missing());
    let sa = a.shape();
    let sb = b.shape();
    let (rows, cols) = colon_shape(sa, sb)?;
    if rows == 0 || cols == 0 {
        return Ok((Matrix::empty(rows, cols)?, false, None));
    }
    if rows == 1 && cols == 1 {
        let av = a.as_slice()[0].to_stata_double();
        let bv = b.as_slice()[0].to_stata_double();
        return Ok((
            Matrix::scalar(MataReal::new(apply_binop_scalar(op, av, bv))),
            false,
            None,
        ));
    }

    // Try zero-alloc in-place SIMD mutation on uniquely owned buffers.
    if sa == sb {
        if let Some(bf) = b.as_finite_f64_slice()
            && a.try_mutate_in_place_certified(|dst| {
                arch().dispatch(BinOpInPlaceSame {
                    op,
                    dst,
                    other: bf,
                    other_on_lhs: false,
                })
            })
        {
            if let Some(pool) = scratch {
                pool.recycle_real_matrix(b);
            }
            return Ok((a, true, Some(true)));
        }
        if let Some(af) = a.as_finite_f64_slice()
            && b.try_mutate_in_place_certified(|dst| {
                arch().dispatch(BinOpInPlaceSame {
                    op,
                    dst,
                    other: af,
                    other_on_lhs: true,
                })
            })
        {
            if let Some(pool) = scratch {
                pool.recycle_real_matrix(a);
            }
            return Ok((b, true, Some(true)));
        }
    } else if sb == (1, 1) {
        let bv = b.as_slice()[0].to_stata_double();
        if a.try_mutate_in_place_certified(|dst| {
            arch().dispatch(BinOpInPlaceScalar {
                op,
                dst,
                scalar: bv,
                scalar_on_lhs: false,
            })
        }) {
            return Ok((a, true, Some(true)));
        }
    } else if sa == (1, 1) {
        let av = a.as_slice()[0].to_stata_double();
        if b.try_mutate_in_place_certified(|dst| {
            arch().dispatch(BinOpInPlaceScalar {
                op,
                dst,
                scalar: av,
                scalar_on_lhs: true,
            })
        }) {
            return Ok((b, true, Some(true)));
        }
    }

    let (out, used_simd) = elementwise_binop_ref_with_scratch(&a, &b, op, scratch.as_deref_mut())?;
    if let Some(pool) = scratch {
        pool.recycle_real_matrix(a);
        pool.recycle_real_matrix(b);
    }
    Ok((out, used_simd, Some(false)))
}

/// SIMD elementwise binary op on two borrowed missing-free [`RealMatrix`] values across all 7
/// colon-broadcast layouts, with optional [`ScratchPool`] output buffer reuse.
///
/// Returns `(result, used_simd)` where `used_simd` is `true` iff a `pulp` SIMD dispatch executed.
pub(crate) fn elementwise_binop_ref_with_scratch(
    a: &RealMatrix,
    b: &RealMatrix,
    op: SimdBinOp,
    scratch: Option<&mut ScratchPool>,
) -> MataResult<(RealMatrix, bool)> {
    debug_assert!(!a.has_missing() && !b.has_missing());
    let sa = a.shape();
    let sb = b.shape();
    let (rows, cols) = colon_shape(sa, sb)?;
    if rows == 0 || cols == 0 {
        return Ok((Matrix::empty(rows, cols)?, false));
    }
    if rows == 1 && cols == 1 {
        let av = a.as_slice()[0].to_stata_double();
        let bv = b.as_slice()[0].to_stata_double();
        return Ok((
            Matrix::scalar(MataReal::new(apply_binop_scalar(op, av, bv))),
            false,
        ));
    }
    let af = a
        .as_finite_f64_slice()
        .expect("elementwise_binop_ref requires missing-free lhs");
    let bf = b
        .as_finite_f64_slice()
        .expect("elementwise_binop_ref requires missing-free rhs");
    let mut out = take_overwritten_reals(scratch, rows, cols)?;
    let has_missing = arch().dispatch(BinOpOut {
        op,
        sa,
        sb,
        cols,
        a: af,
        b: bf,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(rows, cols, out, has_missing)?,
        true,
    ))
}

// ---------------------------------------------------------------------------------------------
// 3. Elementwise unary SIMD (`-x`, `abs(x)`, `sqrt(x)`)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdUnaryOp {
    Neg,
    Abs,
    Sqrt,
}

#[inline(always)]
fn apply_unary_vec<S: Simd>(simd: S, op: SimdUnaryOp, v: S::f64s) -> S::f64s {
    match op {
        SimdUnaryOp::Neg => simd.neg_f64s(v),
        SimdUnaryOp::Abs => simd.abs_f64s(v),
        SimdUnaryOp::Sqrt => simd.sqrt_f64s(v),
    }
}

#[inline(always)]
fn apply_unary_scalar(op: SimdUnaryOp, x: f64) -> f64 {
    match op {
        SimdUnaryOp::Neg => -x,
        SimdUnaryOp::Abs => x.abs(),
        SimdUnaryOp::Sqrt => x.sqrt(),
    }
}

struct UnaryInPlace<'a> {
    op: SimdUnaryOp,
    dst: &'a mut [MataReal],
}

impl WithSimd for UnaryInPlace<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let full_chunks = self.dst.len() / S::F64_LANES;
        let (dst_prefix, dst_tail) = self.dst.split_at_mut(full_chunks * S::F64_LANES);
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let zero_v = simd.splat_f64s(0.0);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        let needs_check = matches!(self.op, SimdUnaryOp::Sqrt);

        for dst_chunk in dst_prefix.chunks_exact_mut(S::F64_LANES) {
            let vv = S::as_simd_f64s(RealMatrix::raw_slice_as_f64(dst_chunk)).0[0];
            let res = apply_unary_vec(simd, self.op, vv);
            let out_v = if needs_check {
                canonicalize_vec(simd, res, max_v, miss_v, &mut all_ok)
            } else {
                res
            };
            RealMatrix::write_canonical_lanes(
                dst_chunk,
                bytemuck::cast_slice(core::slice::from_ref(&out_v)),
            );
        }

        let mut has_missing = needs_check && mask_has_any_false(simd, all_ok);
        for d in dst_tail {
            let cell = MataReal::new(apply_unary_scalar(self.op, d.to_stata_double()));
            if cell.is_missing() {
                has_missing = true;
            }
            *d = cell;
        }
        has_missing
    }
}

struct UnaryOut<'a> {
    op: SimdUnaryOp,
    src: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for UnaryOut<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let (src_chunks, src_tail) = S::as_simd_f64s(self.src);
        let (dst_prefix, dst_tail) = self.out.split_at_mut(src_chunks.len() * S::F64_LANES);
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let zero_v = simd.splat_f64s(0.0);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        let needs_check = matches!(self.op, SimdUnaryOp::Sqrt);

        for (&vv, dst_chunk) in src_chunks
            .iter()
            .zip(dst_prefix.chunks_exact_mut(S::F64_LANES))
        {
            let res = apply_unary_vec(simd, self.op, vv);
            let out_v = if needs_check {
                canonicalize_vec(simd, res, max_v, miss_v, &mut all_ok)
            } else {
                res
            };
            RealMatrix::write_canonical_lanes(
                dst_chunk,
                bytemuck::cast_slice(core::slice::from_ref(&out_v)),
            );
        }

        let mut has_missing = needs_check && mask_has_any_false(simd, all_ok);
        for (&s, d) in src_tail.iter().zip(dst_tail) {
            let cell = MataReal::new(apply_unary_scalar(self.op, s));
            if cell.is_missing() {
                has_missing = true;
            }
            *d = cell;
        }
        has_missing
    }
}

pub(crate) fn unary_simd_owned_tracked(
    mut x: RealMatrix,
    op: SimdUnaryOp,
) -> MataResult<(RealMatrix, bool, Option<bool>)> {
    debug_assert!(!x.has_missing());
    let (rows, cols) = x.shape();
    if rows == 0 || cols == 0 {
        return Ok((x, false, None));
    }
    if rows == 1 && cols == 1 {
        let v = x.as_slice()[0].to_stata_double();
        return Ok((
            Matrix::scalar(MataReal::new(apply_unary_scalar(op, v))),
            false,
            None,
        ));
    }
    if x.try_mutate_in_place_certified(|dst| arch().dispatch(UnaryInPlace { op, dst })) {
        return Ok((x, true, Some(true)));
    }
    let (out, used_simd) = unary_simd_ref(&x, op)?;
    Ok((out, used_simd, Some(false)))
}

pub(crate) fn unary_simd_owned(x: RealMatrix, op: SimdUnaryOp) -> MataResult<(RealMatrix, bool)> {
    let (out, used_simd, _) = unary_simd_owned_tracked(x, op)?;
    Ok((out, used_simd))
}

pub(crate) fn unary_simd_ref(x: &RealMatrix, op: SimdUnaryOp) -> MataResult<(RealMatrix, bool)> {
    debug_assert!(!x.has_missing());
    let (rows, cols) = x.shape();
    if rows == 0 || cols == 0 {
        return Ok((Matrix::empty(rows, cols)?, false));
    }
    if rows == 1 && cols == 1 {
        let v = x.as_slice()[0].to_stata_double();
        return Ok((
            Matrix::scalar(MataReal::new(apply_unary_scalar(op, v))),
            false,
        ));
    }
    let xf = x
        .as_finite_f64_slice()
        .expect("unary_simd_ref requires missing-free input");
    let mut out = alloc_filled(rows, cols, MataReal::ZERO)?;
    let has_missing = arch().dispatch(UnaryOut {
        op,
        src: xf,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(rows, cols, out, has_missing)?,
        true,
    ))
}

// ---------------------------------------------------------------------------------------------
// 4. SIMD `colon_compare` (`:==`, `:!=`, `:<`, `:<=`, `:>`, `:>=`) — works with OR without missings
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdCmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[inline(always)]
fn apply_cmp_vec<S: Simd>(simd: S, op: SimdCmpOp, a: S::f64s, b: S::f64s) -> S::m64s {
    match op {
        SimdCmpOp::Eq => simd.equal_f64s(a, b),
        // Sound because `MataReal` never contains NaN.
        SimdCmpOp::Ne => simd.not_m64s(simd.equal_f64s(a, b)),
        SimdCmpOp::Lt => simd.less_than_f64s(a, b),
        SimdCmpOp::Le => simd.less_than_or_equal_f64s(a, b),
        SimdCmpOp::Gt => simd.greater_than_f64s(a, b),
        SimdCmpOp::Ge => simd.greater_than_or_equal_f64s(a, b),
    }
}

#[inline(always)]
pub(crate) fn apply_cmp_scalar(op: SimdCmpOp, a: f64, b: f64) -> bool {
    match op {
        SimdCmpOp::Eq => a == b,
        SimdCmpOp::Ne => a != b,
        SimdCmpOp::Lt => a < b,
        SimdCmpOp::Le => a <= b,
        SimdCmpOp::Gt => a > b,
        SimdCmpOp::Ge => a >= b,
    }
}

#[inline(always)]
fn cmp_slice_slice<S: Simd>(simd: S, op: SimdCmpOp, a: &[f64], b: &[f64], dst: &mut [MataReal]) {
    let (a_chunks, a_tail) = S::as_simd_f64s(a);
    let (b_chunks, b_tail) = S::as_simd_f64s(b);
    let (dst_prefix, dst_tail) = dst.split_at_mut(a_chunks.len() * S::F64_LANES);
    let one_v = simd.splat_f64s(1.0);
    let zero_v = simd.splat_f64s(0.0);

    for ((&av, &bv), dst_chunk) in a_chunks
        .iter()
        .zip(b_chunks)
        .zip(dst_prefix.chunks_exact_mut(S::F64_LANES))
    {
        let mask = apply_cmp_vec(simd, op, av, bv);
        let out_v = simd.select_f64s(mask, one_v, zero_v);
        RealMatrix::write_canonical_lanes(
            dst_chunk,
            bytemuck::cast_slice(core::slice::from_ref(&out_v)),
        );
    }

    for ((&as_, &bs_), d) in a_tail.iter().zip(b_tail).zip(dst_tail) {
        *d = if apply_cmp_scalar(op, as_, bs_) {
            MataReal::ONE
        } else {
            MataReal::ZERO
        };
    }
}

#[inline(always)]
fn cmp_scalar_slice<S: Simd>(
    simd: S,
    op: SimdCmpOp,
    scalar: f64,
    vec: &[f64],
    scalar_on_lhs: bool,
    dst: &mut [MataReal],
) {
    let (v_chunks, v_tail) = S::as_simd_f64s(vec);
    let (dst_prefix, dst_tail) = dst.split_at_mut(v_chunks.len() * S::F64_LANES);
    let sv = simd.splat_f64s(scalar);
    let one_v = simd.splat_f64s(1.0);
    let zero_v = simd.splat_f64s(0.0);

    for (&vv, dst_chunk) in v_chunks
        .iter()
        .zip(dst_prefix.chunks_exact_mut(S::F64_LANES))
    {
        let mask = if scalar_on_lhs {
            apply_cmp_vec(simd, op, sv, vv)
        } else {
            apply_cmp_vec(simd, op, vv, sv)
        };
        let out_v = simd.select_f64s(mask, one_v, zero_v);
        RealMatrix::write_canonical_lanes(
            dst_chunk,
            bytemuck::cast_slice(core::slice::from_ref(&out_v)),
        );
    }

    for (&vs, d) in v_tail.iter().zip(dst_tail) {
        let hit = if scalar_on_lhs {
            apply_cmp_scalar(op, scalar, vs)
        } else {
            apply_cmp_scalar(op, vs, scalar)
        };
        *d = if hit { MataReal::ONE } else { MataReal::ZERO };
    }
}

struct ColonCmpOut<'a> {
    op: SimdCmpOp,
    sx: (usize, usize),
    sy: (usize, usize),
    cols: usize,
    x: &'a [f64],
    y: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for ColonCmpOut<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        if self.sx == self.sy {
            cmp_slice_slice(simd, self.op, self.x, self.y, self.out);
        } else if self.sx == (1, 1) {
            cmp_scalar_slice(simd, self.op, self.x[0], self.y, true, self.out);
        } else if self.sy == (1, 1) {
            cmp_scalar_slice(simd, self.op, self.y[0], self.x, false, self.out);
        } else if self.sx.0 == 1 {
            debug_assert_eq!(
                self.sx.1, self.cols,
                "row×col outer broadcast excluded by colon_shape"
            );
            for (out_row, y_row) in self
                .out
                .chunks_exact_mut(self.cols)
                .zip(self.y.chunks_exact(self.cols))
            {
                cmp_slice_slice(simd, self.op, self.x, y_row, out_row);
            }
        } else if self.sy.0 == 1 {
            debug_assert_eq!(
                self.sy.1, self.cols,
                "row×col outer broadcast excluded by colon_shape"
            );
            for (out_row, x_row) in self
                .out
                .chunks_exact_mut(self.cols)
                .zip(self.x.chunks_exact(self.cols))
            {
                cmp_slice_slice(simd, self.op, x_row, self.y, out_row);
            }
        } else if self.sx.1 == 1 {
            debug_assert_eq!(self.sy.1, self.cols);
            for ((out_row, &xv), y_row) in self
                .out
                .chunks_exact_mut(self.cols)
                .zip(self.x)
                .zip(self.y.chunks_exact(self.cols))
            {
                cmp_scalar_slice(simd, self.op, xv, y_row, true, out_row);
            }
        } else {
            debug_assert_eq!(self.sy.1, 1);
            debug_assert_eq!(self.sx.1, self.cols);
            for ((out_row, x_row), &yv) in self
                .out
                .chunks_exact_mut(self.cols)
                .zip(self.x.chunks_exact(self.cols))
                .zip(self.y)
            {
                cmp_scalar_slice(simd, self.op, yv, x_row, false, out_row);
            }
        }
    }
}

/// SIMD elementwise comparison for any two [`RealMatrix`] values (including missing values),
/// with optional [`ScratchPool`] output buffer reuse.
/// Result contains only `0.0` and `1.0` and is always certified [`crate::value::MissingState::None`].
/// Returns `(result, used_simd)` where `used_simd` is `true` iff a `pulp` SIMD dispatch executed.
pub(crate) fn colon_compare_simd_with_scratch(
    op: SimdCmpOp,
    x: &RealMatrix,
    y: &RealMatrix,
    scratch: Option<&mut ScratchPool>,
) -> MataResult<(RealMatrix, bool)> {
    let sx = x.shape();
    let sy = y.shape();
    let (rows, cols) = colon_shape(sx, sy)?;
    if rows == 0 || cols == 0 {
        return Ok((Matrix::empty(rows, cols)?, false));
    }
    let xf = RealMatrix::raw_slice_as_f64(x.as_slice());
    let yf = RealMatrix::raw_slice_as_f64(y.as_slice());
    if rows == 1 && cols == 1 {
        let cell = if apply_cmp_scalar(op, xf[0], yf[0]) {
            MataReal::ONE
        } else {
            MataReal::ZERO
        };
        return Ok((Matrix::scalar(cell), false));
    }
    let mut out = take_overwritten_reals(scratch, rows, cols)?;
    arch().dispatch(ColonCmpOut {
        op,
        sx,
        sy,
        cols,
        x: xf,
        y: yf,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(rows, cols, out, false)?,
        true,
    ))
}

// ---------------------------------------------------------------------------------------------
// 5. Output-vectorized `i-p-j` `matmul` (exhaustive dispatch across all `(n, k, m)`)
// ---------------------------------------------------------------------------------------------

struct MatmulIpjOp<'a> {
    n: usize,
    k: usize,
    m: usize,
    /// Columns of the output matrix: more than `m` when the call fills a block of columns.
    out_cols: usize,
    transpose_a: bool,
    a: &'a [f64],
    b: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for MatmulIpjOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        MatmulPartOp::<false> {
            a_cols: self.k,
            first: true,
            last: true,
            sums: &mut [],
            symmetric: false,
            block: self,
        }
        .with_simd(simd)
    }
}

/// The kernel of [`MatmulIpjOp`]. With `PART` the `k` products of each cell are a block of all its
/// products, which are added to the sums of the blocks before it.
struct MatmulPartOp<'a, const PART: bool> {
    block: MatmulIpjOp<'a>,
    /// Cells from one row of `a` to the next, for `A * B`.
    a_cols: usize,
    first: bool,
    last: bool,
    /// The sums so far (`n x m`), for all but a first block that is also the last one.
    sums: &'a mut [f64],
    /// Leaves out the cells below the diagonal strips.
    symmetric: bool,
}

impl<const PART: bool> WithSimd for MatmulPartOp<'_, PART> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let MatmulIpjOp {
            n,
            k,
            m,
            out_cols,
            transpose_a,
            a,
            b,
            out,
        } = self.block;
        let (first, last) = if PART {
            (self.first, self.last)
        } else {
            (true, true)
        };
        let a_cols = if PART { self.a_cols } else { k };
        // Rows of the result that the columns before `end` need.
        let rows_to = |end: usize| if PART && self.symmetric { end } else { n };
        let w = S::F64_LANES;
        let zero_v = simd.splat_f64s(0.0);
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        let mut tail_missing = false;

        // A macro and not a closure: a closure cannot be marked `#[inline(always)]`, and when it is
        // not inlined it loses the instruction set of the kernel, so that every vector step in it
        // becomes a function call (about 40 ns for each stored vector).
        macro_rules! write_vec {
            ($row:expr, $col:expr, $v:expr) => {{
                if last {
                    let out_v = canonicalize_vec(simd, $v, max_v, miss_v, &mut all_ok);
                    let off = ($row) * out_cols + $col;
                    RealMatrix::write_canonical_lanes(
                        &mut out[off..off + w],
                        bytemuck::cast_slice(core::slice::from_ref(&out_v)),
                    );
                } else {
                    let off = ($row) * m + $col;
                    self.sums[off..off + w]
                        .copy_from_slice(bytemuck::cast_slice(core::slice::from_ref(&$v)));
                }
            }};
        }
        macro_rules! start_vec {
            ($row:expr, $col:expr) => {
                if first {
                    zero_v
                } else {
                    let off = ($row) * m + $col;
                    S::as_simd_f64s(&self.sums[off..off + w]).0[0]
                }
            };
        }

        // 4-row × 2-SIMD-vector register-blocked microkernel: keeps 8 output vector accumulators
        // live in CPU registers across `p = 0..k` with 4× `B`-load reuse, L1/L2 column-strip
        // locality across `i`, zero stack traffic, zero FMA, and 100% bit-exact `p = 0..k` order.
        let mut j = 0;
        let two_w = 2 * w;
        while j + two_w <= m {
            let n_to = rows_to(j + two_w);
            let mut i = 0;
            while i + 4 <= n_to {
                let (mut c00, mut c01) = (start_vec!(i, j), start_vec!(i, j + w));
                let (mut c10, mut c11) = (start_vec!(i + 1, j), start_vec!(i + 1, j + w));
                let (mut c20, mut c21) = (start_vec!(i + 2, j), start_vec!(i + 2, j + w));
                let (mut c30, mut c31) = (start_vec!(i + 3, j), start_vec!(i + 3, j + w));
                if transpose_a {
                    for p in 0..k {
                        let b_off = p * m + j;
                        let b_chunks = S::as_simd_f64s(&b[b_off..b_off + two_w]).0;
                        let b0 = b_chunks[0];
                        let b1 = b_chunks[1];
                        let a_p = &a[p * n + i..p * n + i + 4];
                        let a0 = simd.splat_f64s(a_p[0]);
                        c00 = simd.add_f64s(c00, simd.mul_f64s(a0, b0));
                        c01 = simd.add_f64s(c01, simd.mul_f64s(a0, b1));
                        let a1 = simd.splat_f64s(a_p[1]);
                        c10 = simd.add_f64s(c10, simd.mul_f64s(a1, b0));
                        c11 = simd.add_f64s(c11, simd.mul_f64s(a1, b1));
                        let a2 = simd.splat_f64s(a_p[2]);
                        c20 = simd.add_f64s(c20, simd.mul_f64s(a2, b0));
                        c21 = simd.add_f64s(c21, simd.mul_f64s(a2, b1));
                        let a3 = simd.splat_f64s(a_p[3]);
                        c30 = simd.add_f64s(c30, simd.mul_f64s(a3, b0));
                        c31 = simd.add_f64s(c31, simd.mul_f64s(a3, b1));
                    }
                } else {
                    let r0 = &a[i * a_cols..i * a_cols + k];
                    let r1 = &a[(i + 1) * a_cols..(i + 1) * a_cols + k];
                    let r2 = &a[(i + 2) * a_cols..(i + 2) * a_cols + k];
                    let r3 = &a[(i + 3) * a_cols..(i + 3) * a_cols + k];
                    for p in 0..k {
                        let b_off = p * m + j;
                        let b_chunks = S::as_simd_f64s(&b[b_off..b_off + two_w]).0;
                        let b0 = b_chunks[0];
                        let b1 = b_chunks[1];
                        let a0 = simd.splat_f64s(r0[p]);
                        c00 = simd.add_f64s(c00, simd.mul_f64s(a0, b0));
                        c01 = simd.add_f64s(c01, simd.mul_f64s(a0, b1));
                        let a1 = simd.splat_f64s(r1[p]);
                        c10 = simd.add_f64s(c10, simd.mul_f64s(a1, b0));
                        c11 = simd.add_f64s(c11, simd.mul_f64s(a1, b1));
                        let a2 = simd.splat_f64s(r2[p]);
                        c20 = simd.add_f64s(c20, simd.mul_f64s(a2, b0));
                        c21 = simd.add_f64s(c21, simd.mul_f64s(a2, b1));
                        let a3 = simd.splat_f64s(r3[p]);
                        c30 = simd.add_f64s(c30, simd.mul_f64s(a3, b0));
                        c31 = simd.add_f64s(c31, simd.mul_f64s(a3, b1));
                    }
                }
                write_vec!(i, j, c00);
                write_vec!(i, j + w, c01);
                write_vec!(i + 1, j, c10);
                write_vec!(i + 1, j + w, c11);
                write_vec!(i + 2, j, c20);
                write_vec!(i + 2, j + w, c21);
                write_vec!(i + 3, j, c30);
                write_vec!(i + 3, j + w, c31);
                i += 4;
            }
            while i < n_to {
                let (mut c0, mut c1) = (start_vec!(i, j), start_vec!(i, j + w));
                if transpose_a {
                    for p in 0..k {
                        let b_off = p * m + j;
                        let b_chunks = S::as_simd_f64s(&b[b_off..b_off + two_w]).0;
                        let a0 = simd.splat_f64s(a[p * n + i]);
                        c0 = simd.add_f64s(c0, simd.mul_f64s(a0, b_chunks[0]));
                        c1 = simd.add_f64s(c1, simd.mul_f64s(a0, b_chunks[1]));
                    }
                } else {
                    let r0 = &a[i * a_cols..i * a_cols + k];
                    for (p, &av) in r0.iter().enumerate() {
                        let b_off = p * m + j;
                        let b_chunks = S::as_simd_f64s(&b[b_off..b_off + two_w]).0;
                        let a0 = simd.splat_f64s(av);
                        c0 = simd.add_f64s(c0, simd.mul_f64s(a0, b_chunks[0]));
                        c1 = simd.add_f64s(c1, simd.mul_f64s(a0, b_chunks[1]));
                    }
                }
                write_vec!(i, j, c0);
                write_vec!(i, j + w, c1);
                i += 1;
            }
            j += two_w;
        }

        // Single remaining `w`-wide SIMD column strip (if any).
        if j + w <= m {
            let n_to = rows_to(j + w);
            let mut i = 0;
            while i + 4 <= n_to {
                let (mut c0, mut c1) = (start_vec!(i, j), start_vec!(i + 1, j));
                let (mut c2, mut c3) = (start_vec!(i + 2, j), start_vec!(i + 3, j));
                if transpose_a {
                    for p in 0..k {
                        let b_off = p * m + j;
                        let b0 = S::as_simd_f64s(&b[b_off..b_off + w]).0[0];
                        let a_p = &a[p * n + i..p * n + i + 4];
                        c0 = simd.add_f64s(c0, simd.mul_f64s(simd.splat_f64s(a_p[0]), b0));
                        c1 = simd.add_f64s(c1, simd.mul_f64s(simd.splat_f64s(a_p[1]), b0));
                        c2 = simd.add_f64s(c2, simd.mul_f64s(simd.splat_f64s(a_p[2]), b0));
                        c3 = simd.add_f64s(c3, simd.mul_f64s(simd.splat_f64s(a_p[3]), b0));
                    }
                } else {
                    let r0 = &a[i * a_cols..i * a_cols + k];
                    let r1 = &a[(i + 1) * a_cols..(i + 1) * a_cols + k];
                    let r2 = &a[(i + 2) * a_cols..(i + 2) * a_cols + k];
                    let r3 = &a[(i + 3) * a_cols..(i + 3) * a_cols + k];
                    for p in 0..k {
                        let b_off = p * m + j;
                        let b0 = S::as_simd_f64s(&b[b_off..b_off + w]).0[0];
                        c0 = simd.add_f64s(c0, simd.mul_f64s(simd.splat_f64s(r0[p]), b0));
                        c1 = simd.add_f64s(c1, simd.mul_f64s(simd.splat_f64s(r1[p]), b0));
                        c2 = simd.add_f64s(c2, simd.mul_f64s(simd.splat_f64s(r2[p]), b0));
                        c3 = simd.add_f64s(c3, simd.mul_f64s(simd.splat_f64s(r3[p]), b0));
                    }
                }
                write_vec!(i, j, c0);
                write_vec!(i + 1, j, c1);
                write_vec!(i + 2, j, c2);
                write_vec!(i + 3, j, c3);
                i += 4;
            }
            while i < n_to {
                let mut c0 = start_vec!(i, j);
                if transpose_a {
                    for p in 0..k {
                        let b_off = p * m + j;
                        let b0 = S::as_simd_f64s(&b[b_off..b_off + w]).0[0];
                        c0 = simd.add_f64s(c0, simd.mul_f64s(simd.splat_f64s(a[p * n + i]), b0));
                    }
                } else {
                    let r0 = &a[i * a_cols..i * a_cols + k];
                    for (p, &av) in r0.iter().enumerate() {
                        let b_off = p * m + j;
                        let b0 = S::as_simd_f64s(&b[b_off..b_off + w]).0[0];
                        c0 = simd.add_f64s(c0, simd.mul_f64s(simd.splat_f64s(av), b0));
                    }
                }
                write_vec!(i, j, c0);
                i += 1;
            }
            j += w;
        }

        // Scalar tail columns (`m - j < w`).
        for jj in j..m {
            let n_to = rows_to(jj + 1);
            let mut i = 0;
            while i + 4 <= n_to {
                let start = |r: usize| {
                    if first {
                        0.0
                    } else {
                        self.sums[(i + r) * m + jj]
                    }
                };
                let (mut s0, mut s1, mut s2, mut s3) = (start(0), start(1), start(2), start(3));
                if transpose_a {
                    for p in 0..k {
                        let bv = b[p * m + jj];
                        let a_p = &a[p * n + i..p * n + i + 4];
                        s0 += a_p[0] * bv;
                        s1 += a_p[1] * bv;
                        s2 += a_p[2] * bv;
                        s3 += a_p[3] * bv;
                    }
                } else {
                    let r0 = &a[i * a_cols..i * a_cols + k];
                    let r1 = &a[(i + 1) * a_cols..(i + 1) * a_cols + k];
                    let r2 = &a[(i + 2) * a_cols..(i + 2) * a_cols + k];
                    let r3 = &a[(i + 3) * a_cols..(i + 3) * a_cols + k];
                    for p in 0..k {
                        let bv = b[p * m + jj];
                        s0 += r0[p] * bv;
                        s1 += r1[p] * bv;
                        s2 += r2[p] * bv;
                        s3 += r3[p] * bv;
                    }
                }
                for (r, s) in [(0, s0), (1, s1), (2, s2), (3, s3)] {
                    if !last {
                        self.sums[(i + r) * m + jj] = s;
                        continue;
                    }
                    let cell = MataReal::new(s);
                    if cell.is_missing() {
                        tail_missing = true;
                    }
                    out[(i + r) * out_cols + jj] = cell;
                }
                i += 4;
            }
            while i < n_to {
                let mut s0 = if first { 0.0 } else { self.sums[i * m + jj] };
                if transpose_a {
                    for p in 0..k {
                        s0 += a[p * n + i] * b[p * m + jj];
                    }
                } else {
                    let r0 = &a[i * a_cols..i * a_cols + k];
                    for (p, &av) in r0.iter().enumerate() {
                        s0 += av * b[p * m + jj];
                    }
                }
                if last {
                    let cell = MataReal::new(s0);
                    if cell.is_missing() {
                        tail_missing = true;
                    }
                    out[i * out_cols + jj] = cell;
                } else {
                    self.sums[i * m + jj] = s0;
                }
                i += 1;
            }
        }

        tail_missing || mask_has_any_false(simd, all_ok)
    }
}

/// One dot product per row of `af` (`k` cells each) with `bf`: 8-row/4-row unrolled sequential
/// `p = 0..k` per row, saturating dual FADD pipes and reusing `bf[p]` while preserving exact L->R
/// sum order per row. Appends to `out` and returns whether a result is missing.
fn push_row_dots(af: &[f64], bf: &[f64], n: usize, out: &mut Vec<MataReal>) -> bool {
    let k = bf.len();
    let mut has_missing = false;
    let mut i = 0;
    while i + 8 <= n {
        let r0 = &af[i * k..(i + 1) * k];
        let r1 = &af[(i + 1) * k..(i + 2) * k];
        let r2 = &af[(i + 2) * k..(i + 3) * k];
        let r3 = &af[(i + 3) * k..(i + 4) * k];
        let r4 = &af[(i + 4) * k..(i + 5) * k];
        let r5 = &af[(i + 5) * k..(i + 6) * k];
        let r6 = &af[(i + 6) * k..(i + 7) * k];
        let r7 = &af[(i + 7) * k..(i + 8) * k];
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (p, &bp) in bf.iter().enumerate() {
            a0 += r0[p] * bp;
            a1 += r1[p] * bp;
            a2 += r2[p] * bp;
            a3 += r3[p] * bp;
            a4 += r4[p] * bp;
            a5 += r5[p] * bp;
            a6 += r6[p] * bp;
            a7 += r7[p] * bp;
        }
        for acc in [a0, a1, a2, a3, a4, a5, a6, a7] {
            let cell = MataReal::new(acc);
            if cell.is_missing() {
                has_missing = true;
            }
            out.push(cell);
        }
        i += 8;
    }
    while i + 4 <= n {
        let r0 = &af[i * k..(i + 1) * k];
        let r1 = &af[(i + 1) * k..(i + 2) * k];
        let r2 = &af[(i + 2) * k..(i + 3) * k];
        let r3 = &af[(i + 3) * k..(i + 4) * k];
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for p in 0..k {
            let bp = bf[p];
            a0 += r0[p] * bp;
            a1 += r1[p] * bp;
            a2 += r2[p] * bp;
            a3 += r3[p] * bp;
        }
        for acc in [a0, a1, a2, a3] {
            let cell = MataReal::new(acc);
            if cell.is_missing() {
                has_missing = true;
            }
            out.push(cell);
        }
        i += 4;
    }
    while i < n {
        let row = &af[i * k..(i + 1) * k];
        let mut acc = 0.0f64;
        for (&x, &y) in row.iter().zip(bf) {
            acc += x * y;
        }
        let cell = MataReal::new(acc);
        if cell.is_missing() {
            has_missing = true;
        }
        out.push(cell);
        i += 1;
    }
    has_missing
}

/// `A * B` where almost all of `A` is zero, as with columns of indicators: only the rows of `B` that
/// meet another number are added. A sum that starts at `+0.0` keeps every bit without the products
/// of finite numbers with zeros.
struct MatmulSparseRowsOp<'a> {
    k: usize,
    m: usize,
    a: &'a [f64],
    b: &'a [f64],
    out: &'a mut [MataReal],
}

impl MatmulSparseRowsOp<'_> {
    /// At most an eighth of the cells is not zero. A full matrix is seen from its middle row.
    fn is_worth_it(a: &[f64], k: usize, m: usize) -> bool {
        let few = |cells: &[f64]| cells.iter().filter(|&&v| v != 0.0).count() <= cells.len() / 8;
        let middle = a.len() / k / 2;
        k >= 16 && m >= 8 && few(&a[middle * k..(middle + 1) * k]) && few(a)
    }
}

impl WithSimd for MatmulSparseRowsOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, _simd: S) -> bool {
        let mut has_missing = false;
        let mut sums = vec![0.0; self.m];
        for (row, out) in self
            .a
            .chunks_exact(self.k)
            .zip(self.out.chunks_exact_mut(self.m))
        {
            sums.fill(0.0);
            for (p, &av) in row.iter().enumerate() {
                if av != 0.0 {
                    let cells = &self.b[p * self.m..(p + 1) * self.m];
                    for (sum, &bv) in sums.iter_mut().zip(cells) {
                        *sum += av * bv;
                    }
                }
            }
            for (cell, &sum) in out.iter_mut().zip(&sums) {
                *cell = MataReal::new(sum);
                has_missing |= cell.is_missing();
            }
        }
        has_missing
    }
}

/// Output-vectorized `i-p-j` matrix multiplication for missing-free `RealMatrix` operands with
/// `n >= 1, k >= 1, m >= 1` and `a.cols() == b.rows()`, with optional [`ScratchPool`] output reuse.
///
/// Preserves exact `p = 0..k` sequential sum order and `+0.0`-seeded accumulators with zero FMA.
/// Returns `(result, used_simd)` (`false` for sequential 1D dot product and `m == 1` matvec).
pub(crate) fn matmul_finite_simd_with_scratch(
    a: &RealMatrix,
    b: &RealMatrix,
    scratch: Option<&mut ScratchPool>,
) -> MataResult<(RealMatrix, bool)> {
    let (n, k, m) = (a.rows(), a.cols(), b.cols());
    debug_assert!(n >= 1 && k >= 1 && m >= 1 && a.cols() == b.rows());
    let af = a
        .as_finite_f64_slice()
        .expect("matmul_finite_simd requires missing-free lhs");
    let bf = b
        .as_finite_f64_slice()
        .expect("matmul_finite_simd requires missing-free rhs");

    // 1x k * k x 1 dot product: exact left-to-right sequential order, zero heap allocations.
    if n == 1 && m == 1 {
        let mut acc = 0.0f64;
        for (&x, &y) in af.iter().zip(bf) {
            acc += x * y;
        }
        return Ok((Matrix::scalar(MataReal::new(acc)), false));
    }

    // n x k * k x 1 matvec.
    if m == 1 {
        let mut out = take_empty_reals(scratch, n, 1)?;
        let has_missing = push_row_dots(af, bf, n, &mut out);
        return Ok((
            RealMatrix::from_certified_vec(n, 1, out, has_missing)?,
            false,
        ));
    }

    if MatmulSparseRowsOp::is_worth_it(af, k, m) {
        let mut out = take_overwritten_reals(scratch, n, m)?;
        let has_missing = arch().dispatch(MatmulSparseRowsOp {
            k,
            m,
            a: af,
            b: bf,
            out: &mut out,
        });
        let product = RealMatrix::from_certified_vec(n, m, out, has_missing)?;
        return Ok((product, true));
    }

    // 1 x k * k x m rowvec-mat AND general n x k * k x m.
    let product = matmul_blocks((n, k, m), (false, false), a, b, scratch)?;
    Ok((product, true))
}

/// Cells of both operands in one block of a product: 256 KiB, a part of a level-2 cache.
const BLOCK_CELLS: usize = 1 << 15;

/// Whether the operands (over 2 MiB) of a product do not stay in the cache for all columns of the
/// result. Blocks of them do, and pay as long as the result, which every block reads and writes, is
/// much smaller.
fn worth_blocks((n, k, m): (usize, usize, usize)) -> bool {
    let cells = k.saturating_mul(n.saturating_add(m));
    cells > 1 << 18 && n.saturating_mul(m) <= cells / 8
}

/// `A * B`, with `A: n x k` and `B: k x m` for `n, k, m >= 1`. An operand marked in `transposed` is
/// the transpose of that. The products of each cell are added in the order `p = 0..k`, without FMA.
///
/// A missing value makes its row (that of `A`) or its column (that of `B`) of the product missing,
/// and no other cell depends on it: with zeros in its place the product has every other cell right.
fn matmul_blocks(
    (n, k, m): (usize, usize, usize),
    transposed: (bool, bool),
    a: &RealMatrix,
    b: &RealMatrix,
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<RealMatrix> {
    let (transpose_a, transpose_b) = transposed;
    // `X' * X` or `X * X'`: the factors of a product may change places, so that the cells on both
    // sides of the diagonal have the same bits. Below 8,192 products the second half costs less than
    // the copy.
    let symmetric = transpose_a != transpose_b
        && std::ptr::eq(a.as_slice(), b.as_slice())
        && n == m
        && n.saturating_mul(n).saturating_mul(k) >= 1 << 13;
    let mut out = take_overwritten_reals(scratch.as_deref_mut(), n, m)?;
    let blocks = worth_blocks((n, k, m));
    if !(symmetric || blocks || transpose_b || a.has_missing() || b.has_missing()) {
        let has_missing = arch().dispatch(MatmulIpjOp {
            n,
            k,
            m,
            out_cols: m,
            transpose_a,
            a: RealMatrix::raw_slice_as_f64(a.as_slice()),
            b: RealMatrix::raw_slice_as_f64(b.as_slice()),
            out: &mut out,
        });
        return RealMatrix::from_certified_vec(n, m, out, has_missing);
    }
    let depth = if blocks {
        (BLOCK_CELLS / (n + m)).max(128).min(k)
    } else {
        k
    };
    let mut sums = if depth < k {
        alloc_filled(n, m, 0.0f64)?
    } else {
        Vec::new()
    };
    let mut left = Operand::new(a, n, depth, false, scratch.as_deref_mut())?;
    let mut right = if symmetric && transpose_a {
        None
    } else {
        let b = Operand::new(b, m, depth, transpose_b, scratch.as_deref_mut())?;
        Some(b)
    };
    let mut has_missing = false;
    for start in (0..k).step_by(depth) {
        let p = start..(start + depth).min(k);
        let (first, last) = (start == 0, p.end == k);
        let (a, a_cols) = if transpose_a {
            (left.rows(p.clone()), n)
        } else {
            left.columns(p.clone())
        };
        let block = MatmulIpjOp {
            n,
            k: p.len(),
            m,
            out_cols: m,
            transpose_a,
            a,
            b: match &mut right {
                Some(b) if transpose_b => b.turned(p),
                Some(b) => b.rows(p),
                None => a,
            },
            out: &mut out,
        };
        has_missing = if depth < k || symmetric {
            arch().dispatch(MatmulPartOp::<true> {
                block,
                a_cols,
                first,
                last,
                sums: &mut sums,
                symmetric,
            })
        } else {
            arch().dispatch(block)
        };
    }
    if symmetric {
        copy_upper_to_lower(&mut out, n);
    }
    let (rows, left_tile) = (left.missing, left.tile);
    let (cols, right_tile) = match right {
        Some(right) => (right.missing, right.tile),
        None => (rows.clone(), Vec::new()),
    };
    has_missing |= set_missing(&mut out, &rows, &cols);
    if let Some(pool) = scratch {
        pool.recycle_vec(left_tile);
        pool.recycle_vec(right_tile);
    }
    RealMatrix::from_certified_vec(n, m, out, has_missing)
}

/// An operand of a product, read in blocks with zeros in place of its missing values.
struct Operand<'a> {
    cells: &'a [MataReal],
    cols: usize,
    /// The lines of the product (rows for the left operand, columns for the right one) that a
    /// missing value in the blocks so far makes missing. Empty for an operand without any.
    missing: Vec<bool>,
    /// The copy of a block, if it has missing values or must be turned.
    tile: Vec<MataReal>,
}

impl<'a> Operand<'a> {
    /// `x` is `lines` by `k` or `k` by `lines`, and blocks have up to `depth` of the `k`.
    fn new(
        x: &'a RealMatrix,
        lines: usize,
        depth: usize,
        turned: bool,
        scratch: Option<&mut ScratchPool>,
    ) -> MataResult<Self> {
        let has_missing = x.has_missing();
        let missing = if has_missing {
            alloc_filled(1, lines, false)?
        } else {
            Vec::new()
        };
        let tile = if has_missing || turned {
            take_empty_reals(scratch, depth, lines)?
        } else {
            Vec::new()
        };
        Ok(Self {
            cells: x.as_slice(),
            cols: x.cols(),
            missing,
            tile,
        })
    }

    /// The rows `p` of an operand that has a column for each line of the product.
    fn rows(&mut self, p: core::ops::Range<usize>) -> &[f64] {
        let part = &self.cells[p.start * self.cols..p.end * self.cols];
        if self.missing.is_empty() || !slice_has_missing(part) {
            return RealMatrix::raw_slice_as_f64(part);
        }
        self.tile.clear();
        self.tile.extend(part.iter().map(zero_for_missing));
        for row in part.chunks_exact(self.cols) {
            if any_missing(row) {
                for (missing, v) in self.missing.iter_mut().zip(row) {
                    *missing |= v.is_missing();
                }
            }
        }
        RealMatrix::raw_slice_as_f64(&self.tile)
    }

    /// The columns `p` of an operand that has a row for each line of the product, and the number of
    /// cells from one of these rows to the next.
    fn columns(&mut self, p: core::ops::Range<usize>) -> (&[f64], usize) {
        if self.missing.is_empty() {
            return (
                RealMatrix::raw_slice_as_f64(&self.cells[p.start..]),
                self.cols,
            );
        }
        self.tile.clear();
        for (row, missing) in self.cells.chunks_exact(self.cols).zip(&mut self.missing) {
            let part = &row[p.clone()];
            if any_missing(part) {
                *missing = true;
                self.tile.extend(part.iter().map(zero_for_missing));
            } else {
                self.tile.extend_from_slice(part);
            }
        }
        (RealMatrix::raw_slice_as_f64(&self.tile), p.len())
    }

    /// The columns `p` of an operand that has a row for each line of the product, as rows.
    fn turned(&mut self, p: core::ops::Range<usize>) -> &[f64] {
        let lines = self.cells.len() / self.cols;
        self.tile.resize(p.len() * lines, MataReal::ZERO);
        turn_rows(self.cells, self.cols, p, &mut self.tile);
        if !self.missing.is_empty() && slice_has_missing(&self.tile) {
            for row in self.tile.chunks_exact_mut(lines) {
                for (v, missing) in row.iter_mut().zip(&mut self.missing) {
                    *missing |= v.is_missing();
                    *v = zero_for_missing(v);
                }
            }
        }
        RealMatrix::raw_slice_as_f64(&self.tile)
    }
}

/// Writes the cells `p` of each row of `cells`, which has `cols` columns, into a column of `tile`.
fn turn_rows(cells: &[MataReal], cols: usize, p: core::ops::Range<usize>, tile: &mut [MataReal]) {
    let lines = cells.len() / cols;
    let mut fours = cells.chunks_exact(4 * cols);
    let mut c = 0;
    for four in &mut fours {
        let (r0, rest) = four.split_at(cols);
        let (r1, rest) = rest.split_at(cols);
        let (r2, r3) = rest.split_at(cols);
        let [r0, r1, r2, r3] = [r0, r1, r2, r3].map(|r| &r[p.clone()]);
        for (q, line) in tile.chunks_exact_mut(lines).enumerate() {
            line[c..c + 4].copy_from_slice(&[r0[q], r1[q], r2[q], r3[q]]);
        }
        c += 4;
    }
    for row in fours.remainder().chunks_exact(cols) {
        for (line, &v) in tile.chunks_exact_mut(lines).zip(&row[p.clone()]) {
            line[c] = v;
        }
        c += 1;
    }
}

/// [`slice_has_missing`] for a line of an operand, which may be short.
#[inline(always)]
fn any_missing(line: &[MataReal]) -> bool {
    if line.len() < 16 {
        line.iter().any(|v| v.is_missing())
    } else {
        slice_has_missing(line)
    }
}

#[inline(always)]
fn zero_for_missing(v: &MataReal) -> MataReal {
    if v.is_missing() { MataReal::ZERO } else { *v }
}

/// Makes the marked rows and columns of a product missing. `rows` or `cols` may be empty: no marks.
/// Returns whether there was a mark.
fn set_missing(out: &mut [MataReal], rows: &[bool], cols: &[bool]) -> bool {
    let marked = |lines: &[bool]| lines.contains(&true);
    let (any_row, any_col) = (marked(rows), marked(cols));
    if any_row {
        let m = out.len() / rows.len();
        for (row, _) in out
            .chunks_exact_mut(m)
            .zip(rows)
            .filter(|(_, missing)| **missing)
        {
            row.fill(MataReal::MISSING);
        }
    }
    if any_col {
        for row in out.chunks_exact_mut(cols.len()) {
            for (cell, _) in row.iter_mut().zip(cols).filter(|(_, missing)| **missing) {
                *cell = MataReal::MISSING;
            }
        }
    }
    any_row || any_col
}

/// `A * B` when an operand has missing values (`n, k, m >= 1`, `a.cols() == b.rows()`).
pub(crate) fn matmul_missing_simd(
    a: &RealMatrix,
    b: &RealMatrix,
    scratch: Option<&mut ScratchPool>,
) -> MataResult<RealMatrix> {
    let size = (a.rows(), a.cols(), b.cols());
    matmul_blocks(size, (false, false), a, b, scratch)
}

// ---------------------------------------------------------------------------------------------
// 6. Reductions: `sum`, `rowsum`, `colsum`, `mean(quad = false)`
// ---------------------------------------------------------------------------------------------

/// Missing-free sequential sum in exact left-to-right order (preserves `sum(x) == colsum(x)`).
#[inline]
pub(crate) fn sum_finite_seq(slice: &[f64]) -> MataReal {
    let mut acc = 0.0f64;
    for &x in slice {
        acc += x;
    }
    MataReal::new(acc)
}

/// Missing-free sequential `rowsum` (`quad = false`), certifying exact output `MissingState`.
pub(crate) fn rowsum_finite_seq(m: &RealMatrix) -> MataResult<RealMatrix> {
    let (r, k) = m.shape();
    if r == 0 {
        return Matrix::empty(0, 1);
    }
    if k == 0 {
        return Matrix::filled(r, 1, MataReal::ZERO);
    }
    let xf = m
        .as_finite_f64_slice()
        .expect("rowsum_finite_seq requires missing-free input");
    let mut builder = RealMatrixBuilder::new(r, 1)?;
    for row in xf.chunks_exact(k) {
        builder.push(sum_finite_seq(row));
    }
    builder.finish()
}

struct ColsumSimdOp<'a> {
    k: usize,
    x: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for ColsumSimdOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let mut stack_acc = [0.0f64; STACK_ACC_CAP];
        let mut any_missing = false;
        let mut j0 = 0;
        while j0 < self.k {
            let len = (self.k - j0).min(STACK_ACC_CAP);
            let acc = &mut stack_acc[..len];
            acc.fill(0.0);
            for row in self.x.chunks_exact(self.k) {
                add_row_into(simd, acc, &row[j0..j0 + len]);
            }
            if canonicalize_f64_into_reals(simd, acc, &mut self.out[j0..j0 + len]) {
                any_missing = true;
            }
            j0 += len;
        }
        any_missing
    }
}

/// Output-vectorized `colsum` (`quad = false`) across columns `j = 0..k` in exact row order.
/// Returns `(result, used_simd)` (`false` when empty or `k == 1`).
pub(crate) fn colsum_finite_simd(m: &RealMatrix) -> MataResult<(RealMatrix, bool)> {
    let (r, k) = m.shape();
    if k == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    if r == 0 {
        return Ok((Matrix::filled(1, k, MataReal::ZERO)?, false));
    }
    let xf = m
        .as_finite_f64_slice()
        .expect("colsum_finite_simd requires missing-free input");
    if k == 1 {
        return Ok((Matrix::scalar(sum_finite_seq(xf)), false));
    }
    let mut out = alloc_filled(1, k, MataReal::ZERO)?;
    let has_missing = arch().dispatch(ColsumSimdOp {
        k,
        x: xf,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(1, k, out, has_missing)?,
        true,
    ))
}

#[derive(Clone, Copy)]
enum WeightSlice<'a> {
    Unweighted,
    Scalar(f64),
    Vector(&'a [f64]),
}

struct MeanSimdOp<'a> {
    n: usize,
    k: usize,
    x: &'a [f64],
    w: WeightSlice<'a>,
    out: &'a mut [MataReal],
}

impl WithSimd for MeanSimdOp<'_> {
    /// Returns `Some(has_missing)` when total weight is non-zero, or `None` when total == 0.0.
    type Output = Option<bool>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Option<bool> {
        let denom = match self.w {
            WeightSlice::Unweighted => self.n as f64,
            WeightSlice::Scalar(sw) => {
                let mut total = crate::linalg::QuadSum::default();
                for _ in 0..self.n {
                    total.add(sw);
                }
                total.value()
            }
            WeightSlice::Vector(ws) => {
                let mut total = crate::linalg::QuadSum::default();
                for &wi in ws {
                    total.add(wi);
                }
                total.value()
            }
        };

        if denom == 0.0 {
            return None;
        }

        let mut stack_sum = [0.0f64; STACK_ACC_CAP];
        let mut stack_comp = [0.0f64; STACK_ACC_CAP];
        let denom_v = simd.splat_f64s(denom);
        let mut any_missing = false;
        let mut j0 = 0;
        while j0 < self.k {
            let len = (self.k - j0).min(STACK_ACC_CAP);
            let sum = &mut stack_sum[..len];
            let comp = &mut stack_comp[..len];
            sum.fill(0.0);
            comp.fill(0.0);
            match self.w {
                WeightSlice::Unweighted => {
                    for row in self.x.chunks_exact(self.k) {
                        quad_add_row_into(simd, sum, comp, &row[j0..j0 + len]);
                    }
                }
                WeightSlice::Scalar(sw) => {
                    for row in self.x.chunks_exact(self.k) {
                        quad_axpy_row(simd, sum, comp, sw, &row[j0..j0 + len]);
                    }
                }
                WeightSlice::Vector(ws) => {
                    for (row, &wi) in self.x.chunks_exact(self.k).zip(ws) {
                        quad_axpy_row(simd, sum, comp, wi, &row[j0..j0 + len]);
                    }
                }
            }
            let (sum_chunks, sum_tail) = S::as_mut_simd_f64s(sum);
            let (comp_chunks, comp_tail) = S::as_simd_f64s(comp);
            for (s, &c) in sum_chunks.iter_mut().zip(comp_chunks) {
                *s = simd.div_f64s(simd.add_f64s(*s, c), denom_v);
            }
            for (s, &c) in sum_tail.iter_mut().zip(comp_tail) {
                *s = (*s + c) / denom;
            }
            if canonicalize_f64_into_reals(simd, sum, &mut self.out[j0..j0 + len]) {
                any_missing = true;
            }
            j0 += len;
        }
        Some(any_missing)
    }
}

#[cfg(test)]
thread_local! {
    static TEST_MEAN_FINITE_SIMD_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn test_mean_finite_simd_entries() -> usize {
    TEST_MEAN_FINITE_SIMD_ENTRIES.with(std::cell::Cell::get)
}

/// Output-vectorized quad-precision `mean(X [, w])` (`QuadSum` Neumaier compensated accumulation)
/// for missing-free `x` and missing-free `w`.
/// Preserves exact `mean(X)[j] == mean(X[., j])` bitwise identity against scalar `QuadSum`.
/// Never called by any `quad*` builtin (which stay on untouched scalar `QuadSum`).
/// Returns `(result, used_simd)` (`false` when empty or `k == 1`).
pub(crate) fn mean_finite_simd(
    x: &RealMatrix,
    w: Option<&RealMatrix>,
) -> MataResult<(RealMatrix, bool)> {
    #[cfg(test)]
    TEST_MEAN_FINITE_SIMD_ENTRIES.with(|c| c.set(c.get() + 1));
    let (n, k) = x.shape();
    if k == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    if n == 0 {
        return Ok((Matrix::filled(1, k, MataReal::MISSING)?, false));
    }
    let xf = x
        .as_finite_f64_slice()
        .expect("mean_finite_simd requires missing-free x");
    let ws = match w {
        None => WeightSlice::Unweighted,
        Some(wm) if wm.is_scalar() => WeightSlice::Scalar(wm.as_slice()[0].to_stata_double()),
        Some(wm) => WeightSlice::Vector(
            wm.as_finite_f64_slice()
                .expect("mean_finite_simd requires missing-free w"),
        ),
    };

    if k == 1 {
        let cell = match ws {
            WeightSlice::Unweighted => {
                let mut sum = crate::linalg::QuadSum::default();
                for &v in xf {
                    sum.add(v);
                }
                MataReal::new(sum.value() / (n as f64))
            }
            WeightSlice::Scalar(sw) => {
                let mut sum = crate::linalg::QuadSum::default();
                let mut total = crate::linalg::QuadSum::default();
                for &v in xf {
                    total.add(sw);
                    sum.add(sw * v);
                }
                let t = total.value();
                if t == 0.0 {
                    MataReal::MISSING
                } else {
                    MataReal::new(sum.value() / t)
                }
            }
            WeightSlice::Vector(wslice) => {
                let mut sum = crate::linalg::QuadSum::default();
                let mut total = crate::linalg::QuadSum::default();
                for (&v, &wi) in xf.iter().zip(wslice) {
                    total.add(wi);
                    sum.add(wi * v);
                }
                let t = total.value();
                if t == 0.0 {
                    MataReal::MISSING
                } else {
                    MataReal::new(sum.value() / t)
                }
            }
        };
        return Ok((Matrix::scalar(cell), false));
    }

    let mut out = alloc_filled(1, k, MataReal::ZERO)?;
    let Some(has_missing) = arch().dispatch(MeanSimdOp {
        n,
        k,
        x: xf,
        w: ws,
        out: &mut out,
    }) else {
        out.fill(MataReal::MISSING);
        return Ok((RealMatrix::from_certified_vec(1, k, out, true)?, true));
    };
    Ok((
        RealMatrix::from_certified_vec(1, k, out, has_missing)?,
        true,
    ))
}

// ---------------------------------------------------------------------------------------------
// 7. `linalg::cross` / `crossdev` (`quad = false`) and Neumaier `quadcross` / `quadcrossdev`
// ---------------------------------------------------------------------------------------------

struct CrossSimdOp<'a> {
    n: usize,
    kx_data: usize,
    kz_data: usize,
    kx: usize,
    kz: usize,
    x: &'a [f64],
    z: &'a [f64],
    z_constant: bool,
    x_means: Option<&'a [f64]>,
    z_means: Option<&'a [f64]>,
    x_const_val: f64,
    z_const_val: f64,
    w: WeightSlice<'a>,
    valid_rows: Option<&'a [usize]>,
    symmetric: bool,
    acc: &'a mut [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for CrossSimdOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let w = S::F64_LANES;
        let zero_v = simd.splat_f64s(0.0);
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        let mut tail_missing = false;

        let total_rows = self.valid_rows.map_or(self.n, <[usize]>::len);
        let kx_data = self.kx_data;
        let kz_data = self.kz_data;
        let kx = self.kx;
        let kz = self.kz;
        let symmetric = self.symmetric;

        // Specialized `kz_data == 1` (`cross(X, y)`): vectorize across `w` rows of `X`.
        if kz_data == 1 && !symmetric && kx_data >= w && w <= 16 {
            let mut b_start = 0;
            while b_start < total_rows {
                let b_end = (b_start + QUAD_CROSS_IB).min(total_rows);
                let is_first = b_start == 0;
                let is_last = b_end == total_rows;

                let mut a = 0;
                while a + w <= kx_data {
                    let mut sv0 = if is_first {
                        zero_v
                    } else {
                        let mut s_arr = [0.0f64; 16];
                        for (lane, slot) in s_arr.iter_mut().enumerate().take(w) {
                            *slot = self.acc[(a + lane) * kz];
                        }
                        S::as_simd_f64s(&s_arr[..w]).0[0]
                    };
                    let mut svc = if !self.z_constant || is_first {
                        zero_v
                    } else {
                        let mut s_arr = [0.0f64; 16];
                        for (lane, slot) in s_arr.iter_mut().enumerate().take(w) {
                            *slot = self.acc[(a + lane) * kz + 1];
                        }
                        S::as_simd_f64s(&s_arr[..w]).0[0]
                    };
                    let xmv = self.x_means.map(|xm| S::as_simd_f64s(&xm[a..a + w]).0[0]);
                    let zm0 = self.z_means.map_or(0.0, |zm| zm[0]);
                    let zc_v = simd.splat_f64s(self.z_const_val);

                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let mut xv =
                            S::as_simd_f64s(&self.x[i * kx_data + a..i * kx_data + a + w]).0[0];
                        if let Some(xm) = xmv {
                            xv = simd.sub_f64s(xv, xm);
                        }
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => simd.mul_f64s(xv, simd.splat_f64s(sw)),
                            WeightSlice::Vector(ws) => simd.mul_f64s(xv, simd.splat_f64s(ws[i])),
                        };
                        let z_val = if self.z_means.is_some() {
                            self.z[i] - zm0
                        } else {
                            self.z[i]
                        };
                        // Explicit separate mul + add (NO FMA) for 100% bit-identity across ISAs.
                        sv0 = simd.add_f64s(sv0, simd.mul_f64s(xa, simd.splat_f64s(z_val)));
                        if self.z_constant {
                            svc = simd.add_f64s(svc, simd.mul_f64s(xa, zc_v));
                        }
                    }

                    if is_last {
                        let fin0 = canonicalize_vec(simd, sv0, max_v, miss_v, &mut all_ok);
                        let lanes0: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&fin0));
                        if kz == 1 {
                            RealMatrix::write_canonical_lanes(&mut self.out[a..a + w], lanes0);
                        } else {
                            let finc = canonicalize_vec(simd, svc, max_v, miss_v, &mut all_ok);
                            let lanesc: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&finc));
                            for lane in 0..w {
                                RealMatrix::write_canonical_lanes(
                                    &mut self.out[(a + lane) * kz..(a + lane) * kz + 1],
                                    &lanes0[lane..lane + 1],
                                );
                                RealMatrix::write_canonical_lanes(
                                    &mut self.out[(a + lane) * kz + 1..(a + lane) * kz + 2],
                                    &lanesc[lane..lane + 1],
                                );
                            }
                        }
                    } else {
                        let s0: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&sv0));
                        for (lane, &val) in s0.iter().enumerate().take(w) {
                            self.acc[(a + lane) * kz] = val;
                        }
                        if self.z_constant {
                            let sc: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&svc));
                            for (lane, &val) in sc.iter().enumerate().take(w) {
                                self.acc[(a + lane) * kz + 1] = val;
                            }
                        }
                    }
                    a += w;
                }

                let zm0 = self.z_means.map_or(0.0, |zm| zm[0]);
                for ar in a..kx {
                    let mut s0 = if is_first { 0.0 } else { self.acc[ar * kz] };
                    let mut sc = if !self.z_constant || is_first {
                        0.0
                    } else {
                        self.acc[ar * kz + 1]
                    };
                    let xm = if ar < kx_data {
                        self.x_means.map(|m| m[ar])
                    } else {
                        None
                    };
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let xv = if ar < kx_data {
                            match xm {
                                Some(m) => self.x[i * kx_data + ar] - m,
                                None => self.x[i * kx_data + ar],
                            }
                        } else {
                            self.x_const_val
                        };
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => xv * sw,
                            WeightSlice::Vector(ws) => xv * ws[i],
                        };
                        let zv = if self.z_means.is_some() {
                            self.z[i] - zm0
                        } else {
                            self.z[i]
                        };
                        s0 += xa * zv;
                        if self.z_constant {
                            sc += xa * self.z_const_val;
                        }
                    }
                    if is_last {
                        let cell0 = MataReal::new(s0);
                        if cell0.is_missing() {
                            tail_missing = true;
                        }
                        self.out[ar * kz] = cell0;
                        if self.z_constant {
                            let cellc = MataReal::new(sc);
                            if cellc.is_missing() {
                                tail_missing = true;
                            }
                            self.out[ar * kz + 1] = cellc;
                        }
                    } else {
                        self.acc[ar * kz] = s0;
                        if self.z_constant {
                            self.acc[ar * kz + 1] = sc;
                        }
                    }
                }
                b_start = b_end;
            }
            return tail_missing || mask_has_any_false(simd, all_ok);
        }

        // General 2D `i`-blocked (`IB = 128`), 4-row × `w`-col register-blocked non-FMA kernel.
        let mut b_start = 0;
        while b_start < total_rows {
            let b_end = (b_start + QUAD_CROSS_IB).min(total_rows);
            let is_first = b_start == 0;
            let is_last = b_end == total_rows;

            let mut b = 0;
            while b + w <= kz_data {
                let zmv = self.z_means.map(|zm| S::as_simd_f64s(&zm[b..b + w]).0[0]);
                let a_data_limit = if symmetric {
                    (b + w).min(kx_data)
                } else {
                    kx_data
                };
                let mut a = 0;
                while a + 4 <= a_data_limit {
                    let (mut s0, mut s1, mut s2, mut s3) = if is_first {
                        (zero_v, zero_v, zero_v, zero_v)
                    } else {
                        (
                            S::as_simd_f64s(&self.acc[a * kz + b..a * kz + b + w]).0[0],
                            S::as_simd_f64s(&self.acc[(a + 1) * kz + b..(a + 1) * kz + b + w]).0[0],
                            S::as_simd_f64s(&self.acc[(a + 2) * kz + b..(a + 2) * kz + b + w]).0[0],
                            S::as_simd_f64s(&self.acc[(a + 3) * kz + b..(a + 3) * kz + b + w]).0[0],
                        )
                    };
                    let xm4 = self
                        .x_means
                        .map(|xm| [xm[a], xm[a + 1], xm[a + 2], xm[a + 3]]);

                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let z_off = i * kz_data + b;
                        let mut zv = S::as_simd_f64s(&self.z[z_off..z_off + w]).0[0];
                        if let Some(zm) = zmv {
                            zv = simd.sub_f64s(zv, zm);
                        }
                        let x_off = i * kx_data + a;
                        let mut x0 = self.x[x_off];
                        let mut x1 = self.x[x_off + 1];
                        let mut x2 = self.x[x_off + 2];
                        let mut x3 = self.x[x_off + 3];
                        if let Some(xm) = xm4 {
                            x0 -= xm[0];
                            x1 -= xm[1];
                            x2 -= xm[2];
                            x3 -= xm[3];
                        }
                        match self.w {
                            WeightSlice::Unweighted => {}
                            WeightSlice::Scalar(sw) => {
                                x0 *= sw;
                                x1 *= sw;
                                x2 *= sw;
                                x3 *= sw;
                            }
                            WeightSlice::Vector(ws) => {
                                let wi = ws[i];
                                x0 *= wi;
                                x1 *= wi;
                                x2 *= wi;
                                x3 *= wi;
                            }
                        }
                        s0 = simd.add_f64s(s0, simd.mul_f64s(simd.splat_f64s(x0), zv));
                        s1 = simd.add_f64s(s1, simd.mul_f64s(simd.splat_f64s(x1), zv));
                        s2 = simd.add_f64s(s2, simd.mul_f64s(simd.splat_f64s(x2), zv));
                        s3 = simd.add_f64s(s3, simd.mul_f64s(simd.splat_f64s(x3), zv));
                    }

                    for (r, sv) in [(0, s0), (1, s1), (2, s2), (3, s3)] {
                        let off = (a + r) * kz + b;
                        if is_last {
                            let fin = canonicalize_vec(simd, sv, max_v, miss_v, &mut all_ok);
                            RealMatrix::write_canonical_lanes(
                                &mut self.out[off..off + w],
                                bytemuck::cast_slice(core::slice::from_ref(&fin)),
                            );
                        } else {
                            self.acc[off..off + w]
                                .copy_from_slice(bytemuck::cast_slice(core::slice::from_ref(&sv)));
                        }
                    }
                    a += 4;
                }

                let a_limit = if symmetric { a_data_limit } else { kx };
                while a < a_limit {
                    let off = a * kz + b;
                    let mut sv = if is_first {
                        zero_v
                    } else {
                        S::as_simd_f64s(&self.acc[off..off + w]).0[0]
                    };
                    let xm = if a < kx_data {
                        self.x_means.map(|m| m[a])
                    } else {
                        None
                    };
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let z_off = i * kz_data + b;
                        let mut zv = S::as_simd_f64s(&self.z[z_off..z_off + w]).0[0];
                        if let Some(zm) = zmv {
                            zv = simd.sub_f64s(zv, zm);
                        }
                        let xv = if a < kx_data {
                            match xm {
                                Some(m) => self.x[i * kx_data + a] - m,
                                None => self.x[i * kx_data + a],
                            }
                        } else {
                            self.x_const_val
                        };
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => xv * sw,
                            WeightSlice::Vector(ws) => xv * ws[i],
                        };
                        sv = simd.add_f64s(sv, simd.mul_f64s(simd.splat_f64s(xa), zv));
                    }
                    if is_last {
                        let fin = canonicalize_vec(simd, sv, max_v, miss_v, &mut all_ok);
                        RealMatrix::write_canonical_lanes(
                            &mut self.out[off..off + w],
                            bytemuck::cast_slice(core::slice::from_ref(&fin)),
                        );
                    } else {
                        self.acc[off..off + w]
                            .copy_from_slice(bytemuck::cast_slice(core::slice::from_ref(&sv)));
                    }
                    a += 1;
                }
                b += w;
            }

            for j in b..kz {
                let is_z_const = j == kz_data;
                let zm = if !is_z_const {
                    self.z_means.map(|m| m[j])
                } else {
                    None
                };
                let a_limit = if symmetric { (j + 1).min(kx) } else { kx };
                let a_data_limit = a_limit.min(kx_data);
                let mut a = 0;
                while a + 4 <= a_data_limit {
                    let (mut s0, mut s1, mut s2, mut s3) = if is_first {
                        (0.0, 0.0, 0.0, 0.0)
                    } else {
                        (
                            self.acc[a * kz + j],
                            self.acc[(a + 1) * kz + j],
                            self.acc[(a + 2) * kz + j],
                            self.acc[(a + 3) * kz + j],
                        )
                    };
                    let xm4 = self
                        .x_means
                        .map(|xm| [xm[a], xm[a + 1], xm[a + 2], xm[a + 3]]);
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let zv = if is_z_const {
                            self.z_const_val
                        } else {
                            match zm {
                                Some(m) => self.z[i * kz_data + j] - m,
                                None => self.z[i * kz_data + j],
                            }
                        };
                        let x_off = i * kx_data + a;
                        let mut x0 = self.x[x_off];
                        let mut x1 = self.x[x_off + 1];
                        let mut x2 = self.x[x_off + 2];
                        let mut x3 = self.x[x_off + 3];
                        if let Some(xm) = xm4 {
                            x0 -= xm[0];
                            x1 -= xm[1];
                            x2 -= xm[2];
                            x3 -= xm[3];
                        }
                        match self.w {
                            WeightSlice::Unweighted => {}
                            WeightSlice::Scalar(sw) => {
                                x0 *= sw;
                                x1 *= sw;
                                x2 *= sw;
                                x3 *= sw;
                            }
                            WeightSlice::Vector(ws) => {
                                let wi = ws[i];
                                x0 *= wi;
                                x1 *= wi;
                                x2 *= wi;
                                x3 *= wi;
                            }
                        }
                        s0 += x0 * zv;
                        s1 += x1 * zv;
                        s2 += x2 * zv;
                        s3 += x3 * zv;
                    }
                    for (r, sv) in [(0, s0), (1, s1), (2, s2), (3, s3)] {
                        let idx = (a + r) * kz + j;
                        if is_last {
                            let cell = MataReal::new(sv);
                            if cell.is_missing() {
                                tail_missing = true;
                            }
                            self.out[idx] = cell;
                        } else {
                            self.acc[idx] = sv;
                        }
                    }
                    a += 4;
                }
                while a < a_limit {
                    let idx = a * kz + j;
                    let mut sv = if is_first { 0.0 } else { self.acc[idx] };
                    let xm = if a < kx_data {
                        self.x_means.map(|m| m[a])
                    } else {
                        None
                    };
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let zv = if is_z_const {
                            self.z_const_val
                        } else {
                            match zm {
                                Some(m) => self.z[i * kz_data + j] - m,
                                None => self.z[i * kz_data + j],
                            }
                        };
                        let xv = if a < kx_data {
                            match xm {
                                Some(m) => self.x[i * kx_data + a] - m,
                                None => self.x[i * kx_data + a],
                            }
                        } else {
                            self.x_const_val
                        };
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => xv * sw,
                            WeightSlice::Vector(ws) => xv * ws[i],
                        };
                        sv += xa * zv;
                    }
                    if is_last {
                        let cell = MataReal::new(sv);
                        if cell.is_missing() {
                            tail_missing = true;
                        }
                        self.out[idx] = cell;
                    } else {
                        self.acc[idx] = sv;
                    }
                    a += 1;
                }
            }
            b_start = b_end;
        }

        if symmetric {
            for a in 0..kx {
                for j in (a + 1)..kz {
                    self.out[j * kz + a] = self.out[a * kz + j];
                }
            }
        }

        tail_missing || mask_has_any_false(simd, all_ok)
    }
}

/// Cache- and register-blocked, 100% bit-identical (`to_bits()`) Neumaier compensated `quadcross`
/// / `quadcrossdev` kernel (`quad = true`).
///
/// Accumulates in exact ascending row order `i = 0..n` (or `valid_rows`) using the exact 5-op
/// non-FMA Neumaier addition (`quad_add_vec` / `quad_add_scalar`), holding 4-row `(sum, comp)`
/// SIMD accumulators in registers across `IB = 128`-row blocks so `X` and `Z` stream once from
/// cache while `sum`/`comp` memory traffic drops 128x. Unweighted `X === Z` exploits bitwise
/// commutativity `x[i,a] * x[i,b] == x[i,b] * x[i,a]` to skip the strict lower triangle.
struct QuadCrossSimdOp<'a> {
    n: usize,
    kx_data: usize,
    kz_data: usize,
    kx: usize,
    kz: usize,
    x: &'a [f64],
    z: &'a [f64],
    z_constant: bool,
    x_means: Option<&'a [f64]>,
    z_means: Option<&'a [f64]>,
    x_const_val: f64,
    z_const_val: f64,
    w: WeightSlice<'a>,
    valid_rows: Option<&'a [usize]>,
    symmetric: bool,
    sum_buf: &'a mut [f64],
    comp_buf: &'a mut [f64],
    out: &'a mut [MataReal],
}

const QUAD_CROSS_IB: usize = 128;

impl WithSimd for QuadCrossSimdOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let w = S::F64_LANES;
        let zero_v = simd.splat_f64s(0.0);
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        let mut tail_missing = false;

        let total_rows = self.valid_rows.map_or(self.n, <[usize]>::len);
        let kx_data = self.kx_data;
        let kz_data = self.kz_data;
        let kx = self.kx;
        let kz = self.kz;
        let symmetric = self.symmetric;

        // Specialized `kz_data == 1` (`quadcross(X, y)`): vectorize across rows `a = 0, w, 2w...`
        // of `X`, keeping `(x_val * wi) * z_val` parenthesization exact.
        if kz_data == 1 && !symmetric && kx_data >= w && w <= 16 {
            let mut b_start = 0;
            while b_start < total_rows {
                let b_end = (b_start + QUAD_CROSS_IB).min(total_rows);
                let is_first = b_start == 0;
                let is_last = b_end == total_rows;

                let mut a = 0;
                while a + w <= kx_data {
                    let (mut sv0, mut cv0) = if is_first {
                        (zero_v, zero_v)
                    } else {
                        let mut s_arr = [0.0f64; 16];
                        let mut c_arr = [0.0f64; 16];
                        for lane in 0..w {
                            s_arr[lane] = self.sum_buf[(a + lane) * kz];
                            c_arr[lane] = self.comp_buf[(a + lane) * kz];
                        }
                        (
                            S::as_simd_f64s(&s_arr[..w]).0[0],
                            S::as_simd_f64s(&c_arr[..w]).0[0],
                        )
                    };
                    let (mut svc, mut cvc) = if !self.z_constant || is_first {
                        (zero_v, zero_v)
                    } else {
                        let mut s_arr = [0.0f64; 16];
                        let mut c_arr = [0.0f64; 16];
                        for lane in 0..w {
                            s_arr[lane] = self.sum_buf[(a + lane) * kz + 1];
                            c_arr[lane] = self.comp_buf[(a + lane) * kz + 1];
                        }
                        (
                            S::as_simd_f64s(&s_arr[..w]).0[0],
                            S::as_simd_f64s(&c_arr[..w]).0[0],
                        )
                    };
                    let xmv = self.x_means.map(|xm| S::as_simd_f64s(&xm[a..a + w]).0[0]);
                    let zm0 = self.z_means.map_or(0.0, |zm| zm[0]);
                    let zc_v = simd.splat_f64s(self.z_const_val);

                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let mut xv =
                            S::as_simd_f64s(&self.x[i * kx_data + a..i * kx_data + a + w]).0[0];
                        if let Some(xm) = xmv {
                            xv = simd.sub_f64s(xv, xm);
                        }
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => simd.mul_f64s(xv, simd.splat_f64s(sw)),
                            WeightSlice::Vector(ws) => simd.mul_f64s(xv, simd.splat_f64s(ws[i])),
                        };
                        let z_val = if self.z_means.is_some() {
                            self.z[i] - zm0
                        } else {
                            self.z[i]
                        };
                        let p0 = simd.mul_f64s(xa, simd.splat_f64s(z_val));
                        (sv0, cv0) = quad_add_vec(simd, sv0, cv0, p0);
                        if self.z_constant {
                            let pc = simd.mul_f64s(xa, zc_v);
                            (svc, cvc) = quad_add_vec(simd, svc, cvc, pc);
                        }
                    }

                    if is_last {
                        let fin0 = canonicalize_vec(
                            simd,
                            simd.add_f64s(sv0, cv0),
                            max_v,
                            miss_v,
                            &mut all_ok,
                        );
                        let lanes0: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&fin0));
                        if kz == 1 {
                            RealMatrix::write_canonical_lanes(&mut self.out[a..a + w], lanes0);
                        } else {
                            let finc = canonicalize_vec(
                                simd,
                                simd.add_f64s(svc, cvc),
                                max_v,
                                miss_v,
                                &mut all_ok,
                            );
                            let lanesc: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&finc));
                            for lane in 0..w {
                                RealMatrix::write_canonical_lanes(
                                    &mut self.out[(a + lane) * kz..(a + lane) * kz + 1],
                                    &lanes0[lane..lane + 1],
                                );
                                RealMatrix::write_canonical_lanes(
                                    &mut self.out[(a + lane) * kz + 1..(a + lane) * kz + 2],
                                    &lanesc[lane..lane + 1],
                                );
                            }
                        }
                    } else {
                        let s0: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&sv0));
                        let c0: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&cv0));
                        for lane in 0..w {
                            self.sum_buf[(a + lane) * kz] = s0[lane];
                            self.comp_buf[(a + lane) * kz] = c0[lane];
                        }
                        if self.z_constant {
                            let sc: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&svc));
                            let cc: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&cvc));
                            for lane in 0..w {
                                self.sum_buf[(a + lane) * kz + 1] = sc[lane];
                                self.comp_buf[(a + lane) * kz + 1] = cc[lane];
                            }
                        }
                    }
                    a += w;
                }

                // Remaining tail rows `a..kx` (including optional `x_constant`) in scalar.
                let zm0 = self.z_means.map_or(0.0, |zm| zm[0]);
                for ar in a..kx {
                    let (mut s0, mut c0) = if is_first {
                        (0.0, 0.0)
                    } else {
                        (self.sum_buf[ar * kz], self.comp_buf[ar * kz])
                    };
                    let (mut sc, mut cc) = if !self.z_constant || is_first {
                        (0.0, 0.0)
                    } else {
                        (self.sum_buf[ar * kz + 1], self.comp_buf[ar * kz + 1])
                    };
                    let xm = if ar < kx_data {
                        self.x_means.map(|m| m[ar])
                    } else {
                        None
                    };
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let xv = if ar < kx_data {
                            match xm {
                                Some(m) => self.x[i * kx_data + ar] - m,
                                None => self.x[i * kx_data + ar],
                            }
                        } else {
                            self.x_const_val
                        };
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => xv * sw,
                            WeightSlice::Vector(ws) => xv * ws[i],
                        };
                        let zv = if self.z_means.is_some() {
                            self.z[i] - zm0
                        } else {
                            self.z[i]
                        };
                        quad_add_scalar(&mut s0, &mut c0, xa * zv);
                        if self.z_constant {
                            quad_add_scalar(&mut sc, &mut cc, xa * self.z_const_val);
                        }
                    }
                    if is_last {
                        let cell0 = MataReal::new(s0 + c0);
                        if cell0.is_missing() {
                            tail_missing = true;
                        }
                        self.out[ar * kz] = cell0;
                        if self.z_constant {
                            let cellc = MataReal::new(sc + cc);
                            if cellc.is_missing() {
                                tail_missing = true;
                            }
                            self.out[ar * kz + 1] = cellc;
                        }
                    } else {
                        self.sum_buf[ar * kz] = s0;
                        self.comp_buf[ar * kz] = c0;
                        if self.z_constant {
                            self.sum_buf[ar * kz + 1] = sc;
                            self.comp_buf[ar * kz + 1] = cc;
                        }
                    }
                }
                b_start = b_end;
            }
            return tail_missing || mask_has_any_false(simd, all_ok);
        }

        // General 2D `i`-blocked, 2-row × `w`-col register-blocked Neumaier `QuadSum` kernel
        // (2 rows keeps all 4 live YMM accumulators + temporaries inside 16 AVX2 registers with
        // zero stack spills, preserving exact ascending-`i` non-FMA Neumaier order).
        let mut b_start = 0;
        while b_start < total_rows {
            let b_end = (b_start + QUAD_CROSS_IB).min(total_rows);
            let is_first = b_start == 0;
            let is_last = b_end == total_rows;

            // 1. Vectorized `w`-wide column strips `b..b+w` inside `0..kz_data`.
            let mut b = 0;
            while b + w <= kz_data {
                let zmv = self.z_means.map(|zm| S::as_simd_f64s(&zm[b..b + w]).0[0]);
                // In symmetric mode, only rows `a < b + w` touch the upper triangle `(a <= j)`.
                let a_data_limit = if symmetric {
                    (b + w).min(kx_data)
                } else {
                    kx_data
                };
                let mut a = 0;
                while a + 2 <= a_data_limit {
                    let (mut s0, mut c0, mut s1, mut c1) = if is_first {
                        (zero_v, zero_v, zero_v, zero_v)
                    } else {
                        (
                            S::as_simd_f64s(&self.sum_buf[a * kz + b..a * kz + b + w]).0[0],
                            S::as_simd_f64s(&self.comp_buf[a * kz + b..a * kz + b + w]).0[0],
                            S::as_simd_f64s(&self.sum_buf[(a + 1) * kz + b..(a + 1) * kz + b + w])
                                .0[0],
                            S::as_simd_f64s(&self.comp_buf[(a + 1) * kz + b..(a + 1) * kz + b + w])
                                .0[0],
                        )
                    };
                    let xm2 = self.x_means.map(|xm| [xm[a], xm[a + 1]]);

                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let z_off = i * kz_data + b;
                        let mut zv = S::as_simd_f64s(&self.z[z_off..z_off + w]).0[0];
                        if let Some(zm) = zmv {
                            zv = simd.sub_f64s(zv, zm);
                        }
                        let x_off = i * kx_data + a;
                        let mut x0 = self.x[x_off];
                        let mut x1 = self.x[x_off + 1];
                        if let Some(xm) = xm2 {
                            x0 -= xm[0];
                            x1 -= xm[1];
                        }
                        match self.w {
                            WeightSlice::Unweighted => {}
                            WeightSlice::Scalar(sw) => {
                                x0 *= sw;
                                x1 *= sw;
                            }
                            WeightSlice::Vector(ws) => {
                                let wi = ws[i];
                                x0 *= wi;
                                x1 *= wi;
                            }
                        }
                        (s0, c0) =
                            quad_add_vec(simd, s0, c0, simd.mul_f64s(simd.splat_f64s(x0), zv));
                        (s1, c1) =
                            quad_add_vec(simd, s1, c1, simd.mul_f64s(simd.splat_f64s(x1), zv));
                    }

                    for (r, (sv, cv)) in [(0, (s0, c0)), (1, (s1, c1))] {
                        let off = (a + r) * kz + b;
                        if is_last {
                            let fin = canonicalize_vec(
                                simd,
                                simd.add_f64s(sv, cv),
                                max_v,
                                miss_v,
                                &mut all_ok,
                            );
                            RealMatrix::write_canonical_lanes(
                                &mut self.out[off..off + w],
                                bytemuck::cast_slice(core::slice::from_ref(&fin)),
                            );
                        } else {
                            self.sum_buf[off..off + w]
                                .copy_from_slice(bytemuck::cast_slice(core::slice::from_ref(&sv)));
                            self.comp_buf[off..off + w]
                                .copy_from_slice(bytemuck::cast_slice(core::slice::from_ref(&cv)));
                        }
                    }
                    a += 2;
                }

                // Remaining rows `a..a_limit` (including optional `x_constant` when `!symmetric`).
                let a_limit = if symmetric { a_data_limit } else { kx };
                while a < a_limit {
                    let off = a * kz + b;
                    let (mut sv, mut cv) = if is_first {
                        (zero_v, zero_v)
                    } else {
                        (
                            S::as_simd_f64s(&self.sum_buf[off..off + w]).0[0],
                            S::as_simd_f64s(&self.comp_buf[off..off + w]).0[0],
                        )
                    };
                    let xm = if a < kx_data {
                        self.x_means.map(|m| m[a])
                    } else {
                        None
                    };
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let z_off = i * kz_data + b;
                        let mut zv = S::as_simd_f64s(&self.z[z_off..z_off + w]).0[0];
                        if let Some(zm) = zmv {
                            zv = simd.sub_f64s(zv, zm);
                        }
                        let xv = if a < kx_data {
                            match xm {
                                Some(m) => self.x[i * kx_data + a] - m,
                                None => self.x[i * kx_data + a],
                            }
                        } else {
                            self.x_const_val
                        };
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => xv * sw,
                            WeightSlice::Vector(ws) => xv * ws[i],
                        };
                        (sv, cv) =
                            quad_add_vec(simd, sv, cv, simd.mul_f64s(simd.splat_f64s(xa), zv));
                    }
                    if is_last {
                        let fin = canonicalize_vec(
                            simd,
                            simd.add_f64s(sv, cv),
                            max_v,
                            miss_v,
                            &mut all_ok,
                        );
                        RealMatrix::write_canonical_lanes(
                            &mut self.out[off..off + w],
                            bytemuck::cast_slice(core::slice::from_ref(&fin)),
                        );
                    } else {
                        self.sum_buf[off..off + w]
                            .copy_from_slice(bytemuck::cast_slice(core::slice::from_ref(&sv)));
                        self.comp_buf[off..off + w]
                            .copy_from_slice(bytemuck::cast_slice(core::slice::from_ref(&cv)));
                    }
                    a += 1;
                }
                b += w;
            }

            // 2. Scalar tail columns `b..kz` (including optional `z_constant` at `kz_data`).
            for j in b..kz {
                let is_z_const = j == kz_data;
                let zm = if !is_z_const {
                    self.z_means.map(|m| m[j])
                } else {
                    None
                };
                let a_limit = if symmetric { (j + 1).min(kx) } else { kx };
                let a_data_limit = a_limit.min(kx_data);
                let mut a = 0;
                while a + 4 <= a_data_limit {
                    let (mut s0, mut c0, mut s1, mut c1, mut s2, mut c2, mut s3, mut c3) =
                        if is_first {
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                        } else {
                            (
                                self.sum_buf[a * kz + j],
                                self.comp_buf[a * kz + j],
                                self.sum_buf[(a + 1) * kz + j],
                                self.comp_buf[(a + 1) * kz + j],
                                self.sum_buf[(a + 2) * kz + j],
                                self.comp_buf[(a + 2) * kz + j],
                                self.sum_buf[(a + 3) * kz + j],
                                self.comp_buf[(a + 3) * kz + j],
                            )
                        };
                    let xm4 = self
                        .x_means
                        .map(|xm| [xm[a], xm[a + 1], xm[a + 2], xm[a + 3]]);
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let zv = if is_z_const {
                            self.z_const_val
                        } else {
                            match zm {
                                Some(m) => self.z[i * kz_data + j] - m,
                                None => self.z[i * kz_data + j],
                            }
                        };
                        let x_off = i * kx_data + a;
                        let mut x0 = self.x[x_off];
                        let mut x1 = self.x[x_off + 1];
                        let mut x2 = self.x[x_off + 2];
                        let mut x3 = self.x[x_off + 3];
                        if let Some(xm) = xm4 {
                            x0 -= xm[0];
                            x1 -= xm[1];
                            x2 -= xm[2];
                            x3 -= xm[3];
                        }
                        match self.w {
                            WeightSlice::Unweighted => {}
                            WeightSlice::Scalar(sw) => {
                                x0 *= sw;
                                x1 *= sw;
                                x2 *= sw;
                                x3 *= sw;
                            }
                            WeightSlice::Vector(ws) => {
                                let wi = ws[i];
                                x0 *= wi;
                                x1 *= wi;
                                x2 *= wi;
                                x3 *= wi;
                            }
                        }
                        quad_add_scalar(&mut s0, &mut c0, x0 * zv);
                        quad_add_scalar(&mut s1, &mut c1, x1 * zv);
                        quad_add_scalar(&mut s2, &mut c2, x2 * zv);
                        quad_add_scalar(&mut s3, &mut c3, x3 * zv);
                    }
                    for (r, (sv, cv)) in
                        [(0, (s0, c0)), (1, (s1, c1)), (2, (s2, c2)), (3, (s3, c3))]
                    {
                        let idx = (a + r) * kz + j;
                        if is_last {
                            let cell = MataReal::new(sv + cv);
                            if cell.is_missing() {
                                tail_missing = true;
                            }
                            self.out[idx] = cell;
                        } else {
                            self.sum_buf[idx] = sv;
                            self.comp_buf[idx] = cv;
                        }
                    }
                    a += 4;
                }
                while a < a_limit {
                    let idx = a * kz + j;
                    let (mut sv, mut cv) = if is_first {
                        (0.0, 0.0)
                    } else {
                        (self.sum_buf[idx], self.comp_buf[idx])
                    };
                    let xm = if a < kx_data {
                        self.x_means.map(|m| m[a])
                    } else {
                        None
                    };
                    for pos in b_start..b_end {
                        let i = self.valid_rows.map_or(pos, |vr| vr[pos]);
                        let zv = if is_z_const {
                            self.z_const_val
                        } else {
                            match zm {
                                Some(m) => self.z[i * kz_data + j] - m,
                                None => self.z[i * kz_data + j],
                            }
                        };
                        let xv = if a < kx_data {
                            match xm {
                                Some(m) => self.x[i * kx_data + a] - m,
                                None => self.x[i * kx_data + a],
                            }
                        } else {
                            self.x_const_val
                        };
                        let xa = match self.w {
                            WeightSlice::Unweighted => xv,
                            WeightSlice::Scalar(sw) => xv * sw,
                            WeightSlice::Vector(ws) => xv * ws[i],
                        };
                        quad_add_scalar(&mut sv, &mut cv, xa * zv);
                    }
                    if is_last {
                        let cell = MataReal::new(sv + cv);
                        if cell.is_missing() {
                            tail_missing = true;
                        }
                        self.out[idx] = cell;
                    } else {
                        self.sum_buf[idx] = sv;
                        self.comp_buf[idx] = cv;
                    }
                    a += 1;
                }
            }

            b_start = b_end;
        }

        if symmetric {
            for a in 0..kx {
                for j in (a + 1)..kz {
                    self.out[j * kz + a] = self.out[a * kz + j];
                }
            }
        }

        tail_missing || mask_has_any_false(simd, all_ok)
    }
}

/// Build padded mean slices matching `CrossSide::mean_at` (positions past `m.len()` read as 0.0).
fn build_cross_means(
    m_opt: Option<&RealMatrix>,
    data_cols: usize,
) -> MataResult<(Option<Vec<f64>>, f64)> {
    let Some(m) = m_opt else {
        return Ok((None, 1.0));
    };
    let mf = m
        .as_finite_f64_slice()
        .expect("cross SIMD requires missing-free means");
    let mut buf = alloc_filled(1, data_cols, 0.0f64)?;
    let copy_len = data_cols.min(mf.len());
    buf[..copy_len].copy_from_slice(&mf[..copy_len]);
    let const_mean = mf.get(data_cols).copied().unwrap_or(0.0);
    Ok((Some(buf), 1.0 - const_mean))
}

/// Collect ascending complete-row indices when at least one of `(X, w, Z)` contains missings.
fn build_valid_cross_rows(
    n: usize,
    x: &CrossSide<'_>,
    w: Option<&RealMatrix>,
    z: &CrossSide<'_>,
) -> MataResult<Vec<usize>> {
    let x_has = x.data.has_missing();
    let z_has = z.data.has_missing();
    let w_slice = w.filter(|wm| !wm.is_scalar()).map(RealMatrix::as_slice);
    let w_has = w.is_some_and(|wm| !wm.is_scalar() && wm.has_missing());
    let x_raw = RealMatrix::raw_slice_as_f64(x.data.as_slice());
    let z_raw = RealMatrix::raw_slice_as_f64(z.data.as_slice());
    let kx_data = x.data.cols();
    let kz_data = z.data.cols();
    let mut rows = alloc_elements::<usize>(1, n)?;
    for i in 0..n {
        if w_has && w_slice.is_some_and(|ws| ws[i].is_missing()) {
            continue;
        }
        if x_has
            && !x_raw[i * kx_data..(i + 1) * kx_data]
                .iter()
                .all(|&v| v.abs() <= MAX_MATA_DOUBLE)
        {
            continue;
        }
        if z_has
            && !z_raw[i * kz_data..(i + 1) * kz_data]
                .iter()
                .all(|&v| v.abs() <= MAX_MATA_DOUBLE)
        {
            continue;
        }
        rows.push(i);
    }
    Ok(rows)
}

fn cross_means_bits_eq(x_means: &Option<Vec<f64>>, z_means: &Option<Vec<f64>>) -> bool {
    match (x_means, z_means) {
        (None, None) => true,
        (Some(xm), Some(zm)) => {
            xm.len() == zm.len()
                && xm
                    .iter()
                    .zip(zm.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        }
        _ => false,
    }
}

/// Output-vectorized `IB = 128` 4-row × `w`-col register-blocked `cross()` / `crossdev()`
/// (`quad = false`) over finite or partial-missing inputs (skipping incomplete rows once up front).
///
/// Allocates zero `Vec<usize>` row indices when missing-free, zero scratch `acc` when
/// `total_rows <= 128`, never materializes `diag(w)`, and preserves exact `(x[i,a] * wi) * z[i,b]`
/// accumulation order in `i = 0..n` (matching Ref bit-for-bit, including unweighted `X'X` symmetry).
pub(crate) fn cross_finite_simd(
    x: CrossSide<'_>,
    w: Option<&RealMatrix>,
    z: CrossSide<'_>,
) -> MataResult<(RealMatrix, bool)> {
    let n = x.data.rows();
    let kx_data = x.data.cols();
    let kz_data = z.data.cols();
    let kx = x.checked_width()?;
    let kz = z.checked_width()?;
    debug_assert!(
        n > 0
            && kx > 0
            && kz > 0
            && x.data.rows() == z.data.rows()
            && !x.data.is_scalar()
            && !z.data.is_scalar()
    );

    if w.is_some_and(|wm| wm.is_scalar() && wm.has_missing()) {
        return Ok((Matrix::filled(kx, kz, MataReal::ZERO)?, false));
    }
    let any_missing =
        x.data.has_missing() || z.data.has_missing() || w.is_some_and(RealMatrix::has_missing);
    let valid_rows = if any_missing {
        let vr = build_valid_cross_rows(n, &x, w, &z)?;
        if vr.is_empty() {
            return Ok((Matrix::filled(kx, kz, MataReal::ZERO)?, false));
        }
        Some(vr)
    } else {
        None
    };

    let xf = RealMatrix::raw_slice_as_f64(x.data.as_slice());
    let zf = RealMatrix::raw_slice_as_f64(z.data.as_slice());
    let ws = match w {
        None => WeightSlice::Unweighted,
        Some(wm) if wm.is_scalar() => WeightSlice::Scalar(wm.as_slice()[0].to_stata_double()),
        Some(wm) => WeightSlice::Vector(RealMatrix::raw_slice_as_f64(wm.as_slice())),
    };

    let (x_means, x_const_val) = build_cross_means(x.mean, kx_data)?;
    let (z_means, z_const_val) = build_cross_means(z.mean, kz_data)?;

    let symmetric = matches!(ws, WeightSlice::Unweighted)
        && std::ptr::eq(xf.as_ptr(), zf.as_ptr())
        && kx_data == kz_data
        && x.constant == z.constant
        && cross_means_bits_eq(&x_means, &z_means)
        && x_const_val.to_bits() == z_const_val.to_bits();

    let total_rows = valid_rows.as_ref().map_or(n, Vec::len);
    let mut acc = if total_rows > QUAD_CROSS_IB {
        alloc_filled(kx, kz, 0.0f64)?
    } else {
        Vec::new()
    };
    let mut out = alloc_filled(kx, kz, MataReal::ZERO)?;
    let has_missing = arch().dispatch(CrossSimdOp {
        n,
        kx_data,
        kz_data,
        kx,
        kz,
        x: xf,
        z: zf,
        z_constant: z.constant,
        x_means: x_means.as_deref(),
        z_means: z_means.as_deref(),
        x_const_val,
        z_const_val,
        w: ws,
        valid_rows: valid_rows.as_deref(),
        symmetric,
        acc: &mut acc,
        out: &mut out,
    });
    let used_simd = kz_data >= 2 || (kz_data == 1 && !symmetric && kx_data >= 2);
    Ok((
        RealMatrix::from_certified_vec(kx, kz, out, has_missing)?,
        used_simd,
    ))
}

/// `quadcross()` of matrices that are almost all zeros, such as designs with many indicators:
/// only products of two numbers other than zero are added, row after row. A compensated sum starts
/// at `+0`, and adding a zero of any sign to it leaves both of its parts as they are, so every cell
/// has the bits of the sum over all rows. `None` if there are too many products for a gain.
fn quad_cross_sparse<'a>(
    x: CrossSide<'a>,
    w: &WeightSlice<'_>,
    z: CrossSide<'a>,
    valid_rows: Option<&[usize]>,
) -> MataResult<Option<RealMatrix>> {
    let (kx, kz) = (x.checked_width()?, z.checked_width()?);
    // Looking for the zeros must cost little next to the products.
    if x.mean.is_some() || z.mean.is_some() || kx.saturating_mul(kz) / 8 < kx + kz {
        return Ok(None);
    }
    let n = valid_rows.map_or(x.data.rows(), <[usize]>::len);
    let at = |pos: usize| valid_rows.map_or(pos, |rows| rows[pos]);
    let row = |side: CrossSide<'a>, pos: usize| -> &'a [f64] {
        let k = side.data.cols();
        &RealMatrix::raw_slice_as_f64(side.data.as_slice())[at(pos) * k..][..k]
    };
    let count = |row: &[f64]| row.iter().map(|v| usize::from(*v != 0.0)).sum::<usize>();
    let (mut products, mut entries) = (0usize, (0, 0));
    for pos in 0..n {
        let in_x = count(row(x, pos)) + usize::from(x.constant);
        let in_z = count(row(z, pos)) + usize::from(z.constant);
        products = products.saturating_add(in_x * in_z);
        entries = (entries.0 + in_x, entries.1 + in_z);
    }
    if products > n.saturating_mul(kx.saturating_mul(kz)) / 32 {
        return Ok(None);
    }

    // The entries of X by column, `(row, x * w)`, and those of Z by row, `(column, z)`.
    let mut x_starts = alloc_filled(kx + 1, 1, 0usize)?;
    let mut z_starts = alloc_elements(n + 1, 1)?;
    let mut z_entries = alloc_elements(entries.1, 1)?;
    z_starts.push(0);
    let of_row = |side: CrossSide<'a>, pos: usize, take: &mut dyn FnMut(usize, f64)| {
        for (column, &v) in row(side, pos).iter().enumerate() {
            if v != 0.0 {
                take(column, v);
            }
        }
        if side.constant {
            take(side.data.cols(), 1.0);
        }
    };
    for pos in 0..n {
        of_row(x, pos, &mut |a, _| x_starts[a + 1] += 1);
        of_row(z, pos, &mut |b, v| z_entries.push((b, v)));
        z_starts.push(z_entries.len());
    }
    for a in 0..kx {
        x_starts[a + 1] += x_starts[a];
    }
    let mut x_entries = alloc_filled(entries.0, 1, (0usize, 0.0f64))?;
    let mut next = x_starts.clone();
    let mut finite = true;
    for pos in 0..n {
        let weight = match w {
            WeightSlice::Unweighted => 1.0,
            WeightSlice::Scalar(w) => *w,
            WeightSlice::Vector(w) => w[at(pos)],
        };
        of_row(x, pos, &mut |a, v| {
            let v = v * weight;
            finite &= v.is_finite();
            x_entries[next[a]] = (pos, v);
            next[a] += 1;
        });
    }
    // Infinity times zero is not zero.
    if !finite {
        return Ok(None);
    }

    let mut out = alloc_filled(kx, kz, MataReal::ZERO)?;
    let mut sums = alloc_filled(kz, 1, QuadSum::default())?;
    let mut has_missing = false;
    for (a, cells) in out.chunks_exact_mut(kz).enumerate() {
        let column = &x_entries[x_starts[a]..x_starts[a + 1]];
        if column.is_empty() {
            continue;
        }
        sums.fill(QuadSum::default());
        for &(pos, v) in column {
            for &(b, z) in &z_entries[z_starts[pos]..z_starts[pos + 1]] {
                sums[b].add(v * z);
            }
        }
        for (cell, sum) in cells.iter_mut().zip(&sums) {
            *cell = MataReal::new(sum.value());
            has_missing |= cell.is_missing();
        }
    }
    RealMatrix::from_certified_vec(kx, kz, out, has_missing).map(Some)
}

/// Bit-exact (`to_bits()`) non-reassociating SIMD `quadcross()` / `quadcrossdev()` (`quad = true`)
/// over finite or partial-missing inputs.
pub(crate) fn quad_cross_simd(
    x: CrossSide<'_>,
    w: Option<&RealMatrix>,
    z: CrossSide<'_>,
) -> MataResult<(RealMatrix, bool)> {
    let n = x.data.rows();
    let kx_data = x.data.cols();
    let kz_data = z.data.cols();
    let kx = x.checked_width()?;
    let kz = z.checked_width()?;
    debug_assert!(
        n > 0
            && kx > 0
            && kz > 0
            && x.data.rows() == z.data.rows()
            && !x.data.is_scalar()
            && !z.data.is_scalar()
    );

    if w.is_some_and(|wm| wm.is_scalar() && wm.has_missing()) {
        return Ok((Matrix::filled(kx, kz, MataReal::ZERO)?, false));
    }
    let any_missing =
        x.data.has_missing() || z.data.has_missing() || w.is_some_and(RealMatrix::has_missing);
    let valid_rows = if any_missing {
        let vr = build_valid_cross_rows(n, &x, w, &z)?;
        if vr.is_empty() {
            return Ok((Matrix::filled(kx, kz, MataReal::ZERO)?, false));
        }
        Some(vr)
    } else {
        None
    };

    let xf = RealMatrix::raw_slice_as_f64(x.data.as_slice());
    let zf = RealMatrix::raw_slice_as_f64(z.data.as_slice());
    let ws = match w {
        None => WeightSlice::Unweighted,
        Some(wm) if wm.is_scalar() => WeightSlice::Scalar(wm.as_slice()[0].to_stata_double()),
        Some(wm) => WeightSlice::Vector(RealMatrix::raw_slice_as_f64(wm.as_slice())),
    };

    // Where there is no memory for the lists of entries, the other way may still have enough.
    if let Ok(Some(product)) = quad_cross_sparse(x, &ws, z, valid_rows.as_deref()) {
        return Ok((product, false));
    }

    let (x_means, x_const_val) = build_cross_means(x.mean, kx_data)?;
    let (z_means, z_const_val) = build_cross_means(z.mean, kz_data)?;

    let symmetric = matches!(ws, WeightSlice::Unweighted)
        && std::ptr::eq(xf.as_ptr(), zf.as_ptr())
        && kx_data == kz_data
        && x.constant == z.constant
        && cross_means_bits_eq(&x_means, &z_means)
        && x_const_val.to_bits() == z_const_val.to_bits();

    let total_rows = valid_rows.as_ref().map_or(n, Vec::len);
    let (mut sum_buf, mut comp_buf) = if total_rows > QUAD_CROSS_IB {
        (alloc_filled(kx, kz, 0.0f64)?, alloc_filled(kx, kz, 0.0f64)?)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut out = alloc_filled(kx, kz, MataReal::ZERO)?;
    let has_missing = arch().dispatch(QuadCrossSimdOp {
        n,
        kx_data,
        kz_data,
        kx,
        kz,
        x: xf,
        z: zf,
        z_constant: z.constant,
        x_means: x_means.as_deref(),
        z_means: z_means.as_deref(),
        x_const_val,
        z_const_val,
        w: ws,
        valid_rows: valid_rows.as_deref(),
        symmetric,
        sum_buf: &mut sum_buf,
        comp_buf: &mut comp_buf,
        out: &mut out,
    });
    let used_simd = kz_data >= 2 || (kz_data == 1 && !symmetric && kx_data >= 2);
    Ok((
        RealMatrix::from_certified_vec(kx, kz, out, has_missing)?,
        used_simd,
    ))
}

// ---------------------------------------------------------------------------------------------
// 7d. Compensated likelihood score / information rows (`linalg::QuadScoreInfo`)
// ---------------------------------------------------------------------------------------------

struct QuadScoreInfoOp<'a> {
    x: &'a [f64],
    stride: usize,
    g: &'a [f64],
    h: &'a [f64],
    first: usize,
    sum: &'a mut [f64],
    comp: &'a mut [f64],
}

impl WithSimd for QuadScoreInfoOp<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let stride = self.stride;
        let score_len = if self.first == 0 { stride } else { 0 }.min(self.sum.len());
        let first = self.first.saturating_sub(1);
        let (score, info) = self.sum.split_at_mut(score_len);
        let (score_c, info_c) = self.comp.split_at_mut(score_len);
        for ((xi, &gi), &hi) in self.x.chunks_exact(stride).zip(self.g).zip(self.h) {
            quad_axpy_row(simd, score, score_c, gi, &xi[..score_len]);
            for (a, (row, row_c)) in (first..).zip(
                info.chunks_exact_mut(stride)
                    .zip(info_c.chunks_exact_mut(stride)),
            ) {
                let hx = hi * xi[a];
                if hx != 0.0 {
                    // Whole vectors covering columns `0..=a`; cells above the diagonal are unused.
                    let len = (a + 1).next_multiple_of(S::F64_LANES).min(stride);
                    quad_axpy_row(simd, &mut row[..len], &mut row_c[..len], hx, &xi[..len]);
                }
            }
        }
    }
}

/// Accumulate `g_i * x_i` into row 0 and `(h_i * x_ia) * x_i` into row `a + 1` of the `stride`-wide
/// `(sum, comp)` rows, in ascending `i`. Only columns `0..=a` of row `a + 1` are meaningful.
/// `sum` and `comp` hold the rows from row `first` on.
pub(crate) fn quad_score_info(
    x: &[f64],
    stride: usize,
    g: &[f64],
    h: &[f64],
    first: usize,
    sum: &mut [f64],
    comp: &mut [f64],
) {
    if stride == 0 {
        return;
    }
    arch().dispatch(QuadScoreInfoOp {
        x,
        stride,
        g,
        h,
        first,
        sum,
        comp,
    });
}

// ---------------------------------------------------------------------------------------------
// 7c. SIMD exact-integer subscript validation + `f64 -> usize` index conversion (`fast_ir`)
// ---------------------------------------------------------------------------------------------

struct DimSelIndicesSimdOp<'a> {
    chunk: &'a [f64],
    upper: f64,
    out: &'a mut Vec<usize>,
}

impl WithSimd for DimSelIndicesSimdOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        const MAGIC_F64: f64 = 4_503_599_627_370_496.0; // 2^52 (0x4330_0000_0000_0000)
        const MAGIC_PLUS_ONE: u64 = 0x4330_0000_0000_0001;

        let saved_len = self.out.len();
        let (chunks, tail) = S::as_simd_f64s(self.chunk);
        let one_v = simd.splat_f64s(1.0);
        let upper_v = simd.splat_f64s(self.upper);
        let magic_v = simd.splat_f64s(MAGIC_F64);
        let zero_v = simd.splat_f64s(0.0);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);

        for &v in chunks {
            let shifted = simd.add_f64s(v, magic_v);
            let rounded = simd.sub_f64s(shifted, magic_v);
            let in_bounds = simd.and_m64s(
                simd.greater_than_or_equal_f64s(v, one_v),
                simd.less_than_f64s(v, upper_v),
            );
            let is_exact_int = simd.equal_f64s(rounded, v);
            all_ok = simd.and_m64s(all_ok, simd.and_m64s(in_bounds, is_exact_int));
            let bits = simd.transmute_u64s_f64s(shifted);
            let lanes: &[u64] = bytemuck::cast_slice(core::slice::from_ref(&bits));
            self.out.extend(
                lanes
                    .iter()
                    .map(|&u| u.wrapping_sub(MAGIC_PLUS_ONE) as usize),
            );
        }
        if mask_has_any_false(simd, all_ok) {
            self.out.truncate(saved_len);
            return false;
        }
        for &v in tail {
            let shifted = v + MAGIC_F64;
            let rounded = shifted - MAGIC_F64;
            if !(v >= 1.0 && v < self.upper && rounded == v) {
                self.out.truncate(saved_len);
                return false;
            }
            self.out
                .push(shifted.to_bits().wrapping_sub(MAGIC_PLUS_ONE) as usize);
        }
        true
    }
}

/// Single-pass SIMD bounds validation + 1-based-to-0-based `usize` conversion for exact-integer
/// subscript chunks when `(dim as u64) < (1u64 << 52)`.
///
/// Appends all converted indices to `out` and returns `true` iff every element in `chunk` is an
/// exact integer in `1..=dim`. On any fractional or out-of-bounds element, rolls back `out` to its
/// entry length and returns `false` so the caller falls back to exact left-to-right scalar handling.
#[inline]
pub(crate) fn dim_sel_chunk_to_indices_simd(
    chunk: &[f64],
    dim: usize,
    out: &mut Vec<usize>,
) -> bool {
    debug_assert!((dim as u64) < (1u64 << 52));
    arch().dispatch(DimSelIndicesSimdOp {
        chunk,
        upper: (dim as f64) + 1.0,
        out,
    })
}

// ---------------------------------------------------------------------------------------------
// 7b. Row-outer bit-exact SIMD `panelsum()` (missing-free inputs, non-FMA ascending row order)
// ---------------------------------------------------------------------------------------------

struct PanelSumSimdOp<'a> {
    k: usize,
    x: &'a [f64],
    w: WeightSlice<'a>,
    panels: &'a [(usize, usize)],
    acc: &'a mut [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for PanelSumSimdOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let k = self.k;
        let mut has_missing = false;
        if k == 1 {
            for (r, &(start, end)) in self.panels.iter().enumerate() {
                let mut s = 0.0f64;
                match self.w {
                    WeightSlice::Unweighted => {
                        for &v in &self.x[start..end] {
                            s += v;
                        }
                    }
                    WeightSlice::Scalar(sw) => {
                        for &v in &self.x[start..end] {
                            s += v * sw;
                        }
                    }
                    WeightSlice::Vector(ws) => {
                        for (&v, &wi) in self.x[start..end].iter().zip(&ws[start..end]) {
                            s += v * wi;
                        }
                    }
                }
                let cell = MataReal::new(s);
                if cell.is_missing() {
                    has_missing = true;
                }
                self.out[r] = cell;
            }
            return has_missing;
        }

        for (r, &(start, end)) in self.panels.iter().enumerate() {
            self.acc.fill(0.0);
            match self.w {
                WeightSlice::Unweighted => {
                    for row in start..end {
                        add_row_into(simd, self.acc, &self.x[row * k..(row + 1) * k]);
                    }
                }
                WeightSlice::Scalar(sw) => {
                    for row in start..end {
                        axpy_row(simd, self.acc, sw, &self.x[row * k..(row + 1) * k]);
                    }
                }
                WeightSlice::Vector(ws) => {
                    for (row, &wi) in ws.iter().enumerate().take(end).skip(start) {
                        axpy_row(simd, self.acc, wi, &self.x[row * k..(row + 1) * k]);
                    }
                }
            }
            has_missing |=
                canonicalize_f64_into_reals(simd, self.acc, &mut self.out[r * k..(r + 1) * k]);
        }
        has_missing
    }
}

/// Bit-exact (`to_bits()`) row-outer SIMD `panelsum()` over missing-free `x` and optional `w`.
///
/// Accumulates each panel `(start..end)` in exact ascending row order using separate non-FMA
/// multiply + add (`add_row_into` / `axpy_row`), returning `(result, used_simd)`.
pub(crate) fn panelsum_finite_simd(
    x: &RealMatrix,
    w: Option<&RealMatrix>,
    panels: &[(usize, usize)],
) -> MataResult<(RealMatrix, bool)> {
    let p = panels.len();
    let k = x.cols();
    debug_assert!(p > 0 && k > 0);
    let xf = x
        .as_finite_f64_slice()
        .expect("panelsum_finite_simd requires missing-free x");
    let ws = match w {
        None => WeightSlice::Unweighted,
        Some(wm) if wm.rows() == 1 => WeightSlice::Scalar(wm.as_slice()[0].to_stata_double()),
        Some(wm) => WeightSlice::Vector(
            wm.as_finite_f64_slice()
                .expect("panelsum_finite_simd requires missing-free w"),
        ),
    };
    let mut acc = if k > 1 {
        alloc_filled(1, k, 0.0f64)?
    } else {
        Vec::new()
    };
    let mut out = alloc_filled(p, k, MataReal::ZERO)?;
    let has_missing = arch().dispatch(PanelSumSimdOp {
        k,
        x: xf,
        w: ws,
        panels,
        acc: &mut acc,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(p, k, out, has_missing)?,
        k >= 2,
    ))
}

// ---------------------------------------------------------------------------------------------
// 8. `min`/`max`/`colmin`/`colmax`/`rowmin`/`rowmax` preserving first-value `±0.0` tie bits
// ---------------------------------------------------------------------------------------------

struct ExtremeSliceOp<'a> {
    slice: &'a [f64],
    want_less: bool,
}

impl WithSimd for ExtremeSliceOp<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f64 {
        let (chunks, tail) = S::as_simd_f64s(self.slice);
        let mut best = if let Some((&first, rest)) = chunks.split_first() {
            let mut acc = first;
            if self.want_less {
                for &c in rest {
                    let mask = simd.less_than_f64s(c, acc);
                    acc = simd.select_f64s(mask, c, acc);
                }
            } else {
                for &c in rest {
                    let mask = simd.greater_than_f64s(c, acc);
                    acc = simd.select_f64s(mask, c, acc);
                }
            }
            let lanes: &[f64] = bytemuck::cast_slice(core::slice::from_ref(&acc));
            let mut b = lanes[0];
            for &v in &lanes[1..] {
                if self.want_less {
                    if v < b {
                        b = v;
                    }
                } else if v > b {
                    b = v;
                }
            }
            b
        } else {
            self.slice[0]
        };

        for &v in tail {
            if self.want_less {
                if v < best {
                    best = v;
                }
            } else if v > best {
                best = v;
            }
        }
        best
    }
}

/// Missing-free SIMD `min`/`max` over a contiguous finite slice, preserving exact first-value
/// tie semantics (including `+0.0` vs `-0.0` sign bit).
/// Returns `(value, used_simd)` (`false` when `slice.len() < 8`).
#[inline]
pub(crate) fn extreme_all_finite_simd(slice: &[f64], want_less: bool) -> (MataReal, bool) {
    if slice.is_empty() {
        return (MataReal::MISSING, false);
    }
    if slice.len() < 8 {
        let mut best = slice[0];
        if want_less {
            for &x in &slice[1..] {
                if x < best {
                    best = x;
                }
            }
        } else {
            for &x in &slice[1..] {
                if x > best {
                    best = x;
                }
            }
        }
        return (MataReal::from_canonical_raw(best), false);
    }
    let mut best = arch().dispatch(ExtremeSliceOp { slice, want_less });
    // Every non-zero finite f64 has a unique bit representation; only `0.0` has `{+0.0, -0.0}`.
    // If the numeric extremum is `0.0`, return the first `0.0` in left-to-right order so the
    // exact sign bit matches sequential `extreme_real_slice`.
    if best == 0.0
        && let Some(first_zero) = slice.iter().copied().find(|&x| x == 0.0)
    {
        best = first_zero;
    }
    (MataReal::from_canonical_raw(best), true)
}

/// Missing-free `rowmin`/`rowmax` preserving exact first-value `+0.0`/`-0.0` tie bits.
/// Returns `(result, used_simd)` (`true` iff at least one row dispatched `pulp` SIMD).
pub(crate) fn extreme_row_finite_simd(
    m: &RealMatrix,
    want_less: bool,
) -> MataResult<(RealMatrix, bool)> {
    let (r, k) = m.shape();
    if r == 0 {
        return Ok((Matrix::empty(0, 1)?, false));
    }
    if k == 0 {
        return Ok((Matrix::filled(r, 1, MataReal::MISSING)?, false));
    }
    let xf = m
        .as_finite_f64_slice()
        .expect("extreme_row_finite_simd requires missing-free input");
    let mut out = alloc_filled(r, 1, MataReal::ZERO)?;
    let mut used_simd = false;
    for (dst, row) in out.iter_mut().zip(xf.chunks_exact(k)) {
        let (val, row_simd) = extreme_all_finite_simd(row, want_less);
        *dst = val;
        used_simd |= row_simd;
    }
    Ok((RealMatrix::from_certified_vec(r, 1, out, false)?, used_simd))
}

struct ExtremeColSimdOp<'a> {
    k: usize,
    x: &'a [f64],
    want_less: bool,
    out: &'a mut [MataReal],
}

impl WithSimd for ExtremeColSimdOp<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let mut stack_acc = [0.0f64; STACK_ACC_CAP];
        let mut j0 = 0;
        while j0 < self.k {
            let len = (self.k - j0).min(STACK_ACC_CAP);
            let best = &mut stack_acc[..len];
            let mut rows = self.x.chunks_exact(self.k);
            let first_row = rows.next().expect("non-empty rows");
            best.copy_from_slice(&first_row[j0..j0 + len]);

            // Strict `<` / `>` + `select_f64s` in exact row order `i = 1..r` guarantees the first
            // encountered value always wins on ties, including `+0.0` vs `-0.0`.
            if self.want_less {
                for row in rows {
                    let tile = &row[j0..j0 + len];
                    let (b_chunks, b_tail) = S::as_mut_simd_f64s(best);
                    let (r_chunks, r_tail) = S::as_simd_f64s(tile);
                    for (b, &r) in b_chunks.iter_mut().zip(r_chunks) {
                        let mask = simd.less_than_f64s(r, *b);
                        *b = simd.select_f64s(mask, r, *b);
                    }
                    for (b, &r) in b_tail.iter_mut().zip(r_tail) {
                        if r < *b {
                            *b = r;
                        }
                    }
                }
            } else {
                for row in rows {
                    let tile = &row[j0..j0 + len];
                    let (b_chunks, b_tail) = S::as_mut_simd_f64s(best);
                    let (r_chunks, r_tail) = S::as_simd_f64s(tile);
                    for (b, &r) in b_chunks.iter_mut().zip(r_chunks) {
                        let mask = simd.greater_than_f64s(r, *b);
                        *b = simd.select_f64s(mask, r, *b);
                    }
                    for (b, &r) in b_tail.iter_mut().zip(r_tail) {
                        if r > *b {
                            *b = r;
                        }
                    }
                }
            }

            // All inputs were finite, so every `best[j]` is finite and canonical.
            let out_tile = &mut self.out[j0..j0 + len];
            let (b_chunks, b_tail) = S::as_simd_f64s(best);
            let (out_prefix, out_tail) = out_tile.split_at_mut(b_chunks.len() * S::F64_LANES);
            for (&bv, dst_chunk) in b_chunks
                .iter()
                .zip(out_prefix.chunks_exact_mut(S::F64_LANES))
            {
                RealMatrix::write_canonical_lanes(
                    dst_chunk,
                    bytemuck::cast_slice(core::slice::from_ref(&bv)),
                );
            }
            for (d, &b) in out_tail.iter_mut().zip(b_tail) {
                *d = MataReal::from_canonical_raw(b);
            }
            j0 += len;
        }
    }
}

/// Output-vectorized `colmin`/`colmax` across columns `j = 0..k` in exact row order, preserving
/// first-value `+0.0`/`-0.0` tie bits.
/// Returns `(result, used_simd)` (`true` iff `pulp` SIMD dispatched).
pub(crate) fn extreme_col_finite_simd(
    m: &RealMatrix,
    want_less: bool,
) -> MataResult<(RealMatrix, bool)> {
    let (r, k) = m.shape();
    if k == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    if r == 0 {
        return Ok((Matrix::filled(1, k, MataReal::MISSING)?, false));
    }
    let xf = m
        .as_finite_f64_slice()
        .expect("extreme_col_finite_simd requires missing-free input");
    if k == 1 {
        let (val, used_simd) = extreme_all_finite_simd(xf, want_less);
        return Ok((Matrix::scalar(val), used_simd));
    }
    let mut out = alloc_filled(1, k, MataReal::ZERO)?;
    arch().dispatch(ExtremeColSimdOp {
        k,
        x: xf,
        want_less,
        out: &mut out,
    });
    Ok((RealMatrix::from_certified_vec(1, k, out, false)?, true))
}

// ---------------------------------------------------------------------------------------------
// 9. T05: Bit-identical lane-masked fusion & expression-level lazy transpose kernels
// ---------------------------------------------------------------------------------------------

/// Output-vectorized `A' * b` (`A: k x n`, `b: k x 1` -> `n x 1`) via contiguous `p`-outer SIMD.
struct MatmulTnVecOp<'a> {
    k: usize,
    n: usize,
    a: &'a [f64],
    b: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for MatmulTnVecOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let mut stack_acc = [0.0f64; STACK_ACC_CAP];
        let mut any_missing = false;
        let mut i0 = 0;
        while i0 < self.n {
            let len = (self.n - i0).min(STACK_ACC_CAP);
            let acc = &mut stack_acc[..len];
            acc.fill(0.0);
            for (p, &bp) in self.b.iter().enumerate().take(self.k) {
                let a_tile = &self.a[p * self.n + i0..p * self.n + i0 + len];
                axpy_row(simd, acc, bp, a_tile);
            }
            if canonicalize_f64_into_reals(simd, acc, &mut self.out[i0..i0 + len]) {
                any_missing = true;
            }
            i0 += len;
        }
        any_missing
    }
}

/// Adds `A' * b` for some rows of `A` (`n` columns) and as many cells of `b` to `sums`.
struct AddTnVecOp<'a> {
    a: &'a [f64],
    b: &'a [f64],
    sums: &'a mut [f64],
}

impl WithSimd for AddTnVecOp<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        for (row, &bp) in self.a.chunks_exact(self.sums.len()).zip(self.b) {
            axpy_row(simd, self.sums, bp, row);
        }
    }
}

/// Lazy-transpose `A' * b` (`A: k x n`, `b: k x 1`) for an `A` with missing values.
fn matmul_tn_vec_missing(
    a: &RealMatrix,
    b: &[f64],
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<RealMatrix> {
    let (k, n) = a.shape();
    let depth = (BLOCK_CELLS / n).max(1).min(k);
    let mut sums = alloc_filled(n, 1, 0.0f64)?;
    let mut left = Operand::new(a, n, depth, false, scratch.as_deref_mut())?;
    for (block, b) in b.chunks(depth).enumerate() {
        let start = block * depth;
        arch().dispatch(AddTnVecOp {
            a: left.rows(start..start + b.len()),
            b,
            sums: &mut sums,
        });
    }
    let mut out = take_empty_reals(scratch.as_deref_mut(), n, 1)?;
    out.extend(sums.iter().map(|&s| MataReal::new(s)));
    set_missing(&mut out, &left.missing, &[]);
    if let Some(pool) = scratch {
        pool.recycle_vec(left.tile);
    }
    // At least one cell is missing: that of a column of `A` with a missing value.
    RealMatrix::from_certified_vec(n, 1, out, true)
}

/// Lazy-transpose `A' * B` (`A: k x n`, `B: k x m` -> `n x m`), also with missing values.
/// Preserves exact `p = 0..k` sequential sum order and `+0.0`-seeded accumulators with zero FMA.
pub(crate) fn matmul_tn_simd(
    a: &RealMatrix,
    b: &RealMatrix,
    scratch: Option<&mut ScratchPool>,
) -> MataResult<(RealMatrix, bool)> {
    let (k, n) = a.shape();
    let (kb, m) = b.shape();
    debug_assert_eq!(k, kb);
    if n == 0 || m == 0 {
        return Ok((Matrix::empty(n, m)?, false));
    }
    if k == 0 {
        return Ok((Matrix::filled(n, m, MataReal::ZERO)?, false));
    }
    if m == 1 {
        let Some(bf) = b.as_finite_f64_slice() else {
            return Ok((Matrix::filled(n, 1, MataReal::MISSING)?, false));
        };
        let Some(af) = a.as_finite_f64_slice() else {
            return Ok((matmul_tn_vec_missing(a, bf, scratch)?, true));
        };
        if n == 1 {
            let mut acc = 0.0f64;
            for (&x, &y) in af.iter().zip(bf) {
                acc += x * y;
            }
            return Ok((Matrix::scalar(MataReal::new(acc)), false));
        }
        let mut out = take_overwritten_reals(scratch, n, m)?;
        let has_missing = arch().dispatch(MatmulTnVecOp {
            k,
            n,
            a: af,
            b: bf,
            out: &mut out,
        });
        return Ok((
            RealMatrix::from_certified_vec(n, 1, out, has_missing)?,
            true,
        ));
    }
    if n == 1 && a.has_missing() {
        return Ok((Matrix::filled(1, m, MataReal::MISSING)?, false));
    }
    let product = matmul_blocks((n, k, m), (true, false), a, b, scratch)?;
    Ok((product, true))
}

/// Copies the cells above the diagonal of an `n x n` matrix below it, in squares of 32 cells.
fn copy_upper_to_lower(cells: &mut [MataReal], n: usize) {
    const SIDE: usize = 32;
    for top in (0..n).step_by(SIDE) {
        for left in (top..n).step_by(SIDE) {
            for i in top..(top + SIDE).min(n) {
                for j in left.max(i + 1)..(left + SIDE).min(n) {
                    cells[j * n + i] = cells[i * n + j];
                }
            }
        }
    }
}

/// Cells of the right-hand matrix that a product with a transposed right-hand side turns at a
/// time, when at least eight columns fit: 32 KiB, a level-1 data cache.
const RHS_TILE_CELLS: usize = 4096;
/// The deepest product (`k`) that is worth a tile. It limits the tile to eight columns of this
/// depth, 4 MiB, however wide the matrix is.
const RHS_TILE_MAX_DEPTH: usize = 1 << 16;

/// `A * B'` (`transpose_a == false`, `A: n x k`) or `A' * B'` (`A: k x n`) with `B: m x k`. Turns
/// `B` tile by tile, so that [`MatmulIpjOp`] does the same additions in the same order as a dot
/// product of rows. `None` for shapes where the tile costs more than it saves.
fn matmul_turned_rhs(
    (n, k, m): (usize, usize, usize),
    transpose_a: bool,
    a: &[f64],
    b: &RealMatrix,
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<Option<RealMatrix>> {
    let kernel = |cols: usize, b: &[f64], out: &mut [MataReal]| {
        arch().dispatch(MatmulIpjOp {
            n,
            k,
            m: cols,
            out_cols: m,
            transpose_a,
            a,
            b,
            out,
        })
    };
    let cells = b.as_slice();
    if k == 1 {
        // A column has the same cells as the row that it is turned into.
        let mut out = take_overwritten_reals(scratch, n, m)?;
        let has_missing = kernel(m, RealMatrix::raw_slice_as_f64(cells), &mut out);
        return RealMatrix::from_certified_vec(n, m, out, has_missing).map(Some);
    }
    if n < 4 || k > RHS_TILE_MAX_DEPTH {
        return Ok(None);
    }
    let tile_cols = (RHS_TILE_CELLS / k / 8 * 8).max(8).min(m);
    let mut tile = take_overwritten_reals(scratch.as_deref_mut(), k, tile_cols)?;
    let mut out = take_overwritten_reals(scratch.as_deref_mut(), n, m)?;
    let mut has_missing = false;
    for (t, rows) in cells.chunks(tile_cols * k).enumerate() {
        let cols = rows.len() / k;
        let tile = &mut tile[..rows.len()];
        turn_rows(rows, k, 0..k, tile);
        has_missing |= kernel(
            cols,
            RealMatrix::raw_slice_as_f64(tile),
            &mut out[t * tile_cols..],
        );
    }
    if let Some(pool) = scratch {
        pool.recycle_vec(tile);
    }
    RealMatrix::from_certified_vec(n, m, out, has_missing).map(Some)
}

/// Lazy-transpose `A * B'` (`A: n x k`, `B: m x k`), or `A' * B'` with `transpose_a` (`A: k x n`),
/// also with missing values: [`matmul_blocks`] says what those do.
pub(crate) fn matmul_with_turned_rhs(
    a: &RealMatrix,
    b: &RealMatrix,
    transpose_a: bool,
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<RealMatrix> {
    let product = if transpose_a {
        matmul_tt_finite
    } else {
        matmul_nt_finite
    };
    let (n, k) = if transpose_a {
        (a.cols(), a.rows())
    } else {
        a.shape()
    };
    let size = (n, k, b.rows());
    // The only row of an operand makes the whole product missing.
    if (b.rows() == 1 && b.has_missing()) || (n == 1 && a.has_missing()) {
        return Matrix::filled(n, b.rows(), MataReal::MISSING);
    }
    // With fewer rows it costs more to turn `B` than it saves, and one column needs no blocks.
    if n >= 4 && b.rows() >= 2 && worth_blocks(size) {
        return matmul_blocks(size, (transpose_a, true), a, b, scratch);
    }
    let (a_missing, b_missing) = (a.has_missing(), b.has_missing());
    if !a_missing && !b_missing {
        return product(a, b, scratch);
    }
    // A copy without missing values, and the lines of the product that they make missing.
    let mut cleaned = |x: &RealMatrix, by_column: bool| {
        let (rows, cols) = x.shape();
        let (lines, k) = if by_column {
            (cols, rows)
        } else {
            (rows, cols)
        };
        let mut x = Operand::new(x, lines, k, false, scratch.as_deref_mut())?;
        if by_column {
            x.rows(0..k);
        } else {
            x.columns(0..k);
        }
        let cells = RealMatrix::from_certified_vec(rows, cols, x.tile, false)?;
        MataResult::Ok((cells, x.missing))
    };
    let left = if a_missing {
        Some(cleaned(a, transpose_a)?)
    } else {
        None
    };
    let right = if b_missing {
        Some(cleaned(b, false)?)
    } else {
        None
    };
    let (a, rows) = left.as_ref().map_or((a, &[][..]), |(a, rows)| (a, rows));
    let (b, cols) = right.as_ref().map_or((b, &[][..]), |(b, cols)| (b, cols));
    let out = product(a, b, scratch.as_deref_mut())?;
    let (n, m) = out.shape();
    let mut out = out.into_vec();
    set_missing(&mut out, rows, cols);
    if let Some(pool) = scratch {
        for (copy, _) in [left, right].into_iter().flatten() {
            pool.recycle_vec(copy.into_vec());
        }
    }
    RealMatrix::from_certified_vec(n, m, out, true)
}

/// Lazy-transpose `A * B'` (`A: n x k`, `B: m x k` -> `n x m`) for missing-free `RealMatrix`.
fn matmul_nt_finite(
    a: &RealMatrix,
    b: &RealMatrix,
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<RealMatrix> {
    let (n, k) = a.shape();
    let (m, kb) = b.shape();
    debug_assert_eq!(k, kb);
    if n == 0 || m == 0 {
        return Matrix::empty(n, m);
    }
    if k == 0 {
        return Matrix::filled(n, m, MataReal::ZERO);
    }
    let af = a.as_finite_f64_slice().expect("missing-free a");
    let bf = b.as_finite_f64_slice().expect("missing-free b");
    // 1 x k * (1 x k)' dot product: zero heap allocations, exact L->R order.
    if n == 1 && m == 1 {
        let mut acc = 0.0f64;
        for (&x, &y) in af.iter().zip(bf) {
            acc += x * y;
        }
        return Ok(Matrix::scalar(MataReal::new(acc)));
    }
    // One row on either side: its dot product with every row of the other matrix. The factors of
    // a product may change places.
    if n == 1 || m == 1 {
        let (rows, row) = if m == 1 { (af, bf) } else { (bf, af) };
        let mut out = take_empty_reals(scratch, n, m)?;
        let has_missing = push_row_dots(rows, row, n.max(m), &mut out);
        return RealMatrix::from_certified_vec(n, m, out, has_missing);
    }
    if let Some(out) = matmul_turned_rhs((n, k, m), false, af, b, scratch.as_deref_mut())? {
        return Ok(out);
    }
    let mut out = take_empty_reals(scratch, n, m)?;
    let mut has_missing = false;
    for i in 0..n {
        let a_row = &af[i * k..(i + 1) * k];
        let mut j = 0;
        while j + 4 <= m {
            let b0 = &bf[j * k..(j + 1) * k];
            let b1 = &bf[(j + 1) * k..(j + 2) * k];
            let b2 = &bf[(j + 2) * k..(j + 3) * k];
            let b3 = &bf[(j + 3) * k..(j + 4) * k];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for p in 0..k {
                let ap = a_row[p];
                s0 += ap * b0[p];
                s1 += ap * b1[p];
                s2 += ap * b2[p];
                s3 += ap * b3[p];
            }
            for s in [s0, s1, s2, s3] {
                let cell = MataReal::new(s);
                if cell.is_missing() {
                    has_missing = true;
                }
                out.push(cell);
            }
            j += 4;
        }
        while j < m {
            let bj = &bf[j * k..(j + 1) * k];
            let mut s = 0.0f64;
            for p in 0..k {
                s += a_row[p] * bj[p];
            }
            let cell = MataReal::new(s);
            if cell.is_missing() {
                has_missing = true;
            }
            out.push(cell);
            j += 1;
        }
    }
    RealMatrix::from_certified_vec(n, m, out, has_missing)
}

/// Lazy-transpose `A' * B'` (`A: k x n`, `B: m x k` -> `n x m`) for missing-free `RealMatrix`.
fn matmul_tt_finite(
    a: &RealMatrix,
    b: &RealMatrix,
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<RealMatrix> {
    let (k, n) = a.shape();
    let (m, kb) = b.shape();
    debug_assert_eq!(k, kb);
    if n == 0 || m == 0 {
        return Matrix::empty(n, m);
    }
    if k == 0 {
        return Matrix::filled(n, m, MataReal::ZERO);
    }
    let af = a.as_finite_f64_slice().expect("missing-free a");
    let bf = b.as_finite_f64_slice().expect("missing-free b");
    // (k x 1)' * (1 x k)' dot product: zero heap allocations, exact L->R order.
    if n == 1 && m == 1 {
        let mut acc = 0.0f64;
        for (&x, &y) in af.iter().zip(bf) {
            acc += x * y;
        }
        return Ok(Matrix::scalar(MataReal::new(acc)));
    }
    // One output row: a dot product with every row of `B`. The factors of a product may change
    // places.
    if n == 1 {
        let mut out = take_empty_reals(scratch, 1, m)?;
        let has_missing = push_row_dots(bf, af, m, &mut out);
        return RealMatrix::from_certified_vec(1, m, out, has_missing);
    }
    // One output column: `A' * b`, for which the row `b` has the cells of the column.
    if m == 1 {
        let mut out = take_overwritten_reals(scratch, n, 1)?;
        let has_missing = arch().dispatch(MatmulTnVecOp {
            k,
            n,
            a: af,
            b: bf,
            out: &mut out,
        });
        return RealMatrix::from_certified_vec(n, 1, out, has_missing);
    }
    if let Some(out) = matmul_turned_rhs((n, k, m), true, af, b, scratch.as_deref_mut())? {
        return Ok(out);
    }
    let mut out = take_empty_reals(scratch, n, m)?;
    let mut acc = [0.0f64; STACK_ACC_CAP];
    let mut has_missing = false;
    for i in 0..n {
        let mut j0 = 0;
        while j0 < m {
            let len = (m - j0).min(STACK_ACC_CAP);
            acc[..len].fill(0.0);
            for p in 0..k {
                let ap = af[p * n + i];
                for j in 0..len {
                    acc[j] += ap * bf[(j0 + j) * k + p];
                }
            }
            for &s in &acc[..len] {
                let cell = MataReal::new(s);
                if cell.is_missing() {
                    has_missing = true;
                }
                out.push(cell);
            }
            j0 += len;
        }
    }
    RealMatrix::from_certified_vec(n, m, out, has_missing)
}

struct ColsumProdOp<'a> {
    rows: usize,
    cols: usize,
    x: &'a [f64],
    y: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for ColsumProdOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let mut stack_acc = [0.0f64; STACK_ACC_CAP];
        let mut any_missing = false;
        for c0 in (0..self.cols).step_by(STACK_ACC_CAP) {
            let tile_len = (self.cols - c0).min(STACK_ACC_CAP);
            let acc = &mut stack_acc[..tile_len];
            acc.fill(0.0);
            for i in 0..self.rows {
                let off = i * self.cols + c0;
                let xr = &self.x[off..off + tile_len];
                let yr = &self.y[off..off + tile_len];
                let (xc, xt) = S::as_simd_f64s(xr);
                let (yc, yt) = S::as_simd_f64s(yr);
                let (ac, at) = S::as_mut_simd_f64s(acc);
                for ((&xv, &yv), av) in xc.iter().zip(yc).zip(ac) {
                    let prod = simd.mul_f64s(xv, yv);
                    // Virtual `X :* Y` becomes Stata `.` when `|prod| > MAX_MATA_DOUBLE` (or NaN);
                    // non-strict `colsum` skips missing cells WITHOUT adding `0.0`.
                    let ok = simd.less_than_or_equal_f64s(simd.abs_f64s(prod), max_v);
                    *av = simd.select_f64s(ok, simd.add_f64s(*av, prod), *av);
                }
                for ((&xs, &ys), a_s) in xt.iter().zip(yt).zip(at) {
                    let prod = xs * ys;
                    if prod.abs() <= MAX_MATA_DOUBLE {
                        *a_s += prod;
                    }
                }
            }
            if canonicalize_f64_into_reals(simd, acc, &mut self.out[c0..c0 + tile_len]) {
                any_missing = true;
            }
        }
        any_missing
    }
}

/// Fused 1-arg `colsum(X :* Y)` (`quad = false`, `strict = false`) for same-shape missing-free
/// `RealMatrix` operands without allocating the intermediate product matrix.
pub(crate) fn colsum_prod_finite_simd(
    x: &RealMatrix,
    y: &RealMatrix,
) -> MataResult<(RealMatrix, bool)> {
    debug_assert!(!x.has_missing() && !y.has_missing());
    let (rows, cols) = x.shape();
    debug_assert_eq!((rows, cols), y.shape());
    if cols == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    if rows == 0 {
        return Ok((Matrix::filled(1, cols, MataReal::ZERO)?, false));
    }
    let xf = x.as_finite_f64_slice().expect("missing-free x");
    let yf = y.as_finite_f64_slice().expect("missing-free y");
    let mut out = alloc_filled(1, cols, MataReal::ZERO)?;
    let has_missing = arch().dispatch(ColsumProdOp {
        rows,
        cols,
        x: xf,
        y: yf,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(1, cols, out, has_missing)?,
        true,
    ))
}

enum TileSource<'a> {
    Scalar(f64),
    RowVec(&'a [f64]),
}

struct TileCmpOp<'a> {
    op: SimdCmpOp,
    j_is_lhs: bool,
    rows: usize,
    cols: usize,
    tile: TileSource<'a>,
    m: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for TileCmpOp<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let one_v = simd.splat_f64s(1.0);
        let zero_v = simd.splat_f64s(0.0);
        match self.tile {
            TileSource::Scalar(scalar) => {
                let sv = simd.splat_f64s(scalar);
                let (mc, mt) = S::as_simd_f64s(self.m);
                let (out_prefix, out_tail) = self.out.split_at_mut(mc.len() * S::F64_LANES);
                for (&mv, dst_chunk) in mc.iter().zip(out_prefix.chunks_exact_mut(S::F64_LANES)) {
                    let mask = if self.j_is_lhs {
                        apply_cmp_vec(simd, self.op, sv, mv)
                    } else {
                        apply_cmp_vec(simd, self.op, mv, sv)
                    };
                    let res = simd.select_f64s(mask, one_v, zero_v);
                    RealMatrix::write_canonical_lanes(
                        dst_chunk,
                        bytemuck::cast_slice(core::slice::from_ref(&res)),
                    );
                }
                for (&ms, d) in mt.iter().zip(out_tail) {
                    let hit = if self.j_is_lhs {
                        apply_cmp_scalar(self.op, scalar, ms)
                    } else {
                        apply_cmp_scalar(self.op, ms, scalar)
                    };
                    *d = if hit { MataReal::ONE } else { MataReal::ZERO };
                }
            }
            TileSource::RowVec(tile_row) => {
                let (tc, tt) = S::as_simd_f64s(tile_row);
                let vec_cols = tc.len() * S::F64_LANES;
                for i in 0..self.rows {
                    let off = i * self.cols;
                    let mr = &self.m[off..off + self.cols];
                    let out_row = &mut self.out[off..off + self.cols];
                    let (mc, mt) = S::as_simd_f64s(mr);
                    let (out_prefix, out_tail) = out_row.split_at_mut(vec_cols);
                    for ((&tv, &mv), dst_chunk) in tc
                        .iter()
                        .zip(mc)
                        .zip(out_prefix.chunks_exact_mut(S::F64_LANES))
                    {
                        let mask = if self.j_is_lhs {
                            apply_cmp_vec(simd, self.op, tv, mv)
                        } else {
                            apply_cmp_vec(simd, self.op, mv, tv)
                        };
                        let res = simd.select_f64s(mask, one_v, zero_v);
                        RealMatrix::write_canonical_lanes(
                            dst_chunk,
                            bytemuck::cast_slice(core::slice::from_ref(&res)),
                        );
                    }
                    for ((&ts, &ms), d) in tt.iter().zip(mt).zip(out_tail) {
                        let hit = if self.j_is_lhs {
                            apply_cmp_scalar(self.op, ts, ms)
                        } else {
                            apply_cmp_scalar(self.op, ms, ts)
                        };
                        *d = if hit { MataReal::ONE } else { MataReal::ZERO };
                    }
                }
            }
        }
    }
}

/// Fused `J(r, c, v) :<cmp> M` / `M :<cmp> J(r, c, v)` without allocating `J(...)`.
/// Works for both missing-free AND missing-bearing `v` and `M`.
pub(crate) fn tile_compare_simd(
    v: &RealMatrix,
    m: &RealMatrix,
    op: SimdCmpOp,
    j_is_lhs: bool,
    scratch: Option<&mut ScratchPool>,
) -> MataResult<(RealMatrix, bool)> {
    let (rows, cols) = m.shape();
    if rows == 0 || cols == 0 {
        return Ok((Matrix::empty(rows, cols)?, false));
    }
    let ms = RealMatrix::raw_slice_as_f64(m.as_slice());
    let mut out = take_overwritten_reals(scratch, rows, cols)?;
    let tile = if v.is_scalar() {
        TileSource::Scalar(v.as_slice()[0].to_stata_double())
    } else {
        debug_assert_eq!(v.shape(), (1, cols));
        TileSource::RowVec(RealMatrix::raw_slice_as_f64(v.as_slice()))
    };
    arch().dispatch(TileCmpOp {
        op,
        j_is_lhs,
        rows,
        cols,
        tile,
        m: ms,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(rows, cols, out, false)?,
        true,
    ))
}

struct MeanTileCmpOp<'a> {
    op: SimdCmpOp,
    j_is_lhs: bool,
    rows: usize,
    cols: usize,
    tile: TileSource<'a>,
    m: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for MeanTileCmpOp<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let one_v = simd.splat_f64s(1.0);
        let zero_v = simd.splat_f64s(0.0);
        let denom = self.rows as f64;
        let mut tile_acc = [0.0f64; STACK_ACC_CAP];
        for c0 in (0..self.cols).step_by(STACK_ACC_CAP) {
            let tile_len = (self.cols - c0).min(STACK_ACC_CAP);
            let acc = &mut tile_acc[..tile_len];
            acc.fill(0.0);
            match self.tile {
                TileSource::Scalar(scalar) => {
                    let sv = simd.splat_f64s(scalar);
                    for i in 0..self.rows {
                        let off = i * self.cols + c0;
                        let mr = &self.m[off..off + tile_len];
                        let (mc, mt) = S::as_simd_f64s(mr);
                        let (ac, at) = S::as_mut_simd_f64s(acc);
                        for (&mv, av) in mc.iter().zip(ac) {
                            let mask = if self.j_is_lhs {
                                apply_cmp_vec(simd, self.op, sv, mv)
                            } else {
                                apply_cmp_vec(simd, self.op, mv, sv)
                            };
                            *av = simd.add_f64s(*av, simd.select_f64s(mask, one_v, zero_v));
                        }
                        for (&ms, a_s) in mt.iter().zip(at) {
                            let hit = if self.j_is_lhs {
                                apply_cmp_scalar(self.op, scalar, ms)
                            } else {
                                apply_cmp_scalar(self.op, ms, scalar)
                            };
                            if hit {
                                *a_s += 1.0;
                            }
                        }
                    }
                }
                TileSource::RowVec(tile_row) => {
                    let (tc, tt) = S::as_simd_f64s(&tile_row[c0..c0 + tile_len]);
                    for i in 0..self.rows {
                        let off = i * self.cols + c0;
                        let mr = &self.m[off..off + tile_len];
                        let (mc, mt) = S::as_simd_f64s(mr);
                        let (ac, at) = S::as_mut_simd_f64s(acc);
                        for ((&tv, &mv), av) in tc.iter().zip(mc).zip(ac) {
                            let mask = if self.j_is_lhs {
                                apply_cmp_vec(simd, self.op, tv, mv)
                            } else {
                                apply_cmp_vec(simd, self.op, mv, tv)
                            };
                            *av = simd.add_f64s(*av, simd.select_f64s(mask, one_v, zero_v));
                        }
                        for ((&ts, &ms), a_s) in tt.iter().zip(mt).zip(at) {
                            let hit = if self.j_is_lhs {
                                apply_cmp_scalar(self.op, ts, ms)
                            } else {
                                apply_cmp_scalar(self.op, ms, ts)
                            };
                            if hit {
                                *a_s += 1.0;
                            }
                        }
                    }
                }
            }
            for (&s, d) in acc.iter().zip(&mut self.out[c0..c0 + tile_len]) {
                *d = MataReal::new(s / denom);
            }
        }
    }
}

/// Fused `mean(J(r, c, v) :<cmp> M)` / `mean(M :<cmp> J(r, c, v))` without allocating `J(...)`
/// or the boolean comparison matrix (`#20 rdperm` hot path).
pub(crate) fn mean_tile_compare_simd(
    v: &RealMatrix,
    m: &RealMatrix,
    op: SimdCmpOp,
    j_is_lhs: bool,
) -> MataResult<(RealMatrix, bool)> {
    let (rows, cols) = m.shape();
    if cols == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    if rows == 0 {
        return Ok((Matrix::filled(1, cols, MataReal::MISSING)?, false));
    }
    let ms = RealMatrix::raw_slice_as_f64(m.as_slice());
    let mut out = alloc_filled(1, cols, MataReal::ZERO)?;
    let tile = if v.is_scalar() {
        TileSource::Scalar(v.as_slice()[0].to_stata_double())
    } else {
        debug_assert_eq!(v.shape(), (1, cols));
        TileSource::RowVec(RealMatrix::raw_slice_as_f64(v.as_slice()))
    };
    arch().dispatch(MeanTileCmpOp {
        op,
        j_is_lhs,
        rows,
        cols,
        tile,
        m: ms,
        out: &mut out,
    });
    Ok((RealMatrix::from_certified_vec(1, cols, out, false)?, true))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FusedStage2Op {
    Arith(SimdBinOp),
    Cmp(SimdCmpOp),
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_fused3_vec<S: Simd>(
    simd: S,
    op1: SimdBinOp,
    op2: FusedStage2Op,
    stage1_on_left: bool,
    av: S::f64s,
    bv: S::f64s,
    cv: S::f64s,
    max_v: S::f64s,
    miss_v: S::f64s,
    nan_v: S::f64s,
    one_v: S::f64s,
    zero_v: S::f64s,
    all_ok: &mut S::m64s,
) -> S::f64s {
    let t1_raw = apply_binop_vec(simd, op1, av, bv);
    let t1_ok = simd.less_than_or_equal_f64s(simd.abs_f64s(t1_raw), max_v);
    match op2 {
        FusedStage2Op::Arith(op2) => {
            // Convert out-of-band stage-1 lanes to NaN so `(6e307 + 6e307) :* 0.0` produces
            // `NaN * 0.0 -> NaN -> MataReal::MISSING`, never `0.0`.
            let t1_nan = simd.select_f64s(t1_ok, t1_raw, nan_v);
            let res = if stage1_on_left {
                apply_binop_vec(simd, op2, t1_nan, cv)
            } else {
                apply_binop_vec(simd, op2, cv, t1_nan)
            };
            canonicalize_vec(simd, res, max_v, miss_v, all_ok)
        }
        FusedStage2Op::Cmp(cmp) => {
            let t1_stata = simd.select_f64s(t1_ok, t1_raw, miss_v);
            let mask = if stage1_on_left {
                apply_cmp_vec(simd, cmp, t1_stata, cv)
            } else {
                apply_cmp_vec(simd, cmp, cv, t1_stata)
            };
            simd.select_f64s(mask, one_v, zero_v)
        }
    }
}

#[inline(always)]
fn eval_fused3_scalar(
    op1: SimdBinOp,
    op2: FusedStage2Op,
    stage1_on_left: bool,
    a_s: f64,
    b_s: f64,
    c_s: f64,
) -> MataReal {
    let t1_raw = apply_binop_scalar(op1, a_s, b_s);
    let t1_ok = t1_raw.abs() <= MAX_MATA_DOUBLE;
    match op2 {
        FusedStage2Op::Arith(op2) => {
            if !t1_ok {
                MataReal::MISSING
            } else {
                let res = if stage1_on_left {
                    apply_binop_scalar(op2, t1_raw, c_s)
                } else {
                    apply_binop_scalar(op2, c_s, t1_raw)
                };
                MataReal::new(res)
            }
        }
        FusedStage2Op::Cmp(cmp) => {
            let t1_stata = if t1_ok { t1_raw } else { MISSING_F64 };
            let hit = if stage1_on_left {
                apply_cmp_scalar(cmp, t1_stata, c_s)
            } else {
                apply_cmp_scalar(cmp, c_s, t1_stata)
            };
            if hit { MataReal::ONE } else { MataReal::ZERO }
        }
    }
}

struct FusedElem3Out<'a> {
    op1: SimdBinOp,
    op2: FusedStage2Op,
    stage1_on_left: bool,
    a: &'a [f64],
    b: &'a [f64],
    c: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for FusedElem3Out<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let nan_v = simd.splat_f64s(f64::NAN);
        let one_v = simd.splat_f64s(1.0);
        let zero_v = simd.splat_f64s(0.0);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);

        let (ac, at) = S::as_simd_f64s(self.a);
        let (bc, bt) = S::as_simd_f64s(self.b);
        let (cc, ct) = S::as_simd_f64s(self.c);
        let (dst_prefix, dst_tail) = self.out.split_at_mut(ac.len() * S::F64_LANES);

        for (((&av, &bv), &cv), dst_chunk) in ac
            .iter()
            .zip(bc)
            .zip(cc)
            .zip(dst_prefix.chunks_exact_mut(S::F64_LANES))
        {
            let out_v = eval_fused3_vec(
                simd,
                self.op1,
                self.op2,
                self.stage1_on_left,
                av,
                bv,
                cv,
                max_v,
                miss_v,
                nan_v,
                one_v,
                zero_v,
                &mut all_ok,
            );
            RealMatrix::write_canonical_lanes(
                dst_chunk,
                bytemuck::cast_slice(core::slice::from_ref(&out_v)),
            );
        }

        let mut has_missing =
            matches!(self.op2, FusedStage2Op::Arith(_)) && mask_has_any_false(simd, all_ok);
        for (((&a_s, &b_s), &c_s), d) in at.iter().zip(bt).zip(ct).zip(dst_tail) {
            let cell = eval_fused3_scalar(self.op1, self.op2, self.stage1_on_left, a_s, b_s, c_s);
            if cell.is_missing() {
                has_missing = true;
            }
            *d = cell;
        }
        has_missing
    }
}

#[derive(Clone, Copy)]
enum Fused3DstSlot {
    A,
    B,
    C,
}

struct FusedElem3InPlace<'a> {
    op1: SimdBinOp,
    op2: FusedStage2Op,
    stage1_on_left: bool,
    dst_slot: Fused3DstSlot,
    dst: &'a mut [MataReal],
    other1: &'a [f64],
    other2: &'a [f64],
}

impl WithSimd for FusedElem3InPlace<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let nan_v = simd.splat_f64s(f64::NAN);
        let one_v = simd.splat_f64s(1.0);
        let zero_v = simd.splat_f64s(0.0);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);

        let (o1c, o1t) = S::as_simd_f64s(self.other1);
        let (o2c, o2t) = S::as_simd_f64s(self.other2);
        let (dst_prefix, dst_tail) = self.dst.split_at_mut(o1c.len() * S::F64_LANES);

        for ((dst_chunk, &v1), &v2) in dst_prefix
            .chunks_exact_mut(S::F64_LANES)
            .zip(o1c.iter())
            .zip(o2c.iter())
        {
            let dv = S::as_simd_f64s(RealMatrix::raw_slice_as_f64(dst_chunk)).0[0];
            let (av, bv, cv) = match self.dst_slot {
                Fused3DstSlot::A => (dv, v1, v2),
                Fused3DstSlot::B => (v1, dv, v2),
                Fused3DstSlot::C => (v1, v2, dv),
            };
            let out_v = eval_fused3_vec(
                simd,
                self.op1,
                self.op2,
                self.stage1_on_left,
                av,
                bv,
                cv,
                max_v,
                miss_v,
                nan_v,
                one_v,
                zero_v,
                &mut all_ok,
            );
            RealMatrix::write_canonical_lanes(
                dst_chunk,
                bytemuck::cast_slice(core::slice::from_ref(&out_v)),
            );
        }

        let mut has_missing =
            matches!(self.op2, FusedStage2Op::Arith(_)) && mask_has_any_false(simd, all_ok);
        for ((d, &s1), &s2) in dst_tail.iter_mut().zip(o1t).zip(o2t) {
            let ds = d.to_stata_double();
            let (a_s, b_s, c_s) = match self.dst_slot {
                Fused3DstSlot::A => (ds, s1, s2),
                Fused3DstSlot::B => (s1, ds, s2),
                Fused3DstSlot::C => (s1, s2, ds),
            };
            let cell = eval_fused3_scalar(self.op1, self.op2, self.stage1_on_left, a_s, b_s, c_s);
            if cell.is_missing() {
                has_missing = true;
            }
            *d = cell;
        }
        has_missing
    }
}

/// Fused 2-op same-shape elementwise chain with zero-alloc CoW reuse of any uniquely-owned input.
/// Returns `(result, used_simd, cow_reused)`.
pub(crate) fn fused_elem_ternary_owned(
    mut a: RealMatrix,
    mut b: RealMatrix,
    mut c: RealMatrix,
    op1: SimdBinOp,
    op2: FusedStage2Op,
    stage1_on_left: bool,
    mut scratch: Option<&mut ScratchPool>,
) -> MataResult<(RealMatrix, bool, Option<bool>)> {
    debug_assert!(!a.has_missing() && !b.has_missing() && !c.has_missing());
    let (rows, cols) = a.shape();
    debug_assert_eq!(b.shape(), (rows, cols));
    debug_assert_eq!(c.shape(), (rows, cols));
    if rows == 0 || cols == 0 {
        return Ok((Matrix::empty(rows, cols)?, false, None));
    }
    if rows == 1 && cols == 1 {
        let cell = eval_fused3_scalar(
            op1,
            op2,
            stage1_on_left,
            a.as_slice()[0].to_stata_double(),
            b.as_slice()[0].to_stata_double(),
            c.as_slice()[0].to_stata_double(),
        );
        return Ok((Matrix::scalar(cell), false, None));
    }
    if let (Some(bf), Some(cf)) = (b.as_finite_f64_slice(), c.as_finite_f64_slice())
        && a.try_mutate_in_place_certified(|dst| {
            arch().dispatch(FusedElem3InPlace {
                op1,
                op2,
                stage1_on_left,
                dst_slot: Fused3DstSlot::A,
                dst,
                other1: bf,
                other2: cf,
            })
        })
    {
        if let Some(pool) = scratch {
            pool.recycle_real_matrix(b);
            pool.recycle_real_matrix(c);
        }
        return Ok((a, true, Some(true)));
    }
    if let (Some(af), Some(cf)) = (a.as_finite_f64_slice(), c.as_finite_f64_slice())
        && b.try_mutate_in_place_certified(|dst| {
            arch().dispatch(FusedElem3InPlace {
                op1,
                op2,
                stage1_on_left,
                dst_slot: Fused3DstSlot::B,
                dst,
                other1: af,
                other2: cf,
            })
        })
    {
        if let Some(pool) = scratch {
            pool.recycle_real_matrix(a);
            pool.recycle_real_matrix(c);
        }
        return Ok((b, true, Some(true)));
    }
    if let (Some(af), Some(bf)) = (a.as_finite_f64_slice(), b.as_finite_f64_slice())
        && c.try_mutate_in_place_certified(|dst| {
            arch().dispatch(FusedElem3InPlace {
                op1,
                op2,
                stage1_on_left,
                dst_slot: Fused3DstSlot::C,
                dst,
                other1: af,
                other2: bf,
            })
        })
    {
        if let Some(pool) = scratch {
            pool.recycle_real_matrix(a);
            pool.recycle_real_matrix(b);
        }
        return Ok((c, true, Some(true)));
    }
    let af = a.as_finite_f64_slice().expect("missing-free a");
    let bf = b.as_finite_f64_slice().expect("missing-free b");
    let cf = c.as_finite_f64_slice().expect("missing-free c");
    let mut out = take_overwritten_reals(scratch.as_deref_mut(), rows, cols)?;
    let has_missing = arch().dispatch(FusedElem3Out {
        op1,
        op2,
        stage1_on_left,
        a: af,
        b: bf,
        c: cf,
        out: &mut out,
    });
    let res = RealMatrix::from_certified_vec(rows, cols, out, has_missing)?;
    if let Some(pool) = scratch {
        pool.recycle_real_matrix(a);
        pool.recycle_real_matrix(b);
        pool.recycle_real_matrix(c);
    }
    Ok((res, true, Some(false)))
}

/// Cache-blocked (`32x32`) lazy-transpose elementwise op on same-shape `(cols x rows)` `A'` and `B`
/// (where `A` is `rows x cols` and `B` is `cols x rows`).
pub(crate) fn transpose_elem_finite(
    a: &RealMatrix,
    b: &RealMatrix,
    op: FusedStage2Op,
    a_on_left: bool,
    scratch: Option<&mut ScratchPool>,
) -> MataResult<RealMatrix> {
    let (ar, ac) = a.shape();
    debug_assert_eq!(b.shape(), (ac, ar));
    if ar == 0 || ac == 0 {
        return Matrix::empty(ac, ar);
    }
    let as_ = a.as_slice();
    let bs_ = b.as_slice();
    let mut out = take_overwritten_reals(scratch, ac, ar)?;
    let mut has_missing = false;
    const BLK: usize = 32;
    for r0 in (0..ac).step_by(BLK) {
        let r1 = (r0 + BLK).min(ac);
        for c0 in (0..ar).step_by(BLK) {
            let c1 = (c0 + BLK).min(ar);
            for r in r0..r1 {
                let b_row = r * ar;
                for c in c0..c1 {
                    let av = as_[c * ac + r].to_stata_double();
                    let bv = bs_[b_row + c].to_stata_double();
                    let cell = match op {
                        FusedStage2Op::Arith(binop) => {
                            let res = if a_on_left {
                                apply_binop_scalar(binop, av, bv)
                            } else {
                                apply_binop_scalar(binop, bv, av)
                            };
                            MataReal::new(res)
                        }
                        FusedStage2Op::Cmp(cmp) => {
                            let hit = if a_on_left {
                                apply_cmp_scalar(cmp, av, bv)
                            } else {
                                apply_cmp_scalar(cmp, bv, av)
                            };
                            if hit { MataReal::ONE } else { MataReal::ZERO }
                        }
                    };
                    if cell.is_missing() {
                        has_missing = true;
                    }
                    out[b_row + c] = cell;
                }
            }
        }
    }
    RealMatrix::from_certified_vec(ac, ar, out, has_missing)
}

struct VerticalRowColsumOp<'a> {
    rows: usize,
    cols: usize,
    a: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for VerticalRowColsumOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let lanes = S::F64_LANES;
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let zero_v = simd.splat_f64s(0.0);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        let mut has_missing_tail = false;

        let mut i = 0usize;
        if (2..=8).contains(&lanes) {
            while i + lanes <= self.rows {
                let mut acc = zero_v;
                let mut j = 0usize;
                while j + 4 <= self.cols {
                    let mut col0 = [0.0f64; 8];
                    let mut col1 = [0.0f64; 8];
                    let mut col2 = [0.0f64; 8];
                    let mut col3 = [0.0f64; 8];
                    for l in 0..lanes {
                        let base = (i + l) * self.cols + j;
                        col0[l] = self.a[base];
                        col1[l] = self.a[base + 1];
                        col2[l] = self.a[base + 2];
                        col3[l] = self.a[base + 3];
                    }
                    acc = simd.add_f64s(acc, S::as_simd_f64s(&col0[..lanes]).0[0]);
                    acc = simd.add_f64s(acc, S::as_simd_f64s(&col1[..lanes]).0[0]);
                    acc = simd.add_f64s(acc, S::as_simd_f64s(&col2[..lanes]).0[0]);
                    acc = simd.add_f64s(acc, S::as_simd_f64s(&col3[..lanes]).0[0]);
                    j += 4;
                }
                while j < self.cols {
                    let mut col = [0.0f64; 8];
                    for (l, slot) in col.iter_mut().enumerate().take(lanes) {
                        *slot = self.a[(i + l) * self.cols + j];
                    }
                    acc = simd.add_f64s(acc, S::as_simd_f64s(&col[..lanes]).0[0]);
                    j += 1;
                }
                let out_v = canonicalize_vec(simd, acc, max_v, miss_v, &mut all_ok);
                RealMatrix::write_canonical_lanes(
                    &mut self.out[i..i + lanes],
                    bytemuck::cast_slice(core::slice::from_ref(&out_v)),
                );
                i += lanes;
            }
        }

        while i < self.rows {
            let mut s = 0.0f64;
            for &x in &self.a[i * self.cols..(i + 1) * self.cols] {
                s += x;
            }
            let cell = MataReal::new(s);
            if cell.is_missing() {
                has_missing_tail = true;
            }
            self.out[i] = cell;
            i += 1;
        }
        has_missing_tail || mask_has_any_false(simd, all_ok)
    }
}

/// Vertical-SIMD lazy-transpose `colsum(A')` (1-arg, `quad = false`) in exact `j = 0..cols` order.
pub(crate) fn colsum_transpose_finite_simd(a: &RealMatrix) -> MataResult<(RealMatrix, bool)> {
    debug_assert!(!a.has_missing());
    let (rows, cols) = a.shape();
    if rows == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    if cols == 0 {
        return Ok((Matrix::filled(1, rows, MataReal::ZERO)?, false));
    }
    let af = a.as_finite_f64_slice().expect("missing-free a");
    let mut out = alloc_filled(1, rows, MataReal::ZERO)?;
    let has_missing = arch().dispatch(VerticalRowColsumOp {
        rows,
        cols,
        a: af,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(1, rows, out, has_missing)?,
        rows >= 2,
    ))
}

struct VerticalRowMeanQuadOp<'a> {
    rows: usize,
    cols: usize,
    a: &'a [f64],
    out: &'a mut [MataReal],
}

impl WithSimd for VerticalRowMeanQuadOp<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let lanes = S::F64_LANES;
        let max_v = simd.splat_f64s(MAX_MATA_DOUBLE);
        let miss_v = simd.splat_f64s(MISSING_F64);
        let zero_v = simd.splat_f64s(0.0);
        let denom = self.cols as f64;
        let denom_v = simd.splat_f64s(denom);
        let mut all_ok = simd.equal_f64s(zero_v, zero_v);
        let mut has_missing_tail = false;

        let mut i = 0usize;
        if (2..=8).contains(&lanes) {
            while i + lanes <= self.rows {
                let mut sum = zero_v;
                let mut comp = zero_v;
                let mut j = 0usize;
                while j + 4 <= self.cols {
                    let mut col0 = [0.0f64; 8];
                    let mut col1 = [0.0f64; 8];
                    let mut col2 = [0.0f64; 8];
                    let mut col3 = [0.0f64; 8];
                    for l in 0..lanes {
                        let base = (i + l) * self.cols + j;
                        col0[l] = self.a[base];
                        col1[l] = self.a[base + 1];
                        col2[l] = self.a[base + 2];
                        col3[l] = self.a[base + 3];
                    }
                    (sum, comp) =
                        quad_add_vec(simd, sum, comp, S::as_simd_f64s(&col0[..lanes]).0[0]);
                    (sum, comp) =
                        quad_add_vec(simd, sum, comp, S::as_simd_f64s(&col1[..lanes]).0[0]);
                    (sum, comp) =
                        quad_add_vec(simd, sum, comp, S::as_simd_f64s(&col2[..lanes]).0[0]);
                    (sum, comp) =
                        quad_add_vec(simd, sum, comp, S::as_simd_f64s(&col3[..lanes]).0[0]);
                    j += 4;
                }
                while j < self.cols {
                    let mut col = [0.0f64; 8];
                    for (l, slot) in col.iter_mut().enumerate().take(lanes) {
                        *slot = self.a[(i + l) * self.cols + j];
                    }
                    (sum, comp) =
                        quad_add_vec(simd, sum, comp, S::as_simd_f64s(&col[..lanes]).0[0]);
                    j += 1;
                }
                let val_v = simd.div_f64s(simd.add_f64s(sum, comp), denom_v);
                let out_v = canonicalize_vec(simd, val_v, max_v, miss_v, &mut all_ok);
                RealMatrix::write_canonical_lanes(
                    &mut self.out[i..i + lanes],
                    bytemuck::cast_slice(core::slice::from_ref(&out_v)),
                );
                i += lanes;
            }
        }

        while i < self.rows {
            let mut acc = crate::linalg::QuadSum::default();
            for &x in &self.a[i * self.cols..(i + 1) * self.cols] {
                acc.add(x);
            }
            let cell = MataReal::new(acc.value() / denom);
            if cell.is_missing() {
                has_missing_tail = true;
            }
            self.out[i] = cell;
            i += 1;
        }
        has_missing_tail || mask_has_any_false(simd, all_ok)
    }
}

/// Vertical-SIMD lazy-transpose `mean(A')` (1-arg, quad Neumaier) in exact `j = 0..cols` order.
pub(crate) fn mean_transpose_finite_simd(a: &RealMatrix) -> MataResult<(RealMatrix, bool)> {
    debug_assert!(!a.has_missing());
    let (rows, cols) = a.shape();
    if rows == 0 {
        return Ok((Matrix::empty(1, 0)?, false));
    }
    if cols == 0 {
        return Ok((Matrix::filled(1, rows, MataReal::MISSING)?, false));
    }
    let af = a.as_finite_f64_slice().expect("missing-free a");
    let mut out = alloc_filled(1, rows, MataReal::ZERO)?;
    let has_missing = arch().dispatch(VerticalRowMeanQuadOp {
        rows,
        cols,
        a: af,
        out: &mut out,
    });
    Ok((
        RealMatrix::from_certified_vec(1, rows, out, has_missing)?,
        rows >= 2,
    ))
}

// ---------------------------------------------------------------------------------------------
// 10. The complex matrix product
// ---------------------------------------------------------------------------------------------

struct ComplexAxpyRowOp<'a> {
    a_row: &'a [MataComplex],
    b_re: &'a [f64],
    b_im: &'a [f64],
    re: &'a mut [f64],
    im: &'a mut [f64],
}

impl WithSimd for ComplexAxpyRowOp<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let m = self.re.len();
        let (re, re_tail) = S::as_mut_simd_f64s(self.re);
        let (im, im_tail) = S::as_mut_simd_f64s(self.im);
        for (p, x) in self.a_row.iter().enumerate() {
            let (xr, xi) = (x.re.to_stata_double(), x.im.to_stata_double());
            let (xrv, xiv) = (simd.splat_f64s(xr), simd.splat_f64s(xi));
            let (yr, yr_tail) = S::as_simd_f64s(&self.b_re[p * m..(p + 1) * m]);
            let (yi, yi_tail) = S::as_simd_f64s(&self.b_im[p * m..(p + 1) * m]);
            for ((sr, si), (&yr, &yi)) in re.iter_mut().zip(im.iter_mut()).zip(yr.iter().zip(yi)) {
                let tr = simd.sub_f64s(simd.mul_f64s(xrv, yr), simd.mul_f64s(xiv, yi));
                let ti = simd.add_f64s(simd.mul_f64s(xrv, yi), simd.mul_f64s(xiv, yr));
                *sr = simd.add_f64s(*sr, tr);
                *si = simd.add_f64s(*si, ti);
            }
            for j in 0..re_tail.len() {
                re_tail[j] += xr * yr_tail[j] - xi * yi_tail[j];
                im_tail[j] += xr * yi_tail[j] + xi * yr_tail[j];
            }
        }
    }
}

/// Complex `A * B` (`n x k` times `k x m`), or `None` when the result is small, a cell is missing,
/// or cells are so large that a sum on the way to a result could leave the range of Mata's
/// numbers: such a sum makes the result missing, which this kernel does not look for.
pub(crate) fn complex_matmul(
    a: &ComplexMatrix,
    b: &ComplexMatrix,
) -> MataResult<Option<ComplexMatrix>> {
    let (n, k, m) = (a.rows(), a.cols(), b.cols());
    if n * m < 16 || k == 0 {
        return Ok(None);
    }
    // A missing value is larger than every number, so it fails the test as well.
    let largest = |x: &ComplexMatrix| {
        x.as_slice().iter().fold(0.0f64, |largest, v| {
            let (re, im) = (v.re.to_stata_double(), v.im.to_stata_double());
            largest.max(re.abs()).max(im.abs())
        })
    };
    let (a_max, b_max) = (largest(a), largest(b));
    if a_max >= MISSING_F64
        || b_max >= MISSING_F64
        || 4.0 * k as f64 * a_max * b_max >= MAX_MATA_DOUBLE
    {
        return Ok(None);
    }
    let part = |f: fn(&MataComplex) -> f64| {
        let mut cells = alloc_elements(k, m)?;
        cells.extend(b.as_slice().iter().map(f));
        MataResult::Ok(cells)
    };
    let b_re = part(|v| v.re.to_stata_double())?;
    let b_im = part(|v| v.im.to_stata_double())?;
    let (mut re, mut im) = (alloc_filled(1, m, 0.0f64)?, alloc_filled(1, m, 0.0f64)?);
    let mut out = alloc_elements(n, m)?;
    for a_row in a.as_slice().chunks_exact(k) {
        re.fill(0.0);
        im.fill(0.0);
        arch().dispatch(ComplexAxpyRowOp {
            a_row,
            b_re: &b_re,
            b_im: &b_im,
            re: &mut re,
            im: &mut im,
        });
        out.extend(re.iter().zip(&im).map(|(&r, &i)| MataComplex::new(r, i)));
    }
    Matrix::from_vec(n, m, out).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::BinaryOp;
    use crate::linalg::{CrossSide, cross_tracked, mean_with_quad_tracked};
    use crate::value::{MataValue, MissingState, MissingTag};
    use crate::vm::tests::TestHost;
    use crate::vm::{MataEngineMode, MataVm, RunOptions, binary_op_with_opt};

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_hazard_finite(&mut self) -> MataReal {
            const HAZARDS: &[f64] = &[
                0.0,
                -0.0,
                1.0,
                -1.0,
                0.5,
                -0.25,
                1e-300,
                -1e-300,
                1e-16,
                1e16,
                6e307,
                -6e307,
                MAX_MATA_DOUBLE,
                -MAX_MATA_DOUBLE,
            ];
            let r = self.next_u64();
            if r % 10 < 7 {
                MataReal::new(HAZARDS[(r as usize / 10) % HAZARDS.len()])
            } else {
                let u = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                MataReal::new((u - 0.5) * 100.0)
            }
        }
        fn next_hazard_any(&mut self) -> MataReal {
            let r = self.next_u64();
            match r % 10 {
                0 => MataReal::MISSING,
                1 => MataReal::missing(MissingTag::A),
                2 => MataReal::missing(MissingTag::Z),
                _ => self.next_hazard_finite(),
            }
        }
        fn finite_matrix(&mut self, r: usize, c: usize) -> RealMatrix {
            let mut b = RealMatrixBuilder::new(r, c).unwrap();
            for _ in 0..(r * c) {
                b.push(self.next_hazard_finite());
            }
            b.finish().unwrap()
        }
        fn any_matrix(&mut self, r: usize, c: usize) -> RealMatrix {
            let mut b = RealMatrixBuilder::new(r, c).unwrap();
            for _ in 0..(r * c) {
                b.push(self.next_hazard_any());
            }
            b.finish().unwrap()
        }
    }

    fn assert_real_bits_eq(ctx: &str, a: &RealMatrix, b: &RealMatrix) {
        assert_eq!(a.shape(), b.shape(), "{ctx}: shape mismatch");
        for (i, (x, y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
            assert_eq!(
                x.to_stata_double().to_bits(),
                y.to_stata_double().to_bits(),
                "{ctx}: cell {i} bit mismatch: opt={:#018x} ({:?}) vs ref={:#018x} ({:?})",
                x.to_stata_double().to_bits(),
                x,
                y.to_stata_double().to_bits(),
                y
            );
        }
    }

    #[test]
    fn simd_has_missing_matches_scalar_at_every_length_and_position() {
        let missing_tags = [
            MataReal::MISSING,
            MataReal::missing(MissingTag::A),
            MataReal::missing(MissingTag::Z),
        ];
        for len in 0..=67 {
            let base = vec![MataReal::new(-MAX_MATA_DOUBLE); len];
            assert!(!slice_has_missing(&base), "len={len} all finite");
            for pos in 0..len {
                for &m in &missing_tags {
                    let mut v = base.clone();
                    v[pos] = m;
                    assert!(
                        slice_has_missing(&v),
                        "len={len} pos={pos} missing={m:?} must be detected"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_elementwise_binops_and_all_7_broadcasts_are_bit_identical() {
        let mut rng = SplitMix64(0x51A0_0001);
        type ShapePair = ((usize, usize), (usize, usize));
        let boundary_shapes: &[ShapePair] = &[
            ((0, 0), (0, 0)),
            ((0, 17), (0, 17)),
            ((1, 1), (1, 1)),
            ((1, 5), (1, 5)),
            ((17, 19), (17, 19)),
            ((33, 31), (33, 31)),
            // scalar broadcasts
            ((1, 1), (17, 19)),
            ((17, 19), (1, 1)),
            ((1, 1), (1, 33)),
            ((33, 1), (1, 1)),
            // row broadcasts
            ((1, 17), (9, 17)),
            ((9, 17), (1, 17)),
            ((1, 33), (5, 33)),
            // col broadcasts
            ((17, 1), (17, 19)),
            ((17, 19), (17, 1)),
            ((33, 1), (33, 9)),
        ];
        let ops = [
            BinaryOp::ColonAdd,
            BinaryOp::ColonSub,
            BinaryOp::ColonMul,
            BinaryOp::ColonDiv,
        ];
        for &(sa, sb) in boundary_shapes {
            let a = rng.finite_matrix(sa.0, sa.1);
            let b = rng.finite_matrix(sb.0, sb.1);
            for &op in &ops {
                // Shared (arc refcount >= 2)
                let (opt_shared, _, _) = binary_op_with_opt(
                    op,
                    MataValue::RealMatrix(a.clone()),
                    MataValue::RealMatrix(b.clone()),
                    true,
                )
                .unwrap();
                let (ref_val, _, _) = binary_op_with_opt(
                    op,
                    MataValue::RealMatrix(a.clone()),
                    MataValue::RealMatrix(b.clone()),
                    false,
                )
                .unwrap();
                let (MataValue::RealMatrix(mo), MataValue::RealMatrix(mr)) = (opt_shared, ref_val)
                else {
                    panic!("expected RealMatrix");
                };
                assert_real_bits_eq(&format!("{op:?} shared {sa:?}x{sb:?}"), &mo, &mr);
                // Force verify-on-read in debug mode.
                assert_eq!(mo.has_missing(), mr.has_missing());

                // Uniquely owned in-place path
                let a_own = Matrix::from_vec(sa.0, sa.1, a.as_slice().to_vec()).unwrap();
                let b_own = Matrix::from_vec(sb.0, sb.1, b.as_slice().to_vec()).unwrap();
                let (opt_own, _, _) = binary_op_with_opt(
                    op,
                    MataValue::RealMatrix(a_own),
                    MataValue::RealMatrix(b_own),
                    true,
                )
                .unwrap();
                let MataValue::RealMatrix(mo_own) = opt_own else {
                    panic!("expected RealMatrix");
                };
                assert_real_bits_eq(&format!("{op:?} owned {sa:?}x{sb:?}"), &mo_own, &mr);
                assert_eq!(mo_own.has_missing(), mr.has_missing());
            }
            // Self-aliased `A + A` / `A :- A` / `A :* A` / `A :/ A`
            if sa == sb {
                for &op in &ops {
                    let (opt_alias, _, _) = binary_op_with_opt(
                        op,
                        MataValue::RealMatrix(a.clone()),
                        MataValue::RealMatrix(a.clone()),
                        true,
                    )
                    .unwrap();
                    let (ref_alias, _, _) = binary_op_with_opt(
                        op,
                        MataValue::RealMatrix(a.clone()),
                        MataValue::RealMatrix(a.clone()),
                        false,
                    )
                    .unwrap();
                    let (MataValue::RealMatrix(mo), MataValue::RealMatrix(mr)) =
                        (opt_alias, ref_alias)
                    else {
                        panic!("expected RealMatrix");
                    };
                    assert_real_bits_eq(&format!("{op:?} self-alias {sa:?}"), &mo, &mr);
                }
            }
        }
    }

    #[test]
    fn simd_unary_neg_abs_sqrt_preserve_signed_zero_and_missing_state() {
        let special = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            4.0,
            -4.0,
            1e-300,
            MAX_MATA_DOUBLE,
            -MAX_MATA_DOUBLE,
        ];
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            let mut b = RealMatrixBuilder::new(1, len).unwrap();
            for i in 0..len {
                b.push(MataReal::new(special[i % special.len()]));
            }
            let m = b.finish().unwrap();
            for op in [SimdUnaryOp::Neg, SimdUnaryOp::Abs, SimdUnaryOp::Sqrt] {
                let (got_ref, used_ref) = unary_simd_ref(&m, op).unwrap();
                let owned = Matrix::from_vec(1, len, m.as_slice().to_vec()).unwrap();
                let (got_own, used_own) = unary_simd_owned(owned, op).unwrap();
                assert_eq!(used_ref, len > 1, "unary ref used_simd len={len}");
                assert_eq!(used_own, len > 1, "unary own used_simd len={len}");
                let expected = m.map(|x| {
                    let v = x.to_stata_double();
                    MataReal::new(match op {
                        SimdUnaryOp::Neg => -v,
                        SimdUnaryOp::Abs => v.abs(),
                        SimdUnaryOp::Sqrt => v.sqrt(),
                    })
                });
                assert_real_bits_eq(&format!("unary {op:?} ref len={len}"), &got_ref, &expected);
                assert_real_bits_eq(&format!("unary {op:?} own len={len}"), &got_own, &expected);
                if len > 1 && matches!(op, SimdUnaryOp::Neg | SimdUnaryOp::Abs) {
                    assert_eq!(got_ref.missing_state(), MissingState::None);
                    assert_eq!(got_own.missing_state(), MissingState::None);
                }
                assert_eq!(got_ref.has_missing(), expected.has_missing());
                assert_eq!(got_own.has_missing(), expected.has_missing());
            }
        }
        // Explicit IEEE-754 signed-zero checks.
        let z = Matrix::from_vec(1, 2, vec![MataReal::new(-0.0), MataReal::new(0.0)]).unwrap();
        let (sq, used_sq) = unary_simd_ref(&z, SimdUnaryOp::Sqrt).unwrap();
        assert!(used_sq);
        assert_eq!(
            sq.as_slice()[0].to_stata_double().to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(
            sq.as_slice()[1].to_stata_double().to_bits(),
            0.0f64.to_bits()
        );
        let (ab, used_ab) = unary_simd_ref(&z, SimdUnaryOp::Abs).unwrap();
        assert!(used_ab);
        assert_eq!(
            ab.as_slice()[0].to_stata_double().to_bits(),
            0.0f64.to_bits()
        );
        let (ng, used_ng) = unary_simd_ref(&z, SimdUnaryOp::Neg).unwrap();
        assert!(used_ng);
        assert_eq!(
            ng.as_slice()[0].to_stata_double().to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(
            ng.as_slice()[1].to_stata_double().to_bits(),
            (-0.0f64).to_bits()
        );
    }

    #[test]
    fn simd_colon_compare_matches_ref_with_and_without_missings() {
        let mut rng = SplitMix64(0x51A0_0002);
        let shapes = [
            ((17, 19), (17, 19)),
            ((1, 1), (17, 19)),
            ((17, 19), (1, 1)),
            ((1, 19), (17, 19)),
            ((17, 19), (1, 19)),
            ((17, 1), (17, 19)),
            ((17, 19), (17, 1)),
        ];
        let ops = [
            BinaryOp::ColonEq,
            BinaryOp::ColonNe,
            BinaryOp::ColonLt,
            BinaryOp::ColonLe,
            BinaryOp::ColonGt,
            BinaryOp::ColonGe,
        ];
        for &(sx, sy) in &shapes {
            let x = rng.any_matrix(sx.0, sx.1);
            let y = rng.any_matrix(sy.0, sy.1);
            for &op in &ops {
                let (opt, _, used_simd) = binary_op_with_opt(
                    op,
                    MataValue::RealMatrix(x.clone()),
                    MataValue::RealMatrix(y.clone()),
                    true,
                )
                .unwrap();
                assert!(used_simd);
                let (refv, _, ref_simd) = binary_op_with_opt(
                    op,
                    MataValue::RealMatrix(x.clone()),
                    MataValue::RealMatrix(y.clone()),
                    false,
                )
                .unwrap();
                assert!(!ref_simd);
                let (MataValue::RealMatrix(mo), MataValue::RealMatrix(mr)) = (opt, refv) else {
                    panic!("expected RealMatrix");
                };
                assert_real_bits_eq(&format!("{op:?} {sx:?}x{sy:?}"), &mo, &mr);
                assert_eq!(mo.missing_state(), MissingState::None);
                assert!(!mo.has_missing());
            }
        }
    }

    #[test]
    fn simd_matmul_all_dispatch_paths_are_bit_identical() {
        let mut rng = SplitMix64(0x51A0_0003);
        let shapes = [
            // 1x k * k x 1 dots above tiny threshold (n*k*m > 64)
            (1, 65, 1),
            (1, 108, 1),
            // n x k * k x 1 matvec (4-row unrolled + tails 1,2,3)
            (5, 17, 1),
            (8, 17, 1),
            (9, 17, 1),
            (12, 108, 1),
            (17, 19, 1),
            (33, 7, 1),
            // 1 x k * k x m rowvec-mat (stack acc <= 256 and heap acc > 256)
            (1, 12, 108),
            (1, 19, 31),
            (1, 5, 255),
            (1, 5, 256),
            (1, 5, 257),
            // General n x k * k x m (stack acc & heap acc)
            (7, 11, 13),
            (17, 19, 33),
            (3, 5, 260),
        ];
        for &(n, k, m) in &shapes {
            let a = rng.finite_matrix(n, k);
            let b = rng.finite_matrix(k, m);
            let (opt, qw, used_simd) = crate::vm::matmul_tracked(&a, &b).unwrap();
            assert!(
                !qw && used_simd == (m > 1),
                "expected used_simd={} for ({n},{k},{m}), got {used_simd}",
                m > 1
            );
            let refm = crate::vm::matmul_scalar_ref(&a, &b).unwrap();
            assert_real_bits_eq(&format!("matmul({n},{k},{m})"), &opt, &refm);
            assert_eq!(opt.has_missing(), refm.has_missing());
        }
    }

    /// `A' * B`, `A * B'` and `A' * B'` against the sum `p = 0..k` from `+0.0`, for every way that
    /// they are computed: dots, one row or column, `k == 1`, no tile, one tile, several tiles.
    #[test]
    fn transposed_products_match_the_left_to_right_sum() {
        let mut shapes = vec![
            // Tiles of 4,096 cells: exactly one, a short last one, eight columns at a time.
            (4, 512, 8),
            (5, 512, 9),
            (6, 300, 37),
            (9, 1030, 17),
            (17, 100, 43),
            (40, 37, 130),
            (3, 1, 300),
            (100, 1, 100),
            // The last depth with a tile and the first without.
            (4, RHS_TILE_MAX_DEPTH, 9),
            (4, RHS_TILE_MAX_DEPTH + 1, 5),
            // Blocks of rows.
            (9, 20_000, 14),
            (61, 2_300, 60),
        ];
        for n in [1usize, 2, 3, 4, 5, 7, 8, 9] {
            for k in [1usize, 2, 3, 8, 9] {
                for m in 1..=17usize {
                    shapes.push((n, k, m));
                }
            }
        }
        let mut rng = SplitMix64(0x51A0_00AA);
        let mut pool = ScratchPool::default();
        for (n, k, m) in shapes {
            let (a, b) = (rng.finite_matrix(n, k), rng.finite_matrix(k, m));
            let turned = |x: &RealMatrix| {
                let (r, c) = x.shape();
                let cells = (0..r * c).map(|i| x.as_slice()[i % r * c + i / r]);
                Matrix::from_vec(c, r, cells.collect()).unwrap()
            };
            let (at, bt) = (turned(&a), turned(&b));
            let (af, bf) = (a.as_finite_f64_slice(), b.as_finite_f64_slice());
            let (af, bf) = (af.unwrap(), bf.unwrap());
            let sums = (0..n * m).map(|cell| {
                let (i, j) = (cell / m, cell % m);
                MataReal::new((0..k).fold(0.0, |s, p| s + af[i * k + p] * bf[p * m + j]))
            });
            let expected = Matrix::from_vec(n, m, sums.collect()).unwrap();
            for (name, got) in [
                ("tn", matmul_tn_simd(&at, &b, Some(&mut pool)).unwrap().0),
                ("nt", matmul_nt_finite(&a, &bt, Some(&mut pool)).unwrap()),
                ("tt", matmul_tt_finite(&at, &bt, Some(&mut pool)).unwrap()),
                (
                    "nt without a pool",
                    matmul_nt_finite(&a, &bt, None).unwrap(),
                ),
            ] {
                assert_real_bits_eq(&format!("{name} ({n},{k},{m})"), &got, &expected);
                assert_eq!(got.has_missing(), expected.has_missing());
                // The next result is written into used cells.
                pool.recycle_real_matrix(got);
            }
        }
    }

    /// `A * B` with almost nothing but zeros in `A`, of both signs, where a sum can also be too
    /// large for a number.
    #[test]
    fn products_of_sparse_rows_match_the_left_to_right_sum() {
        let mut rng = SplitMix64(0x51A0_00AB);
        for (n, k, m) in [(2, 16, 8), (1, 90, 90), (9, 130, 45), (13, 70, 133)] {
            let (full, b) = (rng.finite_matrix(n, k), rng.finite_matrix(k, m));
            for kind in 0..5 {
                let cells = full.as_slice().iter().enumerate().map(|(at, &v)| {
                    let (i, p) = (at / k, at % k);
                    let keep = [p == i, (p + i) % 9 == 0, p + 1 == k, false, p % 11 == 0][kind];
                    match (keep, kind) {
                        (true, 4) => MataReal::new(8e307),
                        (true, _) => v,
                        _ => MataReal::new(if at % 2 == 0 { 0.0 } else { -0.0 }),
                    }
                });
                let a = Matrix::from_vec(n, k, cells.collect()).unwrap();
                let af = a.as_finite_f64_slice().unwrap();
                let bf = b.as_finite_f64_slice().unwrap();
                assert!(MatmulSparseRowsOp::is_worth_it(af, k, m) || k < 20 || kind == 1);
                let sums = (0..n * m).map(|cell| {
                    let (i, j) = (cell / m, cell % m);
                    MataReal::new((0..k).fold(0.0, |s, p| s + af[i * k + p] * bf[p * m + j]))
                });
                let expected = Matrix::from_vec(n, m, sums.collect()).unwrap();
                let (got, ..) = crate::vm::matmul_tracked(&a, &b).unwrap();
                assert_real_bits_eq(&format!("({n},{k},{m}) kind {kind}"), &got, &expected);
                assert_eq!(got.has_missing(), expected.has_missing());
            }
        }
    }

    /// `X' * X` against `X' * Y` with a copy of `X`, and against the plain sums.
    #[test]
    fn a_matrix_times_itself_matches_the_left_to_right_sum() {
        let mut rng = SplitMix64(0x51A0_00AC);
        let mut shapes = vec![(13, 21_000), (60, 2_300), (90, 1_600), (33, 8), (70, 2)];
        for n in 1..=21 {
            shapes.extend([(n, 1), (n, 19), (n, 8_192usize.div_ceil(n * n)), (n, 700)]);
        }
        for (n, k) in shapes {
            for huge in [false, true] {
                let mut x = rng.finite_matrix(k, n);
                if huge {
                    // Sums that leave the range of Mata's numbers in the first block and come back
                    // in the last one, and sums that do not come back.
                    for j in 0..n {
                        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                        x.set_real(0, j, MataReal::new(1e154)).unwrap();
                        x.set_real(k - 1, j, MataReal::new(sign * 1e154)).unwrap();
                    }
                }
                let copy = Matrix::from_vec(k, n, x.as_slice().to_vec()).unwrap();
                let xf = x.as_finite_f64_slice().unwrap();
                let sums = (0..n * n).map(|cell| {
                    let (i, j) = (cell / n, cell % n);
                    MataReal::new((0..k).fold(0.0, |s, p| s + xf[p * n + i] * xf[p * n + j]))
                });
                let expected = Matrix::from_vec(n, n, sums.collect()).unwrap();
                for (name, y) in [("itself", &x), ("copy", &copy)] {
                    let got = matmul_tn_simd(&x, y, None).unwrap().0;
                    assert_real_bits_eq(&format!("{name} ({k},{n}) {huge}"), &got, &expected);
                    assert_eq!(got.has_missing(), expected.has_missing());
                }
            }
        }
    }

    #[test]
    fn products_with_missing_values_match_the_scalar_loop() {
        let mut rng = SplitMix64(0x51A0_00AB);
        let mut pool = ScratchPool::default();
        for n in [1usize, 2, 4, 5, 9, 33] {
            for k in [2usize, 3, 8, 19] {
                for m in [2usize, 3, 4, 8, 13, 300] {
                    // Missing values everywhere, on one side only, and in a single cell.
                    let mut one = rng.finite_matrix(k, m);
                    one.set_real(k / 2, m / 2, MataReal::missing(MissingTag::A))
                        .unwrap();
                    for (a, b) in [
                        (rng.any_matrix(n, k), rng.any_matrix(k, m)),
                        (rng.any_matrix(n, k), rng.finite_matrix(k, m)),
                        (rng.finite_matrix(n, k), one),
                    ] {
                        let scalar = crate::vm::matmul_scalar_ref(&a, &b).unwrap();
                        let got = crate::vm::matmul_with_scratch(&a, &b, Some(&mut pool));
                        let got = got.unwrap().0;
                        assert_real_bits_eq(&format!("({n},{k},{m})"), &got, &scalar);
                        assert_eq!(got.has_missing(), scalar.has_missing());
                        pool.recycle_real_matrix(got);
                    }
                }
            }
        }
    }

    /// `A * B`, `A' * B`, `A * B'`, `A' * B'` and `X' * X` in blocks and without, with missing
    /// values in no, one, some or all lines.
    #[test]
    fn turned_products_with_missing_values_match_the_scalar_loop() {
        let turned = |x: &RealMatrix| {
            let (r, c) = x.shape();
            let cells = (0..r * c).map(|i| x.as_slice()[i % r * c + i / r]);
            Matrix::from_vec(c, r, cells.collect()).unwrap()
        };
        let mut rng = SplitMix64(0x51A0_00AD);
        let mut pool = ScratchPool::default();
        let mut shapes = vec![
            // Blocks of `p`: the last one short, and one of a single `p`.
            (9, 11_521, 14),
            (13, 10_100, 13),
            // One column: blocks of its own.
            (7, 9_000, 1),
            (300, 700, 1),
            (1, 9_000, 1),
            // Deeper than a tile of `A * B'`.
            (4, RHS_TILE_MAX_DEPTH + 1, 5),
        ];
        for n in [1usize, 2, 4, 5, 9] {
            for k in [1usize, 2, 9, 70] {
                for m in [1usize, 2, 8, 13] {
                    // `1 x 1` is a number, not a matrix.
                    if n * k > 1 && k * m > 1 {
                        shapes.push((n, k, m));
                    }
                }
            }
        }
        for (n, k, m) in shapes {
            for share in [1, n * k / 300 + 2, n * k] {
                // Some missing values in `A`, in `B`, in both.
                for sides in 1..=3 {
                    let (mut a, mut b) = (rng.finite_matrix(n, k), rng.finite_matrix(k, m));
                    for (side, x) in [(1, &mut a), (2, &mut b)] {
                        if sides & side == 0 {
                            continue;
                        }
                        let (rows, cols) = x.shape();
                        for _ in 0..share {
                            let (i, j) = (
                                rng.next_u64() as usize % rows,
                                rng.next_u64() as usize % cols,
                            );
                            let v = [MataReal::MISSING, MataReal::missing(MissingTag::B)][i % 2];
                            x.set_real(i, j, v).unwrap();
                        }
                    }
                    let (at, bt) = (turned(&a), turned(&b));
                    let expected = crate::vm::matmul_scalar_ref(&a, &b).unwrap();
                    let itself = crate::vm::matmul_scalar_ref(&bt, &b).unwrap();
                    let rows = crate::vm::matmul_scalar_ref(&a, &at).unwrap();
                    let shape = format!("({n},{k},{m}) {share} {sides}");
                    for (name, got, expected) in [
                        (
                            "nn",
                            crate::vm::matmul_with_scratch(&a, &b, Some(&mut pool))
                                .unwrap()
                                .0,
                            &expected,
                        ),
                        (
                            "tn",
                            matmul_tn_simd(&at, &b, Some(&mut pool)).unwrap().0,
                            &expected,
                        ),
                        (
                            "nt",
                            matmul_with_turned_rhs(&a, &bt, false, Some(&mut pool)).unwrap(),
                            &expected,
                        ),
                        (
                            "tt",
                            matmul_with_turned_rhs(&at, &bt, true, None).unwrap(),
                            &expected,
                        ),
                        (
                            "rows",
                            matmul_with_turned_rhs(&a, &a, false, Some(&mut pool)).unwrap(),
                            &rows,
                        ),
                        (
                            "itself",
                            matmul_tn_simd(&b, &b, Some(&mut pool)).unwrap().0,
                            &itself,
                        ),
                    ] {
                        assert_real_bits_eq(&format!("{name} {shape}"), &got, expected);
                        assert_eq!(got.has_missing(), expected.has_missing(), "{name} {shape}");
                        pool.recycle_real_matrix(got);
                    }
                }
            }
        }
    }

    #[test]
    fn complex_product_matches_the_sum_of_complex_products() {
        let mut rng = SplitMix64(0x51A0_00AC);
        let mut fast = 0;
        for n in [2usize, 4, 5] {
            for k in [1usize, 2, 3, 9] {
                for m in 8..=17usize {
                    // Numbers up to 100, then hazards: huge numbers and missing values.
                    for scale in [Some(100.0), Some(1e-160), None] {
                        let mut matrix = |r: usize, c: usize| {
                            let mut part = || match scale {
                                Some(scale) => {
                                    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 52) as f64;
                                    MataReal::new((u - 1.0) * scale)
                                }
                                None => rng.next_hazard_any(),
                            };
                            let cells = (0..r * c).map(|_| MataComplex::from_parts(part(), part()));
                            Matrix::from_vec(r, c, cells.collect()).unwrap()
                        };
                        let (a, b) = (matrix(n, k), matrix(k, m));
                        let Some(got) = complex_matmul(&a, &b).unwrap() else {
                            assert!(scale.is_none());
                            continue;
                        };
                        fast += 1;
                        for i in 0..n {
                            for j in 0..m {
                                let sum = (0..k).fold(MataComplex::new(0.0, 0.0), |sum, p| {
                                    let (x, y) = (a.as_slice()[i * k + p], b.as_slice()[p * m + j]);
                                    crate::vm::c_add(sum, crate::vm::c_mul(x, y))
                                });
                                let v = got.as_slice()[i * m + j];
                                for (x, y) in [(v.re, sum.re), (v.im, sum.im)] {
                                    assert_eq!(
                                        x.to_stata_double().to_bits(),
                                        y.to_stata_double().to_bits(),
                                        "({n},{k},{m})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(fast >= 2 * 3 * 4 * 10);
    }

    #[test]
    fn simd_cross_and_crossdev_exhaustive_symmetry_and_scalar_x_safety() {
        let mut rng = SplitMix64(0x51A0_0004);
        // Exhaustive small-world (n, kx, kz) in {0..=9}^3 with constants & weights.
        for n in 0..=9usize {
            for kx in 0..=9usize {
                for kz in 0..=9usize {
                    let x = rng.finite_matrix(n, kx);
                    let z = rng.finite_matrix(n, kz);
                    let xc = (n + kx) % 2 == 1;
                    let zc = (n + kz) % 2 == 1;
                    let w = match (n + kx + kz) % 3 {
                        0 => None,
                        1 => Some(Matrix::scalar(rng.next_hazard_finite())),
                        _ => Some(rng.finite_matrix(n, 1)),
                    };
                    let (opt, _) = cross_tracked(
                        CrossSide {
                            data: &x,
                            constant: xc,
                            mean: None,
                        },
                        w.as_ref(),
                        CrossSide {
                            data: &z,
                            constant: zc,
                            mean: None,
                        },
                        false,
                        true,
                    )
                    .unwrap();
                    let (refm, _) = cross_tracked(
                        CrossSide {
                            data: &x,
                            constant: xc,
                            mean: None,
                        },
                        w.as_ref(),
                        CrossSide {
                            data: &z,
                            constant: zc,
                            mean: None,
                        },
                        false,
                        false,
                    )
                    .unwrap();
                    assert_real_bits_eq(&format!("cross({n},{kx},{kz})"), &opt, &refm);
                }
            }
        }
        // SIMD-boundary cross & crossdev + exact bitwise `issymmetric(X'X)`.
        let x = rng.finite_matrix(17, 33);
        let z = rng.finite_matrix(17, 19);
        let w = rng.finite_matrix(17, 1);
        let xm = mean_with_quad_tracked(&x, None, true, true).unwrap().0;
        let zm = mean_with_quad_tracked(&z, None, true, true).unwrap().0;
        let (xx_opt, used_simd) = cross_tracked(
            CrossSide {
                data: &x,
                constant: true,
                mean: None,
            },
            None,
            CrossSide {
                data: &x,
                constant: true,
                mean: None,
            },
            false,
            true,
        )
        .unwrap();
        assert!(used_simd);
        let (xx_ref, _) = cross_tracked(
            CrossSide {
                data: &x,
                constant: true,
                mean: None,
            },
            None,
            CrossSide {
                data: &x,
                constant: true,
                mean: None,
            },
            false,
            false,
        )
        .unwrap();
        assert_real_bits_eq("cross(X,1,X,1)", &xx_opt, &xx_ref);
        // Exact bitwise X'X symmetry (`issymmetric(X'X)`).
        let k = xx_opt.rows();
        for i in 0..k {
            for j in 0..k {
                assert_eq!(
                    xx_opt.get(i, j).unwrap().to_stata_double().to_bits(),
                    xx_opt.get(j, i).unwrap().to_stata_double().to_bits(),
                    "X'X asymmetric at ({i},{j})"
                );
            }
        }
        // Weighted crossdev with finite means (hits SIMD path) + hazard means (hits safe fallback).
        let mut xm_b = RealMatrixBuilder::new(1, 33).unwrap();
        for j in 0..33 {
            xm_b.push(MataReal::new((j as f64) * 0.25 - 3.5));
        }
        let xm_fin = xm_b.finish().unwrap();
        let mut zm_b = RealMatrixBuilder::new(1, 19).unwrap();
        for j in 0..19 {
            zm_b.push(MataReal::new((j as f64) * (-0.125) + 1.25));
        }
        let zm_fin = zm_b.finish().unwrap();
        let (cd_opt, cd_simd) = cross_tracked(
            CrossSide {
                data: &x,
                constant: true,
                mean: Some(&xm_fin),
            },
            Some(&w),
            CrossSide {
                data: &z,
                constant: true,
                mean: Some(&zm_fin),
            },
            false,
            true,
        )
        .unwrap();
        assert!(cd_simd);
        let (cd_ref, _) = cross_tracked(
            CrossSide {
                data: &x,
                constant: true,
                mean: Some(&xm_fin),
            },
            Some(&w),
            CrossSide {
                data: &z,
                constant: true,
                mean: Some(&zm_fin),
            },
            false,
            false,
        )
        .unwrap();
        assert_real_bits_eq("crossdev(X,1,xm_fin,w,Z,1,zm_fin)", &cd_opt, &cd_ref);

        // Also test crossdev with `mean(X)` (which may contain `.` due to 6e307 overflow): must still match Ref bit-for-bit.
        let (cd_ov_opt, _) = cross_tracked(
            CrossSide {
                data: &x,
                constant: true,
                mean: Some(&xm),
            },
            Some(&w),
            CrossSide {
                data: &z,
                constant: true,
                mean: Some(&zm),
            },
            false,
            true,
        )
        .unwrap();
        let (cd_ov_ref, _) = cross_tracked(
            CrossSide {
                data: &x,
                constant: true,
                mean: Some(&xm),
            },
            Some(&w),
            CrossSide {
                data: &z,
                constant: true,
                mean: Some(&zm),
            },
            false,
            false,
        )
        .unwrap();
        assert_real_bits_eq("crossdev(X,1,xm_ov,w,Z,1,zm_ov)", &cd_ov_opt, &cd_ov_ref);

        // Scalar-X safety (`cross(2.5, 3.0, 4.0)` routes to scalar path cleanly).
        let sx = Matrix::scalar(MataReal::new(2.5));
        let sw = Matrix::scalar(MataReal::new(3.0));
        let sz = Matrix::scalar(MataReal::new(4.0));
        let (sc_opt, sc_simd) = cross_tracked(
            CrossSide {
                data: &sx,
                constant: false,
                mean: None,
            },
            Some(&sw),
            CrossSide {
                data: &sz,
                constant: false,
                mean: None,
            },
            false,
            true,
        )
        .unwrap();
        assert!(!sc_simd);
        let (sc_ref, _) = cross_tracked(
            CrossSide {
                data: &sx,
                constant: false,
                mean: None,
            },
            Some(&sw),
            CrossSide {
                data: &sz,
                constant: false,
                mean: None,
            },
            false,
            false,
        )
        .unwrap();
        assert_real_bits_eq("scalar cross(2.5, 3.0, 4.0)", &sc_opt, &sc_ref);
    }

    #[test]
    fn simd_reductions_and_extremes_preserve_signed_zero_ties() {
        let mut rng = SplitMix64(0x51A0_0005);
        for &(r, k) in &[
            (1, 1),
            (17, 1),
            (17, 19),
            (19, 33),
            (5, 255),
            (5, 256),
            (5, 257),
        ] {
            let x = rng.finite_matrix(r, k);
            let wv = rng.finite_matrix(r, 1);
            let ws = Matrix::scalar(MataReal::new(2.5));
            let w0 = Matrix::scalar(MataReal::ZERO);
            for w in [None, Some(&ws), Some(&w0), Some(&wv)] {
                let (m_opt, used_simd) = mean_with_quad_tracked(&x, w, true, true).unwrap();
                assert_eq!(used_simd, r > 0 && k > 1, "mean used_simd ({r},{k})");
                let (m_ref, ref_simd) = mean_with_quad_tracked(&x, w, true, false).unwrap();
                assert!(!ref_simd);
                assert_real_bits_eq(&format!("mean({r},{k})"), &m_opt, &m_ref);
            }
            let (mt_opt, _) = mean_transpose_finite_simd(&x).unwrap();
            let xt = x.try_transpose().unwrap();
            let (mt_ref, _) = mean_with_quad_tracked(&xt, None, true, false).unwrap();
            assert_real_bits_eq(&format!("mean_transpose({r},{k})"), &mt_opt, &mt_ref);
            let (cs_opt, cs_simd) = colsum_finite_simd(&x).unwrap();
            assert_eq!(cs_simd, r > 0 && k > 1, "colsum used_simd ({r},{k})");
            for j in 0..k {
                let mut acc = 0.0f64;
                for i in 0..r {
                    acc += x.get(i, j).unwrap().to_stata_double();
                }
                assert_eq!(
                    cs_opt.get(0, j).unwrap().to_stata_double().to_bits(),
                    MataReal::new(acc).to_stata_double().to_bits()
                );
            }
        }

        // Signed-zero tie test across EVERY lane position in [0..33] and across SIMD chunk edges.
        for len in [2usize, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
            for pos_first in 0..len {
                for pos_second in (pos_first + 1)..len {
                    for (first_zero, second_zero) in [(0.0f64, -0.0f64), (-0.0f64, 0.0f64)] {
                        // Min case: all positive except two zeros -> first_zero MUST win.
                        let mut v_min = vec![2.5f64; len];
                        v_min[pos_first] = first_zero;
                        v_min[pos_second] = second_zero;
                        let (got_min, used_min) = extreme_all_finite_simd(&v_min, true);
                        assert_eq!(used_min, len >= 8);
                        assert_eq!(
                            got_min.to_stata_double().to_bits(),
                            first_zero.to_bits(),
                            "min tie failed len={len} pos=({pos_first},{pos_second})"
                        );
                        // Max case: all negative except two zeros -> first_zero MUST win.
                        let mut v_max = vec![-2.5f64; len];
                        v_max[pos_first] = first_zero;
                        v_max[pos_second] = second_zero;
                        let (got_max, used_max) = extreme_all_finite_simd(&v_max, false);
                        assert_eq!(used_max, len >= 8);
                        assert_eq!(
                            got_max.to_stata_double().to_bits(),
                            first_zero.to_bits(),
                            "max tie failed len={len} pos=({pos_first},{pos_second})"
                        );
                    }
                }
            }
        }

        // Column-wise signed-zero tie test across 33 columns (multiple SIMD chunks + tail).
        let mut mat_min = vec![MataReal::new(5.0); 4 * 33];
        let mut mat_max = vec![MataReal::new(-5.0); 4 * 33];
        for j in 0..33 {
            let (first, second) = if j % 2 == 0 {
                (MataReal::new(-0.0), MataReal::new(0.0))
            } else {
                (MataReal::new(0.0), MataReal::new(-0.0))
            };
            mat_min[33 + j] = first;
            mat_min[3 * 33 + j] = second;
            mat_max[33 + j] = first;
            mat_max[3 * 33 + j] = second;
        }
        let mm_min = Matrix::from_vec(4, 33, mat_min).unwrap();
        let mm_max = Matrix::from_vec(4, 33, mat_max).unwrap();
        let (cmin, used_cmin) = extreme_col_finite_simd(&mm_min, true).unwrap();
        let (cmax, used_cmax) = extreme_col_finite_simd(&mm_max, false).unwrap();
        assert!(used_cmin && used_cmax);
        for j in 0..33 {
            let expected_bits = if j % 2 == 0 {
                (-0.0f64).to_bits()
            } else {
                0.0f64.to_bits()
            };
            assert_eq!(
                cmin.get(0, j).unwrap().to_stata_double().to_bits(),
                expected_bits,
                "colmin signed-zero tie failed at col {j}"
            );
            assert_eq!(
                cmax.get(0, j).unwrap().to_stata_double().to_bits(),
                expected_bits,
                "colmax signed-zero tie failed at col {j}"
            );
        }
    }

    #[test]
    fn mata_t02_four_bitwise_identities_collinear_pivots_quad_untouched_and_simd_counters() {
        let src = r#"
real colvector run_t02_contract()
{
    real matrix X, Y, Z, C, Q, R, P, V, S
    real colvector b, x, y, xb, out
    real rowvector m, mw, w_row, ev
    real colvector w
    real scalar i, j

    // 17 x 33 non-integer matrix for all 4 bitwise identities.
    X = J(17, 33, 0)
    Y = J(17, 33, 0)
    for (i = 1; i <= 17; i++) {
        for (j = 1; j <= 33; j++) {
            X[i, j] = (i * 0.37 - j * 0.19) * ((mod(i + j, 2) == 0) ? 1 : -1)
            Y[i, j] = (i * 0.13 + j * 0.29) - 2.1
        }
    }
    b = (1::33) :* 0.17 :- 2.3
    x = (1::33) :* 0.31 :- 4.7
    y = (1::33) :* (-0.23) :+ 3.1
    w = (1::17) :* 0.11 :+ 0.5

    out = J(0, 1, .)

    // Bitwise identity 1: (X*b)[i] == X[i,.]*b
    xb = X * b
    for (i = 1; i <= 17; i++) {
        out = out \ xb[i] \ (X[i, .] * b)
    }
    // Bitwise identity 2: x'y == cross(x, y)
    out = out \ (x' * y) \ cross(x, y)
    // Bitwise identity 3: sum(x) == colsum(x)
    out = out \ sum(x) \ colsum(x)
    // Bitwise identity 4: mean(X)[j] == mean(X[., j]) (unweighted & weighted)
    m = mean(X)
    mw = mean(X, w)
    for (j = 1; j <= 33; j++) {
        out = out \ m[j] \ mean(X[., j]) \ mw[j] \ mean(X[., j], w)
    }

    // Collinear non-integer matrix for qrd, qrsolve (pivoted QR), qrinv, invsym, eigensystem.
    Z = J(17, 5, 0)
    Z[., 1] = X[., 1]
    Z[., 2] = X[., 2]
    Z[., 3] = 0.7 * Z[., 1] + 1.3 * Z[., 2]
    Z[., 4] = -0.3 * Z[., 1] + 2.1 * Z[., 2]
    Z[., 5] = X[., 3]
    Q = .; R = .
    qrd(Z, Q, R)
    out = out \ vec(R)
    out = out \ qrsolve(Z, X[., 4], P) \ P
    out = out \ vec(qrinv(Z))
    S = cross(Z, Z)
    out = out \ issymmetric(S) \ vec(invsym(S))
    V = .; ev = .
    eigensystem(S, V, ev)
    out = out \ vec(Re(ev)) \ vec(Im(ev))

    // Exercise SIMD elementwise, colon_compare, abs, sqrt, neg, min/max/colmin/colmax/rowmin/rowmax.
    C = (((X :+ Y) :- 0.5) :* (Y :/ (abs(X) :+ 1.0)))
    out = out \ vec(C) \ vec(-C) \ vec(abs(C)) \ vec(sqrt(abs(C)))
    out = out \ vec(C :<= X) \ vec(C :== Y) \ vec(C :> 0)
    out = out \ min(C) \ max(C) \ vec(colmin(C)) \ vec(colmax(C)) \ vec(rowmin(C)) \ vec(rowmax(C))
    out = out \ vec(colsum(C)) \ vec(rowsum(C))
    out = out \ cross(2.5, 3.0, 4.0)
    return(out)
}
RES = run_t02_contract()
"#;

        let run_with = |engine: MataEngineMode| {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, src, &RunOptions::abort()).unwrap();
            let res = match vm.global("RES").unwrap() {
                MataValue::RealMatrix(m) => m.clone(),
                other => panic!("expected RealMatrix, got {other:?}"),
            };
            (res, vm.exec_counters().clone())
        };

        let (bc_out, c_bc) = run_with(MataEngineMode::Bytecode);
        let (ast_out, c_ast) = run_with(MataEngineMode::Ast);

        assert_real_bits_eq("Bytecode vs Ast", &bc_out, &ast_out);

        // Verify all 4 bitwise identities hold verbatim in the returned pairs!
        let s = bc_out.as_slice();
        let mut idx = 0;
        // Identity 1: 17 pairs
        for i in 0..17 {
            assert_eq!(
                s[idx].to_stata_double().to_bits(),
                s[idx + 1].to_stata_double().to_bits(),
                "Identity 1 (X*b)[{i}] == X[{i},.]*b failed"
            );
            idx += 2;
        }
        // Identity 2: x'y == cross(x, y)
        assert_eq!(
            s[idx].to_stata_double().to_bits(),
            s[idx + 1].to_stata_double().to_bits(),
            "Identity 2 x'y == cross(x,y) failed"
        );
        idx += 2;
        // Identity 3: sum(x) == colsum(x)
        assert_eq!(
            s[idx].to_stata_double().to_bits(),
            s[idx + 1].to_stata_double().to_bits(),
            "Identity 3 sum(x) == colsum(x) failed"
        );
        idx += 2;
        // Identity 4: 33 columns × (unweighted pair, weighted pair)
        for j in 0..33 {
            assert_eq!(
                s[idx].to_stata_double().to_bits(),
                s[idx + 1].to_stata_double().to_bits(),
                "Identity 4 unweighted mean(X)[{j}] == mean(X[.,{j}]) failed"
            );
            assert_eq!(
                s[idx + 2].to_stata_double().to_bits(),
                s[idx + 3].to_stata_double().to_bits(),
                "Identity 4 weighted mean(X,w)[{j}] == mean(X[.,{j}],w) failed"
            );
            idx += 4;
        }

        // Execution counters prove SIMD paths executed under both Bytecode and Ast.
        assert!(c_bc.simd_ops > 0, "Bytecode must execute SIMD ops");
        assert!(c_ast.simd_ops > 0, "Ast must execute SIMD ops");

        // Verify all 10 `quad*` functions stay on untouched scalar QuadSum paths (0 `simd_ops`
        // AND 0 direct entries into `mean_finite_simd`, even on wide 4x16 missing-free matrices).
        let quad_setup = r#"
X = (1.1, 2.2, 3.3 \ 4.4, 5.5, 6.6 \ 7.7, 8.8, 9.9 \ 0.1, -0.2, 0.3)
X16 = J(4, 16, 1) + ((1::4) * (1..16)) :/ 10
W = (1.5 \ 2.5 \ 0.5 \ 3.0)
M16 = J(1, 16, 1.5)
"#;
        let quad_src = r#"
Q = quadsum(X) \ vec(quadcolsum(X16)) \ vec(quadrowsum(X16)) \ quadrunningsum(vec(X16))
Q = Q \ vec(quadcross(X16, W, X16)) \ vec(quadcrossdev(X16, M16, W, X16, M16))
Q = Q \ vec(quadmean(X16, W)) \ vec(quadvariance(X16, W)) \ vec(quadmeanvariance(X16, W)) \ vec(quadcorrelation(X16, W))
Q = Q \ vec(quadmean(X16)) \ vec(quadvariance(X16)) \ vec(quadmeanvariance(X16)) \ vec(quadcorrelation(X16))
"#;
        let mut vm_q_bc = MataVm::new();
        vm_q_bc.set_engine_mode(MataEngineMode::Bytecode);
        let mut vm_q_ast = MataVm::new();
        vm_q_ast.set_engine_mode(MataEngineMode::Ast);
        let mut host = TestHost::default();
        vm_q_bc
            .run(&mut host, quad_setup, &RunOptions::abort())
            .unwrap();
        vm_q_ast
            .run(&mut host, quad_setup, &RunOptions::abort())
            .unwrap();
        vm_q_bc.set_collect_counters(true);
        vm_q_ast.set_collect_counters(true);
        let simd_entries_before_quad = test_mean_finite_simd_entries();
        vm_q_bc
            .run(&mut host, quad_src, &RunOptions::abort())
            .unwrap();
        vm_q_ast
            .run(&mut host, quad_src, &RunOptions::abort())
            .unwrap();
        let simd_entries_after_quad = test_mean_finite_simd_entries();
        let MataValue::RealMatrix(q_bc) = vm_q_bc.global("Q").unwrap() else {
            panic!("expected Q");
        };
        let MataValue::RealMatrix(q_ast) = vm_q_ast.global("Q").unwrap() else {
            panic!("expected Q");
        };
        assert_real_bits_eq("all 10 quad* functions Bytecode vs Ast", q_bc, q_ast);
        // `quadcross` and `quadcrossdev` run the bit-exact non-reassociating Neumaier `QuadSum`
        // SIMD kernel (2 `simd_ops` in `quad_src`); the other 8 `quad*` builtins stay at 0
        // `simd_ops` and 0 `mean_finite_simd` entries.
        assert_eq!(
            vm_q_bc.exec_counters().simd_ops,
            2,
            "quad_src executes bit-exact QuadSum SIMD for quadcross/quadcrossdev only (2 simd_ops)"
        );
        assert_eq!(
            vm_q_ast.exec_counters().simd_ops,
            2,
            "quad_src executes bit-exact QuadSum SIMD for quadcross/quadcrossdev only under Ast (2 simd_ops)"
        );
        assert_eq!(
            simd_entries_after_quad - simd_entries_before_quad,
            0,
            "none of the 10 quad* builtins may ever enter mean_finite_simd"
        );

        // Confirm non-quad variance/meanvariance/correlation DO track SIMD entries and match
        // their scalar quad* counterparts bit-for-bit on complete matrices.
        let nonquad_src = r#"
NQ = vec(mean(X16, W)) \ vec(variance(X16, W)) \ vec(meanvariance(X16, W)) \ vec(correlation(X16, W))
NQ = NQ \ vec(mean(X16)) \ vec(variance(X16)) \ vec(meanvariance(X16)) \ vec(correlation(X16))
QQ = vec(quadmean(X16, W)) \ vec(quadvariance(X16, W)) \ vec(quadmeanvariance(X16, W)) \ vec(quadcorrelation(X16, W))
QQ = QQ \ vec(quadmean(X16)) \ vec(quadvariance(X16)) \ vec(quadmeanvariance(X16)) \ vec(quadcorrelation(X16))
"#;
        let mut vm_nq = MataVm::new();
        vm_nq.set_engine_mode(MataEngineMode::Bytecode);
        vm_nq
            .run(&mut host, quad_setup, &RunOptions::abort())
            .unwrap();
        vm_nq.set_collect_counters(true);
        let simd_entries_before_nq = test_mean_finite_simd_entries();
        vm_nq
            .run(&mut host, nonquad_src, &RunOptions::abort())
            .unwrap();
        let simd_entries_after_nq = test_mean_finite_simd_entries();
        assert_eq!(
            simd_entries_after_nq - simd_entries_before_nq,
            10,
            "non-quad mean(2)+variance(2)+meanvariance(4)+correlation(2) must enter mean_finite_simd exactly 10 times"
        );
        assert_eq!(
            vm_nq.exec_counters().simd_ops,
            10,
            "non-quad mean/variance/meanvariance/correlation must record exact simd_ops count"
        );
        let MataValue::RealMatrix(nq) = vm_nq.global("NQ").unwrap() else {
            panic!("expected NQ");
        };
        let MataValue::RealMatrix(qq) = vm_nq.global("QQ").unwrap() else {
            panic!("expected QQ");
        };
        assert_real_bits_eq("non-quad SIMD vs quad scalar mean/var/meanvar/corr", nq, qq);
    }

    #[test]
    fn simd_mask_and_kernels_agree_across_scalar_128_256_and_native_arch() {
        // Explicitly test `pulp::Scalar`, `Scalar128b`, `Scalar256b`, and native `Arch::new()`
        // so `M64_LANES == 0` / lane-width differences can never diverge across ISAs.
        let finite = [
            1.0f64,
            -0.0,
            MAX_MATA_DOUBLE,
            -MAX_MATA_DOUBLE,
            0.0,
            2.5,
            -3.5,
        ];
        let with_miss = [1.0f64, -0.0, MISSING_F64, 2.5, -3.5, 4.5, 5.5];
        let with_ovf = [6e307f64, 1.0, -6e307, 0.0, 2.0, -1.0, 3.0];

        assert!(!pulp::Scalar::new().vectorize(HasMissingOp(&finite)));
        assert!(!pulp::Scalar128b.vectorize(HasMissingOp(&finite)));
        assert!(!pulp::Scalar256b.vectorize(HasMissingOp(&finite)));
        assert!(!arch().dispatch(HasMissingOp(&finite)));

        assert!(pulp::Scalar::new().vectorize(HasMissingOp(&with_miss)));
        assert!(pulp::Scalar128b.vectorize(HasMissingOp(&with_miss)));
        assert!(pulp::Scalar256b.vectorize(HasMissingOp(&with_miss)));
        assert!(arch().dispatch(HasMissingOp(&with_miss)));

        // Neumaier `QuadSum` SIMD cancellation parity across Scalar / 128b / 256b / native Arch
        // (`[1e16, 1.0, -1e16]` cancels to `1.0 / 3.0`, not `0.0`, plus `-0.0` & overflow hazards).
        let cancel_rows = [
            1e16, -1e16, -0.0, 6e307, 1e16, 1.0, 1e-16, 1.0, 1.0, -0.0, 6e307, 1e-16, -1e16, 1.0,
            -1e16, 1e16, 0.0, -6e307, -1e16, -1e-16, -1e16,
        ];
        let mut out_s = vec![MataReal::ZERO; 7];
        let mut out_128 = vec![MataReal::ZERO; 7];
        let mut out_256 = vec![MataReal::ZERO; 7];
        let mut out_nat = vec![MataReal::ZERO; 7];
        let hm_s = pulp::Scalar::new().vectorize(MeanSimdOp {
            n: 3,
            k: 7,
            x: &cancel_rows,
            w: WeightSlice::Unweighted,
            out: &mut out_s,
        });
        let hm_128 = pulp::Scalar128b.vectorize(MeanSimdOp {
            n: 3,
            k: 7,
            x: &cancel_rows,
            w: WeightSlice::Unweighted,
            out: &mut out_128,
        });
        let hm_256 = pulp::Scalar256b.vectorize(MeanSimdOp {
            n: 3,
            k: 7,
            x: &cancel_rows,
            w: WeightSlice::Unweighted,
            out: &mut out_256,
        });
        let hm_nat = arch().dispatch(MeanSimdOp {
            n: 3,
            k: 7,
            x: &cancel_rows,
            w: WeightSlice::Unweighted,
            out: &mut out_nat,
        });
        assert_eq!(hm_s, hm_128);
        assert_eq!(hm_s, hm_256);
        assert_eq!(hm_s, hm_nat);
        assert_eq!(
            out_s[0].to_stata_double().to_bits(),
            (1.0f64 / 3.0).to_bits(),
            "Neumaier SIMD must preserve compensated 1.0/3.0 under 1e16 cancellation"
        );
        for j in 0..7 {
            assert_eq!(
                out_s[j].to_stata_double().to_bits(),
                out_128[j].to_stata_double().to_bits()
            );
            assert_eq!(
                out_s[j].to_stata_double().to_bits(),
                out_256[j].to_stata_double().to_bits()
            );
            assert_eq!(
                out_s[j].to_stata_double().to_bits(),
                out_nat[j].to_stata_double().to_bits()
            );
        }

        // Same cross-ISA check on `VerticalRowMeanQuadOp` (`mean(A')`, 7 rows × 3 cols).
        let cancel_t: Vec<f64> = (0..7)
            .flat_map(|col| (0..3).map(move |row| cancel_rows[row * 7 + col]))
            .collect();
        let mut mt_s = vec![MataReal::ZERO; 7];
        let mut mt_128 = vec![MataReal::ZERO; 7];
        let mut mt_256 = vec![MataReal::ZERO; 7];
        let mut mt_nat = vec![MataReal::ZERO; 7];
        let tm_s = pulp::Scalar::new().vectorize(VerticalRowMeanQuadOp {
            rows: 7,
            cols: 3,
            a: &cancel_t,
            out: &mut mt_s,
        });
        let tm_128 = pulp::Scalar128b.vectorize(VerticalRowMeanQuadOp {
            rows: 7,
            cols: 3,
            a: &cancel_t,
            out: &mut mt_128,
        });
        let tm_256 = pulp::Scalar256b.vectorize(VerticalRowMeanQuadOp {
            rows: 7,
            cols: 3,
            a: &cancel_t,
            out: &mut mt_256,
        });
        let tm_nat = arch().dispatch(VerticalRowMeanQuadOp {
            rows: 7,
            cols: 3,
            a: &cancel_t,
            out: &mut mt_nat,
        });
        assert_eq!(tm_s, tm_128);
        assert_eq!(tm_s, tm_256);
        assert_eq!(tm_s, tm_nat);
        for j in 0..7 {
            let expected = out_s[j].to_stata_double().to_bits();
            assert_eq!(mt_s[j].to_stata_double().to_bits(), expected);
            assert_eq!(mt_128[j].to_stata_double().to_bits(), expected);
            assert_eq!(mt_256[j].to_stata_double().to_bits(), expected);
            assert_eq!(mt_nat[j].to_stata_double().to_bits(), expected);
        }

        // Overflow detection (`6e307 + 6e307 -> .`) across all 4 SIMD lane widths.
        let mut out_s = vec![MataReal::ZERO; 7];
        let mut out_128 = vec![MataReal::ZERO; 7];
        let mut out_256 = vec![MataReal::ZERO; 7];
        let mut out_nat = vec![MataReal::ZERO; 7];
        let hm_s = pulp::Scalar::new().vectorize(BinOpOut {
            op: SimdBinOp::Add,
            sa: (1, 7),
            sb: (1, 7),
            cols: 7,
            a: &with_ovf,
            b: &with_ovf,
            out: &mut out_s,
        });
        let hm_128 = pulp::Scalar128b.vectorize(BinOpOut {
            op: SimdBinOp::Add,
            sa: (1, 7),
            sb: (1, 7),
            cols: 7,
            a: &with_ovf,
            b: &with_ovf,
            out: &mut out_128,
        });
        let hm_256 = pulp::Scalar256b.vectorize(BinOpOut {
            op: SimdBinOp::Add,
            sa: (1, 7),
            sb: (1, 7),
            cols: 7,
            a: &with_ovf,
            b: &with_ovf,
            out: &mut out_256,
        });
        let hm_nat = arch().dispatch(BinOpOut {
            op: SimdBinOp::Add,
            sa: (1, 7),
            sb: (1, 7),
            cols: 7,
            a: &with_ovf,
            b: &with_ovf,
            out: &mut out_nat,
        });
        assert!(hm_s && hm_128 && hm_256 && hm_nat);
        for i in 0..7 {
            let b = out_nat[i].to_stata_double().to_bits();
            assert_eq!(out_s[i].to_stata_double().to_bits(), b);
            assert_eq!(out_128[i].to_stata_double().to_bits(), b);
            assert_eq!(out_256[i].to_stata_double().to_bits(), b);
        }

        // Verify ALL remaining SIMD op structs agree bit-for-bit across Scalar / 128b / 256b / Arch.
        let a_mat = [
            1.0, -0.0, 6e307, -2.5, 3.25, 0.5, -1.5, 4.0, 2.0, -3.0, 0.125, -0.25,
        ]; // 4x3
        let b_mat = [
            0.5, -1.0, 2.0, 3.0, -0.0, 1.5, -2.0, 0.25, 4.0, -0.5, 1.0, 2.5, -1.5, 3.5, 0.75,
        ]; // 3x5
        let mut mm_s = vec![MataReal::ZERO; 20];
        let mut mm_128 = vec![MataReal::ZERO; 20];
        let mut mm_256 = vec![MataReal::ZERO; 20];
        let mut mm_nat = vec![MataReal::ZERO; 20];
        let mhm_s = pulp::Scalar::new().vectorize(MatmulIpjOp {
            n: 4,
            k: 3,
            m: 5,
            out_cols: 5,
            transpose_a: false,
            a: &a_mat,
            b: &b_mat,
            out: &mut mm_s,
        });
        let mhm_128 = pulp::Scalar128b.vectorize(MatmulIpjOp {
            n: 4,
            k: 3,
            m: 5,
            out_cols: 5,
            transpose_a: false,
            a: &a_mat,
            b: &b_mat,
            out: &mut mm_128,
        });
        let mhm_256 = pulp::Scalar256b.vectorize(MatmulIpjOp {
            n: 4,
            k: 3,
            m: 5,
            out_cols: 5,
            transpose_a: false,
            a: &a_mat,
            b: &b_mat,
            out: &mut mm_256,
        });
        let mhm_nat = arch().dispatch(MatmulIpjOp {
            n: 4,
            k: 3,
            m: 5,
            out_cols: 5,
            transpose_a: false,
            a: &a_mat,
            b: &b_mat,
            out: &mut mm_nat,
        });
        assert_eq!((mhm_s, mhm_128, mhm_256), (mhm_nat, mhm_nat, mhm_nat));
        for i in 0..20 {
            let b = mm_nat[i].to_stata_double().to_bits();
            assert_eq!(mm_s[i].to_stata_double().to_bits(), b);
            assert_eq!(mm_128[i].to_stata_double().to_bits(), b);
            assert_eq!(mm_256[i].to_stata_double().to_bits(), b);
        }

        // Unary, ColonCmp, Colsum, Mean, Cross, ExtremeCol across all 4 lane widths.
        let mut u_s = vec![MataReal::ZERO; 7];
        let mut u_128 = vec![MataReal::ZERO; 7];
        let mut u_256 = vec![MataReal::ZERO; 7];
        let mut u_nat = vec![MataReal::ZERO; 7];
        pulp::Scalar::new().vectorize(UnaryOut {
            op: SimdUnaryOp::Sqrt,
            src: &finite,
            out: &mut u_s,
        });
        pulp::Scalar128b.vectorize(UnaryOut {
            op: SimdUnaryOp::Sqrt,
            src: &finite,
            out: &mut u_128,
        });
        pulp::Scalar256b.vectorize(UnaryOut {
            op: SimdUnaryOp::Sqrt,
            src: &finite,
            out: &mut u_256,
        });
        arch().dispatch(UnaryOut {
            op: SimdUnaryOp::Sqrt,
            src: &finite,
            out: &mut u_nat,
        });
        for i in 0..7 {
            let b = u_nat[i].to_stata_double().to_bits();
            assert_eq!(u_s[i].to_stata_double().to_bits(), b);
            assert_eq!(u_128[i].to_stata_double().to_bits(), b);
            assert_eq!(u_256[i].to_stata_double().to_bits(), b);
        }

        let mut c_s = vec![MataReal::ZERO; 7];
        let mut c_128 = vec![MataReal::ZERO; 7];
        let mut c_256 = vec![MataReal::ZERO; 7];
        let mut c_nat = vec![MataReal::ZERO; 7];
        pulp::Scalar::new().vectorize(ColonCmpOut {
            op: SimdCmpOp::Le,
            sx: (1, 7),
            sy: (1, 7),
            cols: 7,
            x: &finite,
            y: &with_miss,
            out: &mut c_s,
        });
        pulp::Scalar128b.vectorize(ColonCmpOut {
            op: SimdCmpOp::Le,
            sx: (1, 7),
            sy: (1, 7),
            cols: 7,
            x: &finite,
            y: &with_miss,
            out: &mut c_128,
        });
        pulp::Scalar256b.vectorize(ColonCmpOut {
            op: SimdCmpOp::Le,
            sx: (1, 7),
            sy: (1, 7),
            cols: 7,
            x: &finite,
            y: &with_miss,
            out: &mut c_256,
        });
        arch().dispatch(ColonCmpOut {
            op: SimdCmpOp::Le,
            sx: (1, 7),
            sy: (1, 7),
            cols: 7,
            x: &finite,
            y: &with_miss,
            out: &mut c_nat,
        });
        for i in 0..7 {
            let b = c_nat[i].to_stata_double().to_bits();
            assert_eq!(c_s[i].to_stata_double().to_bits(), b);
            assert_eq!(c_128[i].to_stata_double().to_bits(), b);
            assert_eq!(c_256[i].to_stata_double().to_bits(), b);
        }

        let mut cs_s = vec![MataReal::ZERO; 5];
        let mut cs_128 = vec![MataReal::ZERO; 5];
        let mut cs_256 = vec![MataReal::ZERO; 5];
        let mut cs_nat = vec![MataReal::ZERO; 5];
        pulp::Scalar::new().vectorize(ColsumSimdOp {
            k: 5,
            x: &b_mat,
            out: &mut cs_s,
        });
        pulp::Scalar128b.vectorize(ColsumSimdOp {
            k: 5,
            x: &b_mat,
            out: &mut cs_128,
        });
        pulp::Scalar256b.vectorize(ColsumSimdOp {
            k: 5,
            x: &b_mat,
            out: &mut cs_256,
        });
        arch().dispatch(ColsumSimdOp {
            k: 5,
            x: &b_mat,
            out: &mut cs_nat,
        });
        for i in 0..5 {
            let b = cs_nat[i].to_stata_double().to_bits();
            assert_eq!(cs_s[i].to_stata_double().to_bits(), b);
            assert_eq!(cs_128[i].to_stata_double().to_bits(), b);
            assert_eq!(cs_256[i].to_stata_double().to_bits(), b);
        }

        let mut ec_s = vec![MataReal::ZERO; 5];
        let mut ec_128 = vec![MataReal::ZERO; 5];
        let mut ec_256 = vec![MataReal::ZERO; 5];
        let mut ec_nat = vec![MataReal::ZERO; 5];
        pulp::Scalar::new().vectorize(ExtremeColSimdOp {
            k: 5,
            x: &b_mat,
            want_less: true,
            out: &mut ec_s,
        });
        pulp::Scalar128b.vectorize(ExtremeColSimdOp {
            k: 5,
            x: &b_mat,
            want_less: true,
            out: &mut ec_128,
        });
        pulp::Scalar256b.vectorize(ExtremeColSimdOp {
            k: 5,
            x: &b_mat,
            want_less: true,
            out: &mut ec_256,
        });
        arch().dispatch(ExtremeColSimdOp {
            k: 5,
            x: &b_mat,
            want_less: true,
            out: &mut ec_nat,
        });
        for i in 0..5 {
            let b = ec_nat[i].to_stata_double().to_bits();
            assert_eq!(ec_s[i].to_stata_double().to_bits(), b);
            assert_eq!(ec_128[i].to_stata_double().to_bits(), b);
            assert_eq!(ec_256[i].to_stata_double().to_bits(), b);
        }

        let mut acc_s = vec![0.0f64; 25];
        let mut acc_128 = vec![0.0f64; 25];
        let mut acc_256 = vec![0.0f64; 25];
        let mut acc_nat = vec![0.0f64; 25];
        let mut cr_s = vec![MataReal::ZERO; 25];
        let mut cr_128 = vec![MataReal::ZERO; 25];
        let mut cr_256 = vec![MataReal::ZERO; 25];
        let mut cr_nat = vec![MataReal::ZERO; 25];
        pulp::Scalar::new().vectorize(CrossSimdOp {
            n: 3,
            kx_data: 5,
            kz_data: 5,
            kx: 5,
            kz: 5,
            x: &b_mat,
            z: &b_mat,
            z_constant: false,
            x_means: None,
            z_means: None,
            x_const_val: 1.0,
            z_const_val: 1.0,
            w: WeightSlice::Unweighted,
            valid_rows: None,
            symmetric: false,
            acc: &mut acc_s,
            out: &mut cr_s,
        });
        pulp::Scalar128b.vectorize(CrossSimdOp {
            n: 3,
            kx_data: 5,
            kz_data: 5,
            kx: 5,
            kz: 5,
            x: &b_mat,
            z: &b_mat,
            z_constant: false,
            x_means: None,
            z_means: None,
            x_const_val: 1.0,
            z_const_val: 1.0,
            w: WeightSlice::Unweighted,
            valid_rows: None,
            symmetric: false,
            acc: &mut acc_128,
            out: &mut cr_128,
        });
        pulp::Scalar256b.vectorize(CrossSimdOp {
            n: 3,
            kx_data: 5,
            kz_data: 5,
            kx: 5,
            kz: 5,
            x: &b_mat,
            z: &b_mat,
            z_constant: false,
            x_means: None,
            z_means: None,
            x_const_val: 1.0,
            z_const_val: 1.0,
            w: WeightSlice::Unweighted,
            valid_rows: None,
            symmetric: false,
            acc: &mut acc_256,
            out: &mut cr_256,
        });
        arch().dispatch(CrossSimdOp {
            n: 3,
            kx_data: 5,
            kz_data: 5,
            kx: 5,
            kz: 5,
            x: &b_mat,
            z: &b_mat,
            z_constant: false,
            x_means: None,
            z_means: None,
            x_const_val: 1.0,
            z_const_val: 1.0,
            w: WeightSlice::Unweighted,
            valid_rows: None,
            symmetric: false,
            acc: &mut acc_nat,
            out: &mut cr_nat,
        });
        for i in 0..25 {
            let b = cr_nat[i].to_stata_double().to_bits();
            assert_eq!(cr_s[i].to_stata_double().to_bits(), b);
            assert_eq!(cr_128[i].to_stata_double().to_bits(), b);
            assert_eq!(cr_256[i].to_stata_double().to_bits(), b);
        }

        // CrossSimdOp 4-backend bit-exactness across multi-block `n = 135 > IB = 128`,
        // unweighted symmetric `X'X`, `kz_data = 1` + `z_constant = true`, and vector weights.
        let n_big = 135usize;
        let x_big: Vec<f64> = (0..n_big * 5)
            .map(|i| ((i * 29 % 41) as f64 - 20.0) * 0.125)
            .collect();
        let z1_big: Vec<f64> = (0..n_big)
            .map(|i| ((i * 13 % 23) as f64 - 11.0) * 0.25)
            .collect();
        let w_big: Vec<f64> = (0..n_big).map(|i| 0.5 + (i % 7) as f64 * 0.375).collect();
        let x_means_big = [0.125, -0.25, 0.5, -0.375, 0.0625];
        let z_means_big = [0.25];
        for (kz_data, z_constant, z_slice, symmetric, w_slice, z_means) in [
            (
                5usize,
                false,
                x_big.as_slice(),
                true,
                WeightSlice::Unweighted,
                Some(x_means_big.as_slice()),
            ),
            (
                1usize,
                true,
                z1_big.as_slice(),
                false,
                WeightSlice::Vector(w_big.as_slice()),
                Some(z_means_big.as_slice()),
            ),
        ] {
            let kx = 5usize;
            let kz = kz_data + usize::from(z_constant);
            let run = |mode: u8| -> Vec<MataReal> {
                let mut acc = vec![0.0f64; kx * kz];
                let mut out = vec![MataReal::ZERO; kx * kz];
                let op = CrossSimdOp {
                    n: n_big,
                    kx_data: 5,
                    kz_data,
                    kx,
                    kz,
                    x: &x_big,
                    z: z_slice,
                    z_constant,
                    x_means: Some(&x_means_big),
                    z_means,
                    x_const_val: 1.0,
                    z_const_val: 1.0,
                    w: w_slice,
                    valid_rows: None,
                    symmetric,
                    acc: &mut acc,
                    out: &mut out,
                };
                match mode {
                    0 => {
                        pulp::Scalar::new().vectorize(op);
                    }
                    1 => {
                        pulp::Scalar128b.vectorize(op);
                    }
                    2 => {
                        pulp::Scalar256b.vectorize(op);
                    }
                    _ => {
                        arch().dispatch(op);
                    }
                }
                out
            };
            let o_s = run(0);
            let o_128 = run(1);
            let o_256 = run(2);
            let o_nat = run(3);
            for i in 0..kx * kz {
                let b = o_nat[i].to_stata_double().to_bits();
                assert_eq!(o_s[i].to_stata_double().to_bits(), b);
                assert_eq!(o_128[i].to_stata_double().to_bits(), b);
                assert_eq!(o_256[i].to_stata_double().to_bits(), b);
            }
        }
    }

    #[test]
    fn simd_ops_counter_distinguishes_true_simd_from_sequential() {
        // Sequential operations must NOT increment `simd_ops`, while true `pulp` SIMD ops
        // MUST increment `simd_ops`.
        let run_and_count = |code: &[u8], engine: MataEngineMode| {
            let mut vm = MataVm::new();
            vm.set_engine_mode(engine);
            vm.set_collect_counters(true);
            let mut host = TestHost::default();
            vm.run(&mut host, code, &RunOptions::abort()).unwrap();
            vm.exec_counters().clone()
        };

        for engine in [MataEngineMode::Ast, MataEngineMode::Bytecode] {
            // Sequential-only paths: sum(1), rowsum, 1x9 * 9x1 dot, 9x9 * 9x1 matvec, colsum(k=1), min(len=3).
            let seq_only = br#"
void f_seq() {
    real scalar s
    real matrix A, v, r1, r2
    A = J(9, 9, 1.5)
    v = J(9, 1, 2.0)
    s = sum(1) + sum(v) + min((1, 2, 3)) + max((1, 2, 3)) + colsum(v) + mean(v)
    r1 = rowsum(A)
    r2 = A * v
    s = s + (v' * v) + r1[1] + r2[1]
}
f_seq()
"#;
            let c_seq = run_and_count(seq_only, engine);
            assert_eq!(
                c_seq.simd_ops, 0,
                "sequential ops must not increment simd_ops ({engine:?}): {c_seq:?}"
            );

            // True SIMD paths: non-scalar +, -, *, cross, colsum(k>=2), mean(k>=2), min(len>=8), abs, :==.
            for (label, code) in [
                (
                    "binop_add",
                    &b"A = J(9, 9, 1); B = J(9, 9, 2); C = A + B"[..],
                ),
                (
                    "matmul_2d",
                    &b"A = J(9, 9, 1); B = J(9, 9, 2); C = A * B"[..],
                ),
                ("cross_2d", &b"A = J(9, 5, 1); C = cross(A, A)"[..]),
                ("colsum_2d", &b"A = J(9, 5, 1); C = colsum(A)"[..]),
                ("mean_2d", &b"A = J(9, 5, 1); C = mean(A)"[..]),
                ("min_ge8", &b"A = J(1, 9, 1); s = min(A)"[..]),
                ("abs_2d", &b"A = J(3, 3, -1); C = abs(A)"[..]),
                ("cmp_2d", &b"A = J(3, 3, 1); C = (A :== 1)"[..]),
            ] {
                let c_opt = run_and_count(code, engine);
                assert!(
                    c_opt.simd_ops > 0,
                    "{label} should dispatch pulp SIMD ({engine:?}): {c_opt:?}"
                );
            }

            // Nested `svsolve(I(9), I(9))` must propagate its inner 9x9 matmul SIMD dispatch.
            let c_svsolve_opt = run_and_count(b"A = I(9); B = I(9); X = svsolve(A, B)", engine);
            assert!(
                c_svsolve_opt.simd_ops > 0,
                "svsolve(I(9), I(9)) must propagate nested matmul simd_ops ({engine:?}): {c_svsolve_opt:?}"
            );
        }
    }

    #[test]
    fn aie279_m4_register_blocked_matmul_bit_exact_across_shapes_and_backends() {
        for &transpose_a in &[false, true] {
            for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 13] {
                for k in [1usize, 2, 5, 11] {
                    for m in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 19] {
                        let a: Vec<f64> = (0..n * k)
                            .map(|idx| {
                                ((idx as f64) * 0.37 - 4.1) * if idx % 3 == 0 { -1.0 } else { 1.0 }
                            })
                            .collect();
                        let b: Vec<f64> = (0..k * m)
                            .map(|idx| {
                                ((idx as f64) * 0.23 + 1.3) * if idx % 2 == 0 { 1.0 } else { -1.0 }
                            })
                            .collect();
                        let mut ref_out = vec![MataReal::ZERO; n * m];
                        let mut ref_missing = false;
                        for i in 0..n {
                            for j in 0..m {
                                let mut acc = 0.0f64;
                                for p in 0..k {
                                    let av = if transpose_a {
                                        a[p * n + i]
                                    } else {
                                        a[i * k + p]
                                    };
                                    acc += av * b[p * m + j];
                                }
                                let cell = MataReal::new(acc);
                                if cell.is_missing() {
                                    ref_missing = true;
                                }
                                ref_out[i * m + j] = cell;
                            }
                        }
                        let mut out_s = vec![MataReal::ZERO; n * m];
                        let mut out_128 = vec![MataReal::ZERO; n * m];
                        let mut out_256 = vec![MataReal::ZERO; n * m];
                        let mut out_nat = vec![MataReal::ZERO; n * m];
                        let hm_s = pulp::Scalar::new().vectorize(MatmulIpjOp {
                            n,
                            k,
                            m,
                            out_cols: m,
                            transpose_a,
                            a: &a,
                            b: &b,
                            out: &mut out_s,
                        });
                        let hm_128 = pulp::Scalar128b.vectorize(MatmulIpjOp {
                            n,
                            k,
                            m,
                            out_cols: m,
                            transpose_a,
                            a: &a,
                            b: &b,
                            out: &mut out_128,
                        });
                        let hm_256 = pulp::Scalar256b.vectorize(MatmulIpjOp {
                            n,
                            k,
                            m,
                            out_cols: m,
                            transpose_a,
                            a: &a,
                            b: &b,
                            out: &mut out_256,
                        });
                        let hm_nat = arch().dispatch(MatmulIpjOp {
                            n,
                            k,
                            m,
                            out_cols: m,
                            transpose_a,
                            a: &a,
                            b: &b,
                            out: &mut out_nat,
                        });
                        assert_eq!(
                            (hm_s, hm_128, hm_256, hm_nat),
                            (ref_missing, ref_missing, ref_missing, ref_missing)
                        );
                        for idx in 0..n * m {
                            let rb = ref_out[idx].to_stata_double().to_bits();
                            assert_eq!(
                                out_s[idx].to_stata_double().to_bits(),
                                rb,
                                "Scalar t={transpose_a} ({n},{k},{m})[{idx}]"
                            );
                            assert_eq!(
                                out_128[idx].to_stata_double().to_bits(),
                                rb,
                                "128b t={transpose_a} ({n},{k},{m})[{idx}]"
                            );
                            assert_eq!(
                                out_256[idx].to_stata_double().to_bits(),
                                rb,
                                "256b t={transpose_a} ({n},{k},{m})[{idx}]"
                            );
                            assert_eq!(
                                out_nat[idx].to_stata_double().to_bits(),
                                rb,
                                "nat t={transpose_a} ({n},{k},{m})[{idx}]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn aie279_m5_quad_cross_simd_bit_exact_across_shapes_weights_missings_and_backends() {
        let make_mat = |rows: usize, cols: usize, seed: usize, with_missing: bool| {
            let mut v = Vec::with_capacity(rows * cols);
            for i in 0..rows {
                for j in 0..cols {
                    if with_missing && (i * 7 + j * 3 + seed).is_multiple_of(23) {
                        v.push(MataReal::MISSING);
                    } else {
                        let base = (((i + 1) * 13 + (j + 1) * 17 + seed) as f64) * 0.137 - 4.25;
                        // Inject large alternating magnitudes to exercise Neumaier compensation.
                        let val = if i.is_multiple_of(4) {
                            1e12 + base
                        } else if i % 4 == 2 {
                            -1e12 + base
                        } else {
                            base
                        };
                        v.push(MataReal::new(val));
                    }
                }
            }
            Matrix::from_vec(rows, cols, v).unwrap()
        };

        for &n in &[1usize, 13, 128, 129, 260] {
            for &(kx_d, kz_d) in &[
                (0usize, 0),
                (1, 1),
                (4, 1),
                (9, 1),
                (5, 5),
                (9, 11),
                (11, 9),
            ] {
                for &with_missing in &[false, true] {
                    if (kx_d == 0 && kz_d == 0) && with_missing {
                        continue;
                    }
                    let x = make_mat(n, kx_d, 1, with_missing);
                    let z_other = make_mat(n, kz_d, 7, with_missing);
                    let w_vec = make_mat(n, 1, 19, with_missing);
                    let w_sc = Matrix::scalar(MataReal::new(2.75));
                    let w_miss = Matrix::scalar(MataReal::MISSING);
                    let xm = if kx_d > 0 {
                        Some(make_mat(1, kx_d, 31, false))
                    } else {
                        None
                    };
                    let zm = if kz_d > 0 {
                        Some(make_mat(1, kz_d, 43, false))
                    } else {
                        None
                    };

                    for &use_sym in &[false, true] {
                        if use_sym && kx_d != kz_d {
                            continue;
                        }
                        let z_ref = if use_sym { &x } else { &z_other };
                        let z_mean_ref = if use_sym { xm.as_ref() } else { zm.as_ref() };
                        for &(xc, zc) in &[(false, false), (true, true), (true, false)] {
                            if use_sym && xc != zc {
                                continue;
                            }
                            if kx_d + usize::from(xc) == 0 || kz_d + usize::from(zc) == 0 {
                                continue;
                            }
                            for &dev in &[false, true] {
                                if dev && (xm.is_none() || z_mean_ref.is_none()) {
                                    continue;
                                }
                                let xs = CrossSide {
                                    data: &x,
                                    constant: xc,
                                    mean: if dev { xm.as_ref() } else { None },
                                };
                                let zs = CrossSide {
                                    data: z_ref,
                                    constant: zc,
                                    mean: if dev { z_mean_ref } else { None },
                                };
                                for w_opt in [None, Some(&w_sc), Some(&w_vec), Some(&w_miss)] {
                                    for &quad in &[true, false] {
                                        let (ref_res, _) = crate::linalg::cross_tracked(
                                            xs, w_opt, zs, quad, false,
                                        )
                                        .unwrap();
                                        let (opt_res, _) =
                                            crate::linalg::cross_tracked(xs, w_opt, zs, quad, true)
                                                .unwrap();
                                        assert_real_bits_eq(
                                            &format!(
                                                "n={n} ({kx_d},{kz_d}) miss={with_missing} sym={use_sym} c=({xc},{zc}) dev={dev} quad={quad}"
                                            ),
                                            &opt_res,
                                            &ref_res,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Explicitly cross-check all 4 `pulp` backends (`Scalar`, `Scalar128b`, `Scalar256b`,
        // native `Arch`) on `QuadCrossSimdOp` across `n = 135 > QUAD_CROSS_IB`.
        let x = make_mat(135, 9, 3, false);
        let z = make_mat(135, 11, 11, false);
        let wv = make_mat(135, 1, 29, false);
        let xm = make_mat(1, 9, 37, false);
        let zm = make_mat(1, 11, 41, false);
        let xs = CrossSide {
            data: &x,
            constant: true,
            mean: Some(&xm),
        };
        let zs = CrossSide {
            data: &z,
            constant: true,
            mean: Some(&zm),
        };
        let (ref_m, _) = crate::linalg::cross_tracked(xs, Some(&wv), zs, true, false).unwrap();
        let (kx, kz) = (10, 12);
        let run_backend = |dispatch: fn(QuadCrossSimdOp<'_>) -> bool| {
            let mut sum_buf = vec![0.0f64; kx * kz];
            let mut comp_buf = vec![0.0f64; kx * kz];
            let mut out = vec![MataReal::ZERO; kx * kz];
            let op = QuadCrossSimdOp {
                n: 135,
                kx_data: 9,
                kz_data: 11,
                kx,
                kz,
                x: x.as_finite_f64_slice().unwrap(),
                z: z.as_finite_f64_slice().unwrap(),
                z_constant: true,
                x_means: Some(xm.as_finite_f64_slice().unwrap()),
                z_means: Some(zm.as_finite_f64_slice().unwrap()),
                x_const_val: 1.0,
                z_const_val: 1.0,
                w: WeightSlice::Vector(wv.as_finite_f64_slice().unwrap()),
                valid_rows: None,
                symmetric: false,
                sum_buf: &mut sum_buf,
                comp_buf: &mut comp_buf,
                out: &mut out,
            };
            let _ = dispatch(op);
            Matrix::from_vec(kx, kz, out).unwrap()
        };
        let m_s = run_backend(|op| pulp::Scalar::new().vectorize(op));
        let m_128 = run_backend(|op| pulp::Scalar128b.vectorize(op));
        let m_256 = run_backend(|op| pulp::Scalar256b.vectorize(op));
        let m_nat = run_backend(|op| arch().dispatch(op));
        assert_real_bits_eq("QuadCross Scalar vs ref", &m_s, &ref_m);
        assert_real_bits_eq("QuadCross 128b vs ref", &m_128, &ref_m);
        assert_real_bits_eq("QuadCross 256b vs ref", &m_256, &ref_m);
        assert_real_bits_eq("QuadCross native vs ref", &m_nat, &ref_m);
    }

    #[test]
    fn quad_cross_of_mostly_zeros_has_the_bits_of_all_products() {
        // Few entries, of very different sizes, zeros of both signs, some rows with a missing value.
        let make = |rows: usize, cols: usize, salt: usize, size: f64, missing: bool| {
            let mut cells = Vec::with_capacity(rows * cols);
            for i in 0..rows {
                for j in 0..cols {
                    let h = (i * 7919 + j * 104_729 + salt * 31) % 1009;
                    let sign = if h.is_multiple_of(2) { 1.0 } else { -1.0 };
                    let v = match h % 97 {
                        0 => sign * (h as f64 + 0.1),
                        1 => sign * size / (h as f64 + 3.0),
                        2 => sign * 1e-9 * h as f64,
                        _ => sign * 0.0,
                    };
                    cells.push(if missing && i % 17 == 3 && j == i % cols {
                        MataReal::MISSING
                    } else {
                        MataReal::new(v)
                    });
                }
            }
            Matrix::from_vec(rows, cols, cells).unwrap()
        };
        fn side(data: &RealMatrix, constant: bool) -> CrossSide<'_> {
            CrossSide {
                data,
                constant,
                mean: None,
            }
        }
        let (mut sparse, mut with_missing_sums) = (0, 0);
        for (rows, kx, kz) in [(1, 40, 60), (128, 40, 60), (278, 90, 35), (278, 50, 50)] {
            for (size, missing) in [(1e12, false), (1e12, true), (1e170, false)] {
                let x = make(rows, kx, 1, size, missing);
                let other = make(rows, kz, 5, size, missing);
                let weights = (0..rows).map(|i| MataReal::new(0.75 + (i % 5) as f64 / 3.0));
                let weights = Matrix::from_vec(rows, 1, weights.collect()).unwrap();
                let (small, large) = (
                    Matrix::scalar(MataReal::new(1.5)),
                    Matrix::scalar(MataReal::new(1e200)),
                );
                let zs = if kx == kz {
                    vec![&other, &x]
                } else {
                    vec![&other]
                };
                for z in zs {
                    for w in [None, Some(&small), Some(&weights), Some(&large)] {
                        for constants in [(false, false), (true, false), (false, true)] {
                            let (x, z) = (side(&x, constants.0), side(z, constants.1));
                            let (all, _) = cross_tracked(x, w, z, true, false).unwrap();
                            let (fast, simd) = cross_tracked(x, w, z, true, true).unwrap();
                            assert_real_bits_eq(&format!("{rows} {kx} {kz} {size}"), &fast, &all);
                            assert_eq!(fast.has_missing(), all.has_missing());
                            sparse += usize::from(!simd);
                            with_missing_sums += usize::from(!simd && all.has_missing());
                        }
                    }
                }
            }
        }
        assert!(sparse > 100, "{sparse}");
        assert!(with_missing_sums > 0);
    }

    #[test]
    fn aie279_m6_panelsum_simd_bit_exact_across_backends_and_weights() {
        let n = 40usize;
        let panels = [(0usize, 10), (10, 10), (10, 27), (27, 40), (5, 15)];
        for &k in &[1usize, 2, 5, 11] {
            let x_vals: Vec<MataReal> = (0..n * k)
                .map(|idx| MataReal::new(((idx * 17 + 3) as f64) * 0.125 - 7.5))
                .collect();
            let x = Matrix::from_vec(n, k, x_vals).unwrap();
            let w_vec = Matrix::from_vec(
                n,
                1,
                (0..n)
                    .map(|i| MataReal::new(0.25 + (i % 7) as f64 * 0.5))
                    .collect(),
            )
            .unwrap();
            let w_sc = Matrix::scalar(MataReal::new(3.25));

            for w_opt in [None, Some(&w_sc), Some(&w_vec)] {
                // Reference scalar column-major accumulation matching pre-M6 `panelsum`.
                let mut ref_out = Vec::with_capacity(panels.len() * k);
                for &(start, end) in &panels {
                    for col in 0..k {
                        let mut s = 0.0f64;
                        for row in start..end {
                            let v = x.as_slice()[row * k + col].value().unwrap();
                            let wt = match w_opt {
                                Some(wm) if wm.rows() == 1 => wm.as_slice()[0].value().unwrap(),
                                Some(wm) => wm.as_slice()[row].value().unwrap(),
                                None => 1.0,
                            };
                            s += v * wt;
                        }
                        ref_out.push(MataReal::new(s));
                    }
                }
                let ref_m = Matrix::from_vec(panels.len(), k, ref_out).unwrap();
                let (got, _) = panelsum_finite_simd(&x, w_opt, &panels).unwrap();
                assert_real_bits_eq(&format!("panelsum native k={k}"), &got, &ref_m);

                // Cross-check all 4 `pulp` backends.
                let xf = x.as_finite_f64_slice().unwrap();
                let ws = match w_opt {
                    None => WeightSlice::Unweighted,
                    Some(wm) if wm.rows() == 1 => {
                        WeightSlice::Scalar(wm.as_slice()[0].to_stata_double())
                    }
                    Some(wm) => WeightSlice::Vector(wm.as_finite_f64_slice().unwrap()),
                };
                for (label, run) in [
                    (
                        "Scalar",
                        (|op: PanelSumSimdOp<'_>| pulp::Scalar::new().vectorize(op))
                            as fn(PanelSumSimdOp<'_>) -> bool,
                    ),
                    ("128b", |op| pulp::Scalar128b.vectorize(op)),
                    ("256b", |op| pulp::Scalar256b.vectorize(op)),
                    ("native", |op| arch().dispatch(op)),
                ] {
                    let mut acc = vec![0.0f64; k];
                    let mut out = vec![MataReal::ZERO; panels.len() * k];
                    let _ = run(PanelSumSimdOp {
                        k,
                        x: xf,
                        w: ws,
                        panels: &panels,
                        acc: &mut acc,
                        out: &mut out,
                    });
                    let bm = Matrix::from_vec(panels.len(), k, out).unwrap();
                    assert_real_bits_eq(&format!("panelsum {label} k={k}"), &bm, &ref_m);
                }
            }
        }
    }

    #[test]
    fn aie279_m9_quad_score_info_is_bit_exact_across_backends() {
        for p in [0usize, 1, 3, 4, 5, 9, 16] {
            let (n, stride) = (57usize, crate::linalg::QuadScoreInfo::stride(p));
            let mut x = vec![0.0f64; n * stride];
            for i in 0..n {
                for c in 0..p {
                    let k = i * (c + 3);
                    if k % 4 != 1 {
                        x[i * stride + c] = (k as f64 * 0.61).sin() * 10f64.powi(c as i32 - 2);
                    }
                }
            }
            let g: Vec<f64> = (0..n).map(|i| (i as f64 * 1.7).cos()).collect();
            let h: Vec<f64> = (0..n).map(|i| (i % 5) as f64 * 0.23).collect();

            let mut score = vec![crate::linalg::QuadSum::default(); p];
            let mut info = vec![crate::linalg::QuadSum::default(); p * p];
            for i in 0..n {
                for a in 0..p {
                    score[a].add(g[i] * x[i * stride + a]);
                    for c in 0..=a {
                        info[a * p + c].add(h[i] * x[i * stride + a] * x[i * stride + c]);
                    }
                }
            }
            let bits = |v: f64| v.to_bits();
            let len = (p + 1) * stride;
            for (label, run) in [
                (
                    "Scalar",
                    (|op: QuadScoreInfoOp<'_>| pulp::Scalar::new().vectorize(op))
                        as fn(QuadScoreInfoOp<'_>),
                ),
                ("128b", |op| pulp::Scalar128b.vectorize(op)),
                ("256b", |op| pulp::Scalar256b.vectorize(op)),
                ("512b", |op| pulp::Scalar512b.vectorize(op)),
                ("native", |op| arch().dispatch(op)),
            ] {
                if stride == 0 {
                    continue;
                }
                let (mut sum, mut comp) = (vec![0.0f64; len], vec![0.0f64; len]);
                run(QuadScoreInfoOp {
                    x: &x,
                    stride,
                    g: &g,
                    h: &h,
                    first: 0,
                    sum: &mut sum,
                    comp: &mut comp,
                });
                for a in 0..p {
                    let what = format!("{label} p={p} a={a}");
                    assert_eq!(bits(sum[a] + comp[a]), bits(score[a].value()), "{what}");
                    for c in 0..=a {
                        let at = (a + 1) * stride + c;
                        let want = info[a * p + c].value();
                        assert_eq!(bits(sum[at] + comp[at]), bits(want), "{what} c={c}");
                    }
                }
            }
            // Rows in blocks and cells in two parts give the same result as one pass.
            for cut in 0..=p + 1 {
                let mut acc = crate::linalg::QuadScoreInfo::new(p);
                for part in &mut acc.parts(vec![0..cut, cut..p + 1]) {
                    for start in (0..n).step_by(10) {
                        let end = (start + 10).min(n);
                        part.add_rows(
                            &x[start * stride..end * stride],
                            &g[start..end],
                            &h[start..end],
                        );
                    }
                }
                let (got_score, got_info) = acc.finish();
                for a in 0..p {
                    assert_eq!(bits(got_score[a]), bits(score[a].value()));
                    for c in 0..p {
                        let want = info[a.max(c) * p + a.min(c)].value();
                        assert_eq!(bits(got_info[a * p + c]), bits(want));
                    }
                }
            }
        }
    }

    #[test]
    fn aie279_m8_dimsel_indices_simd_across_backends_and_edge_cases() {
        let valid: Vec<f64> = (0..19).map(|i| ((i * 7) % 13 + 1) as f64).collect();
        let expected: Vec<usize> = valid.iter().map(|&v| (v as usize) - 1).collect();

        // Exact integer chunk must succeed identically across Scalar / 128b / 256b / native.
        for mode in 0..4u8 {
            let mut out = vec![99usize];
            let ok = match mode {
                0 => pulp::Scalar::new().vectorize(DimSelIndicesSimdOp {
                    chunk: &valid,
                    upper: 14.0,
                    out: &mut out,
                }),
                1 => pulp::Scalar128b.vectorize(DimSelIndicesSimdOp {
                    chunk: &valid,
                    upper: 14.0,
                    out: &mut out,
                }),
                2 => pulp::Scalar256b.vectorize(DimSelIndicesSimdOp {
                    chunk: &valid,
                    upper: 14.0,
                    out: &mut out,
                }),
                _ => dim_sel_chunk_to_indices_simd(&valid, 13, &mut out),
            };
            assert!(ok, "mode={mode}");
            assert_eq!(&out[..1], &[99]);
            assert_eq!(&out[1..], expected.as_slice());
        }

        // Fractional, zero, negative, OOB, and NaN inputs must return false and roll back `out`.
        for bad in [
            [1.0, 2.5, 3.0, 4.0, 5.0],
            [1.0, 2.0, 0.0, 4.0, 5.0],
            [1.0, 2.0, 3.0, 14.0, 5.0],
            [1.0, 2.0, 3.0, 4.0, -1.0],
            [1.0, 2.0, 3.0, 4.0, f64::NAN],
            [1.0, 2.0, 3.0, 4.0, 13.999_999],
        ] {
            let mut out = vec![77usize];
            assert!(!dim_sel_chunk_to_indices_simd(&bad, 13, &mut out));
            assert_eq!(out, vec![77usize], "must roll back on {bad:?}");
        }
    }
}
