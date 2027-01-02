//! Mata v2 built-ins: nonsymmetric eigensystems, polynomials, triangular solves, symmetric
//! matrix powers, the noncentral F family, panel sums, logical reductions, random-number
//! helpers, extreme-value indices, associative-array iteration, and introspection.
//!
//! Every behavior here was pinned by black-box differential runs against StataNow/SE 19.5:
//!
//! - Eigenvalues come back sorted by modulus, largest first; equal moduli appear in the
//!   reverse of LAPACK `dgeev` order (`(0, -1 \ 1, 0)` gives `(-1i, 1i)`). Eigenvectors are
//!   `dgeev`'s (unit length, a complex vector's largest component real), so their signs are
//!   those of the reference algorithm ported in `crate::eigen`. `lefteigensystem()` returns
//!   the left eigenvectors as the rows of `X` (so `X * A = diag(L) * X`) and `L` as a column.
//! - `polyroots(c)` (coefficients in ascending powers) are the eigenvalues of the companion
//!   matrix with the normalized coefficients across its first row, ordered like
//!   `eigenvalues()`.
//! - `solvelower()`/`solveupper()` treat a diagonal element with `|d| <= eta` as zero (the
//!   solution element is set to 0 and the rank drops), with `eta = 1e-13 * mean(|diag|)`
//!   scaled by a positive `tol`, or `-tol` when `tol < 0`; the optional `d` replaces the
//!   diagonal.
//! - `runiformint()` draws `a + floor(u * 2^k)` with rejection of values `>= b - a + 1`
//!   (`k = ceil(log2(b - a + 1))`), one `r x c` block per element of `a`, interleaved into the
//!   result; `rdiscrete()` is Walker's alias method with two uniforms per draw; the other
//!   distributions are in [`random`].
//! - `minindex(v, k, i, w)` lists the indices of the `k` smallest distinct values (ties
//!   expanded, missing ignored; `k < 0` means the `|k|` largest) and `w` the `(start, count)`
//!   of each value's run in `i`.
//! - `sizeof()` counts 8 bytes per real, 16 per complex, and `8 + length` per string.

use super::*;
use crate::eigen;

/// The eigen `rcond` argument is an in/out flag: the reciprocal condition numbers are
/// stored only when it comes in as a nonzero, nonmissing real scalar; otherwise it is
/// left untouched.
fn rcond_requested(c: &Call<'_>, i: usize) -> bool {
    c.has(i)
        && matches!(c.real(i), Ok(m) if m.len() == 1
            && m.as_slice()[0].value().is_some_and(|v| v != 0.0))
}

/// The eigen `nobalance` argument: absent, zero and missing all mean "balance first".
fn balance_requested(c: &Call<'_>, i: usize) -> MataResult<bool> {
    Ok(c.opt_f64(i)?.is_none_or(|v| v == 0.0))
}

fn b_eigenvalues(c: &mut Call<'_>, clear_input: bool) -> MataResult<MataValue> {
    c.arity(1, 3)?;
    let a = c.real(0)?.into_owned();
    let balance = balance_requested(c, 2)?;
    let want = rcond_requested(c, 1);
    let r = eigen_decompose(&a, false, want, balance, want, true)?;
    if want {
        c.set(1, r.rcond_value(false)?)?;
    }
    if clear_input {
        c.set(0, rv(Matrix::empty(0, 0)?))?;
    }
    r.values_value(false)
}

fn b_matpowersym(c: &mut Call<'_>, in_place: bool) -> MataResult<MataValue> {
    c.arity(2, 2)?;
    let a = c.real(0)?.into_owned();
    let p = c.real_scalar(1)?;
    let out = matpowersym(&a, p)?;
    if in_place {
        c.set(0, rv(out))?;
        return Ok(MataValue::Void);
    }
    Ok(rv(out))
}

fn b_jumble(c: &mut Call<'_>, in_place: bool) -> MataResult<MataValue> {
    c.arity(1, 1)?;
    let v = c.value(0)?.into_owned();
    let perm = unorder(c, v.shape().0)?;
    let out = crate::vm::select_value(&v, Some(&perm), None)?;
    if in_place {
        c.set(0, out)?;
        return Ok(MataValue::Void);
    }
    Ok(out)
}

/// 20-point Gauss-Legendre rule on `[-1, 1]`: positive nodes and their weights.
const GAUSS_20: [(f64, f64); 10] = [
    (0.076_526_521_133_497_33, 0.152_753_387_130_725_85),
    (0.227_785_851_141_645_08, 0.149_172_986_472_603_75),
    (0.373_706_088_715_419_56, 0.142_096_109_318_382_05),
    (0.510_867_001_950_827_1, 0.131_688_638_449_176_63),
    (0.636_053_680_726_515, 0.118_194_531_961_518_42),
    (0.746_331_906_460_150_8, 0.101_930_119_817_240_44),
    (0.839_116_971_822_218_8, 0.083_276_741_576_704_75),
    (0.912_234_428_251_326, 0.062_672_048_334_109_06),
    (0.963_971_927_277_913_8, 0.040_601_429_800_386_94),
    (0.993_128_599_185_094_9, 0.017_614_007_139_152_12),
];

impl MataReal {
    /// `binormal(h, k, r)`: `P(X <= h, Y <= k)` for standard normals with correlation `r`, in
    /// Mata and in Stata expressions. As in Stata, a probability below 1e-15 is 0 and `|r| > 1`
    /// gives missing.
    #[must_use]
    pub fn binormal(h: f64, k: f64, r: f64) -> Self {
        if r.is_nan() || r.abs() > 1.0 {
            return Self::MISSING;
        }
        // `normal(-40)` is 0; larger limits would overflow below.
        let (h, k) = (h.clamp(-40.0, 40.0), k.clamp(-40.0, 40.0));
        let sign = r.signum();
        let p = if r == 1.0 {
            normal(h.min(k))
        } else if r == -1.0 {
            normal(h.min(k)) - normal(-h.max(k))
        } else {
            // The derivative with respect to `r` is the density. With `r = sign * cos(t)` it is
            // integrated from independence (`t = pi / 2`) to `t = acos(|r|)`, in panels that
            // halve `t`, because it can turn sharply where `t` is about `|h - sign * k|`.
            let (gap, product) = (h - sign * k, sign * h * k);
            let end = r.abs().acos();
            let mut far = std::f64::consts::FRAC_PI_2;
            let mut area = 0.0;
            while far > end {
                let near = end.max(far / 2.0);
                let (mid, half) = ((far + near) / 2.0, (far - near) / 2.0);
                for (node, weight) in GAUSS_20 {
                    for t in [mid - half * node, mid + half * node] {
                        let (sin, cos) = t.sin_cos();
                        let exponent = gap * gap / (2.0 * sin * sin) + product / (1.0 + cos);
                        area += half * weight * (-exponent).exp();
                    }
                }
                far = near;
            }
            normal(h) * normal(k) + sign * area / std::f64::consts::TAU
        };
        Self::new(if p < 1e-15 { 0.0 } else { p })
    }
}

/// `binormal()` by element. As in Stata, the arguments are r-conformable: each has one row or as
/// many as the longest, and the same for columns, so a column and a row make a matrix.
fn b_binormal(c: &mut Call<'_>) -> MataResult<MataValue> {
    c.arity(3, 3)?;
    let args = [c.real(0)?, c.real(1)?, c.real(2)?];
    let rows = args.iter().map(|m| m.rows()).max().unwrap_or(0);
    let cols = args.iter().map(|m| m.cols()).max().unwrap_or(0);
    let fits = |len: usize, all: usize| len == 1 || len == all;
    if !(args.iter()).all(|m| fits(m.rows(), rows) && fits(m.cols(), cols)) {
        return Err(conformability("binormal()"));
    }
    let mut out = crate::value::alloc_elements(rows, cols)?;
    for i in 0..rows {
        for j in 0..cols {
            out.push(match args.each_ref().map(|m| bcast(m, i, j).value()) {
                [Some(h), Some(k), Some(r)] => MataReal::binormal(h, k, r),
                _ => MataReal::MISSING,
            });
        }
    }
    Ok(rv(Matrix::from_vec(rows, cols, out)?))
}

pub(super) fn register(
    map: &mut std::collections::HashMap<&'static str, super::BuiltinEntry>,
    next_id: &mut u16,
) {
    use crate::effects::{
        ArgModeSpec as A, BuiltinArgMode as B, BuiltinEffects as E, BuiltinMeta as M,
    };
    super::register_builtins!(map, next_id,
        // ----- nonsymmetric eigensystems -----
        "eigensystem" [M::mutate_base_plus((1 << 1) | (1 << 2), 4, 1 << 3, E::PURE)] => |c| {
            c.arity(3, 5)?;
            let a = c.real(0)?.into_owned();
            let balance = balance_requested(c, 4)?;
            let want = rcond_requested(c, 3);
            let r = eigen_decompose(&a, false, true, balance, want, true)?;
            c.set(1, r.vectors_value()?)?;
            c.set(2, r.values_value(false)?)?;
            if want {
                c.set(3, r.rcond_value(false)?)?;
            }
            Ok(MataValue::Void)
        },
        "lefteigensystem" [M::mutate_base_plus((1 << 1) | (1 << 2), 4, 1 << 3, E::PURE)] => |c| {
            c.arity(3, 5)?;
            let a = c.real(0)?.into_owned();
            let balance = balance_requested(c, 4)?;
            let want = rcond_requested(c, 3);
            let r = eigen_decompose(&a, true, true, balance, want, true)?;
            c.set(1, r.vectors_value()?)?;
            c.set(2, r.values_value(true)?)?;
            if want {
                c.set(3, r.rcond_value(true)?)?;
            }
            Ok(MataValue::Void)
        },
        // The underscore forms destroy their input: A comes back 0 x 0.
        "_eigensystem" | "_lefteigensystem" [M::mutate_base_plus((1 << 0) | (1 << 1) | (1 << 2), 4, 1 << 3, E::PURE)] => |c| {
            c.arity(3, 5)?;
            let left = c.name == "_lefteigensystem";
            let a = c.real(0)?.into_owned();
            let balance = balance_requested(c, 4)?;
            let want = rcond_requested(c, 3);
            let r = eigen_decompose(&a, left, true, balance, want, true)?;
            c.set(1, r.vectors_value()?)?;
            c.set(2, r.values_value(left)?)?;
            if want {
                c.set(3, r.rcond_value(left)?)?;
            }
            c.set(0, rv(Matrix::empty(0, 0)?))?;
            Ok(MataValue::Void)
        },
        "eigenvalues" [M::mutate_from(2, B::MutateSlot(1 << 1), E::PURE)] => |c| b_eigenvalues(c, false),
        "_eigenvalues" [M::mutate_base_plus(1 << 0, 2, 1 << 1, E::PURE)] => |c| b_eigenvalues(c, true),
        // `_eigen_la(todo, A, X, L, rcond, nobalance)`: the step behind the functions above, with
        // the eigenvalues in the order LAPACK finds them. `todo` is 1 for right and 2 for left
        // eigenvectors; any other value leaves `X` alone.
        "_eigen_la" [M::mutate_slot((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4), E::PURE)] => |c| {
            c.arity(6, 6)?;
            for (i, j) in [(1, 3), (1, 4), (3, 4)] {
                if c.same_exact_lvalue(i, j)? {
                    let why = "_eigen_la(): identical arguments not allowed";
                    return Err(MataError::runtime(3002, why));
                }
            }
            let todo = c.real_scalar(0)?.value();
            let left = todo == Some(2.0);
            let vectors = left || todo == Some(1.0);
            c.real_scalar(4)?;
            let want = rcond_requested(c, 4);
            let balance = balance_requested(c, 5)?;
            let a = destroyed_matrix(c, 1)?;
            let r = eigen_decompose(&a, left, vectors, balance, want, false)?;
            c.set(1, rv(Matrix::empty(0, 0)?))?;
            if r.failed {
                // No convergence: everything asked for is empty and the return code is 1.
                let (rows, cols) = if left { (0, 1) } else { (1, 0) };
                c.set(3, MataValue::ComplexMatrix(Matrix::empty(rows, cols)?))?;
                if vectors {
                    c.set(2, MataValue::ComplexMatrix(Matrix::empty(0, 0)?))?;
                }
                if want {
                    c.set(4, rv(Matrix::empty(rows, cols)?))?;
                }
                return Ok(rcount(1));
            }
            c.set(3, r.values_value(left)?)?;
            if vectors {
                c.set(2, r.vectors_value()?)?;
            }
            if want {
                c.set(4, r.rcond_value(left)?)?;
            }
            Ok(rcount(0))
        },

        // ----- polynomials (coefficients in ascending powers) -----
        "polyeval" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let p = poly_coefs(c, 0)?;
            let x = c.real(1)?;
            let out = x.try_map(|xv| match xv.value() {
                Some(x) if p.iter().all(Option::is_some) => {
                    let mut acc = 0.0;
                    for k in p.iter().rev() {
                        acc = acc * x + k.unwrap_or(0.0);
                    }
                    MataReal::new(acc)
                }
                _ => MataReal::MISSING,
            })?;
            Ok(rv(out))
        },
        "polyadd" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let a = poly_coefs(c, 0)?;
            let b = poly_coefs(c, 1)?;
            let n = a.len().max(b.len());
            let mut out = crate::value::alloc_elements(1, n)?;
            for i in 0..n {
                let x = a.get(i).copied().unwrap_or(Some(0.0));
                let y = b.get(i).copied().unwrap_or(Some(0.0));
                out.push(match (x, y) {
                    (Some(x), Some(y)) => MataReal::new(x + y),
                    _ => MataReal::MISSING,
                });
            }
            Ok(rv(Matrix::row_vector(out)))
        },
        "polymult" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let a = poly_coefs(c, 0)?;
            let b = poly_coefs(c, 1)?;
            if a.is_empty() || b.is_empty() {
                return Ok(rv(Matrix::empty(1, 0)?));
            }
            let n = a
                .len()
                .checked_add(b.len())
                .and_then(|s| s.checked_sub(1))
                .ok_or_else(|| MataError::runtime(3900, "polymult(): out of memory"))?;
            let mut out = crate::value::alloc_filled(1, n, Some(0.0))?;
            for (i, x) in a.iter().enumerate() {
                for (j, y) in b.iter().enumerate() {
                    out[i + j] = match (out[i + j], x, y) {
                        (Some(s), Some(x), Some(y)) => Some(s + x * y),
                        _ => None,
                    };
                }
            }
            let mut reals = crate::value::alloc_elements(1, n)?;
            for v in out {
                reals.push(v.map_or(MataReal::MISSING, MataReal::new));
            }
            Ok(rv(Matrix::row_vector(reals)))
        },
        "polyderiv" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let mut p = poly_coefs(c, 0)?;
            let order = c.real_scalar(1)?.value().unwrap_or(0.0).trunc();
            if order < 0.0 {
                let k = crate::value::f64_to_count_usize(-order, "polyderiv()")?;
                return polyinteg_impl(p, k);
            }
            let max_steps = p.len().max(1);
            let k = if order >= max_steps as f64 {
                max_steps
            } else {
                order as usize
            };
            for _ in 0..k {
                if p.len() <= 1 {
                    p = vec![Some(0.0)];
                    break;
                }
                let mut next = crate::value::alloc_elements(1, p.len() - 1)?;
                for (deg, x) in p.iter().enumerate().skip(1) {
                    next.push(x.map(|x| x * deg as f64));
                }
                p = next;
            }
            poly_value(&p)
        },
        "polyinteg" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let p = poly_coefs(c, 0)?;
            let order = c.real_scalar(1)?.value().unwrap_or(0.0).trunc();
            let k = if order <= 0.0 {
                0
            } else {
                crate::value::f64_to_count_usize(order, "polyinteg()")?
            };
            polyinteg_impl(p, k)
        },
        "polyroots" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let p = poly_coefs(c, 0)?;
            polyroots(&p)
        },

        // ----- triangular solves -----
        "solvelower" | "solveupper" [M::mutate_from(3, B::MutateSlot(1 << 2), E::PURE)] => |c| {
            c.arity(2, 5)?;
            let lower = c.name == "solvelower";
            let a = c.real(0)?.into_owned();
            let b = c.real(1)?.into_owned();
            let tol = c.opt_f64(3)?;
            let d = c.opt_f64(4)?;
            let (x, rank) = triangular_solve(&a, &b, lower, tol, d, &c.what())?;
            if c.has(2) {
                c.set(2, rank)?;
            }
            Ok(rv(x))
        },
        "_solvelower" | "_solveupper" [M::mutate_slot(1 << 1, E::PURE)] => |c| {
            c.arity(2, 4)?;
            let lower = c.name == "_solvelower";
            let a = c.real(0)?.into_owned();
            let b = c.real(1)?.into_owned();
            let tol = c.opt_f64(2)?;
            let d = c.opt_f64(3)?;
            let (x, rank) = triangular_solve(&a, &b, lower, tol, d, &c.what())?;
            c.set(1, rv(x))?;
            Ok(rank)
        },

        // ----- symmetric matrix powers -----
        "matpowersym" [M::PURE_READONLY] => |c| b_matpowersym(c, false),
        "_matpowersym" [M::mutate_slot(1 << 0, E::PURE)] => |c| b_matpowersym(c, true),

        // ----- panels -----
        "panelsum" [M::PURE_READONLY] => |c| {
            c.arity(2, 3)?;
            let (res, used_simd) = {
                let x = c.real(0)?;
                let (w, info) = if c.has(2) {
                    (Some(c.real(1)?), c.real(2)?)
                } else {
                    (None, c.real(1)?)
                };
                panelsum(x.as_ref(), w.as_deref(), info.as_ref())?
            };
            if used_simd {
                c.vm.record_simd_op();
            }
            Ok(res)
        },

        // ----- logical reductions -----
        "any" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let x = c.real(0)?;
            Ok(bool_value(
                x.as_slice().iter().any(|v| *v != MataReal::ZERO),
            ))
        },
        "all" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let x = c.real(0)?;
            Ok(bool_value(
                !x.is_empty() && x.as_slice().iter().all(|v| *v != MataReal::ZERO),
            ))
        },
        "anyof" | "allof" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let all = c.name == "allof";
            let x = c.value(0)?.into_owned();
            let s = c.value(1)?.into_owned();
            let [n, k] = [&x, &s].map(|v| v.shape().0 * v.shape().1);
            if n == 0 || k == 0 {
                return Ok(bool_value(n == k));
            }
            if k != 1 {
                return Err(scalar_required(&c.what()));
            }
            fn scan<T: PartialEq>(x: &Matrix<T>, s: &Matrix<T>, all: bool) -> bool {
                let (mut x, s) = (x.as_slice().iter(), &s.as_slice()[0]);
                if all { x.all(|x| x == s) } else { x.any(|x| x == s) }
            }
            // Values of different types are not equal
            Ok(bool_value(match (&x, &s) {
                (MataValue::RealMatrix(m), MataValue::RealMatrix(t)) => scan(m, t, all),
                (MataValue::StringMatrix(m), MataValue::StringMatrix(t)) => scan(m, t, all),
                (MataValue::ComplexMatrix(m), MataValue::ComplexMatrix(t)) => scan(m, t, all),
                (MataValue::ComplexMatrix(m), MataValue::RealMatrix(t)) => {
                    let t = MataComplex::from_real(t.as_slice()[0]);
                    scan(m, &Matrix::scalar(t), all)
                }
                (MataValue::RealMatrix(m), MataValue::ComplexMatrix(t)) => {
                    let t = t.as_slice()[0];
                    t == MataComplex::from_real(t.re) && scan(m, &Matrix::scalar(t.re), all)
                }
                (MataValue::Pointer(m), MataValue::Pointer(t)) => scan(m, t, all),
                // In Stata a class instance or an array equals itself only. Copies share it here.
                (MataValue::Struct(_), MataValue::Struct(_))
                | (MataValue::AssocArray(_), MataValue::AssocArray(_)) => {
                    return Err(MataError::type_mismatch(c.what()));
                }
                _ => false,
            }))
        },

        "binormal" [M::PURE_READONLY] => |c| b_binormal(c),
        "_negate" [M::mutate_slot(1 << 0, E::PURE)] => |c| {
            c.arity(1, 1)?;
            let negated = c.real(0)?.try_map(|x| x.value().map_or(*x, |v| MataReal::new(-v)))?;
            c.set_in_place(0, rv(negated))?;
            Ok(MataValue::Void)
        },

        // ----- random numbers -----
        "unorder" [M::readonly(E::DRAWS_RNG)] => |c| {
            c.arity(1, 1)?;
            let n = c.count(0)?;
            let perm = unorder(c, n)?;
            Ok(rv(Matrix::col_vector(
                perm.into_iter()
                    .map(|i| MataReal::new((i + 1) as f64))
                    .collect(),
            )))
        },
        "jumble" [M::readonly(E::DRAWS_RNG)] => |c| b_jumble(c, false),
        "_jumble" [M::mutate_slot(1 << 0, E::DRAWS_RNG)] => |c| b_jumble(c, true),
        "runiformint" [M::readonly(E::DRAWS_RNG)] => |c| {
            c.arity(4, 4)?;
            let r = c.count(0)?;
            let k = c.count(1)?;
            let a = c.real(2)?.into_owned();
            let b = c.real(3)?.into_owned();
            let draw =
                |c: &mut Call<'_>, lo: Option<f64>, hi: Option<f64>| -> MataResult<MataReal> {
                    let (Some(lo), Some(hi)) = (lo, hi) else {
                        return Ok(MataReal::MISSING);
                    };
                    let (lo, hi) = (lo.trunc(), hi.trunc());
                    if hi < lo {
                        return Ok(MataReal::MISSING);
                    }
                    let n = hi - lo + 1.0;
                    let bits = n.log2().ceil();
                    let scale = 2f64.powf(bits);
                    loop {
                        let u = uniform(c)?;
                        let v = (u * scale).floor();
                        if v < n {
                            return Ok(MataReal::new(lo + v));
                        }
                    }
                };
            blockwise(c, r, k, &a, &b, draw)
        },
        "rdiscrete" [M::readonly(E::DRAWS_RNG)] => |c| {
            c.arity(3, 3)?;
            let r = c.count(0)?;
            let k = c.count(1)?;
            let p = c.real(2)?.into_owned();
            let probs: Vec<f64> = p
                .as_slice()
                .iter()
                .map(|x| x.value().unwrap_or(f64::NAN))
                .collect();
            let total: f64 = probs.iter().sum();
            if probs.is_empty()
                || probs.iter().any(|x| x.is_nan() || *x < 0.0)
                || (total - 1.0).abs() > 1e-8
            {
                return Err(range_error("rdiscrete()"));
            }
            let (prob, alias) = alias_table(&probs);
            let n = probs.len() as f64;
            let mut data = crate::value::alloc_elements(r, k)?;
            for _ in 0..r * k {
                let u1 = uniform(c)?;
                let u2 = uniform(c)?;
                let col = ((u1 * n).floor() as usize).min(probs.len() - 1);
                let pick = if u2 < prob[col] { col } else { alias[col] };
                data.push(MataReal::new((pick + 1) as f64));
            }
            Ok(rv(Matrix::from_vec(r, k, data)?))
        },
        "rbeta" | "rbinomial" | "rcauchy" | "rchi2" | "rexponential" | "rgamma" | "rgeometric"
        | "rhypergeometric" | "rigaussian" | "rlaplace" | "rlogistic" | "rnbinomial" | "rpareto"
        | "rpoisson" | "rt" | "rweibull" | "rweibullph" [M::readonly(E::DRAWS_RNG)] => b_random,
        // `uniformseed()` is the older name.
        "rseed" | "uniformseed" [M::readonly(E::DRAWS_RNG.union(E::STATEFUL_RUNTIME))] => |c| {
            c.builtin_arity(0, 1)?;
            if !c.has(0) {
                return Ok(sv(c.host_mut().rng_state()?));
            }
            let is_str = matches!(&*c.value(0)?, MataValue::StringMatrix(_));
            if is_str {
                let s = c.str_scalar(0)?;
                c.host_mut().rng_set_state(&s)?;
            } else if matches!(&*c.value(0)?, MataValue::RealMatrix(_)) {
                // Rounded, without its sign, and at most 2^31 - 1, which missing gives too.
                let largest = f64::from(i32::MAX);
                let seed = c.real_scalar(0)?.value();
                let seed = seed.map_or(largest, |s| (s + 0.5).floor().abs().min(largest));
                c.host_mut().rng_set_seed(seed as u64)?;
            } else {
                return Err(MataError::TypeMismatch {
                    rc: 3255,
                    message: format!("{}: real or string required", c.what()),
                });
            }
            Ok(MataValue::Void)
        },

        // ----- extreme-value indices -----
        "minindex" | "maxindex" [M::mutate_slot((1 << 2) | (1 << 3), E::PURE)] => |c| {
            c.arity(4, 4)?;
            let v = c.real(0)?.into_owned();
            if v.rows() > 1 && v.cols() > 1 {
                return Err(MataError::runtime(
                    3200,
                    format!("{}: vector required", c.what()),
                ));
            }
            let k = c.real_scalar(1)?;
            let mut want_max = c.name == "maxindex";
            let k = match k.value() {
                Some(k) if k < 0.0 => {
                    want_max = !want_max;
                    (-k).trunc() as usize
                }
                Some(k) => k.trunc() as usize,
                None => usize::MAX,
            };
            let (i, w) = extreme_indices(&v, k, want_max)?;
            c.set(2, rv(i))?;
            c.set(3, rv(w))?;
            Ok(MataValue::Void)
        },

        // ----- associative-array iteration -----
        "asarray_first" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            let a = assoc_ref(c.raw(0)?)?;
            Ok(assoc_loc(if a.is_empty() { None } else { Some(0) }))
        },
        "asarray_next" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let pos = assoc_loc_pos(&*c.value(1)?)?;
            let a = assoc_ref(c.raw(0)?)?;
            Ok(assoc_loc((pos + 1 < a.len()).then_some(pos + 1)))
        },
        "asarray_key" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let pos = assoc_loc_pos(&*c.value(1)?)?;
            let a = assoc_ref(c.raw(0)?)?;
            let key = a
                .keys()
                .get(pos)
                .cloned()
                .ok_or_else(|| MataError::runtime(3300, "asarray_key(): invalid loc"))?;
            assoc_key_value(a, &key)
        },
        "asarray_contents" [M::PURE_READONLY] => |c| {
            c.arity(2, 2)?;
            let pos = assoc_loc_pos(&*c.value(1)?)?;
            let a = assoc_ref(c.raw(0)?)?;
            let key = a
                .keys()
                .get(pos)
                .cloned()
                .ok_or_else(|| MataError::runtime(3300, "asarray_contents(): invalid loc"))?;
            Ok(a.get_or_not_found(&key)?.clone())
        },

        // ----- introspection -----
        "sizeof" [M::PURE_READONLY] => |c| {
            c.arity(1, 1)?;
            Ok(rcount(value_size(c.raw(0)?)))
        },
        "isfleeting" [M::explicit(A::Fixed(B::InspectsLvalue), E::PURE)] => |c| {
            c.arity(1, 1)?;
            Ok(bool_value(matches!(
                c.arg(0)?,
                Arg::Temp(_) | Arg::ReadOnlyRef { fleeting: true, .. }
            )))
        },
        "_collate" [M::mutate_slot(1 << 0, E::PURE)] => super::b_collate_in_place,
    );
}

// ---------------------------------------------------------------------------------------------
// Eigensystems
// ---------------------------------------------------------------------------------------------

/// A sorted eigendecomposition: eigenvalues, eigenvectors (`X`: columns for right vectors,
/// rows for left vectors), and optional reciprocal condition numbers. `None` fields mean the
/// input had missing values or QR failed (every output is then missing).
struct EigenResult {
    n: usize,
    /// QR did not converge. Stata then turns the missing eigenvalues of right vectors and all
    /// condition numbers the other way round, and the latter are complex.
    failed: bool,
    values: Option<Vec<MataComplex>>,
    vectors: Option<Vec<MataComplex>>,
    rcond: Option<Vec<f64>>,
}

impl EigenResult {
    fn values_value(&self, column: bool) -> MataResult<MataValue> {
        let vals = match &self.values {
            Some(v) => {
                let mut out = crate::value::alloc_elements(1, v.len())?;
                out.extend_from_slice(v);
                out
            }
            None => crate::value::alloc_filled(1, self.n, MataComplex::MISSING)?,
        };
        Ok(MataValue::ComplexMatrix(if column || self.failed {
            Matrix::col_vector(vals)
        } else {
            Matrix::row_vector(vals)
        }))
    }

    fn vectors_value(&self) -> MataResult<MataValue> {
        let n = self.n;
        let data = match &self.vectors {
            Some(v) => {
                let mut out = crate::value::alloc_elements(n, n)?;
                out.extend_from_slice(v);
                out
            }
            None => crate::value::alloc_filled(n, n, MataComplex::MISSING)?,
        };
        Ok(MataValue::ComplexMatrix(Matrix::from_vec(n, n, data)?))
    }

    fn rcond_value(&self, column: bool) -> MataResult<MataValue> {
        if self.failed {
            let (rows, cols) = if column { (1, self.n) } else { (self.n, 1) };
            let missing = Matrix::filled(rows, cols, MataComplex::MISSING)?;
            return Ok(MataValue::ComplexMatrix(missing));
        }
        let vals: Vec<MataReal> = match &self.rcond {
            Some(r) => {
                let mut out = crate::value::alloc_elements(1, r.len())?;
                for &x in r {
                    out.push(MataReal::new(x));
                }
                out
            }
            None => crate::value::alloc_filled(1, self.n, MataReal::MISSING)?,
        };
        Ok(rv(if column {
            Matrix::col_vector(vals)
        } else {
            Matrix::row_vector(vals)
        }))
    }
}

fn require_square(a: &RealMatrix, what: &str) -> MataResult<usize> {
    if a.rows() != a.cols() {
        return Err(MataError::runtime(
            3205,
            format!(
                "{what}: square matrix required ({} x {})",
                a.rows(),
                a.cols()
            ),
        ));
    }
    Ok(a.rows())
}

/// The order Stata reports eigenvalues in: modulus descending, ties in reverse `dgeev` order.
fn eigen_order(wr: &[f64], wi: &[f64]) -> MataResult<Vec<usize>> {
    let n = wr.len();
    let mut idx = crate::value::alloc_elements(1, n)?;
    idx.extend(0..n);
    let mut modulus = crate::value::alloc_elements(1, n)?;
    for (r, i) in wr.iter().zip(wi) {
        modulus.push(r.hypot(*i));
    }
    // Zero-allocation unstable sort with explicit index tie-breaker preserves exact stable-sort
    // order (ascending original index on ties, reversed to descending original index below).
    idx.sort_unstable_by(|&a, &b| modulus[a].total_cmp(&modulus[b]).then_with(|| a.cmp(&b)));
    idx.reverse();
    Ok(idx)
}

/// Compact O(n) descriptor of how column `k` of a column-major `dgeev` vector matrix packs
/// complex conjugate pairs, avoiding O(n²) temporary `Vec<Vec<MataComplex>>` materialization.
#[derive(Clone, Copy)]
enum EigColKind {
    Real(usize),
    PairPos(usize),
    PairNeg(usize),
}

fn eigen_col_kinds(wi: &[f64], n: usize) -> MataResult<Vec<EigColKind>> {
    let mut kinds = crate::value::alloc_elements(1, n)?;
    let mut j = 0;
    while j < n {
        if wi[j] == 0.0 || j + 1 == n {
            kinds.push(EigColKind::Real(j));
            j += 1;
        } else {
            kinds.push(EigColKind::PairPos(j));
            kinds.push(EigColKind::PairNeg(j));
            j += 2;
        }
    }
    Ok(kinds)
}

#[inline]
fn eigen_vec_entry(v: &[f64], n: usize, kind: EigColKind, i: usize) -> MataComplex {
    match kind {
        EigColKind::Real(j) => MataComplex::new(v[i + j * n], 0.0),
        EigColKind::PairPos(j) => MataComplex::new(v[i + j * n], v[i + (j + 1) * n]),
        EigColKind::PairNeg(j) => MataComplex::new(v[i + j * n], -v[i + (j + 1) * n]),
    }
}

fn eigen_decompose(
    a: &RealMatrix,
    left: bool,
    vectors: bool,
    balance: bool,
    rcond: bool,
    sorted: bool,
) -> MataResult<EigenResult> {
    let n = require_square(
        a,
        if left {
            "lefteigensystem()"
        } else {
            "eigensystem()"
        },
    )?;
    let mut res = EigenResult {
        n,
        failed: false,
        values: None,
        vectors: None,
        rcond: None,
    };
    if a.as_slice().iter().any(|x| x.is_missing()) {
        return Ok(res);
    }
    let mut colmajor = crate::value::alloc_filled(n, n, 0.0)?;
    for i in 0..n {
        for j in 0..n {
            colmajor[i + j * n] = a.as_slice()[i * n + j].value().unwrap_or(0.0);
        }
    }
    let want_vl = (vectors && left) || rcond;
    let want_vr = (vectors && !left) || rcond;
    let Ok(d) = eigen::dgeev(&colmajor, n, want_vl, want_vr, balance)? else {
        res.failed = true;
        return Ok(res);
    };
    let order = if sorted {
        eigen_order(&d.wr, &d.wi)?
    } else {
        (0..n).collect()
    };
    let mut values = crate::value::alloc_elements(1, n)?;
    for &k in &order {
        values.push(MataComplex::new(d.wr[k], d.wi[k]));
    }
    res.values = Some(values);
    let col_kinds = if rcond || vectors {
        Some(eigen_col_kinds(&d.wi, n)?)
    } else {
        None
    };
    if rcond && let (Some(l), Some(r), Some(kinds)) = (&d.vl, &d.vr, &col_kinds) {
        let mut rc = crate::value::alloc_elements(1, n)?;
        for &k in &order {
            let kind = kinds[k];
            // |u^H v| with unit-length u and v.
            let (mut re, mut im) = (0.0, 0.0);
            for i in 0..n {
                let u = eigen_vec_entry(l, n, kind, i);
                let v = eigen_vec_entry(r, n, kind, i);
                let (ur, ui) = (u.re.value().unwrap_or(0.0), u.im.value().unwrap_or(0.0));
                let (vr_, vi) = (v.re.value().unwrap_or(0.0), v.im.value().unwrap_or(0.0));
                re += ur * vr_ + ui * vi;
                im += ur * vi - ui * vr_;
            }
            rc.push(re.hypot(im));
        }
        res.rcond = Some(rc);
    }
    if vectors {
        let mut data = crate::value::alloc_filled(n, n, MataComplex::MISSING)?;
        let kinds = col_kinds.as_deref().unwrap_or(&[]);
        if left {
            if let Some(l) = d.vl.as_deref() {
                for (row, &k) in order.iter().enumerate() {
                    let kind = kinds[k];
                    for col in 0..n {
                        let z = eigen_vec_entry(l, n, kind, col);
                        data[row * n + col] = MataComplex::from_parts(z.re, neg(z.im));
                    }
                }
            }
        } else if let Some(r) = d.vr.as_deref() {
            for (col, &k) in order.iter().enumerate() {
                let kind = kinds[k];
                for row in 0..n {
                    data[row * n + col] = eigen_vec_entry(r, n, kind, row);
                }
            }
        }
        res.vectors = Some(data);
    }
    Ok(res)
}

fn neg(x: MataReal) -> MataReal {
    match x.value() {
        Some(v) => MataReal::new(-v),
        None => x,
    }
}

// ---------------------------------------------------------------------------------------------
// Polynomials
// ---------------------------------------------------------------------------------------------

/// Coefficients of a real row vector (`None` for missing).
fn poly_coefs(c: &Call<'_>, i: usize) -> MataResult<Vec<Option<f64>>> {
    let m = c.real(i)?;
    if m.rows() > 1 && m.cols() > 1 {
        return Err(MataError::runtime(
            3200,
            format!("{}: vector required", c.what()),
        ));
    }
    let mut out = crate::value::alloc_elements(1, m.len())?;
    for x in m.as_slice() {
        out.push(x.value());
    }
    Ok(out)
}

fn poly_value(p: &[Option<f64>]) -> MataResult<MataValue> {
    let mut out = crate::value::alloc_elements(1, p.len())?;
    for v in p {
        out.push(v.map_or(MataReal::MISSING, MataReal::new));
    }
    Ok(rv(Matrix::row_vector(out)))
}

fn polyinteg_impl(p: Vec<Option<f64>>, order: usize) -> MataResult<MataValue> {
    if order == 0 {
        return poly_value(&p);
    }
    let total = p
        .len()
        .checked_add(order)
        .ok_or_else(|| MataError::runtime(3900, "polyinteg(): out of memory"))?;
    let mut out = crate::value::alloc_filled(1, total, MataReal::ZERO)?;
    for (idx, coef) in p.into_iter().enumerate() {
        let mut cur = coef;
        for step in 0..order {
            let Some(v) = cur else {
                break;
            };
            if v == 0.0 {
                // `(+/-0.0) / positive == +/-0.0` for all remaining steps (bit-identical).
                break;
            }
            cur = Some(v / (idx + step + 1) as f64);
        }
        out[order + idx] = cur.map_or(MataReal::MISSING, MataReal::new);
    }
    Ok(rv(Matrix::row_vector(out)))
}

fn polyroots(p: &[Option<f64>]) -> MataResult<MataValue> {
    if p.iter().any(Option::is_none) {
        let n = p.len().saturating_sub(1);
        return Ok(MataValue::ComplexMatrix(Matrix::filled(
            1,
            n,
            MataComplex::MISSING,
        )?));
    }
    let mut c: Vec<f64> = crate::value::alloc_elements(1, p.len())?;
    for x in p {
        c.push(x.unwrap_or(0.0));
    }
    while c.last() == Some(&0.0) {
        c.pop();
    }
    if c.len() <= 1 {
        return Ok(MataValue::ComplexMatrix(Matrix::empty(1, 0)?));
    }
    // Companion matrix (column-major): the coefficients over the leading one across the first row,
    // ones on the subdiagonal. Stata multiplies by the reciprocal, which rounds differently and
    // makes every root missing if it is out of range.
    let n = c.len() - 1;
    let missing = || Matrix::filled(1, n, MataComplex::MISSING).map(MataValue::ComplexMatrix);
    let Some(reciprocal) = MataReal::new(1.0 / c[n]).value() else {
        return missing();
    };
    let mut a = crate::value::alloc_filled(n, n, 0.0)?;
    for i in 1..n {
        a[i + (i - 1) * n] = 1.0;
    }
    for j in 0..n {
        a[j * n] = -c[n - 1 - j] * reciprocal;
    }
    let Ok(d) = eigen::dgeev(&a, n, false, false, true)? else {
        return missing();
    };
    let order = eigen_order(&d.wr, &d.wi)?;
    let mut roots = crate::value::alloc_elements(1, order.len())?;
    for &k in &order {
        roots.push(MataComplex::new(d.wr[k], d.wi[k]));
    }
    Ok(MataValue::ComplexMatrix(Matrix::from_vec(
        1,
        order.len(),
        roots,
    )?))
}

// ---------------------------------------------------------------------------------------------
// Triangular solves and symmetric powers
// ---------------------------------------------------------------------------------------------

fn triangular_solve(
    a: &RealMatrix,
    b: &RealMatrix,
    lower: bool,
    tol: Option<f64>,
    d: Option<f64>,
    what: &str,
) -> MataResult<(RealMatrix, MataValue)> {
    let n = require_square(a, what)?;
    if b.rows() != n {
        return Err(conformability(format!("{what}: conformability error")));
    }
    let k = b.cols();
    let diag: Vec<Option<f64>> = (0..n)
        .map(|i| match d {
            Some(d) => Some(d),
            None => a.as_slice()[i * n + i].value(),
        })
        .collect();
    if n == 0 {
        return Ok((Matrix::empty(0, k)?, rs(0.0)));
    }
    let mean_abs = diag
        .iter()
        .map(|x| x.map_or(f64::NAN, f64::abs))
        .sum::<f64>()
        / n as f64;
    let eta = match tol {
        Some(t) if t < 0.0 => -t,
        Some(t) if t > 0.0 => t * 1e-13 * mean_abs,
        _ => 1e-13 * mean_abs,
    };
    let zero = |i: usize| diag[i].is_some_and(|v| v.abs() <= eta);
    let rank = (0..n).filter(|&i| !zero(i)).count();
    let get = |i: usize, j: usize| a.as_slice()[i * n + j].value();
    let mut x = crate::value::alloc_filled(n, k, MataReal::MISSING)?;
    let mut sol: Vec<Option<f64>> = crate::value::alloc_filled(1, n, None)?;
    for col in 0..k {
        sol.fill(None);
        let rows: Vec<usize> = if lower {
            (0..n).collect()
        } else {
            (0..n).rev().collect()
        };
        for &i in &rows {
            if zero(i) {
                sol[i] = Some(0.0);
                continue;
            }
            let mut acc = b.as_slice()[i * k + col].value();
            if lower {
                for (j, &sj) in sol.iter().enumerate().take(i) {
                    acc = match (acc, get(i, j), sj) {
                        (Some(s), Some(aij), Some(xj)) => Some(s - aij * xj),
                        _ => None,
                    };
                }
            } else {
                for (j, &sj) in sol.iter().enumerate().take(n).skip(i + 1) {
                    acc = match (acc, get(i, j), sj) {
                        (Some(s), Some(aij), Some(xj)) => Some(s - aij * xj),
                        _ => None,
                    };
                }
            }
            sol[i] = match (acc, diag[i]) {
                (Some(s), Some(dv)) => Some(s / dv),
                _ => None,
            };
        }
        for i in 0..n {
            x[i * k + col] = sol[i].map_or(MataReal::MISSING, MataReal::new);
        }
    }
    let rank = if mean_abs.is_nan() {
        rs(f64::NAN)
    } else {
        rcount(rank)
    };
    Ok((Matrix::from_vec(n, k, x)?, rank))
}

fn matpowersym(a: &RealMatrix, p: MataReal) -> MataResult<RealMatrix> {
    let n = require_square(a, "matpowersym()")?;
    let Some(p) = p.value() else {
        return linalg::missing_matrix(n, n);
    };
    let Some((x, l)) = linalg::symeigen(a)? else {
        return linalg::missing_matrix(n, n);
    };
    let mut lp = crate::value::alloc_elements(1, n)?;
    for v in l.as_slice() {
        let v = v.value().unwrap_or(f64::NAN);
        let r = v.powf(p);
        if !r.is_finite() {
            return linalg::missing_matrix(n, n);
        }
        lp.push(r);
    }
    let xs = x.as_slice();
    let mut out = crate::value::alloc_filled(n, n, MataReal::ZERO)?;
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for (k, lk) in lp.iter().enumerate() {
                s += xs[i * n + k].value().unwrap_or(0.0)
                    * lk
                    * xs[j * n + k].value().unwrap_or(0.0);
            }
            out[i * n + j] = MataReal::new(s);
        }
    }
    Matrix::from_vec(n, n, out)
}

// ---------------------------------------------------------------------------------------------
// Noncentral F
// ---------------------------------------------------------------------------------------------

pub(super) fn map4(
    c: &mut Call<'_>,
    f: impl Fn(f64, f64, f64, f64) -> f64,
) -> MataResult<MataValue> {
    c.arity(4, 4)?;
    let a = c.real(0)?;
    let b = c.real(1)?;
    let l = c.real(2)?;
    let x = c.real(3)?;
    let shape = fn_broadcast_shape(&[a.shape(), b.shape(), l.shape(), x.shape()])?;
    let mut out = crate::value::alloc_elements(shape.0, shape.1)?;
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            out.push(
                match (
                    bcast(&a, i, j).value(),
                    bcast(&b, i, j).value(),
                    bcast(&l, i, j).value(),
                    bcast(&x, i, j).value(),
                ) {
                    (Some(p), Some(q), Some(r), Some(s)) => MataReal::new(f(p, q, r, s)),
                    _ => MataReal::MISSING,
                },
            );
        }
    }
    Ok(rv(Matrix::from_vec(shape.0, shape.1, out)?))
}

// ---------------------------------------------------------------------------------------------
// Panels
// ---------------------------------------------------------------------------------------------

fn panelsum(
    x: &RealMatrix,
    w: Option<&RealMatrix>,
    info: &RealMatrix,
) -> MataResult<(MataValue, bool)> {
    if info.cols() != 2 {
        return Err(MataError::runtime(
            3200,
            "panelsum(): panel info matrix required",
        ));
    }
    if let Some(w) = w
        && (w.cols() != 1 || (w.rows() != x.rows() && w.rows() != 1))
    {
        return Err(conformability("panelsum(): conformability error"));
    }
    let k = x.cols();
    let p = info.rows();
    let mut panels: Vec<(usize, usize)> = crate::value::alloc_elements(1, p)?;
    let info_s = info.as_slice();
    for r in 0..p {
        let (Some(a), Some(b)) = (info_s[r * 2].value(), info_s[r * 2 + 1].value()) else {
            return Err(range_error("panelsum()"));
        };
        let (a, b) = (a as usize, b as usize);
        if a == 0 || b > x.rows() || a > b + 1 {
            return Err(MataError::runtime(3301, "panelsum(): subscript invalid"));
        }
        panels.push((a - 1, b));
    }
    if p == 0 || k == 0 {
        return Ok((rv(Matrix::empty(p, k)?), false));
    }
    if let Some(wm) = w
        && wm.rows() == 1
        && wm.as_slice()[0].is_missing()
    {
        return Ok((rv(Matrix::filled(p, k, MataReal::ZERO)?), false));
    }
    if !x.has_missing() && !w.is_some_and(RealMatrix::has_missing) {
        let (mat, used_simd) = crate::simd_kernels::panelsum_finite_simd(x, w, &panels)?;
        return Ok((rv(mat), used_simd));
    }

    // Missing-present fallback: cache-friendly row-outer accumulation with reused `acc[0..k]`.
    let xs = x.as_slice();
    let ws = w.map(RealMatrix::as_slice);
    let w_scalar = w
        .filter(|wm| wm.rows() == 1)
        .and_then(|wm| wm.as_slice()[0].value());
    let mut acc = crate::value::alloc_filled(1, k, 0.0f64)?;
    let mut out = crate::value::alloc_elements(p, k)?;
    let mut has_missing = false;
    for &(start, end) in &panels {
        acc.fill(0.0);
        match (w_scalar, ws) {
            (None, None) => {
                for row in start..end {
                    let x_row = &xs[row * k..(row + 1) * k];
                    for (a, x_cell) in acc.iter_mut().zip(x_row) {
                        if let Some(v) = x_cell.value() {
                            *a += v;
                        }
                    }
                }
            }
            (Some(wt), _) => {
                for row in start..end {
                    let x_row = &xs[row * k..(row + 1) * k];
                    for (a, x_cell) in acc.iter_mut().zip(x_row) {
                        if let Some(v) = x_cell.value() {
                            *a += v * wt;
                        }
                    }
                }
            }
            (None, Some(w_slice)) => {
                for row in start..end {
                    let Some(wt) = w_slice[row].value() else {
                        continue;
                    };
                    let x_row = &xs[row * k..(row + 1) * k];
                    for (a, x_cell) in acc.iter_mut().zip(x_row) {
                        if let Some(v) = x_cell.value() {
                            *a += v * wt;
                        }
                    }
                }
            }
        }
        out.extend(acc.iter().map(|&s| {
            let cell = MataReal::new(s);
            has_missing |= cell.is_missing();
            cell
        }));
    }
    Ok((
        rv(RealMatrix::from_certified_vec(p, k, out, has_missing)?),
        false,
    ))
}

// ---------------------------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------------------------

fn uniform(c: &mut Call<'_>) -> MataResult<f64> {
    let u = c.host_mut().rng_uniform();
    if u.is_nan() {
        return Err(unsupported_rng_draw());
    }
    Ok(u)
}

impl random::Source for Call<'_> {
    type Error = MataError;

    fn uniform(&mut self) -> MataResult<f64> {
        uniform(self)
    }

    fn normal(&mut self) -> MataResult<f64> {
        let z = self.host_mut().rng_normal();
        if z.is_nan() {
            return Err(unsupported_rng_draw());
        }
        Ok(z)
    }
}

/// `rgamma(r, c, a, b)` and the like: an `r x c` block for each element of the parameters, in the
/// order of [`blockwise`].
fn b_random(c: &mut Call<'_>) -> MataResult<MataValue> {
    let (least, most) = random::parameters(c.name).unwrap_or_default();
    c.builtin_arity(least + 2, most + 2)?;
    let (r, k) = (c.count(0)?, c.count(1)?);
    let parameters = (2..c.n()).map(|i| Ok(c.real(i)?.into_owned()));
    let parameters = parameters.collect::<MataResult<Vec<_>>>()?;
    // Stata takes an axis of 0 for one of 1 (not for the three parameters of Weibull draws) and reads
    // what is not there: missing for six functions, any number for the others. `rchi2()` is
    // `rgamma()` with a second parameter.
    let strict = parameters.len() == 3 && c.name != "rhypergeometric";
    let axis = |of: fn(&RealMatrix) -> usize| {
        let least = usize::from(parameters.is_empty() || c.name == "rchi2");
        let most = parameters.iter().map(of).fold(least, usize::max);
        let fits = |n| n == most || n == 1 || (n == 0 && most == 1 && !strict);
        let shape = parameters.iter().map(of).all(fits).then_some(most);
        shape.ok_or_else(|| conformability("nonconformable arguments"))
    };
    let shape = (axis(RealMatrix::rows)?, axis(RealMatrix::cols)?);
    let nothing = shape.0 * shape.1 > 0 && parameters.iter().any(RealMatrix::is_empty);
    let missing = "rbeta rbinomial rchi2 rgamma rhypergeometric rnbinomial";
    if nothing && !missing.split(' ').any(|name| name == c.name) {
        let what = format!("{} of a parameter without elements", c.what());
        return Err(MataError::NotImplemented(what));
    }
    let too_large = || MataError::runtime(3900, "random draw: out of memory");
    let rows = r.checked_mul(shape.0).ok_or_else(too_large)?;
    let cols = k.checked_mul(shape.1).ok_or_else(too_large)?;
    let mut out = crate::value::alloc_filled(rows, cols, MataReal::MISSING)?;
    let mut block = crate::value::alloc_filled(r, k, f64::NAN)?;
    // The two functions for which the end of a row matters, see `random::fill()`.
    let by_row = matches!(c.name, "rbeta" | "rnbinomial");
    let width = if by_row { k } else { r * k }.max(1);
    for (s, t) in (0..shape.0).flat_map(|s| (0..shape.1).map(move |t| (s, t))) {
        let value = |p: &RealMatrix| match p.len() {
            0 => f64::NAN,
            _ => bcast(p, s, t).value().unwrap_or(f64::NAN),
        };
        let values: Vec<f64> = parameters.iter().map(value).collect();
        for row in block.chunks_mut(width) {
            random::fill(c.name, &values, row, c)?;
        }
        for (at, &x) in block.iter().enumerate() {
            let (i, j) = (at / k, at % k);
            out[(i * shape.0 + s) * cols + (j * shape.1 + t)] = MataReal::new(x);
        }
    }
    Ok(rv(Matrix::from_vec(rows, cols, out)?))
}

/// `order(runiform(n, 1), 1)` as 0-based row numbers.
fn unorder(c: &mut Call<'_>, n: usize) -> MataResult<Vec<usize>> {
    let mut u = crate::value::alloc_elements(1, n)?;
    for _ in 0..n {
        u.push(uniform(c)?);
    }
    let mut perm = crate::value::alloc_elements(1, n)?;
    perm.extend(0..n);
    perm.sort_unstable_by(|&a, &b| u[a].total_cmp(&u[b]).then(a.cmp(&b)));
    c.host_mut().sort_numbers(n, false)?;
    Ok(perm)
}

/// An `r x c` block of draws per element of the (conformable) parameter matrices `a` and
/// `b`, generated element by element (row-major) and interleaved into an `r*ra x c*ca`
/// result: draw `(i, j)` of parameter element `(s, t)` lands at `(i*ra + s, j*ca + t)`.
fn blockwise(
    c: &mut Call<'_>,
    r: usize,
    k: usize,
    a: &RealMatrix,
    b: &RealMatrix,
    mut draw: impl FnMut(&mut Call<'_>, Option<f64>, Option<f64>) -> MataResult<MataReal>,
) -> MataResult<MataValue> {
    let (ra, ca) = colon_shape(a.shape(), b.shape())?;
    let rows = r
        .checked_mul(ra)
        .ok_or_else(|| MataError::runtime(3900, "random draw: out of memory"))?;
    let cols = k
        .checked_mul(ca)
        .ok_or_else(|| MataError::runtime(3900, "random draw: out of memory"))?;
    let mut out = crate::value::alloc_filled(rows, cols, MataReal::MISSING)?;
    for s in 0..ra {
        for t in 0..ca {
            let av = bcast(a, s, t).value();
            let bv = bcast(b, s, t).value();
            for i in 0..r {
                for j in 0..k {
                    out[(i * ra + s) * cols + (j * ca + t)] = draw(c, av, bv)?;
                }
            }
        }
    }
    Ok(rv(Matrix::from_vec(rows, cols, out)?))
}

/// Walker alias table: acceptance probabilities and aliases (Vose's construction).
fn alias_table(p: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let n = p.len();
    let mut q: Vec<f64> = p.iter().map(|x| x * n as f64).collect();
    let mut prob = vec![1.0; n];
    let mut alias: Vec<usize> = (0..n).collect();
    let mut small: Vec<usize> = (0..n).rev().filter(|&i| q[i] < 1.0).collect();
    let mut large: Vec<usize> = (0..n).rev().filter(|&i| q[i] >= 1.0).collect();
    while let (Some(s), Some(l)) = (small.pop(), large.pop()) {
        prob[s] = q[s];
        alias[s] = l;
        q[l] = (q[l] + q[s]) - 1.0;
        if q[l] < 1.0 {
            small.push(l);
        } else {
            large.push(l);
        }
    }
    (prob, alias)
}

// ---------------------------------------------------------------------------------------------
// Extreme-value indices
// ---------------------------------------------------------------------------------------------

/// Up to this many wanted values are found without sorting, if there are many more to choose from.
const FEW_EXTREMES: usize = 256;

fn extreme_indices(
    v: &RealMatrix,
    k: usize,
    want_max: bool,
) -> MataResult<(RealMatrix, RealMatrix)> {
    let vals = v.as_slice();
    // Where every value is better than the one before it, a sort only turns them around.
    let turned = |a: &MataReal, b: &MataReal| if want_max { a <= b } else { a >= b };
    if k <= FEW_EXTREMES && 4 * k <= vals.len() && !vals.is_sorted_by(turned) {
        return few_extreme_indices(v, k, want_max);
    }
    let non_missing = vals.iter().filter(|x| !x.is_missing()).count();
    let mut idx = crate::value::alloc_elements::<usize>(non_missing, 1)?;
    for (i, x) in vals.iter().enumerate() {
        if !x.is_missing() {
            idx.push(i);
        }
    }
    idx.sort_unstable_by(|&a, &b| {
        let o = vals[a].stata_cmp(vals[b]);
        let o = if want_max { o.reverse() } else { o };
        o.then(a.cmp(&b))
    });
    // Pre-count exact output lengths so both result buffers allocate fallibly via `alloc_elements`
    // (automatically evicting retained scratch buffers on tight heaps and never aborting on OOM).
    let mut n_i = 0usize;
    let mut distinct = 0usize;
    let mut pos = 0;
    while pos < idx.len() && distinct < k {
        let value = vals[idx[pos]];
        while pos < idx.len() && vals[idx[pos]] == value {
            n_i += 1;
            pos += 1;
        }
        distinct += 1;
    }
    let mut out_i = crate::value::alloc_elements::<MataReal>(n_i, 1)?;
    let mut out_w = crate::value::alloc_elements::<MataReal>(distinct, 2)?;
    let mut pos = 0;
    let mut d = 0usize;
    while pos < idx.len() && d < distinct {
        let start = pos;
        let value = vals[idx[pos]];
        while pos < idx.len() && vals[idx[pos]] == value {
            out_i.push(MataReal::new((idx[pos] + 1) as f64));
            pos += 1;
        }
        out_w.push(MataReal::new((start + 1) as f64));
        out_w.push(MataReal::new((pos - start) as f64));
        d += 1;
    }
    Ok((
        Matrix::from_vec(n_i, 1, out_i)?,
        Matrix::from_vec(distinct, 2, out_w)?,
    ))
}

/// [`extreme_indices`] for a small `k`: find the `k` smallest or largest different values, then the
/// places of each, in order.
fn few_extreme_indices(
    v: &RealMatrix,
    k: usize,
    want_max: bool,
) -> MataResult<(RealMatrix, RealMatrix)> {
    if k == 0 {
        return Ok((Matrix::empty(0, 1)?, Matrix::empty(0, 2)?));
    }
    // The largest `x` have the smallest `-x`.
    let sign = if want_max { -1.0 } else { 1.0 };
    let keys = || v.as_slice().iter().map(|x| x.value().map(|x| sign * x));
    // Candidates are sorted in batches, as most data soon have few of them.
    let batch = 4 * k.max(16);
    let mut best = crate::value::alloc_elements::<f64>(1, batch.min(v.len()))?;
    let keep_best = |best: &mut Vec<f64>| {
        best.sort_by(f64::total_cmp);
        best.dedup();
        best.truncate(k);
    };
    // No value is infinite, so the first ones are all candidates. 0 and -0 are one value.
    let mut last = f64::INFINITY;
    for x in keys().flatten().map(|x| x + 0.0) {
        if x < last {
            best.push(x);
            if best.len() == batch {
                keep_best(&mut best);
                if best.len() == k {
                    last = best[k - 1];
                }
            }
        }
    }
    keep_best(&mut best);
    let Some(&last) = best.last() else {
        return Ok((Matrix::empty(0, 1)?, Matrix::empty(0, 2)?));
    };
    let place = |x: f64| (x <= last).then(|| best.partition_point(|b| *b < x));
    let mut next = crate::value::alloc_filled(1, best.len(), 0usize)?;
    for i in keys().flatten().filter_map(place) {
        next[i] += 1;
    }
    let mut out_w = crate::value::alloc_elements(best.len(), 2)?;
    let mut n = 0;
    for next in &mut next {
        let count = std::mem::replace(next, n);
        out_w.push(MataReal::new((n + 1) as f64));
        out_w.push(MataReal::new(count as f64));
        n += count;
    }
    let mut out_i = crate::value::alloc_filled(n, 1, MataReal::ZERO)?;
    for (row, x) in keys().enumerate() {
        if let Some(i) = x.and_then(place) {
            out_i[next[i]] = MataReal::new((row + 1) as f64);
            next[i] += 1;
        }
    }
    Ok((
        Matrix::from_vec(n, 1, out_i)?,
        Matrix::from_vec(best.len(), 2, out_w)?,
    ))
}

// ---------------------------------------------------------------------------------------------
// Associative-array iteration
// ---------------------------------------------------------------------------------------------

const ASSOC_LOC_PREFIX: &str = "asarray loc ";

/// A transmorphic `loc` for `asarray_first()`/`asarray_next()`: `NULL` past the end, else an
/// opaque pointer naming the position (never callable).
fn assoc_loc(pos: Option<usize>) -> MataValue {
    match pos {
        None => MataValue::null_pointer(),
        Some(p) => MataValue::Pointer(Matrix::scalar(MataPointer::function(format!(
            "{ASSOC_LOC_PREFIX}{p}"
        )))),
    }
}

fn assoc_loc_pos(v: &MataValue) -> MataResult<usize> {
    if let MataValue::Pointer(m) = v
        && m.is_scalar()
        && let MataPointer::Function(name) = &m.as_slice()[0]
        && let Some(p) = name.strip_prefix(ASSOC_LOC_PREFIX)
        && let Ok(p) = p.parse()
    {
        return Ok(p);
    }
    Err(MataError::runtime(3300, "asarray: invalid loc"))
}

fn assoc_key_value(a: &AssocArray, key: &AssocKey) -> MataResult<MataValue> {
    let dim = key.atoms().len();
    Ok(match a.key_type() {
        AssocKeyType::String => MataValue::StringMatrix(Matrix::from_vec(
            1,
            dim,
            key.atoms()
                .iter()
                .map(|x| match x {
                    AssocKeyAtom::String(s) => s.clone(),
                    _ => MataString::new(),
                })
                .collect(),
        )?),
        AssocKeyType::Real => rv(Matrix::from_vec(
            1,
            dim,
            key.atoms()
                .iter()
                .map(|x| match x {
                    AssocKeyAtom::Real(r) => *r,
                    _ => MataReal::MISSING,
                })
                .collect(),
        )?),
        AssocKeyType::Complex => MataValue::ComplexMatrix(Matrix::from_vec(
            1,
            dim,
            key.atoms()
                .iter()
                .map(|x| match x {
                    AssocKeyAtom::Complex(z) => *z,
                    _ => MataComplex::MISSING,
                })
                .collect(),
        )?),
        AssocKeyType::Pointer => MataValue::Pointer(Matrix::from_vec(
            1,
            dim,
            key.atoms()
                .iter()
                .map(|x| match x {
                    AssocKeyAtom::Pointer(p) => p.clone(),
                    _ => MataPointer::Null,
                })
                .collect(),
        )?),
    })
}

// ---------------------------------------------------------------------------------------------
// Introspection
// ---------------------------------------------------------------------------------------------

fn value_size(v: &MataValue) -> usize {
    match v {
        MataValue::RealMatrix(m) => m.len() * 8,
        MataValue::ComplexMatrix(m) => m.len() * 16,
        MataValue::StringMatrix(m) => m.as_slice().iter().map(|s| s.len() + 8).sum(),
        MataValue::Pointer(m) => m.len() * 8,
        MataValue::Struct(m) => m
            .as_slice()
            .iter()
            .map(|s| s.field_values().iter().map(value_size).sum::<usize>())
            .sum(),
        MataValue::AssocArray(a) => a.iter().map(|(_, x)| value_size(x)).sum(),
        MataValue::View(_) | MataValue::Void => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted_eigen(rows: &[&[f64]]) -> (Vec<MataComplex>, Vec<MataComplex>) {
        let n = rows.len();
        let data: Vec<MataReal> = rows
            .iter()
            .flat_map(|r| r.iter().map(|x| MataReal::new(*x)))
            .collect();
        let a = Matrix::from_vec(n, n, data).unwrap();
        let r = eigen_decompose(&a, false, true, true, false, true).unwrap();
        (r.values.unwrap(), r.vectors.unwrap())
    }

    fn close(a: MataReal, b: f64) -> bool {
        (a.value().unwrap() - b).abs() < 1e-13
    }

    #[test]
    fn few_extremes_are_those_of_a_full_sort() {
        let mut state = 5u64;
        let mut draw = |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % n
        };
        for n in [0usize, 1, 2, 3, 10, 50, 400] {
            for different in [1, 2, 7, 1_000] {
                let cells: Vec<MataReal> = (0..n)
                    .map(|_| match draw(8) {
                        0 => MataReal::MISSING,
                        1 => MataReal::new(-0.0),
                        _ => MataReal::new(draw(different) as f64 - 3.0),
                    })
                    .collect();
                let v = Matrix::col_vector(cells.clone());
                for (k, want_max) in [0, 1, 2, 5, 60, 256]
                    .map(|k| [(k, true), (k, false)])
                    .concat()
                {
                    let sign = if want_max { -1.0 } else { 1.0 };
                    let mut sorted: Vec<(f64, usize)> = cells
                        .iter()
                        .enumerate()
                        .filter_map(|(i, x)| Some((sign * x.value()?, i + 1)))
                        .collect();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let mut groups: Vec<Vec<usize>> = Vec::new();
                    let mut last = None;
                    for (x, i) in sorted {
                        if last != Some(x) {
                            groups.push(Vec::new());
                        }
                        last = Some(x);
                        groups.last_mut().unwrap().push(i);
                    }
                    groups.truncate(k);
                    let (i, w) = few_extreme_indices(&v, k, want_max).unwrap();
                    let numbers = |m: &RealMatrix| -> Vec<usize> {
                        m.as_slice()
                            .iter()
                            .map(|x| x.value().unwrap() as usize)
                            .collect()
                    };
                    let mut want_w = Vec::new();
                    let mut first = 1;
                    for g in &groups {
                        want_w.extend([first, g.len()]);
                        first += g.len();
                    }
                    assert_eq!(
                        numbers(&i),
                        groups.concat(),
                        "{n} {different} {k} {want_max}"
                    );
                    assert_eq!(numbers(&w), want_w, "{n} {different} {k} {want_max}");
                    assert_eq!((i.cols(), w.cols()), (1, 2));
                }
            }
        }
    }

    #[test]
    fn quadratic_polyroots_keep_statas_signed_zeros_and_order() {
        // Signed zeros, underflow, overflow, and the order of a conjugate pair.
        let got_pos = polyroots(&[Some(1.0), Some(0.0), Some(1.0)]).unwrap();
        let MataValue::ComplexMatrix(m_pos) = got_pos else {
            unreachable!();
        };
        assert_eq!(
            m_pos.as_slice()[0].re.to_stata_double().to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(m_pos.as_slice()[0].im.value(), Some(-1.0));
        assert_eq!(
            m_pos.as_slice()[1].re.to_stata_double().to_bits(),
            (-0.0f64).to_bits()
        );
        assert_eq!(m_pos.as_slice()[1].im.value(), Some(1.0));

        let got_neg = polyroots(&[Some(-1.0), Some(0.0), Some(-1.0)]).unwrap();
        let MataValue::ComplexMatrix(m_neg) = got_neg else {
            unreachable!();
        };
        assert_eq!(
            m_neg.as_slice()[0].re.to_stata_double().to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(m_neg.as_slice()[0].im.value(), Some(-1.0));
        assert_eq!(
            m_neg.as_slice()[1].re.to_stata_double().to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(m_neg.as_slice()[1].im.value(), Some(1.0));

        // Underflow scaling: `(1e-200, 3e-200, 1e-200)` -> real `(-2.618..., -0.382...)` and
        // `(1e-200, 1e-200, 1e-200)` -> complex `(-0.5 - 0.866...i, -0.5 + 0.866...i)`.
        let MataValue::ComplexMatrix(m_unf_real) =
            polyroots(&[Some(1e-200), Some(3e-200), Some(1e-200)]).unwrap()
        else {
            unreachable!();
        };
        assert!(
            (m_unf_real.as_slice()[0].re.value().unwrap() - (-2.618_033_988_749_895)).abs() < 1e-12
        );
        assert!(
            (m_unf_real.as_slice()[1].re.value().unwrap() - (-0.381_966_011_250_105_2)).abs()
                < 1e-12
        );
        assert_eq!(m_unf_real.as_slice()[0].im.value(), Some(0.0));
        assert_eq!(m_unf_real.as_slice()[1].im.value(), Some(0.0));

        let MataValue::ComplexMatrix(m_unf_cplx) =
            polyroots(&[Some(1e-200), Some(1e-200), Some(1e-200)]).unwrap()
        else {
            unreachable!();
        };
        assert!((m_unf_cplx.as_slice()[0].re.value().unwrap() - (-0.5)).abs() < 1e-12);
        assert!(
            (m_unf_cplx.as_slice()[0].im.value().unwrap() - (-0.866_025_403_784_438_6)).abs()
                < 1e-12
        );
        assert!(
            (m_unf_cplx.as_slice()[1].im.value().unwrap() - 0.866_025_403_784_438_6).abs() < 1e-12
        );

        // Overflow scaling & fallback checks (exact magnitudes & conjugate order).
        let MataValue::ComplexMatrix(m_ovf_cplx) =
            polyroots(&[Some(6e307), Some(-6e307), Some(6e307)]).unwrap()
        else {
            unreachable!();
        };
        assert!((m_ovf_cplx.as_slice()[0].re.value().unwrap() - 0.5).abs() < 1e-12);
        assert!(
            (m_ovf_cplx.as_slice()[0].im.value().unwrap() - (-0.866_025_403_784_438_6)).abs()
                < 1e-12
        );

        let MataValue::ComplexMatrix(m_ovf_miss) =
            polyroots(&[Some(1e300), Some(1e300), Some(1e-300)]).unwrap()
        else {
            unreachable!();
        };
        assert!(
            m_ovf_miss.as_slice()[0].re.is_missing() && m_ovf_miss.as_slice()[1].re.is_missing()
        );

        let MataValue::ComplexMatrix(m_neg_a) =
            polyroots(&[Some(-5.0), Some(-2.0), Some(-1.0)]).unwrap()
        else {
            unreachable!();
        };
        assert!((m_neg_a.as_slice()[0].re.value().unwrap() - (-1.0)).abs() < 1e-12);
        assert!((m_neg_a.as_slice()[0].im.value().unwrap() - (-2.0)).abs() < 1e-12);
        assert!((m_neg_a.as_slice()[1].im.value().unwrap() - 2.0).abs() < 1e-12);

        // Verify `(1, 0, -1)` orders `-1` before `+1` matching StataNow/SE 19.5.
        let MataValue::ComplexMatrix(m_sym) =
            polyroots(&[Some(1.0), Some(0.0), Some(-1.0)]).unwrap()
        else {
            unreachable!();
        };
        assert_eq!(m_sym.as_slice()[0].re.value(), Some(-1.0));
        assert_eq!(m_sym.as_slice()[1].re.value(), Some(1.0));
    }

    #[test]
    fn eigensystem_matches_stata_signs_and_order() {
        let (l, x) = sorted_eigen(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 10.0]]);
        let want_l = [16.70749331612474, -0.9057401795217577, 0.1982468633970094];
        for (z, w) in l.iter().zip(want_l) {
            assert!(close(z.re, w), "{z:?} vs {w}");
        }
        let want_x = [
            -0.2235133577278518,
            -0.8658457814289262,
            0.27829648598057233,
            -0.5039456275263902,
            0.08565120135087369,
            -0.8318468022052949,
            -0.8343144391740167,
            0.49292489741225726,
            0.48018950795669224,
        ];
        for (z, w) in x.iter().zip(want_x) {
            assert!(close(z.re, w), "{z:?} vs {w}");
        }
    }

    #[test]
    fn rotation_eigenvalues_put_negative_imaginary_first() {
        let (l, x) = sorted_eigen(&[&[0.0, -1.0], &[1.0, 0.0]]);
        assert_eq!(l[0], MataComplex::new(0.0, -1.0));
        assert_eq!(l[1], MataComplex::new(0.0, 1.0));
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert!(close(x[0].re, h) && close(x[0].im, 0.0));
        assert!(close(x[2].re, 0.0) && close(x[2].im, h));
        assert!(close(x[3].im, -h));
    }

    #[test]
    fn minindex_expands_ties_and_skips_missing() {
        let v = Matrix::row_vector(
            [3.0, 1.0, 2.0, 1.0, 5.0, 1.0]
                .iter()
                .map(|x| MataReal::new(*x))
                .collect(),
        );
        let (i, w) = extreme_indices(&v, 2, false).unwrap();
        let iv: Vec<f64> = i.as_slice().iter().map(|x| x.value().unwrap()).collect();
        assert_eq!(iv, vec![2.0, 4.0, 6.0, 3.0]);
        let wv: Vec<f64> = w.as_slice().iter().map(|x| x.value().unwrap()).collect();
        assert_eq!(wv, vec![1.0, 3.0, 4.0, 1.0]);
    }
}
