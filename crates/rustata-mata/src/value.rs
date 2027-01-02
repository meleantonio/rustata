//! Mata value model.
//!
//! - [`MataReal`]: a real cell that is either a finite double or one of Stata's 27 missing
//!   codes (`.`, `.a`–`.z`), stored in Stata's binary double encoding so the natural ordering
//!   `finite < . < .a < … < .z` holds.
//! - [`Matrix`]: a shape-checked, row-major matrix of any element type. Every shape is legal,
//!   including the empty `0×n`, `m×0`, and `0×0` matrices.
//! - [`MataValue`]: one Mata object (real/string/complex/pointer/struct matrix, associative
//!   array, dataset [`ViewHandle`], or `void`).
//! - [`SlotStore`] / [`VarSlotId`]: the pass-by-reference variable slots behind Mata's calling
//!   convention. Passing the same variable to two formals passes the same slot (aliasing is
//!   preserved), expression arguments get fresh temporary slots, and output arguments
//!   (`st_view(V, ...)`, `svd(A, U, s, Vt)`, `symeigensystem(A, X, L)`) write into the
//!   caller's slot.
//! - [`ViewHandle`]: a lightweight logical handle onto dataset columns and observations,
//!   stamped with the session's structural revision. It never borrows the dataset; every
//!   read or write goes through a short-lived [`crate::MataHost`] call.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};

use crate::error::{MataError, MataResult};

// ---------------------------------------------------------------------------------------------
// Missing values and real cells
// ---------------------------------------------------------------------------------------------

/// One of Stata's 27 numeric missing codes, ordered `. < .a < .b < … < .z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MissingTag {
    Dot,
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
}

const MISSING_TAG_TEXT: [&str; 27] = [
    ".", ".a", ".b", ".c", ".d", ".e", ".f", ".g", ".h", ".i", ".j", ".k", ".l", ".m", ".n", ".o",
    ".p", ".q", ".r", ".s", ".t", ".u", ".v", ".w", ".x", ".y", ".z",
];

impl MissingTag {
    /// Every missing code in Stata's sort order.
    pub const ALL: [Self; 27] = [
        Self::Dot,
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
        Self::H,
        Self::I,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::N,
        Self::O,
        Self::P,
        Self::Q,
        Self::R,
        Self::S,
        Self::T,
        Self::U,
        Self::V,
        Self::W,
        Self::X,
        Self::Y,
        Self::Z,
    ];

    /// Position in Stata's sort order: `0` for `.`, `1` for `.a`, …, `26` for `.z`.
    #[must_use]
    pub const fn index(self) -> u8 {
        self as u8
    }

    /// Inverse of [`index`](Self::index).
    #[must_use]
    pub const fn from_index(index: u8) -> Option<Self> {
        if (index as usize) < Self::ALL.len() {
            Some(Self::ALL[index as usize])
        } else {
            None
        }
    }

    /// Stata spelling (`"."`, `".a"`, …, `".z"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        MISSING_TAG_TEXT[self as usize]
    }

    /// Parse a Stata missing-value literal (`"."`, `".a"`, …, `".z"`).
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|tag| tag.as_str() == text)
    }
}

impl fmt::Display for MissingTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Bits of system missing `.` as a Stata double (`2^1023`).
const MISSING_DOT_BITS: u64 = 0x7FE0_0000_0000_0000;
/// Distance between consecutive missing codes (`.a` is `0x7FE0_0100_0000_0000`, …).
const MISSING_TAG_STEP: u64 = 0x0000_0100_0000_0000;
/// One past the bits of `.z`.
const MISSING_END_BITS: u64 = MISSING_DOT_BITS + 27 * MISSING_TAG_STEP;

/// Largest finite Stata/Mata double (`0x7FDF_FFFF_FFFF_FFFF`, about `8.988e307`). Larger
/// magnitudes are missing.
pub const MAX_MATA_DOUBLE: f64 = f64::from_bits(0x7FDF_FFFF_FFFF_FFFF);

/// A Mata `real` cell: a finite double in `[-MAX_MATA_DOUBLE, MAX_MATA_DOUBLE]` or a tagged
/// missing value.
///
/// Stored in Stata's binary double encoding (`.` = `0x7FE0_0000_0000_0000`, `.a`–`.z` at steps
/// of `2^40`), so `PartialOrd` yields Stata's order `finite < . < .a < … < .z` and the value
/// never holds NaN or infinity. Arithmetic is not defined here: the evaluator must handle
/// missing operands explicitly (raw addition of two encoded missings is meaningless).
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub struct MataReal(f64);

// SAFETY: `MataReal` is `#[repr(transparent)]` over `f64`, which has no padding bytes and is
// always initialized (`f64: bytemuck::NoUninit`). We intentionally do NOT implement `Pod` or
// `AnyBitPattern` because arbitrary bit patterns (NaN, ±Inf, or out-of-band doubles) violate
// `MataReal`'s invariant.
unsafe impl bytemuck::NoUninit for MataReal {}

impl MataReal {
    /// System missing `.`.
    pub const MISSING: Self = Self::missing(MissingTag::Dot);
    pub const ZERO: Self = Self(0.0);
    pub const ONE: Self = Self(1.0);

    /// A finite value; NaN, infinities, and magnitudes above [`MAX_MATA_DOUBLE`] become `.`.
    #[inline]
    #[must_use]
    pub fn new(value: f64) -> Self {
        // `value.abs() <= MAX_MATA_DOUBLE` is false for NaN, ±inf, and |value| > MAX_MATA_DOUBLE.
        if value.abs() <= MAX_MATA_DOUBLE {
            Self(value)
        } else {
            Self::MISSING
        }
    }

    /// The missing value with the given tag.
    #[inline]
    #[must_use]
    pub const fn missing(tag: MissingTag) -> Self {
        Self(f64::from_bits(
            MISSING_DOT_BITS + tag as u64 * MISSING_TAG_STEP,
        ))
    }

    #[inline]
    #[must_use]
    pub fn is_missing(self) -> bool {
        self.0 > MAX_MATA_DOUBLE
    }

    /// The missing tag, or `None` for a finite value.
    #[inline]
    #[must_use]
    pub fn missing_tag(self) -> Option<MissingTag> {
        if !self.is_missing() {
            return None;
        }
        let offset = (self.0.to_bits() - MISSING_DOT_BITS) / MISSING_TAG_STEP;
        MissingTag::from_index(u8::try_from(offset).ok()?)
    }

    /// The finite value, or `None` when missing.
    #[inline]
    #[must_use]
    pub fn value(self) -> Option<f64> {
        (!self.is_missing()).then_some(self.0)
    }

    /// Construct a [`MataReal`] from an `f64` already canonicalized by a SIMD lane check
    /// (`|v| <= MAX_MATA_DOUBLE` or exact [`MataReal::MISSING`] bits).
    #[inline(always)]
    #[must_use]
    pub(crate) fn from_canonical_raw(v: f64) -> Self {
        debug_assert!(
            v.abs() <= MAX_MATA_DOUBLE || v.to_bits() == Self::MISSING.0.to_bits(),
            "non-canonical f64 passed to MataReal::from_canonical_raw: {v:#?} (bits={:#018x})",
            v.to_bits()
        );
        Self(v)
    }

    /// The raw Stata double (finite value or encoded missing), e.g. for a `.dta`-style
    /// interchange or an order-preserving sort key.
    #[inline]
    #[must_use]
    pub const fn to_stata_double(self) -> f64 {
        self.0
    }

    /// Decode a raw Stata double. Encoded missing codes keep their tag; NaN, infinities, and
    /// any other non-finite or out-of-range double become `.`.
    #[inline]
    #[must_use]
    pub fn from_stata_double(raw: f64) -> Self {
        if raw.is_finite() && raw.abs() <= MAX_MATA_DOUBLE {
            return Self(raw);
        }
        let bits = raw.to_bits();
        if (MISSING_DOT_BITS..MISSING_END_BITS).contains(&bits) {
            let index = (bits - MISSING_DOT_BITS) / MISSING_TAG_STEP;
            if let Some(tag) = u8::try_from(index).ok().and_then(MissingTag::from_index) {
                return Self::missing(tag);
            }
        }
        Self::MISSING
    }

    /// Total order matching Stata: finite values ascending, then `.`, `.a`, …, `.z`.
    #[inline]
    #[must_use]
    pub fn stata_cmp(self, other: Self) -> Ordering {
        // Never NaN by construction, so `partial_cmp` always succeeds.
        self.0.partial_cmp(&other.0).unwrap_or(Ordering::Equal)
    }
}

impl fmt::Debug for MataReal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.missing_tag() {
            Some(tag) => write!(f, "MataReal({tag})"),
            None => write!(f, "MataReal({:?})", self.0),
        }
    }
}

impl From<f64> for MataReal {
    fn from(value: f64) -> Self {
        Self::new(value)
    }
}

impl From<MissingTag> for MataReal {
    fn from(tag: MissingTag) -> Self {
        Self::missing(tag)
    }
}

/// A Mata `complex` cell. It is missing when either part is missing.
///
/// Stata 19.5 never exposes a half-missing complex: `C(., 1)`, `C(1, .b)`, `1i + .` and every
/// arithmetic result with a missing part read back as `(tag, tag)`, where the tag is the real
/// part's when that is missing and the imaginary part's otherwise. [`MataComplex::canonical`]
/// applies that rule; every constructor and complex arithmetic kernel goes through it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MataComplex {
    pub re: MataReal,
    pub im: MataReal,
}

impl MataComplex {
    /// Complex system missing, `(., .)`.
    pub const MISSING: Self = Self {
        re: MataReal::MISSING,
        im: MataReal::MISSING,
    };

    #[must_use]
    pub fn new(re: f64, im: f64) -> Self {
        Self::from_parts(MataReal::new(re), MataReal::new(im))
    }

    /// `C(re, im)` with Stata's missing canonicalization.
    #[must_use]
    pub fn from_parts(re: MataReal, im: MataReal) -> Self {
        Self { re, im }.canonical()
    }

    /// A complex value with zero imaginary part (`(tag, tag)` when `re` is missing).
    #[must_use]
    pub fn from_real(re: MataReal) -> Self {
        Self::from_parts(re, MataReal::ZERO)
    }

    /// When either part is missing, both parts become that missing value (the real part's tag
    /// wins when both are missing).
    #[must_use]
    pub fn canonical(self) -> Self {
        if self.re.is_missing() {
            Self {
                re: self.re,
                im: self.re,
            }
        } else if self.im.is_missing() {
            Self {
                re: self.im,
                im: self.im,
            }
        } else {
            self
        }
    }

    #[must_use]
    pub fn is_missing(self) -> bool {
        self.re.is_missing() || self.im.is_missing()
    }
}

// ---------------------------------------------------------------------------------------------
// Matrices
// ---------------------------------------------------------------------------------------------

/// Rows × columns, or Mata's "unable to allocate" (`_rc = 3900`) when the product overflows.
pub(crate) fn checked_len(rows: usize, cols: usize) -> MataResult<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| alloc_error(rows, cols))
}

/// Check that a virtual `rows × cols` matrix of elements with byte size `elem_size` would not
/// overflow `usize`/`isize::MAX` or exceed any test allocation limit (`r(3900)`).
pub(crate) fn check_virtual_alloc(rows: usize, cols: usize, elem_size: usize) -> MataResult<usize> {
    let len = checked_len(rows, cols)?;
    let bytes = len
        .checked_mul(elem_size)
        .ok_or_else(|| alloc_error(rows, cols))?;
    if bytes > isize::MAX as usize {
        return Err(alloc_error(rows, cols));
    }
    #[cfg(test)]
    {
        if let Some(limit) = test_alloc_limit()
            && len > limit
        {
            return Err(alloc_error(rows, cols));
        }
    }
    Ok(len)
}

/// Stata's `r(3900)` "unable to allocate" error for a `rows × cols` request.
fn alloc_error(rows: usize, cols: usize) -> MataError {
    MataError::host(
        3900,
        format!("unable to allocate real <tmp>[{rows},{cols}]"),
    )
}

/// An empty `Vec` with room for `rows × cols` elements. A request whose size overflows or that
/// the allocator refuses is Stata's recoverable `r(3900)`, never a panic or a process abort.
pub fn alloc_elements<T>(rows: usize, cols: usize) -> MataResult<Vec<T>> {
    let len = checked_len(rows, cols)?;
    #[cfg(test)]
    {
        if let Some(limit) = test_alloc_limit()
            && len > limit
        {
            crate::scratch_pool::evict_thread_scratch_pools();
            return Err(alloc_error(rows, cols));
        }
        if test_alloc_nth_should_fail() {
            return Err(alloc_error(rows, cols));
        }
    }
    let mut data = Vec::new();
    if data.try_reserve_exact(len).is_err() {
        if crate::scratch_pool::evict_thread_scratch_pools() {
            data.try_reserve_exact(len)
                .map_err(|_| alloc_error(rows, cols))?;
        } else {
            return Err(alloc_error(rows, cols));
        }
    }
    Ok(data)
}

#[cfg(test)]
std::thread_local! {
    static TEST_MAX_ALLOC_ELEMENTS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static TEST_FAIL_ON_ALLOC_N: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn test_alloc_limit() -> Option<usize> {
    TEST_MAX_ALLOC_ELEMENTS.with(std::cell::Cell::get)
}

#[cfg(test)]
fn test_alloc_nth_should_fail() -> bool {
    TEST_FAIL_ON_ALLOC_N.with(|c| {
        let Some(rem) = c.get() else {
            return false;
        };
        if rem <= 1 {
            c.set(None);
            true
        } else {
            c.set(Some(rem - 1));
            false
        }
    })
}

#[cfg(test)]
pub(crate) struct TestAllocLimitGuard {
    prev_limit: Option<usize>,
    prev_nth: Option<usize>,
}

#[cfg(test)]
impl TestAllocLimitGuard {
    pub(crate) fn new(limit: usize) -> Self {
        let prev_limit = TEST_MAX_ALLOC_ELEMENTS.with(|c| c.replace(Some(limit)));
        let prev_nth = TEST_FAIL_ON_ALLOC_N.with(|c| c.replace(None));
        Self {
            prev_limit,
            prev_nth,
        }
    }

    /// Fail the `n`-th (1-based) call to [`alloc_elements`] with `r(3900)`, letting earlier
    /// allocations succeed so downstream workspace allocations can be tested independently.
    pub(crate) fn fail_on_nth(n: usize) -> Self {
        let prev_limit = TEST_MAX_ALLOC_ELEMENTS.with(|c| c.replace(None));
        let prev_nth = TEST_FAIL_ON_ALLOC_N.with(|c| c.replace(Some(n.max(1))));
        Self {
            prev_limit,
            prev_nth,
        }
    }
}

#[cfg(test)]
impl Drop for TestAllocLimitGuard {
    fn drop(&mut self) {
        TEST_MAX_ALLOC_ELEMENTS.with(|c| c.set(self.prev_limit));
        TEST_FAIL_ON_ALLOC_N.with(|c| c.set(self.prev_nth));
    }
}

/// A `Vec` of `rows × cols` copies of `value`, allocated fallibly (see [`alloc_elements`]).
pub fn alloc_filled<T: Clone>(rows: usize, cols: usize, value: T) -> MataResult<Vec<T>> {
    let mut data = alloc_elements(rows, cols)?;
    data.resize(rows * cols, value);
    Ok(data)
}

/// Convert a Mata nonnegative floating-point count/dimension to `usize` without saturating on
/// narrow targets (`wasm32` where `usize::MAX == 2^32 - 1`) or huge doubles (`>= 2^64`).
///
/// Missing, NaN, infinite, or negative inputs return `r(3300)` ("argument out of range"); finite
/// nonnegative inputs whose truncated integer exceeds `usize::MAX` return `r(3900)` ("out of
/// memory") so callers never silently saturate to `usize::MAX`.
pub(crate) fn f64_to_count_usize(v: f64, what: &str) -> MataResult<usize> {
    if !v.is_finite() || v < 0.0 {
        return Err(MataError::runtime(
            3300,
            format!("{what}: argument out of range"),
        ));
    }
    let t = v.trunc();
    #[cfg(target_pointer_width = "32")]
    const MAX_EXCLUSIVE: f64 = 4_294_967_296.0; // 2^32 (exact in f64)
    #[cfg(target_pointer_width = "64")]
    const MAX_EXCLUSIVE: f64 = 18_446_744_073_709_551_616.0; // 2^64 (exact in f64)
    if t >= MAX_EXCLUSIVE {
        return Err(MataError::runtime(3900, format!("{what}: out of memory")));
    }
    Ok(t as usize)
}

/// Evict retained `MataVm` scratch buffers to reclaim heap headroom before large non-pooled
/// allocations (e.g. `st_sdata` string cells or dense `faer` decompositions).
pub fn evict_scratch_pools() -> bool {
    crate::scratch_pool::evict_thread_scratch_pools()
}

/// Check that a `rows × cols` workspace of `f64` could be allocated right now (`r(3900)`
/// otherwise), before handing the allocation to a library that aborts on failure.
pub fn ensure_allocatable(rows: usize, cols: usize) -> MataResult<()> {
    alloc_elements::<f64>(rows, cols).map(drop)
}

/// Probe whether `bytes` of contiguous heap capacity can be reserved right now (`r(3900)`
/// otherwise), respecting `TestAllocLimitGuard` in tests and the live OS/WASM allocator.
pub(crate) fn try_probe_bytes(bytes: usize) -> MataResult<()> {
    if bytes == 0 {
        return Ok(());
    }
    alloc_elements::<u8>(1, bytes).map(drop)
}

/// Compact a byte buffer with spare capacity into an exact-length allocation without aborting on
/// OOM. If `buf` already has exact capacity (`buf.capacity() == buf.len()`) this is an O(1) no-op;
/// if exact re-allocation fails under tight memory, returns `buf` unchanged so an already-read
/// value is preserved.
#[inline]
pub(crate) fn try_compact_bytes(buf: Vec<u8>) -> Vec<u8> {
    if buf.capacity() <= buf.len() {
        return buf;
    }
    if buf.is_empty() {
        return Vec::new();
    }
    let mut exact = Vec::new();
    if exact.try_reserve_exact(buf.len()).is_ok() {
        exact.extend_from_slice(&buf);
        exact
    } else {
        buf
    }
}

/// Cached missing-value summary for dense [`RealMatrix`] buffers.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingState {
    /// Not yet scanned or invalidated by a mutable exposure.
    Unknown = 0,
    /// Certified missing-free: every element satisfies `|x| <= MAX_MATA_DOUBLE`.
    None = 1,
    /// Certified to contain at least one missing cell.
    Any = 2,
}

impl MissingState {
    #[inline]
    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::None,
            2 => Self::Any,
            _ => Self::Unknown,
        }
    }
}

/// Shared row-major backing buffer for multi-element [`Matrix<T>`] values.
///
/// Tracks an interior-mutable [`MissingState`] (`Ordering::Relaxed`) so missingness scans on
/// `RealMatrix` can be memoized without altering [`Matrix<T>`]'s strictly row-major layout.
#[derive(Debug)]
struct DenseBuf<T> {
    missing: AtomicU8,
    data: Vec<T>,
}

impl<T> DenseBuf<T> {
    #[inline]
    fn new_unknown(data: Vec<T>) -> Self {
        Self {
            missing: AtomicU8::new(MissingState::Unknown as u8),
            data,
        }
    }

    #[inline]
    fn new_with_state(data: Vec<T>, state: MissingState) -> Self {
        Self {
            missing: AtomicU8::new(state as u8),
            data,
        }
    }

    #[inline]
    fn missing_state(&self) -> MissingState {
        MissingState::from_u8(self.missing.load(AtomicOrdering::Relaxed))
    }

    #[inline]
    fn set_missing_state(&self, state: MissingState) {
        self.missing.store(state as u8, AtomicOrdering::Relaxed);
    }

    #[inline]
    fn reset_missing(&self) {
        self.missing
            .store(MissingState::Unknown as u8, AtomicOrdering::Relaxed);
    }
}

impl<T: Clone> Clone for DenseBuf<T> {
    fn clone(&self) -> Self {
        Self {
            missing: AtomicU8::new(self.missing.load(AtomicOrdering::Relaxed)),
            data: self.data.clone(),
        }
    }
}

impl<T: Clone> DenseBuf<T> {
    /// Fallibly clone the dense buffer (`r(3900)` on OOM, never aborts on `wasm32`).
    fn try_clone(&self, rows: usize, cols: usize) -> MataResult<Self> {
        let mut out = alloc_elements(rows, cols)?;
        out.extend_from_slice(&self.data);
        Ok(Self {
            missing: AtomicU8::new(self.missing.load(AtomicOrdering::Relaxed)),
            data: out,
        })
    }
}

/// Canonical internal representation of [`Matrix<T>`]:
/// - `1×1` scalars live inline with zero heap allocation;
/// - empty shapes (`rows == 0 || cols == 0`) hold only their dimensions with zero heap allocation;
/// - multi-element matrices (`rows * cols >= 2`) share row-major storage copy-on-write via `Arc`.
#[derive(Debug, Clone)]
enum MatrixRepr<T> {
    Scalar(T),
    Empty {
        rows: usize,
        cols: usize,
    },
    Dense {
        rows: usize,
        cols: usize,
        data: Arc<DenseBuf<T>>,
    },
}

/// A row-major `rows × cols` matrix. Mata scalars are `1×1`, vectors are `1×n` / `n×1`, and
/// the empty shapes `0×n`, `m×0`, and `0×0` are ordinary values (with no elements).
///
/// Indices taken by the accessors are 0-based unless a method says it takes Mata's 1-based
/// subscripts ([`element`](Self::element)).
#[derive(Debug, Clone)]
pub struct Matrix<T> {
    repr: MatrixRepr<T>,
}

impl<T: PartialEq> PartialEq for Matrix<T> {
    fn eq(&self, other: &Self) -> bool {
        self.shape() == other.shape() && self.as_slice() == other.as_slice()
    }
}

/// Mata `real` matrix.
pub type RealMatrix = Matrix<MataReal>;
/// Inline byte capacity for [`MataString`]: strings up to 14 bytes live inline inside the 16-byte
/// enum with zero heap allocations and zero atomic refcount traffic.
const INLINE_STR_CAP: usize = 14;

#[derive(Clone)]
enum MataStringRepr {
    Inline { len: u8, buf: [u8; INLINE_STR_CAP] },
    Heap(Arc<Vec<u8>>),
}

/// A Mata string scalar: a byte string, as in Stata. Values read from `str#` / `strL`
/// variables, built with `char()`, or cut by `substr()` may hold bytes that are not valid
/// UTF-8 (a `str1` holding the first byte of `"é"` reads back as the single byte 195), and
/// every byte is kept. Byte functions (`strlen()`, `substr()`, `ascii()`, `strpos()`, ...)
/// work on bytes; the `u*` functions decode UTF-8 (invalid bytes decode as U+FFFD).
///
/// Short strings (`<= 14` bytes, including `""`) are stored inline inside the 16-byte value with
/// zero heap allocation; longer strings share an immutable exact-capacity `Arc<Vec<u8>>` so
/// cloning (`J(30000, 1, s)`) copies an 8-byte handle without duplicating bytes and wrapping an
/// exact-length `Vec<u8>` avoids a second payload-sized allocation.
#[derive(Clone)]
pub struct MataString(MataStringRepr);

const _: () = assert!(std::mem::size_of::<MataString>() == 16);

impl Default for MataString {
    #[inline]
    fn default() -> Self {
        Self(MataStringRepr::Inline {
            len: 0,
            buf: [0u8; INLINE_STR_CAP],
        })
    }
}

impl PartialEq for MataString {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for MataString {}

impl PartialOrd for MataString {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MataString {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

impl std::hash::Hash for MataString {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl MataString {
    /// The empty string (zero heap allocation, inline).
    #[must_use]
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Copy a byte slice (`<= 14` bytes inline; longer payload buffers allocated fallibly via
    /// [`alloc_elements`] so tight heaps evict retained scratch buffers and return `r(3900)`; the
    /// tiny `Arc` header relies on process-level scratch eviction in `EvictingSystemAlloc`).
    pub fn try_from_slice(bytes: &[u8]) -> MataResult<Self> {
        if bytes.len() <= INLINE_STR_CAP {
            let mut buf = [0u8; INLINE_STR_CAP];
            buf[..bytes.len()].copy_from_slice(bytes);
            return Ok(Self(MataStringRepr::Inline {
                len: bytes.len() as u8,
                buf,
            }));
        }
        let mut v = alloc_elements::<u8>(1, bytes.len())?;
        v.extend_from_slice(bytes);
        Ok(Self(MataStringRepr::Heap(Arc::new(v))))
    }

    /// A string copied from a byte slice (`<= 14` bytes inline with zero heap allocation).
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        if bytes.len() <= INLINE_STR_CAP {
            let mut buf = [0u8; INLINE_STR_CAP];
            buf[..bytes.len()].copy_from_slice(bytes);
            return Self(MataStringRepr::Inline {
                len: bytes.len() as u8,
                buf,
            });
        }
        let mut v = Vec::with_capacity(bytes.len());
        v.extend_from_slice(bytes);
        Self(MataStringRepr::Heap(Arc::new(v)))
    }

    /// A string holding `bytes` (`<= 14` bytes inline; longer buffers compacted to exact capacity
    /// with zero copy when already exact-sized).
    #[must_use]
    pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Self {
        let v = bytes.into();
        if v.len() <= INLINE_STR_CAP {
            return Self::from_slice(&v);
        }
        Self(MataStringRepr::Heap(Arc::new(try_compact_bytes(v))))
    }

    #[must_use]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.0 {
            MataStringRepr::Inline { len, buf } => &buf[..*len as usize],
            MataStringRepr::Heap(arc) => arc.as_slice(),
        }
    }

    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        match self.0 {
            MataStringRepr::Inline { len, buf } => buf[..len as usize].to_vec(),
            MataStringRepr::Heap(arc) => Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        match &self.0 {
            MataStringRepr::Inline { len, .. } => *len as usize,
            MataStringRepr::Heap(arc) => arc.capacity(),
        }
    }

    /// Length in bytes (`strlen()`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        match &self.0 {
            MataStringRepr::Inline { len, .. } => *len as usize,
            MataStringRepr::Heap(arc) => arc.len(),
        }
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The text, with invalid UTF-8 sequences replaced by U+FFFD.
    #[must_use]
    pub fn to_str_lossy(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(self.as_bytes())
    }

    /// The text when the bytes are valid UTF-8.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(self.as_bytes()).ok()
    }

    /// Fallibly append `bytes` (single payload allocation, returning `r(3900)` on OOM).
    pub fn try_push_bytes(&mut self, bytes: &[u8]) -> MataResult<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let cur_len = self.len();
        let total = cur_len
            .checked_add(bytes.len())
            .ok_or_else(|| MataError::runtime(3900, "string concat: out of memory"))?;
        if total <= INLINE_STR_CAP
            && let MataStringRepr::Inline { len, buf } = &mut self.0
        {
            let start = *len as usize;
            buf[start..total].copy_from_slice(bytes);
            *len = total as u8;
            return Ok(());
        }
        if let MataStringRepr::Heap(arc) = &mut self.0
            && let Some(vec) = Arc::get_mut(arc)
        {
            #[cfg(test)]
            if let Some(limit) = TEST_MAX_ALLOC_ELEMENTS.with(std::cell::Cell::get)
                && total > limit
            {
                return Err(MataError::runtime(3900, "string concat: out of memory"));
            }
            if vec.try_reserve_exact(bytes.len()).is_err() {
                if crate::scratch_pool::evict_thread_scratch_pools() {
                    vec.try_reserve_exact(bytes.len())
                        .map_err(|_| MataError::runtime(3900, "string concat: out of memory"))?;
                } else {
                    return Err(MataError::runtime(3900, "string concat: out of memory"));
                }
            }
            vec.extend_from_slice(bytes);
            return Ok(());
        }
        let mut out = alloc_elements(1, total)?;
        out.extend_from_slice(self.as_bytes());
        out.extend_from_slice(bytes);
        self.0 = MataStringRepr::Heap(Arc::new(out));
        Ok(())
    }
}

impl From<&str> for MataString {
    #[inline]
    fn from(s: &str) -> Self {
        Self::from_slice(s.as_bytes())
    }
}

impl From<String> for MataString {
    fn from(s: String) -> Self {
        Self::from_bytes(s.into_bytes())
    }
}

impl From<&String> for MataString {
    #[inline]
    fn from(s: &String) -> Self {
        Self::from_slice(s.as_bytes())
    }
}

impl From<Vec<u8>> for MataString {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_bytes(bytes)
    }
}

impl From<&[u8]> for MataString {
    #[inline]
    fn from(bytes: &[u8]) -> Self {
        Self::from_slice(bytes)
    }
}

impl From<&MataString> for MataString {
    #[inline]
    fn from(s: &MataString) -> Self {
        s.clone()
    }
}

impl AsRef<[u8]> for MataString {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl PartialEq<str> for MataString {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl PartialEq<&str> for MataString {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl PartialEq<String> for MataString {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl fmt::Display for MataString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_str_lossy())
    }
}

impl fmt::Debug for MataString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.to_str_lossy(), f)
    }
}

/// A matrix of Mata strings.
pub type StringMatrix = Matrix<MataString>;
/// Mata `complex` matrix.
pub type ComplexMatrix = Matrix<MataComplex>;
/// Mata `pointer` matrix (`NULL`, `&x`, `&f()` elements).
pub type PointerMatrix = Matrix<MataPointer>;
/// Mata `struct` matrix (a `1×1` struct scalar is the common case).
pub type StructMatrix = Matrix<MataStruct>;

impl<T> Default for Matrix<T> {
    /// The `0×0` matrix.
    #[inline]
    fn default() -> Self {
        Self {
            repr: MatrixRepr::Empty { rows: 0, cols: 0 },
        }
    }
}

impl<T> Matrix<T> {
    #[inline]
    fn from_vec_unchecked(rows: usize, cols: usize, mut data: Vec<T>) -> Self {
        let repr = if rows == 0 || cols == 0 {
            MatrixRepr::Empty { rows, cols }
        } else if rows == 1 && cols == 1 {
            MatrixRepr::Scalar(data.pop().expect("1 x 1 matrix has one element"))
        } else {
            MatrixRepr::Dense {
                rows,
                cols,
                data: Arc::new(DenseBuf::new_unknown(data)),
            }
        };
        Self { repr }
    }

    /// A `rows × cols` matrix from row-major `data` (`_rc = 3200` when the element count does
    /// not match the shape).
    pub fn from_vec(rows: usize, cols: usize, data: Vec<T>) -> MataResult<Self> {
        let len = checked_len(rows, cols)?;
        if data.len() != len {
            return Err(MataError::Conformability(format!(
                "{rows} x {cols} matrix needs {len} elements, got {}",
                data.len()
            )));
        }
        Ok(Self::from_vec_unchecked(rows, cols, data))
    }

    /// An empty matrix: `0×n`, `m×0`, or `0×0` (`_rc = 3200` if neither dimension is zero).
    #[inline]
    pub fn empty(rows: usize, cols: usize) -> MataResult<Self> {
        if rows != 0 && cols != 0 {
            return Err(MataError::Conformability(format!(
                "{rows} x {cols} is not an empty shape"
            )));
        }
        Ok(Self {
            repr: MatrixRepr::Empty { rows, cols },
        })
    }

    /// A `1×1` matrix (stored inline, zero heap allocation).
    #[inline]
    #[must_use]
    pub const fn scalar(value: T) -> Self {
        Self {
            repr: MatrixRepr::Scalar(value),
        }
    }

    /// A `1×n` row vector (`1×0` when `values` is empty).
    #[inline]
    #[must_use]
    pub fn row_vector(values: Vec<T>) -> Self {
        let cols = values.len();
        Self::from_vec_unchecked(1, cols, values)
    }

    /// An `n×1` column vector (`0×1` when `values` is empty).
    #[inline]
    #[must_use]
    pub fn col_vector(values: Vec<T>) -> Self {
        let rows = values.len();
        Self::from_vec_unchecked(rows, 1, values)
    }

    /// A matrix from equal-length rows (`0×0` for no rows, `m×0` for `m` empty rows).
    pub fn from_rows(rows: Vec<Vec<T>>) -> MataResult<Self> {
        let n_rows = rows.len();
        let n_cols = rows.first().map_or(0, Vec::len);
        let mut data = alloc_elements(n_rows, n_cols)?;
        for (i, row) in rows.into_iter().enumerate() {
            if row.len() != n_cols {
                return Err(MataError::Conformability(format!(
                    "row {} has {} columns, expected {n_cols}",
                    i + 1,
                    row.len()
                )));
            }
            data.extend(row);
        }
        Ok(Self::from_vec_unchecked(n_rows, n_cols, data))
    }

    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self.repr {
            MatrixRepr::Scalar(_) => 1,
            MatrixRepr::Empty { rows, .. } | MatrixRepr::Dense { rows, .. } => rows,
        }
    }

    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        match self.repr {
            MatrixRepr::Scalar(_) => 1,
            MatrixRepr::Empty { cols, .. } | MatrixRepr::Dense { cols, .. } => cols,
        }
    }

    /// `(rows, cols)`.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        match self.repr {
            MatrixRepr::Scalar(_) => (1, 1),
            MatrixRepr::Empty { rows, cols } | MatrixRepr::Dense { rows, cols, .. } => (rows, cols),
        }
    }

    /// Number of elements (`rows × cols`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.repr {
            MatrixRepr::Scalar(_) => 1,
            MatrixRepr::Empty { .. } => 0,
            MatrixRepr::Dense { data, .. } => data.data.len(),
        }
    }

    /// `true` for the `0×n`, `m×0`, and `0×0` shapes.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        matches!(self.repr, MatrixRepr::Empty { .. })
    }

    #[inline]
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        matches!(self.repr, MatrixRepr::Scalar(_))
    }

    /// Mutably borrow the inline element of a `1×1` scalar matrix.
    #[inline]
    pub fn scalar_mut(&mut self) -> Option<&mut T> {
        match &mut self.repr {
            MatrixRepr::Scalar(v) => Some(v),
            _ => None,
        }
    }

    /// Copy the inline element of a `1×1` scalar matrix.
    #[inline]
    #[must_use]
    pub fn as_scalar_copy(&self) -> Option<T>
    where
        T: Copy,
    {
        match self.repr {
            MatrixRepr::Scalar(v) => Some(v),
            _ => None,
        }
    }

    /// Row-major elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        match &self.repr {
            MatrixRepr::Scalar(v) => std::slice::from_ref(v),
            MatrixRepr::Empty { .. } => &[],
            MatrixRepr::Dense { data, .. } => data.data.as_slice(),
        }
    }

    /// Element at 0-based `(row, col)`.
    #[inline]
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<&T> {
        let (rows, cols) = self.shape();
        (row < rows && col < cols).then(|| &self.as_slice()[row * cols + col])
    }

    /// Element at Mata's 1-based subscripts `[i, j]` (`_rc = 3301` when out of range,
    /// including subscript `0`).
    pub fn element(&self, i: usize, j: usize) -> MataResult<&T> {
        i.checked_sub(1)
            .zip(j.checked_sub(1))
            .and_then(|(row, col)| self.get(row, col))
            .ok_or_else(|| {
                let (rows, cols) = self.shape();
                MataError::IndexOutOfBounds(format!("[{i}, {j}] of a {rows} x {cols} matrix"))
            })
    }

    /// The 0-based row `row` as a slice.
    #[inline]
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[T]> {
        let (rows, cols) = self.shape();
        (row < rows).then(|| &self.as_slice()[row * cols..(row + 1) * cols])
    }

    /// Reshape preserving row-major element order in O(1) without copying dense storage.
    pub fn reshape(self, new_rows: usize, new_cols: usize) -> MataResult<Self> {
        let len = checked_len(new_rows, new_cols)?;
        let (r, c) = self.shape();
        if len != self.len() {
            return Err(MataError::Conformability(format!(
                "cannot reshape {r} x {c} to {new_rows} x {new_cols}"
            )));
        }
        Ok(match self.repr {
            MatrixRepr::Empty { .. } => Self {
                repr: MatrixRepr::Empty {
                    rows: new_rows,
                    cols: new_cols,
                },
            },
            MatrixRepr::Scalar(v) => Self {
                repr: MatrixRepr::Scalar(v),
            },
            MatrixRepr::Dense { data, .. } => Self {
                repr: MatrixRepr::Dense {
                    rows: new_rows,
                    cols: new_cols,
                    data,
                },
            },
        })
    }

    /// Apply `f` elementwise, keeping the shape, returning `r(3900)` on OOM.
    pub fn try_map<U>(&self, mut f: impl FnMut(&T) -> U) -> MataResult<Matrix<U>> {
        self.try_map_result(|v| Ok(f(v)))
    }

    /// Apply a fallible `f` elementwise, keeping the shape, returning `r(3900)` on OOM.
    pub fn try_map_result<U>(
        &self,
        mut f: impl FnMut(&T) -> MataResult<U>,
    ) -> MataResult<Matrix<U>> {
        match &self.repr {
            MatrixRepr::Scalar(v) => Ok(Matrix::scalar(f(v)?)),
            MatrixRepr::Empty { rows, cols } => Ok(Matrix {
                repr: MatrixRepr::Empty {
                    rows: *rows,
                    cols: *cols,
                },
            }),
            MatrixRepr::Dense { rows, cols, data } => {
                let mut out = alloc_elements(*rows, *cols)?;
                for v in &data.data {
                    out.push(f(v)?);
                }
                Ok(Matrix {
                    repr: MatrixRepr::Dense {
                        rows: *rows,
                        cols: *cols,
                        data: Arc::new(DenseBuf::new_unknown(out)),
                    },
                })
            }
        }
    }

    /// Apply `f` elementwise, keeping the shape.
    #[must_use]
    pub fn map<U>(&self, mut f: impl FnMut(&T) -> U) -> Matrix<U> {
        match &self.repr {
            MatrixRepr::Scalar(v) => Matrix::scalar(f(v)),
            MatrixRepr::Empty { rows, cols } => Matrix {
                repr: MatrixRepr::Empty {
                    rows: *rows,
                    cols: *cols,
                },
            },
            MatrixRepr::Dense { rows, cols, data } => Matrix {
                repr: MatrixRepr::Dense {
                    rows: *rows,
                    cols: *cols,
                    data: Arc::new(DenseBuf::new_unknown(data.data.iter().map(f).collect())),
                },
            },
        }
    }
}

impl<T: Clone> Matrix<T> {
    /// Row-major elements, mutable (the shape cannot change; copies on write if shared).
    ///
    /// Invalidates cached [`MissingState`] to [`MissingState::Unknown`] before returning `&mut [T]`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.repr {
            MatrixRepr::Scalar(v) => std::slice::from_mut(v),
            MatrixRepr::Empty { .. } => &mut [],
            MatrixRepr::Dense { data, .. } => {
                let buf = Arc::make_mut(data);
                buf.reset_missing();
                buf.data.as_mut_slice()
            }
        }
    }

    /// Fallible copy-on-write mutable slice (`r(3900)` on OOM if shared detachment fails).
    ///
    /// Always resets cached [`MissingState`] to [`MissingState::Unknown`] before returning `&mut [T]`.
    #[inline]
    pub fn try_make_mut(&mut self) -> MataResult<&mut [T]> {
        match &mut self.repr {
            MatrixRepr::Scalar(v) => Ok(std::slice::from_mut(v)),
            MatrixRepr::Empty { .. } => Ok(&mut []),
            MatrixRepr::Dense { rows, cols, data } => {
                if Arc::get_mut(data).is_none() {
                    let cloned = data.try_clone(*rows, *cols)?;
                    *data = Arc::new(cloned);
                }
                let buf = Arc::get_mut(data).expect("uniquely owned after try_clone");
                buf.reset_missing();
                Ok(buf.data.as_mut_slice())
            }
        }
    }

    /// Row-major elements, consuming the matrix (zero-copy if uniquely owned).
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        match self.repr {
            MatrixRepr::Scalar(v) => vec![v],
            MatrixRepr::Empty { .. } => Vec::new(),
            MatrixRepr::Dense { data, .. } => match Arc::try_unwrap(data) {
                Ok(buf) => buf.data,
                Err(arc) => arc.data.clone(),
            },
        }
    }

    /// Mutable element at 0-based `(row, col)`.
    #[inline]
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut T> {
        let (rows, cols) = self.shape();
        if row < rows && col < cols {
            Some(&mut self.as_mut_slice()[row * cols + col])
        } else {
            None
        }
    }

    /// Replace the element at 0-based `(row, col)` (`_rc = 3301` when out of range; `_rc = 3900`
    /// if fallible CoW detachment fails).
    pub fn set(&mut self, row: usize, col: usize, value: T) -> MataResult<()> {
        let (rows, cols) = self.shape();
        if row >= rows || col >= cols {
            return Err(MataError::IndexOutOfBounds(format!(
                "[{}, {}] of a {rows} x {cols} matrix",
                row + 1,
                col + 1
            )));
        }
        let slice = self.try_make_mut()?;
        slice[row * cols + col] = value;
        Ok(())
    }

    /// Whether this matrix owns a dense buffer with `Arc::strong_count == 1` (eligible for
    /// zero-allocation CoW in-place mutation).
    #[inline]
    #[must_use]
    pub(crate) fn is_unique_dense(&self) -> bool {
        matches!(&self.repr, MatrixRepr::Dense { data, .. } if Arc::strong_count(data) == 1)
    }

    /// How many variables, members and temporary values hold this dense buffer (0: it has none).
    #[inline]
    pub(crate) fn holders(&self) -> usize {
        match &self.repr {
            MatrixRepr::Dense { data, .. } => Arc::strong_count(data),
            MatrixRepr::Scalar(_) | MatrixRepr::Empty { .. } => 0,
        }
    }

    /// Whether both are the same dense buffer.
    #[inline]
    pub(crate) fn shares_buffer(&self, other: &Self) -> bool {
        matches!(
            (&self.repr, &other.repr),
            (MatrixRepr::Dense { data: a, .. }, MatrixRepr::Dense { data: b, .. })
                if Arc::ptr_eq(a, b)
        )
    }

    /// The elements, if nobody else holds the buffer. Never copies.
    pub(crate) fn unshared_mut(&mut self) -> Option<&mut [T]> {
        match &mut self.repr {
            MatrixRepr::Scalar(v) => Some(std::slice::from_mut(v)),
            MatrixRepr::Empty { .. } => Some(&mut []),
            MatrixRepr::Dense { data, .. } => {
                let buf = Arc::get_mut(data)?;
                buf.reset_missing();
                Some(&mut buf.data)
            }
        }
    }

    /// Put `more` behind the last element, which makes this a matrix of `shape`, and `missing` its
    /// new [`MissingState`]. The buffer grows with a quarter to spare, so `x = x \ y` in a loop costs
    /// the new rows and not all of `x` again. `false`: somebody else holds the buffer, or there is
    /// none. Then, and after an error, the matrix is as it was.
    pub(crate) fn try_append(
        &mut self,
        more: &[T],
        shape: (usize, usize),
        missing: MissingState,
    ) -> MataResult<bool> {
        let MatrixRepr::Dense { rows, cols, data } = &mut self.repr else {
            return Ok(false);
        };
        let Some(buf) = Arc::get_mut(data) else {
            return Ok(false);
        };
        let len = check_virtual_alloc(shape.0, shape.1, std::mem::size_of::<T>())?;
        debug_assert_eq!(len, buf.data.len() + more.len());
        let spare = more.len().max(buf.data.len() / 4);
        if buf.data.capacity() < len && buf.data.try_reserve_exact(spare).is_err() {
            let mut exact = alloc_elements(shape.0, shape.1)?;
            exact.append(&mut buf.data);
            buf.data = exact;
        }
        buf.data.extend_from_slice(more);
        buf.set_missing_state(missing);
        (*rows, *cols) = shape;
        Ok(true)
    }

    /// Apply `f` elementwise, mutating in place when uniquely owned (zero allocation) and
    /// fallibly allocating (`r(3900)`) when shared. Resets cached [`MissingState`] before
    /// in-place mutation.
    pub fn try_map_owned(mut self, mut f: impl FnMut(T) -> T) -> MataResult<Self> {
        match &mut self.repr {
            MatrixRepr::Scalar(v) => {
                *v = f(v.clone());
                Ok(self)
            }
            MatrixRepr::Empty { .. } => Ok(self),
            MatrixRepr::Dense { rows, cols, data } => {
                if let Some(buf) = Arc::get_mut(data) {
                    buf.reset_missing();
                    for slot in &mut buf.data {
                        *slot = f(slot.clone());
                    }
                    Ok(self)
                } else {
                    let mut out = alloc_elements(*rows, *cols)?;
                    for x in &data.data {
                        out.push(f(x.clone()));
                    }
                    Ok(Self {
                        repr: MatrixRepr::Dense {
                            rows: *rows,
                            cols: *cols,
                            data: Arc::new(DenseBuf::new_unknown(out)),
                        },
                    })
                }
            }
        }
    }

    /// Mutate every element in place when uniquely owned, else fallibly allocate (`r(3900)`)
    /// and map. Resets cached [`MissingState`] before in-place mutation.
    pub fn try_zip_map_owned<B>(
        mut self,
        other: &Matrix<B>,
        mut f: impl FnMut(T, &B) -> T,
    ) -> MataResult<Self> {
        if self.shape() != other.shape() {
            return Err(MataError::Conformability(format!(
                "elementwise zip shape mismatch: {} x {} vs {} x {}",
                self.rows(),
                self.cols(),
                other.rows(),
                other.cols(),
            )));
        }
        match &mut self.repr {
            MatrixRepr::Scalar(v) => {
                let b = &other.as_slice()[0];
                *v = f(v.clone(), b);
                Ok(self)
            }
            MatrixRepr::Empty { .. } => Ok(self),
            MatrixRepr::Dense { rows, cols, data } => {
                let bs = other.as_slice();
                if let Some(buf) = Arc::get_mut(data) {
                    buf.reset_missing();
                    for (slot, b) in buf.data.iter_mut().zip(bs) {
                        *slot = f(slot.clone(), b);
                    }
                    Ok(self)
                } else {
                    let mut out = alloc_elements(*rows, *cols)?;
                    for (a, b) in data.data.iter().zip(bs) {
                        out.push(f(a.clone(), b));
                    }
                    Ok(Self {
                        repr: MatrixRepr::Dense {
                            rows: *rows,
                            cols: *cols,
                            data: Arc::new(DenseBuf::new_unknown(out)),
                        },
                    })
                }
            }
        }
    }

    /// A `rows × cols` matrix with every element `value` (Mata's `J(rows, cols, value)`).
    pub fn filled(rows: usize, cols: usize, value: T) -> MataResult<Self> {
        let len = checked_len(rows, cols)?;
        if len == 0 {
            return Ok(Self {
                repr: MatrixRepr::Empty { rows, cols },
            });
        }
        if rows == 1 && cols == 1 {
            return Ok(Self::scalar(value));
        }
        Ok(Self {
            repr: MatrixRepr::Dense {
                rows,
                cols,
                data: Arc::new(DenseBuf::new_unknown(alloc_filled(rows, cols, value)?)),
            },
        })
    }

    /// Fallible transpose (`0×n` becomes `n×0`). Scalars and 1D vectors transpose in O(1)
    /// without copying or allocating; 2D dense matrices use 8×8 cache blocking and fallible
    /// allocation (`r(3900)` on OOM).
    pub fn try_transpose(&self) -> MataResult<Self> {
        self.try_transpose_tracked().map(|(m, _)| m)
    }

    /// Reference unblocked fallible transpose for unit-test bit-identity checks.
    #[cfg(test)]
    pub(crate) fn try_transpose_unblocked(&self) -> MataResult<Self> {
        match &self.repr {
            MatrixRepr::Scalar(v) => Ok(Self::scalar(v.clone())),
            MatrixRepr::Empty { rows, cols } => Ok(Self {
                repr: MatrixRepr::Empty {
                    rows: *cols,
                    cols: *rows,
                },
            }),
            MatrixRepr::Dense { rows, cols, data } if *rows == 1 || *cols == 1 => Ok(Self {
                repr: MatrixRepr::Dense {
                    rows: *cols,
                    cols: *rows,
                    data: Arc::clone(data),
                },
            }),
            MatrixRepr::Dense { rows, cols, data } => {
                let (r, c) = (*rows, *cols);
                let src = &data.data;
                let state = data.missing_state();
                let mut out = alloc_elements(c, r)?;
                for col in 0..c {
                    for row in 0..r {
                        out.push(src[row * c + col].clone());
                    }
                }
                Ok(Self {
                    repr: MatrixRepr::Dense {
                        rows: c,
                        cols: r,
                        data: Arc::new(DenseBuf::new_with_state(out, state)),
                    },
                })
            }
        }
    }

    /// Fallible transpose returning `(transposed, used_blocked_opt)`.
    pub(crate) fn try_transpose_tracked(&self) -> MataResult<(Self, bool)> {
        match &self.repr {
            MatrixRepr::Scalar(v) => Ok((Self::scalar(v.clone()), false)),
            MatrixRepr::Empty { rows, cols } => Ok((
                Self {
                    repr: MatrixRepr::Empty {
                        rows: *cols,
                        cols: *rows,
                    },
                },
                false,
            )),
            MatrixRepr::Dense { rows, cols, data } if *rows == 1 || *cols == 1 => Ok((
                Self {
                    repr: MatrixRepr::Dense {
                        rows: *cols,
                        cols: *rows,
                        data: Arc::clone(data),
                    },
                },
                false,
            )),
            MatrixRepr::Dense { rows, cols, data } => {
                let (r, c) = (*rows, *cols);
                let src = &data.data;
                let state = data.missing_state();
                if r >= 8 || c >= 8 {
                    const BLOCK: usize = 8;
                    let mut out = alloc_filled(c, r, src[0].clone())?;
                    for rr in (0..r).step_by(BLOCK) {
                        let r_end = (rr + BLOCK).min(r);
                        for cc in (0..c).step_by(BLOCK) {
                            let c_end = (cc + BLOCK).min(c);
                            for col in cc..c_end {
                                let dst = &mut out[col * r + rr..col * r + r_end];
                                for (dr, slot) in dst.iter_mut().enumerate() {
                                    *slot = src[(rr + dr) * c + col].clone();
                                }
                            }
                        }
                    }
                    return Ok((
                        Self {
                            repr: MatrixRepr::Dense {
                                rows: c,
                                cols: r,
                                data: Arc::new(DenseBuf::new_with_state(out, state)),
                            },
                        },
                        true,
                    ));
                }
                let mut out = alloc_elements(c, r)?;
                for col in 0..c {
                    for row in 0..r {
                        out.push(src[row * c + col].clone());
                    }
                }
                Ok((
                    Self {
                        repr: MatrixRepr::Dense {
                            rows: c,
                            cols: r,
                            data: Arc::new(DenseBuf::new_with_state(out, state)),
                        },
                    },
                    false,
                ))
            }
        }
    }

    /// Gather a contiguous submatrix `r_start..r_end` × `c_start..c_end` (0-based, already validated).
    pub fn select_range(
        &self,
        r_start: usize,
        r_end: usize,
        c_start: usize,
        c_end: usize,
    ) -> MataResult<Self> {
        let (rows, cols) = self.shape();
        if r_start > r_end || r_end > rows {
            return Err(MataError::IndexOutOfBounds(format!(
                "row {}..{} of a {rows} x {cols} matrix",
                r_start + 1,
                r_end
            )));
        }
        if c_start > c_end || c_end > cols {
            return Err(MataError::IndexOutOfBounds(format!(
                "column {}..{} of a {rows} x {cols} matrix",
                c_start + 1,
                c_end
            )));
        }
        let nr = r_end - r_start;
        let nc = c_end - c_start;
        if nr == rows && nc == cols {
            return Ok(self.clone());
        }
        if nr == 0 || nc == 0 {
            return Ok(Self {
                repr: MatrixRepr::Empty { rows: nr, cols: nc },
            });
        }
        let src = self.as_slice();
        if nr == 1 && nc == 1 {
            return Ok(Self::scalar(src[r_start * cols + c_start].clone()));
        }
        let mut out = alloc_elements(nr, nc)?;
        if c_start == 0 && c_end == cols {
            out.extend_from_slice(&src[r_start * cols..r_end * cols]);
        } else {
            for r in r_start..r_end {
                out.extend_from_slice(&src[r * cols + c_start..r * cols + c_end]);
            }
        }
        Ok(Self::from_vec_unchecked(nr, nc, out))
    }

    /// Gather a submatrix from 0-based row and column index lists (`None` keeps every row or
    /// column; repeats are allowed). `_rc = 3301` when an index is out of range.
    pub fn select(&self, rows: Option<&[usize]>, cols: Option<&[usize]>) -> MataResult<Self> {
        let (my_rows, my_cols) = self.shape();
        if let Some(rs) = rows
            && let Some(&bad) = rs.iter().find(|&&r| r >= my_rows)
        {
            return Err(MataError::IndexOutOfBounds(format!(
                "row {} of a {my_rows} x {my_cols} matrix",
                bad + 1,
            )));
        }
        if let Some(cs) = cols
            && let Some(&bad) = cs.iter().find(|&&c| c >= my_cols)
        {
            return Err(MataError::IndexOutOfBounds(format!(
                "column {} of a {my_rows} x {my_cols} matrix",
                bad + 1,
            )));
        }
        let nr = rows.map_or(my_rows, <[usize]>::len);
        let nc = cols.map_or(my_cols, <[usize]>::len);
        if rows.is_none() && cols.is_none() {
            return Ok(self.clone());
        }
        if nr == 0 || nc == 0 {
            return Ok(Self {
                repr: MatrixRepr::Empty { rows: nr, cols: nc },
            });
        }
        let src = self.as_slice();
        if nr == 1 && nc == 1 {
            let r = rows.map_or(0, |rs| rs[0]);
            let c = cols.map_or(0, |cs| cs[0]);
            return Ok(Self::scalar(src[r * my_cols + c].clone()));
        }
        let mut data = alloc_elements(nr, nc)?;
        match (rows, cols) {
            (Some(rs), None) => {
                for &r in rs {
                    data.extend_from_slice(&src[r * my_cols..(r + 1) * my_cols]);
                }
            }
            (None, Some(cs)) => {
                for r in 0..my_rows {
                    let row_off = r * my_cols;
                    for &c in cs {
                        data.push(src[row_off + c].clone());
                    }
                }
            }
            (Some(rs), Some(cs)) => {
                for &r in rs {
                    let row_off = r * my_cols;
                    for &c in cs {
                        data.push(src[row_off + c].clone());
                    }
                }
            }
            (None, None) => unreachable!(),
        }
        Ok(Self::from_vec_unchecked(nr, nc, data))
    }
}

impl RealMatrix {
    /// Fallible transpose for `RealMatrix` with optional VM-wide bounded [`ScratchPool`]
    /// reuse (`BLOCK = 8` L1d tile, exact `MissingState` preservation).
    pub(crate) fn try_transpose_with_scratch(
        &self,
        scratch: Option<&mut crate::scratch_pool::ScratchPool>,
    ) -> MataResult<(Self, bool)> {
        match &self.repr {
            MatrixRepr::Scalar(v) => Ok((Self::scalar(*v), false)),
            MatrixRepr::Empty { rows, cols } => Ok((
                Self {
                    repr: MatrixRepr::Empty {
                        rows: *cols,
                        cols: *rows,
                    },
                },
                false,
            )),
            MatrixRepr::Dense { rows, cols, data } if *rows == 1 || *cols == 1 => Ok((
                Self {
                    repr: MatrixRepr::Dense {
                        rows: *cols,
                        cols: *rows,
                        data: Arc::clone(data),
                    },
                },
                false,
            )),
            MatrixRepr::Dense { rows, cols, data } => {
                let (r, c) = (*rows, *cols);
                let src = &data.data;
                let state = data.missing_state();
                if r >= 8 || c >= 8 {
                    const BLOCK: usize = 8;
                    let mut out = match scratch {
                        Some(pool) => pool.take_filled_reals(c, r, MataReal::ZERO)?,
                        None => alloc_filled(c, r, src[0])?,
                    };
                    for rr in (0..r).step_by(BLOCK) {
                        let r_end = (rr + BLOCK).min(r);
                        for cc in (0..c).step_by(BLOCK) {
                            let c_end = (cc + BLOCK).min(c);
                            for col in cc..c_end {
                                let dst = &mut out[col * r + rr..col * r + r_end];
                                for (dr, slot) in dst.iter_mut().enumerate() {
                                    *slot = src[(rr + dr) * c + col];
                                }
                            }
                        }
                    }
                    return Ok((
                        Self {
                            repr: MatrixRepr::Dense {
                                rows: c,
                                cols: r,
                                data: Arc::new(DenseBuf::new_with_state(out, state)),
                            },
                        },
                        true,
                    ));
                }
                let mut out = alloc_elements(c, r)?;
                for col in 0..c {
                    for row in 0..r {
                        out.push(src[row * c + col]);
                    }
                }
                Ok((
                    Self {
                        repr: MatrixRepr::Dense {
                            rows: c,
                            cols: r,
                            data: Arc::new(DenseBuf::new_with_state(out, state)),
                        },
                    },
                    false,
                ))
            }
        }
    }
}

/// Unforgeable builder for [`RealMatrix`] that tracks missingness as every cell is written,
/// stamping exact [`MissingState::None`] or [`MissingState::Any`] on [`finish`](Self::finish)
/// using fallible [`alloc_elements`] (`r(3900)` on OOM).
pub struct RealMatrixBuilder {
    rows: usize,
    cols: usize,
    expected_len: usize,
    has_missing: bool,
    scalar: Option<MataReal>,
    scalar_pushed: usize,
    data: Vec<MataReal>,
}

impl RealMatrixBuilder {
    /// Reserve row-major storage for a `rows × cols` real matrix (`r(3900)` on overflow/OOM).
    pub fn new(rows: usize, cols: usize) -> MataResult<Self> {
        let expected_len = checked_len(rows, cols)?;
        let data = if expected_len <= 1 {
            Vec::new()
        } else {
            alloc_elements(rows, cols)?
        };
        Ok(Self {
            rows,
            cols,
            expected_len,
            has_missing: false,
            scalar: None,
            scalar_pushed: 0,
            data,
        })
    }

    /// Append the next row-major cell, observing its missingness (zero heap alloc for `1×1`).
    #[inline]
    pub fn push(&mut self, cell: MataReal) {
        if cell.is_missing() {
            self.has_missing = true;
        }
        if self.expected_len <= 1 {
            self.scalar_pushed = self.scalar_pushed.saturating_add(1);
            if self.scalar_pushed == 1 {
                self.scalar = Some(cell);
            }
        } else {
            self.data.push(cell);
        }
    }

    /// Build a `rows × cols` [`RealMatrix`] in one pass via row-major closure `f(row, col)`.
    pub fn from_fn(
        rows: usize,
        cols: usize,
        mut f: impl FnMut(usize, usize) -> MataReal,
    ) -> MataResult<RealMatrix> {
        let mut builder = Self::new(rows, cols)?;
        for r in 0..rows {
            for c in 0..cols {
                builder.push(f(r, c));
            }
        }
        builder.finish()
    }

    /// Finalize the matrix, stamping exact [`MissingState::None`] or [`MissingState::Any`].
    pub fn finish(self) -> MataResult<RealMatrix> {
        let actual_len = if self.expected_len <= 1 {
            self.scalar_pushed
        } else {
            self.data.len()
        };
        if actual_len != self.expected_len {
            return Err(MataError::Conformability(format!(
                "{} x {} matrix needs {} elements, got {actual_len}",
                self.rows, self.cols, self.expected_len,
            )));
        }
        let repr = if self.rows == 0 || self.cols == 0 {
            MatrixRepr::Empty {
                rows: self.rows,
                cols: self.cols,
            }
        } else if self.rows == 1 && self.cols == 1 {
            MatrixRepr::Scalar(self.scalar.expect("1 x 1 matrix has one element"))
        } else {
            let state = if self.has_missing {
                MissingState::Any
            } else {
                MissingState::None
            };
            MatrixRepr::Dense {
                rows: self.rows,
                cols: self.cols,
                data: Arc::new(DenseBuf::new_with_state(self.data, state)),
            }
        };
        Ok(Matrix { repr })
    }
}

impl RealMatrix {
    /// Zero-copy `&[MataReal]` -> `&[f64]` view (100% safe via Miri-audited `NoUninit`).
    /// Preserves encoded missing bit patterns for SIMD scans and IEEE-754-ordered comparisons.
    #[inline(always)]
    #[must_use]
    pub(crate) fn raw_slice_as_f64(slice: &[MataReal]) -> &[f64] {
        bytemuck::cast_slice(slice)
    }

    /// Write already-canonicalized `f64` lanes into `&mut [MataReal]` with zero `unsafe`.
    /// When `dst.len() == src.len() == S::F64_LANES` is a compile-time constant, LLVM lowers
    /// this directly to a single SIMD store.
    #[inline(always)]
    pub(crate) fn write_canonical_lanes(dst: &mut [MataReal], src: &[f64]) {
        debug_assert_eq!(dst.len(), src.len());
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = MataReal::from_canonical_raw(s);
        }
    }

    /// Construct a [`RealMatrix`] from a pre-validated row-major buffer with certified
    /// `has_missing` state (`MissingState::None` or `MissingState::Any`).
    pub(crate) fn from_certified_vec(
        rows: usize,
        cols: usize,
        mut data: Vec<MataReal>,
        has_missing: bool,
    ) -> MataResult<Self> {
        let expected = checked_len(rows, cols)?;
        if data.len() != expected {
            return Err(MataError::Conformability(format!(
                "{rows} x {cols} matrix needs {expected} elements, got {}",
                data.len()
            )));
        }
        debug_assert_eq!(
            has_missing,
            data.iter().any(|x| x.is_missing()),
            "certified MissingState mismatch in RealMatrix::from_certified_vec"
        );
        let repr = if rows == 0 || cols == 0 {
            MatrixRepr::Empty { rows, cols }
        } else if rows == 1 && cols == 1 {
            MatrixRepr::Scalar(data.pop().expect("1 x 1 matrix has one element"))
        } else {
            let state = if has_missing {
                MissingState::Any
            } else {
                MissingState::None
            };
            MatrixRepr::Dense {
                rows,
                cols,
                data: Arc::new(DenseBuf::new_with_state(data, state)),
            }
        };
        Ok(Self { repr })
    }

    /// If `self` is uniquely owned (`Dense` with `Arc::strong_count == 1`, or `Scalar`), mutate
    /// its elements in place via `f` (which returns exact `has_missing`) and stamp the certified
    /// [`MissingState`]. Resets `Unknown` before invoking `f` so unwinds cannot leave stale
    /// metadata. Returns `true` if mutated in place, or `false` if shared or empty.
    #[inline]
    pub(crate) fn try_mutate_in_place_certified<F>(&mut self, f: F) -> bool
    where
        F: FnOnce(&mut [MataReal]) -> bool,
    {
        match &mut self.repr {
            MatrixRepr::Scalar(v) => {
                let has_missing = f(std::slice::from_mut(v));
                debug_assert_eq!(has_missing, v.is_missing());
                true
            }
            MatrixRepr::Empty { .. } => false,
            MatrixRepr::Dense { data, .. } => {
                let Some(buf) = Arc::get_mut(data) else {
                    return false;
                };
                buf.reset_missing();
                let has_missing = f(buf.data.as_mut_slice());
                debug_assert_eq!(
                    has_missing,
                    buf.data.iter().any(|x| x.is_missing()),
                    "certified MissingState mismatch in try_mutate_in_place_certified"
                );
                buf.set_missing_state(if has_missing {
                    MissingState::Any
                } else {
                    MissingState::None
                });
                true
            }
        }
    }

    /// If `self` is uniquely owned (`Dense` with `Arc::strong_count == 1`), unwrap and return its
    /// backing `Vec<MataReal>` for VM-wide scratch recycling (`T06a`). Shared matrices, inline
    /// scalars, and empties return `None`.
    #[inline]
    pub(crate) fn try_into_unique_vec(self) -> Option<Vec<MataReal>> {
        match self.repr {
            MatrixRepr::Dense { data, .. } => Arc::try_unwrap(data).ok().map(|buf| buf.data),
            MatrixRepr::Scalar(_) | MatrixRepr::Empty { .. } => None,
        }
    }

    /// Cached [`MissingState`] (exact for scalars and empties; cached or [`MissingState::Unknown`]
    /// for dense storage).
    #[inline]
    #[must_use]
    pub fn missing_state(&self) -> MissingState {
        match &self.repr {
            MatrixRepr::Scalar(v) => {
                if v.is_missing() {
                    MissingState::Any
                } else {
                    MissingState::None
                }
            }
            MatrixRepr::Empty { .. } => MissingState::None,
            MatrixRepr::Dense { data, .. } => data.missing_state(),
        }
    }

    /// Says that the cells changed since [`Self::missing_state`] was `before`, but that no missing
    /// value came.
    pub(crate) fn keep_missing_state(&self, before: MissingState) {
        if before == MissingState::None
            && let MatrixRepr::Dense { data, .. } = &self.repr
        {
            data.set_missing_state(before);
        }
    }

    /// Whether any cell is missing, memoized in `DenseBuf::missing` (`Ordering::Relaxed`).
    ///
    /// On [`MissingState::Unknown`], scans via `pulp` SIMD (`abs(x) <= MAX_MATA_DOUBLE`).
    /// In debug builds, every cached `None`/`Any` read cross-checks the underlying slice so any
    /// missed invalidation fails loudly.
    #[inline]
    #[must_use]
    pub fn has_missing(&self) -> bool {
        match &self.repr {
            MatrixRepr::Scalar(v) => v.is_missing(),
            MatrixRepr::Empty { .. } => false,
            MatrixRepr::Dense { data, .. } => {
                #[cfg(debug_assertions)]
                fn scalar_scan(slice: &[MataReal]) -> bool {
                    !slice
                        .iter()
                        .all(|x| x.to_stata_double().abs() <= MAX_MATA_DOUBLE)
                }
                match data.missing_state() {
                    MissingState::None => {
                        #[cfg(debug_assertions)]
                        debug_assert!(
                            !scalar_scan(&data.data),
                            "stale MissingState::None on RealMatrix containing missing value"
                        );
                        false
                    }
                    MissingState::Any => {
                        #[cfg(debug_assertions)]
                        debug_assert!(
                            scalar_scan(&data.data),
                            "stale MissingState::Any on missing-free RealMatrix"
                        );
                        true
                    }
                    MissingState::Unknown => {
                        let any = crate::simd_kernels::slice_has_missing(&data.data);
                        #[cfg(debug_assertions)]
                        debug_assert_eq!(
                            any,
                            scalar_scan(&data.data),
                            "SIMD slice_has_missing disagreed with scalar scan"
                        );
                        data.set_missing_state(if any {
                            MissingState::Any
                        } else {
                            MissingState::None
                        });
                        any
                    }
                }
            }
        }
    }

    /// Zero-copy `&[f64]` view of row-major elements when `!self.has_missing()`, or `None` if
    /// any element is missing. 100% safe via `bytemuck::cast_slice`.
    #[inline]
    #[must_use]
    pub fn as_finite_f64_slice(&self) -> Option<&[f64]> {
        if self.has_missing() {
            return None;
        }
        Some(bytemuck::cast_slice(self.as_slice()))
    }

    /// Replace a real cell at 0-based `(row, col)` with fallible CoW detachment (`r(3900)` on
    /// OOM) while preserving [`MissingState::None`] on finite writes, transitioning to
    /// [`MissingState::Any`] on missing writes, and resetting [`MissingState::Any`] to
    /// [`MissingState::Unknown`] on finite writes (since the last missing cell may have been
    /// overwritten).
    pub fn set_real(&mut self, row: usize, col: usize, value: MataReal) -> MataResult<()> {
        let (rows, cols) = self.shape();
        if row >= rows || col >= cols {
            return Err(MataError::IndexOutOfBounds(format!(
                "[{}, {}] of a {rows} x {cols} matrix",
                row + 1,
                col + 1
            )));
        }
        match &mut self.repr {
            MatrixRepr::Scalar(v) => {
                *v = value;
                Ok(())
            }
            MatrixRepr::Empty { .. } => unreachable!("bounds checked above"),
            MatrixRepr::Dense { rows, cols, data } => {
                if Arc::get_mut(data).is_none() {
                    let cloned = data.try_clone(*rows, *cols)?;
                    *data = Arc::new(cloned);
                }
                let buf = Arc::get_mut(data).expect("uniquely owned after try_clone");
                let prev = buf.missing_state();
                buf.data[row * *cols + col] = value;
                if value.is_missing() {
                    buf.set_missing_state(MissingState::Any);
                } else if prev == MissingState::Any {
                    buf.reset_missing();
                }
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Pointers, structs, associative arrays
// ---------------------------------------------------------------------------------------------

/// Boxed payload of [`MataPointer::Path`] so `MataPointer` stays <= 24 bytes.
///
/// `epoch` distinguishes distinct pointer lifetimes at the same `(slot, path)` after container
/// replacement detaches an earlier pointer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PointerPath {
    pub slot: VarSlotId,
    pub path: Vec<PathStep>,
    pub epoch: u64,
}

/// One Mata pointer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum MataPointer {
    /// `NULL`.
    #[default]
    Null,
    /// `&x`: the variable slot holding `x` (dereferenced through [`SlotStore::deref`]).
    Slot(VarSlotId),
    /// `&f()`: a pointer to the named function.
    Function(Arc<str>),
    /// A pointer into a variable: a member of a struct or class instance (`&s.M`, `&this`
    /// inside a method, `&(arr[3])` for an element of a struct vector), reached from the
    /// variable in `slot` along `path`. Shared via `Arc` so cloning pointer matrices (`J(r, c, p)`,
    /// CoW detachment) performs zero per-cell heap allocations.
    Path(Arc<PointerPath>),
}

/// One step of a [`MataPointer::Path`]: a struct or class member, or one element (0-based
/// row-major linear index) of a struct or class matrix.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PathStep {
    Field(Arc<str>),
    Elem(usize),
}

impl MataPointer {
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[must_use]
    pub fn function(name: impl Into<Arc<str>>) -> Self {
        Self::Function(name.into())
    }
}

/// One resolved link in a class instance's creation-time inheritance chain (most-derived first).
#[derive(Debug, Clone)]
pub struct ClassChainLink {
    /// Defining `.ado` scope of this class (`None` for global or built-in classes).
    pub scope: Option<Arc<str>>,
    /// Interned class name (`def.name.name`).
    pub name: Arc<str>,
    /// Class definition resolved at construction time.
    pub def: Arc<crate::ast::ClassDef>,
}

/// Shared immutable schema for instances of a Mata `struct` or `class` definition.
///
/// Storing the layout directly inside an [`Arc`] (rather than a process- or VM-global integer
/// `shape_id`) prevents collisions across `mata clear`, `restore_definitions`, and `MataVm::Clone`.
#[derive(Debug, Clone)]
pub struct StructLayout {
    type_name: Arc<str>,
    field_names: Vec<String>,
    /// Whether instances are `class` instances (`eltype()` is `"class"`) rather than `struct`.
    class: bool,
    /// Defining `.ado` scope for an `.ado`-private `class` (`None` for global classes and structs).
    class_scope: Option<Arc<str>>,
    /// Resolved creation-time inheritance chain (most-derived first; empty for structs).
    class_chain: Arc<[ClassChainLink]>,
}

impl PartialEq for StructLayout {
    fn eq(&self, other: &Self) -> bool {
        self.type_name == other.type_name
            && self.field_names == other.field_names
            && self.class == other.class
            && self.class_scope == other.class_scope
            && self.class_chain.len() == other.class_chain.len()
            && self
                .class_chain
                .iter()
                .zip(other.class_chain.iter())
                .all(|(a, b)| a.scope == b.scope && a.name == b.name)
    }
}

impl Eq for StructLayout {}

impl StructLayout {
    /// Build a validated shared layout (`_rc = 3000` for a duplicate member name).
    pub fn new(
        type_name: impl Into<String>,
        field_names: Vec<String>,
        class: bool,
    ) -> MataResult<Arc<Self>> {
        Self::new_with_scope(type_name, field_names, class, None, Arc::from([]))
    }

    /// Build a validated shared class layout tagged with its defining `.ado` scope (`None` for
    /// global classes) and creation-time inheritance chain.
    pub fn new_scoped_class(
        type_name: impl Into<String>,
        field_names: Vec<String>,
        class_scope: Option<Arc<str>>,
        class_chain: Arc<[ClassChainLink]>,
    ) -> MataResult<Arc<Self>> {
        Self::new_with_scope(type_name, field_names, true, class_scope, class_chain)
    }

    fn new_with_scope(
        type_name: impl Into<String>,
        field_names: Vec<String>,
        class: bool,
        class_scope: Option<Arc<str>>,
        class_chain: Arc<[ClassChainLink]>,
    ) -> MataResult<Arc<Self>> {
        let type_name: Arc<str> = Arc::from(type_name.into());
        for (i, name) in field_names.iter().enumerate() {
            if field_names[..i].iter().any(|earlier| earlier == name) {
                return Err(MataError::Syntax(format!(
                    "struct {type_name}: member {name} declared twice"
                )));
            }
        }
        Ok(Arc::new(Self {
            type_name,
            field_names,
            class,
            class_scope,
            class_chain,
        }))
    }

    #[must_use]
    pub fn type_name(&self) -> &str {
        &self.type_name
    }

    #[must_use]
    pub fn type_name_arc(&self) -> &Arc<str> {
        &self.type_name
    }

    #[must_use]
    pub fn field_names(&self) -> &[String] {
        &self.field_names
    }

    #[must_use]
    pub const fn is_class(&self) -> bool {
        self.class
    }

    /// Defining `.ado` scope for an `.ado`-private class (`None` for global classes and structs).
    #[must_use]
    pub fn class_scope(&self) -> Option<&str> {
        self.class_scope.as_deref()
    }

    #[must_use]
    pub fn class_scope_arc(&self) -> Option<&Arc<str>> {
        self.class_scope.as_ref()
    }

    /// Creation-time inheritance chain (most-derived first; empty for structs).
    #[must_use]
    pub fn class_chain(&self) -> &[ClassChainLink] {
        &self.class_chain
    }

    #[must_use]
    pub fn class_chain_arc(&self) -> &Arc<[ClassChainLink]> {
        &self.class_chain
    }

    #[inline]
    #[must_use]
    pub fn field_index(&self, name: &str) -> Option<usize> {
        self.field_names.iter().position(|n| n == name)
    }
}

#[derive(Debug, Clone)]
struct MataStructInner {
    layout: Arc<StructLayout>,
    values: Vec<MataValue>,
}

impl PartialEq for MataStructInner {
    fn eq(&self, other: &Self) -> bool {
        // Always compare value-semantically (NEVER `Arc::ptr_eq`), so two instances built from
        // distinct `Arc<StructLayout>` allocations with identical schema and values compare equal.
        self.layout.type_name == other.layout.type_name
            && self.layout.class == other.layout.class
            && self.layout.class_scope == other.layout.class_scope
            && self.layout.field_names == other.layout.field_names
            && self.values == other.values
    }
}

/// One instance of a Mata `struct` (or the data members of a `class` instance): its shared
/// [`StructLayout`] and its member values in declaration order. Members hold values, so
/// assignment copies the whole instance (copy-on-write via `Arc`); reference semantics come
/// from pointers or from passing the slot holding the instance.
#[derive(Debug, Clone)]
pub struct MataStruct {
    inner: Arc<MataStructInner>,
}

impl PartialEq for MataStruct {
    fn eq(&self, other: &Self) -> bool {
        *self.inner == *other.inner
    }
}

impl MataStruct {
    /// Construct an instance from a pre-validated shared [`StructLayout`] and member values in
    /// declaration order (`_rc = 3200` if `values.len() != layout.field_names.len()`).
    pub fn from_layout(layout: Arc<StructLayout>, values: Vec<MataValue>) -> MataResult<Self> {
        if layout.field_names.len() != values.len() {
            return Err(MataError::Conformability(format!(
                "{} layout expects {} fields, got {}",
                layout.type_name,
                layout.field_names.len(),
                values.len(),
            )));
        }
        Ok(Self {
            inner: Arc::new(MataStructInner { layout, values }),
        })
    }

    /// An instance of `type_name` with the given members (`_rc = 3000` for a duplicate member
    /// name).
    pub fn new(type_name: impl Into<String>, fields: Vec<(String, MataValue)>) -> MataResult<Self> {
        let mut field_names = Vec::with_capacity(fields.len());
        let mut values = Vec::with_capacity(fields.len());
        for (name, val) in fields {
            field_names.push(name);
            values.push(val);
        }
        let layout = StructLayout::new(type_name, field_names, false)?;
        Self::from_layout(layout, values)
    }

    /// A class instance: `type_name` is its (most derived) class and `fields` its non-static
    /// member variables, the root ancestor's first.
    pub fn new_class(
        type_name: impl Into<String>,
        fields: Vec<(String, MataValue)>,
    ) -> MataResult<Self> {
        Self::new_scoped_class(type_name, fields, None, Arc::from([]))
    }

    /// A class instance tagged with its defining `.ado` scope (`None` for global classes) and
    /// creation-time inheritance chain.
    pub fn new_scoped_class(
        type_name: impl Into<String>,
        fields: Vec<(String, MataValue)>,
        class_scope: Option<Arc<str>>,
        class_chain: Arc<[ClassChainLink]>,
    ) -> MataResult<Self> {
        let mut field_names = Vec::with_capacity(fields.len());
        let mut values = Vec::with_capacity(fields.len());
        for (name, val) in fields {
            field_names.push(name);
            values.push(val);
        }
        let layout =
            StructLayout::new_scoped_class(type_name, field_names, class_scope, class_chain)?;
        Self::from_layout(layout, values)
    }

    /// Another instance, whose members begin with the values of this one.
    pub(crate) fn another(&self) -> MataResult<Self> {
        let mut values = alloc_elements(1, self.inner.values.len())?;
        values.extend_from_slice(&self.inner.values);
        Self::from_layout(Arc::clone(&self.inner.layout), values)
    }

    /// Whether this is an object of a class, or has one.
    pub(crate) fn has_objects(&self) -> bool {
        let in_member = |value: &MataValue| match value {
            MataValue::Struct(m) => m.as_slice().iter().any(Self::has_objects),
            _ => false,
        };
        self.is_class() || self.inner.values.iter().any(in_member)
    }

    #[must_use]
    pub fn layout(&self) -> &Arc<StructLayout> {
        &self.inner.layout
    }

    #[must_use]
    pub fn type_name(&self) -> &str {
        &self.inner.layout.type_name
    }

    #[must_use]
    pub fn type_name_arc(&self) -> &Arc<str> {
        self.inner.layout.type_name_arc()
    }

    /// Whether this is a class instance (else a struct instance).
    #[must_use]
    pub fn is_class(&self) -> bool {
        self.inner.layout.class
    }

    /// Defining `.ado` scope for an `.ado`-private class instance (`None` for global classes and
    /// structs).
    #[must_use]
    pub fn class_scope(&self) -> Option<&str> {
        self.inner.layout.class_scope()
    }

    #[must_use]
    pub fn class_scope_arc(&self) -> Option<&Arc<str>> {
        self.inner.layout.class_scope_arc()
    }

    /// Creation-time inheritance chain (most-derived first; empty for structs).
    #[must_use]
    pub fn class_chain(&self) -> &[ClassChainLink] {
        self.inner.layout.class_chain()
    }

    #[must_use]
    pub fn class_chain_arc(&self) -> &Arc<[ClassChainLink]> {
        self.inner.layout.class_chain_arc()
    }

    /// Member names in declaration order.
    #[must_use]
    pub fn field_names(&self) -> &[String] {
        &self.inner.layout.field_names
    }

    /// Member values in declaration order.
    #[must_use]
    pub fn field_values(&self) -> &[MataValue] {
        &self.inner.values
    }

    /// Members as `(name, value)` pairs in declaration order.
    pub fn fields(&self) -> impl Iterator<Item = (&str, &MataValue)> {
        self.inner
            .layout
            .field_names
            .iter()
            .map(String::as_str)
            .zip(self.inner.values.iter())
    }

    #[inline]
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&MataValue> {
        let idx = self.inner.layout.field_index(name)?;
        self.inner.values.get(idx)
    }

    #[inline]
    pub fn field_mut(&mut self, name: &str) -> Option<&mut MataValue> {
        let idx = self.inner.layout.field_index(name)?;
        Arc::make_mut(&mut self.inner).values.get_mut(idx)
    }

    /// Fallibly borrow member `name` mutably, detaching a shared CoW instance via `alloc_elements`
    /// so OOM returns `r(3900)` instead of aborting.
    pub fn try_field_mut(&mut self, name: &str) -> MataResult<Option<&mut MataValue>> {
        let Some(idx) = self.inner.layout.field_index(name) else {
            return Ok(None);
        };
        self.try_field_mut_by_index(idx)
    }

    /// Fallibly borrow member at layout position `idx` mutably, detaching a shared CoW instance
    /// via `alloc_elements` so OOM returns `r(3900)` instead of aborting.
    pub fn try_field_mut_by_index(&mut self, idx: usize) -> MataResult<Option<&mut MataValue>> {
        if idx >= self.inner.values.len() {
            return Ok(None);
        }
        if Arc::strong_count(&self.inner) > 1 {
            let mut values = alloc_elements(1, self.inner.values.len())?;
            values.extend(self.inner.values.iter().cloned());
            self.inner = Arc::new(MataStructInner {
                layout: Arc::clone(&self.inner.layout),
                values,
            });
        }
        Ok(Arc::get_mut(&mut self.inner)
            .expect("uniquely owned MataStructInner")
            .values
            .get_mut(idx))
    }

    /// Member `name`, if nobody else holds this instance. Never copies.
    pub(crate) fn unshared_field_mut(&mut self, name: &str) -> Option<&mut MataValue> {
        let idx = self.inner.layout.field_index(name)?;
        self.unshared_field_mut_by_index(idx)
    }

    /// The member at layout position `idx`, if nobody else holds this instance. Never copies.
    pub(crate) fn unshared_field_mut_by_index(&mut self, idx: usize) -> Option<&mut MataValue> {
        Arc::get_mut(&mut self.inner)?.values.get_mut(idx)
    }

    /// Where this instance is stored.
    pub(crate) fn place(&self) -> impl Hash {
        Arc::as_ptr(&self.inner)
    }

    /// Whether two struct handles point to the exact same backing `Arc<MataStructInner>`.
    #[inline]
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Fallibly detach this handle onto a freshly allocated `Arc<MataStructInner>` shell if
    /// shared (`Arc::strong_count > 1`), preserving CoW sharing on non-struct field payloads.
    pub fn try_detach_shell(&mut self) -> MataResult<()> {
        if Arc::strong_count(&self.inner) > 1 {
            let mut values = alloc_elements(1, self.inner.values.len())?;
            values.extend(self.inner.values.iter().cloned());
            self.inner = Arc::new(MataStructInner {
                layout: Arc::clone(&self.inner.layout),
                values,
            });
        }
        Ok(())
    }
}

impl Matrix<MataStruct> {
    /// Whether two struct matrices share the exact same backing storage (`Arc::ptr_eq`), used to
    /// distinguish same-object self-assignment (`b = b`, `b = idf(b)`, `b = setf(b, 5)`) from
    /// replacement (`b = c`, `b = S()`, `b = copyf(b)`) for member-pointer detachment.
    #[inline]
    #[must_use]
    pub fn same_struct_storage(&self, other: &Self) -> bool {
        match (&self.repr, &other.repr) {
            (MatrixRepr::Scalar(a), MatrixRepr::Scalar(b)) => a.ptr_eq(b),
            (
                MatrixRepr::Dense {
                    rows: r1,
                    cols: c1,
                    data: d1,
                },
                MatrixRepr::Dense {
                    rows: r2,
                    cols: c2,
                    data: d2,
                },
            ) => r1 == r2 && c1 == c2 && Arc::ptr_eq(d1, d2),
            _ => false,
        }
    }

    /// Fallibly detach the outer `MatrixData` / scalar `MataStructInner` shell (and nested struct
    /// shells up to `nested_depth`) ONLY when shared (`Arc::strong_count > 1`) so copies stored
    /// into distinct variables/fields receive distinct object identity while keeping non-struct
    /// payloads and freshly-constructed struct-array prototypes shared via CoW.
    pub fn try_detach_struct_shell(&mut self, nested_depth: usize) -> MataResult<()> {
        match &mut self.repr {
            MatrixRepr::Scalar(s) => {
                if Arc::strong_count(&s.inner) > 1 {
                    s.try_detach_shell()?;
                    if nested_depth > 0
                        && let Some(inner) = Arc::get_mut(&mut s.inner)
                    {
                        for fv in &mut inner.values {
                            if let MataValue::Struct(m) = fv {
                                m.try_detach_struct_shell(nested_depth - 1)?;
                            }
                        }
                    }
                }
            }
            MatrixRepr::Dense { data, .. } => {
                if Arc::strong_count(data) > 1 {
                    let mut cloned = alloc_elements(1, data.data.len())?;
                    cloned.extend(data.data.iter().cloned());
                    if nested_depth >= 2 {
                        for s in &mut cloned {
                            s.try_detach_shell()?;
                            if nested_depth >= 4
                                && let Some(si) = Arc::get_mut(&mut s.inner)
                            {
                                for fv in &mut si.values {
                                    if let MataValue::Struct(m) = fv {
                                        m.try_detach_struct_shell(nested_depth - 2)?;
                                    }
                                }
                            }
                        }
                    }
                    *data = Arc::new(DenseBuf::new_unknown(cloned));
                }
            }
            MatrixRepr::Empty { .. } => {}
        }
        Ok(())
    }
}

/// Element type of an associative array's keys (`asarray_create(keytype, keydim)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssocKeyType {
    Real,
    String,
    Complex,
    Pointer,
}

impl AssocKeyType {
    /// Parse Mata's `keytype` argument (`"real"`, `"string"`, `"complex"`, `"pointer"`).
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "real" => Some(Self::Real),
            "string" => Some(Self::String),
            "complex" => Some(Self::Complex),
            "pointer" => Some(Self::Pointer),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::String => "string",
            Self::Complex => "complex",
            Self::Pointer => "pointer",
        }
    }
}

/// One element of an associative-array key. Reals compare by value (`0` and `-0` are the
/// same key; each missing code is its own key).
#[derive(Debug, Clone)]
pub enum AssocKeyAtom {
    Real(MataReal),
    String(MataString),
    Complex(MataComplex),
    Pointer(MataPointer),
}

/// Hash/equality bits of a real key element (`-0` folds onto `0`).
fn real_key_bits(value: MataReal) -> u64 {
    let raw = value.to_stata_double();
    if raw == 0.0 { 0 } else { raw.to_bits() }
}

impl AssocKeyAtom {
    #[must_use]
    pub const fn key_type(&self) -> AssocKeyType {
        match self {
            Self::Real(_) => AssocKeyType::Real,
            Self::String(_) => AssocKeyType::String,
            Self::Complex(_) => AssocKeyType::Complex,
            Self::Pointer(_) => AssocKeyType::Pointer,
        }
    }
}

impl PartialEq for AssocKeyAtom {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => real_key_bits(*a) == real_key_bits(*b),
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Complex(a), Self::Complex(b)) => {
                real_key_bits(a.re) == real_key_bits(b.re)
                    && real_key_bits(a.im) == real_key_bits(b.im)
            }
            (Self::Pointer(a), Self::Pointer(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for AssocKeyAtom {}

impl Hash for AssocKeyAtom {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Real(v) => real_key_bits(*v).hash(state),
            Self::String(s) => s.hash(state),
            Self::Complex(c) => {
                real_key_bits(c.re).hash(state);
                real_key_bits(c.im).hash(state);
            }
            Self::Pointer(p) => p.hash(state),
        }
    }
}

/// An associative-array key: `keydim` atoms of the array's key type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AssocKey(Vec<AssocKeyAtom>);

impl AssocKey {
    #[must_use]
    pub fn new(atoms: Vec<AssocKeyAtom>) -> Self {
        Self(atoms)
    }

    #[must_use]
    pub fn atoms(&self) -> &[AssocKeyAtom] {
        &self.0
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<&str> for AssocKey {
    fn from(key: &str) -> Self {
        Self(vec![AssocKeyAtom::String(MataString::from(key))])
    }
}

impl From<MataReal> for AssocKey {
    fn from(key: MataReal) -> Self {
        Self(vec![AssocKeyAtom::Real(key)])
    }
}

/// A Mata associative array (`asarray_create()` and `class AssociativeArray`): keys of one key
/// type and dimension, values of any type, a not-found value, and O(1) insert/lookup/remove
/// (dense key storage updated via swap-remove).
#[derive(Debug, Clone)]
pub struct AssocArray {
    key_type: AssocKeyType,
    key_dim: usize,
    not_found: Box<MataValue>,
    order: Vec<AssocKey>,
    entries: HashMap<AssocKey, (usize, MataValue)>,
}

impl PartialEq for AssocArray {
    fn eq(&self, other: &Self) -> bool {
        self.key_type == other.key_type
            && self.key_dim == other.key_dim
            && self.not_found == other.not_found
            && self.entries.len() == other.entries.len()
            && self
                .entries
                .iter()
                .all(|(k, (_, v))| other.entries.get(k).is_some_and(|(_, ov)| v == ov))
    }
}

impl AssocArray {
    /// An empty array (`_rc = 3300` when `key_dim` is zero). The not-found value starts as the
    /// `0×0` real matrix.
    pub fn new(key_type: AssocKeyType, key_dim: usize) -> MataResult<Self> {
        if key_dim == 0 {
            return Err(MataError::runtime(
                3300,
                "asarray key dimension must be at least 1",
            ));
        }
        Ok(Self {
            key_type,
            key_dim,
            not_found: Box::default(),
            order: Vec::new(),
            entries: HashMap::new(),
        })
    }

    #[must_use]
    pub const fn key_type(&self) -> AssocKeyType {
        self.key_type
    }

    #[must_use]
    pub const fn key_dim(&self) -> usize {
        self.key_dim
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Value returned for an absent key (`asarray_notfound()`).
    #[must_use]
    pub fn not_found(&self) -> &MataValue {
        &self.not_found
    }

    pub fn set_not_found(&mut self, value: MataValue) {
        *self.not_found = value;
    }

    fn check_key(&self, key: &AssocKey) -> MataResult<()> {
        if key.len() != self.key_dim {
            return Err(MataError::Conformability(format!(
                "asarray key has {} elements, expected {}",
                key.len(),
                self.key_dim
            )));
        }
        if let Some(atom) = key.atoms().iter().find(|a| a.key_type() != self.key_type) {
            return Err(MataError::type_mismatch(format!(
                "asarray key element is {}, expected {}",
                atom.key_type().as_str(),
                self.key_type.as_str()
            )));
        }
        Ok(())
    }

    /// Insert or overwrite `key` (an overwritten key keeps its slot position), returning the
    /// previous value.
    pub fn insert(&mut self, key: AssocKey, value: MataValue) -> MataResult<Option<MataValue>> {
        self.check_key(&key)?;
        if let Some((_, existing)) = self.entries.get_mut(&key) {
            return Ok(Some(std::mem::replace(existing, value)));
        }
        let idx = self.order.len();
        self.order.push(key.clone());
        self.entries.insert(key, (idx, value));
        Ok(None)
    }

    /// The value stored under `key`, if any.
    pub fn get(&self, key: &AssocKey) -> MataResult<Option<&MataValue>> {
        self.check_key(key)?;
        Ok(self.entries.get(key).map(|(_, v)| v))
    }

    /// The value stored under `key`, or the not-found value (`asarray(A, key)`).
    pub fn get_or_not_found(&self, key: &AssocKey) -> MataResult<&MataValue> {
        Ok(self.get(key)?.unwrap_or(&self.not_found))
    }

    pub fn contains(&self, key: &AssocKey) -> MataResult<bool> {
        self.check_key(key)?;
        Ok(self.entries.contains_key(key))
    }

    /// Remove `key` in O(1) time via swap-remove, returning its value.
    pub fn remove(&mut self, key: &AssocKey) -> MataResult<Option<MataValue>> {
        self.check_key(key)?;
        let Some((idx, removed)) = self.entries.remove(key) else {
            return Ok(None);
        };
        self.order.swap_remove(idx);
        if let Some(moved_key) = self.order.get(idx)
            && let Some((slot_idx, _)) = self.entries.get_mut(moved_key)
        {
            *slot_idx = idx;
        }
        Ok(Some(removed))
    }

    /// Remove all entries while keeping `key_type`, `key_dim`, and `not_found`.
    pub fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }

    /// Keys in dense storage order.
    #[must_use]
    pub fn keys(&self) -> &[AssocKey] {
        &self.order
    }

    /// Key at 0-based position `idx`, if in range.
    #[must_use]
    pub fn key_at(&self, idx: usize) -> Option<&AssocKey> {
        self.order.get(idx)
    }

    /// Value at 0-based position `idx`, if in range.
    #[must_use]
    pub fn value_at(&self, idx: usize) -> Option<&MataValue> {
        self.order
            .get(idx)
            .and_then(|k| self.entries.get(k))
            .map(|(_, v)| v)
    }

    /// `(key, value)` pairs in dense storage order.
    pub fn iter(&self) -> impl Iterator<Item = (&AssocKey, &MataValue)> {
        self.order.iter().map(|k| (k, &self.entries[k].1))
    }
}

// ---------------------------------------------------------------------------------------------
// Dataset views
// ---------------------------------------------------------------------------------------------

/// Element type a view exposes: `st_view` (numeric variables) or `st_sview` (string
/// variables).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewKind {
    Numeric,
    String,
}

/// The observations a view maps to, fixed when the view is created.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewRows {
    /// Every observation `0..n` of the dataset as it was when the view was created (`.`).
    All(usize),
    /// The contiguous observations `first..first + len` (0-based), from a scalar or a single
    /// `(a, b)` range without a `selectvar`. `st_viewobs()` reports it as the `1 x 2` range.
    Range { first: usize, len: usize },
    /// 0-based observation indices in view-row order (repeats allowed).
    Selected(Vec<usize>),
}

impl ViewRows {
    /// Number of view rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Range { len, .. } => *len,
            Self::Selected(rows) => rows.len(),
        }
    }

    /// One past the largest dataset observation (0-based) the view maps, or 0 when it maps
    /// none: the view is in range while this is at most the number of observations.
    #[must_use]
    pub fn obs_extent(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Range { first, len } => {
                if *len == 0 {
                    0
                } else {
                    first.saturating_add(*len)
                }
            }
            Self::Selected(rows) => rows.iter().max().map_or(0, |m| m.saturating_add(1)),
        }
    }

    /// The `(first, last)` 1-based range of a contiguous view (`st_viewobs()` reports it as a
    /// `1 x 2` row vector), or `None` for an observation list.
    #[must_use]
    pub fn as_range(&self) -> Option<(usize, usize)> {
        match self {
            Self::All(n) => Some((1, *n)),
            Self::Range { first, len } => Some((first + 1, first + len)),
            Self::Selected(_) => None,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Dataset observation (0-based) behind view row `row` (0-based).
    #[must_use]
    pub fn obs_index(&self, row: usize) -> Option<usize> {
        match self {
            Self::All(n) => (row < *n).then_some(row),
            Self::Range { first, len } => (row < *len).then_some(first + row),
            Self::Selected(rows) => rows.get(row).copied(),
        }
    }
}

/// One factor or continuous component inside a virtual (`fv`/`ts`) view column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewVirtualAtom {
    /// 0-based dataset variable index bound at `st_view()` time (survives `rename`).
    pub var_index: usize,
    /// Canonical time-series operator prefix (`"L"`, `"L2"`, `"LD"`, ...), or `None`.
    pub ts_op: Option<String>,
    /// Factor level to match (`Some(level)`), or continuous component (`None`).
    pub level: Option<i64>,
}

/// Live evaluation recipe for a virtual (`fv`/`ts`) view column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewVirtualCol {
    pub atoms: Vec<ViewVirtualAtom>,
    /// Omitted / base-only term: evaluates to `0.0` where all atoms are non-missing and `.`
    /// where any atom is missing.
    pub omitted: bool,
}

/// A dataset view: a lightweight handle recording the variable and observation indices, kind,
/// and optional virtual-column (`fv`/`ts`) recipes. As in Stata 19.5, views are index-based:
/// they survive dataset changes (`st_addvar`, `st_addobs`, `sort`, `rename`, `recast`, `drop`,
/// `order`, `preserve`/`restore`, ...) and report `r(3212)`/`r(3213)`/`r(3214)` on cell read or
/// write only when a referenced variable or observation index is out of bounds. Views created
/// with any virtual (`fv`/`ts`) column are read-only (`r(3206)` on write, inherited by subviews).
///
/// [`is_valid_for`](Self::is_valid_for) / [`ensure_valid`](Self::ensure_valid) remain available
/// for non-kernel hosts that opt into strict structural-revision invalidation (`r(3498)`).
///
/// In Mata terms: `V[., .] = X` is a [`crate::MataHost::view_write`], `Y = V` is a
/// [`crate::MataHost::view_read`] that materialises a copy, and `V = X` rebinds the variable's
/// slot to a new value without touching the dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ViewHandleInner {
    frame_name: String,
    col_indices: Vec<usize>,
    col_names: Vec<String>,
    /// Present only when at least one column is virtual (`fv`/`ts`); `None` on plain views.
    col_virtual: Option<Vec<Option<ViewVirtualCol>>>,
    /// `true` iff the root view contained any virtual (`fv`/`ts`) column (inherited by subviews).
    read_only: bool,
    rows: ViewRows,
    /// [`ViewRows::obs_extent`] of `rows`: every read and write asks for it.
    obs_extent: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewHandle {
    structural_revision: u64,
    kind: ViewKind,
    inner: Arc<ViewHandleInner>,
}

impl ViewHandle {
    /// A plain (writable) view of the variables `col_indices` (0-based dataset indices, repeats
    /// allowed) named `col_names`, over `rows`, stamped with `structural_revision` (`_rc = 3200`
    /// when the index and name lists differ in length).
    pub fn new(
        structural_revision: u64,
        kind: ViewKind,
        col_indices: Vec<usize>,
        col_names: Vec<String>,
        rows: ViewRows,
    ) -> MataResult<Self> {
        if col_indices.len() != col_names.len() {
            return Err(MataError::Conformability(format!(
                "view has {} column indices but {} column names",
                col_indices.len(),
                col_names.len()
            )));
        }
        Ok(Self {
            structural_revision,
            kind,
            inner: Arc::new(ViewHandleInner {
                frame_name: "default".to_string(),
                col_indices,
                col_names,
                col_virtual: None,
                read_only: false,
                obs_extent: rows.obs_extent(),
                rows,
            }),
        })
    }

    /// A view bound to Stata data frame `frame_name` that may include virtual (`fv`/`ts`) columns.
    /// If any element of `col_virtual` is `Some(_)`, the view (and every subview created from it)
    /// is marked `read_only = true` (`r(3206)` on write), matching Stata 19.5.
    pub fn new_in_frame(
        structural_revision: u64,
        kind: ViewKind,
        frame_name: String,
        col_indices: Vec<usize>,
        col_names: Vec<String>,
        col_virtual: Vec<Option<ViewVirtualCol>>,
        rows: ViewRows,
    ) -> MataResult<Self> {
        if col_indices.len() != col_names.len() || col_indices.len() != col_virtual.len() {
            return Err(MataError::Conformability(format!(
                "view has {} column indices, {} column names, {} virtual descriptors",
                col_indices.len(),
                col_names.len(),
                col_virtual.len()
            )));
        }
        let read_only = col_virtual.iter().any(Option::is_some);
        Ok(Self {
            structural_revision,
            kind,
            inner: Arc::new(ViewHandleInner {
                frame_name,
                col_indices,
                col_names,
                col_virtual: read_only.then_some(col_virtual),
                read_only,
                obs_extent: rows.obs_extent(),
                rows,
            }),
        })
    }

    /// Name of the Stata data frame this view is bound to (inherited by subviews).
    #[must_use]
    pub fn frame_name(&self) -> &str {
        &self.inner.frame_name
    }

    /// Structural revision of the dataset when the view was created.
    #[must_use]
    pub const fn structural_revision(&self) -> u64 {
        self.structural_revision
    }

    #[must_use]
    pub const fn kind(&self) -> ViewKind {
        self.kind
    }

    /// `true` if this view (or an ancestor view it was sliced from) included any virtual
    /// (`fv`/`ts`) column, making every write `r(3206)`.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.inner.read_only
    }

    /// Virtual-column evaluation recipe for view column `col`, or `None` for a plain column.
    #[must_use]
    pub fn virtual_col(&self, col: usize) -> Option<&ViewVirtualCol> {
        self.inner
            .col_virtual
            .as_ref()
            .and_then(|v| v.get(col))
            .and_then(Option::as_ref)
    }

    /// Whether view column `col` is a virtual (`fv`/`ts`) column.
    #[must_use]
    pub fn is_col_virtual(&self, col: usize) -> bool {
        self.virtual_col(col).is_some()
    }

    /// 1-based Stata variable number reported by `st_viewvars()` for view column `col`, or
    /// `None` (`.` in Mata) for a virtual (`fv`/`ts`) column.
    #[must_use]
    pub fn col_var_number(&self, col: usize) -> Option<usize> {
        if self.is_col_virtual(col) {
            None
        } else {
            self.inner.col_indices.get(col).map(|&i| i + 1)
        }
    }

    /// 0-based dataset variable index of each view column.
    #[must_use]
    pub fn col_indices(&self) -> &[usize] {
        &self.inner.col_indices
    }

    /// Variable name of each view column.
    #[must_use]
    pub fn col_names(&self) -> &[String] {
        &self.inner.col_names
    }

    /// The observations the view maps.
    #[must_use]
    pub fn row_map(&self) -> &ViewRows {
        &self.inner.rows
    }

    /// [`ViewRows::obs_extent`] of [`row_map`](Self::row_map), without a pass over the list.
    #[must_use]
    pub fn obs_extent(&self) -> usize {
        self.inner.obs_extent
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.inner.rows.len()
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        self.inner.col_indices.len()
    }

    /// Dataset observation (0-based) behind view row `row` (0-based).
    #[must_use]
    pub fn obs_index(&self, row: usize) -> Option<usize> {
        self.inner.rows.obs_index(row)
    }

    /// `true` while no structural dataset change happened since the view was created.
    #[must_use]
    pub const fn is_valid_for(&self, current_structural_revision: u64) -> bool {
        self.structural_revision == current_structural_revision
    }

    /// [`MataError::InvalidatedView`] unless the view is valid at
    /// `current_structural_revision`.
    pub fn ensure_valid(&self, current_structural_revision: u64) -> MataResult<()> {
        if self.is_valid_for(current_structural_revision) {
            Ok(())
        } else {
            Err(MataError::InvalidatedView(format!(
                "view of {} was created at structural revision {}, dataset is now at {}",
                self.describe_columns(),
                self.structural_revision,
                current_structural_revision
            )))
        }
    }

    fn describe_columns(&self) -> String {
        if self.inner.col_names.is_empty() {
            "no variables".to_string()
        } else {
            self.inner.col_names.join(" ")
        }
    }

    /// A view of a subset of this view's rows and columns (`st_subview`), with 0-based
    /// view-local indices (`None` keeps all; repeats allowed). The result keeps this view's
    /// structural revision and `read_only` flag. `_rc = 3301` when an index is out of range.
    pub fn subview(&self, rows: Option<&[usize]>, cols: Option<&[usize]>) -> MataResult<Self> {
        self.subview_with(rows, false, cols)
    }

    /// [`subview`](Self::subview) where `contiguous_rows` marks a row selector given as a
    /// scalar or a single `(a, b)` range: on a contiguous view the result stays a range
    /// (Stata's `st_viewobs()` then reports `(first, last)`).
    pub fn subview_with(
        &self,
        rows: Option<&[usize]>,
        contiguous_rows: bool,
        cols: Option<&[usize]>,
    ) -> MataResult<Self> {
        let keep_range = contiguous_rows
            && self.inner.rows.as_range().is_some()
            && rows
                .is_some_and(|r| !r.is_empty() && r.iter().zip(&r[1..]).all(|(a, b)| a + 1 == *b));
        let new_rows = match rows {
            None => self.inner.rows.clone(),
            Some(rows) if keep_range => {
                let first = self.obs_index(rows[0]).ok_or_else(|| {
                    MataError::IndexOutOfBounds(format!(
                        "row {} of a view with {} rows",
                        rows[0] + 1,
                        self.rows()
                    ))
                })?;
                if rows[rows.len() - 1] >= self.rows() {
                    return Err(MataError::IndexOutOfBounds(format!(
                        "row {} of a view with {} rows",
                        rows[rows.len() - 1] + 1,
                        self.rows()
                    )));
                }
                ViewRows::Range {
                    first,
                    len: rows.len(),
                }
            }
            Some(rows) => ViewRows::Selected(
                rows.iter()
                    .map(|&r| {
                        self.obs_index(r).ok_or_else(|| {
                            MataError::IndexOutOfBounds(format!(
                                "row {} of a view with {} rows",
                                r + 1,
                                self.rows()
                            ))
                        })
                    })
                    .collect::<MataResult<_>>()?,
            ),
        };
        let (col_indices, col_names, col_virtual) = match cols {
            None => (
                self.inner.col_indices.clone(),
                self.inner.col_names.clone(),
                self.inner.col_virtual.clone(),
            ),
            Some(cols) => {
                let mut indices = Vec::with_capacity(cols.len());
                let mut names = Vec::with_capacity(cols.len());
                let mut vcols = self
                    .inner
                    .col_virtual
                    .as_ref()
                    .map(|_| Vec::with_capacity(cols.len()));
                for &c in cols {
                    let (Some(&index), Some(name)) =
                        (self.inner.col_indices.get(c), self.inner.col_names.get(c))
                    else {
                        return Err(MataError::IndexOutOfBounds(format!(
                            "column {} of a view with {} columns",
                            c + 1,
                            self.cols()
                        )));
                    };
                    indices.push(index);
                    names.push(name.clone());
                    if let (Some(dst), Some(src)) = (&mut vcols, &self.inner.col_virtual) {
                        dst.push(src[c].clone());
                    }
                }
                let col_virtual = vcols.and_then(|v| v.iter().any(Option::is_some).then_some(v));
                (indices, names, col_virtual)
            }
        };
        Ok(Self {
            structural_revision: self.structural_revision,
            kind: self.kind,
            inner: Arc::new(ViewHandleInner {
                frame_name: self.inner.frame_name.clone(),
                col_indices,
                col_names,
                col_virtual,
                read_only: self.inner.read_only,
                obs_extent: rows.map_or(self.inner.obs_extent, |_| new_rows.obs_extent()),
                rows: new_rows,
            }),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------------------------

/// One Mata object.
///
/// Every Mata object is a matrix of one element type (scalars are `1×1`), except associative
/// arrays (a `1×1` transmorphic object), dataset views (whose shape is the view's), and
/// `void` (the absent result of a `void` function).
#[derive(Debug, Clone, PartialEq)]
pub enum MataValue {
    RealMatrix(RealMatrix),
    StringMatrix(StringMatrix),
    ComplexMatrix(ComplexMatrix),
    /// Pointer matrix; `NULL` is the `1×1` [`MataPointer::Null`] ([`MataValue::null_pointer`]).
    Pointer(PointerMatrix),
    Struct(StructMatrix),
    AssocArray(Box<AssocArray>),
    View(ViewHandle),
    Void,
}

impl Default for MataValue {
    /// The `0×0` real matrix (`J(0, 0, .)`), the value of a declared but unassigned variable.
    fn default() -> Self {
        Self::RealMatrix(Matrix::default())
    }
}

impl MataValue {
    /// A `1×1` real.
    #[must_use]
    pub fn real(value: f64) -> Self {
        Self::RealMatrix(Matrix::scalar(MataReal::new(value)))
    }

    /// A `1×1` missing real.
    #[must_use]
    pub fn missing(tag: MissingTag) -> Self {
        Self::RealMatrix(Matrix::scalar(MataReal::missing(tag)))
    }

    /// A `1×1` string.
    #[must_use]
    pub fn string(value: impl Into<MataString>) -> Self {
        Self::StringMatrix(Matrix::scalar(value.into()))
    }

    /// A `1×1` complex.
    #[must_use]
    pub fn complex(re: f64, im: f64) -> Self {
        Self::ComplexMatrix(Matrix::scalar(MataComplex::new(re, im)))
    }

    /// `NULL`.
    #[must_use]
    pub fn null_pointer() -> Self {
        Self::Pointer(Matrix::scalar(MataPointer::Null))
    }

    /// `&x` for the variable held in `slot`.
    #[must_use]
    pub fn pointer(slot: VarSlotId) -> Self {
        Self::Pointer(Matrix::scalar(MataPointer::Slot(slot)))
    }

    /// A `1×1` struct.
    #[must_use]
    pub fn structure(value: MataStruct) -> Self {
        Self::Struct(Matrix::scalar(value))
    }

    /// `(rows, cols)`. Associative arrays are `1×1`; `void` is `0×0`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        match self {
            Self::RealMatrix(m) => m.shape(),
            Self::StringMatrix(m) => m.shape(),
            Self::ComplexMatrix(m) => m.shape(),
            Self::Pointer(m) => m.shape(),
            Self::Struct(m) => m.shape(),
            Self::AssocArray(_) => (1, 1),
            Self::View(v) => (v.rows(), v.cols()),
            Self::Void => (0, 0),
        }
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.shape().0
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        self.shape().1
    }

    /// `true` for `0×n`, `m×0`, `0×0`, and `void`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        let (rows, cols) = self.shape();
        rows == 0 || cols == 0
    }

    /// Short element-type name for diagnostics.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::RealMatrix(_) => "real",
            Self::StringMatrix(_) => "string",
            Self::ComplexMatrix(_) => "complex",
            Self::Pointer(_) => "pointer",
            Self::Struct(_) => "struct",
            Self::AssocArray(_) => "asarray",
            Self::View(ViewHandle {
                kind: ViewKind::Numeric,
                ..
            }) => "real view",
            Self::View(ViewHandle {
                kind: ViewKind::String,
                ..
            }) => "string view",
            Self::Void => "void",
        }
    }

    #[must_use]
    pub const fn as_real(&self) -> Option<&RealMatrix> {
        match self {
            Self::RealMatrix(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_string(&self) -> Option<&StringMatrix> {
        match self {
            Self::StringMatrix(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_pointer(&self) -> Option<&PointerMatrix> {
        match self {
            Self::Pointer(m) => Some(m),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_assoc_array(&self) -> Option<&AssocArray> {
        match self {
            Self::AssocArray(a) => Some(a),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_view(&self) -> Option<&ViewHandle> {
        match self {
            Self::View(v) => Some(v),
            _ => None,
        }
    }

    /// The element of a `1×1` real matrix.
    #[must_use]
    pub fn as_real_scalar(&self) -> Option<MataReal> {
        self.as_real()
            .filter(|m| m.is_scalar())
            .map(|m| m.as_slice()[0])
    }

    /// The element of a `1×1` string matrix.
    #[must_use]
    pub fn as_string_scalar(&self) -> Option<&MataString> {
        self.as_string()
            .filter(|m| m.is_scalar())
            .map(|m| &m.as_slice()[0])
    }
}

impl From<RealMatrix> for MataValue {
    fn from(m: RealMatrix) -> Self {
        Self::RealMatrix(m)
    }
}

impl From<StringMatrix> for MataValue {
    fn from(m: StringMatrix) -> Self {
        Self::StringMatrix(m)
    }
}

impl From<ComplexMatrix> for MataValue {
    fn from(m: ComplexMatrix) -> Self {
        Self::ComplexMatrix(m)
    }
}

impl From<ViewHandle> for MataValue {
    fn from(v: ViewHandle) -> Self {
        Self::View(v)
    }
}

// ---------------------------------------------------------------------------------------------
// Pass-by-reference variable slots
// ---------------------------------------------------------------------------------------------

/// Identity of one variable slot in a [`SlotStore`]. A freed slot's id goes stale: its index
/// may be reused, but with a new generation, so a stale id never reaches the new occupant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VarSlotId {
    index: u32,
    generation: u32,
}

/// Variables are looked up in sets at every pointer and object, and their numbers are our own: no
/// need for a hash that withstands chosen keys.
pub(crate) type SlotHash = std::hash::BuildHasherDefault<SlotHasher>;

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SlotHasher(u64);

impl std::hash::Hasher for SlotHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u32(u32::from(byte));
        }
    }

    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.0 = (self.0.rotate_left(32) ^ u64::from(x)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

impl VarSlotId {
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

#[derive(Debug, Clone)]
struct SlotEntry {
    generation: u32,
    value: Option<MataValue>,
}

/// Storage for Mata variables, addressed by [`VarSlotId`].
///
/// The evaluator binds every named variable (local, global, struct-holding, view-holding) to a
/// slot and passes slots, not values, to functions: `f(x, x)` passes the same id twice, so a
/// write through one formal is visible through the other; an expression argument is
/// evaluated into a fresh temporary slot that is freed after the call; and an output argument
/// (`st_view(V, ...)`, `svd(A, U, s, Vt)`) is written with [`set`](Self::set) into the caller's
/// slot. `V = X` rebinds a slot ([`set`](Self::set)); `V[., .] = X` on a view-holding slot
/// writes through the host instead.
#[derive(Debug, Clone, Default)]
pub struct SlotStore {
    slots: Vec<SlotEntry>,
    free: Vec<u32>,
    live: usize,
}

impl SlotStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Store `value` in a new slot (`_rc = 3900` if the slot space is exhausted).
    pub fn alloc(&mut self, value: MataValue) -> MataResult<VarSlotId> {
        let id = if let Some(index) = self.free.pop() {
            let entry = &mut self.slots[index as usize];
            entry.value = Some(value);
            VarSlotId {
                index,
                generation: entry.generation,
            }
        } else {
            let index = u32::try_from(self.slots.len())
                .map_err(|_| MataError::runtime(3900, "unable to allocate a Mata variable"))?;
            self.slots.push(SlotEntry {
                generation: 0,
                value: Some(value),
            });
            VarSlotId {
                index,
                generation: 0,
            }
        };
        self.live += 1;
        Ok(id)
    }

    #[inline]
    fn entry(&self, id: VarSlotId) -> Option<&SlotEntry> {
        self.slots
            .get(id.index as usize)
            .filter(|e| e.generation == id.generation && e.value.is_some())
    }

    #[cold]
    #[inline(never)]
    fn stale(id: VarSlotId) -> MataError {
        MataError::runtime(
            3498,
            format!(
                "Mata variable slot {}#{} is no longer live",
                id.index, id.generation
            ),
        )
    }

    /// `true` while `id` refers to a live slot.
    #[must_use]
    pub fn is_live(&self, id: VarSlotId) -> bool {
        self.entry(id).is_some()
    }

    /// The value in slot `id`.
    #[inline]
    pub fn get(&self, id: VarSlotId) -> MataResult<&MataValue> {
        self.entry(id)
            .and_then(|e| e.value.as_ref())
            .ok_or_else(|| Self::stale(id))
    }

    /// The value in slot `id`, mutable (in-place element updates such as `x[2] = 5`).
    pub fn get_mut(&mut self, id: VarSlotId) -> MataResult<&mut MataValue> {
        let entry = self
            .slots
            .get_mut(id.index as usize)
            .filter(|e| e.generation == id.generation && e.value.is_some())
            .ok_or_else(|| Self::stale(id))?;
        Ok(entry.value.as_mut().expect("checked is_some above"))
    }

    /// Rebind slot `id` to `value` (assignment `x = value`, or an output argument), returning
    /// the previous value.
    pub fn set(&mut self, id: VarSlotId, value: MataValue) -> MataResult<MataValue> {
        let entry = self
            .slots
            .get_mut(id.index as usize)
            .filter(|e| e.generation == id.generation && e.value.is_some())
            .ok_or_else(|| Self::stale(id))?;
        let slot = entry.value.as_mut().expect("checked is_some above");
        Ok(std::mem::replace(slot, value))
    }

    /// Fast path: if slot `id` already holds a `1 x 1` real scalar, overwrite it in place and
    /// return `Ok(true)`. Since a live `RealMatrix` slot can never be an attached `MemberArg`
    /// placeholder (`Void`) nor have strictly nested member pointers (`Struct` only), callers can
    /// bypass all member-reference checks when this returns `Ok(true)`.
    #[inline]
    pub(crate) fn try_set_real_scalar_in_place(
        &mut self,
        id: VarSlotId,
        r: MataReal,
    ) -> MataResult<bool> {
        let entry = self
            .slots
            .get_mut(id.index as usize)
            .filter(|e| e.generation == id.generation && e.value.is_some())
            .ok_or_else(|| Self::stale(id))?;
        let slot = entry.value.as_mut().expect("checked is_some above");
        if let MataValue::RealMatrix(m) = slot
            && let Some(cell) = m.scalar_mut()
        {
            *cell = r;
            return Ok(true);
        }
        Ok(false)
    }

    /// Release slot `id`, returning its value. Later use of `id` fails.
    pub fn free(&mut self, id: VarSlotId) -> MataResult<MataValue> {
        let entry = self
            .slots
            .get_mut(id.index as usize)
            .filter(|e| e.generation == id.generation && e.value.is_some())
            .ok_or_else(|| Self::stale(id))?;
        let value = entry.value.take().expect("live slot holds a value");
        entry.generation = entry.generation.wrapping_add(1);
        self.free.push(id.index);
        self.live -= 1;
        Ok(value)
    }

    /// Number of live slots.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.live
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reals(values: &[f64]) -> Vec<MataReal> {
        values.iter().copied().map(MataReal::new).collect()
    }

    #[test]
    fn view_rows_extent_saturates_instead_of_overflowing() {
        let max = usize::MAX;
        for (rows, want) in [
            (ViewRows::All(7), 7),
            (ViewRows::Range { first: 9, len: 0 }, 0),
            (ViewRows::Range { first: 2, len: 3 }, 5),
            (ViewRows::Range { first: max, len: 1 }, max),
            (ViewRows::Range { first: 2, len: max }, max),
            (ViewRows::Selected(vec![4, 9, 1]), 10),
            (ViewRows::Selected(vec![0, max]), max),
            (ViewRows::Selected(Vec::new()), 0),
        ] {
            assert_eq!(rows.obs_extent(), want, "{rows:?}");
            let kind = ViewKind::Numeric;
            let view = ViewHandle::new(0, kind, vec![0], vec!["x".into()], rows).unwrap();
            assert_eq!(view.obs_extent(), want, "{view:?}");
        }
    }

    #[test]
    fn only_an_unshared_buffer_grows() {
        let mut x = StringMatrix::from_vec(70, 1, vec![MataString::from("a"); 70]).unwrap();
        let more = [MataString::from("b")];
        let grow = |x: &mut StringMatrix| {
            let shape = (x.rows() + 1, 1);
            x.try_append(&more, shape, MissingState::Unknown)
        };
        let copy = x.clone();
        assert!(!grow(&mut x).unwrap());
        assert_eq!(x, copy);
        drop(copy);
        assert!(grow(&mut x).unwrap());
        assert_eq!((x.shape(), x.as_slice().len()), ((71, 1), 71));
        assert_eq!(x.as_slice()[70], more[0]);
        {
            let _limit = TestAllocLimitGuard::new(71);
            assert_eq!(grow(&mut x).unwrap_err().stata_rc(), 3900);
            assert_eq!(x.shape(), (71, 1));
        }
        assert!(!grow(&mut StringMatrix::scalar(MataString::new())).unwrap());
        // What is known about missing values stays right
        let mut y = RealMatrix::from_vec(1, 3, vec![MataReal::ONE; 3]).unwrap();
        assert!(!y.has_missing());
        let missing = [MataReal::MISSING];
        assert!(
            y.try_append(&missing, (1, 4), MissingState::Unknown)
                .unwrap()
        );
        assert!(y.has_missing());
    }

    #[test]
    fn a_view_of_a_view_knows_the_last_observation_it_maps() {
        for rows in [
            ViewRows::All(9),
            ViewRows::Range { first: 4, len: 9 },
            ViewRows::Selected(vec![40, 3, 3, 17, 0, 8, 25, 1, 2]),
        ] {
            let (names, virtual_cols) = (vec!["x".to_string()], vec![None]);
            let frame = "default".to_string();
            let kind = ViewKind::Numeric;
            let whole =
                ViewHandle::new_in_frame(0, kind, frame, vec![0], names, virtual_cols, rows);
            let whole = whole.unwrap();
            for picked in [
                vec![],
                vec![0],
                vec![8],
                vec![1, 2, 3],
                vec![5, 1, 5],
                vec![7, 8],
            ] {
                for contiguous in [false, true] {
                    let part = whole.subview_with(Some(&picked), contiguous, None).unwrap();
                    let last = picked
                        .iter()
                        .map(|&r| whole.obs_index(r).unwrap() + 1)
                        .max();
                    assert_eq!(part.obs_extent(), last.unwrap_or(0), "{part:?}");
                }
            }
            let part = whole.subview(None, Some(&[0, 0])).unwrap();
            assert_eq!(part.obs_extent(), whole.obs_extent());
        }
    }

    #[test]
    fn every_missing_tag_round_trips_and_sorts_after_finite_values() {
        let mut previous = MataReal::new(MAX_MATA_DOUBLE);
        assert!(!previous.is_missing());
        for (i, tag) in MissingTag::ALL.into_iter().enumerate() {
            assert_eq!(usize::from(tag.index()), i);
            assert_eq!(MissingTag::from_index(tag.index()), Some(tag));
            assert_eq!(MissingTag::parse(tag.as_str()), Some(tag));
            let cell = MataReal::missing(tag);
            assert!(cell.is_missing());
            assert_eq!(cell.missing_tag(), Some(tag));
            assert_eq!(cell.value(), None);
            assert_eq!(MataReal::from_stata_double(cell.to_stata_double()), cell);
            assert!(previous < cell, "{previous:?} < {cell:?}");
            assert_eq!(previous.stata_cmp(cell), Ordering::Less);
            previous = cell;
        }
        assert_eq!(MissingTag::from_index(27), None);
        assert_eq!(MissingTag::parse(".aa"), None);
        assert_eq!(MissingTag::Dot.to_string(), ".");
        assert_eq!(MissingTag::Z.to_string(), ".z");
    }

    #[test]
    fn missing_tags_use_statas_binary_double_encoding() {
        assert_eq!(
            MataReal::MISSING.to_stata_double().to_bits(),
            0x7FE0_0000_0000_0000
        );
        assert_eq!(
            MataReal::missing(MissingTag::A).to_stata_double().to_bits(),
            0x7FE0_0100_0000_0000
        );
        assert_eq!(
            MataReal::missing(MissingTag::Z).to_stata_double().to_bits(),
            0x7FE0_1A00_0000_0000
        );
    }

    #[test]
    fn non_finite_and_out_of_range_reals_become_system_missing() {
        for raw in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e308,
            -1e308,
            f64::from_bits(0x7FE0_1B00_0000_0000),
        ] {
            assert_eq!(
                MataReal::new(raw).missing_tag(),
                Some(MissingTag::Dot),
                "{raw}"
            );
            assert_eq!(
                MataReal::from_stata_double(raw).missing_tag(),
                Some(MissingTag::Dot),
                "{raw}"
            );
        }
        assert_eq!(
            MataReal::new(-MAX_MATA_DOUBLE).value(),
            Some(-MAX_MATA_DOUBLE)
        );
        assert_eq!(MataReal::new(2.5).value(), Some(2.5));
        assert_eq!(
            format!("{:?}", MataReal::missing(MissingTag::B)),
            "MataReal(.b)"
        );
        assert!(MataComplex::MISSING.is_missing());
        assert!(!MataComplex::new(1.0, -1.0).is_missing());
        assert!(MataComplex::new(1.0, f64::NAN).is_missing());
    }

    #[test]
    fn empty_shapes_are_first_class_values() {
        let zero_by_n = RealMatrix::empty(0, 3).unwrap();
        let m_by_zero = RealMatrix::empty(4, 0).unwrap();
        let zero_by_zero = RealMatrix::default();
        assert_eq!(zero_by_n.shape(), (0, 3));
        assert_eq!(m_by_zero.shape(), (4, 0));
        assert_eq!(zero_by_zero.shape(), (0, 0));
        for m in [&zero_by_n, &m_by_zero, &zero_by_zero] {
            assert!(m.is_empty());
            assert_eq!(m.len(), 0);
            assert!(!m.is_scalar());
        }
        assert_eq!(zero_by_n.try_transpose().unwrap().shape(), (3, 0));
        assert_eq!(m_by_zero.try_transpose().unwrap().shape(), (0, 4));
        assert_eq!(
            RealMatrix::from_vec(0, 5, Vec::new()).unwrap().shape(),
            (0, 5)
        );
        assert_eq!(
            RealMatrix::filled(3, 0, MataReal::MISSING).unwrap().shape(),
            (3, 0)
        );
        assert_eq!(
            StringMatrix::from_rows(vec![Vec::new(), Vec::new()])
                .unwrap()
                .shape(),
            (2, 0)
        );
        assert_eq!(StringMatrix::from_rows(Vec::new()).unwrap().shape(), (0, 0));
        assert_eq!(RealMatrix::row_vector(Vec::new()).shape(), (1, 0));
        assert_eq!(RealMatrix::col_vector(Vec::new()).shape(), (0, 1));
        // Selecting nothing from a non-empty matrix yields an empty one.
        let x = RealMatrix::from_vec(2, 2, reals(&[1.0, 2.0, 3.0, 4.0])).unwrap();
        assert_eq!(x.select(Some(&[]), None).unwrap().shape(), (0, 2));
        assert_eq!(x.select(None, Some(&[])).unwrap().shape(), (2, 0));
        // Empty matrices have no elements to subscript.
        let err = zero_by_n.element(1, 1).unwrap_err();
        assert_eq!(err.stata_rc(), 3301);
        // A non-empty shape is not an empty matrix.
        assert_eq!(RealMatrix::empty(2, 2).unwrap_err().stata_rc(), 3200);

        for value in [
            MataValue::RealMatrix(zero_by_n),
            MataValue::StringMatrix(StringMatrix::empty(5, 0).unwrap()),
            MataValue::ComplexMatrix(ComplexMatrix::default()),
            MataValue::default(),
            MataValue::Void,
        ] {
            assert!(value.is_empty(), "{value:?}");
        }
        assert_eq!(MataValue::default().shape(), (0, 0));
        assert_eq!(MataValue::default().type_name(), "real");
    }

    #[test]
    fn matrix_shape_checks_indexing_and_selection() {
        let m =
            RealMatrix::from_rows(vec![reals(&[1.0, 2.0, 3.0]), reals(&[4.0, 5.0, 6.0])]).unwrap();
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.element(2, 3).unwrap().value(), Some(6.0));
        assert_eq!(m.element(0, 1).unwrap_err().stata_rc(), 3301);
        assert_eq!(m.element(3, 1).unwrap_err().stata_rc(), 3301);
        assert_eq!(m.get(1, 0).and_then(|v| v.value()), Some(4.0));
        assert_eq!(
            m.row(1)
                .unwrap()
                .iter()
                .map(|v| v.value().unwrap())
                .sum::<f64>(),
            15.0
        );
        let t = m.try_transpose().unwrap();
        assert_eq!(t.shape(), (3, 2));
        assert_eq!(t.element(3, 1).unwrap().value(), Some(3.0));
        let sub = m.select(Some(&[1, 1]), Some(&[2, 0])).unwrap();
        assert_eq!(sub.shape(), (2, 2));
        assert_eq!(
            sub.as_slice()
                .iter()
                .map(|v| v.value().unwrap())
                .collect::<Vec<_>>(),
            vec![6.0, 4.0, 6.0, 4.0]
        );
        assert_eq!(m.select(Some(&[2]), None).unwrap_err().stata_rc(), 3301);
        assert_eq!(
            RealMatrix::from_vec(2, 2, reals(&[1.0]))
                .unwrap_err()
                .stata_rc(),
            3200
        );
        assert_eq!(
            RealMatrix::from_rows(vec![reals(&[1.0]), reals(&[1.0, 2.0])])
                .unwrap_err()
                .stata_rc(),
            3200
        );
        assert_eq!(
            RealMatrix::filled(usize::MAX, 2, MataReal::ZERO)
                .unwrap_err()
                .stata_rc(),
            3900
        );
        let mut w = m.clone();
        w.set(0, 0, MataReal::missing(MissingTag::K)).unwrap();
        assert_eq!(w.get(0, 0).unwrap().missing_tag(), Some(MissingTag::K));
        assert_eq!(w.set(2, 0, MataReal::ZERO).unwrap_err().stata_rc(), 3301);
        // Missing tags survive matrix operations that move cells.
        assert_eq!(
            w.try_transpose().unwrap().get(0, 0).unwrap().missing_tag(),
            Some(MissingTag::K)
        );
    }

    #[test]
    fn slot_store_preserves_aliasing_temporaries_and_output_arguments() {
        let mut store = SlotStore::new();
        let x = store.alloc(MataValue::real(1.0)).unwrap();

        // f(x, x): both formals receive the same slot, so a write through one is visible
        // through the other.
        let (formal_a, formal_b) = (x, x);
        if let MataValue::RealMatrix(m) = store.get_mut(formal_a).unwrap() {
            m.set(0, 0, MataReal::new(42.0)).unwrap();
        }
        assert_eq!(
            store
                .get(formal_b)
                .unwrap()
                .as_real_scalar()
                .unwrap()
                .value(),
            Some(42.0)
        );

        // f(x + 1): the expression is evaluated into a temporary slot freed after the call.
        let temp = store.alloc(MataValue::real(43.0)).unwrap();
        assert_ne!(temp, x);
        assert_eq!(store.len(), 2);
        store.free(temp).unwrap();
        assert_eq!(store.len(), 1);
        assert!(!store.is_live(temp));
        assert_eq!(store.get(temp).unwrap_err().stata_rc(), 3498);

        // A reused index never resurrects a stale id.
        let reused = store.alloc(MataValue::string("new")).unwrap();
        assert_eq!(reused.index(), temp.index());
        assert_ne!(reused.generation(), temp.generation());
        assert!(store.get(temp).is_err());
        assert_eq!(
            store.get(reused).unwrap().as_string_scalar(),
            Some(&MataString::from("new"))
        );

        // Output argument: the callee rebinds the caller's slot.
        let out = store.alloc(MataValue::default()).unwrap();
        let view = ViewHandle::new(
            7,
            ViewKind::Numeric,
            vec![0],
            vec!["x".into()],
            ViewRows::All(3),
        )
        .unwrap();
        let previous = store.set(out, MataValue::View(view.clone())).unwrap();
        assert_eq!(previous, MataValue::default());
        assert_eq!(store.get(out).unwrap().as_view(), Some(&view));
        assert_eq!(store.get(out).unwrap().shape(), (3, 1));

        assert_eq!(MataValue::null_pointer().shape(), (1, 1));
        assert!(MataValue::null_pointer().as_pointer().unwrap().as_slice()[0].is_null());
        assert_eq!(
            MataValue::pointer(x).as_pointer().unwrap().as_slice()[0],
            MataPointer::Slot(x)
        );
    }

    #[test]
    fn view_handles_detect_structural_invalidation() {
        let view = ViewHandle::new(
            3,
            ViewKind::Numeric,
            vec![2, 0],
            vec!["z".into(), "x".into()],
            ViewRows::Selected(vec![4, 1, 1]),
        )
        .unwrap();
        assert_eq!((view.rows(), view.cols()), (3, 2));
        assert_eq!(view.obs_index(0), Some(4));
        assert_eq!(view.obs_index(3), None);
        assert!(view.is_valid_for(3));
        assert!(view.ensure_valid(3).is_ok());
        assert!(!view.is_valid_for(4));
        let err = view.ensure_valid(4).unwrap_err();
        assert!(matches!(err, MataError::InvalidatedView(_)));
        assert_eq!(err.stata_rc(), 3498);
        assert!(err.to_string().contains("z x"));

        let sub = view.subview(Some(&[2]), Some(&[1])).unwrap();
        assert_eq!(sub.col_indices(), &[0]);
        assert_eq!(sub.col_names(), &["x".to_string()]);
        assert_eq!(sub.row_map(), &ViewRows::Selected(vec![1]));
        assert_eq!(sub.structural_revision(), 3);
        assert_eq!(view.subview(Some(&[3]), None).unwrap_err().stata_rc(), 3301);
        assert_eq!(view.subview(None, Some(&[2])).unwrap_err().stata_rc(), 3301);

        let all = ViewHandle::new(
            0,
            ViewKind::String,
            vec![1],
            vec!["s".into()],
            ViewRows::All(0),
        )
        .unwrap();
        assert_eq!((all.rows(), all.cols()), (0, 1));
        assert!(MataValue::View(all).is_empty());
        assert_eq!(
            ViewHandle::new(
                0,
                ViewKind::Numeric,
                vec![0, 1],
                vec!["x".into()],
                ViewRows::All(1)
            )
            .unwrap_err()
            .stata_rc(),
            3200
        );
    }

    #[test]
    fn struct_members_and_assoc_arrays() {
        let mut s = MataStruct::new(
            "point",
            vec![
                ("x".into(), MataValue::real(1.0)),
                ("label".into(), MataValue::string("a")),
            ],
        )
        .unwrap();
        assert_eq!(s.type_name(), "point");
        assert_eq!(
            s.field("label").and_then(MataValue::as_string_scalar),
            Some(&MataString::from("a"))
        );
        *s.field_mut("x").unwrap() = MataValue::real(2.0);
        assert!(s.field_mut("y").is_none());
        assert_eq!(
            MataStruct::new(
                "dup",
                vec![("a".into(), MataValue::Void), ("a".into(), MataValue::Void)]
            )
            .unwrap_err()
            .stata_rc(),
            3000
        );
        assert_eq!(MataValue::structure(s).shape(), (1, 1));

        let mut a = AssocArray::new(AssocKeyType::Real, 1).unwrap();
        assert!(a.is_empty());
        a.insert(MataReal::new(0.0).into(), MataValue::string("zero"))
            .unwrap();
        a.insert(
            MataReal::missing(MissingTag::A).into(),
            MataValue::string(".a"),
        )
        .unwrap();
        a.insert(MataReal::new(5.0).into(), MataValue::string("five"))
            .unwrap();
        // -0 and 0 are the same key; overwriting keeps the original insertion position.
        let previous = a
            .insert(MataReal::new(-0.0).into(), MataValue::string("ZERO"))
            .unwrap();
        assert_eq!(previous, Some(MataValue::string("zero")));
        assert_eq!(a.len(), 3);
        assert_eq!(a.keys().first(), Some(&AssocKey::from(MataReal::new(0.0))));
        assert!(
            a.contains(&MataReal::missing(MissingTag::A).into())
                .unwrap()
        );
        assert!(!a.contains(&MataReal::MISSING.into()).unwrap());
        assert_eq!(
            a.get_or_not_found(&MataReal::new(9.0).into()).unwrap(),
            &MataValue::default()
        );
        a.set_not_found(MataValue::real(-1.0));
        assert_eq!(
            a.get_or_not_found(&MataReal::new(9.0).into()).unwrap(),
            &MataValue::real(-1.0)
        );
        assert_eq!(
            a.remove(&MataReal::new(5.0).into()).unwrap(),
            Some(MataValue::string("five"))
        );
        assert_eq!(
            a.iter()
                .map(|(_, v)| v.as_string_scalar().unwrap())
                .collect::<Vec<_>>(),
            vec!["ZERO", ".a"]
        );
        assert_eq!(a.get(&AssocKey::from("k")).unwrap_err().stata_rc(), 3250);
        assert_eq!(
            a.get(&AssocKey::new(Vec::new())).unwrap_err().stata_rc(),
            3200
        );
        assert_eq!(
            AssocArray::new(AssocKeyType::String, 0)
                .unwrap_err()
                .stata_rc(),
            3300
        );
        assert_eq!(AssocKeyType::parse("string"), Some(AssocKeyType::String));
        assert_eq!(MataValue::AssocArray(Box::new(a)).shape(), (1, 1));
    }

    #[test]
    fn value_layout_is_compact_and_matrix_cow_and_vector_transpose_work() {
        assert!(
            std::mem::size_of::<RealMatrix>() <= 32,
            "RealMatrix grew to {}",
            std::mem::size_of::<RealMatrix>()
        );
        assert!(
            std::mem::size_of::<MataValue>() <= 40,
            "MataValue grew to {}",
            std::mem::size_of::<MataValue>()
        );
        // Inline scalar + CoW independence on multi-element dense matrices.
        let s = Matrix::scalar(MataReal::new(-0.0));
        assert!(s.is_scalar());
        assert_eq!(
            s.as_slice()[0].to_stata_double().to_bits(),
            (-0.0f64).to_bits()
        );

        let m = Matrix::row_vector(reals(&[1.0, 2.0, 3.0]));
        let mut m2 = m.clone();
        let t = m.try_transpose().unwrap();
        assert_eq!(t.shape(), (3, 1));
        assert_eq!(t.as_slice(), m.as_slice());
        m2.set(0, 1, MataReal::new(99.0)).unwrap();
        assert_eq!(m.get(0, 1).unwrap().value(), Some(2.0));
        assert_eq!(t.get(1, 0).unwrap().value(), Some(2.0));
        assert_eq!(m2.get(0, 1).unwrap().value(), Some(99.0));

        let reshaped = m.clone().reshape(3, 1).unwrap();
        assert_eq!(reshaped, t);
    }

    #[test]
    fn try_transpose_returns_r3900_on_oom_and_1d_is_zero_alloc() {
        let dense2d = RealMatrix::filled(10, 10, MataReal::ONE).unwrap();
        let vec1d = RealMatrix::filled(1, 100, MataReal::ONE).unwrap();
        let _guard = TestAllocLimitGuard::new(50);
        // 2D dense blocked and unblocked transposes both fail cleanly with r(3900).
        assert_eq!(dense2d.try_transpose().unwrap_err().stata_rc(), 3900);
        assert_eq!(
            dense2d.try_transpose_unblocked().unwrap_err().stata_rc(),
            3900
        );
        // 1D vector transpose is O(1) Arc::clone with zero allocation, so it still succeeds.
        assert_eq!(vec1d.try_transpose().unwrap().shape(), (100, 1));
    }

    #[test]
    fn struct_partial_eq_compares_values_across_distinct_arc_layouts() {
        let layout_a = StructLayout::new("pt", vec!["x".into(), "y".into()], false).unwrap();
        let layout_b = StructLayout::new("pt", vec!["x".into(), "y".into()], false).unwrap();
        assert!(!Arc::ptr_eq(&layout_a, &layout_b));
        let a = MataStruct::from_layout(
            layout_a.clone(),
            vec![MataValue::real(1.0), MataValue::real(2.0)],
        )
        .unwrap();
        let b = MataStruct::from_layout(layout_b, vec![MataValue::real(1.0), MataValue::real(2.0)])
            .unwrap();
        assert_eq!(a, b);

        // Class flag distinguishes struct vs class even with identical name & fields.
        let layout_cls = StructLayout::new("pt", vec!["x".into(), "y".into()], true).unwrap();
        let c =
            MataStruct::from_layout(layout_cls, vec![MataValue::real(1.0), MataValue::real(2.0)])
                .unwrap();
        assert_ne!(a, c);

        // Different field names or values compare unequal.
        let layout_diff = StructLayout::new("pt", vec!["x".into(), "z".into()], false).unwrap();
        let d = MataStruct::from_layout(
            layout_diff,
            vec![MataValue::real(1.0), MataValue::real(2.0)],
        )
        .unwrap();
        assert_ne!(a, d);

        // Mismatched layout vs value count returns a release-enforced error.
        let bad = MataStruct::from_layout(layout_a, vec![MataValue::real(1.0)]);
        assert_eq!(bad.unwrap_err().stata_rc(), 3200);
    }

    #[test]
    fn try_zip_map_owned_rejects_shape_mismatch_in_release() {
        let a = RealMatrix::filled(1, 2, MataReal::ONE).unwrap();
        let b = RealMatrix::scalar(MataReal::ONE);
        let err = a.try_zip_map_owned(&b, |x, _y| x).unwrap_err();
        assert_eq!(err.stata_rc(), 3200);
    }

    #[test]
    fn bytemuck_nouninit_and_as_finite_f64_slice_are_sound() {
        // Exercises `unsafe impl bytemuck::NoUninit for MataReal` under Miri across scalar,
        // empty, dense finite (including -0.0 and ±MAX_MATA_DOUBLE), and all 27 missing codes.
        let empty = RealMatrix::empty(0, 4).unwrap();
        assert_eq!(empty.as_finite_f64_slice(), Some(&[][..]));

        let neg_zero = RealMatrix::scalar(MataReal::new(-0.0));
        let s = neg_zero.as_finite_f64_slice().unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].to_bits(), (-0.0f64).to_bits());

        let finite = RealMatrix::from_vec(
            2,
            2,
            vec![
                MataReal::new(-0.0),
                MataReal::new(MAX_MATA_DOUBLE),
                MataReal::new(-MAX_MATA_DOUBLE),
                MataReal::new(1e-308),
            ],
        )
        .unwrap();
        assert_eq!(finite.missing_state(), MissingState::Unknown);
        let slice = finite.as_finite_f64_slice().unwrap();
        assert_eq!(finite.missing_state(), MissingState::None);
        assert_eq!(slice[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(slice[1].to_bits(), MAX_MATA_DOUBLE.to_bits());
        assert_eq!(slice[2].to_bits(), (-MAX_MATA_DOUBLE).to_bits());
        assert_eq!(slice[3].to_bits(), 1e-308f64.to_bits());

        for tag in MissingTag::ALL {
            let m =
                RealMatrix::from_vec(1, 2, vec![MataReal::ONE, MataReal::missing(tag)]).unwrap();
            assert!(m.as_finite_f64_slice().is_none(), "{tag:?}");
            assert_eq!(m.missing_state(), MissingState::Any);
        }
    }

    #[test]
    fn missing_state_builder_invalidation_and_fallible_cow_oom() {
        // 1. RealMatrixBuilder stamps exact None / Any on construction.
        let mut b_fin = RealMatrixBuilder::new(2, 2).unwrap();
        for x in [1.0, 2.0, -0.0, 4.0] {
            b_fin.push(MataReal::new(x));
        }
        let m_fin = b_fin.finish().unwrap();
        assert_eq!(m_fin.missing_state(), MissingState::None);
        assert!(!m_fin.has_missing());

        let m_miss = RealMatrixBuilder::from_fn(2, 2, |r, c| {
            if r == 1 && c == 1 {
                MataReal::missing(MissingTag::B)
            } else {
                MataReal::new((r * 2 + c) as f64)
            }
        })
        .unwrap();
        assert_eq!(m_miss.missing_state(), MissingState::Any);
        assert!(m_miss.has_missing());

        // 2. set_real preserves None on finite write, stamps Any on missing write, resets Any to
        //    Unknown on finite write, and isolates shared CoW clones.
        let mut m1 = m_fin.clone();
        let m1_alias = m1.clone();
        m1.set_real(0, 1, MataReal::new(9.0)).unwrap();
        assert_eq!(m1.missing_state(), MissingState::None);
        assert_eq!(m1_alias.get(0, 1).unwrap().value(), Some(2.0));
        assert!(!m1.has_missing());

        m1.set_real(1, 0, MataReal::missing(MissingTag::A)).unwrap();
        assert_eq!(m1.missing_state(), MissingState::Any);
        assert!(m1.has_missing());
        assert_eq!(m1_alias.missing_state(), MissingState::None);
        assert!(!m1_alias.has_missing());

        // Overwriting the sole missing cell with a finite value resets Any -> Unknown so
        // has_missing() rescans cleanly to false / None (debug verify-on-read enforces this!).
        m1.set_real(1, 0, MataReal::new(3.0)).unwrap();
        assert_eq!(m1.missing_state(), MissingState::Unknown);
        assert!(!m1.has_missing());
        assert_eq!(m1.missing_state(), MissingState::None);

        // 3. as_mut_slice, try_make_mut, get_mut, set, and Arc::get_mut in-place try_map_owned /
        //    try_zip_map_owned MUST all invalidate cached MissingState before mutating.
        let mut m2 = m_fin.clone();
        assert_eq!(m2.missing_state(), MissingState::None);
        m2.as_mut_slice()[0] = MataReal::MISSING;
        assert_eq!(m2.missing_state(), MissingState::Unknown);
        assert!(m2.has_missing());

        let mut m3 = m_fin.clone();
        m3.try_make_mut().unwrap()[1] = MataReal::missing(MissingTag::Z);
        assert_eq!(m3.missing_state(), MissingState::Unknown);
        assert!(m3.has_missing());

        let mut m4 = m_fin.clone();
        *m4.get_mut(0, 0).unwrap() = MataReal::MISSING;
        assert_eq!(m4.missing_state(), MissingState::Unknown);
        assert!(m4.has_missing());

        let mut m5 = m_fin.clone();
        m5.set(0, 0, MataReal::MISSING).unwrap();
        assert_eq!(m5.missing_state(), MissingState::Unknown);
        assert!(m5.has_missing());

        // Unique Arc::get_mut in-place branch of try_map_owned (overflows 6e307 -> .).
        let unique_a = RealMatrixBuilder::from_fn(2, 2, |_, _| MataReal::new(6e307)).unwrap();
        assert_eq!(unique_a.missing_state(), MissingState::None);
        let mapped = unique_a
            .try_map_owned(|x| MataReal::new(x.to_stata_double() + 6e307))
            .unwrap();
        assert_eq!(mapped.missing_state(), MissingState::Unknown);
        assert!(mapped.has_missing());

        // Unique Arc::get_mut in-place branch of try_zip_map_owned.
        let unique_b = RealMatrixBuilder::from_fn(2, 2, |_, _| MataReal::new(6e307)).unwrap();
        let rhs = RealMatrixBuilder::from_fn(2, 2, |_, _| MataReal::new(6e307)).unwrap();
        assert_eq!(unique_b.missing_state(), MissingState::None);
        let zipped = unique_b
            .try_zip_map_owned(&rhs, |a, b| {
                MataReal::new(a.to_stata_double() + b.to_stata_double())
            })
            .unwrap();
        assert_eq!(zipped.missing_state(), MissingState::Unknown);
        assert!(zipped.has_missing());

        // 4. Deterministic r(3900) OOM on shared CoW detachment & RealMatrixBuilder.
        let big = RealMatrix::filled(10, 10, MataReal::ONE).unwrap();
        let _keep_shared = big.clone();
        let _guard = TestAllocLimitGuard::new(50);
        let mut shared_copy = big.clone();
        assert_eq!(shared_copy.try_make_mut().unwrap_err().stata_rc(), 3900);
        assert_eq!(
            shared_copy
                .set_real(0, 0, MataReal::ZERO)
                .unwrap_err()
                .stata_rc(),
            3900
        );
        assert_eq!(
            big.clone().try_map_owned(|x| x).unwrap_err().stata_rc(),
            3900
        );
        assert_eq!(
            big.clone()
                .try_zip_map_owned(&big, |x, _| x)
                .unwrap_err()
                .stata_rc(),
            3900
        );
        assert_eq!(
            RealMatrixBuilder::new(10, 10).err().unwrap().stata_rc(),
            3900
        );
    }
}
