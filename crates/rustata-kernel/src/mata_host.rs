//! [`MataHost`] implementation for [`StataSession`]: the bridge the `rustata-mata` VM uses to
//! reach the live session.
//!
//! Every bridge call is short-lived: dataset reads copy values out, views are plain
//! [`ViewHandle`]s recording variable and observation numbers, and writes go through the
//! [`StataDataset`](crate::dataset::StataDataset) mutators, which keep the revision counters
//! exact (cell writes bump only the dataset revision; `st_addvar` / `st_addobs` are structural).
//! The VM therefore never holds a Rust borrow of the session, and `stata()` can re-enter the
//! session while Mata keeps views alive.
//!
//! Stata semantics reproduced here were established by black-box probes of StataNow/SE 19.5
//! (return codes and values only):
//!
//! - **Storage coercion** (`st_store`, `st_sstore`, view writes): integer types truncate toward
//!   zero, then values outside `byte` `[-127, 100]`, `int` `[-32767, 32740]`, or `long`
//!   `[-2147483647, 2147483620]` become `.`; `float` rounds to `f32` and overflows to `.`;
//!   `double` keeps the value (beyond `c(maxdouble)` is `.`); `.a`–`.z` are kept. `str#` cuts
//!   the value to `#` bytes (a raw byte cut, as Stata does, even inside a UTF-8 sequence);
//!   `strL` keeps the whole value. Storage types never change.
//! - **Mismatched element types** are not errors: `st_data` / `st_view` read a string variable
//!   as `.`, `st_sdata` / `st_sview` read a numeric variable as `""`, and stores or view writes
//!   into a variable of the other kind leave it unchanged.
//! - **`selectvar`**: a variable keeps observations where it is not equal to zero, so missing
//!   values select (a string `selectvar` reads as `.` and selects every observation). Real `0`
//!   drops observations with a missing value (`.`–`.z`, or `""`) in any addressed variable; it
//!   is rejected by `st_store` / `st_sstore` (`r(3300)`), where a real selects a variable number.
//!   [`SelectVar::ESample`] selects the active `e(sample)`.
//! - **Observation arguments**: `.` is every observation, another scalar one observation, a
//!   column vector a list (a `.` element lists every observation), and a `k x 2` matrix
//!   inclusive ranges where `.` at either end is the last observation; a range `(a, a - 1)`
//!   selects nothing and a more reversed one is `r(3300)`; other shapes are `r(3203)`.
//! - **Return codes**: observation or variable numbers out of range, a negative `selectvar`,
//!   bad `st_addvar` types or names: `3300`; a variable list Stata cannot parse in `st_data`,
//!   `st_sdata`, `st_view`, `st_sview`: `3598`; an unknown variable in `st_store` / `st_sstore`,
//!   a `selectvar`, or a single-variable lookup (`st_isnumvar`, `st_vartype`, ...): `3500`;
//!   nonconformable values, stripes, or `st_replacematrix` targets: `3200`; an existing
//!   variable in `st_addvar`: `110`.
//! - **Variable lists** expand like Stata's (abbreviations, wildcards, `a-b` ranges,
//!   time-series operators such as `L.x` / `L(1/2).x`, and factor-variable expressions such as
//!   `i.g`, `ib2.g`, `i.g#c.x`, `i.g##c.x`, `L.i.g`, `o.x`, `c.x`, respecting `fvset base` and
//!   full-dataset level discovery). `st_sdata`/`st_sview` accept plain variables (plus `c.` /
//!   identity TS like `L0.`) and reject categorical FV / non-identity TS with `r(3598)`.
//!   `st_store`/`st_sstore` reject FV/TS operators with `r(3500)`.
//!
//! - **Views** follow Stata 19.5's index-based contract: a view stores variable and observation
//!   numbers (plus live virtual-column recipes bound by 0-based variable index for FV/TS columns),
//!   survives structural dataset changes (`st_addvar`, `st_addobs`, `sort`, `rename`, `recast`,
//!   `order`, `drop`, `preserve`/`restore`), and reports `r(3212)`/`r(3213)`/`r(3214)` on cell
//!   reads/writes only when a referenced variable or observation index is out of bounds. Views
//!   created with any virtual (FV/TS) column report `.` in `st_viewvars()` for those columns and
//!   are read-only (`r(3206)` on any write, inherited by subviews).
//!
//! Also home to the value conversions between kernel and Mata representations (missing tags,
//! numeric cells) and the [`MataError`] to [`SessionError`] mapping.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use rustata_mata::sort_order::SortStream;
use rustata_mata::{
    AddVarType, ExecStataOptions, MataError, MataHost, MataReal, MataResult, MataString, MataValue,
    Matrix, MatrixStripe, MissingState, MissingTag, ObsSpec, RealMatrix, RealMatrixBuilder,
    SelectVar, StringMatrix, TimerOp, VarRef, VarSpec, ViewHandle, ViewKind, ViewRows,
    ViewVirtualAtom, ViewVirtualCol,
};

use crate::byte_text::{bytes_to_text, text_before_nul, text_to_bytes};
use crate::dataset::ts_ops::{parse_ts_varname, resolve_layout, ts_column};
use crate::dataset::{
    BYTE_MISSING_BASE, ColumnData, DOUBLE_MISSING_BASE_BITS, DOUBLE_MISSING_MAX_BITS,
    DOUBLE_MISSING_STEP_BITS, FLOAT_MISSING_BASE_BITS, FLOAT_MISSING_MAX_BITS,
    FLOAT_MISSING_STEP_BITS, INT_MISSING_BASE, LONG_MISSING_BASE, MAX_FIXED_STR_WIDTH,
    MAX_STATA_BYTE, MAX_STATA_DOUBLE, MAX_STATA_FLOAT, MAX_STATA_INT, MAX_STATA_LONG,
    MIN_STATA_BYTE, MIN_STATA_INT, MIN_STATA_LONG, PackedByte, PackedDouble, PackedFloat,
    PackedInt, PackedLong, StataDataset, StataNum, StataStorageType, StataVariable, StrLValue,
};
use crate::estimation::result::NameNotes;
use crate::runtime::ado_loader::{
    VIRTUAL_BUILTIN_ROOT_DIR, VarlistRules, builtin_color_style,
    builtin_color_style_bytes_for_path, canonical_virtual_builtin_path, expand_varlist,
    is_stata_installation_dir, is_under_virtual_builtin_namespace, is_virtual_builtin_root,
    is_virtual_builtin_style_dir, list_virtual_builtin_dir, virtual_builtin_style_path,
};
use crate::runtime::expr::eval_scalar_expr;
use crate::runtime::source::is_valid_stata_name;
use crate::runtime::str_expr::before_nul;
use crate::session::{
    AdoPathEntry, MatrixCell, PathAccess, ReturnStore, SessionError, StataMatrix, StataMissing,
    StataScalar, StataSession,
};

/// Kernel missing codes in Stata's order (`.`, `.a`, ..., `.z`), indexed like
/// [`MissingTag::index`].
const STATA_MISSING_BY_INDEX: [StataMissing; 27] = [
    StataMissing::Dot,
    StataMissing::A,
    StataMissing::B,
    StataMissing::C,
    StataMissing::D,
    StataMissing::E,
    StataMissing::F,
    StataMissing::G,
    StataMissing::H,
    StataMissing::I,
    StataMissing::J,
    StataMissing::K,
    StataMissing::L,
    StataMissing::M,
    StataMissing::N,
    StataMissing::O,
    StataMissing::P,
    StataMissing::Q,
    StataMissing::R,
    StataMissing::S,
    StataMissing::T,
    StataMissing::U,
    StataMissing::V,
    StataMissing::W,
    StataMissing::X,
    StataMissing::Y,
    StataMissing::Z,
];

/// `_rc` for an argument out of range: observation or variable numbers, reversed observation
/// ranges, invalid `st_addvar` types or names, `selectvar` `0` in a store.
const RC_OUT_OF_RANGE: i32 = 3300;
/// `_rc` for an unknown variable in a store, a `selectvar`, or a single-variable lookup.
const RC_INVALID_VARNAME: i32 = 3500;
/// `_rc` when the variable list of `st_data` / `st_sdata` / `st_view` / `st_sview` fails to
/// parse ("Stata returned error").
const RC_STATA_RETURNED_ERROR: i32 = 3598;
/// `_rc` for a variable `st_addvar` would create that already exists.
const RC_ALREADY_DEFINED: i32 = 110;
/// `_rc` for a write attempt on a read-only view (a view containing any virtual FV/TS column).
const RC_VIEW_READONLY: i32 = 3206;
/// `_rc` for a view access whose owning Stata data frame no longer exists (dropped / renamed).
const RC_VIEW_FRAME: i32 = 3211;
/// `_rc` for a view access when both a variable and an observation it maps are gone.
const RC_VIEW_VARS_AND_OBS: i32 = 3212;
/// `_rc` for a view access when a variable number it maps is beyond the last variable.
const RC_VIEW_VARS: i32 = 3213;
/// `_rc` for a view access when an observation it maps is beyond the last observation.
const RC_VIEW_OBS: i32 = 3214;
/// Longest Stata variable name.
const MAX_NAME_LEN: usize = 32;
/// Value-label code of system missing `.` (`.a` = `+1`, ..., `.z` = `+26` = `i32::MAX`).
const VL_FIRST_MISSING_CODE: i32 = 2_147_483_621;

fn validate_vl_name(what: &str, name: &str) -> MataResult<()> {
    let mut chars = name.chars();
    let ok = match chars.next() {
        Some(first) if first == '_' || first.is_alphabetic() => {
            let mut count = 1usize;
            let mut valid = true;
            for ch in chars {
                count += 1;
                if count > MAX_NAME_LEN || !(ch == '_' || ch.is_alphanumeric()) {
                    valid = false;
                    break;
                }
            }
            valid
        }
        _ => false,
    };
    if !ok {
        return Err(MataError::host(
            RC_OUT_OF_RANGE,
            format!("{what}: invalid value label name"),
        ));
    }
    Ok(())
}

/// Key under which `st_vlmap()` looks up `x`: exact Stata `long` integer (plus `2147483621`, the
/// raw storage key of system missing `.` when passed as a finite number) or extended missing
/// `.a`..`.z` (system missing `.` itself and non-integers never map through `st_vlmap()`).
#[inline]
fn vl_lookup_key(x: MataReal) -> Option<i32> {
    if x.is_missing() {
        let idx = mata_missing_index(x);
        return (idx > 0).then(|| VL_FIRST_MISSING_CODE + idx as i32);
    }
    let v = x.to_stata_double();
    if v.fract() == 0.0 && v >= f64::from(MIN_STATA_LONG) && v <= f64::from(VL_FIRST_MISSING_CODE) {
        Some(v as i32)
    } else {
        None
    }
}

/// Key under which `st_vlmodify()` stores `x`: truncates finite values toward zero, coercing
/// out-of-range integers to `.` (`VL_FIRST_MISSING_CODE`), matching Stata 19.5.
#[inline]
fn vl_modify_key(x: MataReal) -> i32 {
    if x.is_missing() {
        return VL_FIRST_MISSING_CODE + mata_missing_index(x) as i32;
    }
    let v = x.to_stata_double().trunc();
    if v >= f64::from(MIN_STATA_LONG) && v <= f64::from(MAX_STATA_LONG) {
        v as i32
    } else {
        VL_FIRST_MISSING_CODE
    }
}

/// Decode a dataset value-label key (`i32`) back to a [`MataReal`].
#[inline]
fn vl_code_to_mata(code: i32) -> MataReal {
    if code >= VL_FIRST_MISSING_CODE {
        let idx = (code - VL_FIRST_MISSING_CODE) as usize;
        MATA_REAL_MISSING_BY_INDEX
            .get(idx)
            .copied()
            .unwrap_or(MataReal::MISSING)
    } else {
        MataReal::new(f64::from(code))
    }
}
/// Names `st_addvar` may not create (Stata's reserved words, besides the storage-type names
/// `byte` ... `double`, `str#`, and `strL`).
const RESERVED_NAMES: [&str; 15] = [
    "_all", "_b", "_coef", "_cons", "if", "in", "_n", "_N", "_pi", "_pred", "_rc", "_se", "_skip",
    "using", "with",
];

thread_local! {
    /// Nesting depth of `stata()` calls on this thread (bounds Mata -> Stata -> Mata recursion).
    static STATA_NESTING: Cell<usize> = const { Cell::new(0) };
}

/// Mata missing tags in Stata's order (`.`, `.a`, ..., `.z`), indexed like
/// [`StataMissing::index`].
const MATA_MISSING_BY_INDEX: [MissingTag; 27] = MissingTag::ALL;

/// Pre-encoded Mata real missing values in Stata's order (`.`, `.a`, ..., `.z`).
const MATA_REAL_MISSING_BY_INDEX: [MataReal; 27] = [
    MataReal::missing(MissingTag::Dot),
    MataReal::missing(MissingTag::A),
    MataReal::missing(MissingTag::B),
    MataReal::missing(MissingTag::C),
    MataReal::missing(MissingTag::D),
    MataReal::missing(MissingTag::E),
    MataReal::missing(MissingTag::F),
    MataReal::missing(MissingTag::G),
    MataReal::missing(MissingTag::H),
    MataReal::missing(MissingTag::I),
    MataReal::missing(MissingTag::J),
    MataReal::missing(MissingTag::K),
    MataReal::missing(MissingTag::L),
    MataReal::missing(MissingTag::M),
    MataReal::missing(MissingTag::N),
    MataReal::missing(MissingTag::O),
    MataReal::missing(MissingTag::P),
    MataReal::missing(MissingTag::Q),
    MataReal::missing(MissingTag::R),
    MataReal::missing(MissingTag::S),
    MataReal::missing(MissingTag::T),
    MataReal::missing(MissingTag::U),
    MataReal::missing(MissingTag::V),
    MataReal::missing(MissingTag::W),
    MataReal::missing(MissingTag::X),
    MataReal::missing(MissingTag::Y),
    MataReal::missing(MissingTag::Z),
];

/// Pre-encoded `PackedByte` missing sentinels in Stata's order (`.`..`.z`).
const PACKED_BYTE_MISSING_BY_INDEX: [PackedByte; 27] = {
    let mut lut = [PackedByte::MISSING_DOT; 27];
    let mut i = 0;
    while i < 27 {
        lut[i] = PackedByte::missing(STATA_MISSING_BY_INDEX[i]);
        i += 1;
    }
    lut
};

/// Pre-encoded `PackedInt` missing sentinels in Stata's order (`.`..`.z`).
const PACKED_INT_MISSING_BY_INDEX: [PackedInt; 27] = {
    let mut lut = [PackedInt::MISSING_DOT; 27];
    let mut i = 0;
    while i < 27 {
        lut[i] = PackedInt::missing(STATA_MISSING_BY_INDEX[i]);
        i += 1;
    }
    lut
};

/// Pre-encoded `PackedLong` missing sentinels in Stata's order (`.`..`.z`).
const PACKED_LONG_MISSING_BY_INDEX: [PackedLong; 27] = {
    let mut lut = [PackedLong::MISSING_DOT; 27];
    let mut i = 0;
    while i < 27 {
        lut[i] = PackedLong::missing(STATA_MISSING_BY_INDEX[i]);
        i += 1;
    }
    lut
};

/// Pre-encoded `PackedFloat` missing sentinels in Stata's order (`.`..`.z`).
const PACKED_FLOAT_MISSING_BY_INDEX: [PackedFloat; 27] = {
    let mut lut = [PackedFloat::MISSING_DOT; 27];
    let mut i = 0;
    while i < 27 {
        lut[i] = PackedFloat::missing(STATA_MISSING_BY_INDEX[i]);
        i += 1;
    }
    lut
};

const MAX_STATA_FLOAT_BITS: u32 = MAX_STATA_FLOAT.to_bits();

/// Cell (`n_rows * n_cols`) threshold above which bulk `gather_real` / `write_real_block`
/// dispatch across `crate::parallel::try_run_in_pool` and `gather_real` defers `MissingState`
/// stamping to lazy `has_missing()` instead of running a trailing serial full-matrix scan.
const BRIDGE_LARGE_CELL_THRESHOLD: usize = 65_536;

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_BRIDGE_CELL_THRESHOLD: usize = BRIDGE_LARGE_CELL_THRESHOLD;

/// Kernel missing code to Mata missing tag (`O(1)` lookup table).
#[inline]
#[must_use]
pub const fn missing_to_mata(missing: StataMissing) -> MissingTag {
    MATA_MISSING_BY_INDEX[missing.index()]
}

/// Mata missing tag to kernel missing code.
#[inline]
#[must_use]
pub const fn missing_from_mata(tag: MissingTag) -> StataMissing {
    STATA_MISSING_BY_INDEX[tag.index() as usize]
}

/// Kernel numeric cell to Mata real, keeping the missing tag.
#[inline]
#[must_use]
pub fn num_to_mata(value: StataNum) -> MataReal {
    match value {
        StataNum::Finite(v) => MataReal::new(v),
        StataNum::Missing(m) => MATA_REAL_MISSING_BY_INDEX[m.index()],
    }
}

/// Mata real to kernel numeric cell, keeping the missing tag.
#[inline]
#[must_use]
pub fn num_from_mata(value: MataReal) -> StataNum {
    match value.missing_tag() {
        Some(tag) => StataNum::Missing(missing_from_mata(tag)),
        None => StataNum::from_f64(value.to_stata_double()),
    }
}

/// Extract the `0..=26` missing index of a missing `MataReal` (`.`, `.a`..`.z`).
#[inline(always)]
fn mata_missing_index(x: MataReal) -> usize {
    let bits = x.to_stata_double().to_bits();
    let idx = ((bits.wrapping_sub(DOUBLE_MISSING_BASE_BITS)) >> 40) as usize;
    if idx < 27 { idx } else { 0 }
}

#[inline(always)]
fn packed_byte_to_mata(cell: PackedByte) -> MataReal {
    let raw = cell.raw();
    if raw <= MAX_STATA_BYTE {
        MataReal::new(f64::from(raw))
    } else {
        MATA_REAL_MISSING_BY_INDEX[(raw - BYTE_MISSING_BASE) as usize]
    }
}

#[inline(always)]
fn packed_int_to_mata(cell: PackedInt) -> MataReal {
    let raw = cell.raw();
    if raw <= MAX_STATA_INT {
        MataReal::new(f64::from(raw))
    } else {
        MATA_REAL_MISSING_BY_INDEX[(raw - INT_MISSING_BASE) as usize]
    }
}

#[inline(always)]
fn packed_long_to_mata(cell: PackedLong) -> MataReal {
    let raw = cell.raw();
    if raw <= MAX_STATA_LONG {
        MataReal::new(f64::from(raw))
    } else {
        MATA_REAL_MISSING_BY_INDEX[(raw - LONG_MISSING_BASE) as usize]
    }
}

#[cold]
#[inline(never)]
fn packed_float_missing_to_mata(bits: u32) -> MataReal {
    if (FLOAT_MISSING_BASE_BITS..=FLOAT_MISSING_MAX_BITS).contains(&bits)
        && ((bits - FLOAT_MISSING_BASE_BITS) & (FLOAT_MISSING_STEP_BITS - 1)) == 0
    {
        MATA_REAL_MISSING_BY_INDEX[((bits - FLOAT_MISSING_BASE_BITS) >> 11) as usize]
    } else {
        MataReal::MISSING
    }
}

#[inline(always)]
fn packed_float_to_mata(cell: PackedFloat) -> MataReal {
    let x = cell.raw();
    if x.abs() <= MAX_STATA_FLOAT {
        MataReal::new(f64::from(x) + 0.0)
    } else {
        packed_float_missing_to_mata(cell.to_bits())
    }
}

#[cold]
#[inline(never)]
fn packed_double_missing_to_mata(bits: u64) -> MataReal {
    if (DOUBLE_MISSING_BASE_BITS..=DOUBLE_MISSING_MAX_BITS).contains(&bits)
        && ((bits - DOUBLE_MISSING_BASE_BITS) & (DOUBLE_MISSING_STEP_BITS - 1)) == 0
    {
        MATA_REAL_MISSING_BY_INDEX[((bits - DOUBLE_MISSING_BASE_BITS) >> 40) as usize]
    } else {
        MataReal::MISSING
    }
}

#[inline(always)]
fn packed_double_to_mata(cell: PackedDouble) -> MataReal {
    let x = cell.raw();
    if x.abs() <= MAX_STATA_DOUBLE {
        MataReal::new(x + 0.0)
    } else {
        packed_double_missing_to_mata(cell.to_bits())
    }
}

#[inline(always)]
fn mata_to_packed_byte_finite(v: f64) -> PackedByte {
    // `v.trunc()` is in `-127..=100` iff `v` is strictly in `(-128.0, 101.0)`.
    if v > (f64::from(MIN_STATA_BYTE) - 1.0) && v < (f64::from(MAX_STATA_BYTE) + 1.0) {
        PackedByte::finite(v as i8)
    } else {
        PackedByte::MISSING_DOT
    }
}

#[inline(always)]
fn mata_to_packed_byte(x: MataReal) -> PackedByte {
    let v = x.to_stata_double();
    if v > (f64::from(MIN_STATA_BYTE) - 1.0) && v < (f64::from(MAX_STATA_BYTE) + 1.0) {
        PackedByte::finite(v as i8)
    } else if x.is_missing() {
        PACKED_BYTE_MISSING_BY_INDEX[mata_missing_index(x)]
    } else {
        PackedByte::MISSING_DOT
    }
}

#[inline(always)]
fn mata_to_packed_int_finite(v: f64) -> PackedInt {
    if v > (f64::from(MIN_STATA_INT) - 1.0) && v < (f64::from(MAX_STATA_INT) + 1.0) {
        PackedInt::finite(v as i16)
    } else {
        PackedInt::MISSING_DOT
    }
}

#[inline(always)]
fn mata_to_packed_int(x: MataReal) -> PackedInt {
    let v = x.to_stata_double();
    if v > (f64::from(MIN_STATA_INT) - 1.0) && v < (f64::from(MAX_STATA_INT) + 1.0) {
        PackedInt::finite(v as i16)
    } else if x.is_missing() {
        PACKED_INT_MISSING_BY_INDEX[mata_missing_index(x)]
    } else {
        PackedInt::MISSING_DOT
    }
}

#[inline(always)]
fn mata_to_packed_long_finite(v: f64) -> PackedLong {
    if v > (f64::from(MIN_STATA_LONG) - 1.0) && v < (f64::from(MAX_STATA_LONG) + 1.0) {
        PackedLong::finite(v as i32)
    } else {
        PackedLong::MISSING_DOT
    }
}

#[inline(always)]
fn mata_to_packed_long(x: MataReal) -> PackedLong {
    let v = x.to_stata_double();
    if v > (f64::from(MIN_STATA_LONG) - 1.0) && v < (f64::from(MAX_STATA_LONG) + 1.0) {
        PackedLong::finite(v as i32)
    } else if x.is_missing() {
        PACKED_LONG_MISSING_BY_INDEX[mata_missing_index(x)]
    } else {
        PackedLong::MISSING_DOT
    }
}

#[inline(always)]
fn mata_to_packed_float_finite(v: f64) -> PackedFloat {
    let f = v as f32;
    if (f.to_bits() & 0x7FFF_FFFF) <= MAX_STATA_FLOAT_BITS {
        PackedFloat::finite(f + 0.0)
    } else {
        PackedFloat::MISSING_DOT
    }
}

#[inline(always)]
fn mata_to_packed_float(x: MataReal) -> PackedFloat {
    if x.is_missing() {
        PACKED_FLOAT_MISSING_BY_INDEX[mata_missing_index(x)]
    } else {
        mata_to_packed_float_finite(x.to_stata_double())
    }
}

#[inline(always)]
fn mata_to_packed_double(x: MataReal) -> PackedDouble {
    // `MataReal` and `PackedDouble` share exact IEEE-754 finite & `.`..`.z` sentinel encodings
    // (all normal non-NaN doubles); adding `+0.0` canonicalizes `-0.0 -> +0.0` bit-identically
    // in a single vectorizable instruction.
    let cell = PackedDouble::from_raw(x.to_stata_double() + 0.0);
    debug_assert!(
        cell.validate(0).is_ok(),
        "non-canonical MataReal passed to mata_to_packed_double: {x:?}"
    );
    cell
}

impl From<MataError> for SessionError {
    /// Report a Mata error with its exact Stata return code.
    fn from(err: MataError) -> Self {
        match err {
            MataError::NotImplemented(what) => Self::NotImplemented {
                command: format!("mata: {what}"),
                rc: 199,
            },
            other => Self::runtime(other.stata_rc(), other.message()),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Error helpers
// ---------------------------------------------------------------------------------------------

/// The diagnostic text of a session error, without the `(r(#))` suffix.
fn session_error_text(err: &SessionError) -> String {
    match err {
        SessionError::NotImplemented { command, .. } => format!("not implemented: {command}"),
        SessionError::SyntaxError { message, .. }
        | SessionError::TypeMismatch { message, .. }
        | SessionError::MacroError { message, .. }
        | SessionError::ProgramError { message, .. }
        | SessionError::IoError { message, .. }
        | SessionError::RuntimeError { message, .. } => message.clone(),
    }
}

/// A session error reported to Mata with return code `rc`.
fn host_error(rc: i32, err: &SessionError) -> MataError {
    MataError::host(rc, session_error_text(err))
}

/// A session error reported to Mata with its own return code.
fn passthrough(err: SessionError) -> MataError {
    MataError::host(err.rc(), session_error_text(&err))
}

fn out_of_range(message: impl Into<String>) -> MataError {
    MataError::host(RC_OUT_OF_RANGE, message)
}

fn view_frame_missing(name: &str) -> MataError {
    MataError::host(RC_VIEW_FRAME, format!("frame {name} does not exist"))
}

/// Check that `view` still fits `ds`: every variable number (including virtual-column
/// component indices) and observation it maps exists (`r(3213)` / `r(3214)`, `r(3212)` when both
/// are out of range).
fn check_view_bounds_on_dataset(ds: &StataDataset, view: &ViewHandle) -> MataResult<()> {
    let n_vars = ds.n_vars();
    let vars_bad = (0..view.cols()).any(|c| match view.virtual_col(c) {
        Some(vcol) => vcol.atoms.iter().any(|a| a.var_index >= n_vars),
        None => view.col_indices()[c] >= n_vars,
    });
    let obs_bad = view.obs_extent() > ds.n_obs();
    match (vars_bad, obs_bad) {
        (false, false) => Ok(()),
        (true, true) => Err(MataError::host(
            RC_VIEW_VARS_AND_OBS,
            "view refers to variables and observations no longer in the dataset",
        )),
        (true, false) => Err(MataError::host(
            RC_VIEW_VARS,
            "view refers to a variable number beyond the last variable",
        )),
        (false, true) => Err(MataError::host(
            RC_VIEW_OBS,
            "view refers to an observation beyond the last observation",
        )),
    }
}

fn check_shape(actual: (usize, usize), expected: (usize, usize)) -> MataResult<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(MataError::Conformability(format!(
            "{} x {} value for a {} x {} destination",
            actual.0, actual.1, expected.0, expected.1
        )))
    }
}

// ---------------------------------------------------------------------------------------------
// Observation and variable resolution
// ---------------------------------------------------------------------------------------------

/// One addressed column: a plain dataset variable (`virtual_col: None`), or a virtual
/// time-series / factor-variable column (`virtual_col: Some(...)`).
#[derive(Debug, Clone)]
struct ResolvedVar {
    /// 0-based dataset index of the (primary base) variable.
    index: usize,
    /// The variable name, or the canonical operated name (`L.x`, `1b.g`, `2.g#c.x`).
    name: String,
    /// Live evaluation recipe when the column uses any FV or non-identity TS operator.
    virtual_col: Option<ViewVirtualCol>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VarResolveMode {
    /// `st_data` / `st_view`: full Stata FV + TS varlist expansion (`r(3598)` on parse/op error).
    DataOrViewNumeric,
    /// `st_sdata` / `st_sview`: plain vars (plus `c.` / identity TS like `L0.`); categorical FV
    /// and non-identity TS are `r(3598)`.
    DataOrViewString,
    /// `st_store` / `st_sstore`: plain variables only; FV / TS operators are `r(3500)`.
    Store,
}

/// 0-based index of 1-based variable number `number` (`r(3300)` when out of range).
fn var_number(n_vars: usize, number: usize) -> MataResult<usize> {
    if (1..=n_vars).contains(&number) {
        Ok(number - 1)
    } else {
        Err(out_of_range(format!(
            "variable number {number} invalid ({n_vars} variables)"
        )))
    }
}

/// 0-based index of 1-based observation number `number` (`r(3300)` when out of range).
fn obs_number(n_obs: usize, number: usize) -> MataResult<usize> {
    if (1..=n_obs).contains(&number) {
        Ok(number - 1)
    } else {
        Err(out_of_range(format!(
            "observation number {number} invalid ({n_obs} observations)"
        )))
    }
}

/// Validate a 1-based inclusive observation range `(first, last)` against `n_obs`.
/// Stata 19.5 sizes a range as `last - first + 1`: `(a, a - 1)` is valid and empty; a more
/// reversed range (`last + 1 < first`) or out-of-bounds endpoint is `r(3300)`.
fn validate_obs_range(n_obs: usize, first: usize, last: usize) -> MataResult<()> {
    if !(1..=n_obs).contains(&first) || !(1..=n_obs).contains(&last) {
        return Err(out_of_range(format!(
            "observation range ({first}, {last}) invalid ({n_obs} observations)"
        )));
    }
    if last.saturating_add(1) < first {
        return Err(out_of_range(format!(
            "observation range ({first}, {last}) is reversed"
        )));
    }
    Ok(())
}

/// Resolve `obs` into a 0-based [`ObsSelection`] without allocating a `Vec<usize>` for
/// `ObsSpec::All` or single-range `ObsSpec::Ranges`.
fn resolve_obs_spec(n_obs: usize, obs: &ObsSpec) -> MataResult<ObsSelection> {
    match obs {
        ObsSpec::All => Ok(ObsSelection::Range {
            first: 0,
            len: n_obs,
        }),
        ObsSpec::Ranges(ranges) if ranges.len() == 1 => {
            let (first, last) = ranges[0];
            validate_obs_range(n_obs, first, last)?;
            if first <= last {
                Ok(ObsSelection::Range {
                    first: first - 1,
                    len: last - first + 1,
                })
            } else {
                Ok(ObsSelection::Range { first: 0, len: 0 })
            }
        }
        ObsSpec::List(list) => Ok(ObsSelection::List(
            list.iter()
                .map(|&i| obs_number(n_obs, i))
                .collect::<MataResult<Vec<_>>>()?,
        )),
        ObsSpec::Ranges(ranges) => {
            let mut out = Vec::new();
            for &(first, last) in ranges {
                validate_obs_range(n_obs, first, last)?;
                if first <= last {
                    out.extend(first - 1..last);
                }
            }
            Ok(ObsSelection::List(out))
        }
    }
}

/// Exact variable name, else (with `allow_abbrev`) a unique abbreviation.
fn find_var(ds: &StataDataset, name: &str, allow_abbrev: bool) -> Option<usize> {
    if let Some(index) = ds.variable_index(name) {
        return Some(index);
    }
    if !allow_abbrev || name.is_empty() {
        return None;
    }
    let mut matches = ds
        .variables()
        .iter()
        .enumerate()
        .filter(|(_, v)| v.name.starts_with(name))
        .map(|(i, _)| i);
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

/// One variable named exactly or by number (`st_isnumvar(var)`, `st_vartype(var)`, ...).
fn var_ref_index(ds: &StataDataset, var: &VarRef) -> MataResult<usize> {
    match var {
        VarRef::Name(name) => ds.variable_index(name.trim()).ok_or_else(|| {
            MataError::host(RC_INVALID_VARNAME, format!("variable {name} not found"))
        }),
        VarRef::Index(number) => var_number(ds.n_vars(), *number),
    }
}

/// Resolve one plain or TS-only term (used by string-mode `st_sdata`/`st_sview` and the plain
/// fast path).
fn resolve_plain_term(ds: &StataDataset, term: &str, missing_rc: i32) -> MataResult<ResolvedVar> {
    let index = ds
        .variable_index(term)
        .ok_or_else(|| MataError::host(missing_rc, format!("variable {term} not found")))?;
    Ok(ResolvedVar {
        index,
        name: term.to_string(),
        virtual_col: None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MataFvBase {
    Default,
    Level(i64),
    Ordinal(usize),
    First,
    Last,
    Freq,
    Bn,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MataFvAtomKind {
    Cont,
    FacAll {
        base: MataFvBase,
        only: Option<Vec<i64>>,
        omit: Vec<i64>,
    },
    FacLevel {
        level: i64,
        base: bool,
        nobase: bool,
        omit: bool,
    },
}

#[derive(Debug, Clone)]
struct MataFvAtom {
    var_index: usize,
    var_name: String,
    ts_op: Option<String>,
    kind: MataFvAtomKind,
    omit: bool,
}

impl MataFvAtom {
    fn is_factor(&self) -> bool {
        !matches!(self.kind, MataFvAtomKind::Cont)
    }
}

#[derive(Debug, Clone)]
struct MataFvComp {
    var_index: usize,
    var_name: String,
    ts_op: Option<String>,
    level: Option<i64>,
    base: bool,
    bn: bool,
    omit: bool,
}

impl MataFvComp {
    fn render(&self, in_interaction: bool) -> String {
        let mut prefix = String::new();
        if let Some(level) = self.level {
            prefix.push_str(&level.to_string());
            if self.bn {
                prefix.push_str("bn");
            } else if self.base {
                prefix.push('b');
            }
            if self.omit && !self.base {
                prefix.push('o');
            }
            if let Some(ts) = &self.ts_op {
                prefix.push_str(ts);
            }
            format!("{prefix}.{}", self.var_name)
        } else {
            if in_interaction {
                prefix.push('c');
            }
            if self.omit {
                prefix.push('o');
            }
            if let Some(ts) = &self.ts_op {
                prefix.push_str(ts);
            }
            if prefix.is_empty() {
                self.var_name.clone()
            } else {
                format!("{prefix}.{}", self.var_name)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct MataFvExpTerm {
    comps: Vec<MataFvComp>,
}

impl MataFvExpTerm {
    /// Black-box Stata 19.5: a term evaluates to `0` (where non-missing) iff any component is
    /// omitted (`o.`) OR every component is a factor level marked `base && !bn` (`1b.g`,
    /// `1b.g#1b.h`).
    fn is_omitted(&self) -> bool {
        self.comps.iter().any(|c| c.omit)
            || self
                .comps
                .iter()
                .all(|c| c.level.is_some() && c.base && !c.bn)
    }

    fn mark_omitted(&mut self) {
        for c in &mut self.comps {
            if !(c.level.is_some() && c.base && !c.bn) {
                c.omit = true;
            }
        }
    }

    fn render(&self) -> String {
        let in_inter = self.comps.len() > 1;
        self.comps
            .iter()
            .map(|c| c.render(in_inter))
            .collect::<Vec<_>>()
            .join("#")
    }
}

fn split_top_delim(text: &str, delim: u8) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, b) in text.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            x if x == delim && depth == 0 => {
                out.push(&text[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&text[start..]);
    out
}

fn last_top_dot(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut found = None;
    for (i, b) in text.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'.' if depth == 0 => found = Some(i),
            _ => {}
        }
    }
    found
}

fn parse_nonneg_int_numlist(text: &str) -> MataResult<Vec<i64>> {
    let nums = crate::runtime::control_flow::expand_numlist(text.trim())
        .map_err(|err| host_error(RC_STATA_RETURNED_ERROR, &err))?;
    if nums.is_empty() {
        return Err(MataError::host(
            RC_STATA_RETURNED_ERROR,
            format!("invalid factor numlist `{text}`"),
        ));
    }
    let mut out = Vec::with_capacity(nums.len());
    for v in nums {
        if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > (i64::MAX as f64) {
            return Err(MataError::host(
                RC_STATA_RETURNED_ERROR,
                format!("invalid factor level `{v}`"),
            ));
        }
        out.push(v as i64);
    }
    Ok(out)
}

#[derive(Debug, Default)]
struct ParsedFvFlags {
    is_cont: bool,
    is_factor: bool,
    cont_omit: bool,
    base: Option<MataFvBase>,
    only: Option<Vec<i64>>,
    omit_levels: Vec<i64>,
    single_level: Option<(i64, bool, bool, bool)>,
}

fn apply_level_tail(tail: &str) -> Option<(bool, bool, bool)> {
    match tail {
        "" => Some((false, false, false)),
        "b" => Some((true, false, false)),
        "bn" => Some((false, true, false)),
        "o" => Some((false, false, true)),
        "bo" | "ob" => Some((true, false, true)),
        "bno" | "obn" => Some((false, true, true)),
        _ => None,
    }
}

fn parse_fv_only_segment(seg: &str, flags: &mut ParsedFvFlags) -> MataResult<bool> {
    let lower = seg.to_ascii_lowercase();
    match lower.as_str() {
        "c" => {
            flags.is_cont = true;
            return Ok(true);
        }
        "o" => {
            flags.cont_omit = true;
            return Ok(true);
        }
        "co" | "oc" => {
            flags.is_cont = true;
            flags.cont_omit = true;
            return Ok(true);
        }
        "i" => {
            flags.is_factor = true;
            return Ok(true);
        }
        "bn" | "ibn" => {
            flags.is_factor = true;
            flags.base = Some(MataFvBase::Bn);
            return Ok(true);
        }
        _ => {}
    }
    // Pure numeric level (`1`, `1b`, `2bn`, `99o`, `2bo`).
    if lower.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        let d = lower.bytes().take_while(u8::is_ascii_digit).count();
        let Some((base, nobase, omit)) = apply_level_tail(&lower[d..]) else {
            return Ok(false);
        };
        let level = lower[..d].parse::<i64>().map_err(|_| {
            MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid level"))
        })?;
        flags.is_factor = true;
        flags.single_level = Some((level, base, nobase, omit));
        return Ok(true);
    }
    parse_fv_only_segment_inner(seg, &lower, flags)
}

fn parse_fv_base_spec(seg: &str, inner: &str) -> MataResult<MataFvBase> {
    let t = inner.trim();
    Ok(match t {
        "first" => MataFvBase::First,
        "last" => MataFvBase::Last,
        "freq" | "frequent" => MataFvBase::Freq,
        "none" => MataFvBase::Bn,
        other if other.starts_with('#') => {
            let ord = other[1..].parse::<usize>().map_err(|_| {
                MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid base"))
            })?;
            if ord == 0 {
                return Err(MataError::host(
                    RC_STATA_RETURNED_ERROR,
                    format!("{seg} invalid base"),
                ));
            }
            MataFvBase::Ordinal(ord)
        }
        other => {
            let lvl = other.parse::<i64>().map_err(|_| {
                MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid base"))
            })?;
            if lvl < 0 {
                return Err(MataError::host(
                    RC_STATA_RETURNED_ERROR,
                    format!("{seg} invalid base"),
                ));
            }
            MataFvBase::Level(lvl)
        }
    })
}

/// Find the closing `')'` matching a leading `'('` in `s` (returns byte index of `')'`).
fn find_matching_paren(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'(') {
        return None;
    }
    let mut depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse compound single-segment factor modifiers such as `i(1 2 3)b3`, `i(1 2 3)b(last)`,
/// `i(1 2 3)bn`, `i(1 2 3)o2`, `ib2o1`, `io1b2`, `ib(freq)o1`.
fn parse_compound_fv_modifiers(
    seg: &str,
    lower: &str,
    flags: &mut ParsedFvFlags,
) -> MataResult<bool> {
    let mut rem = if let Some(r) = lower.strip_prefix('i') {
        if r.is_empty() {
            return Ok(false);
        }
        r
    } else if lower.starts_with('b') || lower.starts_with('o') {
        lower
    } else {
        return Ok(false);
    };
    let mut local_only: Option<Vec<i64>> = None;
    let mut local_base: Option<MataFvBase> = None;
    let mut local_omit: Vec<i64> = Vec::new();
    let mut consumed = 0usize;

    // Optional leading `(numlist)` immediately following `i` (e.g. `i(1 2 3)b3`).
    if lower.starts_with('i') && rem.starts_with('(') {
        let Some(end) = find_matching_paren(rem) else {
            return Ok(false);
        };
        local_only = Some(parse_nonneg_int_numlist(&rem[1..end])?);
        rem = &rem[end + 1..];
        consumed += 1;
    }

    while !rem.is_empty() {
        if let Some(after_b) = rem.strip_prefix('b') {
            if local_base.is_some() {
                return Ok(false);
            }
            if let Some(rest) = after_b.strip_prefix('n') {
                local_base = Some(MataFvBase::Bn);
                rem = rest;
            } else if after_b.starts_with('(') {
                let Some(end) = find_matching_paren(after_b) else {
                    return Ok(false);
                };
                local_base = Some(parse_fv_base_spec(seg, &after_b[1..end])?);
                rem = &after_b[end + 1..];
            } else {
                let d = after_b.bytes().take_while(u8::is_ascii_digit).count();
                if d == 0 {
                    return Ok(false);
                }
                let lvl = after_b[..d].parse::<i64>().map_err(|_| {
                    MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid base"))
                })?;
                local_base = Some(MataFvBase::Level(lvl));
                rem = &after_b[d..];
            }
            consumed += 1;
        } else if let Some(after_o) = rem.strip_prefix('o') {
            if after_o.starts_with('(') {
                let Some(end) = find_matching_paren(after_o) else {
                    return Ok(false);
                };
                local_omit.extend(parse_nonneg_int_numlist(&after_o[1..end])?);
                rem = &after_o[end + 1..];
            } else {
                let d = after_o.bytes().take_while(u8::is_ascii_digit).count();
                if d == 0 {
                    return Ok(false);
                }
                let lvl = after_o[..d].parse::<i64>().map_err(|_| {
                    MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid level"))
                })?;
                local_omit.push(lvl);
                rem = &after_o[d..];
            }
            consumed += 1;
        } else {
            return Ok(false);
        }
    }

    if consumed == 0 {
        return Ok(false);
    }
    flags.is_factor = true;
    if let Some(only) = local_only {
        flags.only = Some(only);
    }
    if let Some(b) = local_base {
        flags.base = Some(b);
    }
    flags.omit_levels.extend(local_omit);
    Ok(true)
}

fn parse_fv_only_segment_inner(
    seg: &str,
    lower: &str,
    flags: &mut ParsedFvFlags,
) -> MataResult<bool> {
    // `ib(...)`, `b(...)`, `ib#`, `b#`, `io(...)`, `o(...)`, `io#`, `o#`, `i(...)`, `i#`.
    let (prefix, rest) = if let Some(r) = lower.strip_prefix("ib") {
        ("b", r)
    } else if let Some(r) = lower.strip_prefix("io") {
        ("o", r)
    } else if let Some(r) = lower.strip_prefix('b') {
        ("b", r)
    } else if let Some(r) = lower.strip_prefix('o') {
        ("o", r)
    } else if let Some(r) = lower.strip_prefix('i') {
        ("i", r)
    } else {
        return Ok(false);
    };
    if rest.is_empty() {
        return Ok(false);
    }
    if prefix == "b" {
        if rest == "n" {
            flags.is_factor = true;
            flags.base = Some(MataFvBase::Bn);
            return Ok(true);
        }
        if let Some(inner) = rest.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
            && find_matching_paren(rest) == Some(rest.len() - 1)
        {
            flags.is_factor = true;
            flags.base = Some(parse_fv_base_spec(seg, inner)?);
            return Ok(true);
        }
        if rest.bytes().all(|b| b.is_ascii_digit()) {
            let lvl = rest.parse::<i64>().map_err(|_| {
                MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid base"))
            })?;
            flags.is_factor = true;
            flags.base = Some(MataFvBase::Level(lvl));
            return Ok(true);
        }
        return parse_compound_fv_modifiers(seg, lower, flags);
    }
    if prefix == "o" {
        if let Some(inner) = rest.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
            && find_matching_paren(rest) == Some(rest.len() - 1)
        {
            flags.is_factor = true;
            flags.omit_levels.extend(parse_nonneg_int_numlist(inner)?);
            return Ok(true);
        }
        if rest.bytes().all(|b| b.is_ascii_digit()) {
            let lvl = rest.parse::<i64>().map_err(|_| {
                MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid level"))
            })?;
            flags.is_factor = true;
            flags.omit_levels.push(lvl);
            return Ok(true);
        }
        return parse_compound_fv_modifiers(seg, lower, flags);
    }
    // `prefix == "i"`
    if let Some(inner) = rest.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
        && find_matching_paren(rest) == Some(rest.len() - 1)
    {
        let levels = parse_nonneg_int_numlist(inner)?;
        flags.is_factor = true;
        flags.only = Some(levels);
        return Ok(true);
    }
    if rest.as_bytes()[0].is_ascii_digit() {
        let d = rest.bytes().take_while(u8::is_ascii_digit).count();
        let Some((base, nobase, omit)) = apply_level_tail(&rest[d..]) else {
            return Ok(false);
        };
        let level = rest[..d].parse::<i64>().map_err(|_| {
            MataError::host(RC_STATA_RETURNED_ERROR, format!("{seg} invalid level"))
        })?;
        flags.is_factor = true;
        flags.single_level = Some((level, base, nobase, omit));
        return Ok(true);
    }
    parse_compound_fv_modifiers(seg, lower, flags)
}

fn parse_fv_op_segment(seg: &str, flags: &mut ParsedFvFlags) -> MataResult<Vec<String>> {
    if parse_fv_only_segment(seg, flags)? {
        return Ok(vec![String::new()]);
    }
    if let Some(ts) = crate::runtime::ado_loader::expand_ts_ops(seg) {
        return Ok(ts);
    }
    // Combined single-segment FV+TS (`cL`, `1bL`, `iL2`, `ib(first)L`, `cL(1/2)`) or TS+FV
    // (`L2c`, `L2o`, `L(1/2)i`).
    let mut depth = 0usize;
    for (pos, ch) in seg.char_indices() {
        if pos > 0 && depth == 0 {
            let (left, right) = seg.split_at(pos);
            let mut probe = ParsedFvFlags::default();
            if parse_fv_only_segment(left, &mut probe)?
                && let Some(ts) = crate::runtime::ado_loader::expand_ts_ops(right)
            {
                parse_fv_only_segment(left, flags)?;
                return Ok(ts);
            }
            if !right.as_bytes()[0].is_ascii_digit()
                && let Some(ts) = crate::runtime::ado_loader::expand_ts_ops(left)
            {
                let mut probe_r = ParsedFvFlags::default();
                if parse_fv_only_segment(right, &mut probe_r)? {
                    parse_fv_only_segment(right, flags)?;
                    return Ok(ts);
                }
            }
        }
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Err(MataError::host(
        RC_STATA_RETURNED_ERROR,
        format!("{seg}: invalid operator"),
    ))
}

fn validate_atom_ts(
    ds: &StataDataset,
    var_index: usize,
    var_name: &str,
    ts_raw: &str,
    is_factor: bool,
) -> MataResult<Option<String>> {
    if ts_raw.is_empty() {
        return Ok(None);
    }
    let ts_ref = parse_ts_varname(&format!("{ts_raw}.{var_name}")).ok_or_else(|| {
        MataError::host(
            RC_STATA_RETURNED_ERROR,
            format!("{ts_raw}.{var_name}: invalid time-series operator"),
        )
    })?;
    if ts_ref.chain.is_identity() {
        return Ok(None);
    }
    if ds.variables()[var_index].storage_type().is_string() {
        return Err(MataError::host(
            RC_STATA_RETURNED_ERROR,
            format!("{var_name}: string variables may not have time-series operators"),
        ));
    }
    if is_factor && !ts_ref.chain.is_pure_shift() {
        return Err(MataError::host(
            RC_STATA_RETURNED_ERROR,
            format!(
                "{ts_raw}.{var_name}: time-series difference operators not allowed on factor variables"
            ),
        ));
    }
    resolve_layout(ds).map_err(|err| host_error(RC_STATA_RETURNED_ERROR, &err))?;
    Ok(Some(ts_ref.chain.prefix()))
}

fn parse_fv_atom_options(ds: &StataDataset, raw_atom: &str) -> MataResult<Vec<MataFvAtom>> {
    let Some(dot) = last_top_dot(raw_atom) else {
        let index = ds.variable_index(raw_atom).ok_or_else(|| {
            MataError::host(
                RC_STATA_RETURNED_ERROR,
                format!("variable {raw_atom} not found"),
            )
        })?;
        return Ok(vec![MataFvAtom {
            var_index: index,
            var_name: raw_atom.to_string(),
            ts_op: None,
            kind: MataFvAtomKind::Cont,
            omit: false,
        }]);
    };
    let (ops, var_name) = (&raw_atom[..dot], &raw_atom[dot + 1..]);
    let index = ds.variable_index(var_name).ok_or_else(|| {
        MataError::host(
            RC_STATA_RETURNED_ERROR,
            format!("variable {var_name} not found"),
        )
    })?;
    let mut flags = ParsedFvFlags::default();
    let mut ts_prefixes = vec![String::new()];
    for seg in split_top_delim(ops, b'.') {
        if seg.is_empty() {
            continue;
        }
        let seg_ts = parse_fv_op_segment(seg, &mut flags)?;
        if !(seg_ts.len() == 1 && seg_ts[0].is_empty()) {
            let mut next = Vec::with_capacity(ts_prefixes.len().saturating_mul(seg_ts.len()));
            for p in &ts_prefixes {
                for s in &seg_ts {
                    next.push(format!("{p}{s}"));
                }
            }
            ts_prefixes = next;
        }
    }
    let kind = if flags.is_factor {
        if let Some((level, base, nobase, omit)) = flags.single_level {
            MataFvAtomKind::FacLevel {
                level,
                base,
                nobase,
                omit,
            }
        } else {
            MataFvAtomKind::FacAll {
                base: flags.base.unwrap_or(MataFvBase::Default),
                only: flags.only,
                omit: flags.omit_levels,
            }
        }
    } else {
        MataFvAtomKind::Cont
    };
    let is_factor = !matches!(kind, MataFvAtomKind::Cont);
    let cont_omit = !is_factor && flags.cont_omit;
    let mut out = Vec::with_capacity(ts_prefixes.len());
    for ts_raw in ts_prefixes {
        let ts_op = validate_atom_ts(ds, index, var_name, &ts_raw, is_factor)?;
        out.push(MataFvAtom {
            var_index: index,
            var_name: var_name.to_string(),
            ts_op,
            kind: kind.clone(),
            omit: cont_omit,
        });
    }
    Ok(out)
}

fn fvset_base_for_var(ds: &StataDataset, var_name: &str) -> MataFvBase {
    let Some(raw) = ds.characteristic(var_name, "_fv_base") else {
        return MataFvBase::First;
    };
    // Stata 19.5: `_fv_base` characteristic values are case-sensitive (e.g. `"LAST"` is ignored).
    match raw.trim() {
        "first" | "" => MataFvBase::First,
        "last" => MataFvBase::Last,
        "freq" | "frequent" => MataFvBase::Freq,
        "none" => MataFvBase::Bn,
        other => other
            .parse::<i64>()
            .ok()
            .filter(|&v| v >= 0)
            .map_or(MataFvBase::First, MataFvBase::Level),
    }
}

/// Read numeric cell values of `(var_index, ts_op)` over the entire dataset (`None` = missing).
/// Rejects string variables with `r(3598)`.
fn factor_atom_values(
    ds: &StataDataset,
    var_index: usize,
    var_name: &str,
    ts_op: Option<&str>,
) -> MataResult<Vec<Option<f64>>> {
    let var = &ds.variables()[var_index];
    if var.storage_type().is_string() {
        return Err(MataError::host(
            RC_STATA_RETURNED_ERROR,
            format!("{var_name}: string variables may not be used as factor variables"),
        ));
    }
    let owned: Option<ColumnData> = if let Some(op) = ts_op {
        let ts_ref = parse_ts_varname(&format!("{op}.{var_name}")).ok_or_else(|| {
            MataError::host(
                RC_STATA_RETURNED_ERROR,
                format!("{op}.{var_name}: invalid time-series operator"),
            )
        })?;
        Some(ts_column(ds, &ts_ref).map_err(|err| host_error(RC_STATA_RETURNED_ERROR, &err))?)
    } else {
        None
    };
    let col = owned.as_ref().unwrap_or_else(|| var.data());
    let n = ds.n_obs();
    let mut vals = Vec::with_capacity(n);
    for row in 0..n {
        let v = real_cell_fast(col, row);
        vals.push(v.value());
    }
    Ok(vals)
}

struct FactorLevelsData {
    levels: Vec<i64>,
    freqs: Vec<usize>,
    values: Vec<Option<f64>>,
}

/// O(1) validation for a `st_view`/`st_sview` `selectvar` (rejects string variables with
/// `r(3598)`, unknown names with `r(3500)`, and out-of-range indices with `r(3300)` without
/// allocating a per-observation mask).
fn validate_view_selectvar(session: &StataSession, select: Option<&SelectVar>) -> MataResult<()> {
    let Some(select) = select else {
        return Ok(());
    };
    let ds = session.dataset();
    match select {
        SelectVar::ExcludeMissing | SelectVar::ESample => Ok(()),
        SelectVar::Name(name) => {
            let index = find_var(ds, name.trim(), true).ok_or_else(|| {
                MataError::host(RC_INVALID_VARNAME, format!("variable {name} not found"))
            })?;
            if ds.variables()[index].storage_type().is_string() {
                return Err(MataError::host(
                    RC_STATA_RETURNED_ERROR,
                    format!("selectvar {}: type mismatch", ds.variables()[index].name),
                ));
            }
            Ok(())
        }
        SelectVar::Index(number) => {
            let index = var_number(ds.n_vars(), *number)?;
            if ds.variables()[index].storage_type().is_string() {
                return Err(MataError::host(
                    RC_STATA_RETURNED_ERROR,
                    format!("selectvar {}: type mismatch", ds.variables()[index].name),
                ));
            }
            Ok(())
        }
    }
}

/// Build a per-observation boolean mask for a `st_view`/`st_sview` `selectvar`.
///
/// Black-box Stata 19.5 rules:
/// - `None` or `SelectVar::ExcludeMissing` (`0`): returns `Ok(None)` (factor levels discovered
///   over the full dataset).
/// - `SelectVar::Name` / `SelectVar::Index`: must be a numeric variable (`r(3598)` for strings,
///   `r(3500)` for unknown names, `r(3300)` for out-of-range indices); every nonzero value
///   (including missing values `.`, `.a`..`.z`) selects the observation.
/// - `SelectVar::ESample`: selects observations in `session.e_sample()`.
fn resolve_view_select_mask(
    session: &StataSession,
    select: Option<&SelectVar>,
) -> MataResult<Option<Vec<bool>>> {
    let Some(select) = select else {
        return Ok(None);
    };
    let ds = session.dataset();
    let n_obs = ds.n_obs();
    match select {
        SelectVar::ExcludeMissing => Ok(None),
        SelectVar::Name(name) => {
            let index = find_var(ds, name.trim(), true).ok_or_else(|| {
                MataError::host(RC_INVALID_VARNAME, format!("variable {name} not found"))
            })?;
            select_mask_from_column(&ds.variables()[index].name, ds.variables()[index].data())
                .map(Some)
        }
        SelectVar::Index(number) => {
            let index = var_number(ds.n_vars(), *number)?;
            select_mask_from_column(&ds.variables()[index].name, ds.variables()[index].data())
                .map(Some)
        }
        SelectVar::ESample => {
            let sample = session.e_sample().unwrap_or(&[]);
            Ok(Some(
                (0..n_obs)
                    .map(|row| sample.get(row).copied().unwrap_or(false))
                    .collect(),
            ))
        }
    }
}

/// Validate a `st_view`/`st_sview` `selectvar` column and produce its row-selection mask.
/// String variables are rejected with `r(3598)` (matching Stata 19.5 `st_view`/`st_sview`).
fn select_mask_from_column(name: &str, col: &ColumnData) -> MataResult<Vec<bool>> {
    match col {
        ColumnData::Byte(v) => Ok(v.as_slice().iter().map(|c| c.raw() != 0i8).collect()),
        ColumnData::Int(v) => Ok(v.as_slice().iter().map(|c| c.raw() != 0i16).collect()),
        ColumnData::Long(v) => Ok(v.as_slice().iter().map(|c| c.raw() != 0i32).collect()),
        ColumnData::Float(v) => Ok(v.as_slice().iter().map(|c| c.raw() != 0.0f32).collect()),
        ColumnData::Double(v) => Ok(v.as_slice().iter().map(|c| c.raw() != 0.0f64).collect()),
        ColumnData::Str(_) | ColumnData::StrL(_) => Err(MataError::host(
            RC_STATA_RETURNED_ERROR,
            format!("selectvar {name}: type mismatch"),
        )),
    }
}

/// Collect sorted distinct non-negative integer levels and frequency counts over the full dataset
/// (when `select_mask` is `None`) or strictly over selected rows (when `select_mask` is `Some`).
fn collect_factor_levels(
    ds: &StataDataset,
    var_index: usize,
    var_name: &str,
    ts_op: Option<&str>,
    select_mask: Option<&[bool]>,
) -> MataResult<FactorLevelsData> {
    let values = factor_atom_values(ds, var_index, var_name, ts_op)?;
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    for (row, v) in values.iter().enumerate() {
        if select_mask.is_some_and(|m| !m.get(row).copied().unwrap_or(false)) {
            continue;
        }
        if let Some(x) = *v {
            if !x.is_finite() || x < 0.0 || x.fract() != 0.0 || x > (i64::MAX as f64) {
                return Err(MataError::host(
                    RC_STATA_RETURNED_ERROR,
                    format!(
                        "{var_name}: factor variables may not contain noninteger or negative values"
                    ),
                ));
            }
            *counts.entry(x as i64).or_default() += 1;
        }
    }
    let levels = counts.keys().copied().collect();
    let freqs = counts.values().copied().collect();
    Ok(FactorLevelsData {
        levels,
        freqs,
        values,
    })
}

/// Per-variable `(var_index, ts_op)` level-set policy derived across all terms in the varlist.
///
/// Black-box Stata 19.5 rules:
/// - `fvset base #` (no explicit `ib#.` operator on any `FacAll` term for the variable) ALWAYS
///   inserts the absent base level into `i.` main effects AND `#`/`##` interactions alike.
/// - An explicit `ib#.` operator shares its base across all `FacAll { only: None }` terms for
///   that variable, and inserts an absent base level IFF the variable's FIRST occurrence in the
///   varlist was a lone non-`##` main effect AND a lone non-`##` main effect specified an explicit
///   base (`ib3.g c.x ib3.g#c.x` inserts `3b` in both blocks; `ib3.g#c.x`, `ib3.g#c.x ib3.g`,
///   `i.g ib3.g#c.x`, and `ib3.g##c.x` all omit absent `3`).
/// - `io#` / `io(numlist)` applies ONLY to lone non-`##` main effects (ignored inside `#` and both
///   blocks of `##`).
#[derive(Debug, Default, Clone, Copy)]
struct VarFvPolicy {
    first_seen_lone_main: Option<bool>,
    explicit_base: Option<MataFvBase>,
    lone_main_has_explicit_base: bool,
    has_main: bool,
}

impl VarFvPolicy {
    fn record(&mut self, is_main_term: bool, is_lone_main: bool, atom: &MataFvAtom) {
        if is_main_term {
            self.has_main = true;
        }
        if self.first_seen_lone_main.is_none() {
            self.first_seen_lone_main = Some(is_lone_main);
        }
        if let MataFvAtomKind::FacAll {
            base, only: None, ..
        } = &atom.kind
            && *base != MataFvBase::Default
        {
            self.explicit_base = Some(*base);
            if is_lone_main {
                self.lone_main_has_explicit_base = true;
            }
        }
    }

    fn insert_absent_explicit_base(&self) -> bool {
        self.first_seen_lone_main == Some(true) && self.lone_main_has_explicit_base
    }
}

/// Check whether a varlist chunk contains a top-level `#`/`##` interaction operator outside
/// parentheses (so `ib(#2).g` is NOT misclassified as an interaction).
fn has_top_level_hash(s: &str) -> bool {
    let mut depth = 0usize;
    for ch in s.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '#' if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

/// Split a joined Stata varlist into self-contained top-level chunks (preserving parentheses,
/// range dashes `v1 - v2`, and `#`/`##` interactions) so we can distinguish lone main effects from
/// main-effect blocks expanded out of `##`.
fn split_top_varlist_chunks(joined: &str) -> Vec<String> {
    let mut raw: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in joined.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            c if c.is_ascii_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    raw.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        raw.push(cur);
    }
    let mut chunks: Vec<String> = Vec::with_capacity(raw.len());
    for tok in raw {
        let joins_prev = tok == "-"
            || tok.starts_with('-')
            || tok.starts_with('#')
            || chunks
                .last()
                .is_some_and(|p| p.ends_with('-') || p.ends_with('#'));
        if joins_prev && let Some(prev) = chunks.last_mut() {
            prev.push(' ');
            prev.push_str(&tok);
        } else {
            chunks.push(tok);
        }
    }
    chunks
}

/// Expand one factor atom's levels into `(level, base, bn, omit)` descriptors over the dataset
/// (or the selected `st_view` sample when `select_mask` is `Some`).
fn expand_atom_levels(
    ds: &StataDataset,
    atom: &MataFvAtom,
    select_mask: Option<&[bool]>,
    in_interaction: bool,
    apply_omit: bool,
    policy: VarFvPolicy,
) -> MataResult<Vec<(i64, bool, bool, bool)>> {
    match &atom.kind {
        MataFvAtomKind::Cont => Ok(Vec::new()),
        MataFvAtomKind::FacLevel {
            level,
            base,
            nobase,
            omit,
        } => {
            // Still validate that the underlying variable is numeric and non-negative integer
            // over the active sample.
            collect_factor_levels(
                ds,
                atom.var_index,
                &atom.var_name,
                atom.ts_op.as_deref(),
                select_mask,
            )?;
            Ok(vec![(*level, *base && !*nobase, *nobase, *omit)])
        }
        MataFvAtomKind::FacAll { base, only, omit } => {
            let FactorLevelsData {
                levels: sample_levels,
                freqs: sample_counts,
                ..
            } = collect_factor_levels(
                ds,
                atom.var_index,
                &atom.var_name,
                atom.ts_op.as_deref(),
                select_mask,
            )?;
            let freq_map: BTreeMap<i64, usize> = sample_levels
                .iter()
                .copied()
                .zip(sample_counts.iter().copied())
                .collect();
            let sample_was_empty = sample_levels.is_empty();
            let mut levels: Vec<i64>;
            if let Some(only) = only {
                levels = only.clone();
                levels.sort_unstable();
                levels.dedup();
                if levels.is_empty() {
                    return Ok(vec![(0, false, false, true)]);
                }
            } else {
                levels = sample_levels.clone();
                if sample_was_empty {
                    levels.push(0);
                }
                if apply_omit {
                    for &ov in omit {
                        if !levels.contains(&ov) {
                            let pos = levels.partition_point(|&l| l < ov);
                            levels.insert(pos, ov);
                        }
                    }
                }
            }
            let (effective_base, from_fvset) = if only.is_some() {
                match *base {
                    MataFvBase::Default => (fvset_base_for_var(ds, &atom.var_name), true),
                    other => (other, false),
                }
            } else if let Some(explicit) = policy.explicit_base {
                (explicit, false)
            } else {
                match *base {
                    MataFvBase::Default => (fvset_base_for_var(ds, &atom.var_name), true),
                    other => (other, false),
                }
            };
            let insert_absent_base = if only.is_some() {
                !in_interaction
            } else if from_fvset {
                true
            } else {
                policy.insert_absent_explicit_base()
            };
            // Inside standalone `#` interactions on an explicit numlist (`i(2 3).g#i.h`, with no
            // main effect for the variable) under default/`fvset` base, Stata resolves the base
            // against the variable's full sample levels and marks a listed level as base only if
            // that variable base appears in the numlist. When a main effect IS present (`##` or
            // explicit main), the base comes from the numlist itself.
            let base_pool: &[i64] =
                if only.is_some() && in_interaction && from_fvset && !policy.has_main {
                    &sample_levels
                } else {
                    &levels
                };
            let base_level = match effective_base {
                MataFvBase::Bn => None,
                MataFvBase::Level(v) => {
                    if insert_absent_base && !levels.contains(&v) {
                        let pos = levels.partition_point(|&l| l < v);
                        levels.insert(pos, v);
                    }
                    levels.contains(&v).then_some(v)
                }
                _ if base_pool.len() <= 1 => None,
                MataFvBase::Default | MataFvBase::First => {
                    let v = base_pool[0];
                    levels.contains(&v).then_some(v)
                }
                MataFvBase::Last => base_pool.last().copied().filter(|v| levels.contains(v)),
                MataFvBase::Ordinal(k) => {
                    let Some(&lvl) = base_pool.get(k - 1) else {
                        return Err(MataError::host(
                            RC_STATA_RETURNED_ERROR,
                            format!("{}: invalid base level #{k}", atom.var_name),
                        ));
                    };
                    levels.contains(&lvl).then_some(lvl)
                }
                MataFvBase::Freq => {
                    let mut best = 0usize;
                    let mut best_cnt = *freq_map.get(&base_pool[0]).unwrap_or(&0);
                    for (i, &l) in base_pool.iter().enumerate().skip(1) {
                        let c = *freq_map.get(&l).unwrap_or(&0);
                        if c > best_cnt {
                            best = i;
                            best_cnt = c;
                        }
                    }
                    let v = base_pool[best];
                    levels.contains(&v).then_some(v)
                }
            };
            if only.is_none()
                && sample_was_empty
                && levels.len() == 1
                && base_level.is_none()
                && !(apply_omit && omit.contains(&0))
            {
                return Ok(vec![(0, false, false, true)]);
            }
            Ok(levels
                .iter()
                .enumerate()
                .map(|(i, &l)| {
                    let is_base = base_level == Some(l);
                    let bn = matches!(effective_base, MataFvBase::Bn) && i == 0;
                    let op_omit = apply_omit && omit.contains(&l) && !is_base;
                    let absent_omit = !freq_map.contains_key(&l) && !is_base;
                    (l, is_base, bn, op_omit || absent_omit)
                })
                .collect())
        }
    }
}

fn fv_term_signature(
    comps: &[(usize, Option<String>, bool)],
) -> Vec<(usize, Option<String>, bool)> {
    let mut s = comps.to_vec();
    s.sort();
    s.dedup();
    s
}

/// Expand a Stata FV + TS varlist for numeric `st_data()` / `st_view()` following exact Stata 19.5
/// `fvexpand` semantics (over the full dataset for `st_data`, or restricted to `selectvar != 0`
/// for `st_view` when `select_for_view` is `Some`).
fn expand_mata_fv_varlist(
    session: &StataSession,
    joined: &str,
    select_for_view: Option<&SelectVar>,
) -> MataResult<Vec<ResolvedVar>> {
    let ds = session.dataset();
    let rules = VarlistRules { ts: true, fv: true };
    let chunks = split_top_varlist_chunks(joined);
    let mut expanded_tokens: Vec<(String, bool)> = Vec::new();
    for chunk in &chunks {
        let origin_is_interaction = has_top_level_hash(chunk);
        let toks = expand_varlist(session, chunk, rules)
            .map_err(|err| host_error(RC_STATA_RETURNED_ERROR, &err))?;
        for tok in toks {
            expanded_tokens.push((tok, origin_is_interaction));
        }
    }
    // Resolve the view selection mask AFTER `expand_varlist` so invalid variable names still
    // report `r(3598)` ahead of `r(3500)` on an invalid `selectvar` (matching Stata 19.5).
    let select_mask = resolve_view_select_mask(session, select_for_view)?;
    let mask_ref = select_mask.as_deref();

    // 1. Parse each `#`-separated term, expanding any inner TS ranges (`L(1/2).i.g`, `cL(1/2).x`),
    //    and record per-variable `(var_index, ts_op)` first-occurrence / explicit-base policy.
    let mut terms: Vec<(Vec<MataFvAtom>, bool)> = Vec::with_capacity(expanded_tokens.len());
    let mut var_policies: BTreeMap<(usize, Option<String>), VarFvPolicy> = BTreeMap::new();
    for (tok, origin_is_interaction) in &expanded_tokens {
        let pieces = split_top_delim(tok, b'#');
        let mut combos: Vec<Vec<MataFvAtom>> = vec![Vec::new()];
        for piece in pieces {
            let options = parse_fv_atom_options(ds, piece)?;
            let mut next = Vec::with_capacity(combos.len().saturating_mul(options.len()));
            for base_t in &combos {
                for opt in &options {
                    let mut t = base_t.clone();
                    t.push(opt.clone());
                    next.push(t);
                }
            }
            combos = next;
        }
        // Collapse repeated factor atoms inside an interaction (`i.g#i.g` -> `i.g`) and put
        // factor components before continuous components.
        for t in combos {
            let mut dedup: Vec<MataFvAtom> = Vec::with_capacity(t.len());
            for a in t {
                if a.is_factor()
                    && dedup
                        .iter()
                        .any(|b| b.is_factor() && b.var_index == a.var_index && b.ts_op == a.ts_op)
                {
                    continue;
                }
                dedup.push(a);
            }
            let (mut facs, conts): (Vec<_>, Vec<_>) =
                dedup.into_iter().partition(MataFvAtom::is_factor);
            facs.extend(conts);
            let is_main_term = facs.len() == 1 && facs[0].is_factor();
            let is_lone_main = is_main_term && !*origin_is_interaction;
            for a in &facs {
                if a.is_factor() {
                    var_policies
                        .entry((a.var_index, a.ts_op.clone()))
                        .or_default()
                        .record(is_main_term, is_lone_main, a);
                }
            }
            terms.push((facs, *origin_is_interaction));
        }
    }

    // 2. Merge repeated main-effect factor terms for the same `(var_index, ts_op)` (keeping
    //    first-seen position), and deduplicate repeated interaction terms (e.g., `i.g#c.x i.g#c.x`),
    //    matching Stata 19.5 `fvexpand`.
    enum Entry {
        Main {
            var_index: usize,
            var_name: String,
            ts_op: Option<String>,
            atoms: Vec<(MataFvAtom, bool)>,
        },
        Other(Vec<MataFvAtom>),
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(terms.len());
    type InterKey = Vec<(usize, Option<String>, bool, Option<i64>)>;
    let mut seen_interactions: BTreeSet<InterKey> = BTreeSet::new();
    for (t, origin_is_interaction) in terms {
        if t.len() == 1 && t[0].is_factor() {
            let key_idx = t[0].var_index;
            let key_ts = t[0].ts_op.clone();
            if let Some(Entry::Main { atoms, .. }) = entries.iter_mut().find(|e| {
                matches!(e, Entry::Main { var_index, ts_op, .. } if *var_index == key_idx && *ts_op == key_ts)
            }) {
                atoms.push((t.into_iter().next().expect("len == 1"), origin_is_interaction));
                continue;
            }
            let atom = t.into_iter().next().expect("len == 1");
            entries.push(Entry::Main {
                var_index: atom.var_index,
                var_name: atom.var_name.clone(),
                ts_op: atom.ts_op.clone(),
                atoms: vec![(atom, origin_is_interaction)],
            });
        } else {
            if t.len() > 1 {
                let mut key: InterKey = t
                    .iter()
                    .map(|a| {
                        let lvl = match a.kind {
                            MataFvAtomKind::FacLevel { level, .. } => Some(level),
                            _ => None,
                        };
                        (a.var_index, a.ts_op.clone(), a.is_factor(), lvl)
                    })
                    .collect();
                key.sort();
                if !seen_interactions.insert(key) {
                    continue;
                }
            }
            entries.push(Entry::Other(t));
        }
    }

    // 3. Collect presence signatures for structural omission in interactions (`i.g##c.x`, `i.g##i.h`).
    let mut present: BTreeSet<Vec<(usize, Option<String>, bool)>> = BTreeSet::new();
    for e in &entries {
        let sig: Vec<(usize, Option<String>, bool)> = match e {
            Entry::Main {
                var_index, ts_op, ..
            } => vec![(*var_index, ts_op.clone(), true)],
            Entry::Other(t) => t
                .iter()
                .map(|a| (a.var_index, a.ts_op.clone(), a.is_factor()))
                .collect(),
        };
        present.insert(fv_term_signature(&sig));
    }

    // 4. Expand entries into `MataFvExpTerm` columns.
    let mut expanded: Vec<MataFvExpTerm> = Vec::new();
    for e in entries {
        match e {
            Entry::Main {
                var_index,
                var_name,
                ts_op,
                atoms,
            } => {
                let policy = var_policies
                    .get(&(var_index, ts_op.clone()))
                    .copied()
                    .unwrap_or_default();
                let has_explicit_level = atoms
                    .iter()
                    .any(|(a, _)| matches!(a.kind, MataFvAtomKind::FacLevel { .. }));
                let sample_data =
                    collect_factor_levels(ds, var_index, &var_name, ts_op.as_deref(), mask_ref)?;
                let freq_map: BTreeMap<i64, usize> = sample_data
                    .levels
                    .iter()
                    .copied()
                    .zip(sample_data.freqs.iter().copied())
                    .collect();
                let levels: Vec<(i64, bool, bool, bool)> = if !has_explicit_level {
                    // Merge multiple `FacAll` specs on the same variable (e.g. `i.g ib2.g` ->
                    // later explicit base overrides `Default`, lone non-`##` omitted levels union).
                    let mut merged_base = MataFvBase::Default;
                    let mut merged_only: Option<Vec<i64>> = None;
                    let mut merged_omit: Vec<i64> = Vec::new();
                    for (a, from_inter) in &atoms {
                        if let MataFvAtomKind::FacAll { base, only, omit } = &a.kind {
                            if *base != MataFvBase::Default {
                                merged_base = *base;
                            }
                            if let Some(o) = only {
                                match &mut merged_only {
                                    Some(acc) => {
                                        for &v in o {
                                            if !acc.contains(&v) {
                                                acc.push(v);
                                            }
                                        }
                                    }
                                    None => merged_only = Some(o.clone()),
                                }
                            }
                            if !*from_inter {
                                for &v in omit {
                                    if !merged_omit.contains(&v) {
                                        merged_omit.push(v);
                                    }
                                }
                            }
                        }
                    }
                    let apply_omit = !merged_omit.is_empty();
                    let merged_atom = MataFvAtom {
                        var_index,
                        var_name: var_name.clone(),
                        ts_op: ts_op.clone(),
                        kind: MataFvAtomKind::FacAll {
                            base: merged_base,
                            only: merged_only,
                            omit: merged_omit,
                        },
                        omit: false,
                    };
                    expand_atom_levels(ds, &merged_atom, mask_ref, false, apply_omit, policy)?
                } else {
                    // Merge explicit `FacLevel` atoms (`1.g`, `3b.g`) together with any explicit
                    // `i(numlist)` (`FacAll { only: Some(_) }`) on the same variable (`i(1 2).g 3.g`),
                    // while plain `i.g` alongside `9.g` yields only the explicit levels (`9o.g`).
                    let mut lv: Vec<(i64, bool, bool, bool)> = Vec::new();
                    let mut merge_entry = |entry: (i64, bool, bool, bool)| {
                        if let Some(existing) = lv.iter_mut().find(|x| x.0 == entry.0) {
                            existing.1 |= entry.1;
                            existing.2 |= entry.2;
                            existing.3 |= entry.3;
                            if existing.2 {
                                existing.1 = false;
                            }
                        } else {
                            lv.push(entry);
                        }
                    };
                    let mut explicit_base_spec: Option<MataFvBase> = None;
                    for (a, _) in &atoms {
                        match &a.kind {
                            MataFvAtomKind::FacLevel { .. } => {
                                for l in expand_atom_levels(ds, a, mask_ref, false, false, policy)?
                                {
                                    merge_entry(l);
                                }
                            }
                            MataFvAtomKind::FacAll {
                                base,
                                only: Some(list),
                                omit,
                            } => {
                                if *base != MataFvBase::Default {
                                    explicit_base_spec = Some(*base);
                                }
                                for &lvl in list {
                                    merge_entry((lvl, false, false, omit.contains(&lvl)));
                                }
                            }
                            MataFvAtomKind::FacAll { only: None, .. } | MataFvAtomKind::Cont => {}
                        }
                    }
                    lv.sort_by_key(|x| x.0);
                    let any_flag = lv.iter().any(|l| l.1 || l.2);
                    if !any_flag {
                        let effective_base =
                            explicit_base_spec.unwrap_or_else(|| fvset_base_for_var(ds, &var_name));
                        match effective_base {
                            MataFvBase::Bn => {
                                if let Some(first) = lv.first_mut() {
                                    first.2 = true;
                                }
                            }
                            MataFvBase::Level(v) => {
                                if let Some(entry) = lv.iter_mut().find(|x| x.0 == v) {
                                    entry.1 = true;
                                    entry.3 = false;
                                } else {
                                    let pos = lv.partition_point(|x| x.0 < v);
                                    lv.insert(pos, (v, true, false, false));
                                }
                            }
                            _ if lv.len() < 2 => {}
                            MataFvBase::Default | MataFvBase::First => {
                                lv[0].1 = true;
                            }
                            MataFvBase::Last => {
                                if let Some(last) = lv.last_mut() {
                                    last.1 = true;
                                }
                            }
                            MataFvBase::Ordinal(k) => {
                                let Some(entry) = lv.get_mut(k - 1) else {
                                    return Err(MataError::host(
                                        RC_STATA_RETURNED_ERROR,
                                        format!("{var_name}: invalid base level #{k}"),
                                    ));
                                };
                                entry.1 = true;
                            }
                            MataFvBase::Freq => {
                                let mut best = 0usize;
                                let mut best_cnt = *freq_map.get(&lv[0].0).unwrap_or(&0);
                                for (i, item) in lv.iter().enumerate().skip(1) {
                                    let c = *freq_map.get(&item.0).unwrap_or(&0);
                                    if c > best_cnt {
                                        best = i;
                                        best_cnt = c;
                                    }
                                }
                                lv[best].1 = true;
                            }
                        }
                    }
                    lv
                };
                for (level, base, bn, omit) in levels {
                    let empty = has_explicit_level && !freq_map.contains_key(&level);
                    let mut comp = MataFvComp {
                        var_index,
                        var_name: var_name.clone(),
                        ts_op: ts_op.clone(),
                        level: Some(level),
                        base,
                        bn,
                        omit,
                    };
                    if empty && !base {
                        comp.omit = true;
                    }
                    expanded.push(MataFvExpTerm { comps: vec![comp] });
                }
            }
            Entry::Other(t) => {
                let in_interaction = t.len() > 1;
                let mut cells: Vec<Vec<MataFvComp>> = vec![Vec::new()];
                for a in &t {
                    let options: Vec<MataFvComp> = if a.is_factor() {
                        let policy = var_policies
                            .get(&(a.var_index, a.ts_op.clone()))
                            .copied()
                            .unwrap_or_default();
                        expand_atom_levels(ds, a, mask_ref, in_interaction, false, policy)?
                            .into_iter()
                            .map(|(level, base, bn, omit)| MataFvComp {
                                var_index: a.var_index,
                                var_name: a.var_name.clone(),
                                ts_op: a.ts_op.clone(),
                                level: Some(level),
                                base,
                                bn,
                                omit,
                            })
                            .collect()
                    } else {
                        vec![MataFvComp {
                            var_index: a.var_index,
                            var_name: a.var_name.clone(),
                            ts_op: a.ts_op.clone(),
                            level: None,
                            base: false,
                            bn: false,
                            omit: a.omit,
                        }]
                    };
                    let mut next = Vec::with_capacity(cells.len().saturating_mul(options.len()));
                    for cell in &cells {
                        for o in &options {
                            let mut c2 = cell.clone();
                            c2.push(o.clone());
                            next.push(c2);
                        }
                    }
                    cells = next;
                }
                type FacValEntry = ((usize, Option<String>), Vec<Option<f64>>);
                let factor_values: Vec<FacValEntry> = t
                    .iter()
                    .filter(|a| a.is_factor())
                    .map(|a| {
                        let vals = collect_factor_levels(
                            ds,
                            a.var_index,
                            &a.var_name,
                            a.ts_op.as_deref(),
                            mask_ref,
                        )?
                        .values;
                        Ok(((a.var_index, a.ts_op.clone()), vals))
                    })
                    .collect::<MataResult<_>>()?;
                let n_obs = ds.n_obs();
                for comps in cells {
                    let mut term = MataFvExpTerm { comps };
                    if term.comps.len() > 1 {
                        let rest: Vec<(usize, Option<String>, bool)> = term
                            .comps
                            .iter()
                            .filter(|c| !(c.level.is_some() && c.base && !c.bn))
                            .map(|c| (c.var_index, c.ts_op.clone(), c.level.is_some()))
                            .collect();
                        let has_base = rest.len() < term.comps.len();
                        if has_base
                            && !rest.is_empty()
                            && present.contains(&fv_term_signature(&rest))
                        {
                            term.mark_omitted();
                        }
                        let factor_comps: Vec<&MataFvComp> =
                            term.comps.iter().filter(|c| c.level.is_some()).collect();
                        if factor_comps.len() >= 2 {
                            let any = (0..n_obs).any(|row| {
                                if mask_ref.is_some_and(|m| !m.get(row).copied().unwrap_or(false)) {
                                    return false;
                                }
                                factor_comps.iter().all(|c| {
                                    factor_values
                                        .iter()
                                        .find(|((vi, ts), _)| *vi == c.var_index && *ts == c.ts_op)
                                        .and_then(|(_, vals)| vals[row])
                                        == c.level.map(|l| l as f64)
                                })
                            });
                            if !any {
                                term.mark_omitted();
                            }
                        }
                    }
                    expanded.push(term);
                }
            }
        }
    }

    // 5. Convert each expanded term into a plain (`virtual_col: None`) or virtual `ResolvedVar`.
    let mut out = Vec::with_capacity(expanded.len());
    for term in expanded {
        let omitted = term.is_omitted();
        if term.comps.len() == 1
            && term.comps[0].level.is_none()
            && term.comps[0].ts_op.is_none()
            && !omitted
        {
            let c = &term.comps[0];
            out.push(ResolvedVar {
                index: c.var_index,
                name: c.var_name.clone(),
                virtual_col: None,
            });
        } else {
            let name = term.render();
            let primary_index = term.comps[0].var_index;
            let atoms = term
                .comps
                .into_iter()
                .map(|c| ViewVirtualAtom {
                    var_index: c.var_index,
                    ts_op: c.ts_op,
                    level: c.level,
                })
                .collect();
            out.push(ResolvedVar {
                index: primary_index,
                name,
                virtual_col: Some(ViewVirtualCol { atoms, omitted }),
            });
        }
    }
    Ok(out)
}

/// The columns addressed by `vars`, in order (repeats allowed). Varlist expansion failures
/// report `missing_rc`.
fn resolve_vars(
    session: &StataSession,
    vars: &VarSpec,
    missing_rc: i32,
    mode: VarResolveMode,
    select_for_view: Option<&SelectVar>,
) -> MataResult<Vec<ResolvedVar>> {
    let ds = session.dataset();
    match vars {
        VarSpec::Indices(numbers) => numbers
            .iter()
            .map(|&number| {
                let index = var_number(ds.n_vars(), number)?;
                Ok(ResolvedVar {
                    index,
                    name: ds.variables()[index].name.clone(),
                    virtual_col: None,
                })
            })
            .collect(),
        VarSpec::Names(texts) => {
            let joined = texts
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if joined.is_empty() {
                return Ok(Vec::new());
            }
            if !joined.contains(['.', '#']) {
                let terms = expand_varlist(
                    session,
                    &joined,
                    VarlistRules {
                        ts: false,
                        fv: false,
                    },
                )
                .map_err(|err| host_error(missing_rc, &err))?;
                return terms
                    .iter()
                    .map(|term| resolve_plain_term(ds, term, missing_rc))
                    .collect();
            }
            match mode {
                VarResolveMode::Store => {
                    let terms = expand_varlist(
                        session,
                        &joined,
                        VarlistRules {
                            ts: false,
                            fv: false,
                        },
                    )
                    .map_err(|err| host_error(missing_rc, &err))?;
                    terms
                        .iter()
                        .map(|term| resolve_plain_term(ds, term, missing_rc))
                        .collect()
                }
                VarResolveMode::DataOrViewString => {
                    // Black-box Stata 19.5: `st_sdata`/`st_sview` allow `c.` and identity TS
                    // (`L0.`) on any variable (stripping to the plain variable), and reject
                    // categorical FV, `o.`, `#`, and non-identity TS with `r(3598)`.
                    let terms =
                        expand_varlist(session, &joined, VarlistRules { ts: true, fv: true })
                            .map_err(|err| host_error(missing_rc, &err))?;
                    let mut out = Vec::with_capacity(terms.len());
                    for tok in terms {
                        if tok.contains('#') {
                            return Err(MataError::host(
                                missing_rc,
                                "factor-variable and time-series operators not allowed",
                            ));
                        }
                        let atoms = parse_fv_atom_options(ds, &tok)?;
                        for atom in atoms {
                            if atom.is_factor() || atom.omit || atom.ts_op.is_some() {
                                return Err(MataError::host(
                                    missing_rc,
                                    "factor-variable and time-series operators not allowed",
                                ));
                            }
                            out.push(ResolvedVar {
                                index: atom.var_index,
                                name: atom.var_name,
                                virtual_col: None,
                            });
                        }
                    }
                    Ok(out)
                }
                VarResolveMode::DataOrViewNumeric => {
                    expand_mata_fv_varlist(session, &joined, select_for_view)
                }
            }
        }
    }
}

/// A live virtual (`fv`/`ts`) column: the columns that it is computed from.
struct ComputedColumn<'a> {
    /// Every atom's column, and the level that it is compared with.
    atoms: Vec<(Cow<'a, ColumnData>, Option<i64>)>,
    omitted: bool,
}

impl<'a> ComputedColumn<'a> {
    fn new(ds: &'a StataDataset, vcol: &ViewVirtualCol) -> MataResult<Self> {
        let atom_column = |atom: &ViewVirtualAtom| {
            let live = ds.variables().get(atom.var_index).ok_or_else(|| {
                MataError::host(
                    RC_VIEW_VARS,
                    "view refers to a variable number beyond the last variable",
                )
            })?;
            let Some(op) = atom.ts_op.as_deref() else {
                return Ok((Cow::Borrowed(live.data()), atom.level));
            };
            if live.storage_type().is_string() {
                let missing = vec![PackedDouble::MISSING_DOT; ds.n_obs()];
                return Ok((Cow::Owned(ColumnData::Double(missing.into())), atom.level));
            }
            let ts_ref = parse_ts_varname(&format!("{op}.{}", live.name)).ok_or_else(|| {
                MataError::host(
                    RC_STATA_RETURNED_ERROR,
                    format!("{op}.{}: invalid time-series operator", live.name),
                )
            })?;
            ts_column(ds, &ts_ref)
                .map(|column| (Cow::Owned(column), atom.level))
                .map_err(|err| host_error(RC_STATA_RETURNED_ERROR, &err))
        };
        Ok(Self {
            atoms: vcol
                .atoms
                .iter()
                .map(atom_column)
                .collect::<MataResult<_>>()?,
            omitted: vcol.omitted,
        })
    }

    /// Whether this is one variable or `L.x`: its extended missing values (`.a`..`.z`) are kept.
    fn is_single_variable(&self) -> bool {
        matches!(self.atoms[..], [(_, None)]) && !self.omitted
    }

    fn cell(&self, row: usize) -> MataReal {
        if self.is_single_variable() {
            real_cell_fast(&self.atoms[0].0, row)
        } else {
            packed_double_to_mata(self.product(row))
        }
    }

    #[inline]
    fn product(&self, row: usize) -> PackedDouble {
        let mut product = 1.0f64;
        for (column, level) in &self.atoms {
            let Some(value) = real_cell_fast(column, row).value() else {
                return PackedDouble::MISSING_DOT;
            };
            product *= match level {
                Some(level) => f64::from(value == *level as f64),
                None => value,
            };
        }
        PackedDouble::finite(if self.omitted { 0.0 } else { product })
    }
}

/// Evaluate a live virtual (`fv`/`ts`) column descriptor against `ds` (used by both `st_data` and
/// live `st_view` reads).
fn eval_virtual_column<'a>(
    ds: &'a StataDataset,
    vcol: &ViewVirtualCol,
) -> MataResult<Cow<'a, ColumnData>> {
    let mut column = ComputedColumn::new(ds, vcol)?;
    if column.is_single_variable() {
        return Ok(column.atoms.remove(0).0);
    }
    let cells: Vec<PackedDouble> = (0..ds.n_obs()).map(|row| column.product(row)).collect();
    Ok(Cow::Owned(ColumnData::Double(cells.into())))
}

/// The values of one addressed column (computed for a virtual FV/TS column).
fn column_of<'a>(session: &'a StataSession, var: &ResolvedVar) -> MataResult<Cow<'a, ColumnData>> {
    let ds = session.dataset();
    match &var.virtual_col {
        None => ds
            .variables()
            .get(var.index)
            .map(|v| Cow::Borrowed(v.data()))
            .ok_or_else(|| {
                MataError::host(
                    RC_VIEW_VARS,
                    format!("variable {} is no longer in the dataset", var.name),
                )
            }),
        Some(vcol) => eval_virtual_column(ds, vcol),
    }
}

/// Filter `obs` by a single `selectvar` column, hoisting the [`ColumnData`] match outside the
/// observation loop. Stata keeps observations where `selectvar != 0` (including missing values
/// and any string variable, which reads as `.`).
fn filter_by_selectvar(obs: ObsSelection, column: &ColumnData) -> ObsSelection {
    macro_rules! keep_nonzero {
        ($slice:expr, $zero:expr) => {{
            let slice = $slice;
            match obs {
                ObsSelection::Range { first, len } => {
                    const BLOCK: usize = 64;
                    let mut out = Vec::new();
                    let blocks = slice[first..first + len].chunks(BLOCK);
                    for (start, block) in (first..).step_by(BLOCK).zip(blocks) {
                        // The rows of one group are few: blocks without any go at once.
                        if !(block.iter()).fold(false, |any, cell| any | (cell.raw() != $zero)) {
                            continue;
                        }
                        for (offset, cell) in block.iter().enumerate() {
                            if cell.raw() != $zero {
                                out.push(start + offset);
                            }
                        }
                    }
                    ObsSelection::List(out)
                }
                ObsSelection::List(mut rows) => {
                    rows.retain(|&row| slice[row].raw() != $zero);
                    ObsSelection::List(rows)
                }
            }
        }};
    }
    match column {
        ColumnData::Byte(v) => keep_nonzero!(v.as_slice(), 0i8),
        ColumnData::Int(v) => keep_nonzero!(v.as_slice(), 0i16),
        ColumnData::Long(v) => keep_nonzero!(v.as_slice(), 0i32),
        ColumnData::Float(v) => keep_nonzero!(v.as_slice(), 0.0f32),
        ColumnData::Double(v) => keep_nonzero!(v.as_slice(), 0.0f64),
        // String selectvar reads as `.`, which is nonzero and keeps every observation.
        ColumnData::Str(_) | ColumnData::StrL(_) => obs,
    }
}

/// Clear `keep[i]` wherever `column` is missing at the corresponding observation in `obs`,
/// hoisting the [`ColumnData`] match outside the row loop.
fn mask_missing_in_column(column: &ColumnData, obs: ObsSlice<'_>, keep: &mut [bool]) {
    macro_rules! mark_num {
        ($slice:expr) => {{
            let slice = $slice;
            match obs {
                ObsSlice::Range { first, len } => {
                    for (k, cell) in keep.iter_mut().zip(&slice[first..first + len]) {
                        if cell.is_missing() {
                            *k = false;
                        }
                    }
                }
                ObsSlice::Indices(rows) => {
                    for (k, &row) in keep.iter_mut().zip(rows.iter()) {
                        if slice[row].is_missing() {
                            *k = false;
                        }
                    }
                }
            }
        }};
    }
    match column {
        ColumnData::Byte(v) => mark_num!(v.as_slice()),
        ColumnData::Int(v) => mark_num!(v.as_slice()),
        ColumnData::Long(v) => mark_num!(v.as_slice()),
        ColumnData::Float(v) => mark_num!(v.as_slice()),
        ColumnData::Double(v) => mark_num!(v.as_slice()),
        ColumnData::Str(col) => match obs {
            ObsSlice::Range { first, len } => {
                for (i, k) in keep.iter_mut().enumerate().take(len) {
                    if col.get_bytes(first + i).is_none_or(<[u8]>::is_empty) {
                        *k = false;
                    }
                }
            }
            ObsSlice::Indices(rows) => {
                for (k, &row) in keep.iter_mut().zip(rows.iter()) {
                    if col.get_bytes(row).is_none_or(<[u8]>::is_empty) {
                        *k = false;
                    }
                }
            }
        },
        ColumnData::StrL(values) => match obs {
            ObsSlice::Range { first, len } => {
                for (k, s) in keep.iter_mut().zip(&values[first..first + len]) {
                    if s.is_empty() {
                        *k = false;
                    }
                }
            }
            ObsSlice::Indices(rows) => {
                for (k, &row) in keep.iter_mut().zip(rows.iter()) {
                    if values.get(row).is_none_or(StrLValue::is_empty) {
                        *k = false;
                    }
                }
            }
        },
    }
}

/// Filter `obs` to rows where a single column is non-missing (avoids allocating a `keep` mask).
fn filter_non_missing_single(column: &ColumnData, obs: ObsSelection) -> ObsSelection {
    macro_rules! keep_non_missing {
        ($slice:expr) => {{
            let slice = $slice;
            match obs {
                ObsSelection::Range { first, len } => {
                    let mut out = Vec::new();
                    for (offset, cell) in slice[first..first + len].iter().enumerate() {
                        if !cell.is_missing() {
                            out.push(first + offset);
                        }
                    }
                    ObsSelection::List(out)
                }
                ObsSelection::List(mut rows) => {
                    rows.retain(|&row| !slice[row].is_missing());
                    ObsSelection::List(rows)
                }
            }
        }};
    }
    match column {
        ColumnData::Byte(v) => keep_non_missing!(v.as_slice()),
        ColumnData::Int(v) => keep_non_missing!(v.as_slice()),
        ColumnData::Long(v) => keep_non_missing!(v.as_slice()),
        ColumnData::Float(v) => keep_non_missing!(v.as_slice()),
        ColumnData::Double(v) => keep_non_missing!(v.as_slice()),
        ColumnData::Str(col) => match obs {
            ObsSelection::Range { first, len } => {
                let mut out = Vec::new();
                for offset in 0..len {
                    let row = first + offset;
                    if !col.get_bytes(row).is_none_or(<[u8]>::is_empty) {
                        out.push(row);
                    }
                }
                ObsSelection::List(out)
            }
            ObsSelection::List(mut rows) => {
                rows.retain(|&row| !col.get_bytes(row).is_none_or(<[u8]>::is_empty));
                ObsSelection::List(rows)
            }
        },
        ColumnData::StrL(values) => match obs {
            ObsSelection::Range { first, len } => {
                let mut out = Vec::new();
                for (offset, s) in values[first..first + len].iter().enumerate() {
                    if !s.is_empty() {
                        out.push(first + offset);
                    }
                }
                ObsSelection::List(out)
            }
            ObsSelection::List(mut rows) => {
                rows.retain(|&row| !values.get(row).is_none_or(StrLValue::is_empty));
                ObsSelection::List(rows)
            }
        },
    }
}

/// Restrict `obs` by `select`. `store` marks `st_store` / `st_sstore`, where real `0` is not a
/// valid variable number. When `select` is `SelectVar::ExcludeMissing`, returns the already
/// resolved columns so `st_data` / `st_sdata` reuse them without recomputing `ts_column`.
fn apply_select<'a>(
    session: &'a StataSession,
    obs: ObsSelection,
    vars: &[ResolvedVar],
    select: Option<&SelectVar>,
    store: bool,
) -> MataResult<(ObsSelection, Option<Vec<Cow<'a, ColumnData>>>)> {
    let Some(select) = select else {
        return Ok((obs, None));
    };
    let ds = session.dataset();
    match select {
        SelectVar::ExcludeMissing => {
            if store {
                return Err(out_of_range("selectvar 0 is not a variable number"));
            }
            let columns = vars
                .iter()
                .map(|var| column_of(session, var))
                .collect::<MataResult<Vec<_>>>()?;
            if obs.is_empty() {
                return Ok((obs, Some(columns)));
            }
            let check_cols: Vec<&ColumnData> = columns
                .iter()
                .map(Cow::as_ref)
                .filter(|c| c.storage_type().is_string() || c.num_has_missing())
                .collect();
            let filtered = match check_cols.as_slice() {
                [] => obs,
                [only] => filter_non_missing_single(only, obs),
                many => {
                    let mut keep = Vec::new();
                    keep.try_reserve_exact(obs.len()).map_err(|_| {
                        MataError::runtime(3900, "unable to allocate selection mask")
                    })?;
                    keep.resize(obs.len(), true);
                    let obs_slice = obs.as_slice();
                    for &col in many {
                        mask_missing_in_column(col, obs_slice, &mut keep);
                    }
                    let kept = keep.iter().filter(|&&k| k).count();
                    let mut out = Vec::new();
                    out.try_reserve_exact(kept).map_err(|_| {
                        MataError::runtime(3900, "unable to allocate observation selection")
                    })?;
                    match obs {
                        ObsSelection::Range { first, len } => {
                            for (i, &k) in keep.iter().enumerate().take(len) {
                                if k {
                                    out.push(first + i);
                                }
                            }
                        }
                        ObsSelection::List(rows) => {
                            for (r, k) in rows.into_iter().zip(keep) {
                                if k {
                                    out.push(r);
                                }
                            }
                        }
                    }
                    ObsSelection::List(out)
                }
            };
            Ok((filtered, Some(columns)))
        }
        SelectVar::Name(name) => {
            let index = find_var(ds, name.trim(), true).ok_or_else(|| {
                MataError::host(RC_INVALID_VARNAME, format!("variable {name} not found"))
            })?;
            Ok((filter_by_selectvar(obs, ds.variables()[index].data()), None))
        }
        SelectVar::Index(number) => {
            let index = var_number(ds.n_vars(), *number)?;
            Ok((filter_by_selectvar(obs, ds.variables()[index].data()), None))
        }
        SelectVar::ESample => {
            let sample = session.e_sample().unwrap_or(&[]);
            let filtered = match obs {
                ObsSelection::Range { first, len } => {
                    let end = (first + len).min(sample.len());
                    let out = if first < end {
                        sample[first..end]
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &k)| k.then_some(first + i))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    ObsSelection::List(out)
                }
                ObsSelection::List(mut rows) => {
                    rows.retain(|&row| sample.get(row).copied().unwrap_or(false));
                    ObsSelection::List(rows)
                }
            };
            Ok((filtered, None))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Reading and writing cells
// ---------------------------------------------------------------------------------------------

/// Validate untruncated 1-based scalar observation/variable indices `(obs, var)` for
/// `_st_data`/`_st_sdata`/`_st_store`/`_st_sstore` against `(n_obs, n_vars)` per StataNow/SE 19.5:
/// both must be finite with `1.0 <= obs <= n_obs as f64` and `1.0 <= var <= n_vars as f64` BEFORE
/// truncation toward zero. Returns 0-based `(row, col)`.
#[inline]
fn resolve_underscore_cell(
    ds: &StataDataset,
    obs: MataReal,
    var: MataReal,
) -> Option<(usize, usize)> {
    let i = obs.value()?;
    let j = var.value()?;
    let n_obs = ds.n_obs();
    let n_vars = ds.n_vars();
    if n_obs == 0
        || n_vars == 0
        || !(1.0..=(n_obs as f64)).contains(&i)
        || !(1.0..=(n_vars as f64)).contains(&j)
    {
        return None;
    }
    let row = (i as usize).checked_sub(1)?;
    let col = (j as usize).checked_sub(1)?;
    (row < n_obs && col < n_vars).then_some((row, col))
}

/// A numeric cell as Mata reads it (`.` for a string variable), bypassing `StataNum` boxing.
#[inline]
fn real_cell_fast(column: &ColumnData, row: usize) -> MataReal {
    match column {
        ColumnData::Byte(v) => v
            .as_slice()
            .get(row)
            .copied()
            .map_or(MataReal::MISSING, packed_byte_to_mata),
        ColumnData::Int(v) => v
            .as_slice()
            .get(row)
            .copied()
            .map_or(MataReal::MISSING, packed_int_to_mata),
        ColumnData::Long(v) => v
            .as_slice()
            .get(row)
            .copied()
            .map_or(MataReal::MISSING, packed_long_to_mata),
        ColumnData::Float(v) => v
            .as_slice()
            .get(row)
            .copied()
            .map_or(MataReal::MISSING, packed_float_to_mata),
        ColumnData::Double(v) => v
            .as_slice()
            .get(row)
            .copied()
            .map_or(MataReal::MISSING, packed_double_to_mata),
        ColumnData::Str(_) | ColumnData::StrL(_) => MataReal::MISSING,
    }
}

/// A string cell as Mata reads it, byte for byte (`""` for a numeric variable): a `str#`
/// value cut inside a UTF-8 sequence keeps the partial bytes. Allocates fallibly (`r(3900)`).
#[inline]
fn string_cell(column: &ColumnData, row: usize) -> MataResult<MataString> {
    match column {
        ColumnData::Str(col) => match col.get_bytes(row) {
            Some(bytes) => MataString::try_from_slice(bytes),
            None => Ok(MataString::new()),
        },
        ColumnData::StrL(values) => match values.get(row) {
            Some(s) => MataString::try_from_slice(s.as_bytes()),
            None => Ok(MataString::new()),
        },
        _ => Ok(MataString::new()),
    }
}

/// Owned observation selection resolved for `st_data`/`st_store` without allocating `(0..n_obs)`
/// for contiguous all/range selections.
enum ObsSelection {
    Range { first: usize, len: usize },
    List(Vec<usize>),
}

/// Borrowed observation selection for gather/scatter kernels (zero-copy over `ViewRows`).
#[derive(Clone, Copy)]
enum ObsSlice<'a> {
    Range { first: usize, len: usize },
    Indices(&'a [usize]),
}

impl ObsSelection {
    fn len(&self) -> usize {
        match self {
            Self::Range { len, .. } => *len,
            Self::List(list) => list.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn as_slice(&self) -> ObsSlice<'_> {
        match self {
            Self::Range { first, len } => ObsSlice::Range {
                first: *first,
                len: *len,
            },
            Self::List(list) => ObsSlice::Indices(list),
        }
    }

    fn into_vec(self) -> Vec<usize> {
        match self {
            Self::Range { first, len } => (first..first + len).collect(),
            Self::List(list) => list,
        }
    }
}

impl ObsSlice<'_> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::Range { len, .. } => len,
            Self::Indices(rows) => rows.len(),
        }
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.len() == 0
    }
}

fn resolve_obs_selection<'a>(
    session: &'a StataSession,
    obs: &ObsSpec,
    targets: &[ResolvedVar],
    select: Option<&SelectVar>,
    store: bool,
) -> MataResult<(ObsSelection, Option<Vec<Cow<'a, ColumnData>>>)> {
    let n_obs = session.dataset().n_obs();
    let base = resolve_obs_spec(n_obs, obs)?;
    apply_select(session, base, targets, select, store)
}

/// Row-major `obs.len() × columns.len()` string matrix, allocated fallibly (`r(3900)`).
fn gather_string(columns: &[Cow<'_, ColumnData>], obs: ObsSlice<'_>) -> MataResult<StringMatrix> {
    let n_rows = obs.len();
    let n_cols = columns.len();
    if n_rows == 0 || n_cols == 0 {
        return StringMatrix::empty(n_rows, n_cols);
    }
    if n_rows == 1 && n_cols == 1 {
        let row = match obs {
            ObsSlice::Range { first, .. } => first,
            ObsSlice::Indices(rows) => rows[0],
        };
        return Ok(StringMatrix::scalar(string_cell(&columns[0], row)?));
    }
    let mut data = rustata_mata::value::alloc_elements(n_rows, n_cols)?;
    match obs {
        ObsSlice::Range { first, len } => {
            for row in first..first + len {
                for column in columns {
                    data.push(string_cell(column, row)?);
                }
            }
        }
        ObsSlice::Indices(rows) => {
            for &row in rows {
                for column in columns {
                    data.push(string_cell(column, row)?);
                }
            }
        }
    }
    Matrix::from_vec(n_rows, n_cols, data)
}

/// Fill a single-column contiguous output slice `dst` (length `tile_rows`) with hoisted
/// [`ColumnData`] dispatch and zero `StataNum` boxing.
fn fill_single_col_real(
    dst: &mut [MaybeUninit<MataReal>],
    column: &ColumnData,
    obs: ObsSlice<'_>,
    row_offset: usize,
    tile_rows: usize,
) {
    debug_assert_eq!(dst.len(), tile_rows);
    macro_rules! copy_col {
        ($col:expr, $conv:ident, $finite_expr:expr) => {{
            let slice = $col.as_slice();
            let no_missing = $col.known_has_missing() == Some(false);
            match obs {
                ObsSlice::Range { first, .. } => {
                    let src = &slice[first + row_offset..first + row_offset + tile_rows];
                    if no_missing {
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            d.write($finite_expr(s));
                        }
                    } else {
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            d.write($conv(s));
                        }
                    }
                }
                ObsSlice::Indices(rows) => {
                    let rslice = &rows[row_offset..row_offset + tile_rows];
                    if no_missing {
                        for (d, &r) in dst.iter_mut().zip(rslice.iter()) {
                            d.write($finite_expr(slice[r]));
                        }
                    } else {
                        for (d, &r) in dst.iter_mut().zip(rslice.iter()) {
                            d.write($conv(slice[r]));
                        }
                    }
                }
            }
        }};
    }
    match column {
        ColumnData::Byte(v) => copy_col!(v, packed_byte_to_mata, |s: PackedByte| MataReal::new(
            f64::from(s.raw())
        )),
        ColumnData::Int(v) => copy_col!(v, packed_int_to_mata, |s: PackedInt| MataReal::new(
            f64::from(s.raw())
        )),
        ColumnData::Long(v) => copy_col!(v, packed_long_to_mata, |s: PackedLong| MataReal::new(
            f64::from(s.raw())
        )),
        ColumnData::Float(v) => copy_col!(v, packed_float_to_mata, |s: PackedFloat| {
            MataReal::new(f64::from(s.raw()) + 0.0)
        }),
        ColumnData::Double(v) => copy_col!(v, packed_double_to_mata, |s: PackedDouble| {
            MataReal::new(s.raw() + 0.0)
        }),
        ColumnData::Str(_) | ColumnData::StrL(_) => {
            dst.fill(MaybeUninit::new(MataReal::MISSING));
        }
    }
}

/// Convert `len` (`<= 64`) cells from `column` into contiguous stack buffer `dst`, hoisting
/// [`ColumnData`] dispatch and per-block missingness checks so LLVM auto-vectorizes the loop
/// even when the column's global missingness hint is uncached (`None`) or sparsely missing.
#[inline]
fn convert_col_block_real(
    dst: &mut [MataReal; 64],
    column: &ColumnData,
    obs: ObsSlice<'_>,
    r0: usize,
    len: usize,
) {
    let out = &mut dst[..len];
    macro_rules! cvt_col {
        ($col:expr, $conv:ident, $finite_expr:expr) => {{
            let slice = $col.as_slice();
            let no_missing = $col.known_has_missing() == Some(false);
            match obs {
                ObsSlice::Range { first, .. } => {
                    let src = &slice[first + r0..first + r0 + len];
                    if no_missing {
                        for (d, &s) in out.iter_mut().zip(src.iter()) {
                            *d = $finite_expr(s);
                        }
                    } else {
                        for (d, &s) in out.iter_mut().zip(src.iter()) {
                            *d = $conv(s);
                        }
                    }
                }
                ObsSlice::Indices(rows) => {
                    let rslice = &rows[r0..r0 + len];
                    if no_missing {
                        for (d, &r) in out.iter_mut().zip(rslice.iter()) {
                            *d = $finite_expr(slice[r]);
                        }
                    } else {
                        for (d, &r) in out.iter_mut().zip(rslice.iter()) {
                            *d = $conv(slice[r]);
                        }
                    }
                }
            }
        }};
    }
    match column {
        ColumnData::Byte(v) => cvt_col!(v, packed_byte_to_mata, |s: PackedByte| MataReal::new(
            f64::from(s.raw())
        )),
        ColumnData::Int(v) => cvt_col!(v, packed_int_to_mata, |s: PackedInt| MataReal::new(
            f64::from(s.raw())
        )),
        ColumnData::Long(v) => cvt_col!(v, packed_long_to_mata, |s: PackedLong| MataReal::new(
            f64::from(s.raw())
        )),
        ColumnData::Float(v) => cvt_col!(v, packed_float_to_mata, |s: PackedFloat| {
            MataReal::new(f64::from(s.raw()) + 0.0)
        }),
        ColumnData::Double(v) => cvt_col!(v, packed_double_to_mata, |s: PackedDouble| {
            MataReal::new(s.raw() + 0.0)
        }),
        ColumnData::Str(_) | ColumnData::StrL(_) => {
            out.fill(MataReal::MISSING);
        }
    }
}

/// Fill a row-major output chunk (`chunk.len() == tile_rows * col_refs.len()`) via 2-stage L1
/// stack-buffered transpose:
/// 1. Convert 64 contiguous cells per column into L1 stack buffers (auto-vectorized, hoisted
///    `ColumnData` dispatch).
/// 2. Stream rows contiguously into `chunk` (eliminating strided scatter writes / RFO churn).
///
/// Every slot in `chunk` is initialized on return.
fn fill_real_chunk(
    chunk: &mut [MaybeUninit<MataReal>],
    col_refs: &[&ColumnData],
    obs: ObsSlice<'_>,
    row_offset: usize,
    tile_rows: usize,
) {
    const ROW_BLK: usize = 64;
    const COL_GROUP: usize = 16;

    let n_cols = col_refs.len();
    assert_eq!(chunk.len(), tile_rows * n_cols);
    if n_cols == 1 {
        fill_single_col_real(chunk, col_refs[0], obs, row_offset, tile_rows);
        return;
    }

    let mut col_bufs = [[MataReal::ZERO; ROW_BLK]; COL_GROUP];
    let blk_elems = ROW_BLK * n_cols;
    let mut local_row = 0usize;

    if n_cols <= COL_GROUP {
        for sub_tile in chunk.chunks_mut(blk_elems) {
            let this_blk = sub_tile.len() / n_cols;
            let r0 = row_offset + local_row;
            for (j, &col) in col_refs.iter().enumerate() {
                convert_col_block_real(&mut col_bufs[j], col, obs, r0, this_blk);
            }
            for (i, row_dst) in sub_tile.chunks_exact_mut(n_cols).enumerate() {
                for (j, dst_slot) in row_dst.iter_mut().enumerate() {
                    dst_slot.write(col_bufs[j][i]);
                }
            }
            local_row += this_blk;
        }
    } else {
        for sub_tile in chunk.chunks_mut(blk_elems) {
            let this_blk = sub_tile.len() / n_cols;
            let r0 = row_offset + local_row;
            for c0 in (0..n_cols).step_by(COL_GROUP) {
                let c_end = (c0 + COL_GROUP).min(n_cols);
                let g_len = c_end - c0;
                for (jj, &col) in col_refs[c0..c_end].iter().enumerate() {
                    convert_col_block_real(&mut col_bufs[jj], col, obs, r0, this_blk);
                }
                for (i, row_dst) in sub_tile.chunks_exact_mut(n_cols).enumerate() {
                    let row_slice = &mut row_dst[c0..c_end];
                    for (jj, dst_slot) in row_slice.iter_mut().enumerate().take(g_len) {
                        dst_slot.write(col_bufs[jj][i]);
                    }
                }
            }
            local_row += this_blk;
        }
    }
    debug_assert_eq!(local_row, tile_rows);
}

/// Row-major `obs.len() × columns.len()` real matrix built with hoisted packed-slice column
/// dispatch, L1 cache blocking, optional Rayon parallelism (`try_run_in_pool`), and fallible OOM
/// allocation (`r(3900)`).
///
/// Exact [`MissingState`] (`None` / `Any`) is stamped eagerly for matrices under
/// [`BRIDGE_LARGE_CELL_THRESHOLD`] cells; larger matrices remain [`MissingState::Unknown`] until
/// first inspected via `has_missing()`, avoiding a trailing serial full-matrix scan.
fn gather_real(
    columns: &[Cow<'_, ColumnData>],
    obs: ObsSlice<'_>,
    threads: usize,
) -> MataResult<RealMatrix> {
    let n_rows = obs.len();
    let n_cols = columns.len();
    if n_rows == 0 || n_cols == 0 {
        return RealMatrix::empty(n_rows, n_cols);
    }
    if n_rows == 1 && n_cols == 1 {
        let row = match obs {
            ObsSlice::Range { first, .. } => first,
            ObsSlice::Indices(rows) => rows[0],
        };
        return Ok(RealMatrix::scalar(real_cell_fast(&columns[0], row)));
    }
    let mut col_refs: Vec<&ColumnData> = Vec::new();
    col_refs
        .try_reserve_exact(n_cols)
        .map_err(|_| MataError::runtime(3900, "gather_real(): out of memory"))?;
    col_refs.extend(columns.iter().map(Cow::as_ref));

    let mut data = rustata_mata::value::alloc_elements::<MataReal>(n_rows, n_cols)?;
    let total_len = n_rows * n_cols;
    let spare = &mut data.spare_capacity_mut()[..total_len];

    #[cfg(not(target_arch = "wasm32"))]
    let ran_parallel = if threads > 1
        && n_rows >= 2
        && crate::parallel::is_worth_threads(total_len, PARALLEL_BRIDGE_CELL_THRESHOLD)
    {
        let target_chunks = threads.saturating_mul(4).max(1);
        let min_rows_per_chunk = 4_096usize.div_ceil(n_cols).max(1);
        let chunk_rows = n_rows
            .div_ceil(target_chunks)
            .max(min_rows_per_chunk)
            .min(n_rows);
        let chunk_elems = chunk_rows * n_cols;
        crate::parallel::try_run_in_pool(threads, || {
            use rayon::prelude::*;
            spare
                .par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let row_offset = ci * chunk_rows;
                    let this_rows = chunk.len() / n_cols;
                    fill_real_chunk(chunk, &col_refs, obs, row_offset, this_rows);
                });
        })
        .is_some()
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_parallel = {
        let _ = threads;
        false
    };

    if !ran_parallel {
        fill_real_chunk(spare, &col_refs, obs, 0, n_rows);
    }
    // SAFETY: `fill_real_chunk` initializes every slot of `spare` (`0..total_len`), which covers
    // the exact prefix of `data.spare_capacity_mut()` reserved by `alloc_elements(n_rows, n_cols)`.
    unsafe {
        data.set_len(total_len);
    }
    let mat = Matrix::from_vec(n_rows, n_cols, data)?;
    // Stamp exact `MissingState::None` / `Any` eagerly on small/medium matrices (fits in L2);
    // for large matrices (`>= BRIDGE_LARGE_CELL_THRESHOLD` cells), avoid adding a trailing serial
    // full-matrix rescan (downstream `has_missing()` computes and caches it on demand).
    if total_len < BRIDGE_LARGE_CELL_THRESHOLD {
        let _ = mat.has_missing();
    }
    Ok(mat)
}

/// Minimal column descriptor for store/view writes (avoids cloning variable names).
#[derive(Clone, Copy)]
struct WriteTarget {
    index: usize,
    has_ts: bool,
}

/// Write a single real cell in place using `PackedCol::set` (zero heap allocations; preserves
/// cached missingness hints).
fn write_single_real_cell(
    ds: &mut StataDataset,
    col_idx: usize,
    obs_row: usize,
    val: MataReal,
) -> MataResult<()> {
    ds.mutate_column_in_place(col_idx, |col| {
        match col {
            ColumnData::Byte(v) => v.set(obs_row, mata_to_packed_byte(val)),
            ColumnData::Int(v) => v.set(obs_row, mata_to_packed_int(val)),
            ColumnData::Long(v) => v.set(obs_row, mata_to_packed_long(val)),
            ColumnData::Float(v) => v.set(obs_row, mata_to_packed_float(val)),
            ColumnData::Double(v) => v.set(obs_row, mata_to_packed_double(val)),
            ColumnData::Str(_) | ColumnData::StrL(_) => {
                unreachable!("numeric storage checked above")
            }
        }
        Ok(())
    })
    .map_err(passthrough)
}

#[inline]
fn mata_string_to_strl(s: &MataString) -> StrLValue {
    match s.as_str() {
        Some(text) if !text.as_bytes().contains(&0) => StrLValue::Text(text.to_string()),
        _ => StrLValue::Binary(s.as_bytes().to_vec()),
    }
}

/// Write a single string cell in place (zero extra container allocations).
fn write_single_string_cell(
    ds: &mut StataDataset,
    col_idx: usize,
    obs_row: usize,
    val: &MataString,
) -> MataResult<()> {
    ds.mutate_column_in_place(col_idx, |col| {
        match col {
            ColumnData::Str(dst) => dst.set_bytes(obs_row, val.as_bytes()),
            ColumnData::StrL(dst) => dst[obs_row] = mata_string_to_strl(val),
            _ => unreachable!("string storage checked above"),
        }
        Ok(())
    })
    .map_err(passthrough)
}

/// Fill one contiguous target slice `dst` (length `len`) from column `j` of row-major `data`
/// (`len × n_cols`), optionally parallelizing across disjoint row chunks via `try_run_in_pool`.
fn scatter_real_range<P: Send + Sync>(
    dst: &mut [P],
    data: &[MataReal],
    n_cols: usize,
    j: usize,
    threads: usize,
    conv: impl Fn(MataReal) -> P + Copy + Sync,
) {
    let len = dst.len();
    assert!(j < n_cols);
    debug_assert_eq!(data.len(), len * n_cols);

    #[cfg(not(target_arch = "wasm32"))]
    let ran_parallel = if threads > 1
        && len >= 4_096
        && crate::parallel::is_worth_threads(
            len.saturating_mul(n_cols),
            PARALLEL_BRIDGE_CELL_THRESHOLD,
        ) {
        let chunk_rows = len
            .div_ceil(threads.saturating_mul(4).max(1))
            .max(4_096)
            .min(len);
        crate::parallel::try_run_in_pool(threads, || {
            use rayon::prelude::*;
            if n_cols == 1 {
                dst.par_chunks_mut(chunk_rows)
                    .zip(data.par_chunks(chunk_rows))
                    .for_each(|(dch, sch)| {
                        for (d, &s) in dch.iter_mut().zip(sch.iter()) {
                            *d = conv(s);
                        }
                    });
            } else {
                dst.par_chunks_mut(chunk_rows)
                    .zip(data.par_chunks(chunk_rows * n_cols))
                    .for_each(|(dch, sch)| {
                        let stride = n_cols;
                        let step4 = stride * 4;
                        let (chunks4, rem) = dch.as_chunks_mut::<4>();
                        let mut s_off = j;
                        for d4 in chunks4 {
                            d4[0] = conv(sch[s_off]);
                            d4[1] = conv(sch[s_off + stride]);
                            d4[2] = conv(sch[s_off + stride * 2]);
                            d4[3] = conv(sch[s_off + stride * 3]);
                            s_off += step4;
                        }
                        for d in rem {
                            *d = conv(sch[s_off]);
                            s_off += stride;
                        }
                    });
            }
        })
        .is_some()
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_parallel = {
        let _ = threads;
        false
    };

    if !ran_parallel {
        if n_cols == 1 {
            for (d, &s) in dst.iter_mut().zip(data.iter()) {
                *d = conv(s);
            }
        } else {
            let stride = n_cols;
            let step4 = stride * 4;
            let (chunks4, rem) = dst.as_chunks_mut::<4>();
            let mut s_off = j;
            for d4 in chunks4 {
                d4[0] = conv(data[s_off]);
                d4[1] = conv(data[s_off + stride]);
                d4[2] = conv(data[s_off + stride * 2]);
                d4[3] = conv(data[s_off + stride * 3]);
                s_off += step4;
            }
            for d in rem {
                *d = conv(data[s_off]);
                s_off += stride;
            }
        }
    }
}

/// Scatter column `j` of a row-major `src` slice (`len × n_cols`) into a contiguous target
/// dataset column slice `[first..first + len]` with hoisted storage-type dispatch.
struct ColScatterSpec {
    var_index: usize,
    first: usize,
    len: usize,
    n_cols: usize,
    src_col: usize,
    no_missing: bool,
    threads: usize,
}

fn write_real_col_strided_range(
    ds: &mut StataDataset,
    spec: ColScatterSpec,
    src: &[MataReal],
) -> MataResult<()> {
    let ColScatterSpec {
        var_index,
        first,
        len,
        n_cols,
        src_col,
        no_missing,
        threads,
    } = spec;
    ds.mutate_column_in_place(var_index, |col| {
        macro_rules! fill_range {
            ($col:expr, $conv:expr, $conv_finite:expr) => {{
                let dst = &mut $col.as_mut_slice()[first..first + len];
                if no_missing {
                    scatter_real_range(dst, src, n_cols, src_col, threads, $conv_finite);
                } else {
                    scatter_real_range(dst, src, n_cols, src_col, threads, $conv);
                }
            }};
        }
        match col {
            ColumnData::Byte(v) => fill_range!(v, mata_to_packed_byte, |x: MataReal| {
                mata_to_packed_byte_finite(x.to_stata_double())
            }),
            ColumnData::Int(v) => fill_range!(v, mata_to_packed_int, |x: MataReal| {
                mata_to_packed_int_finite(x.to_stata_double())
            }),
            ColumnData::Long(v) => fill_range!(v, mata_to_packed_long, |x: MataReal| {
                mata_to_packed_long_finite(x.to_stata_double())
            }),
            ColumnData::Float(v) => fill_range!(v, mata_to_packed_float, |x: MataReal| {
                mata_to_packed_float_finite(x.to_stata_double())
            }),
            ColumnData::Double(v) => {
                fill_range!(v, mata_to_packed_double, mata_to_packed_double)
            }
            ColumnData::Str(_) | ColumnData::StrL(_) => {
                unreachable!("numeric storage checked above")
            }
        }
        Ok(())
    })
    .map_err(passthrough)
}

/// Column-major packed strip buffer for one active numeric target column, allowing
/// `write_real_block` to transpose and coerce all `K` target columns in parallel across
/// L1/L2-resident tiles and then copy contiguous packed slices (`memcpy`) into each dataset column.
enum PackedLaneBuf {
    Byte(Vec<PackedByte>),
    Int(Vec<PackedInt>),
    Long(Vec<PackedLong>),
    Float(Vec<PackedFloat>),
    Double(Vec<PackedDouble>),
}

impl PackedLaneBuf {
    fn try_new(storage: StataStorageType, cap: usize) -> Option<Self> {
        match storage {
            StataStorageType::Byte => {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).ok()?;
                v.resize(cap, PackedByte::MISSING_DOT);
                Some(Self::Byte(v))
            }
            StataStorageType::Int => {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).ok()?;
                v.resize(cap, PackedInt::MISSING_DOT);
                Some(Self::Int(v))
            }
            StataStorageType::Long => {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).ok()?;
                v.resize(cap, PackedLong::MISSING_DOT);
                Some(Self::Long(v))
            }
            StataStorageType::Float => {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).ok()?;
                v.resize(cap, PackedFloat::MISSING_DOT);
                Some(Self::Float(v))
            }
            StataStorageType::Double => {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).ok()?;
                v.resize(cap, PackedDouble::MISSING_DOT);
                Some(Self::Double(v))
            }
            StataStorageType::Str(_) | StataStorageType::StrL => {
                unreachable!("numeric storage checked before PackedLaneBuf allocation")
            }
        }
    }
}

/// One row-tile's disjoint packed output lanes (owned per tile so parallel workers write all `K`
/// target columns simultaneously in 100% safe Rust).
struct PackedTile {
    rows: usize,
    lanes: Vec<PackedLaneBuf>,
}

fn storage_byte_width(storage: StataStorageType) -> usize {
    match storage {
        StataStorageType::Byte => 1,
        StataStorageType::Int => 2,
        StataStorageType::Long | StataStorageType::Float => 4,
        StataStorageType::Double => 8,
        StataStorageType::Str(_) | StataStorageType::StrL => 8,
    }
}

fn try_alloc_packed_tiles(
    col_types: &[StataStorageType],
    num_tiles: usize,
    tile_rows: usize,
) -> Option<Vec<PackedTile>> {
    let mut tiles = Vec::new();
    tiles.try_reserve_exact(num_tiles).ok()?;
    for _ in 0..num_tiles {
        let mut lanes = Vec::new();
        lanes.try_reserve_exact(col_types.len()).ok()?;
        for &ty in col_types {
            lanes.push(PackedLaneBuf::try_new(ty, tile_rows)?);
        }
        tiles.push(PackedTile { rows: 0, lanes });
    }
    Some(tiles)
}

/// Convert one contiguous row tile `src_tile` (`tile_rows × n_cols`) into all `K` packed target
/// lanes inside `tile`, processing `ROW_BLK`-row L1-resident blocks so `src_tile` is read once.
fn fill_packed_tile(
    tile: &mut PackedTile,
    src_tile: &[MataReal],
    n_cols: usize,
    active_cols: &[usize],
    no_missing: bool,
) {
    let tile_rows = src_tile.len() / n_cols;
    tile.rows = tile_rows;
    debug_assert_eq!(src_tile.len(), tile_rows * n_cols);
    const ROW_BLK: usize = 64;

    macro_rules! convert_lane {
        ($dst_slice:expr, $src_blk:expr, $src_col:expr, $conv:expr, $conv_finite:expr) => {{
            let stride = n_cols;
            let step4 = stride * 4;
            let (chunks4, rem) = $dst_slice.as_chunks_mut::<4>();
            let mut s_off = $src_col;
            if no_missing {
                for d4 in chunks4 {
                    d4[0] = ($conv_finite)($src_blk[s_off]);
                    d4[1] = ($conv_finite)($src_blk[s_off + stride]);
                    d4[2] = ($conv_finite)($src_blk[s_off + stride * 2]);
                    d4[3] = ($conv_finite)($src_blk[s_off + stride * 3]);
                    s_off += step4;
                }
                for d in rem {
                    *d = ($conv_finite)($src_blk[s_off]);
                    s_off += stride;
                }
            } else {
                for d4 in chunks4 {
                    d4[0] = ($conv)($src_blk[s_off]);
                    d4[1] = ($conv)($src_blk[s_off + stride]);
                    d4[2] = ($conv)($src_blk[s_off + stride * 2]);
                    d4[3] = ($conv)($src_blk[s_off + stride * 3]);
                    s_off += step4;
                }
                for d in rem {
                    *d = ($conv)($src_blk[s_off]);
                    s_off += stride;
                }
            }
        }};
    }

    let mut r0 = 0usize;
    while r0 < tile_rows {
        let r_len = (tile_rows - r0).min(ROW_BLK);
        let src_blk = &src_tile[r0 * n_cols..(r0 + r_len) * n_cols];
        for (lane_buf, &src_col) in tile.lanes.iter_mut().zip(active_cols.iter()) {
            match lane_buf {
                PackedLaneBuf::Byte(dst) => convert_lane!(
                    &mut dst[r0..r0 + r_len],
                    src_blk,
                    src_col,
                    mata_to_packed_byte,
                    |x: MataReal| mata_to_packed_byte_finite(x.to_stata_double())
                ),
                PackedLaneBuf::Int(dst) => convert_lane!(
                    &mut dst[r0..r0 + r_len],
                    src_blk,
                    src_col,
                    mata_to_packed_int,
                    |x: MataReal| mata_to_packed_int_finite(x.to_stata_double())
                ),
                PackedLaneBuf::Long(dst) => convert_lane!(
                    &mut dst[r0..r0 + r_len],
                    src_blk,
                    src_col,
                    mata_to_packed_long,
                    |x: MataReal| mata_to_packed_long_finite(x.to_stata_double())
                ),
                PackedLaneBuf::Float(dst) => convert_lane!(
                    &mut dst[r0..r0 + r_len],
                    src_blk,
                    src_col,
                    mata_to_packed_float,
                    |x: MataReal| mata_to_packed_float_finite(x.to_stata_double())
                ),
                PackedLaneBuf::Double(dst) => convert_lane!(
                    &mut dst[r0..r0 + r_len],
                    src_blk,
                    src_col,
                    mata_to_packed_double,
                    mata_to_packed_double
                ),
            }
        }
        r0 += r_len;
    }
}

/// Copy one packed lane across `tiles` contiguously into `dst[first..first + strip_rows]`.
fn copy_packed_lane_tiles(
    ds: &mut StataDataset,
    var_index: usize,
    lane_idx: usize,
    first: usize,
    tiles: &[PackedTile],
) -> MataResult<()> {
    ds.mutate_column_in_place(var_index, |col| {
        let mut row_off = first;
        match col {
            ColumnData::Byte(v) => {
                let dst = v.as_mut_slice();
                for tile in tiles {
                    let PackedLaneBuf::Byte(src) = &tile.lanes[lane_idx] else {
                        unreachable!("packed lane storage matches dataset column");
                    };
                    let n = tile.rows;
                    dst[row_off..row_off + n].copy_from_slice(&src[..n]);
                    row_off += n;
                }
            }
            ColumnData::Int(v) => {
                let dst = v.as_mut_slice();
                for tile in tiles {
                    let PackedLaneBuf::Int(src) = &tile.lanes[lane_idx] else {
                        unreachable!("packed lane storage matches dataset column");
                    };
                    let n = tile.rows;
                    dst[row_off..row_off + n].copy_from_slice(&src[..n]);
                    row_off += n;
                }
            }
            ColumnData::Long(v) => {
                let dst = v.as_mut_slice();
                for tile in tiles {
                    let PackedLaneBuf::Long(src) = &tile.lanes[lane_idx] else {
                        unreachable!("packed lane storage matches dataset column");
                    };
                    let n = tile.rows;
                    dst[row_off..row_off + n].copy_from_slice(&src[..n]);
                    row_off += n;
                }
            }
            ColumnData::Float(v) => {
                let dst = v.as_mut_slice();
                for tile in tiles {
                    let PackedLaneBuf::Float(src) = &tile.lanes[lane_idx] else {
                        unreachable!("packed lane storage matches dataset column");
                    };
                    let n = tile.rows;
                    dst[row_off..row_off + n].copy_from_slice(&src[..n]);
                    row_off += n;
                }
            }
            ColumnData::Double(v) => {
                let dst = v.as_mut_slice();
                for tile in tiles {
                    let PackedLaneBuf::Double(src) = &tile.lanes[lane_idx] else {
                        unreachable!("packed lane storage matches dataset column");
                    };
                    let n = tile.rows;
                    dst[row_off..row_off + n].copy_from_slice(&src[..n]);
                    row_off += n;
                }
            }
            ColumnData::Str(_) | ColumnData::StrL(_) => {
                unreachable!("numeric storage checked above")
            }
        }
        Ok(())
    })
    .map_err(passthrough)
}

/// Write `values` directly into numeric target columns in place (CoW via `Arc::make_mut`),
/// coercing to each variable's storage type without cloning columns or staging `StataValue`
/// buffers. Columns of the other element kind and time-series-operated columns are left
/// unchanged, as in Stata. Only the dataset revision changes.
///
/// For multi-column contiguous stores (`ObsSlice::Range` with `>= 2` active numeric columns),
/// processes rows in strictly bounded packed-lane strips (`<= 512 KiB` serial / `<= 4 MiB`
/// parallel): all `K` target columns are transposed and coerced to their native packed storage
/// type in a single L1-blocked pass over `values` (parallel across row tiles when `threads > 1`),
/// then written contiguously into each dataset column via `copy_from_slice`.
fn write_real_block(
    ds: &mut StataDataset,
    threads: usize,
    targets: &[WriteTarget],
    obs: ObsSlice<'_>,
    values: &RealMatrix,
) -> MataResult<()> {
    let n_cols = values.cols();
    let data = values.as_slice();
    let no_missing = values.missing_state() == MissingState::None;

    // Validate all non-TS targets and collect deduplicated active numeric `(src_col, var_idx)`
    // pairs (when the same variable appears multiple times, only the rightmost column survives).
    let mut active: Vec<(usize, usize)> = Vec::new();
    active
        .try_reserve_exact(targets.len())
        .map_err(|_| MataError::runtime(3900, "st_store(): out of memory"))?;
    for (j, target) in targets.iter().enumerate() {
        if target.has_ts {
            continue;
        }
        let is_numeric = ds
            .variables()
            .get(target.index)
            .ok_or_else(|| {
                MataError::host(
                    RC_VIEW_VARS,
                    "view refers to a variable number beyond the last variable",
                )
            })?
            .storage_type()
            .is_numeric();
        if !is_numeric || obs.is_empty() {
            continue;
        }
        if targets.len() <= 64
            && targets[j + 1..]
                .iter()
                .any(|later| !later.has_ts && later.index == target.index)
        {
            continue;
        }
        active.push((j, target.index));
    }
    if active.is_empty() {
        return Ok(());
    }

    match obs {
        ObsSlice::Range { first, len } => {
            if active.len() == 1 && n_cols == 1 {
                return write_real_col_strided_range(
                    ds,
                    ColScatterSpec {
                        var_index: active[0].1,
                        first,
                        len,
                        n_cols: 1,
                        src_col: 0,
                        no_missing,
                        threads,
                    },
                    data,
                );
            }
            if active.len() >= 2 && len.saturating_mul(n_cols) >= 16_384 {
                #[cfg(not(target_arch = "wasm32"))]
                let use_parallel_tiles = threads > 1
                    && crate::parallel::is_worth_threads(
                        len.saturating_mul(n_cols),
                        PARALLEL_BRIDGE_CELL_THRESHOLD,
                    );
                #[cfg(target_arch = "wasm32")]
                let use_parallel_tiles = false;

                let mut col_types = Vec::new();
                let mut active_cols = Vec::new();
                if col_types.try_reserve_exact(active.len()).is_ok()
                    && active_cols.try_reserve_exact(active.len()).is_ok()
                {
                    let vars = ds.variables();
                    let mut row_bytes = 0usize;
                    for &(src_col, var_index) in &active {
                        let ty = vars[var_index].storage_type();
                        col_types.push(ty);
                        active_cols.push(src_col);
                        row_bytes = row_bytes.saturating_add(storage_byte_width(ty));
                    }
                    let budget_bytes = if use_parallel_tiles {
                        4 * 1024 * 1024
                    } else {
                        512 * 1024
                    };
                    let strip_rows = (budget_bytes / row_bytes.max(1)).min(len);
                    let num_tiles = if use_parallel_tiles {
                        threads
                            .saturating_mul(2)
                            .min(strip_rows.div_ceil(256).max(1))
                            .max(1)
                    } else {
                        1
                    };
                    let tile_rows = strip_rows.div_ceil(num_tiles).max(1);
                    if strip_rows >= 64
                        && let Some(mut tiles) =
                            try_alloc_packed_tiles(&col_types, num_tiles, tile_rows)
                    {
                        let mut offset = 0usize;
                        while offset < len {
                            let this_len = (len - offset).min(strip_rows);
                            let src_strip = &data[offset * n_cols..(offset + this_len) * n_cols];
                            let n_active_tiles = this_len.div_ceil(tile_rows);
                            let active_tiles = &mut tiles[..n_active_tiles];

                            #[cfg(not(target_arch = "wasm32"))]
                            let ran_parallel = if use_parallel_tiles && n_active_tiles > 1 {
                                crate::parallel::try_run_in_pool(threads, || {
                                    use rayon::prelude::*;
                                    active_tiles
                                        .par_iter_mut()
                                        .zip(src_strip.par_chunks(tile_rows * n_cols))
                                        .for_each(|(tile, src_tile)| {
                                            fill_packed_tile(
                                                tile,
                                                src_tile,
                                                n_cols,
                                                &active_cols,
                                                no_missing,
                                            );
                                        });
                                })
                                .is_some()
                            } else {
                                false
                            };
                            #[cfg(target_arch = "wasm32")]
                            let ran_parallel = false;

                            if !ran_parallel {
                                for (tile, src_tile) in active_tiles
                                    .iter_mut()
                                    .zip(src_strip.chunks(tile_rows * n_cols))
                                {
                                    fill_packed_tile(
                                        tile,
                                        src_tile,
                                        n_cols,
                                        &active_cols,
                                        no_missing,
                                    );
                                }
                            }

                            for (lane_idx, &(_, var_index)) in active.iter().enumerate() {
                                copy_packed_lane_tiles(
                                    ds,
                                    var_index,
                                    lane_idx,
                                    first + offset,
                                    active_tiles,
                                )?;
                            }
                            offset += this_len;
                        }
                        return Ok(());
                    }
                }
            }
            // Fallback (single column of multi-column input, small blocks, or tight memory).
            for &(j, var_index) in &active {
                write_real_col_strided_range(
                    ds,
                    ColScatterSpec {
                        var_index,
                        first,
                        len,
                        n_cols,
                        src_col: j,
                        no_missing,
                        threads,
                    },
                    data,
                )?;
            }
        }
        ObsSlice::Indices(rows) => {
            for &(j, var_index) in &active {
                ds.mutate_column_in_place(var_index, |col| {
                    macro_rules! fill_indices {
                        ($col:expr, $conv:expr, $conv_finite:expr) => {{
                            let slice = $col.as_mut_slice();
                            // Serial scatter preserves exact last-write-wins order on duplicate
                            // observation numbers in `rows`.
                            if n_cols == 1 {
                                if no_missing {
                                    for (&row, &src) in rows.iter().zip(data.iter()) {
                                        slice[row] = ($conv_finite)(src);
                                    }
                                } else {
                                    for (&row, &src) in rows.iter().zip(data.iter()) {
                                        slice[row] = ($conv)(src);
                                    }
                                }
                            } else {
                                assert!(j < n_cols);
                                if no_missing {
                                    for (&row, row_vals) in
                                        rows.iter().zip(data.chunks_exact(n_cols))
                                    {
                                        slice[row] = ($conv_finite)(row_vals[j]);
                                    }
                                } else {
                                    for (&row, row_vals) in
                                        rows.iter().zip(data.chunks_exact(n_cols))
                                    {
                                        slice[row] = ($conv)(row_vals[j]);
                                    }
                                }
                            }
                        }};
                    }
                    match col {
                        ColumnData::Byte(v) => {
                            fill_indices!(v, mata_to_packed_byte, |x: MataReal| {
                                mata_to_packed_byte_finite(x.to_stata_double())
                            })
                        }
                        ColumnData::Int(v) => {
                            fill_indices!(v, mata_to_packed_int, |x: MataReal| {
                                mata_to_packed_int_finite(x.to_stata_double())
                            })
                        }
                        ColumnData::Long(v) => {
                            fill_indices!(v, mata_to_packed_long, |x: MataReal| {
                                mata_to_packed_long_finite(x.to_stata_double())
                            })
                        }
                        ColumnData::Float(v) => {
                            fill_indices!(v, mata_to_packed_float, |x: MataReal| {
                                mata_to_packed_float_finite(x.to_stata_double())
                            })
                        }
                        ColumnData::Double(v) => {
                            fill_indices!(v, mata_to_packed_double, mata_to_packed_double)
                        }
                        ColumnData::Str(_) | ColumnData::StrL(_) => {
                            unreachable!("numeric storage checked above")
                        }
                    }
                    Ok(())
                })
                .map_err(passthrough)?;
            }
        }
    }
    Ok(())
}

/// Write `values` directly into string target columns in place (CoW via `Arc::make_mut`).
/// Byte-for-byte semantics match Stata: `str#` cuts to its width (at the first NUL), `strL`
/// stores NUL-free UTF-8 as text and other bytes as binary.
fn write_string_block(
    ds: &mut StataDataset,
    targets: &[WriteTarget],
    obs: ObsSlice<'_>,
    values: &StringMatrix,
) -> MataResult<()> {
    let n_cols = values.cols();
    let data = values.as_slice();
    for (j, target) in targets.iter().enumerate() {
        if target.has_ts {
            continue;
        }
        let is_string = ds
            .variables()
            .get(target.index)
            .ok_or_else(|| {
                MataError::host(
                    RC_VIEW_VARS,
                    "view refers to a variable number beyond the last variable",
                )
            })?
            .storage_type()
            .is_string();
        if !is_string || obs.is_empty() {
            continue;
        }
        if targets.len() <= 64
            && targets[j + 1..]
                .iter()
                .any(|later| !later.has_ts && later.index == target.index)
        {
            continue;
        }
        ds.mutate_column_in_place(target.index, |col| {
            match col {
                ColumnData::Str(dst) => match obs {
                    ObsSlice::Range { first, len } => {
                        for (i, row_vals) in data.chunks_exact(n_cols).enumerate().take(len) {
                            dst.set_bytes(first + i, row_vals[j].as_bytes());
                        }
                    }
                    ObsSlice::Indices(rows) => {
                        for (&row, row_vals) in rows.iter().zip(data.chunks_exact(n_cols)) {
                            dst.set_bytes(row, row_vals[j].as_bytes());
                        }
                    }
                },
                ColumnData::StrL(dst) => match obs {
                    ObsSlice::Range { first, len } => {
                        for (i, row_vals) in data.chunks_exact(n_cols).enumerate().take(len) {
                            dst[first + i] = mata_string_to_strl(&row_vals[j]);
                        }
                    }
                    ObsSlice::Indices(rows) => {
                        for (&row, row_vals) in rows.iter().zip(data.chunks_exact(n_cols)) {
                            dst[row] = mata_string_to_strl(&row_vals[j]);
                        }
                    }
                },
                _ => unreachable!("string storage checked above"),
            }
            Ok(())
        })
        .map_err(passthrough)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------

fn make_view(
    session: &StataSession,
    obs: &ObsSpec,
    vars: &VarSpec,
    select: Option<&SelectVar>,
    kind: ViewKind,
) -> MataResult<ViewHandle> {
    let mode = match kind {
        ViewKind::Numeric => VarResolveMode::DataOrViewNumeric,
        ViewKind::String => VarResolveMode::DataOrViewString,
    };
    let columns = resolve_vars(session, vars, RC_STATA_RETURNED_ERROR, mode, select)?;
    // Reject string `selectvar` on `st_view`/`st_sview` when variables are given by name
    // (Stata 19.5 returns `r(3598)` for name varlists, while numeric variable indices accept a
    // string `selectvar` and select all rows).
    if matches!(vars, VarSpec::Names(_)) {
        validate_view_selectvar(session, select)?;
    }
    let n_obs = session.dataset().n_obs();
    // `.` and a single non-empty range (or scalar) without a selectvar keep their range form,
    // which `st_viewobs()` reports; short-circuit before `resolve_obs_spec` so we never allocate
    // a throwaway `(0..n_obs)` vector.
    let rows = match (obs, select) {
        (ObsSpec::All, None) => ViewRows::All(n_obs),
        (ObsSpec::Ranges(ranges), None) if ranges.len() == 1 => {
            let (first, last) = ranges[0];
            validate_obs_range(n_obs, first, last)?;
            if first <= last {
                ViewRows::Range {
                    first: first - 1,
                    len: last - first + 1,
                }
            } else {
                ViewRows::Selected(Vec::new())
            }
        }
        _ => {
            let base = resolve_obs_spec(n_obs, obs)?;
            let (filtered, _) = apply_select(session, base, &columns, select, false)?;
            ViewRows::Selected(filtered.into_vec())
        }
    };
    let mut indices = Vec::with_capacity(columns.len());
    let mut names = Vec::with_capacity(columns.len());
    let mut vcols = Vec::with_capacity(columns.len());
    for c in columns {
        indices.push(c.index);
        names.push(c.name);
        vcols.push(c.virtual_col);
    }
    ViewHandle::new_in_frame(
        session.structural_revision(),
        kind,
        session.current_frame_name().to_string(),
        indices,
        names,
        vcols,
        rows,
    )
}

/// Borrowed or owned dataset observation mapping for a view access, avoiding `Vec<usize>`
/// allocation for `ViewRows::All` / `ViewRows::Range` / full `ViewRows::Selected` and single-row
/// selections.
enum ViewObsRef<'a> {
    Borrowed(ObsSlice<'a>),
    Owned(Vec<usize>),
}

impl ViewObsRef<'_> {
    fn as_slice(&self) -> ObsSlice<'_> {
        match self {
            Self::Borrowed(s) => *s,
            Self::Owned(v) => ObsSlice::Indices(v),
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Resolve view-local row selection (`None` = all view rows) into dataset observations with
/// zero heap allocation in the common full-view, contiguous, and single-row cases.
fn resolve_view_obs<'a>(
    view: &'a ViewHandle,
    rows: Option<&'a [usize]>,
) -> MataResult<ViewObsRef<'a>> {
    match rows {
        None => Ok(ViewObsRef::Borrowed(match view.row_map() {
            ViewRows::All(n) => ObsSlice::Range { first: 0, len: *n },
            ViewRows::Range { first, len } => ObsSlice::Range {
                first: *first,
                len: *len,
            },
            ViewRows::Selected(sel) => ObsSlice::Indices(sel),
        })),
        Some(indices) => {
            let n_view_rows = view.rows();
            if let Some(&bad) = indices.iter().find(|&&i| i >= n_view_rows) {
                return Err(MataError::IndexOutOfBounds(format!(
                    "row {} of a view with {n_view_rows} rows",
                    bad + 1
                )));
            }
            if indices.is_empty() {
                return Ok(ViewObsRef::Borrowed(ObsSlice::Indices(&[])));
            }
            if indices.len() == 1 {
                let obs_row = view.obs_index(indices[0]).expect("row index checked");
                return Ok(ViewObsRef::Borrowed(ObsSlice::Range {
                    first: obs_row,
                    len: 1,
                }));
            }
            match view.row_map() {
                ViewRows::All(_) | ViewRows::Range { first: 0, .. } => {
                    Ok(ViewObsRef::Borrowed(ObsSlice::Indices(indices)))
                }
                ViewRows::Range { first, .. } => Ok(ViewObsRef::Owned(
                    indices.iter().map(|&r| first + r).collect(),
                )),
                ViewRows::Selected(sel) => {
                    Ok(ViewObsRef::Owned(indices.iter().map(|&r| sel[r]).collect()))
                }
            }
        }
    }
}

/// Validate view-local column indices (`None` = all view columns), returning `r(3301)` if any
/// column index is out of bounds.
fn validate_view_cols(cols: Option<&[usize]>, n_view_cols: usize) -> MataResult<()> {
    if let Some(indices) = cols
        && let Some(&bad) = indices.iter().find(|&&i| i >= n_view_cols)
    {
        return Err(MataError::IndexOutOfBounds(format!(
            "column {} of a view with {n_view_cols} columns",
            bad + 1
        )));
    }
    Ok(())
}

/// Live dataset column behind view column `col`, borrowing directly without allocating for plain
/// columns and evaluating virtual (`fv`/`ts`) columns live from their bound variable indices.
fn view_column_data<'a>(
    ds: &'a StataDataset,
    view: &ViewHandle,
    col: usize,
) -> MataResult<Cow<'a, ColumnData>> {
    if let Some(vcol) = view.virtual_col(col) {
        return eval_virtual_column(ds, vcol);
    }
    let Some(&index) = view.col_indices().get(col) else {
        return Err(MataError::IndexOutOfBounds(format!(
            "column {} of a view with {} columns",
            col + 1,
            view.cols()
        )));
    };
    let Some(live) = ds.variables().get(index) else {
        return Err(MataError::host(
            RC_VIEW_VARS,
            "view refers to a variable number beyond the last variable",
        ));
    };
    Ok(Cow::Borrowed(live.data()))
}

/// Write descriptor behind view column `col` (zero `String` clones).
fn view_write_target(ds: &StataDataset, view: &ViewHandle, col: usize) -> MataResult<WriteTarget> {
    let Some(&index) = view.col_indices().get(col) else {
        return Err(MataError::IndexOutOfBounds(format!(
            "column {} of a view with {} columns",
            col + 1,
            view.cols()
        )));
    };
    if ds.variables().get(index).is_none() {
        return Err(MataError::host(
            RC_VIEW_VARS,
            "view refers to a variable number beyond the last variable",
        ));
    }
    Ok(WriteTarget {
        index,
        has_ts: view.is_col_virtual(col),
    })
}

/// Some rows of a numeric view, read cell by cell: `V[i, .]`, or rows of a view with computed columns
/// (`i.x`, `c.x#c.z`), which are computed for these rows only. `None` if a row or a column is not
/// there, or if there is a faster way.
fn view_rows_cell_by_cell(
    ds: &StataDataset,
    view: &ViewHandle,
    rows: ObsSlice<'_>,
    cols: Option<&[usize]>,
) -> MataResult<Option<RealMatrix>> {
    let n_cols = cols.map_or(view.cols(), <[usize]>::len);
    let columns = || (0..n_cols).map(|i| cols.map_or(i, |cols| cols[i]));
    // Whole columns are read much faster than cells, but computed ones for all observations. So
    // cells are better only as long as they are few.
    let computed = columns().filter(|&col| view.virtual_col(col).is_some());
    let few = || rows.len() * n_cols < ds.n_obs() / 4 * computed.count();
    if view.kind() != ViewKind::Numeric
        || n_cols == 0
        || rows.is_empty()
        || rows.len() > 1 && !few()
    {
        return Ok(None);
    }
    enum Column<'a> {
        Plain(&'a ColumnData),
        Computed(ComputedColumn<'a>),
    }
    let mut sources = Vec::with_capacity(n_cols);
    for col in columns() {
        sources.push(if let Some(computed) = view.virtual_col(col) {
            Column::Computed(ComputedColumn::new(ds, computed)?)
        } else {
            let index = view.col_indices().get(col);
            let Some(live) = index.and_then(|&index| ds.variables().get(index)) else {
                return Ok(None);
            };
            Column::Plain(live.data())
        });
    }
    let mut out = RealMatrixBuilder::new(rows.len(), n_cols)?;
    let mut push_row = |row| {
        for source in &sources {
            out.push(match source {
                Column::Plain(data) => real_cell_fast(data, row),
                Column::Computed(column) => column.cell(row),
            });
        }
    };
    match rows {
        ObsSlice::Range { first, len } => (first..first + len).for_each(&mut push_row),
        ObsSlice::Indices(rows) => rows.iter().copied().for_each(&mut push_row),
    }
    out.finish().map(Some)
}

/// Read `view` against its owning frame's dataset `ds`.
fn view_read_on_dataset(
    ds: &StataDataset,
    processors: usize,
    view: &ViewHandle,
    rows: Option<&[usize]>,
    cols: Option<&[usize]>,
) -> MataResult<MataValue> {
    check_view_bounds_on_dataset(ds, view)?;

    // Zero-alloc single-cell fast path (`V[i, j]`, or `V[i, .]` on a 1-col view).
    let single_row = match rows {
        Some(&[r]) => Some(r),
        None if view.rows() == 1 => Some(0),
        _ => None,
    };
    let single_col = match cols {
        Some(&[c]) => Some(c),
        None if view.cols() == 1 => Some(0),
        _ => None,
    };
    if let (Some(r), Some(c)) = (single_row, single_col) {
        if r >= view.rows() {
            return Err(MataError::IndexOutOfBounds(format!(
                "row {} of a view with {} rows",
                r.saturating_add(1),
                view.rows()
            )));
        }
        let obs_row = view.obs_index(r).expect("row bounds checked above");
        if view.virtual_col(c).is_none() {
            let Some(&col_idx) = view.col_indices().get(c) else {
                return Err(MataError::IndexOutOfBounds(format!(
                    "column {} of a view with {} columns",
                    c + 1,
                    view.cols()
                )));
            };
            let Some(live) = ds.variables().get(col_idx) else {
                return Err(MataError::host(
                    RC_VIEW_VARS,
                    "view refers to a variable number beyond the last variable",
                ));
            };
            return match view.kind() {
                ViewKind::Numeric => Ok(MataValue::RealMatrix(RealMatrix::scalar(real_cell_fast(
                    live.data(),
                    obs_row,
                )))),
                ViewKind::String => Ok(MataValue::StringMatrix(StringMatrix::scalar(string_cell(
                    live.data(),
                    obs_row,
                )?))),
            };
        }
        if view.kind() == ViewKind::String {
            let cell = string_cell(&*view_column_data(ds, view, c)?, obs_row)?;
            return Ok(MataValue::StringMatrix(StringMatrix::scalar(cell)));
        }
    }

    let obs_ref = resolve_view_obs(view, rows)?;
    if let Some(out) = view_rows_cell_by_cell(ds, view, obs_ref.as_slice(), cols)? {
        return Ok(MataValue::RealMatrix(out));
    }
    validate_view_cols(cols, view.cols())?;
    let columns = match cols {
        None => (0..view.cols())
            .map(|c| view_column_data(ds, view, c))
            .collect::<MataResult<Vec<_>>>()?,
        Some(c_slice) => c_slice
            .iter()
            .map(|&c| view_column_data(ds, view, c))
            .collect::<MataResult<Vec<_>>>()?,
    };
    let obs_slice = obs_ref.as_slice();
    match view.kind() {
        ViewKind::Numeric => {
            gather_real(&columns, obs_slice, processors).map(MataValue::RealMatrix)
        }
        ViewKind::String => {
            if obs_slice.len().saturating_mul(columns.len()) >= 4_096 {
                rustata_mata::value::evict_scratch_pools();
            }
            gather_string(&columns, obs_slice).map(MataValue::StringMatrix)
        }
    }
}

/// Write `values` through `view` into its owning frame's dataset `ds` without marking `ds` dirty.
fn view_write_on_dataset(
    ds: &mut StataDataset,
    processors: usize,
    view: &ViewHandle,
    rows: Option<&[usize]>,
    cols: Option<&[usize]>,
    values: &MataValue,
) -> MataResult<()> {
    check_view_bounds_on_dataset(ds, view)?;

    // Zero-alloc single-cell fast path (`V[i, j] = x`, or `V[i, .] = x` on a 1-col view).
    let single_row = match rows {
        Some(&[r]) => Some(r),
        None if view.rows() == 1 => Some(0),
        _ => None,
    };
    let single_col = match cols {
        Some(&[c]) => Some(c),
        None if view.cols() == 1 => Some(0),
        _ => None,
    };
    if let (Some(r), Some(c)) = (single_row, single_col) {
        if r >= view.rows() {
            return Err(MataError::IndexOutOfBounds(format!(
                "row {} of a view with {} rows",
                r.saturating_add(1),
                view.rows()
            )));
        }
        let obs_row = view.obs_index(r).expect("row bounds checked above");
        let target = view_write_target(ds, view, c)?;
        let storage_type = ds.variables()[target.index].storage_type();
        return match (view.kind(), values) {
            (ViewKind::Numeric, MataValue::RealMatrix(vals)) => {
                check_shape(vals.shape(), (1, 1))?;
                if target.has_ts || !storage_type.is_numeric() {
                    return Ok(());
                }
                let val = vals.as_slice()[0];
                write_single_real_cell(ds, target.index, obs_row, val)
            }
            (ViewKind::String, MataValue::StringMatrix(vals)) => {
                check_shape(vals.shape(), (1, 1))?;
                if target.has_ts || !storage_type.is_string() {
                    return Ok(());
                }
                let val = &vals.as_slice()[0];
                write_single_string_cell(ds, target.index, obs_row, val)
            }
            (ViewKind::Numeric, other) => Err(MataError::type_mismatch(format!(
                "{} assigned to a numeric view",
                other.type_name()
            ))),
            (ViewKind::String, other) => Err(MataError::type_mismatch(format!(
                "{} assigned to a string view",
                other.type_name()
            ))),
        };
    }

    let obs_ref = resolve_view_obs(view, rows)?;
    validate_view_cols(cols, view.cols())?;
    let targets = match cols {
        None => (0..view.cols())
            .map(|c| view_write_target(ds, view, c))
            .collect::<MataResult<Vec<_>>>()?,
        Some(c_slice) => c_slice
            .iter()
            .map(|&c| view_write_target(ds, view, c))
            .collect::<MataResult<Vec<_>>>()?,
    };
    let shape = (obs_ref.len(), targets.len());
    let obs_slice = obs_ref.as_slice();
    match (view.kind(), values) {
        (ViewKind::Numeric, MataValue::RealMatrix(values)) => {
            check_shape(values.shape(), shape)?;
            write_real_block(ds, processors, &targets, obs_slice, values)
        }
        (ViewKind::String, MataValue::StringMatrix(values)) => {
            check_shape(values.shape(), shape)?;
            write_string_block(ds, &targets, obs_slice, values)
        }
        (ViewKind::Numeric, other) => Err(MataError::type_mismatch(format!(
            "{} assigned to a numeric view",
            other.type_name()
        ))),
        (ViewKind::String, other) => Err(MataError::type_mismatch(format!(
            "{} assigned to a string view",
            other.type_name()
        ))),
    }
}

// ---------------------------------------------------------------------------------------------
// Matrices, scalars, macros
// ---------------------------------------------------------------------------------------------

/// Which namespace a `st_matrix` / `st_numscalar` / `st_global` name addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Namespace {
    Plain,
    R,
    E,
    S,
    C,
}

fn split_namespace(name: &str) -> (Namespace, &str) {
    let name = name.trim();
    for (prefix, ns) in [
        ("r(", Namespace::R),
        ("e(", Namespace::E),
        ("s(", Namespace::S),
        ("c(", Namespace::C),
    ] {
        if let Some(inner) = name.strip_prefix(prefix).and_then(|r| r.strip_suffix(')')) {
            return (ns, inner.trim());
        }
    }
    (Namespace::Plain, name)
}

/// `var[char]` / `_dta[char]`: the characteristic's target and name.
fn split_characteristic(name: &str) -> Option<(&str, &str)> {
    let inner = name.trim().strip_suffix(']')?;
    let (target, characteristic) = inner.split_once('[')?;
    let (target, characteristic) = (target.trim(), characteristic.trim());
    (!target.is_empty() && !characteristic.is_empty()).then_some((target, characteristic))
}

/// The return store Mata `r()` writes go to: the visible `r()` itself, even inside an executing
/// `rclass` program (black-box Stata 19.5: `st_numscalar("r(x)", v)` there is immediately
/// readable as `r(x)` / `` `r(x)' ``, and is replaced by the program's `return` results when it
/// exits, so it does not survive unless re-posted with `return`).
fn r_store_mut(session: &mut StataSession) -> &mut ReturnStore {
    session.r_returns_mut()
}

fn writable_store(session: &mut StataSession, ns: Namespace) -> MataResult<&mut ReturnStore> {
    match ns {
        Namespace::R => Ok(r_store_mut(session)),
        Namespace::E => Ok(session.e_returns_mut()),
        Namespace::S => Ok(session.s_returns_mut()),
        Namespace::Plain | Namespace::C => Err(out_of_range("not a return namespace")),
    }
}

fn check_new_name(kind: &str, name: &str) -> MataResult<()> {
    if is_valid_stata_name(name) && name.len() <= MAX_NAME_LEN {
        Ok(())
    } else {
        Err(out_of_range(format!("{name} invalid {kind} name")))
    }
}

fn read_only_c(name: &str) -> MataError {
    out_of_range(format!("c({name}) cannot be set"))
}

fn default_stripe(prefix: &str, n: usize) -> MatrixStripe {
    (1..=n)
        .map(|i| (String::new(), format!("{prefix}{i}")))
        .collect()
}

fn matrix_cell_from_mata(value: MataReal) -> MatrixCell {
    match value.missing_tag() {
        Some(tag) => MatrixCell::Missing(missing_from_mata(tag)),
        None => MatrixCell::Finite(
            value
                .value()
                .map_or(0.0, |v| if v == 0.0 { 0.0 } else { v }),
        ),
    }
}

fn matrix_to_mata(matrix: &StataMatrix) -> MataResult<RealMatrix> {
    let data = matrix
        .values
        .iter()
        .map(|cell| match *cell {
            MatrixCell::Finite(v) => MataReal::new(v),
            MatrixCell::Missing(tag) => MataReal::missing(missing_to_mata(tag)),
        })
        .collect();
    Matrix::from_vec(matrix.rows, matrix.cols, data)
}

fn lookup_matrix<'a>(session: &'a StataSession, name: &str) -> Option<&'a StataMatrix> {
    match split_namespace(name) {
        (Namespace::Plain, inner) => session.matrix(inner),
        (Namespace::R, inner) => session.r_returns().get_matrix(inner),
        (Namespace::E, inner) => session.e_returns().get_matrix(inner),
        (Namespace::S | Namespace::C, _) => None,
    }
}

/// Apply `update` to an existing matrix (`r(3200)` when it does not exist).
fn update_matrix(
    session: &mut StataSession,
    name: &str,
    update: impl FnOnce(&mut StataMatrix) -> MataResult<()>,
) -> MataResult<()> {
    let missing = || MataError::Conformability(format!("matrix {} not found", name.trim()));
    let (ns, inner) = split_namespace(name);
    if ns == Namespace::Plain {
        let matrix = session.matrix_mut(inner).ok_or_else(missing)?;
        return update(matrix);
    }
    let store = writable_store(session, ns).map_err(|_| missing())?;
    let matrix = store.matrices.get_mut(inner).ok_or_else(missing)?;
    update(matrix)
}

fn scalar_to_real(scalar: &StataScalar) -> Option<MataReal> {
    match *scalar {
        StataScalar::Float(v) => Some(MataReal::new(v)),
        StataScalar::Missing(tag) => Some(MataReal::missing(missing_to_mata(tag))),
        StataScalar::String(_) => None,
    }
}

fn real_to_scalar(value: MataReal) -> StataScalar {
    match value.missing_tag() {
        Some(tag) => StataScalar::Missing(missing_from_mata(tag)),
        None => StataScalar::from_f64(value.to_stata_double()),
    }
}

/// Look up scalar `name` in any namespace (`c()` values included).
fn lookup_scalar(session: &StataSession, name: &str) -> Option<StataScalar> {
    match split_namespace(name) {
        (Namespace::Plain, inner) => session.scalar(inner).cloned(),
        (Namespace::R, inner) => session.r_returns().get_scalar(inner).cloned(),
        (Namespace::E, inner) => session.e_returns().get_scalar(inner).cloned(),
        (Namespace::S, _) => None,
        (Namespace::C, inner) => c_scalar(session, inner),
    }
}

/// Set (`Some`) or drop (`None`) scalar `name`.
fn put_scalar(
    session: &mut StataSession,
    name: &str,
    value: Option<StataScalar>,
) -> MataResult<()> {
    let (ns, inner) = split_namespace(name);
    match ns {
        Namespace::Plain => {
            match value {
                Some(value) => {
                    check_new_name("scalar", inner)?;
                    session.set_scalar(inner, value);
                }
                None => {
                    session.remove_scalar(inner);
                }
            }
            Ok(())
        }
        Namespace::C => Err(read_only_c(inner)),
        Namespace::R | Namespace::E | Namespace::S => {
            let store = writable_store(session, ns)?;
            match value {
                Some(value) => store.set_scalar(inner, value),
                None => {
                    store.scalars.remove(inner);
                    store.scalar_order.retain(|n| n != inner);
                }
            }
            Ok(())
        }
    }
}

/// `c(name)`: a system value, or `None` when Rustata does not know it.
fn c_scalar(session: &StataSession, name: &str) -> Option<StataScalar> {
    if !is_valid_stata_name(name) {
        return None;
    }
    match eval_scalar_expr(session, &format!("c({name})")).ok()? {
        StataScalar::Missing(_) if !crate::runtime::system_settings::has_value(session, name) => {
            None
        }
        value => Some(value),
    }
}

/// Decrements the `stata()` nesting depth when a call ends, even by unwinding.
struct NestingGuard;

impl NestingGuard {
    /// Enter one `stata()` level, returning the new depth.
    fn enter() -> (Self, usize) {
        let depth = STATA_NESTING.with(|depth| {
            let next = depth.get() + 1;
            depth.set(next);
            next
        });
        (Self, depth)
    }
}

impl Drop for NestingGuard {
    fn drop(&mut self) {
        STATA_NESTING.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

// ---------------------------------------------------------------------------------------------
// The bridge
// ---------------------------------------------------------------------------------------------

/// [`MataHost::st_global`] as kernel text (escaped bytes, see `crate::byte_text`).
fn global_text(session: &StataSession, name: &str) -> String {
    if let Some((target, characteristic)) = split_characteristic(name) {
        return session
            .dataset()
            .characteristic_raw_bytes(target, characteristic)
            .map(|b| bytes_to_text(b).into_owned())
            .unwrap_or_default();
    }
    let value = match split_namespace(name) {
        (Namespace::Plain, inner) => session.global_macro(inner).map(str::to_string),
        (Namespace::R, inner) => session.r_returns().get_macro(inner).map(str::to_string),
        (Namespace::E, inner) => session.e_returns().get_macro(inner).map(str::to_string),
        (Namespace::S, inner) => session.s_returns().get_macro(inner).map(str::to_string),
        // Black-box Stata 19.5: nothing for a number, unlike the macro `c(N)'.
        (Namespace::C, inner) => match c_scalar(session, inner) {
            Some(StataScalar::String(value)) => Some(value),
            _ => None,
        },
    };
    value.unwrap_or_default()
}

/// [`MataHost::st_global_set`] on kernel text (escaped bytes, see `crate::byte_text`), which ends
/// at a zero byte.
fn set_global_text(session: &mut StataSession, name: &str, value: &str) -> MataResult<()> {
    let value = text_before_nul(value);
    if let Some((target, characteristic)) = split_characteristic(name) {
        if target != "_dta" && session.dataset().variable_index(target).is_none() {
            return Err(MataError::host(
                RC_INVALID_VARNAME,
                format!("variable {target} not found"),
            ));
        }
        session.dataset_mut().set_characteristic_bytes(
            target,
            characteristic,
            text_to_bytes(value).into_owned(),
        );
        return Ok(());
    }
    let (ns, inner) = split_namespace(name);
    match ns {
        Namespace::Plain => session.set_global_macro(inner, value),
        Namespace::C => return Err(read_only_c(inner)),
        Namespace::R | Namespace::E | Namespace::S => {
            let store = writable_store(session, ns)?;
            if value.is_empty() {
                store.macros.remove(inner);
            } else {
                store.set_macro(inner, value);
            }
        }
    }
    Ok(())
}

impl MataHost for StataSession {
    fn dataset_revision(&self) -> u64 {
        Self::dataset_revision(self)
    }

    fn structural_revision(&self) -> u64 {
        Self::structural_revision(self)
    }

    fn sort_numbers(&mut self, rows: usize, _needed: bool) -> MataResult<SortStream> {
        let numbers = self.sort_stream();
        self.skip_sort(rows);
        Ok(numbers)
    }

    fn st_nobs(&self) -> usize {
        self.dataset().n_obs()
    }

    fn st_nvar(&self) -> usize {
        self.dataset().n_vars()
    }

    fn st_data(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<RealMatrix> {
        let targets = resolve_vars(
            self,
            vars,
            RC_STATA_RETURNED_ERROR,
            VarResolveMode::DataOrViewNumeric,
            None,
        )?;
        let (obs_sel, pre_columns) = resolve_obs_selection(self, obs, &targets, select, false)?;
        let columns = match pre_columns {
            Some(cols) => cols,
            None => targets
                .iter()
                .map(|var| column_of(self, var))
                .collect::<MataResult<Vec<_>>>()?,
        };
        gather_real(&columns, obs_sel.as_slice(), self.processors())
    }

    fn st_sdata(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<StringMatrix> {
        let targets = resolve_vars(
            self,
            vars,
            RC_STATA_RETURNED_ERROR,
            VarResolveMode::DataOrViewString,
            None,
        )?;
        let (obs_sel, pre_columns) = resolve_obs_selection(self, obs, &targets, select, false)?;
        let columns = match pre_columns {
            Some(cols) => cols,
            None => targets
                .iter()
                .map(|var| column_of(self, var))
                .collect::<MataResult<Vec<_>>>()?,
        };
        if obs_sel.len().saturating_mul(columns.len()) >= 4_096 {
            rustata_mata::value::evict_scratch_pools();
        }
        gather_string(&columns, obs_sel.as_slice())
    }

    fn st_store(
        &mut self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
        values: &RealMatrix,
    ) -> MataResult<()> {
        let targets = resolve_vars(self, vars, RC_INVALID_VARNAME, VarResolveMode::Store, None)?;
        let (obs_sel, _) = resolve_obs_selection(self, obs, &targets, select, true)?;
        check_shape(values.shape(), (obs_sel.len(), targets.len()))?;
        let write_targets: Vec<WriteTarget> = targets
            .iter()
            .map(|t| WriteTarget {
                index: t.index,
                has_ts: t.virtual_col.is_some(),
            })
            .collect();
        let threads = self.processors();
        keeping_changed_flag(self, |session| {
            session.dataset_mut().keeping_sort_keys(|data| {
                write_real_block(data, threads, &write_targets, obs_sel.as_slice(), values)
            })
        })
    }

    fn st_sstore(
        &mut self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
        values: &StringMatrix,
    ) -> MataResult<()> {
        let targets = resolve_vars(self, vars, RC_INVALID_VARNAME, VarResolveMode::Store, None)?;
        let (obs_sel, _) = resolve_obs_selection(self, obs, &targets, select, true)?;
        check_shape(values.shape(), (obs_sel.len(), targets.len()))?;
        let write_targets: Vec<WriteTarget> = targets
            .iter()
            .map(|t| WriteTarget {
                index: t.index,
                has_ts: t.virtual_col.is_some(),
            })
            .collect();
        keeping_changed_flag(self, |session| {
            session.dataset_mut().keeping_sort_keys(|data| {
                write_string_block(data, &write_targets, obs_sel.as_slice(), values)
            })
        })
    }

    fn _st_data(&self, obs: MataReal, var: MataReal) -> MataResult<MataReal> {
        let ds = self.dataset();
        let Some((row, col)) = resolve_underscore_cell(ds, obs, var) else {
            return Ok(MataReal::MISSING);
        };
        Ok(real_cell_fast(ds.variables()[col].data(), row))
    }

    fn _st_sdata(&self, obs: MataReal, var: MataReal) -> MataResult<MataString> {
        let ds = self.dataset();
        let Some((row, col)) = resolve_underscore_cell(ds, obs, var) else {
            return Ok(MataString::new());
        };
        string_cell(ds.variables()[col].data(), row)
    }

    fn _st_store(&mut self, obs: MataReal, var: MataReal, value: MataReal) -> MataResult<()> {
        let ds = self.dataset();
        let Some((row, col)) = resolve_underscore_cell(ds, obs, var) else {
            return Ok(());
        };
        if !ds.variables()[col].storage_type().is_numeric() {
            return Ok(());
        }
        keeping_changed_flag(self, |session| {
            session
                .dataset_mut()
                .keeping_sort_keys(|data| write_single_real_cell(data, col, row, value))
        })
    }

    fn _st_sstore(&mut self, obs: MataReal, var: MataReal, value: &MataString) -> MataResult<()> {
        let ds = self.dataset();
        let Some((row, col)) = resolve_underscore_cell(ds, obs, var) else {
            return Ok(());
        };
        if !ds.variables()[col].storage_type().is_string() {
            return Ok(());
        }
        keeping_changed_flag(self, |session| {
            session
                .dataset_mut()
                .keeping_sort_keys(|data| write_single_string_cell(data, col, row, value))
        })
    }

    fn st_view(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<ViewHandle> {
        make_view(self, obs, vars, select, ViewKind::Numeric)
    }

    fn st_sview(
        &self,
        obs: &ObsSpec,
        vars: &VarSpec,
        select: Option<&SelectVar>,
    ) -> MataResult<ViewHandle> {
        make_view(self, obs, vars, select, ViewKind::String)
    }

    fn view_read(
        &self,
        view: &ViewHandle,
        rows: Option<&[usize]>,
        cols: Option<&[usize]>,
    ) -> MataResult<MataValue> {
        let frame = view.frame_name();
        if !self.frame_exists(frame) || frame != self.current_frame_name() {
            return Err(view_frame_missing(frame));
        }
        view_read_on_dataset(self.dataset(), self.processors(), view, rows, cols)
    }

    fn view_read_mut(
        &mut self,
        view: &ViewHandle,
        rows: Option<&[usize]>,
        cols: Option<&[usize]>,
    ) -> MataResult<MataValue> {
        let frame = view.frame_name();
        if !self.frame_exists(frame) {
            return Err(view_frame_missing(frame));
        }
        let processors = self.processors();
        let ds: &StataDataset = if frame == self.current_frame_name() {
            self.dataset()
        } else {
            self.frame_dataset_mut(frame)
                .map_err(|_| view_frame_missing(frame))?
        };
        view_read_on_dataset(ds, processors, view, rows, cols)
    }

    fn view_write(
        &mut self,
        view: &ViewHandle,
        rows: Option<&[usize]>,
        cols: Option<&[usize]>,
        values: &MataValue,
    ) -> MataResult<()> {
        if view.is_read_only() {
            return Err(MataError::host(
                RC_VIEW_READONLY,
                "cannot modify a view containing time-series or factor variables",
            ));
        }
        let frame = view.frame_name();
        if !self.frame_exists(frame) {
            return Err(view_frame_missing(frame));
        }
        let processors = self.processors();
        if frame == self.current_frame_name() {
            keeping_changed_flag(self, |session| {
                session.dataset_mut().keeping_sort_keys(|data| {
                    view_write_on_dataset(data, processors, view, rows, cols, values)
                })
            })
        } else {
            let ds = self
                .frame_dataset_mut(frame)
                .map_err(|_| view_frame_missing(frame))?;
            let was_changed = ds.is_dirty();
            let res = ds.keeping_sort_keys(|data| {
                view_write_on_dataset(data, processors, view, rows, cols, values)
            });
            if !was_changed {
                ds.mark_clean();
            }
            res
        }
    }

    fn st_addvar(
        &mut self,
        types: &[AddVarType],
        names: &[String],
        _nofill: bool,
    ) -> MataResult<Vec<usize>> {
        if types.is_empty() || (types.len() != 1 && types.len() != names.len()) {
            return Err(MataError::Conformability(format!(
                "{} types for {} names",
                types.len(),
                names.len()
            )));
        }
        let storage = types
            .iter()
            .map(|ty| match ty {
                AddVarType::Named(name) => StataStorageType::parse(name.trim())
                    .ok_or_else(|| out_of_range(format!("{name} invalid storage type"))),
                AddVarType::StrWidth(width) => u16::try_from(*width)
                    .ok()
                    .filter(|w| (1..=MAX_FIXED_STR_WIDTH).contains(w))
                    .map(StataStorageType::Str)
                    .ok_or_else(|| out_of_range(format!("str{width} invalid storage type"))),
            })
            .collect::<MataResult<Vec<_>>>()?;
        // Validate every name before adding any variable, so a failure adds nothing.
        let ds = self.dataset();
        for (i, name) in names.iter().enumerate() {
            check_new_name("variable", name)?;
            if RESERVED_NAMES.contains(&name.as_str()) || StataStorageType::parse(name).is_some() {
                return Err(out_of_range(format!("{name} is a reserved word")));
            }
            if ds.variable_index(name).is_some() || names[..i].contains(name) {
                return Err(MataError::host(
                    RC_ALREADY_DEFINED,
                    format!("variable {name} already defined"),
                ));
            }
        }
        let n_obs = ds.n_obs();
        let mut numbers = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let ty = storage[if storage.len() == 1 { 0 } else { i }];
            let var = StataVariable::new(name.clone(), ColumnData::empty_of_type(ty, n_obs));
            self.dataset_mut().add_variable(var).map_err(passthrough)?;
            numbers.push(self.dataset().n_vars());
        }
        Ok(numbers)
    }

    fn st_addobs(&mut self, n: usize, _nofill: bool) -> MataResult<()> {
        if n == 0 {
            return Ok(());
        }
        let n_obs = self.dataset().n_obs();
        let target = n_obs
            .checked_add(n)
            .ok_or_else(|| out_of_range(format!("cannot add {n} observations")))?;
        keeping_changed_flag(self, |session| {
            session.dataset_mut().set_obs(target).map_err(passthrough)
        })
    }

    fn st_varindex(&self, name: &str, allow_abbrev: bool) -> MataResult<Option<usize>> {
        Ok(find_var(self.dataset(), name.trim(), allow_abbrev).map(|index| index + 1))
    }

    fn st_varname(&self, index: usize) -> MataResult<String> {
        let ds = self.dataset();
        let index = var_number(ds.n_vars(), index)?;
        Ok(ds.variables()[index].name.clone())
    }

    fn st_isnumvar(&self, var: &VarRef) -> MataResult<bool> {
        let ds = self.dataset();
        let index = var_ref_index(ds, var)?;
        Ok(ds.variables()[index].storage_type().is_numeric())
    }

    fn st_isstrvar(&self, var: &VarRef) -> MataResult<bool> {
        let ds = self.dataset();
        let index = var_ref_index(ds, var)?;
        Ok(ds.variables()[index].storage_type().is_string())
    }

    fn st_matrix(&self, name: &str) -> MataResult<Option<RealMatrix>> {
        lookup_matrix(self, name).map(matrix_to_mata).transpose()
    }

    fn st_matrix_set(&mut self, name: &str, value: Option<&RealMatrix>) -> MataResult<()> {
        let (ns, inner) = split_namespace(name);
        if ns == Namespace::C {
            return Err(read_only_c(inner));
        }
        let Some(value) = value else {
            if ns == Namespace::Plain {
                self.remove_matrix(inner);
            } else {
                writable_store(self, ns)?.matrices.remove(inner);
            }
            return Ok(());
        };
        let matrix = StataMatrix::new(
            value.rows(),
            value.cols(),
            default_stripe("r", value.rows()),
            default_stripe("c", value.cols()),
            value
                .as_slice()
                .iter()
                .copied()
                .map(matrix_cell_from_mata)
                .collect(),
        );
        if ns == Namespace::Plain {
            check_new_name("matrix", inner)?;
            self.set_matrix(inner, matrix);
        } else {
            writable_store(self, ns)?.set_matrix(inner, matrix);
        }
        Ok(())
    }

    fn st_replacematrix(&mut self, name: &str, value: &RealMatrix) -> MataResult<()> {
        update_matrix(self, name, |matrix| {
            check_shape(value.shape(), (matrix.rows, matrix.cols))?;
            matrix.values = value
                .as_slice()
                .iter()
                .copied()
                .map(matrix_cell_from_mata)
                .collect();
            Ok(())
        })
    }

    fn st_matrixrowstripe(&self, name: &str) -> MataResult<Option<MatrixStripe>> {
        Ok(lookup_matrix(self, name).map(|matrix| matrix.row_stripes.clone()))
    }

    fn st_matrixcolstripe(&self, name: &str) -> MataResult<Option<MatrixStripe>> {
        Ok(lookup_matrix(self, name).map(|matrix| matrix.col_stripes.clone()))
    }

    fn st_matrixrowstripe_set(
        &mut self,
        name: &str,
        stripe: Option<&[(String, String)]>,
    ) -> MataResult<()> {
        update_matrix(self, name, |matrix| {
            matrix.row_stripes = match stripe {
                Some(stripe) => {
                    check_shape((stripe.len(), 2), (matrix.rows, 2))?;
                    stripe
                        .iter()
                        .map(|(eq, name)| {
                            (
                                text_before_nul(eq).to_string(),
                                crate::estimation::postest::normalize_stripe_name(text_before_nul(
                                    name,
                                )),
                            )
                        })
                        .collect()
                }
                None => default_stripe("r", matrix.rows),
            };
            matrix.notes.rows = NameNotes::by_hand(&matrix.row_stripes);
            Ok(())
        })
    }

    fn st_matrixcolstripe_set(
        &mut self,
        name: &str,
        stripe: Option<&[(String, String)]>,
    ) -> MataResult<()> {
        update_matrix(self, name, |matrix| {
            matrix.col_stripes = match stripe {
                Some(stripe) => {
                    check_shape((stripe.len(), 2), (matrix.cols, 2))?;
                    stripe
                        .iter()
                        .map(|(eq, name)| {
                            (
                                text_before_nul(eq).to_string(),
                                crate::estimation::postest::normalize_stripe_name(text_before_nul(
                                    name,
                                )),
                            )
                        })
                        .collect()
                }
                None => default_stripe("c", matrix.cols),
            };
            matrix.notes.cols = NameNotes::by_hand(&matrix.col_stripes);
            Ok(())
        })
    }

    fn st_numscalar(&self, name: &str) -> MataResult<Option<MataReal>> {
        Ok(lookup_scalar(self, name).as_ref().and_then(scalar_to_real))
    }

    fn st_numscalar_set(&mut self, name: &str, value: Option<MataReal>) -> MataResult<()> {
        put_scalar(self, name, value.map(real_to_scalar))
    }

    // String scalars, macros, and characteristics are byte strings in Stata; the session keeps
    // them as text with non-UTF-8 bytes escaped (`crate::byte_text`), so a value written here
    // reads back byte for byte.
    fn st_strscalar(&self, name: &str) -> MataResult<Option<Vec<u8>>> {
        Ok(match lookup_scalar(self, name) {
            Some(StataScalar::String(value)) => Some(text_to_bytes(&value).into_owned()),
            _ => None,
        })
    }

    fn st_strscalar_set(&mut self, name: &str, value: Option<&[u8]>) -> MataResult<()> {
        put_scalar(
            self,
            name,
            value.map(|value| StataScalar::String(bytes_to_text(value).into_owned())),
        )
    }

    fn st_local(&self, name: &str) -> MataResult<Vec<u8>> {
        Ok(text_to_bytes(self.local_macro(name.trim()).unwrap_or_default()).into_owned())
    }

    fn st_local_set(&mut self, name: &str, value: &[u8]) -> MataResult<()> {
        let value = bytes_to_text(value);
        self.set_local_macro(name.trim(), text_before_nul(&value).to_string());
        Ok(())
    }

    fn st_global(&self, name: &str) -> MataResult<Vec<u8>> {
        Ok(text_to_bytes(&global_text(self, name)).into_owned())
    }

    fn st_global_set(&mut self, name: &str, value: &[u8]) -> MataResult<()> {
        set_global_text(self, name, &bytes_to_text(value))
    }

    fn exec_stata(&mut self, cmd: &str, options: ExecStataOptions) -> MataResult<i32> {
        exec_stata_bytes(self, cmd.as_bytes(), options)
    }

    fn exec_stata_with_vm(
        &mut self,
        cmd: &[u8],
        options: ExecStataOptions,
        vm: &mut rustata_mata::vm::MataVm,
    ) -> MataResult<i32> {
        // The running VM is out of the session while Mata code runs: put it back for the
        // duration of the command so a nested `mata` block shares the same state.
        self.swap_mata_vm(vm);
        let result = exec_stata_bytes(self, cmd, options);
        self.swap_mata_vm(vm);
        result
    }

    fn format_real(&self, value: MataReal, format: &str) -> Option<String> {
        // Fast path for default `strofreal(i)` (`"%9.0g"`) on small exact integers (avoids
        // reparsing `"%9.0g"` 1M+ times in Mata loops).
        if format == "%9.0g"
            && let Some(v) = value.value()
            && v.fract() == 0.0
            && (-99_999_999.0..=999_999_999.0).contains(&v)
        {
            let i = if v == 0.0 { 0i64 } else { v as i64 };
            return Some(i.to_string());
        }
        crate::runtime::expr_ext::format_display(num_from_mata(value), format)
    }

    fn write_output(&mut self, text: &str) {
        self.write_output_text(text);
    }

    fn write_smcl(&mut self, text: &str, as_is: bool) {
        Self::write_smcl(self, text, as_is);
    }

    fn display_line_size(&mut self) -> MataResult<Option<usize>> {
        Ok(self.output_enabled().then(|| self.linesize()))
    }

    fn record_mata_fn_trace(&mut self, name: &str, source_sha256: &str) {
        Self::record_mata_fn_trace(self, name, source_sha256);
    }

    fn resolve_path(&self, path: &str) -> MataResult<PathBuf> {
        if let Some(vpath) =
            canonical_virtual_builtin_path(self.working_directory(), Path::new(path))
        {
            return Ok(vpath);
        }
        // Mata file services (`fopen`, `fileexists`, `cat`, `unlink`, ...) stay inside a
        // confined session's workspace root like every Stata command, and never reach into a
        // StataCorp installation directory (clean-room rule). Paths are absolute, as Stata's
        // are (`pwd()` is the absolute working directory).
        let expanded = crate::commands::graphics::expand_session_tilde(self, path);
        let lexical = Self::resolve_os_path(self, expanded);
        let lexical = if lexical.is_absolute() {
            lexical
        } else {
            std::path::absolute(&lexical).unwrap_or(lexical)
        };
        let resolved = self
            .authorize_workspace_path(&lexical, PathAccess::Read)
            .map_err(|err| MataError::host(err.rc(), session_error_text(&err)))?;
        if inside_stata_installation(&resolved) {
            return Err(MataError::host(
                RC_FILE_NOT_OPENED,
                format!(
                    "clean-room: refusing {} inside a StataCorp installation directory",
                    resolved.display()
                ),
            ));
        }
        Ok(resolved)
    }

    fn opened_for_writing(&mut self, path: &Path) {
        Self::opened_for_writing(self, path);
    }

    fn is_interrupted(&self) -> bool {
        self.cancel_token().is_cancelled()
    }

    fn rng_uniform(&mut self) -> f64 {
        Self::rng_uniform(self)
    }

    fn rng_normal(&mut self) -> f64 {
        Self::rng_normal(self)
    }

    fn rng_set_seed(&mut self, seed: u64) -> MataResult<()> {
        self.reseed_rng(seed);
        Ok(())
    }

    fn st_vartype(&self, var: &VarRef) -> MataResult<String> {
        let ds = self.dataset();
        let index = var_ref_index(ds, var)?;
        Ok(ds.variables()[index].storage_type().to_string())
    }

    fn st_varformat(&self, var: &VarRef) -> MataResult<String> {
        let ds = self.dataset();
        let index = var_ref_index(ds, var)?;
        Ok(ds.variables()[index].display_format.clone())
    }

    fn st_varformat_set(&mut self, var: &VarRef, fmt: &str) -> MataResult<()> {
        let (var_name, is_string) = {
            let ds = self.dataset();
            let index = var_ref_index(ds, var)?;
            let v = &ds.variables()[index];
            (v.name.clone(), v.storage_type().is_string())
        };
        let valid = if is_string {
            is_valid_string_display_format(fmt)
        } else {
            is_valid_numeric_display_format(fmt)
        };
        if !valid {
            return Err(MataError::runtime(
                3300,
                format!("st_varformat(): invalid format `{fmt}`"),
            ));
        }
        keeping_changed_flag(self, |session| {
            session
                .dataset_mut()
                .set_variable_format(&var_name, fmt.to_string())
                .map_err(passthrough)
        })
    }

    fn st_varlabel(&self, var: &VarRef) -> MataResult<MataString> {
        let ds = self.dataset();
        let index = var_ref_index(ds, var)?;
        let bytes = ds.variables()[index].label_raw_bytes().unwrap_or_default();
        Ok(MataString::from(bytes.to_vec()))
    }

    fn st_varlabel_set(&mut self, var: &VarRef, label: &MataString) -> MataResult<()> {
        // Black-box Stata 19.5: variable labels are silently truncated to 80 Unicode characters
        // (e.g. `85 * "é"` -> 80 chars / 160 bytes); raw non-UTF-8 byte strings cap at 80 bytes.
        const MAX_VAR_LABEL_CHARS: usize = 80;
        let var_name = {
            let ds = self.dataset();
            let index = var_ref_index(ds, var)?;
            ds.variables()[index].name.clone()
        };
        let raw = label.as_bytes();
        let raw = &raw[before_nul(raw)];
        let truncated = if let Ok(s) = std::str::from_utf8(raw) {
            let end = s
                .char_indices()
                .nth(MAX_VAR_LABEL_CHARS)
                .map_or(s.len(), |(idx, _)| idx);
            s.as_bytes()[..end].to_vec()
        } else if raw.len() <= MAX_VAR_LABEL_CHARS {
            raw.to_vec()
        } else {
            raw[..MAX_VAR_LABEL_CHARS].to_vec()
        };
        keeping_changed_flag(self, |session| {
            session
                .dataset_mut()
                .set_variable_label_bytes(&var_name, (!truncated.is_empty()).then_some(truncated))
                .map_err(passthrough)
        })
    }

    fn st_varvaluelabel(&self, var: &VarRef) -> MataResult<String> {
        let ds = self.dataset();
        let index = var_ref_index(ds, var)?;
        Ok(ds.variables()[index]
            .value_label_name
            .clone()
            .unwrap_or_default())
    }

    fn st_varvaluelabel_set(&mut self, var: &VarRef, vlabel: &str) -> MataResult<()> {
        let (var_name, is_string) = {
            let ds = self.dataset();
            let index = var_ref_index(ds, var)?;
            let v = &ds.variables()[index];
            (v.name.clone(), v.storage_type().is_string())
        };
        if is_string {
            return Err(MataError::runtime(
                181,
                format!("st_varvaluelabel(): may not label string variable `{var_name}`"),
            ));
        }
        if !vlabel.is_empty() {
            validate_vl_name("st_varvaluelabel()", vlabel)?;
        }
        keeping_changed_flag(self, |session| {
            session
                .dataset_mut()
                .set_variable_value_label(
                    &var_name,
                    (!vlabel.is_empty()).then(|| vlabel.to_string()),
                )
                .map_err(passthrough)
        })
    }

    fn st_vlexists(&self, name: &str) -> MataResult<bool> {
        validate_vl_name("st_vlexists()", name)?;
        Ok(self.dataset().value_labels().contains_key(name))
    }

    fn st_vldir(&self) -> MataResult<Vec<String>> {
        Ok(self.dataset().value_labels().keys().cloned().collect())
    }

    fn st_dir(&self, place: &str, kind: &str) -> MataResult<Option<Vec<String>>> {
        if place == "char" {
            // A name that no variable has gives an empty list, and it is no abbreviation.
            let valid = is_valid_stata_name(kind) && kind.chars().count() <= MAX_NAME_LEN;
            let names = self.dataset().characteristics().keys();
            let names = names.filter(|(owner, _)| owner == kind);
            return Ok(valid.then(|| names.map(|(_, name)| name.clone()).collect()));
        }
        let kinds = match kind {
            "macro" => "macros",
            "numscalar" => "scalars",
            "matrix" => "matrices",
            "strscalar" => "",
            _ => return Ok(None),
        };
        // The lists of the macro functions, in the same order.
        let list = match (place, kinds) {
            ("global", "macros") => "all globals".to_string(),
            ("global", "scalars") => "all numeric scalars".to_string(),
            ("global", "") => "all string scalars".to_string(),
            ("global", _) => "all matrices".to_string(),
            ("local", "macros") => {
                return Err(MataError::NotImplemented("st_dir() of local macros".into()));
            }
            ("local", _) | ("r()" | "e()" | "s()", "") => return Ok(Some(Vec::new())),
            ("r()" | "e()" | "s()", _) => format!("{}{kinds})", &place[..2]),
            _ => return Ok(None),
        };
        let names = crate::runtime::macros::eval_extended_function_ro(self, &list);
        let names = names.map_err(|e| MataError::runtime(e.rc(), e.to_string()))?;
        Ok(Some(names.split_whitespace().map(str::to_string).collect()))
    }

    fn st_vlmap(&self, name: &str, values: &RealMatrix) -> MataResult<StringMatrix> {
        validate_vl_name("st_vlmap()", name)?;
        let (rows, cols) = values.shape();
        if rows == 0 || cols == 0 {
            return Matrix::empty(rows, cols);
        }
        let ds = self.dataset();
        if !ds.value_labels().contains_key(name) {
            return Matrix::filled(rows, cols, MataString::new());
        }
        values.try_map(|&x| match vl_lookup_key(x) {
            Some(code) => match ds.value_label_entry_bytes(name, code) {
                Some(bytes) => MataString::from_bytes(bytes.to_vec()),
                None => MataString::new(),
            },
            None => MataString::new(),
        })
    }

    fn st_vlload(&self, name: &str) -> MataResult<(Vec<MataReal>, Vec<MataString>)> {
        validate_vl_name("st_vlload()", name)?;
        let ds = self.dataset();
        let Some(entries) = ds.value_labels().get(name) else {
            return Ok((Vec::new(), Vec::new()));
        };
        let mut values = Vec::with_capacity(entries.len());
        let mut text = Vec::with_capacity(entries.len());
        for &code in entries.keys() {
            values.push(vl_code_to_mata(code));
            let bytes = ds.value_label_entry_bytes(name, code).unwrap_or_default();
            text.push(MataString::from_bytes(bytes.to_vec()));
        }
        Ok((values, text))
    }

    fn st_vlsearch(&self, name: &str, text: &StringMatrix) -> MataResult<RealMatrix> {
        validate_vl_name("st_vlsearch()", name)?;
        let (rows, cols) = text.shape();
        if rows == 0 || cols == 0 {
            return Matrix::empty(rows, cols);
        }
        let ds = self.dataset();
        let Some(entries) = ds.value_labels().get(name) else {
            return Matrix::filled(rows, cols, MataReal::MISSING);
        };
        // `BTreeMap` iterates in ascending key order, so keeping the first key per distinct
        // label byte slice returns the smallest matching code (matching Stata 19.5).
        let mut reverse: std::collections::HashMap<&[u8], MataReal> =
            std::collections::HashMap::with_capacity(entries.len());
        for &code in entries.keys() {
            if let Some(bytes) = ds.value_label_entry_bytes(name, code) {
                reverse
                    .entry(bytes)
                    .or_insert_with(|| vl_code_to_mata(code));
            }
        }
        text.try_map(|s| {
            reverse
                .get(s.as_bytes())
                .copied()
                .unwrap_or(MataReal::MISSING)
        })
    }

    fn st_vlmodify(
        &mut self,
        name: &str,
        values: &[MataReal],
        text: &[MataString],
    ) -> MataResult<()> {
        validate_vl_name("st_vlmodify()", name)?;
        if values.len() != text.len() {
            return Err(MataError::runtime(
                3200,
                "st_vlmodify(): nonconformable arguments",
            ));
        }
        let existed = self.dataset().value_labels().contains_key(name);
        if values.is_empty() {
            return Ok(());
        }
        let mut labels = self
            .dataset()
            .value_labels()
            .get(name)
            .cloned()
            .unwrap_or_default();
        let mut raw_bytes = self
            .dataset()
            .value_label_raw_bytes_map(name)
            .cloned()
            .unwrap_or_default();
        for (&val, txt) in values.iter().zip(text.iter()) {
            let code = vl_modify_key(val);
            // Stata truncates value-label text at the first NUL byte, caps at 32,000 bytes, and
            // treats empty or ASCII-space-only text (not tabs) as entry deletion.
            let raw = txt.as_bytes();
            let before_nul = match raw.iter().position(|&b| b == 0) {
                Some(pos) => &raw[..pos],
                None => raw,
            };
            let bytes = &before_nul[..before_nul.len().min(32_000)];
            if bytes.is_empty() || bytes.iter().all(|&b| b == b' ') {
                labels.remove(&code);
                raw_bytes.remove(&code);
            } else {
                match std::str::from_utf8(bytes) {
                    Ok(valid) => {
                        labels.insert(code, valid.to_string());
                        raw_bytes.remove(&code);
                    }
                    Err(_) => {
                        labels.insert(code, String::from_utf8_lossy(bytes).into_owned());
                        raw_bytes.insert(code, bytes.to_vec());
                    }
                }
            }
        }
        if labels.is_empty() {
            if existed {
                self.dataset_mut().remove_value_label(name);
            }
        } else {
            self.dataset_mut()
                .define_value_label_with_bytes(name.to_string(), labels, raw_bytes);
        }
        Ok(())
    }

    fn st_vldrop(&mut self, name: &str) -> MataResult<()> {
        validate_vl_name("st_vldrop()", name)?;
        if self.dataset().value_labels().contains_key(name) {
            self.dataset_mut().remove_value_label(name);
        }
        Ok(())
    }

    fn st_tempname(&mut self) -> MataResult<String> {
        Ok(self.allocate_tempname())
    }

    fn st_tempfilename(&mut self) -> MataResult<PathBuf> {
        Ok(self.allocate_tempfile())
    }

    fn c_value(&self, name: &str) -> MataResult<MataValue> {
        let key = name.trim();
        if key == "sysdir_base"
            && match c_scalar(self, key) {
                None => true,
                Some(StataScalar::String(s)) => s.is_empty(),
                _ => false,
            }
        {
            return Ok(MataValue::string(format!("{VIRTUAL_BUILTIN_ROOT_DIR}/")));
        }
        if key == "sysdir_updates" && c_scalar(self, key).is_none() {
            let updates = match c_scalar(self, "sysdir_stata") {
                Some(StataScalar::String(stata)) if !stata.is_empty() => {
                    format!("{}/ado/updates/", stata.trim_end_matches(['/', '\\']))
                }
                _ => String::new(),
            };
            return Ok(MataValue::string(updates));
        }
        Ok(match c_scalar(self, key) {
            Some(StataScalar::String(value)) => {
                MataValue::string(text_to_bytes(&value).into_owned())
            }
            Some(StataScalar::Float(value)) => MataValue::real(value),
            Some(StataScalar::Missing(tag)) => MataValue::missing(missing_to_mata(tag)),
            None => MataValue::missing(MissingTag::Dot),
        })
    }

    fn st_dropvar(&mut self, names: &[String]) -> MataResult<()> {
        let drop = exact_variables(self.dataset(), names)?;
        self.dataset_mut()
            .remove_variables(&drop)
            .map_err(passthrough)
    }

    fn st_dropvar_all(&mut self) -> MataResult<()> {
        let names = self.dataset().variables().iter().map(|v| v.name.clone());
        let names: Vec<String> = names.collect();
        let dataset = self.dataset_mut();
        dataset.remove_variables(&names).map_err(passthrough)?;
        dataset.reset_without_variables();
        Ok(())
    }

    fn st_keepvar(&mut self, names: &[String]) -> MataResult<()> {
        let keep = exact_variables(self.dataset(), names)?;
        let drop: Vec<String> = self
            .dataset()
            .variables()
            .iter()
            .filter(|var| !keep.contains(&var.name))
            .map(|var| var.name.clone())
            .collect();
        self.dataset_mut()
            .remove_variables(&drop)
            .map_err(passthrough)
    }

    fn st_dropobs(&mut self, obs: &[usize]) -> MataResult<()> {
        let n_obs = self.dataset().n_obs();
        let mut keep = vec![true; n_obs];
        for &number in obs {
            keep[obs_number(n_obs, number)?] = false;
        }
        self.dataset_mut().retain_rows(&keep).map_err(passthrough)
    }

    fn st_varrename(&mut self, old: &str, new: &str) -> MataResult<()> {
        let ds = self.dataset();
        if ds.variable_index(old).is_none() {
            return Err(MataError::host(
                RC_INVALID_VARNAME,
                format!("variable {old} not found"),
            ));
        }
        if !is_valid_stata_name(new)
            || new.len() > MAX_NAME_LEN
            || RESERVED_NAMES.contains(&new)
            || StataStorageType::parse(new).is_some()
        {
            return Err(MataError::host(
                RC_INVALID_VARNAME,
                format!("{new} invalid name"),
            ));
        }
        if ds.variable_index(new).is_some() {
            return Err(out_of_range(format!("variable {new} already defined")));
        }
        self.dataset_mut()
            .rename_variable(old, new)
            .map_err(passthrough)
    }

    fn st_updata(&self) -> MataResult<bool> {
        Ok(self.dataset().is_dirty())
    }

    fn st_updata_set(&mut self, changed: bool) -> MataResult<()> {
        if changed {
            // Touching the value-label table marks the data changed without restructuring.
            let _ = self.dataset_mut().value_labels_mut();
        } else {
            self.dataset_mut().mark_clean();
        }
        Ok(())
    }

    fn find_file(&self, name: &str, path: Option<&str>) -> MataResult<Option<String>> {
        Ok(find_file_on_path(self, name, path))
    }

    fn builtin_virtual_file(&self, path: &Path) -> Option<&'static [u8]> {
        builtin_color_style_bytes_for_path(path)
    }

    fn is_builtin_virtual_path(&self, path: &Path) -> bool {
        is_under_virtual_builtin_namespace(path)
    }

    fn fs_uses_virtual(&self) -> bool {
        self.is_virtual_fs()
    }

    fn write_waiting_text(&self) {
        crate::session::write_file::write_waiting(None);
    }

    fn fs_is_file(&self, path: &Path) -> bool {
        if is_under_virtual_builtin_namespace(path) {
            return builtin_color_style_bytes_for_path(path).is_some();
        }
        StataSession::fs_is_file(self, path)
    }

    fn fs_is_dir(&self, path: &Path) -> bool {
        if is_under_virtual_builtin_namespace(path) {
            return is_virtual_builtin_root(path) || is_virtual_builtin_style_dir(path);
        }
        StataSession::fs_is_dir(self, path)
    }

    fn fs_exists(&self, path: &Path) -> bool {
        if is_under_virtual_builtin_namespace(path) {
            return is_virtual_builtin_root(path)
                || is_virtual_builtin_style_dir(path)
                || builtin_color_style_bytes_for_path(path).is_some();
        }
        StataSession::fs_exists(self, path)
    }

    fn fs_list_dir(&self, path: &Path, filetype: &str) -> std::io::Result<Vec<String>> {
        if is_under_virtual_builtin_namespace(path) {
            return list_virtual_builtin_dir(path, filetype)
                .map(|entries| entries.into_iter().map(str::to_string).collect())
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("virtual built-in directory {} not found", path.display()),
                    )
                });
        }
        if inside_stata_installation(path) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "clean-room: refusing directory listing inside a StataCorp installation directory: {}",
                    path.display()
                ),
            ));
        }
        if let Some(mem_fs) = self.memory_fs() {
            let entries = mem_fs.list_dir(path)?;
            let mut out = Vec::new();
            for entry in entries {
                let wanted = match filetype {
                    "files" => !entry.is_dir,
                    "dirs" => entry.is_dir,
                    _ => false,
                };
                if wanted {
                    out.push(entry.name);
                }
            }
            return Ok(out);
        }
        let mut out = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let Ok(entry) = entry else { continue };
            let entry_path = entry.path();
            // Follow symlinks for file/dir classification like Stata 19.5 (skipping dangling
            // symlinks whose `stat()` fails and any symlink pointing inside a StataCorp
            // installation directory).
            let ft = match entry.file_type() {
                Ok(ft) if ft.is_symlink() => {
                    if std::fs::canonicalize(&entry_path)
                        .ok()
                        .is_some_and(|real| inside_stata_installation(&real))
                    {
                        continue;
                    }
                    match std::fs::metadata(&entry_path) {
                        Ok(meta) => meta.file_type(),
                        Err(_) => continue,
                    }
                }
                Ok(ft) => ft,
                Err(_) => continue,
            };
            let wanted = match filetype {
                "files" => ft.is_file(),
                "dirs" => ft.is_dir(),
                "other" => !ft.is_file() && !ft.is_dir(),
                _ => false,
            };
            if wanted {
                out.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
        Ok(out)
    }

    fn fs_read_bytes(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        if is_under_virtual_builtin_namespace(path) {
            return builtin_color_style_bytes_for_path(path)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("virtual built-in file {} not found", path.display()),
                    )
                });
        }
        StataSession::fs_read_bytes(self, path)
    }

    fn fs_write_bytes(
        &self,
        path: &Path,
        bytes: &[u8],
        replace: bool,
        append: bool,
    ) -> std::io::Result<()> {
        if is_under_virtual_builtin_namespace(path) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!("built-in virtual path {} is read-only", path.display()),
            ));
        }
        if append {
            StataSession::fs_append_bytes(self, path, bytes)
        } else {
            StataSession::fs_write_bytes(self, path, bytes, replace, true)
        }
    }

    fn fs_remove_file(&self, path: &Path) -> std::io::Result<()> {
        if is_under_virtual_builtin_namespace(path) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!("built-in virtual path {} is read-only", path.display()),
            ));
        }
        StataSession::fs_remove_file(self, path)
    }

    fn mkdir(&self, dir: &str, public: bool) -> MataResult<i32> {
        if dir.is_empty()
            || canonical_virtual_builtin_path(self.working_directory(), Path::new(dir)).is_some()
        {
            return Ok(693);
        }
        let target = resolve_dir_target(self, dir)?;
        if canonical_virtual_builtin_path(self.working_directory(), &target).is_some() {
            return Ok(693);
        }
        if self.fs_may_change().is_err() || StataSession::fs_create_dir(self, &target).is_err() {
            return Ok(693);
        }
        #[cfg(unix)]
        if public && !self.is_virtual_fs() {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755));
        }
        #[cfg(not(unix))]
        let _ = public;
        Ok(0)
    }

    fn rmdir(&self, dir: &str) -> MataResult<i32> {
        if dir.trim().is_empty()
            || canonical_virtual_builtin_path(self.working_directory(), Path::new(dir)).is_some()
        {
            return Ok(693);
        }
        let target = resolve_dir_target(self, dir)?;
        if canonical_virtual_builtin_path(self.working_directory(), &target).is_some() {
            return Ok(693);
        }
        if self.is_virtual_fs() || self.fs_may_change().is_err() {
            return Ok(693);
        }
        // Reject removing the session working directory or confined workspace root (matches
        // Stata 19.5 returning `693` for `_rmdir(".")` while keeping the directory intact).
        if let Ok(canon_target) = std::fs::canonicalize(&target) {
            if let Ok(canon_cwd) = std::fs::canonicalize(self.working_directory())
                && canon_target == canon_cwd
            {
                return Ok(693);
            }
            if let Some(root) = self.workspace_policy().root()
                && let Ok(canon_root) = std::fs::canonicalize(root)
                && canon_target == canon_root
            {
                return Ok(693);
            }
            self.authorize_path(&canon_target, PathAccess::Dir)
                .map_err(|err| MataError::host(err.rc(), session_error_text(&err)))?;
            if inside_stata_installation(&canon_target) {
                return Err(MataError::host(
                    RC_FILE_NOT_OPENED,
                    format!(
                        "clean-room: refusing directory removal inside a StataCorp installation directory: {}",
                        canon_target.display()
                    ),
                ));
            }
        }
        Ok(match std::fs::remove_dir(&target) {
            Ok(()) => 0,
            Err(_) => 693,
        })
    }

    fn chdir(&mut self, dir: &str) -> MataResult<i32> {
        if canonical_virtual_builtin_path(self.working_directory(), Path::new(dir)).is_some() {
            return Ok(170);
        }
        let raw_dir: std::borrow::Cow<'_, str> = if dir.is_empty() {
            if self.is_virtual_fs() {
                return Ok(0);
            }
            match crate::state_root::user_home().and_then(|home| home.into_string().ok()) {
                Some(home) => std::borrow::Cow::Owned(home),
                None => return Ok(170),
            }
        } else {
            std::borrow::Cow::Borrowed(dir)
        };
        let target = resolve_dir_target(self, &raw_dir)?;
        if canonical_virtual_builtin_path(self.working_directory(), &target).is_some() {
            return Ok(170);
        }
        if !StataSession::fs_is_dir(self, &target) {
            return Ok(170);
        }
        let final_dir = if self.is_virtual_fs() {
            target
        } else {
            let canon = std::fs::canonicalize(&target).unwrap_or(target);
            let authorized = self
                .authorize_path(&canon, PathAccess::Dir)
                .map_err(|err| MataError::host(err.rc(), session_error_text(&err)))?;
            if inside_stata_installation(&authorized) {
                return Err(MataError::host(
                    RC_FILE_NOT_OPENED,
                    format!(
                        "clean-room: refusing {} inside a StataCorp installation directory",
                        authorized.display()
                    ),
                ));
            }
            authorized
        };
        self.set_working_directory(final_dir);
        Ok(0)
    }

    fn timer(&mut self, op: TimerOp) -> MataResult<Option<(f64, f64)>> {
        let timers = self.mata_timers_mut();
        Ok(match op {
            TimerOp::On(t) => {
                timers.on(t);
                None
            }
            TimerOp::Off(t) => {
                timers.off(t);
                None
            }
            TimerOp::Clear(t) => {
                timers.clear(t);
                None
            }
            TimerOp::Value(t) => Some(timers.value(t)),
        })
    }

    fn mata_library_lookup(&self, name: &str) -> MataResult<Option<String>> {
        crate::runtime::mata_runtime::library_lookup(self, name)
    }

    fn mata_library_store(&mut self, library: &str, name: &str, source: &str) -> MataResult<()> {
        crate::runtime::mata_runtime::library_store(self, library, name, source)
    }

    fn processors(&self) -> usize {
        Self::processors(self)
    }

    fn cancel_poll(&self) -> Option<std::sync::Arc<dyn Fn() -> bool + Send + Sync>> {
        let token = self.cancel_token().clone();
        Some(std::sync::Arc::new(move || token.is_cancelled()))
    }

    fn try_run_in_pool(&self, n_workers: usize, worker: &(dyn Fn(usize) + Sync)) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let pool_threads = Self::processors(self);
            let active = pool_threads.min(n_workers);
            if active <= 1 {
                return false;
            }
            // Always request the full session `pool_threads` from `crate::parallel::try_run_in_pool`
            // so the single-slot cached Rayon pool never tears down and rebuilds across varying
            // loop batch sizes; cap active parallelism inside `rayon::scope` to `active`.
            crate::parallel::try_run_in_pool(pool_threads, || {
                rayon::scope(|s| {
                    for wid in 1..active {
                        s.spawn(move |_| worker(wid));
                    }
                    worker(0);
                });
            })
            .is_some()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (n_workers, worker);
            false
        }
    }

    fn parallel_rng_snapshot(&self) -> Option<String> {
        let rng = Self::rng_state(self);
        if rng.unsupported().is_some() {
            return None;
        }
        Some(rng.state_code())
    }

    fn parallel_rng_restore(&mut self, state: &str) -> bool {
        let Some(rng) = Self::rng_state(self).with_state_code(state) else {
            return false;
        };
        self.set_rng_state(rng);
        true
    }
}

/// Validate a Stata string display format (`%Ns`, `%-Ns`, `%~Ns`, width `1..=2045`; black-box
/// Stata 19.5 rejects uppercase `%NS`, `%0s`, `%2046s`, and leading/trailing spaces).
pub(crate) fn is_valid_string_display_format(fmt: &str) -> bool {
    let Some(rest) = fmt.strip_prefix('%') else {
        return false;
    };
    let rest = rest
        .strip_prefix('-')
        .or_else(|| rest.strip_prefix('~'))
        .unwrap_or(rest);
    let Some(digits) = rest.strip_suffix('s') else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && digits
            .parse::<usize>()
            .is_ok_and(|w| (1..=2045).contains(&w))
}

/// Validate a Stata numeric display format (`%w.d[gfe][c]`, `%t*`, `%d*`, `%21x`, `%16H`/`%16L`,
/// `%8H`/`%8L`, `%tb<cal>`; rejects string formats, `%w.dec`, and `decimals >= width`).
pub(crate) fn is_valid_numeric_display_format(fmt: &str) -> bool {
    use crate::runtime::expr_ext::{DisplayFormat, NumericKind, parse_display_format};
    match parse_display_format(fmt) {
        Some(DisplayFormat::Numeric {
            kind,
            width,
            decimals,
            comma,
            ..
        }) => {
            if kind == NumericKind::Exponential && comma {
                return false;
            }
            decimals < width
        }
        Some(DisplayFormat::Time { .. }) => true,
        Some(DisplayFormat::Str { .. }) => false,
        None => {
            if matches!(
                fmt,
                "%21x" | "%-21x" | "%16H" | "%16L" | "%8H" | "%8L" | "%tg" | "%-tg"
            ) {
                return true;
            }
            if let Some(d_rest) = fmt.strip_prefix("%d").or_else(|| fmt.strip_prefix("%-d")) {
                return !d_rest.is_empty()
                    && d_rest.bytes().all(|b| {
                        b.is_ascii_alphanumeric()
                            || matches!(b, b'_' | b'-' | b'/' | b'.' | b',' | b':' | b' ' | b'!')
                    });
            }
            if let Some(cal) = fmt.strip_prefix("%tb").or_else(|| fmt.strip_prefix("%-tb")) {
                let cal_name = cal.split(':').next().unwrap_or("");
                return !cal_name.is_empty()
                    && cal_name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_');
            }
            false
        }
    }
}

/// Run a Mata store that Stata does not count as a data change (`st_store()`, `st_sstore()`,
/// view writes, `st_addobs()`; black-box Stata 19.5): `c(changed)` / `st_updata()` keep their
/// value. The revision counters still record the change.
fn keeping_changed_flag<T>(
    session: &mut StataSession,
    store: impl FnOnce(&mut StataSession) -> MataResult<T>,
) -> MataResult<T> {
    let was_changed = session.dataset().is_dirty();
    let result = store(session);
    if !was_changed {
        session.dataset_mut().mark_clean();
    }
    result
}

/// The distinct variables `names` names exactly (`st_dropvar()` / `st_keepvar()`: no
/// abbreviations, wildcards, or ranges), checked before anything changes: an unknown name is
/// `r(3300)`.
fn exact_variables(ds: &StataDataset, names: &[String]) -> MataResult<Vec<String>> {
    let mut out: Vec<String> = Vec::with_capacity(names.len());
    for name in names {
        if ds.variable_index(name).is_none() {
            return Err(out_of_range(format!("variable {name} not found")));
        }
        if !out.contains(name) {
            out.push(name.clone());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Paths: findfile(), pathjoin(), the clean-room guard
// ---------------------------------------------------------------------------------------------

/// Authorize a directory target (`mkdir`, `rmdir`, `chdir`) under `PathAccess::Dir` (excluding
/// single-file grants) and enforce clean-room StataCorp installation protection.
fn resolve_dir_target(session: &StataSession, dir: &str) -> MataResult<PathBuf> {
    let expanded = crate::commands::graphics::expand_session_tilde(session, dir);
    let lexical = StataSession::resolve_os_path(session, expanded);
    let lexical = if session.is_virtual_fs() || lexical.is_absolute() {
        lexical
    } else {
        std::path::absolute(&lexical).unwrap_or(lexical)
    };
    let authorized = session
        .authorize_path(&lexical, PathAccess::Dir)
        .map_err(|err| MataError::host(err.rc(), session_error_text(&err)))?;
    if inside_stata_installation(&authorized) {
        return Err(MataError::host(
            RC_FILE_NOT_OPENED,
            format!(
                "clean-room: refusing {} inside a StataCorp installation directory",
                authorized.display()
            ),
        ));
    }
    Ok(authorized)
}

/// `_rc` for a file that could not be opened.
const RC_FILE_NOT_OPENED: i32 = 603;

/// `true` when `path` (or, for a path that does not exist yet, its directory) lies inside a
/// StataCorp installation directory. Only existence is checked; nothing there is read.
fn inside_stata_installation(path: &Path) -> bool {
    let dir = if path.is_dir() {
        Some(path)
    } else {
        path.parent()
    };
    dir.filter(|d| !d.as_os_str().is_empty())
        .is_some_and(is_stata_installation_dir)
}

/// Mata `pathjoin(p1, p2)` (black-box Stata 19.5): an empty part yields the other unchanged;
/// otherwise `p2` has its backslashes turned into slashes and one leading slash dropped, and
/// is appended to `p1` with a separating slash unless `p1` already ends in one.
#[must_use]
pub fn mata_pathjoin(p1: &str, p2: &str) -> String {
    if p2.is_empty() {
        return p1.to_string();
    }
    if p1.is_empty() {
        return p2.to_string();
    }
    let q = p2.replace('\\', "/");
    let q = q.strip_prefix('/').unwrap_or(&q);
    if p1.ends_with('/') {
        format!("{p1}{q}")
    } else {
        format!("{p1}/{q}")
    }
}

/// A `PERSONAL` / `PLUS` / `OLDPLACE` directory as a path-list entry (with Stata's trailing
/// separator).
fn sysdir_entry(dir: Option<&PathBuf>) -> Option<String> {
    dir.map(|dir| {
        let text = dir.display().to_string();
        if text.ends_with('/') {
            text
        } else {
            format!("{text}/")
        }
    })
}

enum FindfileDir {
    Real(String),
    BuiltinBase,
}

/// The directories a `findfile()` path names, in order: `;`-separated entries with enclosing
/// quotes removed (blanks are kept), the codewords `PERSONAL` / `PLUS` / `OLDPLACE` resolved,
/// empty entries skipped, and `BASE` mapped to clean-room virtual built-in color styles.
/// StataCorp installation directories (`SITE` / `UPDATES` / `STATA` and any disk `BASE`) are
/// never searched.
fn findfile_dirs(session: &StataSession, path: Option<&str>) -> Vec<FindfileDir> {
    let sysdirs = session.ado_sysdirs();
    let codeword = |entry: &AdoPathEntry| -> Option<FindfileDir> {
        match entry {
            AdoPathEntry::Base => Some(FindfileDir::BuiltinBase),
            AdoPathEntry::Site => None,
            AdoPathEntry::Cwd => Some(FindfileDir::Real(".".to_string())),
            AdoPathEntry::Personal => {
                sysdir_entry(sysdirs.personal.as_ref()).map(FindfileDir::Real)
            }
            AdoPathEntry::Plus => sysdir_entry(sysdirs.plus.as_ref()).map(FindfileDir::Real),
            AdoPathEntry::Oldplace => {
                sysdir_entry(sysdirs.oldplace.as_ref()).map(FindfileDir::Real)
            }
            AdoPathEntry::Dir(raw) => Some(FindfileDir::Real(raw.clone())),
        }
    };
    let Some(list) = path else {
        return session.ado_path().iter().filter_map(codeword).collect();
    };
    list.split(';')
        .filter_map(|raw| {
            let entry = raw
                .strip_prefix('"')
                .and_then(|e| e.strip_suffix('"'))
                .unwrap_or(raw);
            match entry {
                "" | "SITE" | "UPDATES" | "STATA" => None,
                "BASE" => Some(FindfileDir::BuiltinBase),
                "PERSONAL" => codeword(&AdoPathEntry::Personal),
                "PLUS" => codeword(&AdoPathEntry::Plus),
                "OLDPLACE" => codeword(&AdoPathEntry::Oldplace),
                other => Some(FindfileDir::Real(other.to_string())),
            }
        })
        .collect()
}

/// Mata `findfile(name [, path])` (black-box Stata 19.5): the first of `pathjoin(dir, name)` and
/// `pathjoin(dir, subdir/name)` (`subdir` is `"style"` for `*.style` files and otherwise the
/// lowercased first character of `name`, `_` when it is not a letter) that is a regular file,
/// over the directories of `path` (the ado-path when absent), reported exactly as joined
/// (`./name` for the working directory). `BASE` entries match clean-room virtual built-in
/// `color-*.style` files without touching the host filesystem. An empty or absolute name, a
/// directory, and a path naming no directory find nothing. Only files a confined session may
/// read, outside every StataCorp installation directory, are found.
fn find_file_on_path(session: &StataSession, name: &str, path: Option<&str>) -> Option<String> {
    if name.is_empty() || Path::new(name).is_absolute() {
        return None;
    }
    let letter = name
        .chars()
        .next()
        .filter(char::is_ascii_alphabetic)
        .map_or_else(|| "_".to_string(), |c| c.to_ascii_lowercase().to_string());
    let is_style = Path::new(name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("style"));
    let subdir = if is_style { "style" } else { letter.as_str() };
    for dir in findfile_dirs(session, path) {
        match dir {
            FindfileDir::BuiltinBase => {
                let leaf = name
                    .strip_prefix("style/")
                    .or_else(|| name.strip_prefix("style\\"))
                    .unwrap_or(name);
                if builtin_color_style(leaf).is_some() {
                    return Some(virtual_builtin_style_path(leaf));
                }
            }
            FindfileDir::Real(dir) => {
                if canonical_virtual_builtin_path(session.working_directory(), Path::new(&dir))
                    .is_some_and(|p| is_virtual_builtin_root(&p))
                {
                    let leaf = name
                        .strip_prefix("style/")
                        .or_else(|| name.strip_prefix("style\\"))
                        .unwrap_or(name);
                    if builtin_color_style(leaf).is_some() {
                        return Some(virtual_builtin_style_path(leaf));
                    }
                    continue;
                }
                let direct = mata_pathjoin(&dir, name);
                let nested = mata_pathjoin(&mata_pathjoin(&dir, subdir), name);
                for candidate in [direct, nested] {
                    if is_findable_file(session, &candidate) {
                        return Some(candidate);
                    }
                }
            }
        }
    }
    None
}

fn is_findable_file(session: &StataSession, candidate: &str) -> bool {
    let Ok(path) = session.authorize_path(&session.lexical_path(candidate), PathAccess::Read)
    else {
        return false;
    };
    if session.is_virtual_fs() {
        return session.fs_is_file(&path);
    }
    if !std::fs::metadata(&path).is_ok_and(|meta| meta.is_file()) {
        return false;
    }
    let real = std::fs::canonicalize(&path).unwrap_or(path);
    !real.parent().is_some_and(is_stata_installation_dir)
}

// ---------------------------------------------------------------------------------------------
// Timers
// ---------------------------------------------------------------------------------------------

/// Highest timer number.
const MAX_TIMER: usize = 100;

#[derive(Debug, Clone, Copy, Default)]
struct Timer {
    /// Seconds accumulated by finished periods.
    seconds: f64,
    /// Periods started.
    count: u64,
    /// Start of the running period.
    started: Option<Instant>,
}

/// Timers `1`-`100`, shared by Mata `timer_on()` / `timer_off()` / `timer_clear()` /
/// `timer_value()` and the `timer` command (black-box Stata 19.5): a period is counted when
/// it starts; turning on a running timer or off a stopped one changes nothing; a cleared or
/// unused timer reads `(0, 0)`.
#[derive(Debug, Clone, Default)]
pub struct MataTimers {
    timers: BTreeMap<usize, Timer>,
}

impl MataTimers {
    pub fn on(&mut self, t: usize) {
        let timer = self.timers.entry(t).or_default();
        if timer.started.is_none() {
            timer.started = Some(Instant::now());
            timer.count += 1;
        }
    }

    pub fn off(&mut self, t: usize) {
        if let Some(timer) = self.timers.get_mut(&t)
            && let Some(start) = timer.started.take()
        {
            timer.seconds += start.elapsed().as_secs_f64();
        }
    }

    /// Reset timer `t`, or every timer.
    pub fn clear(&mut self, t: Option<usize>) {
        match t {
            Some(t) => {
                self.timers.remove(&t);
            }
            None => self.timers.clear(),
        }
    }

    /// `(seconds, periods)` of timer `t` (finished periods only).
    #[must_use]
    pub fn value(&self, t: usize) -> (f64, f64) {
        self.timers.get(&t).map_or((0.0, 0.0), |timer| {
            // Period counts stay far below 2^53.
            #[allow(clippy::cast_precision_loss)]
            let count = timer.count as f64;
            (timer.seconds, count)
        })
    }

    /// Timers that have run at least once, in order.
    fn used(&self) -> Vec<usize> {
        self.timers
            .iter()
            .filter(|(_, timer)| timer.count > 0)
            .map(|(&t, _)| t)
            .collect()
    }
}

/// The `timer on|off #`, `timer clear [#]`, and `timer list [#]` command. `timer list` is
/// r-class: `r(t#)` holds a timer's seconds and `r(nt#)` its periods, for the named timer or
/// every timer that has run.
pub fn exec_timer(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let mut words = rest.split_whitespace();
    let sub = words.next().unwrap_or("");
    let args: Vec<&str> = words.collect();
    let number = |text: &str| -> Result<usize, SessionError> {
        text.parse::<usize>()
            .ok()
            .filter(|t| (1..=MAX_TIMER).contains(t))
            .ok_or_else(|| {
                SessionError::syntax(format!("timer {text} invalid; timers are 1 to {MAX_TIMER}"))
            })
    };
    let at_most_one = |args: &[&str]| -> Result<Option<usize>, SessionError> {
        match args {
            [] => Ok(None),
            [t] => number(t).map(Some),
            _ => Err(SessionError::syntax("timer: too many timer numbers")),
        }
    };
    match sub {
        "on" | "off" => {
            let [t] = args.as_slice() else {
                return Err(SessionError::syntax(format!(
                    "timer {sub} requires one timer number"
                )));
            };
            let t = number(t)?;
            let timers = session.mata_timers_mut();
            if sub == "on" {
                timers.on(t);
            } else {
                timers.off(t);
            }
            Ok(())
        }
        "clear" => {
            let t = at_most_one(&args)?;
            session.mata_timers_mut().clear(t);
            Ok(())
        }
        "list" => {
            let listed = match at_most_one(&args)? {
                Some(t) => vec![t],
                None => session.mata_timers().used(),
            };
            let values: Vec<(usize, (f64, f64))> = listed
                .into_iter()
                .map(|t| (t, session.mata_timers().value(t)))
                .filter(|&(_, (_, count))| count > 0.0)
                .collect();
            let r = session.r_returns_mut();
            r.clear();
            for &(t, (seconds, count)) in &values {
                r.set_scalar(format!("t{t}"), StataScalar::from_f64(seconds));
                r.set_scalar(format!("nt{t}"), StataScalar::from_f64(count));
            }
            for (t, (seconds, count)) in values {
                let mean = seconds / count;
                session.write_output_line(&format!(
                    "{t:>4}: {seconds:>9.2} / {count:>8} = {mean:>10.4}"
                ));
            }
            Ok(())
        }
        _ => Err(SessionError::syntax(format!(
            "timer: unknown subcommand `{sub}` (on, off, clear, list)"
        ))),
    }
}

/// `stata(cmd)` on the command's exact bytes: they become kernel text with non-UTF-8 bytes
/// escaped (`crate::byte_text`), so a byte expanded into a string literal stays one byte.
fn exec_stata_bytes(
    session: &mut StataSession,
    cmd: &[u8],
    options: ExecStataOptions,
) -> MataResult<i32> {
    let cmd = bytes_to_text(&cmd[before_nul(cmd)]);
    let (_nesting, depth) = NestingGuard::enter();
    let output_enabled = session.output_enabled();
    if options.nooutput {
        session.set_output_enabled(false);
    }
    if options.nomacrolocal {
        session.push_local_frame();
    }
    // The nesting depth feeds the executor's program-depth guard, so runaway
    // Mata -> stata() -> Mata recursion fails with r(198) instead of exhausting the stack.
    let result = crate::runtime::execute_command_of_mata(session, &cmd, depth);
    if options.nomacrolocal {
        session.drop_local_frame();
    }
    session.set_output_enabled(output_enabled);
    match result {
        Ok(()) => Ok(0),
        Err(err) => {
            if !options.nooutput {
                session.write_output_line(&session_error_text(&err));
            }
            Ok(err.rc())
        }
    }
}

// =============================================================================================
// putmata
// =============================================================================================

/// One `putmata` target: a Mata global and the variables forming its columns.
struct PutmataTarget {
    name: String,
    vars: Vec<String>,
}

/// Parse a `putmata` list: `varlist` (one global per variable, named after it),
/// `name=varname`, and `name=(varlist)`.
fn parse_putmata_targets(
    dataset: &StataDataset,
    list: &str,
) -> Result<Vec<PutmataTarget>, SessionError> {
    // `name = var` spacing is tolerated.
    let mut text = String::with_capacity(list.len());
    let mut chars = list.trim().chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            let mut ws = String::from(c);
            while chars.peek().is_some_and(|n| n.is_whitespace()) {
                ws.push(chars.next().expect("peeked"));
            }
            if chars.peek() == Some(&'=') || text.ends_with('=') {
                continue;
            }
            text.push(' ');
            continue;
        }
        text.push(c);
    }
    let mut targets = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b' ' {
            i += 1;
            continue;
        }
        let start = i;
        let mut depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                b' ' if depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        let token = &text[start..i];
        if let Some((name, source)) = token.split_once('=') {
            if !is_valid_stata_name(name) {
                return Err(SessionError::syntax(format!(
                    "putmata: invalid name `{name}`"
                )));
            }
            let grouped = source.starts_with('(') && source.ends_with(')');
            let raw = if grouped {
                &source[1..source.len() - 1]
            } else {
                source
            };
            let vars = crate::commands::resolve_varlist(dataset, raw, false)?;
            if !grouped && vars.len() != 1 {
                return Err(SessionError::syntax(format!(
                    "putmata: {name}= requires one variable or a parenthesized varlist"
                )));
            }
            targets.push(PutmataTarget {
                name: name.to_string(),
                vars,
            });
        } else {
            for var in crate::commands::resolve_varlist(dataset, token, false)? {
                targets.push(PutmataTarget {
                    name: var.clone(),
                    vars: vec![var],
                });
            }
        }
    }
    if targets.is_empty() {
        return Err(SessionError::syntax("putmata: varlist required"));
    }
    Ok(targets)
}

/// `putmata putlist [if] [in] [, replace omitmissing view]`: copy variables into Mata global
/// column vectors / matrices (`view` is stored as a copy).
pub(crate) fn exec_putmata(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = crate::commands::split_options(rest);
    let (mut replace, mut omitmissing) = (false, false);
    for opt in crate::commands::parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        if name == "replace" {
            replace = true;
        } else if name.len() >= 4 && "omitmissing".starts_with(&name) {
            omitmissing = true;
        } else if name != "view" {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let (list, if_expr, in_range) = crate::commands::extract_if_in(main)?;
    let targets = parse_putmata_targets(session.dataset(), &list)?;
    let mut mask = crate::commands::eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let dataset = session.dataset();
    if omitmissing {
        for target in &targets {
            for var in &target.vars {
                let column = dataset.variable(var).expect("resolved").data();
                if column.storage_type().is_numeric() {
                    for (row, keep) in mask.iter_mut().enumerate() {
                        if !matches!(column.get_num(row), Some(StataNum::Finite(_))) {
                            *keep = false;
                        }
                    }
                }
            }
        }
    }
    let obs = if mask.iter().all(|&b| b) {
        ObsSelection::Range {
            first: 0,
            len: mask.len(),
        }
    } else {
        ObsSelection::List((0..mask.len()).filter(|&r| mask[r]).collect())
    };
    let threads = session.processors();
    let mut values = Vec::with_capacity(targets.len());
    for target in &targets {
        let columns: Vec<Cow<'_, ColumnData>> = target
            .vars
            .iter()
            .map(|v| Cow::Borrowed(dataset.variable(v).expect("resolved").data()))
            .collect();
        let numeric = columns
            .iter()
            .filter(|c| c.storage_type().is_numeric())
            .count();
        let value = if numeric == columns.len() {
            MataValue::RealMatrix(
                gather_real(&columns, obs.as_slice(), threads).map_err(SessionError::from)?,
            )
        } else if numeric == 0 {
            MataValue::StringMatrix(
                gather_string(&columns, obs.as_slice()).map_err(SessionError::from)?,
            )
        } else {
            return Err(SessionError::type_mismatch(format!(
                "putmata: {} mixes numeric and string variables",
                target.name
            )));
        };
        values.push((target.name.clone(), value));
    }
    if !replace
        && let Some((name, _)) = values
            .iter()
            .find(|(name, _)| session.mata_vm().global(name).is_some())
    {
        return Err(SessionError::runtime(
            110,
            format!("putmata: Mata matrix {name} already exists; specify replace"),
        ));
    }
    let mut vm = rustata_mata::vm::MataVm::default();
    session.swap_mata_vm(&mut vm);
    let mut result = Ok(());
    for (name, value) in values {
        if let Err(err) = vm.set_global(&name, value) {
            result = Err(SessionError::from(err));
            break;
        }
    }
    session.swap_mata_vm(&mut vm);
    result?;
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(obs.len() as f64));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// getmata
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum GetmataToken {
    LParen,
    RParen,
    Eq,
    Word(String),
}

#[derive(Debug, Clone)]
enum GetmataSpec {
    Single {
        target: String,
        source: String,
    },
    Multi {
        targets: Vec<String>,
        source: String,
    },
    Stub {
        stub: String,
        source: String,
    },
}

enum GetmataSource {
    Real(RealMatrix),
    String(StringMatrix),
}

impl GetmataSource {
    fn rows(&self) -> usize {
        match self {
            Self::Real(m) => m.rows(),
            Self::String(m) => m.rows(),
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::Real(m) => m.cols(),
            Self::String(m) => m.cols(),
        }
    }

    fn is_string(&self) -> bool {
        matches!(self, Self::String(_))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum GetmataIdKey {
    NumFinite(u64),
    NumMissing(usize),
    Bytes(Vec<u8>),
}

impl GetmataIdKey {
    #[inline]
    fn from_stata_num(n: StataNum) -> Self {
        match n {
            StataNum::Finite(v) => Self::NumFinite(if v == 0.0 { 0u64 } else { v.to_bits() }),
            StataNum::Missing(tag) => Self::NumMissing(tag.index()),
        }
    }

    #[inline]
    fn from_mata_real(r: MataReal) -> Self {
        Self::from_stata_num(num_from_mata(r))
    }
}

fn tokenize_getmata_list(input: &str) -> Result<Vec<GetmataToken>, SessionError> {
    let mut tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut paren_depth = 0usize;
    while i < bytes.len() {
        let ch = input[i..].chars().next().expect("valid UTF-8");
        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }
        match ch {
            '(' => {
                paren_depth += 1;
                tokens.push(GetmataToken::LParen);
                i += 1;
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                tokens.push(GetmataToken::RParen);
                i += 1;
            }
            '=' => {
                tokens.push(GetmataToken::Eq);
                i += 1;
            }
            _ => {
                let start = i;
                // Black-box Stata 19.5 (`gettoken`): inside a parenthesized target list
                // (`paren_depth > 0`), a token that begins with `` `" `` or `"` terminates
                // immediately at its matching closing `"'` or `"` (so `("a""b")=M2`,
                // ``(`"a"'`"b"')=M2``, and `("a"b)=M2` split into two targets), whereas an
                // unquoted-start token (`(a"b")=M2`, `using"foo"`) or top-level quoted sequence
                // (`"a""b"=M2`) scans until whitespace/`(`/`)`/`=`.
                if paren_depth > 0 && bytes[i..].starts_with(b"`\"") {
                    let mut compound_depth = 1usize;
                    i += 2;
                    while i < bytes.len() && compound_depth > 0 {
                        if bytes[i..].starts_with(b"`\"") {
                            compound_depth += 1;
                            i += 2;
                        } else if bytes[i..].starts_with(b"\"'") {
                            compound_depth -= 1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    tokens.push(GetmataToken::Word(input[start..i].to_string()));
                } else if paren_depth > 0 && bytes[i] == b'"' {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == b'"' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    tokens.push(GetmataToken::Word(input[start..i].to_string()));
                } else if paren_depth > 0 {
                    // Unquoted-start token inside `(...)`: Stata `gettoken` scans up to the next
                    // whitespace/`(`/`)`/`=` without entering quote mode mid-token, so
                    // `(mix3"a b")=M2` splits into `mix3"a` and `b"` (`r(198)` / `r(103)` on 1-col).
                    while i < bytes.len() {
                        let c = input[i..].chars().next().expect("valid UTF-8");
                        if c.is_whitespace() || matches!(c, '(' | ')' | '=') {
                            break;
                        }
                        i += c.len_utf8();
                    }
                    tokens.push(GetmataToken::Word(input[start..i].to_string()));
                } else {
                    let mut in_quotes = false;
                    let mut compound_depth = 0usize;
                    while i < bytes.len() {
                        if !in_quotes && bytes[i..].starts_with(b"`\"") {
                            compound_depth += 1;
                            i += 2;
                            continue;
                        }
                        if compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
                            compound_depth -= 1;
                            i += 2;
                            continue;
                        }
                        if compound_depth == 0 && bytes[i] == b'"' {
                            in_quotes = !in_quotes;
                            i += 1;
                            continue;
                        }
                        if !in_quotes && compound_depth == 0 {
                            let c = input[i..].chars().next().expect("valid UTF-8");
                            if c.is_whitespace() || matches!(c, '(' | ')' | '=') {
                                break;
                            }
                            i += c.len_utf8();
                        } else {
                            i += 1;
                        }
                    }
                    tokens.push(GetmataToken::Word(input[start..i].to_string()));
                }
            }
        }
    }
    Ok(tokens)
}

fn strip_outer_stata_quotes(tok: &str) -> &str {
    if let Some(inner) = tok.strip_prefix("`\"").and_then(|s| s.strip_suffix("\"'")) {
        inner
    } else if let Some(inner) = tok.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        inner
    } else {
        tok
    }
}

fn starts_with_disallowed_qualifier(word: &str) -> bool {
    for kw in ["if", "in", "using"] {
        if let Some(rest) = word.strip_prefix(kw) {
            match rest.chars().next() {
                None => return true,
                Some(ch) if !(ch.is_alphabetic() || ch.is_ascii_digit() || ch == '_') => {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn check_getmata_disallowed_qualifiers(main: &str) -> Result<(), SessionError> {
    let trimmed = main.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if has_disallowed_weight_clause(trimmed) {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let tokens = tokenize_getmata_list(trimmed)?;
    let mut paren_depth = 0usize;
    for tok in &tokens {
        match tok {
            GetmataToken::LParen => paren_depth += 1,
            GetmataToken::RParen => paren_depth = paren_depth.saturating_sub(1),
            GetmataToken::Word(w) if paren_depth == 0 && starts_with_disallowed_qualifier(w) => {
                return Err(SessionError::runtime(101, "if/in/using not allowed"));
            }
            _ => {}
        }
    }
    Ok(())
}

fn is_stata_weight_keyword(tok: &str) -> bool {
    let ab = |full: &str, min: usize| tok.len() >= min && full.starts_with(tok);
    ab("weight", 1) || ab("fweight", 2) || ab("aweight", 2) || ab("pweight", 2) || ab("iweight", 2)
}

fn has_disallowed_weight_clause(main: &str) -> bool {
    let bytes = main.as_bytes();
    let mut i = 0usize;
    let mut paren_depth = 0usize;
    let mut in_quotes = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes {
            match b {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' if paren_depth == 0 => {
                    let start = i + 1;
                    let mut end = start;
                    while end < bytes.len() && bytes[end] != b']' {
                        end += 1;
                    }
                    let inner = &main[start..end];
                    if let Some((lhs, _)) = inner.split_once('=')
                        && is_stata_weight_keyword(lhs.trim())
                    {
                        return true;
                    }
                    i = if end < bytes.len() { end + 1 } else { end };
                    continue;
                }
                _ => {}
            }
        }
        i += 1;
    }
    false
}

fn parse_getmata_specs(main: &str) -> Result<Vec<GetmataSpec>, SessionError> {
    let trimmed = main.trim();
    if trimmed.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let tokens = tokenize_getmata_list(trimmed)?;
    if tokens.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }

    let mut specs = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        match &tokens[i] {
            GetmataToken::LParen => {
                i += 1;
                let mut inner = Vec::new();
                while i < tokens.len() && !matches!(tokens[i], GetmataToken::RParen) {
                    match &tokens[i] {
                        GetmataToken::Word(w) => {
                            // Black-box Stata 19.5: `gettoken` strips one layer of quotes around
                            // parenthesized target tokens (`getmata ("a" "b")=M`, `("v*")=M`).
                            inner.push(strip_outer_stata_quotes(w).to_string());
                        }
                        GetmataToken::Eq => {
                            // Inside `(...)`, Stata `gettoken` yields `=` as a literal target
                            // token so column-count conformability (`r(103)`/`r(102)`) is checked
                            // before validating target names (`r(198)`).
                            inner.push("=".to_string());
                        }
                        _ => {
                            return Err(SessionError::syntax(
                                "getmata: invalid parenthesized variable list",
                            ));
                        }
                    }
                    i += 1;
                }
                if i >= tokens.len() || !matches!(tokens[i], GetmataToken::RParen) {
                    return Err(SessionError::syntax("getmata: unmatched `(`"));
                }
                i += 1; // consume ')'
                if inner.is_empty() {
                    return Err(SessionError::syntax("getmata: empty variable list `()`"));
                }
                if i >= tokens.len() || !matches!(tokens[i], GetmataToken::Eq) {
                    return Err(SessionError::syntax(
                        "getmata: parenthesized variable list requires `= matname`",
                    ));
                }
                i += 1; // consume '='
                let source = match tokens.get(i) {
                    Some(GetmataToken::Word(src)) => {
                        i += 1;
                        src.clone()
                    }
                    _ => {
                        return Err(SessionError::syntax(
                            "getmata: Mata matrix name required after `=`",
                        ));
                    }
                };
                if !crate::commands::is_valid_stata_name_syntax(&source) {
                    return Err(SessionError::syntax(format!(
                        "getmata: invalid Mata matrix name `{source}`"
                    )));
                }
                // Defer LHS stub/target name validation until after RHS matrix lookup and column
                // conformability checks so Stata 19.5's error precedence (`r(111)` -> `r(459)` /
                // `r(102)` / `r(103)` -> `r(198)`) holds on multi-error invalid calls.
                if inner.len() == 1 && inner[0].ends_with('*') {
                    let stub = &inner[0][..inner[0].len() - 1];
                    specs.push(GetmataSpec::Stub {
                        stub: stub.to_string(),
                        source,
                    });
                } else {
                    specs.push(GetmataSpec::Multi {
                        targets: inner,
                        source,
                    });
                }
            }
            GetmataToken::Word(lhs) => {
                let target = lhs.clone();
                i += 1;
                let has_eq = matches!(tokens.get(i), Some(GetmataToken::Eq));
                let source = if has_eq {
                    i += 1;
                    match tokens.get(i) {
                        Some(GetmataToken::Word(rhs)) => {
                            i += 1;
                            rhs.clone()
                        }
                        _ => {
                            return Err(SessionError::syntax(
                                "getmata: Mata vector name required after `=`",
                            ));
                        }
                    }
                } else {
                    target.clone()
                };
                if !crate::commands::is_valid_stata_name_syntax(&source) {
                    return Err(SessionError::syntax(format!(
                        "getmata: invalid Mata vector name `{source}`"
                    )));
                }
                if has_eq && target.ends_with('*') {
                    let stub = &target[..target.len() - 1];
                    specs.push(GetmataSpec::Stub {
                        stub: stub.to_string(),
                        source,
                    });
                } else {
                    specs.push(GetmataSpec::Single { target, source });
                }
            }
            GetmataToken::RParen | GetmataToken::Eq => {
                return Err(SessionError::syntax("getmata: invalid syntax"));
            }
        }
    }

    if specs.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    Ok(specs)
}

fn parse_getmata_id_arg(raw: &str) -> Result<Option<(String, Option<String>)>, SessionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let parts: Vec<&str> = trimmed.split('=').collect();
    match parts.as_slice() {
        [lhs] => {
            let mut words = lhs.split_whitespace();
            let Some(var_tok) = words.next() else {
                return Ok(None);
            };
            if words.next().is_some() {
                return Err(SessionError::runtime(
                    3001,
                    "getmata: invalid id() specification",
                ));
            }
            Ok(Some((var_tok.to_string(), None)))
        }
        [lhs, rhs] => {
            let mut lwords = lhs.split_whitespace();
            let mut rwords = rhs.split_whitespace();
            let (Some(var_tok), Some(vec_tok)) = (lwords.next(), rwords.next()) else {
                return Err(SessionError::runtime(
                    3001,
                    "getmata: invalid id() specification",
                ));
            };
            if lwords.next().is_some() || rwords.next().is_some() {
                return Err(SessionError::runtime(
                    3001,
                    "getmata: invalid id() specification",
                ));
            }
            Ok(Some((var_tok.to_string(), Some(vec_tok.to_string()))))
        }
        _ => Err(SessionError::runtime(
            3001,
            "getmata: invalid id() specification",
        )),
    }
}

fn resolve_getmata_idvar(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    let ds = session.dataset();
    if let Some(var) = ds.variable(raw) {
        return Ok(var.name.clone());
    }
    if session.varabbrev() && crate::commands::is_valid_stata_name_syntax(raw) {
        let matches: Vec<&str> = ds
            .variables()
            .iter()
            .filter(|v| v.name.starts_with(raw))
            .map(|v| v.name.as_str())
            .collect();
        match matches.as_slice() {
            [only] => return Ok((*only).to_string()),
            [] => {}
            _ => {
                return Err(SessionError::runtime(
                    111,
                    format!("{raw} ambiguous abbreviation"),
                ));
            }
        }
    }
    Err(SessionError::runtime(
        111,
        format!("variable {raw} not found"),
    ))
}

fn snapshot_mata_global(
    session: &mut StataSession,
    name: &str,
) -> Result<GetmataSource, SessionError> {
    let Some(val) = session.mata_vm().global(name).cloned() else {
        return Err(SessionError::runtime(
            111,
            format!("Mata matrix {name} not found"),
        ));
    };
    let resolved = match val {
        MataValue::View(handle) => session
            .view_read_mut(&handle, None, None)
            .map_err(SessionError::from)?,
        other => other,
    };
    match resolved {
        MataValue::RealMatrix(m) => Ok(GetmataSource::Real(m)),
        MataValue::StringMatrix(m) => Ok(GetmataSource::String(m)),
        _ => Err(SessionError::type_mismatch(format!(
            "getmata: Mata matrix {name} must be real or string"
        ))),
    }
}

#[inline]
fn is_exact_stata_long_int(v: f64) -> bool {
    v.fract() == 0.0 && v >= f64::from(MIN_STATA_LONG) && v <= f64::from(MAX_STATA_LONG)
}

fn choose_new_numeric_type(
    values: &[StataNum],
    double_opt: bool,
    default_type: StataStorageType,
) -> StataStorageType {
    let mut all_long_int = true;
    let mut any_finite = false;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut any_exceeds_float = false;
    let max_float = f64::from(MAX_STATA_FLOAT);

    for &cell in values {
        if let StataNum::Finite(v) = cell {
            any_finite = true;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            if v.abs() > max_float {
                any_exceeds_float = true;
            }
            if all_long_int && !is_exact_stata_long_int(v) {
                all_long_int = false;
            }
        }
    }

    if !any_finite {
        return StataStorageType::Byte;
    }
    if all_long_int {
        if min_v >= f64::from(MIN_STATA_BYTE) && max_v <= f64::from(MAX_STATA_BYTE) {
            return StataStorageType::Byte;
        }
        if min_v >= f64::from(MIN_STATA_INT) && max_v <= f64::from(MAX_STATA_INT) {
            return StataStorageType::Int;
        }
        return StataStorageType::Long;
    }
    if double_opt || default_type == StataStorageType::Double || any_exceeds_float {
        StataStorageType::Double
    } else {
        StataStorageType::Float
    }
}

fn choose_existing_numeric_type(
    existing: StataStorageType,
    written_values: &[StataNum],
) -> StataStorageType {
    let mut all_long_int = true;
    let mut any_finite = false;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    for &cell in written_values {
        if let StataNum::Finite(v) = cell {
            any_finite = true;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            if all_long_int && !is_exact_stata_long_int(v) {
                all_long_int = false;
            }
        }
    }

    let incoming = if !any_finite {
        StataStorageType::Byte
    } else if all_long_int {
        if min_v >= f64::from(MIN_STATA_BYTE) && max_v <= f64::from(MAX_STATA_BYTE) {
            StataStorageType::Byte
        } else if min_v >= f64::from(MIN_STATA_INT) && max_v <= f64::from(MAX_STATA_INT) {
            StataStorageType::Int
        } else {
            StataStorageType::Long
        }
    } else {
        StataStorageType::Double
    };

    match (existing, incoming) {
        (StataStorageType::Double, _) | (_, StataStorageType::Double) => StataStorageType::Double,
        (StataStorageType::Float, StataStorageType::Long) => StataStorageType::Double,
        (StataStorageType::Float, _) => StataStorageType::Float,
        (StataStorageType::Long, _) | (_, StataStorageType::Long) => StataStorageType::Long,
        (StataStorageType::Int, _) | (_, StataStorageType::Int) => StataStorageType::Int,
        _ => StataStorageType::Byte,
    }
}

fn build_numeric_column(storage: StataStorageType, cells: &[StataNum]) -> ColumnData {
    match storage {
        StataStorageType::Byte => {
            let v: Vec<PackedByte> = cells.iter().map(|&c| c.to_packed_byte()).collect();
            ColumnData::Byte(v.into())
        }
        StataStorageType::Int => {
            let v: Vec<PackedInt> = cells.iter().map(|&c| c.to_packed_int()).collect();
            ColumnData::Int(v.into())
        }
        StataStorageType::Long => {
            let v: Vec<PackedLong> = cells.iter().map(|&c| c.to_packed_long()).collect();
            ColumnData::Long(v.into())
        }
        StataStorageType::Float => {
            let v: Vec<PackedFloat> = cells.iter().map(|&c| c.to_packed_float()).collect();
            ColumnData::Float(v.into())
        }
        StataStorageType::Double => {
            let v: Vec<PackedDouble> = cells.iter().map(|&c| c.to_packed_double()).collect();
            ColumnData::Double(v.into())
        }
        _ => unreachable!("numeric storage required"),
    }
}

fn parse_getmata_options(
    opts_raw: &str,
) -> Result<(bool, bool, bool, bool, Option<String>), SessionError> {
    let mut double_opt = false;
    let mut replace = false;
    let mut update = false;
    let mut force = false;
    let mut id_seen = false;
    let mut id_raw: Option<String> = None;

    let bytes = opts_raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'('
            && bytes[i] != b')'
        {
            i += 1;
        }
        let name = &opts_raw[name_start..i];
        if name.is_empty() {
            return Err(SessionError::syntax("getmata: invalid option syntax"));
        }
        let arg = if i < bytes.len() && bytes[i] == b'(' {
            i += 1; // consume '('
            let arg_start = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                if depth > 0 {
                    i += 1;
                }
            }
            if depth != 0 {
                return Err(SessionError::syntax(format!(
                    "getmata: unmatched `(` in option {name}"
                )));
            }
            let inner = opts_raw[arg_start..i].to_string();
            i += 1; // consume ')'
            Some(inner)
        } else {
            None
        };

        match (name, arg) {
            ("double", None) if !double_opt => double_opt = true,
            ("replace", None) if !replace => replace = true,
            ("force", None) if !force => force = true,
            ("up" | "upd" | "upda" | "updat" | "update", None) if !update => update = true,
            ("id", Some(inner)) if !id_seen => {
                id_seen = true;
                id_raw = Some(inner);
            }
            _ => {
                return Err(SessionError::option_not_allowed(name));
            }
        }
    }

    if replace && update {
        return Err(SessionError::syntax(
            "options replace and update may not be combined",
        ));
    }
    Ok((double_opt, replace, update, force, id_raw))
}

/// `getmata getlist [, double replace update force id(varname[=vecname])]`:
/// copy Mata vectors and matrices into Stata dataset variables.
pub(crate) fn exec_getmata(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use std::collections::{HashMap, HashSet};

    // Black-box Stata 19.5: `getmata` is `rclass` and clears `r()` immediately upon entry (even
    // if option/syntax/runtime validation fails; `by:` rejects before entering `getmata`).
    session.r_returns_mut().clear();

    let (main, opts_raw) = crate::commands::split_options(rest);
    // Check disallowed `if`/`in`/`using`/`[weight]` qualifiers before option validation
    // (Stata 19.5 parses `syntax` left-to-right: `r(101)` precedes option `r(198)`).
    check_getmata_disallowed_qualifiers(main)?;
    let (double_opt, replace, update, force, id_raw) = parse_getmata_options(opts_raw)?;

    let specs = parse_getmata_specs(main)?;
    let id_spec = match id_raw.as_deref() {
        Some(raw) => parse_getmata_id_arg(raw)?,
        None => None,
    };

    // Snapshot all source Mata globals before any dataset mutation (supports Views, including
    // self-views onto replaced variables, and guarantees atomicity on validation errors).
    let mut sources: Vec<GetmataSource> = Vec::with_capacity(specs.len());
    let mut assignments: Vec<(String, usize, usize)> = Vec::new(); // (target_name, source_idx, col_idx)
    let mut seen_targets: HashSet<String> = HashSet::new();
    let mut max_target_rows = 0usize;

    for (src_idx, spec) in specs.iter().enumerate() {
        let src_name = match spec {
            GetmataSpec::Single { source, .. }
            | GetmataSpec::Multi { source, .. }
            | GetmataSpec::Stub { source, .. } => source.as_str(),
        };
        let mat = snapshot_mata_global(session, src_name)?;
        let rows = mat.rows();
        let cols = mat.cols();
        max_target_rows = max_target_rows.max(rows);

        match spec {
            GetmataSpec::Single { target, .. } => {
                if cols == 0 {
                    return Err(SessionError::runtime(
                        459,
                        format!("getmata: Mata vector {src_name} has 0 columns"),
                    ));
                }
                if cols > 1 {
                    return Err(SessionError::runtime(
                        102,
                        format!("getmata: Mata matrix {src_name} has {cols} columns; expected 1"),
                    ));
                }
                if !crate::commands::is_valid_stata_varname(target) {
                    return Err(SessionError::syntax(format!(
                        "getmata: invalid variable name `{target}`"
                    )));
                }
                if rows == 0 {
                    return Err(SessionError::runtime(
                        3300,
                        format!("getmata: Mata vector {src_name} has 0 rows"),
                    ));
                }
                if !seen_targets.insert(target.clone()) {
                    return Err(SessionError::syntax(format!(
                        "getmata: variable {target} specified more than once"
                    )));
                }
                assignments.push((target.clone(), src_idx, 0));
            }
            GetmataSpec::Multi { targets, .. } => {
                if cols == 0 {
                    return Err(SessionError::runtime(
                        459,
                        format!("getmata: Mata matrix {src_name} has 0 columns"),
                    ));
                }
                if cols > targets.len() {
                    return Err(SessionError::runtime(
                        102,
                        format!(
                            "getmata: too few variables specified for {src_name} ({cols} columns)"
                        ),
                    ));
                }
                if cols < targets.len() {
                    return Err(SessionError::runtime(
                        103,
                        format!(
                            "getmata: too many variables specified for {src_name} ({cols} columns)"
                        ),
                    ));
                }
                for target in targets {
                    if !crate::commands::is_valid_stata_varname(target) {
                        return Err(SessionError::syntax(format!(
                            "getmata: invalid variable name `{target}`"
                        )));
                    }
                }
                if rows == 0 {
                    return Err(SessionError::runtime(
                        3300,
                        format!("getmata: Mata matrix {src_name} has 0 rows"),
                    ));
                }
                for (j, target) in targets.iter().enumerate() {
                    if !seen_targets.insert(target.clone()) {
                        return Err(SessionError::syntax(format!(
                            "getmata: variable {target} specified more than once"
                        )));
                    }
                    assignments.push((target.clone(), src_idx, j));
                }
            }
            GetmataSpec::Stub { stub, .. } => {
                if stub.is_empty() || !crate::commands::is_valid_stata_name_syntax(stub) {
                    return Err(SessionError::syntax(format!(
                        "getmata: invalid stub `{stub}*`"
                    )));
                }
                if cols > 0 && rows == 0 {
                    return Err(SessionError::runtime(
                        3300,
                        format!("getmata: Mata matrix {src_name} has 0 rows"),
                    ));
                }
                for j in 0..cols {
                    let target = format!("{stub}{}", j + 1);
                    if !crate::commands::is_valid_stata_varname(&target) {
                        return Err(SessionError::syntax(format!(
                            "getmata: invalid generated variable name `{target}`"
                        )));
                    }
                    if !seen_targets.insert(target.clone()) {
                        return Err(SessionError::syntax(format!(
                            "getmata: variable {target} specified more than once"
                        )));
                    }
                    assignments.push((target, src_idx, j));
                }
            }
        }
        sources.push(mat);
    }

    // Validate existing target variables and type compatibility (deferring `strL` + `update`
    // until after observation-count / `id()` row-count validation, matching Stata 19.5's error
    // priority `r(459)` before `r(3300)`).
    let mut any_new_target = false;
    let mut strl_update_target: Option<String> = None;
    for (target_name, src_idx, _) in &assignments {
        let src_is_str = sources[*src_idx].is_string();
        if let Some(existing) = session.dataset().variable(target_name) {
            if !replace && !update {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {target_name} already defined"),
                ));
            }
            let existing_ty = existing.storage_type();
            if existing_ty.is_numeric() && src_is_str {
                return Err(SessionError::type_mismatch(format!(
                    "type mismatch: cannot store string Mata vector into numeric variable {target_name}"
                )));
            }
            if existing_ty.is_string() && !src_is_str {
                return Err(SessionError::runtime(
                    3598,
                    format!(
                        "type mismatch: cannot store numeric Mata vector into string variable {target_name}"
                    ),
                ));
            }
            if existing_ty == StataStorageType::StrL && update && strl_update_target.is_none() {
                strl_update_target = Some(target_name.clone());
            }
        } else {
            any_new_target = true;
        }
    }

    let old_n = session.dataset().n_obs();
    let old_k = session.dataset().variables().len();

    // Validate `id(idvar[=idvec])` and build observation match table, or validate positional `_N`.
    let (has_id, id_matches, final_n): (bool, Vec<Option<usize>>, usize) = if let Some((
        raw_idvar,
        raw_idvec,
    )) = id_spec
    {
        let idvar_name = resolve_getmata_idvar(session, &raw_idvar)?;
        let idvec_name = match raw_idvec {
            Some(v) => v,
            None => idvar_name.clone(),
        };
        if !crate::commands::is_valid_stata_name_syntax(&idvec_name) {
            return Err(SessionError::syntax(format!(
                "getmata: invalid Mata id vector name `{idvec_name}`"
            )));
        }
        let id_src = snapshot_mata_global(session, &idvec_name)?;
        let id_cols = id_src.cols();
        let id_rows = id_src.rows();
        if id_cols == 0 {
            return Err(SessionError::runtime(
                459,
                format!("getmata: Mata id vector {idvec_name} has 0 columns"),
            ));
        }
        if id_cols > 1 {
            return Err(SessionError::runtime(
                102,
                format!("getmata: Mata id vector {idvec_name} must be a column vector"),
            ));
        }

        let id_col = session
            .dataset()
            .variable(&idvar_name)
            .expect("resolved idvar")
            .data();
        if id_col.storage_type().is_string() != id_src.is_string() {
            return Err(SessionError::type_mismatch(format!(
                "type mismatch between {idvar_name} and {idvec_name}"
            )));
        }

        for src in &sources {
            let r = src.rows();
            if !force && r != id_rows {
                return Err(SessionError::runtime(
                    459,
                    format!(
                        "getmata: target matrix has {r} rows, expected {id_rows} to match {idvec_name}"
                    ),
                ));
            }
            if force && r < id_rows {
                return Err(SessionError::runtime(
                    3301,
                    format!(
                        "getmata: target matrix has {r} rows, fewer than {id_rows} rows of {idvec_name}"
                    ),
                ));
            }
        }
        if id_rows == 0 || old_n == 0 {
            return Err(SessionError::runtime(
                3300,
                "getmata: id() requires non-empty dataset and id vector",
            ));
        }

        let mut vec_index: HashMap<GetmataIdKey, usize> = HashMap::with_capacity(id_rows);
        match &id_src {
            GetmataSource::Real(m) => {
                for (r, &cell) in m.as_slice().iter().enumerate() {
                    let key = GetmataIdKey::from_mata_real(cell);
                    if vec_index.insert(key, r).is_some() {
                        return Err(SessionError::runtime(
                            459,
                            format!("getmata: {idvec_name} does not uniquely identify rows"),
                        ));
                    }
                }
            }
            GetmataSource::String(m) => {
                for (r, cell) in m.as_slice().iter().enumerate() {
                    let key = GetmataIdKey::Bytes(cell.as_bytes().to_vec());
                    if vec_index.insert(key, r).is_some() {
                        return Err(SessionError::runtime(
                            459,
                            format!("getmata: {idvec_name} does not uniquely identify rows"),
                        ));
                    }
                }
            }
        }

        let mut ds_seen: HashSet<GetmataIdKey> = HashSet::with_capacity(old_n);
        let mut matches: Vec<Option<usize>> = Vec::with_capacity(old_n);
        let mut matched_count = 0usize;
        for obs in 0..old_n {
            let key = match id_col {
                ColumnData::Str(col) => GetmataIdKey::Bytes(col.bytes_at(obs).to_vec()),
                ColumnData::StrL(col) => GetmataIdKey::Bytes(col[obs].as_bytes().to_vec()),
                _ => GetmataIdKey::from_stata_num(
                    id_col
                        .get_num(obs)
                        .unwrap_or(StataNum::Missing(StataMissing::Dot)),
                ),
            };
            if !ds_seen.insert(key.clone()) {
                return Err(SessionError::runtime(
                    459,
                    format!("getmata: {idvar_name} does not uniquely identify observations"),
                ));
            }
            let m = vec_index.get(&key).copied();
            if m.is_some() {
                matched_count += 1;
            }
            matches.push(m);
        }

        if matched_count == 0 && any_new_target {
            return Err(SessionError::runtime(
                3300,
                "getmata: no matching observations found for id()",
            ));
        }
        let target_n = old_n.max(id_rows).max(max_target_rows);
        (true, matches, target_n)
    } else {
        let dataset_empty = old_n == 0 && old_k == 0;
        if !dataset_empty && !force {
            for src in &sources {
                if src.rows() != old_n {
                    return Err(SessionError::runtime(
                        459,
                        format!(
                            "getmata: Mata matrix has {} rows, dataset has {old_n} observations; specify force",
                            src.rows()
                        ),
                    ));
                }
            }
        }
        let target_n = if dataset_empty {
            max_target_rows
        } else {
            old_n.max(max_target_rows)
        };
        (false, Vec::new(), target_n)
    };

    if let Some(target_name) = strl_update_target {
        return Err(SessionError::runtime(
            3300,
            format!("getmata: update not supported on strL variable {target_name}"),
        ));
    }

    // Expand `_N` if required.
    let was_dirty = session.dataset().is_dirty();
    if final_n > old_n {
        session.dataset_mut().set_obs(final_n)?;
        if assignments.is_empty() && !was_dirty {
            // Black-box Stata 19.5: 0-column `(v*)=J(k, 0, .)` expands `_N` without flipping
            // `c(changed)` on an unmodified empty dataset.
            session.dataset_mut().mark_clean();
        }
    }

    let default_num_type = session.default_numeric_type();

    // Materialize and write every assigned column.
    let mut k_new = 0usize;
    let mut k_existing = 0usize;
    for (target_name, src_idx, col_idx) in assignments {
        let src = &sources[src_idx];
        let src_rows = src.rows();
        let src_cols = src.cols();
        let existing_snapshot: Option<(StataStorageType, String, ColumnData)> = session
            .dataset()
            .variable(&target_name)
            .map(|v| (v.storage_type(), v.display_format.clone(), v.data().clone()));
        if existing_snapshot.is_some() {
            k_existing += 1;
        } else {
            k_new += 1;
        }

        let src_row_for_obs = |obs: usize| -> Option<usize> {
            if has_id {
                if obs < old_n { id_matches[obs] } else { None }
            } else if obs < src_rows {
                Some(obs)
            } else {
                None
            }
        };

        match src {
            GetmataSource::Real(mat) => {
                let data = mat.as_slice();
                let mut written_nums = Vec::new();
                for obs in 0..final_n {
                    if let Some(r) = src_row_for_obs(obs) {
                        written_nums.push(num_from_mata(data[r * src_cols + col_idx]));
                    }
                }

                if let Some((old_ty, _, old_col)) = existing_snapshot {
                    let final_ty = choose_existing_numeric_type(old_ty, &written_nums);
                    let mut cells = Vec::with_capacity(final_n);
                    for obs in 0..final_n {
                        let cell = if let Some(r) = src_row_for_obs(obs) {
                            num_from_mata(data[r * src_cols + col_idx])
                        } else if update && obs < old_n {
                            old_col
                                .get_num(obs)
                                .unwrap_or(StataNum::Missing(StataMissing::Dot))
                        } else {
                            StataNum::Missing(StataMissing::Dot)
                        };
                        cells.push(cell);
                    }
                    let col = build_numeric_column(final_ty, &cells);
                    session
                        .dataset_mut()
                        .replace_variable_data(&target_name, col)?;
                } else {
                    let final_ty =
                        choose_new_numeric_type(&written_nums, double_opt, default_num_type);
                    let mut cells = Vec::with_capacity(final_n);
                    for obs in 0..final_n {
                        let cell = if let Some(r) = src_row_for_obs(obs) {
                            num_from_mata(data[r * src_cols + col_idx])
                        } else {
                            StataNum::Missing(StataMissing::Dot)
                        };
                        cells.push(cell);
                    }
                    let col = build_numeric_column(final_ty, &cells);
                    session
                        .dataset_mut()
                        .add_variable(StataVariable::new(target_name, col))?;
                }
            }
            GetmataSource::String(mat) => {
                let data = mat.as_slice();
                let mut needs_strl = false;
                let mut max_written_len = 0usize;
                let max_fixed = usize::from(MAX_FIXED_STR_WIDTH);
                for obs in 0..final_n {
                    if let Some(r) = src_row_for_obs(obs) {
                        let bytes = data[r * src_cols + col_idx].as_bytes();
                        if bytes.len() > max_fixed || bytes.contains(&0) {
                            needs_strl = true;
                        }
                        max_written_len = max_written_len.max(bytes.len());
                    }
                }

                if let Some((old_ty, old_fmt, old_col)) = existing_snapshot {
                    let full_positional_overwrite = !has_id && src_rows >= final_n;
                    let final_ty = if needs_strl {
                        StataStorageType::StrL
                    } else if full_positional_overwrite {
                        match old_ty {
                            StataStorageType::Str(w) => StataStorageType::Str(
                                max_written_len.min(usize::from(w)).max(1) as u16,
                            ),
                            StataStorageType::StrL => {
                                StataStorageType::Str(max_written_len.clamp(1, max_fixed) as u16)
                            }
                            _ => unreachable!("string storage checked above"),
                        }
                    } else {
                        old_ty
                    };

                    let col = match final_ty {
                        StataStorageType::Str(width) => {
                            let mut dst = crate::dataset::FixedStrColumn::empty(width, final_n);
                            for obs in 0..final_n {
                                if let Some(r) = src_row_for_obs(obs) {
                                    dst.set_bytes(obs, data[r * src_cols + col_idx].as_bytes());
                                } else if update && obs < old_n {
                                    let existing_bytes = match &old_col {
                                        ColumnData::Str(c) => c.bytes_at(obs),
                                        ColumnData::StrL(c) => c[obs].as_bytes(),
                                        _ => b"",
                                    };
                                    dst.set_bytes(obs, existing_bytes);
                                }
                            }
                            ColumnData::Str(dst)
                        }
                        StataStorageType::StrL => {
                            let mut dst = vec![StrLValue::Text(String::new()); final_n];
                            for (obs, slot) in dst.iter_mut().enumerate() {
                                if let Some(r) = src_row_for_obs(obs) {
                                    *slot = mata_string_to_strl(&data[r * src_cols + col_idx]);
                                } else if update && obs < old_n {
                                    *slot = match &old_col {
                                        ColumnData::StrL(c) => c[obs].clone(),
                                        ColumnData::Str(c) => {
                                            let b = c.bytes_at(obs);
                                            match std::str::from_utf8(b) {
                                                Ok(t) if !b.contains(&0) => {
                                                    StrLValue::Text(t.to_string())
                                                }
                                                _ => StrLValue::Binary(b.to_vec()),
                                            }
                                        }
                                        _ => StrLValue::Text(String::new()),
                                    };
                                }
                            }
                            ColumnData::StrL(dst)
                        }
                        _ => unreachable!("string storage required"),
                    };

                    session
                        .dataset_mut()
                        .replace_variable_data(&target_name, col)?;
                    // Black-box Stata 19.5: promoting `str#` to `strL` (or shrinking `strL` to
                    // `str#`) updates the display format width to `max(w, 9)` keeping `-`/`~`
                    // alignment, matching `recast`/`compress`.
                    if old_ty != final_ty
                        && (old_ty == StataStorageType::StrL || final_ty == StataStorageType::StrL)
                    {
                        let align = match old_fmt.as_bytes().get(1) {
                            Some(b'-') => "-",
                            Some(b'~') => "~",
                            _ => "",
                        };
                        let w = match final_ty {
                            StataStorageType::Str(width) => width.max(9),
                            StataStorageType::StrL => 9,
                            _ => 9,
                        };
                        session
                            .dataset_mut()
                            .set_variable_format(&target_name, format!("%{align}{w}s"))?;
                    }
                } else {
                    let final_ty = if needs_strl {
                        StataStorageType::StrL
                    } else {
                        StataStorageType::Str(max_written_len.clamp(1, max_fixed) as u16)
                    };
                    let col = match final_ty {
                        StataStorageType::Str(width) => {
                            let mut dst = crate::dataset::FixedStrColumn::empty(width, final_n);
                            for obs in 0..final_n {
                                if let Some(r) = src_row_for_obs(obs) {
                                    dst.set_bytes(obs, data[r * src_cols + col_idx].as_bytes());
                                }
                            }
                            ColumnData::Str(dst)
                        }
                        StataStorageType::StrL => {
                            let mut dst = vec![StrLValue::Text(String::new()); final_n];
                            for (obs, slot) in dst.iter_mut().enumerate() {
                                if let Some(r) = src_row_for_obs(obs) {
                                    *slot = mata_string_to_strl(&data[r * src_cols + col_idx]);
                                }
                            }
                            ColumnData::StrL(dst)
                        }
                        _ => unreachable!("string storage required"),
                    };
                    session
                        .dataset_mut()
                        .add_variable(StataVariable::new(target_name, col))?;
                }
            }
        }
    }

    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("K_new", StataScalar::from_f64(k_new as f64));
    r.set_scalar("K_existing", StataScalar::from_f64(k_existing as f64));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::TraceKind;

    #[test]
    fn missing_tags_and_numeric_cells_round_trip_between_kernel_and_mata() {
        for (i, &missing) in STATA_MISSING_BY_INDEX.iter().enumerate() {
            let tag = missing_to_mata(missing);
            assert_eq!(usize::from(tag.index()), i);
            assert_eq!(tag.as_str(), missing.as_str());
            assert_eq!(missing_from_mata(tag), missing);
            let cell = num_to_mata(StataNum::Missing(missing));
            assert_eq!(cell.missing_tag(), Some(tag));
            assert_eq!(num_from_mata(cell), StataNum::Missing(missing));
        }
        assert_eq!(num_to_mata(StataNum::Finite(2.5)).value(), Some(2.5));
        assert_eq!(num_from_mata(MataReal::new(-3.0)), StataNum::Finite(-3.0));
    }

    #[test]
    fn mata_errors_keep_their_stata_return_codes_as_session_errors() {
        let cases = [
            (
                MataError::UnresolvedFunction("f".into()),
                3499,
                "f() not found",
            ),
            (
                MataError::UnsupportedBinaryMlib("lx.mlib".into()),
                199,
                "lx.mlib",
            ),
            (MataError::Interrupted, 1, "--Break--"),
            (
                MataError::InvalidatedView("V".into()),
                3498,
                "view invalidated",
            ),
            (
                MataError::NotImplemented("svd()".into()),
                199,
                "mata: svd()",
            ),
        ];
        for (err, rc, text) in cases {
            let session_err = SessionError::from(err);
            assert_eq!(session_err.rc(), rc);
            let shown = session_err.to_string();
            assert_eq!(shown.matches("(r(").count(), 1, "{shown}");
            assert!(shown.contains(text), "{shown}");
        }
    }

    #[test]
    fn host_forwards_revisions_trace_and_counts_without_recursing() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script("set obs 3\ngen double x = _n\n")
            .unwrap();
        let host: &mut dyn MataHost = &mut session;
        assert_eq!(host.st_nobs(), 3);
        assert_eq!(host.st_nvar(), 1);
        assert!(!host.is_interrupted());
        let (rev, srev) = (host.dataset_revision(), host.structural_revision());
        host.record_mata_fn_trace("myfn", "deadbeef");
        host.write_output("hi\n");
        host.rng_set_seed(12345).unwrap();
        let u = host.rng_uniform();
        assert!((0.0..1.0).contains(&u));
        assert!(host.rng_normal().is_finite());
        assert!(host.resolve_path("a.dta").unwrap().ends_with("a.dta"));
        let stale = host
            .st_view(&ObsSpec::All, &VarSpec::Names(vec!["x".into()]), None)
            .unwrap();
        assert_eq!(stale.structural_revision(), srev);
        assert_eq!(host.dataset_revision(), rev);

        session.run_script("drop in 1\n").unwrap();
        let host: &mut dyn MataHost = &mut session;
        assert!(host.structural_revision() > srev);
        let err = host.view_read(&stale, None, None).unwrap_err();
        assert_eq!(err.stata_rc(), 3214, "{err}");

        let entry = session.execution_trace().last().unwrap();
        assert_eq!(entry.kind, TraceKind::MataFn);
        assert_eq!(entry.name, "myfn");
        assert_eq!(entry.source_sha256, "deadbeef");
        assert_eq!(entry.source_path, None);
        assert!(session.output().contains("hi\n"));
    }

    #[test]
    fn names_split_into_namespaces_and_characteristics() {
        assert_eq!(split_namespace(" r( N ) "), (Namespace::R, "N"));
        assert_eq!(split_namespace("e(b)"), (Namespace::E, "b"));
        assert_eq!(split_namespace("s(x)"), (Namespace::S, "x"));
        assert_eq!(split_namespace("c(pwd)"), (Namespace::C, "pwd"));
        assert_eq!(split_namespace("myname"), (Namespace::Plain, "myname"));
        assert_eq!(split_characteristic("x[note1]"), Some(("x", "note1")));
        assert_eq!(split_characteristic("_dta[ts]"), Some(("_dta", "ts")));
        assert_eq!(split_characteristic("x[]"), None);
        assert_eq!(split_characteristic("x"), None);
    }

    #[test]
    fn stata_nesting_depth_unwinds_after_each_call() {
        let mut session = StataSession::new(std::env::temp_dir());
        let host: &mut dyn MataHost = &mut session;
        assert_eq!(
            host.exec_stata("local a 1", ExecStataOptions::default())
                .unwrap(),
            0
        );
        assert_eq!(STATA_NESTING.with(Cell::get), 0);
        assert_eq!(
            host.exec_stata("nosuchcommand_xyz", ExecStataOptions::default())
                .unwrap(),
            199
        );
        assert_eq!(STATA_NESTING.with(Cell::get), 0);
    }

    #[test]
    fn st_data_stamps_exact_missing_state_via_real_matrix_builder() {
        let mut session = StataSession::new(std::env::temp_dir());
        assert_eq!(
            session
                .exec_stata(
                    "clear\nset obs 4\ngen double a = _n\ngen double b = cond(_n == 3, .a, _n * 2)",
                    ExecStataOptions::default()
                )
                .unwrap(),
            0
        );
        let host: &dyn MataHost = &session;
        let m_fin = host
            .st_data(&ObsSpec::All, &VarSpec::Names(vec!["a".into()]), None)
            .unwrap();
        assert_eq!(m_fin.missing_state(), rustata_mata::MissingState::None);
        assert!(!m_fin.has_missing());

        let m_miss = host
            .st_data(
                &ObsSpec::All,
                &VarSpec::Names(vec!["a".into(), "b".into()]),
                None,
            )
            .unwrap();
        assert_eq!(m_miss.missing_state(), rustata_mata::MissingState::Any);
        assert!(m_miss.has_missing());

        // Restricting observations to rows 1..=2 excludes row 3 (.a), stamping None.
        let m_sub = host
            .st_data(
                &ObsSpec::Ranges(vec![(1, 2)]),
                &VarSpec::Names(vec!["a".into(), "b".into()]),
                None,
            )
            .unwrap();
        assert_eq!(m_sub.missing_state(), rustata_mata::MissingState::None);
        assert!(!m_sub.has_missing());
    }

    #[test]
    fn packed_converters_match_reference_bit_for_bit() {
        // Exhaustive byte check (-127..=100 + all 27 missing sentinels 101..=127).
        for raw in MIN_STATA_BYTE..=i8::MAX {
            let cell = PackedByte::from_raw(raw);
            assert_eq!(
                packed_byte_to_mata(cell).to_stata_double().to_bits(),
                num_to_mata(cell.to_stata_num()).to_stata_double().to_bits(),
                "PackedByte({raw})"
            );
        }
        // Int / long / float / double boundary, -0.0, subnormal, and all 27 missing tags.
        let int_samples = [
            PackedInt::finite(MIN_STATA_INT),
            PackedInt::finite(-1),
            PackedInt::finite(0),
            PackedInt::finite(1),
            PackedInt::finite(MAX_STATA_INT),
        ];
        for cell in int_samples
            .into_iter()
            .chain(STATA_MISSING_BY_INDEX.into_iter().map(PackedInt::missing))
        {
            assert_eq!(
                packed_int_to_mata(cell).to_stata_double().to_bits(),
                num_to_mata(cell.to_stata_num()).to_stata_double().to_bits()
            );
        }
        let long_samples = [
            PackedLong::finite(MIN_STATA_LONG),
            PackedLong::finite(-1),
            PackedLong::finite(0),
            PackedLong::finite(1),
            PackedLong::finite(MAX_STATA_LONG),
        ];
        for cell in long_samples
            .into_iter()
            .chain(STATA_MISSING_BY_INDEX.into_iter().map(PackedLong::missing))
        {
            assert_eq!(
                packed_long_to_mata(cell).to_stata_double().to_bits(),
                num_to_mata(cell.to_stata_num()).to_stata_double().to_bits()
            );
        }
        let float_samples = [
            PackedFloat::finite(-MAX_STATA_FLOAT),
            PackedFloat::from_raw(-0.0),
            PackedFloat::finite(0.0),
            PackedFloat::finite(f32::from_bits(1)),
            PackedFloat::finite(1.5),
            PackedFloat::finite(MAX_STATA_FLOAT),
        ];
        for cell in float_samples
            .into_iter()
            .chain(STATA_MISSING_BY_INDEX.into_iter().map(PackedFloat::missing))
        {
            assert_eq!(
                packed_float_to_mata(cell).to_stata_double().to_bits(),
                num_to_mata(cell.to_stata_num()).to_stata_double().to_bits()
            );
        }
        let double_samples = [
            PackedDouble::finite(-MAX_STATA_DOUBLE),
            PackedDouble::from_raw(-0.0),
            PackedDouble::finite(0.0),
            PackedDouble::finite(f64::from_bits(1)),
            PackedDouble::finite(1.5),
            PackedDouble::finite(MAX_STATA_DOUBLE),
        ];
        for cell in double_samples.into_iter().chain(
            STATA_MISSING_BY_INDEX
                .into_iter()
                .map(PackedDouble::missing),
        ) {
            assert_eq!(
                packed_double_to_mata(cell).to_stata_double().to_bits(),
                num_to_mata(cell.to_stata_num()).to_stata_double().to_bits()
            );
        }

        // Reverse coercion (`MataReal -> Packed*`) across boundaries, fractions, -0.0, overflows,
        // and all 27 missing tags.
        let mata_samples: Vec<MataReal> = [
            -MAX_STATA_DOUBLE,
            -1e40,
            -2_147_483_648.0,
            -2_147_483_647.999_999,
            -2_147_483_647.0,
            -32_768.0,
            -32_767.9,
            -32_767.0,
            -128.0,
            -127.999_999,
            -127.0,
            -0.9,
            -1e-300,
            -0.0,
            0.0,
            f64::from_bits(1),
            0.9,
            100.0,
            100.999_999,
            101.0,
            32_740.0,
            32_740.999_999,
            32_741.0,
            2_147_483_620.0,
            2_147_483_620.999_999,
            2_147_483_621.0,
            f64::from(MAX_STATA_FLOAT),
            1e40,
            MAX_STATA_DOUBLE,
        ]
        .into_iter()
        .map(MataReal::new)
        .chain(MATA_REAL_MISSING_BY_INDEX)
        .collect();
        for x in mata_samples {
            let ref_num = num_from_mata(x);
            assert_eq!(
                mata_to_packed_byte(x),
                ref_num.to_packed_byte(),
                "byte {x:?}"
            );
            assert_eq!(mata_to_packed_int(x), ref_num.to_packed_int(), "int {x:?}");
            assert_eq!(
                mata_to_packed_long(x),
                ref_num.to_packed_long(),
                "long {x:?}"
            );
            assert_eq!(
                mata_to_packed_float(x).to_bits(),
                ref_num.to_packed_float().to_bits(),
                "float {x:?}"
            );
            assert_eq!(
                mata_to_packed_double(x).to_bits(),
                ref_num.to_packed_double().to_bits(),
                "double {x:?}"
            );
            if !x.is_missing() {
                let v = x.to_stata_double();
                assert_eq!(mata_to_packed_byte_finite(v), ref_num.to_packed_byte());
                assert_eq!(mata_to_packed_int_finite(v), ref_num.to_packed_int());
                assert_eq!(mata_to_packed_long_finite(v), ref_num.to_packed_long());
                assert_eq!(
                    mata_to_packed_float_finite(v).to_bits(),
                    ref_num.to_packed_float().to_bits()
                );
            }
        }
    }

    #[test]
    fn parallel_and_serial_gather_and_store_are_bit_identical() {
        let mut session = StataSession::new(std::env::temp_dir());
        let script = r#"
clear
set obs 10000
quietly {
    gen byte b1 = cond(mod(_n, 29) == 0, ., cond(mod(_n, 29) == 1, .a, mod(_n, 90) - 40))
    gen int i1 = cond(mod(_n, 31) == 0, .b, _n * 2 - 10000)
    gen long l1 = cond(mod(_n, 37) == 0, .m, _n * 100 - 500000)
    gen float f1 = cond(mod(_n, 41) == 0, .y, _n * 0.125 - 500.0)
    gen double d1 = cond(mod(_n, 43) == 0, .z, _n * 1.375 - 5000.0)
    gen double d2 = _n * -0.5
    gen str6 s1 = cond(mod(_n, 5) == 0, "", "abc")
    gen long l2 = _n
    gen double d3 = _n * 0.25
    gen double d4 = _n * 0.5
    gen double d5 = _n * 0.75
    gen double d6 = _n * 1.25
    gen double d7 = _n * 1.5
    gen double d8 = _n * 1.75
    gen double d9 = _n * 2.25
    gen double d10 = _n * 2.5
    gen double d11 = _n * 2.75
    gen double d12 = _n * 3.25
}
"#;
        session.run_script(script).unwrap();

        let vars_wide = VarSpec::Names(vec![
            "b1 i1 l1 f1 d1 d2 s1 l2 d3 d4 d5 d6 d7 d8 d9 d10 d11 d12".into(),
        ]);
        // 10_000 * 18 = 180_000 >= 65_536 (exercises wide > 16-col group + parallel path).
        let par_threads = 4.min(session.processors_max()).max(1);
        session.set_processors(1).unwrap();
        let serial_all = MataHost::st_data(&session, &ObsSpec::All, &vars_wide, None).unwrap();
        let serial_range = MataHost::st_data(
            &session,
            &ObsSpec::Ranges(vec![(500, 9500)]),
            &vars_wide,
            None,
        )
        .unwrap();
        let view = MataHost::st_view(&session, &ObsSpec::All, &vars_wide, None).unwrap();
        let serial_view = MataHost::view_read(&session, &view, None, None)
            .unwrap()
            .as_real()
            .unwrap()
            .clone();

        session.set_processors(par_threads).unwrap();
        let par_all = MataHost::st_data(&session, &ObsSpec::All, &vars_wide, None).unwrap();
        let par_range = MataHost::st_data(
            &session,
            &ObsSpec::Ranges(vec![(500, 9500)]),
            &vars_wide,
            None,
        )
        .unwrap();
        let par_view = MataHost::view_read(&session, &view, None, None)
            .unwrap()
            .as_real()
            .unwrap()
            .clone();

        let assert_bits_eq = |a: &RealMatrix, b: &RealMatrix, label: &str| {
            assert_eq!(a.shape(), b.shape(), "{label} shape");
            for (idx, (x, y)) in a.as_slice().iter().zip(b.as_slice()).enumerate() {
                assert_eq!(
                    x.to_stata_double().to_bits(),
                    y.to_stata_double().to_bits(),
                    "{label} mismatch at cell {idx}: {x:?} vs {y:?}"
                );
            }
        };
        assert_bits_eq(&serial_all, &par_all, "st_data All 1T vs 4T");
        assert_bits_eq(&serial_all, &serial_view, "st_data vs view_read 1T");
        assert_bits_eq(&serial_view, &par_view, "view_read 1T vs 4T");
        assert_bits_eq(&serial_range, &par_range, "st_data Range 1T vs 4T");

        // Store bit-identity (1T L2 row-strip vs 4T parallel lane transpose) across all 5 types.
        let mut s_serial = session.clone();
        let mut s_par = session;
        let payload_vec: Vec<MataReal> = serial_all
            .as_slice()
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                if v.is_missing() {
                    v
                } else if k % 97 == 0 {
                    MataReal::new(-0.0)
                } else {
                    MataReal::new(v.to_stata_double() * 0.5 + 1.25)
                }
            })
            .collect();
        let payload =
            RealMatrix::from_vec(serial_all.rows(), serial_all.cols(), payload_vec).unwrap();

        s_serial.set_processors(1).unwrap();
        MataHost::st_store(&mut s_serial, &ObsSpec::All, &vars_wide, None, &payload).unwrap();
        s_par.set_processors(par_threads).unwrap();
        MataHost::st_store(&mut s_par, &ObsSpec::All, &vars_wide, None, &payload).unwrap();

        let after_serial = MataHost::st_data(&s_serial, &ObsSpec::All, &vars_wide, None).unwrap();
        s_par.set_processors(1).unwrap();
        let after_par = MataHost::st_data(&s_par, &ObsSpec::All, &vars_wide, None).unwrap();
        assert_bits_eq(&after_serial, &after_par, "st_store 1T vs 4T");

        // Single-column >= 65_536 cells parallel gather & store bit-identity + reference check.
        let mut s1 = StataSession::new(std::env::temp_dir());
        s1.run_script(
            "clear\nset obs 70000\nquietly gen double x = cond(mod(_n, 1000) == 0, .c, _n * 0.5)\n",
        )
        .unwrap();
        let xvar = VarSpec::Names(vec!["x".into()]);
        s1.set_processors(1).unwrap();
        let c1 = MataHost::st_data(&s1, &ObsSpec::All, &xvar, None).unwrap();
        s1.set_processors(par_threads).unwrap();
        let c4 = MataHost::st_data(&s1, &ObsSpec::All, &xvar, None).unwrap();
        assert_bits_eq(&c1, &c4, "single-col st_data 1T vs 4T");

        let single_payload = RealMatrix::col_vector(
            c1.as_slice()
                .iter()
                .enumerate()
                .map(|(idx, &v)| {
                    if idx % 777 == 0 {
                        MataReal::missing(MissingTag::E)
                    } else if idx % 500 == 0 {
                        MataReal::new(-0.0)
                    } else {
                        MataReal::new(v.value().unwrap_or(0.0) * -2.0 + 3.5)
                    }
                })
                .collect(),
        );
        let mut s1_par = s1.clone();
        s1.set_processors(1).unwrap();
        MataHost::st_store(&mut s1, &ObsSpec::All, &xvar, None, &single_payload).unwrap();
        s1_par.set_processors(par_threads).unwrap();
        MataHost::st_store(&mut s1_par, &ObsSpec::All, &xvar, None, &single_payload).unwrap();
        s1_par.set_processors(1).unwrap();
        let sc1 = MataHost::st_data(&s1, &ObsSpec::All, &xvar, None).unwrap();
        let sc4 = MataHost::st_data(&s1_par, &ObsSpec::All, &xvar, None).unwrap();
        assert_bits_eq(&sc1, &sc4, "single-col st_store 1T vs 4T");
        for (idx, (&got, &src)) in sc1
            .as_slice()
            .iter()
            .zip(single_payload.as_slice())
            .enumerate()
        {
            let expected = num_to_mata(num_from_mata(src).to_packed_double().to_stata_num());
            assert_eq!(
                got.to_stata_double().to_bits(),
                expected.to_stata_double().to_bits(),
                "single-col reference mismatch at row {idx}"
            );
        }

        // Duplicate targets above the 64-column dedup threshold (`1_000 x 70 = 70_000 >= 65_536`):
        // rightmost duplicate column must win identically across 1T and NT.
        let mut sdup = StataSession::new(std::env::temp_dir());
        sdup.dataset_mut().set_obs(1_000).unwrap();
        for c in 0..35usize {
            let data = ColumnData::from_finite_doubles(std::iter::repeat_n(0.0, 1_000));
            sdup.dataset_mut()
                .add_variable(StataVariable::new(format!("v{c}"), data))
                .unwrap();
        }
        // Repeat `v0..v34` twice -> 70 columns (`col 35 + c` must overwrite `col c`).
        let dup_names: Vec<String> = (0..70).map(|c| format!("v{}", c % 35)).collect();
        let dup_spec = VarSpec::Names(dup_names);
        let mut dup_cells = Vec::with_capacity(1_000 * 70);
        for r in 0..1_000usize {
            for c in 0..70usize {
                dup_cells.push(MataReal::new((r * 100 + c) as f64));
            }
        }
        let dup_mat = RealMatrix::from_vec(1_000, 70, dup_cells).unwrap();
        let mut sdup_par = sdup.clone();
        sdup.set_processors(1).unwrap();
        MataHost::st_store(&mut sdup, &ObsSpec::All, &dup_spec, None, &dup_mat).unwrap();
        sdup_par.set_processors(par_threads).unwrap();
        MataHost::st_store(&mut sdup_par, &ObsSpec::All, &dup_spec, None, &dup_mat).unwrap();
        let check_spec = VarSpec::Names((0..35).map(|c| format!("v{c}")).collect());
        sdup_par.set_processors(1).unwrap();
        let d1 = MataHost::st_data(&sdup, &ObsSpec::All, &check_spec, None).unwrap();
        let d4 = MataHost::st_data(&sdup_par, &ObsSpec::All, &check_spec, None).unwrap();
        assert_bits_eq(&d1, &d4, "dup >64 cols st_store 1T vs 4T");
        for r in 0..1_000usize {
            for c in 0..35usize {
                assert_eq!(
                    d1.as_slice()[r * 35 + c],
                    MataReal::new((r * 100 + 35 + c) as f64)
                );
            }
        }

        // Short-wide matrix (`100 x 700 = 70_000 >= 65_536`, `len < 512`): ensures strip sizing
        // never panics on `min > len` and stays bit-identical across 1T and NT.
        let mut sw = StataSession::new(std::env::temp_dir());
        sw.dataset_mut().set_obs(100).unwrap();
        let mut col_names = Vec::with_capacity(700);
        for c in 0..700usize {
            let name = format!("w{c}");
            let data = ColumnData::from_finite_doubles((0..100).map(|r| (r * 700 + c) as f64));
            sw.dataset_mut()
                .add_variable(StataVariable::new(name.clone(), data))
                .unwrap();
            col_names.push(name);
        }
        let wspec = VarSpec::Names(col_names);
        sw.set_processors(1).unwrap();
        let w1 = MataHost::st_data(&sw, &ObsSpec::All, &wspec, None).unwrap();
        sw.set_processors(par_threads).unwrap();
        let w4 = MataHost::st_data(&sw, &ObsSpec::All, &wspec, None).unwrap();
        assert_bits_eq(&w1, &w4, "short-wide 100x700 st_data 1T vs 4T");

        let mut sw_par = sw.clone();
        sw.set_processors(1).unwrap();
        MataHost::st_store(&mut sw, &ObsSpec::All, &wspec, None, &w1).unwrap();
        sw_par.set_processors(par_threads).unwrap();
        MataHost::st_store(&mut sw_par, &ObsSpec::All, &wspec, None, &w1).unwrap();
        sw_par.set_processors(1).unwrap();
        let ws1 = MataHost::st_data(&sw, &ObsSpec::All, &wspec, None).unwrap();
        let ws4 = MataHost::st_data(&sw_par, &ObsSpec::All, &wspec, None).unwrap();
        assert_bits_eq(&ws1, &ws4, "short-wide 100x700 st_store 1T vs 4T");
    }

    #[test]
    fn view_single_cell_bounds_coercion_and_duplicate_targets_preserve_contract() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 5\ngen byte b = _n\ngen double x = _n * 10\ngen str4 s = \"ab\"\ntsset b\n",
            )
            .unwrap();

        // Short-circuited view row representations.
        let v_all = MataHost::st_view(
            &session,
            &ObsSpec::All,
            &VarSpec::Names(vec!["b x L.x s".into()]),
            None,
        )
        .unwrap();
        assert_eq!(v_all.row_map(), &ViewRows::All(5));
        let v_rng = MataHost::st_view(
            &session,
            &ObsSpec::Ranges(vec![(2, 4)]),
            &VarSpec::Names(vec!["b x".into()]),
            None,
        )
        .unwrap();
        assert_eq!(v_rng.row_map(), &ViewRows::Range { first: 1, len: 3 });
        let v_empty_rng = MataHost::st_view(
            &session,
            &ObsSpec::Ranges(vec![(4, 3)]),
            &VarSpec::Names(vec!["b".into()]),
            None,
        )
        .unwrap();
        assert_eq!(v_empty_rng.row_map(), &ViewRows::Selected(vec![]));
        let v_sel0 = MataHost::st_view(
            &session,
            &ObsSpec::All,
            &VarSpec::Names(vec!["b x".into()]),
            Some(&SelectVar::ExcludeMissing),
        )
        .unwrap();
        assert_eq!(v_sel0.row_map(), &ViewRows::Selected(vec![0, 1, 2, 3, 4]));

        // Single-cell view_read on regular, TS, and string columns.
        assert_eq!(
            MataHost::view_read(&session, &v_all, Some(&[2]), Some(&[1]))
                .unwrap()
                .as_real_scalar(),
            Some(MataReal::new(30.0))
        );
        assert_eq!(
            MataHost::view_read(&session, &v_all, Some(&[2]), Some(&[2]))
                .unwrap()
                .as_real_scalar(),
            Some(MataReal::new(20.0))
        );
        assert_eq!(
            MataHost::view_read(&session, &v_all, Some(&[0]), Some(&[3]))
                .unwrap()
                .as_real_scalar(),
            Some(MataReal::MISSING)
        );
        // Single-cell out-of-bounds, type mismatch, and conformability errors.
        assert_eq!(
            MataHost::view_read(&session, &v_all, Some(&[5]), Some(&[0]))
                .unwrap_err()
                .stata_rc(),
            3301
        );
        assert_eq!(
            MataHost::view_read(&session, &v_all, Some(&[0]), Some(&[4]))
                .unwrap_err()
                .stata_rc(),
            3301
        );
        // Writing to a view containing any TS/FV column (`v_all` includes `L.x`) returns r(3206)
        // before type or shape checks (matching Stata 19.5).
        assert_eq!(
            MataHost::view_write(
                &mut session,
                &v_all,
                Some(&[0]),
                Some(&[0]),
                &MataValue::string("bad")
            )
            .unwrap_err()
            .stata_rc(),
            3206
        );
        assert_eq!(
            MataHost::view_write(
                &mut session,
                &v_all,
                Some(&[0]),
                Some(&[0]),
                &MataValue::RealMatrix(RealMatrix::col_vector(vec![MataReal::ONE, MataReal::ONE]))
            )
            .unwrap_err()
            .stata_rc(),
            3206
        );
        // Writable plain view (`v_rng`) reports r(3250) type mismatch and r(3200) conformability.
        assert_eq!(
            MataHost::view_write(
                &mut session,
                &v_rng,
                Some(&[0]),
                Some(&[0]),
                &MataValue::string("bad")
            )
            .unwrap_err()
            .stata_rc(),
            3250
        );
        assert_eq!(
            MataHost::view_write(
                &mut session,
                &v_rng,
                Some(&[0]),
                Some(&[0]),
                &MataValue::RealMatrix(RealMatrix::col_vector(vec![MataReal::ONE, MataReal::ONE]))
            )
            .unwrap_err()
            .stata_rc(),
            3200
        );

        // Single-cell view_write bumps dataset_revision, keeps structural_revision & c(changed).
        session.dataset_mut().mark_clean();
        let (rev0, srev0) = (session.dataset_revision(), session.structural_revision());
        MataHost::view_write(
            &mut session,
            &v_rng,
            Some(&[1]),
            Some(&[0]),
            &MataValue::real(100.9),
        )
        .unwrap();
        assert!(session.dataset_revision() > rev0);
        assert_eq!(session.structural_revision(), srev0);
        assert!(!session.dataset().is_dirty());
        assert_eq!(
            MataHost::view_read(&session, &v_rng, Some(&[1]), Some(&[0]))
                .unwrap()
                .as_real_scalar(),
            Some(MataReal::new(100.0))
        );

        // Synthetic out-of-bounds view handles preserve r(3212)/r(3213)/r(3214).
        let srev = session.structural_revision();
        let bad_both = ViewHandle::new(
            srev,
            ViewKind::Numeric,
            vec![99],
            vec!["z".into()],
            ViewRows::All(99),
        )
        .unwrap();
        let bad_var = ViewHandle::new(
            srev,
            ViewKind::Numeric,
            vec![99],
            vec!["z".into()],
            ViewRows::All(2),
        )
        .unwrap();
        let bad_obs = ViewHandle::new(
            srev,
            ViewKind::Numeric,
            vec![0],
            vec!["b".into()],
            ViewRows::All(99),
        )
        .unwrap();
        assert_eq!(
            MataHost::view_read(&session, &bad_both, Some(&[0]), Some(&[0]))
                .unwrap_err()
                .stata_rc(),
            3212
        );
        assert_eq!(
            MataHost::view_read(&session, &bad_var, Some(&[0]), Some(&[0]))
                .unwrap_err()
                .stata_rc(),
            3213
        );
        assert_eq!(
            MataHost::view_read(&session, &bad_obs, Some(&[0]), Some(&[0]))
                .unwrap_err()
                .stata_rc(),
            3214
        );

        // Duplicate target column (rightmost wins) & duplicate obs row (last wins).
        let dup_mat = RealMatrix::from_rows(vec![
            vec![MataReal::new(1.0), MataReal::new(11.0)],
            vec![MataReal::new(2.0), MataReal::new(22.0)],
            vec![MataReal::new(3.0), MataReal::new(33.0)],
            vec![MataReal::new(4.0), MataReal::new(44.0)],
            vec![MataReal::new(5.0), MataReal::new(55.0)],
        ])
        .unwrap();
        MataHost::st_store(
            &mut session,
            &ObsSpec::All,
            &VarSpec::Names(vec!["x".into(), "x".into()]),
            None,
            &dup_mat,
        )
        .unwrap();
        let got_x = MataHost::st_data(
            &session,
            &ObsSpec::All,
            &VarSpec::Names(vec!["x".into()]),
            None,
        )
        .unwrap();
        assert_eq!(
            got_x.as_slice(),
            &[
                MataReal::new(11.0),
                MataReal::new(22.0),
                MataReal::new(33.0),
                MataReal::new(44.0),
                MataReal::new(55.0),
            ]
        );
        MataHost::st_store(
            &mut session,
            &ObsSpec::List(vec![2, 2]),
            &VarSpec::Names(vec!["x".into()]),
            None,
            &RealMatrix::col_vector(vec![MataReal::new(100.0), MataReal::new(200.0)]),
        )
        .unwrap();
        assert_eq!(
            MataHost::st_data(
                &session,
                &ObsSpec::List(vec![2]),
                &VarSpec::Names(vec!["x".into()]),
                None,
            )
            .unwrap()
            .as_slice(),
            &[MataReal::new(200.0)]
        );
    }

    #[test]
    fn selectvar_exclude_missing_reuses_ts_column_and_filters_accurately() {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script("clear\nset obs 5\ngen t = _n\ngen double x = _n * 10\ntsset t\n")
            .unwrap();
        // L.x is missing at row 1, finite at rows 2..=5.
        let m = MataHost::st_data(
            &session,
            &ObsSpec::All,
            &VarSpec::Names(vec!["x L.x".into()]),
            Some(&SelectVar::ExcludeMissing),
        )
        .unwrap();
        assert_eq!(m.shape(), (4, 2));
        assert_eq!(
            m.as_slice(),
            &[
                MataReal::new(20.0),
                MataReal::new(10.0),
                MataReal::new(30.0),
                MataReal::new(20.0),
                MataReal::new(40.0),
                MataReal::new(30.0),
                MataReal::new(50.0),
                MataReal::new(40.0),
            ]
        );
    }

    #[test]
    fn value_label_host_preserves_raw_non_utf8_bytes_and_extended_missings() {
        let mut session = StataSession::new(std::env::temp_dir());
        let raw = MataString::from_bytes(b"\x80\xffraw".to_vec());
        let ok_str = MataString::from("valid");
        let vals = [MataReal::new(1.0), MataReal::missing(MissingTag::A)];
        let text = [raw.clone(), ok_str.clone()];
        MataHost::st_vlmodify(&mut session, "rawlbl", &vals, &text).unwrap();
        assert!(MataHost::st_vlexists(&session, "rawlbl").unwrap());
        let (loaded_vals, loaded_text) = MataHost::st_vlload(&session, "rawlbl").unwrap();
        assert_eq!(loaded_vals, vals);
        assert_eq!(loaded_text, text);

        let mapped = MataHost::st_vlmap(
            &session,
            "rawlbl",
            &RealMatrix::row_vector(vec![
                MataReal::new(1.0),
                MataReal::missing(MissingTag::A),
                MataReal::missing(MissingTag::Dot),
            ]),
        )
        .unwrap();
        assert_eq!(
            mapped.as_slice(),
            &[raw.clone(), ok_str.clone(), MataString::default()]
        );

        let searched = MataHost::st_vlsearch(
            &session,
            "rawlbl",
            &StringMatrix::row_vector(vec![raw, ok_str, MataString::from("missing")]),
        )
        .unwrap();
        assert_eq!(
            searched.as_slice(),
            &[
                MataReal::new(1.0),
                MataReal::missing(MissingTag::A),
                MataReal::missing(MissingTag::Dot),
            ]
        );

        MataHost::st_vldrop(&mut session, "rawlbl").unwrap();
        assert!(!MataHost::st_vlexists(&session, "rawlbl").unwrap());
    }

    #[test]
    fn mkdir_rmdir_chdir_enforce_workspace_confinement() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let mut session = StataSession::new(root.path());
        session.set_workspace_policy(
            crate::session::WorkspaceRootPolicy::confined(root.path()).unwrap(),
        );
        let escape = outside.path().join("escaped_dir");
        let escape_str = escape.to_string_lossy().replace('\\', "/");

        // All directory-mutating/navigation Mata calls targeting paths outside the confined root
        // must fail with a confinement error rather than masking the error as rc=693/170.
        for code in [
            format!(r#"mata: mkdir("{escape_str}")"#),
            format!(r#"mata: _ = _mkdir("{escape_str}")"#),
            format!(r#"mata: rmdir("{escape_str}")"#),
            format!(r#"mata: _ = _rmdir("{escape_str}")"#),
            format!(r#"mata: chdir("{escape_str}")"#),
            format!(r#"mata: _ = _chdir("{escape_str}")"#),
        ] {
            let err = session
                .run_script(&code)
                .expect_err(&format!("expected confinement failure for {code}"));
            assert!(
                !matches!(err.rc(), 0 | 170 | 693),
                "unexpected masked return code {} for {code}: {err}",
                err.rc()
            );
        }
        assert!(
            !escape.exists(),
            "confined mkdir must not create outside dir"
        );

        // Individual file grants (`PathAccess::Read`/`Write`) must NOT grant `PathAccess::Dir`
        // access to `mkdir`/`rmdir`/`chdir` (including underscore variants).
        let granted_file = outside.path().join("granted.dta");
        std::fs::write(&granted_file, b"ok").unwrap();
        session.grant_workspace_file(&granted_file).unwrap();
        let granted_str = granted_file.to_string_lossy().replace('\\', "/");
        for code in [
            format!(r#"mata: _ = _mkdir("{granted_str}")"#),
            format!(r#"mata: _ = _rmdir("{granted_str}")"#),
            format!(r#"mata: _ = _chdir("{granted_str}")"#),
        ] {
            let err = session
                .run_script(&code)
                .expect_err(&format!("file grant must not authorize dir op {code}"));
            assert!(
                !matches!(err.rc(), 0 | 170 | 693),
                "unexpected masked return code {} for {code}: {err}",
                err.rc()
            );
        }

        // Directory symlink inside the confined root pointing outside must be rejected with a
        // confinement error, never followed or masked as 693/170.
        #[cfg(unix)]
        {
            let link = root.path().join("outside_link");
            std::os::unix::fs::symlink(outside.path(), &link).unwrap();
            for code in [
                r#"mata: _ = _chdir("outside_link")"#,
                r#"mata: _ = _mkdir("outside_link/sub")"#,
                r#"mata: _ = _rmdir("outside_link")"#,
            ] {
                let err = session
                    .run_script(code)
                    .expect_err(&format!("symlink escape must fail confinement for {code}"));
                assert!(
                    !matches!(err.rc(), 0 | 170 | 693),
                    "unexpected masked return code {} for {code}: {err}",
                    err.rc()
                );
            }
            assert!(!outside.path().join("sub").exists());
        }

        // `_rmdir(".")` and `_rmdir("")` in an empty directory must return 693 and preserve cwd.
        session
            .run_script(
                r#"
mata:
mkdir("empty_sub")
chdir("empty_sub")
st_numscalar("rm_dot", _rmdir("."))
st_numscalar("rm_emp", _rmdir(""))
chdir("..")
st_numscalar("still_there", direxists("empty_sub"))
rmdir("empty_sub")
end
"#,
            )
            .unwrap();
        assert_eq!(session.scalar("rm_dot"), Some(&StataScalar::Float(693.0)));
        assert_eq!(session.scalar("rm_emp"), Some(&StataScalar::Float(693.0)));
        assert_eq!(
            session.scalar("still_there"),
            Some(&StataScalar::Float(1.0))
        );
    }
}
