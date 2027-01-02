use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::ops::Deref;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::session::{SessionError, StataMissing};

/// Exact Stata integer and floating-point storage bounds (matching `c(min*)` / `c(max*)`).
pub const MIN_STATA_BYTE: i8 = -127;
pub const MAX_STATA_BYTE: i8 = 100;
pub const MIN_STATA_INT: i16 = -32_767;
pub const MAX_STATA_INT: i16 = 32_740;
pub const MIN_STATA_LONG: i32 = -2_147_483_647;
pub const MAX_STATA_LONG: i32 = 2_147_483_620;
/// Largest valid finite Stata `float` (`0x7EFF_FFFF`, ~`1.7014117e38`).
pub const MAX_STATA_FLOAT: f32 = f32::from_bits(0x7EFF_FFFF);
pub const MIN_STATA_FLOAT: f32 = -MAX_STATA_FLOAT;
/// Largest valid finite Stata `double` (`0x7FDF_FFFF_FFFF_FFFF`, ~`8.9884656743115785e307`).
pub const MAX_STATA_DOUBLE: f64 = f64::from_bits(0x7FDF_FFFF_FFFF_FFFF);
pub const MIN_STATA_DOUBLE: f64 = -MAX_STATA_DOUBLE;
/// Maximum fixed string (`str#`) byte width in Stata (`str2045`).
pub const MAX_FIXED_STR_WIDTH: u16 = 2045;

/// Native Stata missing sentinel base for `byte` (`.` = `101`, `.a` = `102`, ..., `.z` = `127`).
pub const BYTE_MISSING_BASE: i8 = 101;
/// Native Stata missing sentinel base for `int` (`.` = `32741`, `.a` = `32742`, ..., `.z` = `32767`).
pub const INT_MISSING_BASE: i16 = 32_741;
/// Native Stata missing sentinel base for `long` (`.` = `2147483621`, ..., `.z` = `2147483647`).
pub const LONG_MISSING_BASE: i32 = 2_147_483_621;
/// Native Stata IEEE-754 `float` missing sentinel base (`.` = `0x7F00_0000`, step `0x0800`).
pub const FLOAT_MISSING_BASE_BITS: u32 = 0x7F00_0000;
pub const FLOAT_MISSING_STEP_BITS: u32 = 0x0000_0800;
pub const FLOAT_MISSING_MAX_BITS: u32 = FLOAT_MISSING_BASE_BITS + 26 * FLOAT_MISSING_STEP_BITS;
/// Native Stata IEEE-754 `double` missing sentinel base (`.` = `0x7FE0_0000_0000_0000`, step `1 << 40`).
pub const DOUBLE_MISSING_BASE_BITS: u64 = 0x7FE0_0000_0000_0000;
pub const DOUBLE_MISSING_STEP_BITS: u64 = 0x0000_0100_0000_0000;
pub const DOUBLE_MISSING_MAX_BITS: u64 = DOUBLE_MISSING_BASE_BITS + 26 * DOUBLE_MISSING_STEP_BITS;

/// Maximum `str#` width stored in a fixed-stride flat byte buffer (`width * n_obs` bytes + `n_obs`
/// `u8` lengths). Wider `str#` columns (`33..=2045`) use a compact span arena so sparse wide
/// strings (e.g. `str2045`) never waste gigabytes of padding while keeping O(1) heap allocations.
pub const FIXED_STR_INLINE_MAX_WIDTH: u16 = 32;

pub(crate) const ARENA_OFFSET_MASK: u64 = (1u64 << 48) - 1;
const HINT_UNKNOWN: u8 = 0;
const HINT_NO_MISSING: u8 = 1;
const HINT_HAS_MISSING: u8 = 2;

/// Stata variable storage types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "width", rename_all = "snake_case")]
pub enum StataStorageType {
    Byte,
    Int,
    Long,
    Float,
    Double,
    Str(u16),
    StrL,
}

impl StataStorageType {
    #[must_use]
    pub const fn is_numeric(self) -> bool {
        matches!(
            self,
            Self::Byte | Self::Int | Self::Long | Self::Float | Self::Double
        )
    }

    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::Byte | Self::Int | Self::Long)
    }

    #[must_use]
    pub const fn is_string(self) -> bool {
        matches!(self, Self::Str(_) | Self::StrL)
    }

    /// Stata's default display format for this storage type.
    #[must_use]
    pub fn default_format(self) -> String {
        match self {
            Self::Byte | Self::Int => "%8.0g".to_string(),
            Self::Long => "%12.0g".to_string(),
            Self::Float => "%9.0g".to_string(),
            Self::Double => "%10.0g".to_string(),
            Self::Str(w) => {
                if w <= 9 {
                    "%9s".to_string()
                } else {
                    format!("%{w}s")
                }
            }
            Self::StrL => "%9s".to_string(),
        }
    }

    /// Parse a Stata storage-type keyword (`byte`, `int`, `long`, `float`, `double`, `str#`, `strL`).
    #[must_use]
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "byte" => Some(Self::Byte),
            "int" => Some(Self::Int),
            "long" => Some(Self::Long),
            "float" => Some(Self::Float),
            "double" => Some(Self::Double),
            "strL" => Some(Self::StrL),
            other => {
                let digits = other.strip_prefix("str")?;
                let width = digits.parse::<u16>().ok()?;
                if (1..=MAX_FIXED_STR_WIDTH).contains(&width) {
                    Some(Self::Str(width))
                } else {
                    None
                }
            }
        }
    }
}

impl fmt::Display for StataStorageType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Byte => f.write_str("byte"),
            Self::Int => f.write_str("int"),
            Self::Long => f.write_str("long"),
            Self::Float => f.write_str("float"),
            Self::Double => f.write_str("double"),
            Self::Str(w) => write!(f, "str{w}"),
            Self::StrL => f.write_str("strL"),
        }
    }
}

/// Typed numeric value enum supporting a finite value `T` or any of Stata's 27 missing tags.
///
/// Used at scalar coercion/API boundaries; columnar storage uses the packed native-sentinel
/// primitives [`PackedByte`], [`PackedInt`], [`PackedLong`], [`PackedFloat`], [`PackedDouble`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum TypedNum<T> {
    Finite(T),
    Missing(StataMissing),
}

impl<T> TypedNum<T> {
    #[must_use]
    pub const fn is_missing(&self) -> bool {
        matches!(self, Self::Missing(_))
    }

    #[must_use]
    pub const fn missing_tag(&self) -> Option<StataMissing> {
        match self {
            Self::Finite(_) => None,
            Self::Missing(tag) => Some(*tag),
        }
    }
}

// ===========================================================================
// Packed native-sentinel numeric cells (1 / 2 / 4 / 4 / 8 bytes per cell)
// ===========================================================================

/// Packed 1-byte Stata `byte` cell (`-127..=100` finite, `101..=127` for `.`..`.z`).
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct PackedByte(i8);

impl PackedByte {
    pub const MISSING_DOT: Self = Self(BYTE_MISSING_BASE);

    #[inline]
    #[must_use]
    pub const fn missing(tag: StataMissing) -> Self {
        Self(BYTE_MISSING_BASE + tag.index() as i8)
    }

    #[inline]
    #[must_use]
    pub const fn try_finite(v: i8) -> Option<Self> {
        if v >= MIN_STATA_BYTE && v <= MAX_STATA_BYTE {
            Some(Self(v))
        } else {
            None
        }
    }

    /// Construct a finite `PackedByte`. Panics in debug builds if `v` is outside `-127..=100`;
    /// use [`Self::try_finite`] or [`StataNum::to_packed_byte`] for untrusted/coerced inputs.
    #[inline]
    #[must_use]
    pub const fn finite(v: i8) -> Self {
        debug_assert!(v >= MIN_STATA_BYTE && v <= MAX_STATA_BYTE);
        Self(v)
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(raw: i8) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> i8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_missing(self) -> bool {
        self.0 > MAX_STATA_BYTE
    }

    #[inline]
    #[must_use]
    pub const fn missing_tag(self) -> Option<StataMissing> {
        if self.0 > MAX_STATA_BYTE {
            Some(StataMissing::ALL[(self.0 - BYTE_MISSING_BASE) as usize])
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite_value(self) -> Option<i8> {
        if self.0 > MAX_STATA_BYTE {
            None
        } else {
            Some(self.0)
        }
    }

    #[inline]
    #[must_use]
    pub fn finite_f64(self) -> Option<f64> {
        self.finite_value().map(f64::from)
    }

    #[inline]
    #[must_use]
    pub fn to_stata_num(self) -> StataNum {
        match self.missing_tag() {
            Some(tag) => StataNum::Missing(tag),
            None => StataNum::Finite(f64::from(self.0)),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_typed_num(self) -> TypedNum<i8> {
        match self.missing_tag() {
            Some(tag) => TypedNum::Missing(tag),
            None => TypedNum::Finite(self.0),
        }
    }

    #[inline]
    pub fn validate(self, row: usize) -> Result<(), SessionError> {
        if self.0 < MIN_STATA_BYTE {
            return Err(SessionError::runtime(
                198,
                format!(
                    "byte value {} at row {row} outside Stata range {MIN_STATA_BYTE}..={MAX_STATA_BYTE}",
                    self.0
                ),
            ));
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn sort_key(self) -> u64 {
        ((self.0 as u8) ^ 0x80) as u64
    }

    #[inline]
    #[must_use]
    pub fn cmp_stata(self, other: Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl<'de> Deserialize<'de> for PackedByte {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = i8::deserialize(deserializer)?;
        let cell = Self(raw);
        cell.validate(0)
            .map_err(|err| serde::de::Error::custom(err.to_string()))?;
        Ok(cell)
    }
}

impl fmt::Debug for PackedByte {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.missing_tag() {
            Some(tag) => write!(f, "PackedByte({})", tag.as_str()),
            None => write!(f, "PackedByte({})", self.0),
        }
    }
}

impl From<PackedByte> for StataNum {
    #[inline]
    fn from(cell: PackedByte) -> Self {
        cell.to_stata_num()
    }
}

/// Packed 2-byte Stata `int` cell (`-32767..=32740` finite, `32741..=32767` for `.`..`.z`).
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct PackedInt(i16);

impl PackedInt {
    pub const MISSING_DOT: Self = Self(INT_MISSING_BASE);

    #[inline]
    #[must_use]
    pub const fn missing(tag: StataMissing) -> Self {
        Self(INT_MISSING_BASE + tag.index() as i16)
    }

    #[inline]
    #[must_use]
    pub const fn try_finite(v: i16) -> Option<Self> {
        if v >= MIN_STATA_INT && v <= MAX_STATA_INT {
            Some(Self(v))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite(v: i16) -> Self {
        debug_assert!(v >= MIN_STATA_INT && v <= MAX_STATA_INT);
        Self(v)
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(raw: i16) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> i16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_missing(self) -> bool {
        self.0 > MAX_STATA_INT
    }

    #[inline]
    #[must_use]
    pub const fn missing_tag(self) -> Option<StataMissing> {
        if self.0 > MAX_STATA_INT {
            Some(StataMissing::ALL[(self.0 - INT_MISSING_BASE) as usize])
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite_value(self) -> Option<i16> {
        if self.0 > MAX_STATA_INT {
            None
        } else {
            Some(self.0)
        }
    }

    #[inline]
    #[must_use]
    pub fn finite_f64(self) -> Option<f64> {
        self.finite_value().map(f64::from)
    }

    #[inline]
    #[must_use]
    pub fn to_stata_num(self) -> StataNum {
        match self.missing_tag() {
            Some(tag) => StataNum::Missing(tag),
            None => StataNum::Finite(f64::from(self.0)),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_typed_num(self) -> TypedNum<i16> {
        match self.missing_tag() {
            Some(tag) => TypedNum::Missing(tag),
            None => TypedNum::Finite(self.0),
        }
    }

    #[inline]
    pub fn validate(self, row: usize) -> Result<(), SessionError> {
        if self.0 < MIN_STATA_INT {
            return Err(SessionError::runtime(
                198,
                format!(
                    "int value {} at row {row} outside Stata range {MIN_STATA_INT}..={MAX_STATA_INT}",
                    self.0
                ),
            ));
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn sort_key(self) -> u64 {
        ((self.0 as u16) ^ 0x8000) as u64
    }

    #[inline]
    #[must_use]
    pub fn cmp_stata(self, other: Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl<'de> Deserialize<'de> for PackedInt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = i16::deserialize(deserializer)?;
        let cell = Self(raw);
        cell.validate(0)
            .map_err(|err| serde::de::Error::custom(err.to_string()))?;
        Ok(cell)
    }
}

impl fmt::Debug for PackedInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.missing_tag() {
            Some(tag) => write!(f, "PackedInt({})", tag.as_str()),
            None => write!(f, "PackedInt({})", self.0),
        }
    }
}

impl From<PackedInt> for StataNum {
    #[inline]
    fn from(cell: PackedInt) -> Self {
        cell.to_stata_num()
    }
}

/// Packed 4-byte Stata `long` cell (`-2147483647..=2147483620` finite, `2147483621..=2147483647`
/// for `.`..`.z`).
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct PackedLong(i32);

impl PackedLong {
    pub const MISSING_DOT: Self = Self(LONG_MISSING_BASE);

    #[inline]
    #[must_use]
    pub const fn missing(tag: StataMissing) -> Self {
        Self(LONG_MISSING_BASE + tag.index() as i32)
    }

    #[inline]
    #[must_use]
    pub const fn try_finite(v: i32) -> Option<Self> {
        if v >= MIN_STATA_LONG && v <= MAX_STATA_LONG {
            Some(Self(v))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite(v: i32) -> Self {
        debug_assert!(v >= MIN_STATA_LONG && v <= MAX_STATA_LONG);
        Self(v)
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> i32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_missing(self) -> bool {
        self.0 > MAX_STATA_LONG
    }

    #[inline]
    #[must_use]
    pub const fn missing_tag(self) -> Option<StataMissing> {
        if self.0 > MAX_STATA_LONG {
            Some(StataMissing::ALL[(self.0 - LONG_MISSING_BASE) as usize])
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite_value(self) -> Option<i32> {
        if self.0 > MAX_STATA_LONG {
            None
        } else {
            Some(self.0)
        }
    }

    #[inline]
    #[must_use]
    pub fn finite_f64(self) -> Option<f64> {
        self.finite_value().map(f64::from)
    }

    #[inline]
    #[must_use]
    pub fn to_stata_num(self) -> StataNum {
        match self.missing_tag() {
            Some(tag) => StataNum::Missing(tag),
            None => StataNum::Finite(f64::from(self.0)),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_typed_num(self) -> TypedNum<i32> {
        match self.missing_tag() {
            Some(tag) => TypedNum::Missing(tag),
            None => TypedNum::Finite(self.0),
        }
    }

    #[inline]
    pub fn validate(self, row: usize) -> Result<(), SessionError> {
        if self.0 < MIN_STATA_LONG {
            return Err(SessionError::runtime(
                198,
                format!(
                    "long value {} at row {row} outside Stata range {MIN_STATA_LONG}..={MAX_STATA_LONG}",
                    self.0
                ),
            ));
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub const fn sort_key(self) -> u64 {
        ((self.0 as u32) ^ 0x8000_0000) as u64
    }

    #[inline]
    #[must_use]
    pub fn cmp_stata(self, other: Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl<'de> Deserialize<'de> for PackedLong {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = i32::deserialize(deserializer)?;
        let cell = Self(raw);
        cell.validate(0)
            .map_err(|err| serde::de::Error::custom(err.to_string()))?;
        Ok(cell)
    }
}

impl fmt::Debug for PackedLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.missing_tag() {
            Some(tag) => write!(f, "PackedLong({})", tag.as_str()),
            None => write!(f, "PackedLong({})", self.0),
        }
    }
}

impl From<PackedLong> for StataNum {
    #[inline]
    fn from(cell: PackedLong) -> Self {
        cell.to_stata_num()
    }
}

/// Packed 4-byte Stata `float` cell using native IEEE-754 missing sentinels (`0x7F00_0000 +
/// tag * 0x0800`). All 27 missing sentinels are normal positive `f32` values strictly greater than
/// `MAX_STATA_FLOAT` (`0x7EFF_FFFF`), so native float ordering equals Stata's total order.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq)]
pub struct PackedFloat(f32);

impl PackedFloat {
    pub const MISSING_DOT: Self = Self(f32::from_bits(FLOAT_MISSING_BASE_BITS));

    #[inline]
    #[must_use]
    pub const fn missing(tag: StataMissing) -> Self {
        Self(f32::from_bits(
            FLOAT_MISSING_BASE_BITS + (tag.index() as u32) * FLOAT_MISSING_STEP_BITS,
        ))
    }

    #[inline]
    #[must_use]
    pub const fn try_finite(v: f32) -> Option<Self> {
        if v.is_finite() && v >= MIN_STATA_FLOAT && v <= MAX_STATA_FLOAT {
            Some(Self(if v == 0.0 { 0.0 } else { v }))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite(v: f32) -> Self {
        debug_assert!(v.is_finite() && v >= MIN_STATA_FLOAT && v <= MAX_STATA_FLOAT);
        Self(if v == 0.0 { 0.0 } else { v })
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(raw: f32) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> f32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u32 {
        self.0.to_bits()
    }

    #[inline]
    #[must_use]
    pub const fn is_missing(self) -> bool {
        (self.0.to_bits() & 0x7FFF_FFFF) > MAX_STATA_FLOAT.to_bits()
    }

    #[inline]
    #[must_use]
    pub const fn missing_tag(self) -> Option<StataMissing> {
        let bits = self.0.to_bits();
        if bits >= FLOAT_MISSING_BASE_BITS
            && bits <= FLOAT_MISSING_MAX_BITS
            && ((bits - FLOAT_MISSING_BASE_BITS) & (FLOAT_MISSING_STEP_BITS - 1)) == 0
        {
            let idx = ((bits - FLOAT_MISSING_BASE_BITS) >> 11) as usize;
            Some(StataMissing::ALL[idx])
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite_value(self) -> Option<f32> {
        if self.is_missing() {
            None
        } else {
            Some(self.0)
        }
    }

    #[inline]
    #[must_use]
    pub fn finite_f64(self) -> Option<f64> {
        self.finite_value().map(f64::from)
    }

    #[inline]
    #[must_use]
    pub fn to_stata_num(self) -> StataNum {
        match self.missing_tag() {
            Some(tag) => StataNum::Missing(tag),
            None => StataNum::Finite(f64::from(if self.0 == 0.0 { 0.0 } else { self.0 })),
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_typed_num(self) -> TypedNum<f32> {
        match self.missing_tag() {
            Some(tag) => TypedNum::Missing(tag),
            None => TypedNum::Finite(self.0),
        }
    }

    #[inline]
    pub fn validate(self, row: usize) -> Result<(), SessionError> {
        if self.0.is_finite() && (MIN_STATA_FLOAT..=MAX_STATA_FLOAT).contains(&self.0) {
            return Ok(());
        }
        let bits = self.0.to_bits();
        if (FLOAT_MISSING_BASE_BITS..=FLOAT_MISSING_MAX_BITS).contains(&bits)
            && ((bits - FLOAT_MISSING_BASE_BITS) & (FLOAT_MISSING_STEP_BITS - 1)) == 0
        {
            return Ok(());
        }
        Err(SessionError::runtime(
            198,
            format!(
                "float value {} at row {row} outside Stata float range",
                self.0
            ),
        ))
    }

    #[inline]
    #[must_use]
    pub fn sort_key(self) -> u64 {
        stata_f32_sort_key(self.0)
    }

    #[inline]
    #[must_use]
    pub fn cmp_stata(self, other: Self) -> Ordering {
        let a = if self.0 == 0.0 { 0.0 } else { self.0 };
        let b = if other.0 == 0.0 { 0.0 } else { other.0 };
        a.total_cmp(&b)
    }
}

impl Serialize for PackedFloat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Serialize exact IEEE-754 bits so `MAX_STATA_FLOAT`, subnormals, and all 27 missing
        // sentinels round-trip bit-for-bit across every JSON/serde backend without `float_roundtrip`.
        self.to_bits().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PackedFloat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut bits = u32::deserialize(deserializer)?;
        if bits == (-0.0_f32).to_bits() {
            bits = 0;
        }
        let cell = Self(f32::from_bits(bits));
        cell.validate(0)
            .map_err(|err| serde::de::Error::custom(err.to_string()))?;
        Ok(cell)
    }
}

impl fmt::Debug for PackedFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.missing_tag() {
            Some(tag) => write!(f, "PackedFloat({})", tag.as_str()),
            None => write!(f, "PackedFloat({})", self.0),
        }
    }
}

impl From<PackedFloat> for StataNum {
    #[inline]
    fn from(cell: PackedFloat) -> Self {
        cell.to_stata_num()
    }
}

/// Packed 8-byte Stata `double` cell using native IEEE-754 missing sentinels (`0x7FE0_0000_0000_0000
/// + (tag << 40)`). All 27 missing sentinels are normal positive `f64` values strictly greater than
/// `MAX_STATA_DOUBLE` (`0x7FDF_FFFF_FFFF_FFFF`), enabling both branchless total ordering and
/// zero-copy `&[f64]` borrowing when missing-free.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq)]
pub struct PackedDouble(f64);

impl PackedDouble {
    pub const MISSING_DOT: Self = Self(f64::from_bits(DOUBLE_MISSING_BASE_BITS));

    #[inline]
    #[must_use]
    pub const fn missing(tag: StataMissing) -> Self {
        Self(f64::from_bits(
            DOUBLE_MISSING_BASE_BITS + ((tag.index() as u64) << 40),
        ))
    }

    #[inline]
    #[must_use]
    pub const fn try_finite(v: f64) -> Option<Self> {
        if v.is_finite() && v >= MIN_STATA_DOUBLE && v <= MAX_STATA_DOUBLE {
            Some(Self(if v == 0.0 { 0.0 } else { v }))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite(v: f64) -> Self {
        debug_assert!(v.is_finite() && v >= MIN_STATA_DOUBLE && v <= MAX_STATA_DOUBLE);
        Self(if v == 0.0 { 0.0 } else { v })
    }

    /// Construct from an arbitrary `f64`, mapping non-finite or out-of-range values to `.`
    /// and canonicalizing `-0.0` to `+0.0`.
    #[inline]
    #[must_use]
    pub const fn from_f64_lossy(v: f64) -> Self {
        if v.is_finite() && v >= MIN_STATA_DOUBLE && v <= MAX_STATA_DOUBLE {
            Self(if v == 0.0 { 0.0 } else { v })
        } else {
            Self::MISSING_DOT
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(raw: f64) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> f64 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        self.0.to_bits()
    }

    #[inline]
    #[must_use]
    pub const fn is_missing(self) -> bool {
        (self.0.to_bits() & 0x7FFF_FFFF_FFFF_FFFF) > MAX_STATA_DOUBLE.to_bits()
    }

    #[inline]
    #[must_use]
    pub const fn missing_tag(self) -> Option<StataMissing> {
        let bits = self.0.to_bits();
        if bits >= DOUBLE_MISSING_BASE_BITS
            && bits <= DOUBLE_MISSING_MAX_BITS
            && ((bits - DOUBLE_MISSING_BASE_BITS) & (DOUBLE_MISSING_STEP_BITS - 1)) == 0
        {
            let idx = ((bits - DOUBLE_MISSING_BASE_BITS) >> 40) as usize;
            Some(StataMissing::ALL[idx])
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite_value(self) -> Option<f64> {
        if self.is_missing() {
            None
        } else {
            Some(self.0)
        }
    }

    #[inline]
    #[must_use]
    pub const fn finite_f64(self) -> Option<f64> {
        self.finite_value()
    }

    #[inline]
    #[must_use]
    pub fn to_stata_num(self) -> StataNum {
        match self.missing_tag() {
            Some(tag) => StataNum::Missing(tag),
            None => StataNum::Finite(if self.0 == 0.0 { 0.0 } else { self.0 }),
        }
    }

    /// [`StataNum::to_packed_float`] of this value. No branch depends on the value, so that a
    /// loop over many of them can use vector instructions.
    #[inline(always)]
    #[must_use]
    pub fn to_packed_float(self) -> PackedFloat {
        // `.a` is 1.0002... times 2^1023 as a `double`, and as many times 2^127 as a `float`.
        const TO_FLOAT: f64 = f64::from_bits((1023 - 896) << 52);
        let number = self.0 as f32;
        let scaled = self.0 * TO_FLOAT;
        let code = scaled as f32;
        let is_code = (self.0 > MAX_STATA_DOUBLE)
            & (f64::from(code) == scaled)
            & (code.to_bits() & (FLOAT_MISSING_STEP_BITS - 1) == 0)
            & (code <= f32::from_bits(FLOAT_MISSING_MAX_BITS));
        let otherwise = if is_code {
            code
        } else {
            PackedFloat::MISSING_DOT.raw()
        };
        PackedFloat::from_raw(if number.abs() <= MAX_STATA_FLOAT {
            number + 0.0
        } else {
            otherwise
        })
    }

    /// Whether this is a missing value, and if so, how many of them lie before it: 0 for `.`.
    #[inline(always)]
    fn letter(self) -> (bool, u64) {
        let above = self.0.to_bits().wrapping_sub(DOUBLE_MISSING_BASE_BITS);
        let is_missing = (above & (DOUBLE_MISSING_STEP_BITS - 1) == 0)
            & (above <= DOUBLE_MISSING_MAX_BITS - DOUBLE_MISSING_BASE_BITS);
        (
            is_missing,
            above >> DOUBLE_MISSING_STEP_BITS.trailing_zeros(),
        )
    }

    /// Whether this is a missing value or a whole number between `least` and `most`.
    #[inline(always)]
    pub(crate) fn is_whole_within(self, least: f64, most: f64) -> bool {
        let x = self.0;
        ((x.trunc() == x) & (x >= least) & (x <= most)) | self.letter().0
    }

    /// The cell of a type for whole numbers from `least` to `most`, where `.` is `dot`. As with
    /// [`Self::to_packed_float`], no branch depends on the value.
    #[inline(always)]
    fn to_whole_cell(self, (least, most): (f64, f64), dot: i64) -> i64 {
        // The lowest bits of this sum are those of the whole number.
        const LOWEST_BITS: f64 = 6_755_399_441_055_744.0;
        let is_number = (self.0 > least - 1.0) & (self.0 < most + 1.0);
        let number = (self.0.trunc() + LOWEST_BITS).to_bits() as i64;
        let (is_missing, letter) = self.letter();
        let missing = dot + if is_missing { letter as i64 } else { 0 };
        if is_number { number } else { missing }
    }

    /// [`StataNum::to_packed_long`] of this value.
    #[inline(always)]
    #[must_use]
    pub fn to_packed_long(self) -> PackedLong {
        let limits = (f64::from(MIN_STATA_LONG), f64::from(MAX_STATA_LONG));
        let cell = self.to_whole_cell(limits, i64::from(LONG_MISSING_BASE));
        PackedLong::from_raw(cell as i32)
    }

    /// [`StataNum::to_packed_int`] of this value.
    #[inline(always)]
    #[must_use]
    pub fn to_packed_int(self) -> PackedInt {
        let limits = (f64::from(MIN_STATA_INT), f64::from(MAX_STATA_INT));
        let cell = self.to_whole_cell(limits, i64::from(INT_MISSING_BASE));
        PackedInt::from_raw(cell as i16)
    }

    /// [`StataNum::to_packed_byte`] of this value.
    #[inline(always)]
    #[must_use]
    pub fn to_packed_byte(self) -> PackedByte {
        let limits = (f64::from(MIN_STATA_BYTE), f64::from(MAX_STATA_BYTE));
        let cell = self.to_whole_cell(limits, i64::from(BYTE_MISSING_BASE));
        PackedByte::from_raw(cell as i8)
    }

    #[inline]
    #[must_use]
    pub const fn to_typed_num(self) -> TypedNum<f64> {
        match self.missing_tag() {
            Some(tag) => TypedNum::Missing(tag),
            None => TypedNum::Finite(self.0),
        }
    }

    #[inline]
    pub fn validate(self, row: usize) -> Result<(), SessionError> {
        if self.0.is_finite() && (MIN_STATA_DOUBLE..=MAX_STATA_DOUBLE).contains(&self.0) {
            return Ok(());
        }
        let bits = self.0.to_bits();
        if (DOUBLE_MISSING_BASE_BITS..=DOUBLE_MISSING_MAX_BITS).contains(&bits)
            && ((bits - DOUBLE_MISSING_BASE_BITS) & (DOUBLE_MISSING_STEP_BITS - 1)) == 0
        {
            return Ok(());
        }
        Err(SessionError::runtime(
            198,
            format!(
                "double value {} at row {row} outside Stata double range",
                self.0
            ),
        ))
    }

    #[inline]
    #[must_use]
    pub fn sort_key(self) -> u64 {
        stata_f64_sort_key(self.0)
    }

    #[inline]
    #[must_use]
    pub fn cmp_stata(self, other: Self) -> Ordering {
        let a = if self.0 == 0.0 { 0.0 } else { self.0 };
        let b = if other.0 == 0.0 { 0.0 } else { other.0 };
        a.total_cmp(&b)
    }

    /// View a slice of packed doubles as raw `f64` values (including native missing sentinels).
    #[inline]
    #[must_use]
    pub(crate) fn as_raw_f64_slice(slice: &[Self]) -> &[f64] {
        // SAFETY: `PackedDouble` is `#[repr(transparent)]` over `f64`, guaranteeing identical
        // size (8), alignment (8), and slice ABI for shared borrows.
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<f64>(), slice.len()) }
    }
}

impl Serialize for PackedDouble {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Serialize exact IEEE-754 bits so `MAX_STATA_DOUBLE`, subnormals, and all 27 missing
        // sentinels round-trip bit-for-bit across every JSON/serde backend without `float_roundtrip`.
        self.to_bits().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PackedDouble {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut bits = u64::deserialize(deserializer)?;
        if bits == (-0.0_f64).to_bits() {
            bits = 0;
        }
        let cell = Self(f64::from_bits(bits));
        cell.validate(0)
            .map_err(|err| serde::de::Error::custom(err.to_string()))?;
        Ok(cell)
    }
}

impl fmt::Debug for PackedDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.missing_tag() {
            Some(tag) => write!(f, "PackedDouble({})", tag.as_str()),
            None => write!(f, "PackedDouble({})", self.0),
        }
    }
}

impl From<PackedDouble> for StataNum {
    #[inline]
    fn from(cell: PackedDouble) -> Self {
        cell.to_stata_num()
    }
}

/// Common interface implemented by all 5 packed native-sentinel Stata numeric cell types.
pub trait PackedNum: Copy + PartialEq + fmt::Debug + Sync + Send + 'static {
    const MISSING_DOT: Self;

    fn missing(tag: StataMissing) -> Self;
    fn is_missing(self) -> bool;
    /// Neither missing nor a value that Stata does not know. Takes no branch.
    fn is_number(self) -> bool;
    fn missing_tag(self) -> Option<StataMissing>;
    fn finite_f64(self) -> Option<f64>;
    fn to_stata_num(self) -> StataNum;
    fn from_stata_num(n: StataNum) -> Self;
    fn validate(self, row: usize) -> Result<(), SessionError>;
    fn sort_key(self) -> u64;
    fn cmp_stata(self, other: Self) -> Ordering;
}

impl PackedNum for PackedByte {
    const MISSING_DOT: Self = Self::MISSING_DOT;
    #[inline]
    fn missing(tag: StataMissing) -> Self {
        Self::missing(tag)
    }
    #[inline]
    fn is_missing(self) -> bool {
        self.is_missing()
    }
    #[inline]
    fn is_number(self) -> bool {
        (MIN_STATA_BYTE..=MAX_STATA_BYTE).contains(&self.0)
    }
    #[inline]
    fn missing_tag(self) -> Option<StataMissing> {
        self.missing_tag()
    }
    #[inline]
    fn finite_f64(self) -> Option<f64> {
        self.finite_f64()
    }
    #[inline]
    fn to_stata_num(self) -> StataNum {
        self.to_stata_num()
    }
    #[inline]
    fn from_stata_num(n: StataNum) -> Self {
        n.to_packed_byte()
    }
    #[inline]
    fn validate(self, row: usize) -> Result<(), SessionError> {
        self.validate(row)
    }
    #[inline]
    fn sort_key(self) -> u64 {
        self.sort_key()
    }
    #[inline]
    fn cmp_stata(self, other: Self) -> Ordering {
        self.cmp_stata(other)
    }
}

impl PackedNum for PackedInt {
    const MISSING_DOT: Self = Self::MISSING_DOT;
    #[inline]
    fn missing(tag: StataMissing) -> Self {
        Self::missing(tag)
    }
    #[inline]
    fn is_missing(self) -> bool {
        self.is_missing()
    }
    #[inline]
    fn is_number(self) -> bool {
        (MIN_STATA_INT..=MAX_STATA_INT).contains(&self.0)
    }
    #[inline]
    fn missing_tag(self) -> Option<StataMissing> {
        self.missing_tag()
    }
    #[inline]
    fn finite_f64(self) -> Option<f64> {
        self.finite_f64()
    }
    #[inline]
    fn to_stata_num(self) -> StataNum {
        self.to_stata_num()
    }
    #[inline]
    fn from_stata_num(n: StataNum) -> Self {
        n.to_packed_int()
    }
    #[inline]
    fn validate(self, row: usize) -> Result<(), SessionError> {
        self.validate(row)
    }
    #[inline]
    fn sort_key(self) -> u64 {
        self.sort_key()
    }
    #[inline]
    fn cmp_stata(self, other: Self) -> Ordering {
        self.cmp_stata(other)
    }
}

impl PackedNum for PackedLong {
    const MISSING_DOT: Self = Self::MISSING_DOT;
    #[inline]
    fn missing(tag: StataMissing) -> Self {
        Self::missing(tag)
    }
    #[inline]
    fn is_missing(self) -> bool {
        self.is_missing()
    }
    #[inline]
    fn is_number(self) -> bool {
        (MIN_STATA_LONG..=MAX_STATA_LONG).contains(&self.0)
    }
    #[inline]
    fn missing_tag(self) -> Option<StataMissing> {
        self.missing_tag()
    }
    #[inline]
    fn finite_f64(self) -> Option<f64> {
        self.finite_f64()
    }
    #[inline]
    fn to_stata_num(self) -> StataNum {
        self.to_stata_num()
    }
    #[inline]
    fn from_stata_num(n: StataNum) -> Self {
        n.to_packed_long()
    }
    #[inline]
    fn validate(self, row: usize) -> Result<(), SessionError> {
        self.validate(row)
    }
    #[inline]
    fn sort_key(self) -> u64 {
        self.sort_key()
    }
    #[inline]
    fn cmp_stata(self, other: Self) -> Ordering {
        self.cmp_stata(other)
    }
}

impl PackedNum for PackedFloat {
    const MISSING_DOT: Self = Self::MISSING_DOT;
    #[inline]
    fn missing(tag: StataMissing) -> Self {
        Self::missing(tag)
    }
    #[inline]
    fn is_missing(self) -> bool {
        self.is_missing()
    }
    #[inline]
    fn is_number(self) -> bool {
        self.0.to_bits() & 0x7FFF_FFFF < FLOAT_MISSING_BASE_BITS
    }
    #[inline]
    fn missing_tag(self) -> Option<StataMissing> {
        self.missing_tag()
    }
    #[inline]
    fn finite_f64(self) -> Option<f64> {
        self.finite_f64()
    }
    #[inline]
    fn to_stata_num(self) -> StataNum {
        self.to_stata_num()
    }
    #[inline]
    fn from_stata_num(n: StataNum) -> Self {
        n.to_packed_float()
    }
    #[inline]
    fn validate(self, row: usize) -> Result<(), SessionError> {
        self.validate(row)
    }
    #[inline]
    fn sort_key(self) -> u64 {
        self.sort_key()
    }
    #[inline]
    fn cmp_stata(self, other: Self) -> Ordering {
        self.cmp_stata(other)
    }
}

impl PackedNum for PackedDouble {
    const MISSING_DOT: Self = Self::MISSING_DOT;
    #[inline]
    fn missing(tag: StataMissing) -> Self {
        Self::missing(tag)
    }
    #[inline]
    fn is_missing(self) -> bool {
        self.is_missing()
    }
    #[inline]
    fn is_number(self) -> bool {
        // The lower half of the smallest missing value is 0.
        (self.0.to_bits() >> 32) as u32 & 0x7FFF_FFFF < (DOUBLE_MISSING_BASE_BITS >> 32) as u32
    }
    #[inline]
    fn missing_tag(self) -> Option<StataMissing> {
        self.missing_tag()
    }
    #[inline]
    fn finite_f64(self) -> Option<f64> {
        self.finite_f64()
    }
    #[inline]
    fn to_stata_num(self) -> StataNum {
        self.to_stata_num()
    }
    #[inline]
    fn from_stata_num(n: StataNum) -> Self {
        n.to_packed_double()
    }
    #[inline]
    fn validate(self, row: usize) -> Result<(), SessionError> {
        self.validate(row)
    }
    #[inline]
    fn sort_key(self) -> u64 {
        self.sort_key()
    }
    #[inline]
    fn cmp_stata(self, other: Self) -> Ordering {
        self.cmp_stata(other)
    }
}

// ===========================================================================
// Packed numeric column buffer with O(1) cached missingness hint
// ===========================================================================

/// Contiguous packed numeric column storing 1/2/4/4/8 bytes per cell plus a lock-free
/// conservative missingness hint (`Unknown | NoMissing | HasMissing`).
///
/// Any mutable slice access automatically resets the hint to `Unknown`; read-only checks lazily
/// cache the scan outcome so repeated `as_finite_f64_slice()` / sample checks are O(1).
pub struct PackedCol<P: PackedNum> {
    data: Vec<P>,
    missing_hint: AtomicU8,
}

impl<P: PackedNum> PackedCol<P> {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            missing_hint: AtomicU8::new(HINT_NO_MISSING),
        }
    }

    #[inline]
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            data: Vec::with_capacity(cap),
            missing_hint: AtomicU8::new(HINT_NO_MISSING),
        }
    }

    #[inline]
    #[must_use]
    pub fn filled_missing(n_obs: usize) -> Self {
        Self {
            data: vec![P::MISSING_DOT; n_obs],
            missing_hint: AtomicU8::new(if n_obs > 0 {
                HINT_HAS_MISSING
            } else {
                HINT_NO_MISSING
            }),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn from_vec_with_hint(data: Vec<P>, has_missing: Option<bool>) -> Self {
        #[cfg(debug_assertions)]
        if let Some(expected_missing) = has_missing {
            let actual_missing = data.iter().any(|c| c.is_missing());
            debug_assert_eq!(
                actual_missing, expected_missing,
                "PackedCol missingness hint mismatch"
            );
        }
        let hint = if data.is_empty() {
            HINT_NO_MISSING
        } else {
            match has_missing {
                Some(false) => HINT_NO_MISSING,
                Some(true) => HINT_HAS_MISSING,
                None => HINT_UNKNOWN,
            }
        };
        Self {
            data,
            missing_hint: AtomicU8::new(hint),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn from_vec_no_missing(data: Vec<P>) -> Self {
        debug_assert!(
            !data.iter().any(|c| c.is_missing()),
            "PackedCol::from_vec_no_missing called with missing cell"
        );
        Self {
            data,
            missing_hint: AtomicU8::new(HINT_NO_MISSING),
        }
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[P] {
        &self.data
    }

    /// The bits of all cells, as they lie in memory.
    pub(crate) fn as_raw_bytes(&self) -> &[u8] {
        let cells = self.data.as_slice();
        // SAFETY: `PackedNum` is only implemented by types that are `#[repr(transparent)]` over a
        // number, which has no padding; any address will do for bytes.
        unsafe { std::slice::from_raw_parts(cells.as_ptr().cast::<u8>(), size_of_val(cells)) }
    }

    /// Borrow the underlying slice mutably, invalidating any cached missingness hint.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [P] {
        *self.missing_hint.get_mut() = HINT_UNKNOWN;
        &mut self.data
    }

    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<P> {
        self.data
    }

    /// Record a known missingness summary after bulk filling via [`Self::as_mut_slice`].
    #[cfg(test)]
    #[inline]
    pub(crate) fn set_missing_hint(&mut self, has_missing: Option<bool>) {
        #[cfg(debug_assertions)]
        if let Some(expected_missing) = has_missing {
            let actual_missing = self.data.iter().any(|c| c.is_missing());
            debug_assert_eq!(
                actual_missing, expected_missing,
                "PackedCol::set_missing_hint mismatch"
            );
        }
        *self.missing_hint.get_mut() = if self.data.is_empty() {
            HINT_NO_MISSING
        } else {
            match has_missing {
                Some(false) => HINT_NO_MISSING,
                Some(true) => HINT_HAS_MISSING,
                None => HINT_UNKNOWN,
            }
        };
    }

    /// O(1) cached missingness query when known; returns `None` if a scan is needed.
    #[inline]
    #[must_use]
    pub fn known_has_missing(&self) -> Option<bool> {
        match self.missing_hint.load(AtomicOrdering::Relaxed) {
            HINT_NO_MISSING => Some(false),
            HINT_HAS_MISSING => Some(true),
            _ => None,
        }
    }

    /// Whether this column contains at least one missing value (O(1) when cached; scans once and
    /// caches the result otherwise).
    #[inline]
    #[must_use]
    pub fn has_missing(&self) -> bool {
        match self.missing_hint.load(AtomicOrdering::Relaxed) {
            HINT_NO_MISSING => false,
            HINT_HAS_MISSING => true,
            _ => {
                let found = self.data.iter().any(|c| c.is_missing());
                self.missing_hint.store(
                    if found {
                        HINT_HAS_MISSING
                    } else {
                        HINT_NO_MISSING
                    },
                    AtomicOrdering::Relaxed,
                );
                found
            }
        }
    }

    #[inline]
    pub fn set(&mut self, row: usize, val: P) {
        self.data[row] = val;
        let hint = self.missing_hint.get_mut();
        if val.is_missing() {
            *hint = HINT_HAS_MISSING;
        } else if *hint == HINT_HAS_MISSING {
            *hint = HINT_UNKNOWN;
        }
    }

    #[inline]
    pub fn push(&mut self, val: P) {
        self.data.push(val);
        if val.is_missing() {
            *self.missing_hint.get_mut() = HINT_HAS_MISSING;
        }
    }

    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.data.reserve(additional);
    }

    #[inline]
    pub fn resize(&mut self, new_len: usize, val: P) {
        let old_len = self.data.len();
        self.data.resize(new_len, val);
        let hint = self.missing_hint.get_mut();
        if new_len == 0 {
            *hint = HINT_NO_MISSING;
        } else if new_len > old_len && val.is_missing() {
            *hint = HINT_HAS_MISSING;
        } else if new_len < old_len && *hint == HINT_HAS_MISSING {
            *hint = HINT_UNKNOWN;
        }
    }

    pub(crate) fn reserve_for_append(&mut self, additional: usize) {
        reserve_for_append(&mut self.data, additional);
    }

    /// Append all cells of `other`, converting each cell through `StataNum` (for cross-type
    /// numeric promotions in `append`).
    ///
    /// When `lossless_widening` is `true` (every finite value of `S` stays finite in `P`, and
    /// every missing value stays missing), preserves exact `HINT_NO_MISSING` / `HINT_HAS_MISSING`
    /// without forcing a rescan.
    #[inline]
    pub(crate) fn extend_cast_from<S: PackedNum>(
        &mut self,
        other: &PackedCol<S>,
        lossless_widening: bool,
    ) {
        if other.is_empty() {
            return;
        }
        let other_hint = other.missing_hint.load(AtomicOrdering::Relaxed);
        self.data
            .extend(other.iter().map(|&c| P::from_stata_num(c.to_stata_num())));
        let hint = self.missing_hint.get_mut();
        if lossless_widening {
            if *hint == HINT_HAS_MISSING || other_hint == HINT_HAS_MISSING {
                *hint = HINT_HAS_MISSING;
            } else if *hint == HINT_NO_MISSING && other_hint == HINT_NO_MISSING {
                *hint = HINT_NO_MISSING;
            } else {
                *hint = HINT_UNKNOWN;
            }
        } else if *hint != HINT_HAS_MISSING {
            *hint = HINT_UNKNOWN;
        }
    }

    #[inline]
    pub fn extend_from_col(&mut self, other: &Self) {
        if other.data.is_empty() {
            return;
        }
        let other_hint = other.missing_hint.load(AtomicOrdering::Relaxed);
        self.data.extend_from_slice(&other.data);
        let hint = self.missing_hint.get_mut();
        if *hint == HINT_HAS_MISSING || other_hint == HINT_HAS_MISSING {
            *hint = HINT_HAS_MISSING;
        } else if *hint == HINT_NO_MISSING && other_hint == HINT_NO_MISSING {
            *hint = HINT_NO_MISSING;
        } else {
            *hint = HINT_UNKNOWN;
        }
    }

    #[inline]
    pub fn retain_by_mask(&mut self, keep: &[bool]) {
        retain_vec(&mut self.data, keep);
        let hint = self.missing_hint.get_mut();
        if self.data.is_empty() {
            *hint = HINT_NO_MISSING;
        } else if *hint == HINT_HAS_MISSING {
            *hint = HINT_UNKNOWN;
        }
    }

    /// Branchless in-place compaction by strictly ascending `kept` row indices (`kept[i] >= i`).
    ///
    /// Uses 4-way load-then-store unrolling: because `kept` is strictly ascending (`kept[k] >= k`),
    /// reading 4 source elements before writing `slice[d..d+4]` is guaranteed disjoint from all
    /// future reads `kept[d+4..]`, breaking store-to-load alias stalls.
    #[inline]
    pub(crate) fn retain_by_indices_in_place(&mut self, kept: &[u32]) {
        let slice = self.data.as_mut_slice();
        assert!(kept.len() <= slice.len());
        let mut chunks = kept.chunks_exact(4);
        let mut d = 0usize;
        for w in &mut chunks {
            let v0 = slice[w[0] as usize];
            let v1 = slice[w[1] as usize];
            let v2 = slice[w[2] as usize];
            let v3 = slice[w[3] as usize];
            slice[d] = v0;
            slice[d + 1] = v1;
            slice[d + 2] = v2;
            slice[d + 3] = v3;
            d += 4;
        }
        for &src in chunks.remainder() {
            slice[d] = slice[src as usize];
            d += 1;
        }
        self.data.truncate(kept.len());
        let hint = self.missing_hint.get_mut();
        if self.data.is_empty() {
            *hint = HINT_NO_MISSING;
        } else if *hint == HINT_HAS_MISSING {
            *hint = HINT_UNKNOWN;
        }
    }

    /// CoW branchless filtered copy by `kept` row indices (avoids cloning the full column before
    /// filtering when an `Arc<ColumnData>` is shared).
    #[inline]
    #[must_use]
    pub(crate) fn retained_copy_by_indices(&self, kept: &[u32]) -> Self {
        let src = self.data.as_slice();
        let data: Vec<P> = kept.iter().map(|&idx| src[idx as usize]).collect();
        let hint = (data.is_empty()
            || self.missing_hint.load(AtomicOrdering::Relaxed) == HINT_NO_MISSING)
            .then_some(false);
        Self::from_vec_with_hint(data, hint)
    }

    /// Fused CoW filtered copy by boolean `keep` mask (for `n_obs > u32::MAX` without cloning
    /// dropped cells first).
    #[inline]
    #[must_use]
    pub(crate) fn retained_copy_by_mask(&self, keep: &[bool]) -> Self {
        debug_assert_eq!(keep.len(), self.data.len());
        let kept_count: usize = keep.iter().map(|&b| usize::from(b)).sum();
        let mut data = Vec::with_capacity(kept_count);
        for (&cell, &k) in self.data.iter().zip(keep.iter()) {
            if k {
                data.push(cell);
            }
        }
        let hint = (data.is_empty()
            || self.missing_hint.load(AtomicOrdering::Relaxed) == HINT_NO_MISSING)
            .then_some(false);
        Self::from_vec_with_hint(data, hint)
    }

    #[inline]
    #[must_use]
    pub fn gather(&self, perm: &[usize]) -> Self {
        let data: Vec<P> = perm.iter().map(|&idx| self.data[idx]).collect();
        let hint = (data.is_empty()
            || self.missing_hint.load(AtomicOrdering::Relaxed) == HINT_NO_MISSING)
            .then_some(false);
        Self::from_vec_with_hint(data, hint)
    }

    /// Bijection gather preserving exact `known_has_missing()` (including `Some(true)`).
    #[inline]
    #[must_use]
    pub(crate) fn gather_bijection(&self, perm: &[usize]) -> Self {
        debug_assert_eq!(perm.len(), self.data.len());
        let data: Vec<P> = perm.iter().map(|&idx| self.data[idx]).collect();
        Self::from_vec_with_hint(data, self.known_has_missing())
    }

    /// Gather `[0..self.len(), extra_rows...]` using a SIMD `memcpy` prefix followed by
    /// `extra_rows`, preserving exact `known_has_missing()` (since all original rows survive).
    #[inline]
    #[must_use]
    pub(crate) fn gather_with_identity_prefix(&self, extra_rows: &[usize]) -> Self {
        let src = self.data.as_slice();
        let mut data = Vec::with_capacity(src.len() + extra_rows.len());
        data.extend_from_slice(src);
        data.extend(extra_rows.iter().map(|&r| src[r]));
        Self::from_vec_with_hint(data, self.known_has_missing())
    }

    /// Expand `[0..n]` in place by appending `k` copies of every row without an index vector,
    /// reusing the existing allocation's already-faulted pages when uniquely owned.
    #[inline]
    pub(crate) fn expand_uniform_copies_in_place(&mut self, k: usize) {
        let n = self.data.len();
        if k == 0 || n == 0 {
            return;
        }
        let extra = n.checked_mul(k).expect("expanded column length overflow");
        self.data.reserve_exact(extra);
        match k {
            1 => self.data.extend_from_within(..n),
            2 => {
                for i in 0..n {
                    let v = self.data[i];
                    self.data.push(v);
                    self.data.push(v);
                }
            }
            _ => {
                for i in 0..n {
                    let v = self.data[i];
                    self.data.extend(std::iter::repeat_n(v, k));
                }
            }
        }
    }

    /// Expand `[0..n]` by appending `k` copies of every row (`0` × k, `1` × k, ..., `(n-1)` × k)
    /// without materializing an index vector (zero indirect indexing, sequential vectorizable writes).
    #[inline]
    #[must_use]
    pub(crate) fn expand_uniform_copies(&self, k: usize) -> Self {
        let src = self.data.as_slice();
        let mut data = Vec::with_capacity(src.len().saturating_mul(k + 1));
        data.extend_from_slice(src);
        match k {
            0 => {}
            1 => data.extend_from_slice(src),
            2 => {
                for &v in src {
                    data.push(v);
                    data.push(v);
                }
            }
            _ => {
                for &v in src {
                    data.extend(std::iter::repeat_n(v, k));
                }
            }
        }
        Self::from_vec_with_hint(data, self.known_has_missing())
    }

    /// Replace the buffer after a bijection permutation (preserving exact missingness hint).
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn replace_bijection(&mut self, next: Vec<P>) {
        debug_assert_eq!(next.len(), self.data.len());
        self.data = next;
    }

    /// Permute in-place using a precomputed 2-pass L2-blocked schedule (preserving exact
    /// missingness hint).
    #[inline]
    pub(crate) fn permute_l2_in_place(
        &mut self,
        plan: &super::sort_group::L2PermPlan,
        tmp: &mut Vec<P>,
    ) {
        plan.permute_slice_in_place(&mut self.data, tmp);
    }

    /// Build a freshly permuted copy using a precomputed 2-pass L2-blocked schedule (preserving
    /// exact missingness hint).
    #[inline]
    #[must_use]
    pub(crate) fn permute_l2_copy(&self, plan: &super::sort_group::L2PermPlan) -> Self {
        let data = plan.permute_slice_copy(&self.data);
        let hint = self.known_has_missing();
        Self::from_vec_with_hint(data, hint)
    }

    /// Permute in-place using a scratch buffer `scratch` for bijection `perm`, preserving hint.
    #[inline]
    pub(crate) fn gather_bijection_reuse(&mut self, perm: &[usize], scratch: &mut Vec<P>) {
        permute_by_copy(&mut self.data, perm, scratch);
    }

    pub fn validate(&self) -> Result<(), SessionError> {
        const BLOCK: usize = 256;
        let mut any_missing = false;
        for (block, cells) in self.data.chunks(BLOCK).enumerate() {
            if cells.iter().fold(true, |all, cell| all & cell.is_number()) {
                continue;
            }
            for (row, &cell) in cells.iter().enumerate() {
                cell.validate(block * BLOCK + row)?;
                any_missing |= cell.is_missing();
            }
        }
        self.missing_hint.store(
            if any_missing {
                HINT_HAS_MISSING
            } else {
                HINT_NO_MISSING
            },
            AtomicOrdering::Relaxed,
        );
        Ok(())
    }
}

impl PackedCol<PackedDouble> {
    /// Zero-copy `&[f64]` slice when the column contains zero missing values (O(1) when cached).
    #[inline]
    #[must_use]
    pub fn as_finite_f64_slice(&self) -> Option<&[f64]> {
        if self.has_missing() {
            None
        } else {
            Some(PackedDouble::as_raw_f64_slice(&self.data))
        }
    }
}

impl<P: PackedNum> Default for PackedCol<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: PackedNum> Deref for PackedCol<P> {
    type Target = [P];

    #[inline]
    fn deref(&self) -> &[P] {
        &self.data
    }
}

impl<P: PackedNum> Clone for PackedCol<P> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            missing_hint: AtomicU8::new(self.missing_hint.load(AtomicOrdering::Relaxed)),
        }
    }
}

impl<P: PackedNum> PartialEq for PackedCol<P> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl<P: PackedNum> fmt::Debug for PackedCol<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.data.iter()).finish()
    }
}

impl<P: PackedNum> From<Vec<P>> for PackedCol<P> {
    #[inline]
    fn from(data: Vec<P>) -> Self {
        Self::from_vec_with_hint(data, None)
    }
}

impl<P: PackedNum> FromIterator<P> for PackedCol<P> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = P>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut data = Vec::with_capacity(lower);
        let mut any_missing = false;
        for cell in iter {
            any_missing |= cell.is_missing();
            data.push(cell);
        }
        Self::from_vec_with_hint(data, Some(any_missing))
    }
}

impl<P: PackedNum + Serialize> Serialize for PackedCol<P> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.data.serialize(serializer)
    }
}

impl<'de, P: PackedNum + Deserialize<'de>> Deserialize<'de> for PackedCol<P> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let data = Vec::<P>::deserialize(deserializer)?;
        Ok(Self::from_vec_with_hint(data, None))
    }
}

// ===========================================================================
// General scalar StataNum
// ===========================================================================

/// General Stata double-precision numeric value with 27 missing codes (`.` and `.a`–`.z`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum StataNum {
    Finite(f64),
    Missing(StataMissing),
}

impl StataNum {
    /// Construct a `StataNum` from `f64`, mapping non-finite or out-of-range values to `.`
    /// and canonicalizing `-0.0` to `+0.0`.
    #[must_use]
    pub fn from_f64(value: f64) -> Self {
        if !value.is_finite() || !(MIN_STATA_DOUBLE..=MAX_STATA_DOUBLE).contains(&value) {
            Self::Missing(StataMissing::Dot)
        } else if value == 0.0 {
            Self::Finite(0.0)
        } else {
            Self::Finite(value)
        }
    }

    #[must_use]
    pub const fn is_missing(self) -> bool {
        matches!(self, Self::Missing(_))
    }

    #[must_use]
    pub const fn finite(self) -> Option<f64> {
        match self {
            Self::Finite(v) => Some(v),
            Self::Missing(_) => None,
        }
    }

    /// Stata truthiness: `0` is false; every non-zero finite value AND every missing code is true.
    #[must_use]
    pub fn is_truthy(self) -> bool {
        match self {
            Self::Finite(v) => v != 0.0,
            Self::Missing(_) => true,
        }
    }

    /// Exact Stata total numeric order: `finite < . < .a < .b < ... < .z`.
    #[must_use]
    pub fn cmp_stata(self, other: Self) -> Ordering {
        match (self, other) {
            (Self::Finite(a), Self::Finite(b)) => {
                let a = if a == 0.0 { 0.0 } else { a };
                let b = if b == 0.0 { 0.0 } else { b };
                a.total_cmp(&b)
            }
            (Self::Finite(_), Self::Missing(_)) => Ordering::Less,
            (Self::Missing(_), Self::Finite(_)) => Ordering::Greater,
            (Self::Missing(a), Self::Missing(b)) => a.cmp(&b),
        }
    }

    /// Order-preserving `u64` bijection for `StataNum` matching [`Self::cmp_stata`] and
    /// [`PackedDouble::sort_key`] bit-for-bit for all valid Stata values.
    #[inline]
    #[must_use]
    pub fn sort_key(self) -> u64 {
        match self {
            Self::Finite(v) => PackedDouble::from_f64_lossy(v).sort_key(),
            Self::Missing(tag) => PackedDouble::missing(tag).sort_key(),
        }
    }

    /// Coerce into a packed Stata `byte` (`-127..=100`), truncating fractional parts toward zero
    /// and overflowing out-of-range finite values to `.`.
    #[inline]
    #[must_use]
    pub fn to_packed_byte(self) -> PackedByte {
        match self {
            Self::Missing(tag) => PackedByte::missing(tag),
            Self::Finite(v) => {
                let trunc = v.trunc();
                if trunc >= f64::from(MIN_STATA_BYTE) && trunc <= f64::from(MAX_STATA_BYTE) {
                    PackedByte::finite(trunc as i8)
                } else {
                    PackedByte::MISSING_DOT
                }
            }
        }
    }

    /// Coerce into a packed Stata `int` (`-32767..=32740`), truncating toward zero and overflowing
    /// to `.`.
    #[inline]
    #[must_use]
    pub fn to_packed_int(self) -> PackedInt {
        match self {
            Self::Missing(tag) => PackedInt::missing(tag),
            Self::Finite(v) => {
                let trunc = v.trunc();
                if trunc >= f64::from(MIN_STATA_INT) && trunc <= f64::from(MAX_STATA_INT) {
                    PackedInt::finite(trunc as i16)
                } else {
                    PackedInt::MISSING_DOT
                }
            }
        }
    }

    /// Coerce into a packed Stata `long` (`-2147483647..=2147483620`), truncating toward zero and
    /// overflowing to `.`.
    #[inline]
    #[must_use]
    pub fn to_packed_long(self) -> PackedLong {
        match self {
            Self::Missing(tag) => PackedLong::missing(tag),
            Self::Finite(v) => {
                let trunc = v.trunc();
                if trunc >= f64::from(MIN_STATA_LONG) && trunc <= f64::from(MAX_STATA_LONG) {
                    PackedLong::finite(trunc as i32)
                } else {
                    PackedLong::MISSING_DOT
                }
            }
        }
    }

    /// Coerce into a packed Stata `float` (`f32` precision within
    /// `MIN_STATA_FLOAT..=MAX_STATA_FLOAT`), rounding to `f32` and overflowing to `.`.
    #[inline]
    #[must_use]
    pub fn to_packed_float(self) -> PackedFloat {
        match self {
            Self::Missing(tag) => PackedFloat::missing(tag),
            Self::Finite(v) => {
                let f = v as f32;
                if !f.is_finite() || !(MIN_STATA_FLOAT..=MAX_STATA_FLOAT).contains(&f) {
                    PackedFloat::MISSING_DOT
                } else if f == 0.0 {
                    PackedFloat::finite(0.0)
                } else {
                    PackedFloat::finite(f)
                }
            }
        }
    }

    /// Coerce into a packed Stata `double` within `MIN_STATA_DOUBLE..=MAX_STATA_DOUBLE`,
    /// overflowing out-of-range finite values to `.`.
    #[inline]
    #[must_use]
    pub fn to_packed_double(self) -> PackedDouble {
        match self {
            Self::Missing(tag) => PackedDouble::missing(tag),
            Self::Finite(v) => PackedDouble::from_f64_lossy(v),
        }
    }

    /// Coerce into a `TypedNum<i8>` (`-127..=100`).
    #[must_use]
    pub fn to_byte(self) -> TypedNum<i8> {
        self.to_packed_byte().to_typed_num()
    }

    /// Coerce into a `TypedNum<i16>` (`-32767..=32740`).
    #[must_use]
    pub fn to_int(self) -> TypedNum<i16> {
        self.to_packed_int().to_typed_num()
    }

    /// Coerce into a `TypedNum<i32>` (`-2147483647..=2147483620`).
    #[must_use]
    pub fn to_long(self) -> TypedNum<i32> {
        self.to_packed_long().to_typed_num()
    }

    /// Coerce into a `TypedNum<f32>`.
    #[must_use]
    pub fn to_float(self) -> TypedNum<f32> {
        self.to_packed_float().to_typed_num()
    }

    /// Coerce into a `TypedNum<f64>`.
    #[must_use]
    pub fn to_double(self) -> TypedNum<f64> {
        self.to_packed_double().to_typed_num()
    }

    #[must_use]
    pub fn add_stata(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Finite(a), Self::Finite(b)) => Self::from_f64(a + b),
            _ => Self::Missing(StataMissing::Dot),
        }
    }

    #[must_use]
    pub fn sub_stata(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Finite(a), Self::Finite(b)) => Self::from_f64(a - b),
            _ => Self::Missing(StataMissing::Dot),
        }
    }

    #[must_use]
    pub fn mul_stata(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Finite(a), Self::Finite(b)) => Self::from_f64(a * b),
            _ => Self::Missing(StataMissing::Dot),
        }
    }

    #[must_use]
    pub fn div_stata(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Finite(a), Self::Finite(b)) if b != 0.0 => Self::from_f64(a / b),
            _ => Self::Missing(StataMissing::Dot),
        }
    }

    #[must_use]
    pub fn pow_stata(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Finite(a), Self::Finite(b)) => Self::from_f64(rustata_mata::vmath::power(a, b)),
            _ => Self::Missing(StataMissing::Dot),
        }
    }

    #[must_use]
    pub fn neg_stata(self) -> Self {
        match self {
            Self::Finite(v) => Self::from_f64(-v),
            // In Stata, unary negation of any missing value (. or .a..z) yields system missing `.`.
            Self::Missing(_) => Self::Missing(StataMissing::Dot),
        }
    }
}

impl std::ops::Add for StataNum {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        self.add_stata(rhs)
    }
}

impl std::ops::Sub for StataNum {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        self.sub_stata(rhs)
    }
}

impl std::ops::Mul for StataNum {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        self.mul_stata(rhs)
    }
}

impl std::ops::Div for StataNum {
    type Output = Self;
    fn div(self, rhs: Self) -> Self::Output {
        self.div_stata(rhs)
    }
}

impl std::ops::Neg for StataNum {
    type Output = Self;
    fn neg(self) -> Self::Output {
        self.neg_stata()
    }
}

// ===========================================================================
// Fixed-width `str#` scalar helper & contiguous column buffer
// ===========================================================================

/// Owned fixed-width `str#` byte helper preserving exact NUL-free Stata bytes (valid UTF-8 or
/// raw non-UTF-8 truncations such as Stata `gen str1 s = "é"` storing `[0xC3]`).
///
/// Columnar storage uses [`FixedStrColumn`] (O(1) heap allocations) rather than `Vec<FixedStr>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FixedStr(Vec<u8>);

impl FixedStr {
    /// Construct from raw bytes, stopping at the first NUL byte per Stata fixed-string semantics.
    #[must_use]
    pub fn from_raw_bytes(bytes: Vec<u8>) -> Self {
        if let Some(pos) = bytes.iter().position(|&b| b == 0) {
            Self(bytes[..pos].to_vec())
        } else {
            Self(bytes)
        }
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.0).ok()
    }
}

impl From<String> for FixedStr {
    fn from(s: String) -> Self {
        Self::from_raw_bytes(s.into_bytes())
    }
}

impl From<&str> for FixedStr {
    fn from(s: &str) -> Self {
        Self::from_raw_bytes(s.as_bytes().to_vec())
    }
}

impl AsRef<[u8]> for FixedStr {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

#[derive(Debug, Clone)]
enum FixedStrStorage {
    /// Fixed-stride flat buffer for `width <= FIXED_STR_INLINE_MAX_WIDTH` (32):
    /// `bytes.len() == lens.len() * usize::from(width)`, 2 allocations total.
    Fixed { bytes: Vec<u8>, lens: Vec<u8> },
    /// Packed `(len: u16 << 48 | offset: u48)` span arena for `width > 32`:
    /// every non-empty row owns a unique disjoint slice in `bytes`; 2 allocations total.
    Arena {
        spans: Vec<u64>,
        bytes: Vec<u8>,
        live_bytes: usize,
    },
}

/// Contiguous fixed-width `str#` column buffer requiring at most 2 heap allocations regardless
/// of observation count, preserving raw non-UTF-8 bytes (V117+) and zero-copy `&[u8]` row views.
#[derive(Debug, Clone)]
pub struct FixedStrColumn {
    width: u16,
    storage: FixedStrStorage,
}

#[inline]
fn clip_stata_str_bytes(raw: &[u8], max_bytes: usize) -> &[u8] {
    let nul_end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    &raw[..nul_end.min(max_bytes)]
}

#[inline]
fn pack_arena_span(offset: usize, len: usize) -> u64 {
    assert!(
        len <= usize::from(MAX_FIXED_STR_WIDTH),
        "FixedStrColumn arena span length {len} exceeds {MAX_FIXED_STR_WIDTH}"
    );
    assert!(
        (offset as u64) <= ARENA_OFFSET_MASK,
        "FixedStrColumn arena offset {offset} exceeds 48-bit limit"
    );
    ((len as u64) << 48) | (offset as u64)
}

#[inline]
fn unpack_arena_span(span: u64) -> (usize, usize) {
    let len = (span >> 48) as usize;
    let off = (span & ARENA_OFFSET_MASK) as usize;
    (off, len)
}

/// Makes room for `add` more cells, and for some of the next `append`s of a loop: without that,
/// each of them would copy all that is already there. The spare room is an eighth of the column at
/// most, and small if little was added. A copy of the column does not have it, and
/// [`ColumnData::release_spare_room`] gives it back.
fn reserve_for_append<T>(cells: &mut Vec<T>, add: usize) {
    if cells.capacity() - cells.len() < add {
        let spare = (cells.len() / 8).min(add.saturating_mul(128));
        let with_spare = add.saturating_add(spare);
        if cells.try_reserve_exact(with_spare).is_err() {
            cells.reserve_exact(add);
        }
    }
}

fn compact_arena(spans: &mut [u64], bytes: &mut Vec<u8>, live_bytes: &mut usize) {
    let mut compacted = Vec::with_capacity(*live_bytes);
    let mut actual_live = 0usize;
    for span in spans.iter_mut() {
        let (off, len) = unpack_arena_span(*span);
        if len == 0 {
            *span = 0;
        } else {
            let new_off = compacted.len();
            compacted.extend_from_slice(&bytes[off..off + len]);
            *span = pack_arena_span(new_off, len);
            actual_live += len;
        }
    }
    *bytes = compacted;
    *live_bytes = actual_live;
}

/// Dispatch a compile-time fixed stride `S in 1..=32` (`FIXED_STR_INLINE_MAX_WIDTH`) to eliminate
/// dynamic-length `libc::memcpy` calls and zero-fill double-writes on inline fixed-string columns.
macro_rules! dispatch_fixed_stride {
    ($stride:expr, $func:ident, $($arg:expr),+ $(,)?) => {
        match $stride {
            1 => $func::<1>($($arg),+),
            2 => $func::<2>($($arg),+),
            3 => $func::<3>($($arg),+),
            4 => $func::<4>($($arg),+),
            5 => $func::<5>($($arg),+),
            6 => $func::<6>($($arg),+),
            7 => $func::<7>($($arg),+),
            8 => $func::<8>($($arg),+),
            9 => $func::<9>($($arg),+),
            10 => $func::<10>($($arg),+),
            11 => $func::<11>($($arg),+),
            12 => $func::<12>($($arg),+),
            13 => $func::<13>($($arg),+),
            14 => $func::<14>($($arg),+),
            15 => $func::<15>($($arg),+),
            16 => $func::<16>($($arg),+),
            17 => $func::<17>($($arg),+),
            18 => $func::<18>($($arg),+),
            19 => $func::<19>($($arg),+),
            20 => $func::<20>($($arg),+),
            21 => $func::<21>($($arg),+),
            22 => $func::<22>($($arg),+),
            23 => $func::<23>($($arg),+),
            24 => $func::<24>($($arg),+),
            25 => $func::<25>($($arg),+),
            26 => $func::<26>($($arg),+),
            27 => $func::<27>($($arg),+),
            28 => $func::<28>($($arg),+),
            29 => $func::<29>($($arg),+),
            30 => $func::<30>($($arg),+),
            31 => $func::<31>($($arg),+),
            32 => $func::<32>($($arg),+),
            _ => unreachable!("FixedStrStorage::Fixed width must be in 1..=32"),
        }
    };
}
pub(super) use dispatch_fixed_stride;

#[inline]
fn retain_fixed_in_place_const<const S: usize>(bytes: &mut [u8], lens: &mut [u8], kept: &[u32]) {
    let (slots, rem) = bytes.as_chunks_mut::<S>();
    debug_assert!(rem.is_empty());
    assert!(kept.len() <= slots.len() && kept.len() <= lens.len());
    let mut chunks = kept.chunks_exact(4);
    let mut d = 0usize;
    for w in &mut chunks {
        let s0 = w[0] as usize;
        let s1 = w[1] as usize;
        let s2 = w[2] as usize;
        let s3 = w[3] as usize;
        let b0 = slots[s0];
        let b1 = slots[s1];
        let b2 = slots[s2];
        let b3 = slots[s3];
        slots[d] = b0;
        slots[d + 1] = b1;
        slots[d + 2] = b2;
        slots[d + 3] = b3;
        let l0 = lens[s0];
        let l1 = lens[s1];
        let l2 = lens[s2];
        let l3 = lens[s3];
        lens[d] = l0;
        lens[d + 1] = l1;
        lens[d + 2] = l2;
        lens[d + 3] = l3;
        d += 4;
    }
    for &src_u32 in chunks.remainder() {
        let src = src_u32 as usize;
        slots[d] = slots[src];
        lens[d] = lens[src];
        d += 1;
    }
}

#[inline]
fn gather_fixed_u32_const<const S: usize>(bytes: &[u8], kept: &[u32]) -> Vec<u8> {
    let (slots, rem) = bytes.as_chunks::<S>();
    debug_assert!(rem.is_empty());
    let mut out: Vec<[u8; S]> = Vec::with_capacity(kept.len());
    out.extend(kept.iter().map(|&idx| slots[idx as usize]));
    out.into_flattened()
}

#[inline]
fn gather_fixed_usize_const<const S: usize>(bytes: &[u8], perm: &[usize]) -> Vec<u8> {
    let (slots, rem) = bytes.as_chunks::<S>();
    debug_assert!(rem.is_empty());
    let mut out: Vec<[u8; S]> = Vec::with_capacity(perm.len());
    out.extend(perm.iter().map(|&idx| slots[idx]));
    out.into_flattened()
}

/// Put `cells` into the order of `perm`. Reading from a copy in a buffer that all variables share
/// touches less memory than filling a new buffer for every variable.
fn permute_by_copy<T: Copy>(cells: &mut [T], perm: &[usize], scratch: &mut Vec<T>) {
    debug_assert_eq!(perm.len(), cells.len());
    scratch.clear();
    scratch.extend_from_slice(cells);
    for (to, &from) in cells.iter_mut().zip(perm) {
        *to = scratch[from];
    }
}

/// [`permute_by_copy`] for texts of `S` bytes.
fn permute_fixed_by_copy<const S: usize>(bytes: &mut [u8], perm: &[usize], scratch: &mut Vec<u8>) {
    scratch.clear();
    scratch.extend_from_slice(bytes);
    let (slots, _) = scratch.as_chunks::<S>();
    for (to, &from) in bytes.as_chunks_mut::<S>().0.iter_mut().zip(perm) {
        *to = slots[from];
    }
}

/// Put texts of `S` bytes into the order of `plan`.
fn permute_fixed_l2<const S: usize>(
    bytes: &mut [u8],
    plan: &super::sort_group::L2PermPlan,
    scratch: &mut Vec<u8>,
) {
    scratch.resize(bytes.len(), 0);
    let (slots, _) = bytes.as_chunks_mut::<S>();
    plan.permute_slice_by_way_of(slots, scratch.as_chunks_mut::<S>().0);
}

/// [`permute_fixed_l2`] into a new buffer.
fn permute_fixed_l2_copy<const S: usize>(
    bytes: &[u8],
    plan: &super::sort_group::L2PermPlan,
) -> Vec<u8> {
    plan.permute_slice_copy(bytes.as_chunks::<S>().0)
        .into_flattened()
}

#[inline]
fn gather_fixed_identity_prefix_const<const S: usize>(
    bytes: &[u8],
    extra_rows: &[usize],
) -> Vec<u8> {
    let (slots, rem) = bytes.as_chunks::<S>();
    debug_assert!(rem.is_empty());
    let mut out: Vec<[u8; S]> = Vec::with_capacity(slots.len() + extra_rows.len());
    out.extend_from_slice(slots);
    out.extend(extra_rows.iter().map(|&idx| slots[idx]));
    out.into_flattened()
}

#[inline]
fn expand_fixed_uniform_const<const S: usize>(bytes: &[u8], k: usize) -> Vec<u8> {
    let (slots, rem) = bytes.as_chunks::<S>();
    debug_assert!(rem.is_empty());
    let mut out: Vec<[u8; S]> = Vec::with_capacity(slots.len().saturating_mul(k + 1));
    out.extend_from_slice(slots);
    match k {
        0 => {}
        1 => out.extend_from_slice(slots),
        2 => {
            for &slot in slots {
                out.push(slot);
                out.push(slot);
            }
        }
        _ => {
            for &slot in slots {
                out.extend(std::iter::repeat_n(slot, k));
            }
        }
    }
    out.into_flattened()
}

#[inline]
fn expand_fixed_uniform_in_place_const<const S: usize>(bytes: &mut Vec<u8>, k: usize) {
    let n = bytes.len() / S;
    debug_assert_eq!(bytes.len(), n * S);
    bytes.reserve_exact(bytes.len().saturating_mul(k));
    match k {
        0 => {}
        1 => bytes.extend_from_within(..),
        2 => {
            for i in 0..n {
                let off = i * S;
                let slot: [u8; S] = bytes[off..off + S].try_into().expect("fixed slot");
                bytes.extend_from_slice(&slot);
                bytes.extend_from_slice(&slot);
            }
        }
        _ => {
            for i in 0..n {
                let off = i * S;
                let slot: [u8; S] = bytes[off..off + S].try_into().expect("fixed slot");
                for _ in 0..k {
                    bytes.extend_from_slice(&slot);
                }
            }
        }
    }
}

/// Whether a text is longer than its slot of `W` bytes or has a zero byte. Takes no branch.
fn any_bad_text<const W: usize>(bytes: &[u8], lens: &[u8]) -> bool {
    let mut bad = false;
    for (slot, &len) in bytes.as_chunks::<W>().0.iter().zip(lens) {
        bad |= usize::from(len) > W;
        for (i, &byte) in slot.iter().enumerate() {
            bad |= (byte == 0) & (len > i as u8);
        }
    }
    bad
}

impl FixedStrColumn {
    /// Create a column of `n_obs` empty strings of byte width `width`.
    #[must_use]
    pub fn empty(width: u16, n_obs: usize) -> Self {
        let width = width.clamp(1, MAX_FIXED_STR_WIDTH);
        if width <= FIXED_STR_INLINE_MAX_WIDTH {
            let total = n_obs
                .checked_mul(usize::from(width))
                .expect("fixed str buffer size overflow");
            Self {
                width,
                storage: FixedStrStorage::Fixed {
                    bytes: vec![0u8; total],
                    lens: vec![0u8; n_obs],
                },
            }
        } else {
            Self {
                width,
                storage: FixedStrStorage::Arena {
                    spans: vec![0u64; n_obs],
                    bytes: Vec::new(),
                    live_bytes: 0,
                },
            }
        }
    }

    /// Create an empty builder pre-reserved for `cap` rows of byte width `width`.
    #[must_use]
    pub fn with_capacity(width: u16, cap: usize) -> Self {
        Self::with_capacity_and_bytes(width, cap, 0)
    }

    /// Create an empty builder pre-reserved for `row_cap` rows and (for Arena storage)
    /// `byte_cap` payload bytes.
    #[must_use]
    pub(crate) fn with_capacity_and_bytes(width: u16, row_cap: usize, byte_cap: usize) -> Self {
        let width = width.clamp(1, MAX_FIXED_STR_WIDTH);
        if width <= FIXED_STR_INLINE_MAX_WIDTH {
            let byte_cap = row_cap.saturating_mul(usize::from(width));
            Self {
                width,
                storage: FixedStrStorage::Fixed {
                    bytes: Vec::with_capacity(byte_cap),
                    lens: Vec::with_capacity(row_cap),
                },
            }
        } else {
            Self {
                width,
                storage: FixedStrStorage::Arena {
                    spans: Vec::with_capacity(row_cap),
                    bytes: Vec::with_capacity(byte_cap),
                    live_bytes: 0,
                },
            }
        }
    }

    /// Total live string payload bytes stored across all rows (`O(1)` in Arena mode).
    #[must_use]
    pub(crate) fn live_byte_len(&self) -> usize {
        match &self.storage {
            FixedStrStorage::Fixed { lens, .. } => lens.iter().map(|&l| usize::from(l)).sum(),
            FixedStrStorage::Arena { live_bytes, .. } => *live_bytes,
        }
    }

    /// Backing arena byte buffer length (`O(1)`; equals `live_byte_len()` when compact or Fixed).
    /// Used by overflow preflights for in-place Arena appends where dead bytes remain in `bytes`.
    #[must_use]
    pub(crate) fn arena_backing_len(&self) -> usize {
        match &self.storage {
            FixedStrStorage::Fixed { .. } => self.live_byte_len(),
            FixedStrStorage::Arena { bytes, .. } => bytes.len(),
        }
    }

    /// Checked total string payload bytes referenced by `rows` (only meaningful in Arena mode;
    /// returns `Some(0)` in Fixed mode, `None` on `usize` overflow).
    #[must_use]
    pub(crate) fn arena_extra_bytes_for_rows(&self, rows: &[usize]) -> Option<usize> {
        match &self.storage {
            FixedStrStorage::Fixed { .. } => Some(0),
            FixedStrStorage::Arena { spans, .. } => {
                let mut total = 0usize;
                for &src_row in rows {
                    let len = (spans[src_row] >> 48) as usize;
                    total = total.checked_add(len)?;
                }
                Some(total)
            }
        }
    }

    /// Whether any cell in this fixed-string column is empty (`""`, Stata string missing).
    #[must_use]
    pub(crate) fn has_empty(&self) -> bool {
        match &self.storage {
            FixedStrStorage::Fixed { lens, .. } => lens.contains(&0),
            FixedStrStorage::Arena { spans, .. } => spans.iter().any(|&s| (s >> 48) == 0),
        }
    }

    /// Pre-reserve additional row slots and (in Arena mode) payload bytes.
    pub(crate) fn reserve_rows_and_bytes(&mut self, add_rows: usize, add_bytes: usize) {
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                reserve_for_append(bytes, add_rows.saturating_mul(usize::from(self.width)));
                reserve_for_append(lens, add_rows);
            }
            FixedStrStorage::Arena { spans, bytes, .. } => {
                reserve_for_append(spans, add_rows);
                reserve_for_append(bytes, add_bytes);
            }
        }
    }

    /// Build from an iterator of byte slices or string-like items, truncating each at first NUL
    /// and `width` bytes.
    #[must_use]
    pub fn from_bytes_iter<I, B>(width: u16, items: I) -> Self
    where
        I: IntoIterator<Item = B>,
        B: AsRef<[u8]>,
    {
        let iter = items.into_iter();
        let (lower, _) = iter.size_hint();
        let mut col = Self::with_capacity(width, lower);
        for item in iter {
            col.push_bytes(item.as_ref());
        }
        col
    }

    #[inline]
    #[must_use]
    pub const fn width(&self) -> u16 {
        self.width
    }

    /// Construct a `Fixed` inline `FixedStrColumn` directly from pre-populated fixed-stride bytes
    /// and per-row lengths (`width <= FIXED_STR_INLINE_MAX_WIDTH`, `bytes.len() == lens.len() * width`).
    #[must_use]
    pub(crate) fn from_fixed_raw_parts(width: u16, bytes: Vec<u8>, lens: Vec<u8>) -> Self {
        let w = width.clamp(1, FIXED_STR_INLINE_MAX_WIDTH);
        assert_eq!(
            bytes.len(),
            lens.len().saturating_mul(usize::from(w)),
            "FixedStrColumn::from_fixed_raw_parts buffer size mismatch"
        );
        Self {
            width: w,
            storage: FixedStrStorage::Fixed { bytes, lens },
        }
    }

    /// Direct read-only view of the inline fixed-stride buffer when `width <= 32`.
    #[inline]
    #[must_use]
    pub(crate) fn fixed_raw_parts(&self) -> Option<(usize, &[u8], &[u8])> {
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                Some((usize::from(self.width), bytes.as_slice(), lens.as_slice()))
            }
            FixedStrStorage::Arena { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.storage {
            FixedStrStorage::Fixed { lens, .. } => lens.len(),
            FixedStrStorage::Arena { spans, .. } => spans.len(),
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[must_use]
    pub fn get_bytes(&self, row: usize) -> Option<&[u8]> {
        if row >= self.len() {
            return None;
        }
        Some(self.bytes_at(row))
    }

    #[inline]
    #[must_use]
    pub fn bytes_at(&self, row: usize) -> &[u8] {
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let len = usize::from(lens[row]);
                let start = row * stride;
                &bytes[start..start + len]
            }
            FixedStrStorage::Arena { spans, bytes, .. } => {
                let (off, len) = unpack_arena_span(spans[row]);
                if len == 0 {
                    &[]
                } else {
                    &bytes[off..off + len]
                }
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn row_len(&self, row: usize) -> usize {
        match &self.storage {
            FixedStrStorage::Fixed { lens, .. } => usize::from(lens[row]),
            FixedStrStorage::Arena { spans, .. } => (spans[row] >> 48) as usize,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_row_empty(&self, row: usize) -> bool {
        self.row_len(row) == 0
    }

    #[inline]
    #[must_use]
    pub fn as_str_at(&self, row: usize) -> Option<&str> {
        std::str::from_utf8(self.bytes_at(row)).ok()
    }

    #[inline]
    #[must_use]
    pub fn to_string_lossy_at(&self, row: usize) -> Cow<'_, str> {
        String::from_utf8_lossy(self.bytes_at(row))
    }

    #[inline]
    #[must_use]
    pub fn max_byte_len(&self) -> usize {
        match &self.storage {
            FixedStrStorage::Fixed { lens, .. } => {
                lens.iter().copied().max().map_or(0, usize::from)
            }
            FixedStrStorage::Arena { spans, .. } => {
                spans.iter().map(|&s| (s >> 48) as usize).max().unwrap_or(0)
            }
        }
    }

    #[inline]
    pub fn iter(&self) -> FixedStrIter<'_> {
        FixedStrIter {
            col: self,
            index: 0,
            end: self.len(),
        }
    }

    /// Append one row, cutting at the first NUL byte and truncating to `self.width`.
    #[inline]
    pub fn push_bytes(&mut self, raw: &[u8]) {
        let clipped = clip_stata_str_bytes(raw, usize::from(self.width));
        self.push_clipped_bytes(clipped);
    }

    /// Append one row already verified NUL-free and `len <= self.width`.
    #[inline]
    pub fn push_clipped_bytes(&mut self, clipped: &[u8]) {
        debug_assert!(clipped.len() <= usize::from(self.width));
        debug_assert!(!clipped.contains(&0));
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let start = bytes.len();
                bytes.resize(start + stride, 0);
                bytes[start..start + clipped.len()].copy_from_slice(clipped);
                lens.push(clipped.len() as u8);
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                if clipped.is_empty() {
                    spans.push(0);
                } else {
                    let off = bytes.len();
                    bytes.extend_from_slice(clipped);
                    spans.push(pack_arena_span(off, clipped.len()));
                    *live_bytes += clipped.len();
                }
            }
        }
    }

    /// Overwrite row `row`, cutting at first NUL and truncating to `self.width`.
    #[inline]
    pub fn set_bytes(&mut self, row: usize, raw: &[u8]) {
        let clipped = clip_stata_str_bytes(raw, usize::from(self.width));
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let start = row * stride;
                bytes[start..start + clipped.len()].copy_from_slice(clipped);
                lens[row] = clipped.len() as u8;
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                let (old_off, old_len) = unpack_arena_span(spans[row]);
                let new_len = clipped.len();
                *live_bytes = live_bytes.saturating_sub(old_len).saturating_add(new_len);
                if new_len == 0 {
                    spans[row] = 0;
                } else if new_len <= old_len && old_len > 0 {
                    bytes[old_off..old_off + new_len].copy_from_slice(clipped);
                    spans[row] = pack_arena_span(old_off, new_len);
                } else {
                    let new_off = bytes.len();
                    bytes.extend_from_slice(clipped);
                    spans[row] = pack_arena_span(new_off, new_len);
                }
                if bytes.len() > 65_536 && bytes.len() > (*live_bytes).saturating_mul(2) {
                    compact_arena(spans, bytes, live_bytes);
                }
            }
        }
    }

    pub fn extend_empty(&mut self, additional: usize) {
        if additional == 0 {
            return;
        }
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let extra_bytes = additional
                    .checked_mul(usize::from(self.width))
                    .expect("fixed str buffer size overflow");
                bytes.resize(bytes.len() + extra_bytes, 0);
                lens.resize(lens.len() + additional, 0);
            }
            FixedStrStorage::Arena { spans, .. } => {
                spans.resize(spans.len() + additional, 0);
            }
        }
    }

    pub fn extend_from_column(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        let max_w = usize::from(self.width);
        match (&mut self.storage, &other.storage) {
            (
                FixedStrStorage::Fixed { bytes, lens },
                FixedStrStorage::Fixed {
                    bytes: ob,
                    lens: ol,
                },
            ) if self.width == other.width => {
                bytes.extend_from_slice(ob);
                lens.extend_from_slice(ol);
            }
            (
                FixedStrStorage::Fixed { bytes, lens },
                FixedStrStorage::Fixed {
                    bytes: ob,
                    lens: ol,
                },
            ) if self.width > other.width => {
                let dst_stride = usize::from(self.width);
                let src_stride = usize::from(other.width);
                let n = ol.len();
                let old_bytes_len = bytes.len();
                bytes.resize(old_bytes_len + n * dst_stride, 0);
                lens.extend_from_slice(ol);
                for (i, &len_u8) in ol.iter().enumerate() {
                    let len = usize::from(len_u8);
                    if len > 0 {
                        let s = i * src_stride;
                        let d = old_bytes_len + i * dst_stride;
                        bytes[d..d + len].copy_from_slice(&ob[s..s + len]);
                    }
                }
            }
            (
                FixedStrStorage::Arena {
                    spans,
                    bytes,
                    live_bytes,
                },
                FixedStrStorage::Arena {
                    spans: ospans,
                    bytes: obytes,
                    live_bytes: olive,
                },
            ) if self.width >= other.width && obytes.len() == *olive => {
                let base = bytes.len();
                bytes.extend_from_slice(obytes);
                spans.reserve(ospans.len());
                for &sp in ospans {
                    let (off, len) = unpack_arena_span(sp);
                    if len == 0 {
                        spans.push(0);
                    } else {
                        spans.push(pack_arena_span(base + off, len));
                    }
                }
                *live_bytes += *olive;
            }
            (
                FixedStrStorage::Arena {
                    spans,
                    bytes,
                    live_bytes,
                },
                _,
            ) if self.width >= other.width => {
                spans.reserve(other.len());
                bytes.reserve(other.live_byte_len());
                for row_bytes in other.iter() {
                    if row_bytes.is_empty() {
                        spans.push(0);
                    } else {
                        let off = bytes.len();
                        bytes.extend_from_slice(row_bytes);
                        spans.push(pack_arena_span(off, row_bytes.len()));
                        *live_bytes += row_bytes.len();
                    }
                }
            }
            _ => {
                let n = other.len();
                match &mut self.storage {
                    FixedStrStorage::Fixed { bytes, lens } => {
                        bytes.reserve(n * max_w);
                        lens.reserve(n);
                    }
                    FixedStrStorage::Arena { spans, .. } => {
                        spans.reserve(n);
                    }
                }
                for row_bytes in other.iter() {
                    let clipped = if row_bytes.len() > max_w {
                        &row_bytes[..max_w]
                    } else {
                        row_bytes
                    };
                    self.push_clipped_bytes(clipped);
                }
            }
        }
    }

    pub fn retain_by_mask(&mut self, keep: &[bool]) {
        let n = self.len();
        debug_assert_eq!(keep.len(), n);
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let mut write = 0usize;
                for (read, &keep_row) in keep.iter().enumerate() {
                    if keep_row {
                        if write != read {
                            let src = read * stride;
                            let dst = write * stride;
                            let (left, right) = bytes.split_at_mut(src);
                            left[dst..dst + stride].copy_from_slice(&right[..stride]);
                            lens[write] = lens[read];
                        }
                        write += 1;
                    }
                }
                bytes.truncate(write * stride);
                lens.truncate(write);
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                let mut kept_rows = 0usize;
                let mut total_bytes = 0usize;
                for (&span, &keep_row) in spans.iter().zip(keep.iter()) {
                    if keep_row {
                        kept_rows += 1;
                        total_bytes += (span >> 48) as usize;
                    }
                }
                let mut new_spans = Vec::with_capacity(kept_rows);
                let mut new_bytes = Vec::with_capacity(total_bytes);
                for (&span, &keep_row) in spans.iter().zip(keep.iter()) {
                    if keep_row {
                        let (off, len) = unpack_arena_span(span);
                        if len == 0 {
                            new_spans.push(0);
                        } else {
                            let new_off = new_bytes.len();
                            new_bytes.extend_from_slice(&bytes[off..off + len]);
                            new_spans.push(pack_arena_span(new_off, len));
                        }
                    }
                }
                *spans = new_spans;
                *bytes = new_bytes;
                *live_bytes = total_bytes;
            }
        }
    }

    /// Branchless in-place compaction by strictly ascending `kept` row indices (`kept[i] >= i`).
    pub(crate) fn retain_by_indices_in_place(&mut self, kept: &[u32]) {
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                dispatch_fixed_stride!(stride, retain_fixed_in_place_const, bytes, lens, kept);
                bytes.truncate(kept.len() * stride);
                lens.truncate(kept.len());
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                let mut total_bytes = 0usize;
                for &idx in kept {
                    total_bytes += (spans[idx as usize] >> 48) as usize;
                }
                let mut new_spans = Vec::with_capacity(kept.len());
                let mut new_bytes = Vec::with_capacity(total_bytes);
                for &idx in kept {
                    let (off, len) = unpack_arena_span(spans[idx as usize]);
                    if len == 0 {
                        new_spans.push(0);
                    } else {
                        let new_off = new_bytes.len();
                        new_bytes.extend_from_slice(&bytes[off..off + len]);
                        new_spans.push(pack_arena_span(new_off, len));
                    }
                }
                *spans = new_spans;
                *bytes = new_bytes;
                *live_bytes = total_bytes;
            }
        }
    }

    /// CoW filtered copy by `kept` row indices (avoids cloning the full column before filtering).
    #[must_use]
    pub(crate) fn retained_copy_by_indices(&self, kept: &[u32]) -> Self {
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let out_bytes =
                    dispatch_fixed_stride!(stride, gather_fixed_u32_const, bytes.as_slice(), kept);
                let out_lens: Vec<u8> = kept.iter().map(|&idx| lens[idx as usize]).collect();
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Fixed {
                        bytes: out_bytes,
                        lens: out_lens,
                    },
                }
            }
            FixedStrStorage::Arena { spans, bytes, .. } => {
                let mut total_bytes = 0usize;
                for &idx in kept {
                    total_bytes += (spans[idx as usize] >> 48) as usize;
                }
                let mut out_spans = Vec::with_capacity(kept.len());
                let mut out_bytes = Vec::with_capacity(total_bytes);
                for &idx in kept {
                    let (off, len) = unpack_arena_span(spans[idx as usize]);
                    if len == 0 {
                        out_spans.push(0);
                    } else {
                        let new_off = out_bytes.len();
                        out_bytes.extend_from_slice(&bytes[off..off + len]);
                        out_spans.push(pack_arena_span(new_off, len));
                    }
                }
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Arena {
                        spans: out_spans,
                        bytes: out_bytes,
                        live_bytes: total_bytes,
                    },
                }
            }
        }
    }

    /// Fused CoW filtered copy by boolean `keep` mask (avoids cloning dropped rows when
    /// `n_obs > u32::MAX`).
    #[must_use]
    pub(crate) fn retained_copy_by_mask(&self, keep: &[bool]) -> Self {
        debug_assert_eq!(keep.len(), self.len());
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let kept_count: usize = keep.iter().map(|&b| usize::from(b)).sum();
                let mut out_bytes = Vec::with_capacity(kept_count.saturating_mul(stride));
                let mut out_lens = Vec::with_capacity(kept_count);
                for ((chunk, &len), &k) in
                    bytes.chunks_exact(stride).zip(lens.iter()).zip(keep.iter())
                {
                    if k {
                        out_bytes.extend_from_slice(chunk);
                        out_lens.push(len);
                    }
                }
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Fixed {
                        bytes: out_bytes,
                        lens: out_lens,
                    },
                }
            }
            FixedStrStorage::Arena { spans, bytes, .. } => {
                let mut kept_rows = 0usize;
                let mut total_bytes = 0usize;
                for (&sp, &k) in spans.iter().zip(keep.iter()) {
                    if k {
                        kept_rows += 1;
                        total_bytes += (sp >> 48) as usize;
                    }
                }
                let mut out_spans = Vec::with_capacity(kept_rows);
                let mut out_bytes = Vec::with_capacity(total_bytes);
                for (&sp, &k) in spans.iter().zip(keep.iter()) {
                    if k {
                        let (off, len) = unpack_arena_span(sp);
                        if len == 0 {
                            out_spans.push(0);
                        } else {
                            let new_off = out_bytes.len();
                            out_bytes.extend_from_slice(&bytes[off..off + len]);
                            out_spans.push(pack_arena_span(new_off, len));
                        }
                    }
                }
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Arena {
                        spans: out_spans,
                        bytes: out_bytes,
                        live_bytes: total_bytes,
                    },
                }
            }
        }
    }

    /// Build a freshly gathered copy for arbitrary row indices `perm` (supports duplicates and
    /// subsets; every output row owns its own span).
    #[must_use]
    pub fn gather(&self, perm: &[usize]) -> Self {
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let out_bytes = dispatch_fixed_stride!(
                    stride,
                    gather_fixed_usize_const,
                    bytes.as_slice(),
                    perm
                );
                let out_lens: Vec<u8> = perm.iter().map(|&src_row| lens[src_row]).collect();
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Fixed {
                        bytes: out_bytes,
                        lens: out_lens,
                    },
                }
            }
            FixedStrStorage::Arena { spans, bytes, .. } => {
                let mut out_spans = Vec::with_capacity(perm.len());
                let mut total_bytes = 0usize;
                for &src_row in perm {
                    total_bytes += (spans[src_row] >> 48) as usize;
                }
                let mut out_bytes = Vec::with_capacity(total_bytes);
                for &src_row in perm {
                    let (off, len) = unpack_arena_span(spans[src_row]);
                    if len == 0 {
                        out_spans.push(0);
                    } else {
                        let new_off = out_bytes.len();
                        out_bytes.extend_from_slice(&bytes[off..off + len]);
                        out_spans.push(pack_arena_span(new_off, len));
                    }
                }
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Arena {
                        spans: out_spans,
                        bytes: out_bytes,
                        live_bytes: total_bytes,
                    },
                }
            }
        }
    }

    /// Gather `[0..self.len(), extra_rows...]` with a fast `memcpy` prefix for original rows.
    #[must_use]
    pub(crate) fn gather_with_identity_prefix(&self, extra_rows: &[usize]) -> Self {
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let total = lens.len() + extra_rows.len();
                let out_bytes = dispatch_fixed_stride!(
                    stride,
                    gather_fixed_identity_prefix_const,
                    bytes.as_slice(),
                    extra_rows
                );
                let mut out_lens = Vec::with_capacity(total);
                out_lens.extend_from_slice(lens);
                out_lens.extend(extra_rows.iter().map(|&src_row| lens[src_row]));
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Fixed {
                        bytes: out_bytes,
                        lens: out_lens,
                    },
                }
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                let total_rows = spans.len() + extra_rows.len();
                let mut extra_bytes = 0usize;
                for &src_row in extra_rows {
                    extra_bytes += (spans[src_row] >> 48) as usize;
                }
                let total_bytes = *live_bytes + extra_bytes;
                let mut out_spans = Vec::with_capacity(total_rows);
                let mut out_bytes = Vec::with_capacity(total_bytes);
                if bytes.len() == *live_bytes {
                    out_bytes.extend_from_slice(bytes);
                    out_spans.extend_from_slice(spans);
                } else {
                    for &sp in spans {
                        let (off, len) = unpack_arena_span(sp);
                        if len == 0 {
                            out_spans.push(0);
                        } else {
                            let new_off = out_bytes.len();
                            out_bytes.extend_from_slice(&bytes[off..off + len]);
                            out_spans.push(pack_arena_span(new_off, len));
                        }
                    }
                }
                for &src_row in extra_rows {
                    let (off, len) = unpack_arena_span(spans[src_row]);
                    if len == 0 {
                        out_spans.push(0);
                    } else {
                        let new_off = out_bytes.len();
                        out_bytes.extend_from_slice(&bytes[off..off + len]);
                        out_spans.push(pack_arena_span(new_off, len));
                    }
                }
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Arena {
                        spans: out_spans,
                        bytes: out_bytes,
                        live_bytes: total_bytes,
                    },
                }
            }
        }
    }

    /// Expand `[0..n]` in place by appending `k` copies of every row without an index vector.
    pub(crate) fn expand_uniform_copies_in_place(&mut self, k: usize) {
        if k == 0 || self.is_empty() {
            return;
        }
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let n = lens.len();
                dispatch_fixed_stride!(stride, expand_fixed_uniform_in_place_const, bytes, k);
                lens.reserve_exact(n.saturating_mul(k));
                match k {
                    1 => lens.extend_from_within(..n),
                    2 => {
                        for i in 0..n {
                            let l = lens[i];
                            lens.push(l);
                            lens.push(l);
                        }
                    }
                    _ => {
                        for i in 0..n {
                            let l = lens[i];
                            lens.extend(std::iter::repeat_n(l, k));
                        }
                    }
                }
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                let n = spans.len();
                let extra_rows = n.checked_mul(k).expect("expanded arena rows overflow");
                let extra_bytes = live_bytes
                    .checked_mul(k)
                    .expect("expanded arena bytes overflow");
                spans.reserve_exact(extra_rows);
                bytes.reserve_exact(extra_bytes);
                for i in 0..n {
                    let (off, len) = unpack_arena_span(spans[i]);
                    if len == 0 {
                        spans.extend(std::iter::repeat_n(0u64, k));
                    } else {
                        for _ in 0..k {
                            let new_off = bytes.len();
                            bytes.extend_from_within(off..off + len);
                            spans.push(pack_arena_span(new_off, len));
                        }
                    }
                }
                *live_bytes += extra_bytes;
            }
        }
    }

    /// Expand `[0..n]` by appending `k` copies of every row without an index vector.
    #[must_use]
    pub(crate) fn expand_uniform_copies(&self, k: usize) -> Self {
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let total = lens.len().saturating_mul(k + 1);
                let out_bytes =
                    dispatch_fixed_stride!(stride, expand_fixed_uniform_const, bytes.as_slice(), k);
                let mut out_lens = Vec::with_capacity(total);
                out_lens.extend_from_slice(lens);
                match k {
                    0 => {}
                    1 => out_lens.extend_from_slice(lens),
                    2 => {
                        for &l in lens {
                            out_lens.push(l);
                            out_lens.push(l);
                        }
                    }
                    _ => {
                        for &l in lens {
                            out_lens.extend(std::iter::repeat_n(l, k));
                        }
                    }
                }
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Fixed {
                        bytes: out_bytes,
                        lens: out_lens,
                    },
                }
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                let total_rows = spans.len().saturating_mul(k + 1);
                let total_bytes = live_bytes.saturating_mul(k + 1);
                let mut out_spans = Vec::with_capacity(total_rows);
                let mut out_bytes = Vec::with_capacity(total_bytes);
                if bytes.len() == *live_bytes {
                    out_bytes.extend_from_slice(bytes);
                    out_spans.extend_from_slice(spans);
                } else {
                    for &sp in spans {
                        let (off, len) = unpack_arena_span(sp);
                        if len == 0 {
                            out_spans.push(0);
                        } else {
                            let new_off = out_bytes.len();
                            out_bytes.extend_from_slice(&bytes[off..off + len]);
                            out_spans.push(pack_arena_span(new_off, len));
                        }
                    }
                }
                for &sp in spans {
                    let (off, len) = unpack_arena_span(sp);
                    if len == 0 {
                        out_spans.extend(std::iter::repeat_n(0u64, k));
                    } else {
                        let slice = &bytes[off..off + len];
                        for _ in 0..k {
                            let new_off = out_bytes.len();
                            out_bytes.extend_from_slice(slice);
                            out_spans.push(pack_arena_span(new_off, len));
                        }
                    }
                }
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Arena {
                        spans: out_spans,
                        bytes: out_bytes,
                        live_bytes: total_bytes,
                    },
                }
            }
        }
    }

    /// Permute this column in place for a bijection `perm` on `0..self.len()`.
    ///
    /// In `Arena` mode this permutes ONLY the 8-byte `spans` array without copying string bytes.
    /// `scratch` may hold anything.
    pub fn permute_bijection(&mut self, perm: &[usize], scratch: &mut Vec<u8>) {
        debug_assert_eq!(perm.len(), self.len());
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                dispatch_fixed_stride!(stride, permute_fixed_by_copy, bytes, perm, scratch);
                permute_by_copy(lens, perm, scratch);
            }
            FixedStrStorage::Arena { spans, .. } => {
                let next_spans: Vec<u64> = perm.iter().map(|&src_row| spans[src_row]).collect();
                *spans = next_spans;
            }
        }
    }

    /// Permute this column in place using a precomputed 2-pass L2-blocked bijection schedule.
    /// `scratch` may hold anything.
    pub(crate) fn permute_bijection_l2(
        &mut self,
        plan: &super::sort_group::L2PermPlan,
        scratch: &mut Vec<u8>,
    ) {
        match &mut self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                dispatch_fixed_stride!(stride, permute_fixed_l2, bytes, plan, scratch);
                plan.permute_slice_in_place(lens, scratch);
            }
            FixedStrStorage::Arena { spans, .. } => {
                let mut tmp_spans = Vec::new();
                plan.permute_slice_in_place(spans, &mut tmp_spans);
            }
        }
    }

    /// Build a freshly permuted copy using a precomputed 2-pass L2-blocked bijection schedule.
    #[must_use]
    pub(crate) fn gather_bijection_l2(&self, plan: &super::sort_group::L2PermPlan) -> Self {
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                let stride = usize::from(self.width);
                let out_bytes = dispatch_fixed_stride!(stride, permute_fixed_l2_copy, bytes, plan);
                let out_lens = plan.permute_slice_copy(lens);
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Fixed {
                        bytes: out_bytes,
                        lens: out_lens,
                    },
                }
            }
            FixedStrStorage::Arena {
                spans,
                bytes,
                live_bytes,
            } => {
                // `plan` is a bijection on `0..self.len()`, so permuting `spans` over a cloned
                // arena buffer preserves exact per-row disjoint span ownership and `live_bytes`.
                let out_spans = plan.permute_slice_copy(spans);
                Self {
                    width: self.width,
                    storage: FixedStrStorage::Arena {
                        spans: out_spans,
                        bytes: bytes.clone(),
                        live_bytes: *live_bytes,
                    },
                }
            }
        }
    }

    /// Produce a new `FixedStrColumn` with width `new_width`, truncating any longer strings to
    /// `new_width` bytes (or widening losslessly when `new_width >= self.width`).
    #[must_use]
    pub fn recast_width(&self, new_width: u16) -> Self {
        let new_width = new_width.clamp(1, MAX_FIXED_STR_WIDTH);
        if new_width == self.width {
            return self.clone();
        }
        let mut out = Self::with_capacity(new_width, self.len());
        let max_b = usize::from(new_width);
        for row_bytes in self.iter() {
            let take = row_bytes.len().min(max_b);
            out.push_clipped_bytes(&row_bytes[..take]);
        }
        out
    }

    pub fn validate(&self) -> Result<(), SessionError> {
        if !(1..=MAX_FIXED_STR_WIDTH).contains(&self.width) {
            return Err(SessionError::runtime(
                198,
                format!(
                    "str width {} outside Stata range 1..={MAX_FIXED_STR_WIDTH}",
                    self.width
                ),
            ));
        }
        let max_bytes = usize::from(self.width);
        match &self.storage {
            FixedStrStorage::Fixed { bytes, lens } => {
                if bytes.len() != lens.len().saturating_mul(max_bytes) {
                    return Err(SessionError::runtime(
                        198,
                        format!(
                            "str{} internal buffer length mismatch ({} != {} * {})",
                            self.width,
                            bytes.len(),
                            lens.len(),
                            max_bytes
                        ),
                    ));
                }
                if !dispatch_fixed_stride!(max_bytes, any_bad_text, bytes, lens) {
                    return Ok(());
                }
                for (row, &len) in lens.iter().enumerate() {
                    let len = usize::from(len);
                    if len > max_bytes {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "str{} value at row {row} has {len} bytes exceeding width {}",
                                self.width, self.width
                            ),
                        ));
                    }
                    let start = row * max_bytes;
                    if bytes[start..start + len].contains(&0) {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "str{} value at row {row} contains embedded NUL byte",
                                self.width
                            ),
                        ));
                    }
                }
            }
            FixedStrStorage::Arena { spans, bytes, .. } => {
                let any_zero = bytes.contains(&0);
                for (row, &span) in spans.iter().enumerate() {
                    let (off, len) = unpack_arena_span(span);
                    if len > max_bytes {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "str{} value at row {row} has {len} bytes exceeding width {}",
                                self.width, self.width
                            ),
                        ));
                    }
                    if off.checked_add(len).is_none_or(|end| end > bytes.len()) {
                        return Err(SessionError::runtime(
                            198,
                            format!("str{} value at row {row} span out of bounds", self.width),
                        ));
                    }
                    if any_zero && bytes[off..off + len].contains(&0) {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "str{} value at row {row} contains embedded NUL byte",
                                self.width
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

impl PartialEq for FixedStrColumn {
    fn eq(&self, other: &Self) -> bool {
        if self.width != other.width || self.len() != other.len() {
            return false;
        }
        (0..self.len()).all(|row| self.bytes_at(row) == other.bytes_at(row))
    }
}

impl Eq for FixedStrColumn {}

pub struct FixedStrIter<'a> {
    col: &'a FixedStrColumn,
    index: usize,
    end: usize,
}

impl<'a> Iterator for FixedStrIter<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.end {
            return None;
        }
        let item = self.col.bytes_at(self.index);
        self.index += 1;
        Some(item)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.end - self.index;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for FixedStrIter<'_> {}

#[derive(Serialize, Deserialize)]
struct FixedStrColumnSerde {
    width: u16,
    lens: Vec<u16>,
    bytes: Vec<u8>,
}

impl Serialize for FixedStrColumn {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let n = self.len();
        let mut lens = Vec::with_capacity(n);
        let mut total = 0usize;
        for row in 0..n {
            let l = self.row_len(row);
            lens.push(l as u16);
            total += l;
        }
        let mut bytes = Vec::with_capacity(total);
        for row_bytes in self.iter() {
            bytes.extend_from_slice(row_bytes);
        }
        FixedStrColumnSerde {
            width: self.width,
            lens,
            bytes,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for FixedStrColumn {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = FixedStrColumnSerde::deserialize(deserializer)?;
        if !(1..=MAX_FIXED_STR_WIDTH).contains(&raw.width) {
            return Err(serde::de::Error::custom(format!(
                "FixedStrColumn width {} outside 1..={MAX_FIXED_STR_WIDTH}",
                raw.width
            )));
        }
        if raw.bytes.contains(&0) {
            return Err(serde::de::Error::custom(
                "FixedStrColumn bytes cannot contain embedded NUL",
            ));
        }
        let expected = raw
            .lens
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(usize::from(l)))
            .ok_or_else(|| serde::de::Error::custom("FixedStrColumn total byte length overflow"))?;
        if expected != raw.bytes.len() {
            return Err(serde::de::Error::custom(format!(
                "FixedStrColumn byte length mismatch ({} != {expected})",
                raw.bytes.len()
            )));
        }
        if raw.width <= FIXED_STR_INLINE_MAX_WIDTH {
            let stride = usize::from(raw.width);
            let total_buf =
                raw.lens.len().checked_mul(stride).ok_or_else(|| {
                    serde::de::Error::custom("FixedStrColumn buffer size overflow")
                })?;
            let mut buf = vec![0u8; total_buf];
            let mut lens = Vec::with_capacity(raw.lens.len());
            let mut cursor = 0usize;
            for (row, &l) in raw.lens.iter().enumerate() {
                let len = usize::from(l);
                if len > stride {
                    return Err(serde::de::Error::custom(format!(
                        "FixedStrColumn row {row} length {len} exceeds width {}",
                        raw.width
                    )));
                }
                let dst = row * stride;
                buf[dst..dst + len].copy_from_slice(&raw.bytes[cursor..cursor + len]);
                lens.push(len as u8);
                cursor += len;
            }
            Ok(Self {
                width: raw.width,
                storage: FixedStrStorage::Fixed { bytes: buf, lens },
            })
        } else {
            let mut spans = Vec::with_capacity(raw.lens.len());
            let mut cursor = 0usize;
            for (row, &l) in raw.lens.iter().enumerate() {
                let len = usize::from(l);
                if len > usize::from(raw.width) {
                    return Err(serde::de::Error::custom(format!(
                        "FixedStrColumn row {row} length {len} exceeds width {}",
                        raw.width
                    )));
                }
                if len == 0 {
                    spans.push(0);
                } else {
                    spans.push(pack_arena_span(cursor, len));
                    cursor += len;
                }
            }
            Ok(Self {
                width: raw.width,
                storage: FixedStrStorage::Arena {
                    spans,
                    bytes: raw.bytes,
                    live_bytes: expected,
                },
            })
        }
    }
}

/// Long-string (`strL`) payload distinguishing UTF-8 text from raw binary blobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum StrLValue {
    Text(String),
    Binary(Vec<u8>),
}

impl StrLValue {
    /// The value of a text, which is binary if it holds a zero byte.
    #[must_use]
    pub fn of_text(text: String) -> Self {
        if text.as_bytes().contains(&0) {
            Self::Binary(text.into_bytes())
        } else {
            Self::Text(text)
        }
    }

    /// The value of the bytes of a text, which is binary with a zero byte or invalid UTF-8.
    #[must_use]
    pub fn of_bytes(bytes: &[u8]) -> Self {
        match std::str::from_utf8(bytes) {
            Ok(text) => Self::of_text(text.to_string()),
            Err(_) => Self::Binary(bytes.to_vec()),
        }
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Text(s) => s.as_bytes(),
            Self::Binary(b) => b.as_slice(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_bytes().is_empty()
    }

    #[must_use]
    pub const fn is_binary(&self) -> bool {
        matches!(self, Self::Binary(_))
    }
}

/// Stata's maximum `strL` length in bytes.
const STRL_MAX_BYTES: f64 = 2_000_000_000.0;

/// Unified dynamically-typed Stata cell/expression value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum StataValue {
    Numeric(StataNum),
    Str(String),
    StrBytes(Vec<u8>),
    StrL(StrLValue),
}

impl StataValue {
    #[must_use]
    pub const fn is_numeric(&self) -> bool {
        matches!(self, Self::Numeric(_))
    }

    #[must_use]
    pub const fn is_string(&self) -> bool {
        matches!(self, Self::Str(_) | Self::StrBytes(_) | Self::StrL(_))
    }

    #[must_use]
    pub fn is_missing(&self) -> bool {
        match self {
            Self::Numeric(n) => n.is_missing(),
            Self::Str(s) => s.is_empty(),
            Self::StrBytes(b) => b.is_empty(),
            Self::StrL(v) => v.is_empty(),
        }
    }

    #[must_use]
    pub fn as_bytes_if_string(&self) -> Option<&[u8]> {
        match self {
            Self::Numeric(_) => None,
            Self::Str(s) => Some(s.as_bytes()),
            Self::StrBytes(b) => Some(b.as_slice()),
            Self::StrL(v) => Some(v.as_bytes()),
        }
    }

    pub fn as_num(&self) -> Result<StataNum, SessionError> {
        match self {
            Self::Numeric(n) => Ok(*n),
            Self::Str(_) | Self::StrBytes(_) | Self::StrL(_) => {
                Err(SessionError::type_mismatch("type mismatch"))
            }
        }
    }

    /// Stata `+`: numeric addition with missing propagation, or string concatenation.
    /// Mixed string/numeric returns `_rc = 109` (`type mismatch`).
    pub fn add_stata(&self, rhs: &Self) -> Result<Self, SessionError> {
        match (self, rhs) {
            (Self::Numeric(a), Self::Numeric(b)) => Ok(Self::Numeric(a.add_stata(*b))),
            (Self::Str(a), Self::Str(b)) => Ok(Self::Str(format!("{a}{b}"))),
            (Self::Str(a), Self::StrL(StrLValue::Text(b)))
            | (Self::StrL(StrLValue::Text(a)), Self::Str(b)) => {
                Ok(Self::StrL(StrLValue::Text(format!("{a}{b}"))))
            }
            (Self::StrL(StrLValue::Text(a)), Self::StrL(StrLValue::Text(b))) => {
                Ok(Self::StrL(StrLValue::Text(format!("{a}{b}"))))
            }
            (a, b) if a.is_string() && b.is_string() => {
                let mut joined = a.as_bytes_if_string().unwrap_or_default().to_vec();
                joined.extend_from_slice(b.as_bytes_if_string().unwrap_or_default());
                if joined.contains(&0) {
                    Ok(Self::StrL(StrLValue::Binary(joined)))
                } else {
                    match String::from_utf8(joined) {
                        Ok(s) => Ok(Self::Str(s)),
                        Err(e) => Ok(Self::StrBytes(e.into_bytes())),
                    }
                }
            }
            _ => Err(SessionError::type_mismatch("type mismatch")),
        }
    }

    pub fn sub_stata(&self, rhs: &Self) -> Result<Self, SessionError> {
        Ok(Self::Numeric(self.as_num()?.sub_stata(rhs.as_num()?)))
    }

    /// `a * b`; a number times a string (either order) repeats the string `floor(n)` times, and
    /// a non-positive or missing count gives "" (black-box Stata 19.5; string * string is
    /// r(109)).
    pub fn mul_stata(&self, rhs: &Self) -> Result<Self, SessionError> {
        let (count, text) = match (self, rhs) {
            (Self::Numeric(n), text) | (text, Self::Numeric(n)) if text.is_string() => (n, text),
            _ => return Ok(Self::Numeric(self.as_num()?.mul_stata(rhs.as_num()?))),
        };
        let count = match count {
            StataNum::Finite(v) if *v >= 1.0 => *v,
            _ => 0.0,
        };
        let len = text.as_bytes_if_string().map_or(0, <[u8]>::len);
        // Resource guard (not a Stata-observed rule): never build a string beyond Stata's 2e9-byte
        // strL limit; such a product keeps the generic type-mismatch error.
        if count * len as f64 > STRL_MAX_BYTES {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
        let count = count.floor() as usize;
        Ok(match text {
            Self::Str(s) => Self::Str(s.repeat(count)),
            Self::StrL(StrLValue::Text(s)) => Self::StrL(StrLValue::Text(s.repeat(count))),
            other => {
                let bytes = other.as_bytes_if_string().unwrap_or_default().repeat(count);
                if bytes.contains(&0) {
                    Self::StrL(StrLValue::Binary(bytes))
                } else {
                    match String::from_utf8(bytes) {
                        Ok(s) => Self::Str(s),
                        Err(e) => Self::StrBytes(e.into_bytes()),
                    }
                }
            }
        })
    }

    pub fn div_stata(&self, rhs: &Self) -> Result<Self, SessionError> {
        Ok(Self::Numeric(self.as_num()?.div_stata(rhs.as_num()?)))
    }

    pub fn pow_stata(&self, rhs: &Self) -> Result<Self, SessionError> {
        Ok(Self::Numeric(self.as_num()?.pow_stata(rhs.as_num()?)))
    }

    pub fn neg_stata(&self) -> Result<Self, SessionError> {
        Ok(Self::Numeric(self.as_num()?.neg_stata()))
    }

    /// Exact Stata ordering:
    /// - Numeric vs numeric: `finite < . < .a < .b < ... < .z`.
    /// - String vs string: lexicographic byte order (`""` precedes all non-empty strings).
    /// - Mixed string/numeric: returns `_rc = 109` (`type mismatch`).
    pub fn cmp_stata(&self, rhs: &Self) -> Result<Ordering, SessionError> {
        match (self, rhs) {
            (Self::Numeric(a), Self::Numeric(b)) => Ok(a.cmp_stata(*b)),
            (a, b) if a.is_string() && b.is_string() => {
                let ab = a.as_bytes_if_string().unwrap_or_default();
                let bb = b.as_bytes_if_string().unwrap_or_default();
                Ok(ab.cmp(bb))
            }
            _ => Err(SessionError::type_mismatch("type mismatch")),
        }
    }

    pub fn eq_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        Ok(StataNum::Finite(
            if self.cmp_stata(rhs)? == Ordering::Equal {
                1.0
            } else {
                0.0
            },
        ))
    }

    pub fn ne_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        Ok(StataNum::Finite(
            if self.cmp_stata(rhs)? != Ordering::Equal {
                1.0
            } else {
                0.0
            },
        ))
    }

    pub fn lt_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        Ok(StataNum::Finite(
            if self.cmp_stata(rhs)? == Ordering::Less {
                1.0
            } else {
                0.0
            },
        ))
    }

    pub fn le_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        Ok(StataNum::Finite(
            if self.cmp_stata(rhs)? != Ordering::Greater {
                1.0
            } else {
                0.0
            },
        ))
    }

    pub fn gt_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        Ok(StataNum::Finite(
            if self.cmp_stata(rhs)? == Ordering::Greater {
                1.0
            } else {
                0.0
            },
        ))
    }

    pub fn ge_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        Ok(StataNum::Finite(
            if self.cmp_stata(rhs)? != Ordering::Less {
                1.0
            } else {
                0.0
            },
        ))
    }

    pub fn and_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        let a = self.as_num()?.is_truthy();
        let b = rhs.as_num()?.is_truthy();
        Ok(StataNum::Finite(if a && b { 1.0 } else { 0.0 }))
    }

    pub fn or_stata(&self, rhs: &Self) -> Result<StataNum, SessionError> {
        let a = self.as_num()?.is_truthy();
        let b = rhs.as_num()?.is_truthy();
        Ok(StataNum::Finite(if a || b { 1.0 } else { 0.0 }))
    }

    pub fn not_stata(&self) -> Result<StataNum, SessionError> {
        let a = self.as_num()?.is_truthy();
        Ok(StataNum::Finite(if !a { 1.0 } else { 0.0 }))
    }
}

/// Typed columnar data buffer for a single `StataVariable`.
///
/// Numeric columns use packed native Stata sentinel encoding (1 / 2 / 4 / 4 / 8 B per cell) with
/// O(1) cached missingness hints; fixed-width `str#` columns use contiguous buffers (<= 2 heap
/// allocations regardless of observation count).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ColumnData {
    Byte(PackedCol<PackedByte>),
    Int(PackedCol<PackedInt>),
    Long(PackedCol<PackedLong>),
    Float(PackedCol<PackedFloat>),
    Double(PackedCol<PackedDouble>),
    Str(FixedStrColumn),
    StrL(Vec<StrLValue>),
}

impl ColumnData {
    #[must_use]
    pub fn empty_of_type(storage_type: StataStorageType, n_obs: usize) -> Self {
        match storage_type {
            StataStorageType::Byte => Self::Byte(PackedCol::filled_missing(n_obs)),
            StataStorageType::Int => Self::Int(PackedCol::filled_missing(n_obs)),
            StataStorageType::Long => Self::Long(PackedCol::filled_missing(n_obs)),
            StataStorageType::Float => Self::Float(PackedCol::filled_missing(n_obs)),
            StataStorageType::Double => Self::Double(PackedCol::filled_missing(n_obs)),
            StataStorageType::Str(width) => Self::Str(FixedStrColumn::empty(width, n_obs)),
            StataStorageType::StrL => Self::StrL(vec![StrLValue::Text(String::new()); n_obs]),
        }
    }

    /// Convenience constructor for UTF-8 or raw-byte fixed-width `str#` columns.
    #[must_use]
    pub fn fixed_strings<I, S>(width: u16, items: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<FixedStr>,
    {
        let iter = items.into_iter();
        let (lower, _) = iter.size_hint();
        let mut col = FixedStrColumn::with_capacity(width, lower);
        for item in iter {
            let fs = item.into();
            col.push_bytes(fs.as_bytes());
        }
        Self::Str(col)
    }

    /// Convenience constructor for a missing-free `Double` column from raw finite `f64`s.
    #[must_use]
    pub fn from_finite_doubles(values: impl IntoIterator<Item = f64>) -> Self {
        let iter = values.into_iter();
        let (lower, _) = iter.size_hint();
        let mut data = Vec::with_capacity(lower);
        let mut any_missing = false;
        for v in iter {
            let cell = PackedDouble::from_f64_lossy(v);
            any_missing |= cell.is_missing();
            data.push(cell);
        }
        Self::Double(PackedCol::from_vec_with_hint(data, Some(any_missing)))
    }

    /// Zero-copy `&[f64]` view if this is a `Double` column containing zero missing values.
    #[inline]
    #[must_use]
    pub fn as_finite_f64_slice(&self) -> Option<&[f64]> {
        match self {
            Self::Double(col) => col.as_finite_f64_slice(),
            _ => None,
        }
    }

    /// O(1) cached check for whether a numeric column contains any missing values (returns `None`
    /// if unknown or non-numeric).
    #[inline]
    #[must_use]
    pub fn known_num_has_missing(&self) -> Option<bool> {
        match self {
            Self::Byte(col) => col.known_has_missing(),
            Self::Int(col) => col.known_has_missing(),
            Self::Long(col) => col.known_has_missing(),
            Self::Float(col) => col.known_has_missing(),
            Self::Double(col) => col.known_has_missing(),
            Self::Str(_) | Self::StrL(_) => None,
        }
    }

    /// Whether a numeric column contains at least one missing cell (O(1) when cached).
    /// Returns `false` for non-numeric columns (callers inspect empty strings separately).
    #[inline]
    #[must_use]
    pub fn num_has_missing(&self) -> bool {
        match self {
            Self::Byte(col) => col.has_missing(),
            Self::Int(col) => col.has_missing(),
            Self::Long(col) => col.has_missing(),
            Self::Float(col) => col.has_missing(),
            Self::Double(col) => col.has_missing(),
            Self::Str(_) | Self::StrL(_) => false,
        }
    }

    /// Whether any cell in this column is missing (`.`..`.z` for numeric; `""` for string),
    /// without per-row `Cell` allocation.
    #[must_use]
    pub fn has_any_missing(&self) -> bool {
        match self {
            Self::Byte(col) => col.has_missing(),
            Self::Int(col) => col.has_missing(),
            Self::Long(col) => col.has_missing(),
            Self::Float(col) => col.has_missing(),
            Self::Double(col) => col.has_missing(),
            Self::Str(col) => col.has_empty(),
            Self::StrL(col) => col.iter().any(|c| c.as_bytes().is_empty()),
        }
    }

    /// A column for `texts`: `str#` for the longest one, but at least `least` bytes, or `strL` if
    /// one is too long for that or holds a zero byte, at which a `str#` would end.
    #[must_use]
    pub fn of_texts<T: AsRef<[u8]>>(texts: &[T], least: usize) -> Self {
        let longest = texts.iter().map(|t| t.as_ref().len()).max().unwrap_or(0);
        let width = longest.max(least).max(1);
        let fits = width <= usize::from(MAX_FIXED_STR_WIDTH);
        if fits && !texts.iter().any(|t| t.as_ref().contains(&0)) {
            return Self::Str(FixedStrColumn::from_bytes_iter(width as u16, texts));
        }
        let cells = texts.iter().map(|t| StrLValue::of_bytes(t.as_ref()));
        Self::StrL(cells.collect())
    }

    /// This column with every text that holds a zero byte as a binary value, or `None` if there is
    /// none to change.
    pub(crate) fn with_binary_texts(&self) -> Option<Self> {
        let Self::StrL(cells) = self else {
            return None;
        };
        let is_wrong = |c: &StrLValue| matches!(c, StrLValue::Text(s) if s.as_bytes().contains(&0));
        if !cells.iter().any(is_wrong) {
            return None;
        }
        let right = |c: &StrLValue| match c {
            StrLValue::Text(s) => StrLValue::of_text(s.clone()),
            StrLValue::Binary(_) => c.clone(),
        };
        Some(Self::StrL(cells.iter().map(right).collect()))
    }

    /// Validate that every cell satisfies Stata's storage bounds and payload invariants:
    /// - Numeric cells are either in exact Stata finite bounds or one of the 27 canonical native
    ///   missing sentinels.
    /// - `Str(col)` has `1 <= width <= 2045`, no embedded NULs, and `len <= width`.
    /// - `StrLValue::Text` values contain no embedded NUL bytes (binary payloads must use
    ///   `StrLValue::Binary`).
    pub fn validate(&self) -> Result<(), SessionError> {
        match self {
            Self::Byte(col) => col.validate()?,
            Self::Int(col) => col.validate()?,
            Self::Long(col) => col.validate()?,
            Self::Float(col) => col.validate()?,
            Self::Double(col) => col.validate()?,
            Self::Str(col) => col.validate()?,
            Self::StrL(col) => {
                for (row, cell) in col.iter().enumerate() {
                    if let StrLValue::Text(s) = cell
                        && s.as_bytes().contains(&0)
                    {
                        return Err(SessionError::runtime(
                            198,
                            format!(
                                "strL text value at row {row} contains embedded NUL byte (use StrLValue::Binary)"
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// How much memory the cells take.
    pub(crate) fn bytes(&self) -> usize {
        let each = match self {
            Self::Byte(_) => 1,
            Self::Int(_) => 2,
            Self::Long(_) | Self::Float(_) => 4,
            Self::Double(_) => 8,
            // At most: the texts themselves, and where each of them is.
            Self::Str(column) => usize::from(column.width()) + 8,
            Self::StrL(texts) => {
                let of_heap = 2 * size_of::<usize>();
                let sizes = texts.iter().map(|text| match text {
                    StrLValue::Text(text) => text.capacity(),
                    StrLValue::Binary(bytes) => bytes.capacity(),
                });
                return sizes.fold(0, |all, size| {
                    all.saturating_add(size)
                        .saturating_add(size_of::<StrLValue>() + of_heap)
                });
            }
        };
        self.len().saturating_mul(each)
    }

    #[must_use]
    pub fn storage_type(&self) -> StataStorageType {
        match self {
            Self::Byte(_) => StataStorageType::Byte,
            Self::Int(_) => StataStorageType::Int,
            Self::Long(_) => StataStorageType::Long,
            Self::Float(_) => StataStorageType::Float,
            Self::Double(_) => StataStorageType::Double,
            Self::Str(col) => StataStorageType::Str(col.width()),
            Self::StrL(_) => StataStorageType::StrL,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Byte(v) => v.len(),
            Self::Int(v) => v.len(),
            Self::Long(v) => v.len(),
            Self::Float(v) => v.len(),
            Self::Double(v) => v.len(),
            Self::Str(col) => col.len(),
            Self::StrL(v) => v.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn get(&self, row: usize) -> Option<StataValue> {
        match self {
            Self::Byte(v) => v.get(row).map(|c| StataValue::Numeric(c.to_stata_num())),
            Self::Int(v) => v.get(row).map(|c| StataValue::Numeric(c.to_stata_num())),
            Self::Long(v) => v.get(row).map(|c| StataValue::Numeric(c.to_stata_num())),
            Self::Float(v) => v.get(row).map(|c| StataValue::Numeric(c.to_stata_num())),
            Self::Double(v) => v.get(row).map(|c| StataValue::Numeric(c.to_stata_num())),
            Self::Str(col) => col.get_bytes(row).map(|b| match std::str::from_utf8(b) {
                Ok(valid) => StataValue::Str(valid.to_string()),
                Err(_) => StataValue::StrBytes(b.to_vec()),
            }),
            Self::StrL(v) => v.get(row).cloned().map(StataValue::StrL),
        }
    }

    #[inline]
    #[must_use]
    pub fn get_num(&self, row: usize) -> Option<StataNum> {
        match self {
            Self::Byte(v) => v.get(row).map(|c| c.to_stata_num()),
            Self::Int(v) => v.get(row).map(|c| c.to_stata_num()),
            Self::Long(v) => v.get(row).map(|c| c.to_stata_num()),
            Self::Float(v) => v.get(row).map(|c| c.to_stata_num()),
            Self::Double(v) => v.get(row).map(|c| c.to_stata_num()),
            Self::Str(_) | Self::StrL(_) => None,
        }
    }

    /// Compare two rows of this column directly using exact Stata order.
    #[inline]
    #[must_use]
    pub fn cmp_rows(&self, a: usize, b: usize) -> Ordering {
        match self {
            Self::Byte(v) => v[a].cmp_stata(v[b]),
            Self::Int(v) => v[a].cmp_stata(v[b]),
            Self::Long(v) => v[a].cmp_stata(v[b]),
            Self::Float(v) => v[a].cmp_stata(v[b]),
            Self::Double(v) => v[a].cmp_stata(v[b]),
            Self::Str(col) => col.bytes_at(a).cmp(col.bytes_at(b)),
            Self::StrL(v) => v[a].as_bytes().cmp(v[b].as_bytes()),
        }
    }

    /// Assign a `StataValue` into `row`, enforcing Stata storage coercion rules:
    /// - Numeric -> `byte`/`int`/`long`/`float`/`double` applies exact truncation/rounding and
    ///   overflow-to-missing `.`, preserving all 27 missing codes.
    /// - String -> `str#` truncates at `width` bytes per Stata `str#` byte-width semantics;
    ///   a `strL` with zero bytes ends at the first one.
    /// - A text with zero bytes becomes a binary `strL`.
    /// - Mixed numeric/string returns `_rc = 109` (`type mismatch`).
    pub fn set_value(&mut self, row: usize, value: StataValue) -> Result<(), SessionError> {
        if row >= self.len() {
            return Err(SessionError::runtime(
                198,
                format!("row index {row} out of bounds (n_obs={})", self.len()),
            ));
        }
        match (self, value) {
            (Self::Byte(col), StataValue::Numeric(n)) => {
                col.set(row, n.to_packed_byte());
                Ok(())
            }
            (Self::Int(col), StataValue::Numeric(n)) => {
                col.set(row, n.to_packed_int());
                Ok(())
            }
            (Self::Long(col), StataValue::Numeric(n)) => {
                col.set(row, n.to_packed_long());
                Ok(())
            }
            (Self::Float(col), StataValue::Numeric(n)) => {
                col.set(row, n.to_packed_float());
                Ok(())
            }
            (Self::Double(col), StataValue::Numeric(n)) => {
                col.set(row, n.to_packed_double());
                Ok(())
            }
            (Self::Str(col), StataValue::Str(s))
            | (Self::Str(col), StataValue::StrL(StrLValue::Text(s))) => {
                col.set_bytes(row, s.as_bytes());
                Ok(())
            }
            (Self::Str(col), StataValue::StrBytes(b)) => {
                col.set_bytes(row, &b);
                Ok(())
            }
            (Self::Str(col), StataValue::StrL(StrLValue::Binary(b))) => {
                col.set_bytes(row, &b);
                Ok(())
            }
            (Self::StrL(col), StataValue::Str(s) | StataValue::StrL(StrLValue::Text(s))) => {
                col[row] = StrLValue::of_text(s);
                Ok(())
            }
            (Self::StrL(col), StataValue::StrBytes(b)) => {
                col[row] = StrLValue::Binary(b);
                Ok(())
            }
            (Self::StrL(col), StataValue::StrL(v)) => {
                col[row] = v;
                Ok(())
            }
            _ => Err(SessionError::type_mismatch("type mismatch")),
        }
    }

    pub(crate) fn extend_missing(&mut self, additional: usize) {
        match self {
            Self::Byte(v) => v.resize(v.len() + additional, PackedByte::MISSING_DOT),
            Self::Int(v) => v.resize(v.len() + additional, PackedInt::MISSING_DOT),
            Self::Long(v) => v.resize(v.len() + additional, PackedLong::MISSING_DOT),
            Self::Float(v) => v.resize(v.len() + additional, PackedFloat::MISSING_DOT),
            Self::Double(v) => v.resize(v.len() + additional, PackedDouble::MISSING_DOT),
            Self::Str(col) => col.extend_empty(additional),
            Self::StrL(v) => v.resize(v.len() + additional, StrLValue::Text(String::new())),
        }
    }

    /// Allocate an empty column of `target` storage type pre-reserved for `row_cap` rows and (for
    /// Arena `str#` columns) `arena_byte_cap` payload bytes.
    #[must_use]
    pub(crate) fn with_capacity_for_concat(
        target: StataStorageType,
        row_cap: usize,
        arena_byte_cap: usize,
    ) -> Self {
        match target {
            StataStorageType::Byte => Self::Byte(PackedCol::with_capacity(row_cap)),
            StataStorageType::Int => Self::Int(PackedCol::with_capacity(row_cap)),
            StataStorageType::Long => Self::Long(PackedCol::with_capacity(row_cap)),
            StataStorageType::Float => Self::Float(PackedCol::with_capacity(row_cap)),
            StataStorageType::Double => Self::Double(PackedCol::with_capacity(row_cap)),
            StataStorageType::Str(width) => Self::Str(FixedStrColumn::with_capacity_and_bytes(
                width,
                row_cap,
                arena_byte_cap,
            )),
            StataStorageType::StrL => Self::StrL(Vec::with_capacity(row_cap)),
        }
    }

    /// Pre-reserve additional row capacity (and Arena bytes for wide `str#`) on an existing owned
    /// column before vertical concatenation.
    pub(crate) fn reserve_for_concat(&mut self, add_rows: usize, add_arena_bytes: usize) {
        match self {
            Self::Byte(v) => v.reserve_for_append(add_rows),
            Self::Int(v) => v.reserve_for_append(add_rows),
            Self::Long(v) => v.reserve_for_append(add_rows),
            Self::Float(v) => v.reserve_for_append(add_rows),
            Self::Double(v) => v.reserve_for_append(add_rows),
            Self::Str(col) => col.reserve_rows_and_bytes(add_rows, add_arena_bytes),
            Self::StrL(v) => reserve_for_append(v, add_rows),
        }
    }

    /// Gives the spare room of [`Self::reserve_for_concat`] back.
    pub(crate) fn release_spare_room(&mut self) {
        match self {
            Self::Byte(v) => v.data.shrink_to_fit(),
            Self::Int(v) => v.data.shrink_to_fit(),
            Self::Long(v) => v.data.shrink_to_fit(),
            Self::Float(v) => v.data.shrink_to_fit(),
            Self::Double(v) => v.data.shrink_to_fit(),
            Self::Str(col) => match &mut col.storage {
                FixedStrStorage::Fixed { bytes, lens } => {
                    bytes.shrink_to_fit();
                    lens.shrink_to_fit();
                }
                FixedStrStorage::Arena { spans, bytes, .. } => {
                    spans.shrink_to_fit();
                    bytes.shrink_to_fit();
                }
            },
            Self::StrL(v) => v.shrink_to_fit(),
        }
    }

    #[cfg(test)]
    pub(crate) fn permute(&mut self, perm: &[usize]) {
        let mut stack_visited = [0u64; 128];
        let mut heap_visited = Vec::new();
        let words = perm.len().div_ceil(64);
        let visited: &mut [u64] = if words <= stack_visited.len() {
            &mut stack_visited[..words]
        } else {
            heap_visited.resize(words, 0);
            &mut heap_visited
        };
        self.permute_in_place(perm, visited);
    }

    /// Permute this column in place using a caller-supplied `visited` bitset of length
    /// `>= perm.len().div_ceil(64)`.
    #[cfg(test)]
    pub(crate) fn permute_in_place(&mut self, perm: &[usize], visited: &mut [u64]) {
        match self {
            Self::Byte(v) => {
                let hint = v.known_has_missing();
                permute_slice_copy_in_place(v.as_mut_slice(), perm, visited);
                v.set_missing_hint(hint);
            }
            Self::Int(v) => {
                let hint = v.known_has_missing();
                permute_slice_copy_in_place(v.as_mut_slice(), perm, visited);
                v.set_missing_hint(hint);
            }
            Self::Long(v) => {
                let hint = v.known_has_missing();
                permute_slice_copy_in_place(v.as_mut_slice(), perm, visited);
                v.set_missing_hint(hint);
            }
            Self::Float(v) => {
                let hint = v.known_has_missing();
                permute_slice_copy_in_place(v.as_mut_slice(), perm, visited);
                v.set_missing_hint(hint);
            }
            Self::Double(v) => {
                let hint = v.known_has_missing();
                permute_slice_copy_in_place(v.as_mut_slice(), perm, visited);
                v.set_missing_hint(hint);
            }
            Self::Str(col) => col.permute_bijection(perm, &mut Vec::new()),
            Self::StrL(v) => permute_slice_swap_in_place(v, perm, visited),
        }
    }

    /// Build a freshly gathered permuted copy in one pass (used when a CoW `Arc<ColumnData>` is
    /// shared so we avoid cloning first and then permuting).
    #[must_use]
    pub(crate) fn permuted_copy(&self, perm: &[usize]) -> Self {
        match self {
            Self::Byte(v) => Self::Byte(v.gather_bijection(perm)),
            Self::Int(v) => Self::Int(v.gather_bijection(perm)),
            Self::Long(v) => Self::Long(v.gather_bijection(perm)),
            Self::Float(v) => Self::Float(v.gather_bijection(perm)),
            Self::Double(v) => Self::Double(v.gather_bijection(perm)),
            Self::Str(col) => Self::Str(col.gather(perm)),
            Self::StrL(v) => Self::StrL(perm.iter().map(|&idx| v[idx].clone()).collect()),
        }
    }

    /// Gather arbitrary `rows` (duplicates and subsets allowed) directly from `&[usize]` without
    /// `Option<usize>` indirection.
    #[must_use]
    pub(crate) fn gather_rows(&self, rows: &[usize]) -> Self {
        match self {
            Self::Byte(v) => Self::Byte(v.gather(rows)),
            Self::Int(v) => Self::Int(v.gather(rows)),
            Self::Long(v) => Self::Long(v.gather(rows)),
            Self::Float(v) => Self::Float(v.gather(rows)),
            Self::Double(v) => Self::Double(v.gather(rows)),
            Self::Str(col) => Self::Str(col.gather(rows)),
            Self::StrL(v) => Self::StrL(rows.iter().map(|&idx| v[idx].clone()).collect()),
        }
    }

    /// Gather `[0..self.len(), extra_rows...]` using a fast `memcpy` prefix for original rows.
    #[must_use]
    pub(crate) fn gather_with_identity_prefix(&self, extra_rows: &[usize]) -> Self {
        match self {
            Self::Byte(v) => Self::Byte(v.gather_with_identity_prefix(extra_rows)),
            Self::Int(v) => Self::Int(v.gather_with_identity_prefix(extra_rows)),
            Self::Long(v) => Self::Long(v.gather_with_identity_prefix(extra_rows)),
            Self::Float(v) => Self::Float(v.gather_with_identity_prefix(extra_rows)),
            Self::Double(v) => Self::Double(v.gather_with_identity_prefix(extra_rows)),
            Self::Str(col) => Self::Str(col.gather_with_identity_prefix(extra_rows)),
            Self::StrL(v) => {
                let mut out = Vec::with_capacity(v.len() + extra_rows.len());
                out.extend_from_slice(v);
                out.extend(extra_rows.iter().map(|&idx| v[idx].clone()));
                Self::StrL(out)
            }
        }
    }

    /// Expand `[0..n]` in place by appending `k` copies of every row without an index vector.
    pub(crate) fn expand_uniform_copies_in_place(&mut self, k: usize) {
        if k == 0 {
            return;
        }
        match self {
            Self::Byte(v) => v.expand_uniform_copies_in_place(k),
            Self::Int(v) => v.expand_uniform_copies_in_place(k),
            Self::Long(v) => v.expand_uniform_copies_in_place(k),
            Self::Float(v) => v.expand_uniform_copies_in_place(k),
            Self::Double(v) => v.expand_uniform_copies_in_place(k),
            Self::Str(col) => col.expand_uniform_copies_in_place(k),
            Self::StrL(v) => {
                let n = v.len();
                v.reserve_exact(n.saturating_mul(k));
                for i in 0..n {
                    for _ in 0..k {
                        let cloned = v[i].clone();
                        v.push(cloned);
                    }
                }
            }
        }
    }

    /// Expand `[0..n]` by appending `k` copies of every row without an index vector.
    #[must_use]
    pub(crate) fn expand_uniform_copies(&self, k: usize) -> Self {
        match self {
            Self::Byte(v) => Self::Byte(v.expand_uniform_copies(k)),
            Self::Int(v) => Self::Int(v.expand_uniform_copies(k)),
            Self::Long(v) => Self::Long(v.expand_uniform_copies(k)),
            Self::Float(v) => Self::Float(v.expand_uniform_copies(k)),
            Self::Double(v) => Self::Double(v.expand_uniform_copies(k)),
            Self::Str(col) => Self::Str(col.expand_uniform_copies(k)),
            Self::StrL(v) => {
                let mut out = Vec::with_capacity(v.len().saturating_mul(k + 1));
                out.extend_from_slice(v);
                for item in v {
                    for _ in 0..k {
                        out.push(item.clone());
                    }
                }
                Self::StrL(out)
            }
        }
    }

    /// Build a freshly permuted copy for a bijection using an L2-blocked schedule (when CoW
    /// `Arc<ColumnData>` is shared).
    #[must_use]
    pub(crate) fn permuted_copy_l2(
        &self,
        plan: &super::sort_group::L2PermPlan,
        perm: &[usize],
    ) -> Self {
        match self {
            Self::Byte(v) => Self::Byte(v.permute_l2_copy(plan)),
            Self::Int(v) => Self::Int(v.permute_l2_copy(plan)),
            Self::Long(v) => Self::Long(v.permute_l2_copy(plan)),
            Self::Float(v) => Self::Float(v.permute_l2_copy(plan)),
            Self::Double(v) => Self::Double(v.permute_l2_copy(plan)),
            Self::Str(col) => Self::Str(col.gather_bijection_l2(plan)),
            Self::StrL(v) => Self::StrL(perm.iter().map(|&idx| v[idx].clone()).collect()),
        }
    }

    #[must_use]
    pub const fn is_numeric(&self) -> bool {
        matches!(
            self,
            Self::Byte(_) | Self::Int(_) | Self::Long(_) | Self::Float(_) | Self::Double(_)
        )
    }

    /// Fast native `u64` sort key for comparisons/grouping within this single column.
    /// Guaranteed strictly order-preserving (`cmp_rows(a, b) == key(a).cmp(&key(b))`).
    #[inline]
    #[must_use]
    pub fn native_num_sort_key(&self, row: usize) -> Option<u64> {
        match self {
            Self::Byte(v) => Some(v[row].sort_key()),
            Self::Int(v) => Some(v[row].sort_key()),
            Self::Long(v) => Some(v[row].sort_key()),
            Self::Float(v) => Some(v[row].sort_key()),
            Self::Double(v) => Some(v[row].sort_key()),
            Self::Str(_) | Self::StrL(_) => None,
        }
    }

    /// Canonical `f64`-domain `u64` sort key matching `StataNum::sort_key`, so values across
    /// different numeric storage types (e.g. `byte` vs `double` in `merge`) share identical keys.
    #[inline]
    #[must_use]
    pub fn canonical_num_sort_key(&self, row: usize) -> Option<u64> {
        match self {
            Self::Double(v) => Some(v[row].sort_key()),
            _ => self.get_num(row).map(StataNum::sort_key),
        }
    }

    #[inline]
    #[must_use]
    pub fn str_bytes_at(&self, row: usize) -> Option<&[u8]> {
        match self {
            Self::Str(col) => Some(col.bytes_at(row)),
            Self::StrL(values) => Some(values[row].as_bytes()),
            _ => None,
        }
    }

    /// Compare row `a` of `self` against row `b` of `other` in Stata's total order (cross-type
    /// numeric values compare by numeric value; strings compare bytewise; numeric < string).
    #[inline]
    #[must_use]
    pub fn cmp_cross_rows(&self, a: usize, other: &Self, b: usize) -> Ordering {
        match (self, other) {
            (Self::Byte(x), Self::Byte(y)) => x[a].cmp_stata(y[b]),
            (Self::Int(x), Self::Int(y)) => x[a].cmp_stata(y[b]),
            (Self::Long(x), Self::Long(y)) => x[a].cmp_stata(y[b]),
            (Self::Float(x), Self::Float(y)) => x[a].cmp_stata(y[b]),
            (Self::Double(x), Self::Double(y)) => x[a].cmp_stata(y[b]),
            (Self::Str(x), Self::Str(y)) => x.bytes_at(a).cmp(y.bytes_at(b)),
            (Self::StrL(x), Self::StrL(y)) => x[a].as_bytes().cmp(y[b].as_bytes()),
            _ => match (
                self.canonical_num_sort_key(a),
                other.canonical_num_sort_key(b),
            ) {
                (Some(ka), Some(kb)) => ka.cmp(&kb),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => {
                    let sa = self.str_bytes_at(a).unwrap_or(&[]);
                    let sb = other.str_bytes_at(b).unwrap_or(&[]);
                    sa.cmp(sb)
                }
            },
        }
    }

    /// Check in O(N) without enum dispatch per element whether `start..end_excl` is already in
    /// non-decreasing Stata order.
    #[must_use]
    pub fn is_sorted_range(&self, start: usize, end_excl: usize) -> bool {
        if end_excl.saturating_sub(start) <= 1 {
            return true;
        }
        match self {
            Self::Byte(v) => v[start..end_excl]
                .windows(2)
                .all(|w| w[0].raw() <= w[1].raw()),
            Self::Int(v) => v[start..end_excl]
                .windows(2)
                .all(|w| w[0].raw() <= w[1].raw()),
            Self::Long(v) => v[start..end_excl]
                .windows(2)
                .all(|w| w[0].raw() <= w[1].raw()),
            Self::Float(v) => {
                let mut prev = v[start].sort_key();
                for &cell in &v[start + 1..end_excl] {
                    let cur = cell.sort_key();
                    if cur < prev {
                        return false;
                    }
                    prev = cur;
                }
                true
            }
            Self::Double(v) => {
                let mut prev = v[start].sort_key();
                for &cell in &v[start + 1..end_excl] {
                    let cur = cell.sort_key();
                    if cur < prev {
                        return false;
                    }
                    prev = cur;
                }
                true
            }
            Self::Str(col) => {
                for row in start + 1..end_excl {
                    if col.bytes_at(row) < col.bytes_at(row - 1) {
                        return false;
                    }
                }
                true
            }
            Self::StrL(values) => {
                for row in start + 1..end_excl {
                    if values[row].as_bytes() < values[row - 1].as_bytes() {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// Single-pass O(N) stable counting sort for `ColumnData::Byte` over `start..end_excl`.
    /// Returns `Some(perm_slice)` for `Byte` columns, `None` otherwise.
    #[must_use]
    pub fn counting_sort_byte_range(&self, start: usize, end_excl: usize) -> Option<Vec<usize>> {
        let Self::Byte(v) = self else {
            return None;
        };
        let mut counts = [0usize; 256];
        for &cell in &v[start..end_excl] {
            counts[cell.sort_key() as usize] += 1;
        }
        let mut prefix = 0usize;
        for c in &mut counts {
            let n = *c;
            *c = prefix;
            prefix += n;
        }
        let mut out = vec![0usize; end_excl - start];
        for (offset, &cell) in v[start..end_excl].iter().enumerate() {
            let b = cell.sort_key() as usize;
            out[counts[b]] = start + offset;
            counts[b] += 1;
        }
        Some(out)
    }

    pub(crate) fn retain_by_mask(&mut self, keep: &[bool]) {
        match self {
            Self::Byte(v) => v.retain_by_mask(keep),
            Self::Int(v) => v.retain_by_mask(keep),
            Self::Long(v) => v.retain_by_mask(keep),
            Self::Float(v) => v.retain_by_mask(keep),
            Self::Double(v) => v.retain_by_mask(keep),
            Self::Str(col) => col.retain_by_mask(keep),
            Self::StrL(v) => retain_vec(v, keep),
        }
    }

    /// Branchless in-place compaction by strictly ascending `kept` row indices (`kept[i] >= i`).
    pub(crate) fn retain_by_indices_in_place(&mut self, kept: &[u32]) {
        match self {
            Self::Byte(v) => v.retain_by_indices_in_place(kept),
            Self::Int(v) => v.retain_by_indices_in_place(kept),
            Self::Long(v) => v.retain_by_indices_in_place(kept),
            Self::Float(v) => v.retain_by_indices_in_place(kept),
            Self::Double(v) => v.retain_by_indices_in_place(kept),
            Self::Str(col) => col.retain_by_indices_in_place(kept),
            Self::StrL(v) => {
                for (dst, &src_u32) in kept.iter().enumerate() {
                    let src = src_u32 as usize;
                    if dst != src {
                        v.swap(dst, src);
                    }
                }
                v.truncate(kept.len());
            }
        }
    }

    /// Fused CoW filtered copy by `kept` row indices (avoids `Arc::make_mut` full-column deep
    /// copy before filtering when an `Arc<ColumnData>` is shared).
    #[must_use]
    pub(crate) fn retained_copy_by_indices(&self, kept: &[u32]) -> Self {
        match self {
            Self::Byte(v) => Self::Byte(v.retained_copy_by_indices(kept)),
            Self::Int(v) => Self::Int(v.retained_copy_by_indices(kept)),
            Self::Long(v) => Self::Long(v.retained_copy_by_indices(kept)),
            Self::Float(v) => Self::Float(v.retained_copy_by_indices(kept)),
            Self::Double(v) => Self::Double(v.retained_copy_by_indices(kept)),
            Self::Str(col) => Self::Str(col.retained_copy_by_indices(kept)),
            Self::StrL(v) => Self::StrL(kept.iter().map(|&idx| v[idx as usize].clone()).collect()),
        }
    }

    /// Fused CoW filtered copy by boolean `keep` mask (fallback when `n_obs > u32::MAX`, never
    /// cloning dropped rows first).
    #[must_use]
    pub(crate) fn retained_copy_by_mask(&self, keep: &[bool]) -> Self {
        match self {
            Self::Byte(v) => Self::Byte(v.retained_copy_by_mask(keep)),
            Self::Int(v) => Self::Int(v.retained_copy_by_mask(keep)),
            Self::Long(v) => Self::Long(v.retained_copy_by_mask(keep)),
            Self::Float(v) => Self::Float(v.retained_copy_by_mask(keep)),
            Self::Double(v) => Self::Double(v.retained_copy_by_mask(keep)),
            Self::Str(col) => Self::Str(col.retained_copy_by_mask(keep)),
            Self::StrL(v) => {
                let kept_count: usize = keep.iter().map(|&b| usize::from(b)).sum();
                let mut out = Vec::with_capacity(kept_count);
                for (item, &k) in v.iter().zip(keep.iter()) {
                    if k {
                        out.push(item.clone());
                    }
                }
                Self::StrL(out)
            }
        }
    }
}

/// Order-preserving IEEE-754 `f64 -> u64` key bijection canonicalizing `-0.0 -> +0.0`.
/// Because Stata's 27 double missing sentinels live at `0x7FE0_0000_0000_0000 + (idx << 40)`,
/// this single branchless formula orders all finite doubles AND all 27 missing codes in exact
/// Stata order (`finite < . < .a < ... < .z`).
#[inline]
#[must_use]
pub fn stata_f64_sort_key(v: f64) -> u64 {
    let v = if v == 0.0 { 0.0 } else { v };
    let b = v.to_bits();
    let mask = ((b as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    b ^ mask
}

/// Order-preserving IEEE-754 `f32 -> u64` key bijection canonicalizing `-0.0 -> +0.0`.
/// Orders all finite floats AND all 27 native Stata float missing sentinels in exact Stata order.
#[inline]
#[must_use]
pub fn stata_f32_sort_key(v: f32) -> u64 {
    let v = if v == 0.0 { 0.0 } else { v };
    let b = v.to_bits();
    let mask = ((b as i32) >> 31) as u32 | 0x8000_0000;
    u64::from(b ^ mask)
}

#[inline]
fn bit_is_set(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

/// In-place cycle permutation for `Copy` slices (`new[i] = old[perm[i]]`), zero allocations.
#[cfg(test)]
pub(crate) fn permute_slice_copy_in_place<T: Copy>(
    v: &mut [T],
    perm: &[usize],
    visited: &mut [u64],
) {
    let n = perm.len();
    visited.fill(0);
    for start in 0..n {
        if bit_is_set(visited, start) {
            continue;
        }
        let next = perm[start];
        if next == start {
            continue;
        }
        let tmp = v[start];
        let mut cur = start;
        loop {
            set_bit(visited, cur);
            let nxt = perm[cur];
            if nxt == start {
                v[cur] = tmp;
                break;
            }
            v[cur] = v[nxt];
            cur = nxt;
        }
    }
}

/// In-place cycle permutation for non-`Copy` slices (`new[i] = old[perm[i]]`), zero allocations
/// and zero clones.
pub(crate) fn permute_slice_swap_in_place<T>(v: &mut [T], perm: &[usize], visited: &mut [u64]) {
    let n = perm.len();
    visited.fill(0);
    for start in 0..n {
        if bit_is_set(visited, start) {
            continue;
        }
        let next = perm[start];
        if next == start {
            continue;
        }
        let mut cur = start;
        loop {
            set_bit(visited, cur);
            let nxt = perm[cur];
            if nxt == start {
                break;
            }
            v.swap(cur, nxt);
            cur = nxt;
        }
    }
}

fn retain_vec<T>(vec: &mut Vec<T>, keep: &[bool]) {
    let mut idx = 0usize;
    vec.retain(|_| {
        let keep_row = keep[idx];
        idx += 1;
        keep_row
    });
}

/// Truncate a UTF-8 string so its byte length is at most `max_bytes`, staying on a valid char boundary.
#[must_use]
pub fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

#[cfg(test)]
mod sort_key_tests {
    use super::*;

    const ALL_MISSING: [StataMissing; 27] = StataMissing::ALL;

    #[test]
    fn appends_in_a_loop_seldom_move_what_is_there() {
        let mut cells = vec![0u8; 1_000];
        let mut moves = 0;
        for _ in 0..2_000 {
            let room = cells.capacity();
            reserve_for_append(&mut cells, 1_000);
            moves += usize::from(cells.capacity() > room);
            cells.resize(cells.len() + 1_000, 0);
            assert!(cells.capacity() <= cells.len() / 8 * 9 + 2_000);
        }
        assert!(moves < 80, "{moves}");
        assert_eq!(cells.clone().capacity(), cells.len());

        // Little to add to a long column, nothing to add, and the first cells of all.
        let mut cells = vec![0u8; 1_000_000];
        reserve_for_append(&mut cells, 0);
        assert_eq!(cells.capacity(), 1_000_000);
        reserve_for_append(&mut cells, 10);
        assert!((1_000_010..1_002_000).contains(&cells.capacity()));
        let mut cells = Vec::<u64>::new();
        reserve_for_append(&mut cells, 7);
        assert_eq!(cells.capacity(), 7);
    }

    #[test]
    fn every_type_of_column_gives_its_spare_room_back() {
        fn room(column: &ColumnData) -> usize {
            match column {
                ColumnData::Byte(v) => v.data.capacity() - v.data.len(),
                ColumnData::Int(v) => v.data.capacity() - v.data.len(),
                ColumnData::Long(v) => v.data.capacity() - v.data.len(),
                ColumnData::Float(v) => v.data.capacity() - v.data.len(),
                ColumnData::Double(v) => v.data.capacity() - v.data.len(),
                ColumnData::Str(v) => match &v.storage {
                    FixedStrStorage::Fixed { lens, .. } => lens.capacity() - lens.len(),
                    FixedStrStorage::Arena { spans, .. } => spans.capacity() - spans.len(),
                },
                ColumnData::StrL(v) => v.capacity() - v.len(),
            }
        }
        for storage_type in [
            StataStorageType::Byte,
            StataStorageType::Int,
            StataStorageType::Long,
            StataStorageType::Float,
            StataStorageType::Double,
            StataStorageType::Str(8),
            StataStorageType::Str(80),
            StataStorageType::StrL,
        ] {
            let mut column = ColumnData::empty_of_type(storage_type, 800);
            column.reserve_for_concat(10, 10);
            assert_eq!(room(&column), 110, "{storage_type:?}");
            assert_eq!(room(&column.clone()), 0, "{storage_type:?}");
            column.release_spare_room();
            assert_eq!(room(&column), 0, "{storage_type:?}");
        }
    }

    #[test]
    fn packed_cell_sizes_and_str_allocation_bounds() {
        assert_eq!(std::mem::size_of::<PackedByte>(), 1);
        assert_eq!(std::mem::size_of::<PackedInt>(), 2);
        assert_eq!(std::mem::size_of::<PackedLong>(), 4);
        assert_eq!(std::mem::size_of::<PackedFloat>(), 4);
        assert_eq!(std::mem::size_of::<PackedDouble>(), 8);

        let small =
            FixedStrColumn::from_bytes_iter(16, (0..50_000).map(|i| format!("firm_{i:06}")));
        assert_eq!(small.len(), 50_000);

        let wide = FixedStrColumn::from_bytes_iter(
            128,
            (0..50_000).map(|i| format!("wide_firm_record_{i:06}")),
        );
        assert_eq!(wide.len(), 50_000);
    }

    #[test]
    fn all_27_missing_codes_and_serde_round_trip() {
        let b: PackedCol<PackedByte> = [
            PackedByte::finite(MIN_STATA_BYTE),
            PackedByte::finite(0),
            PackedByte::finite(MAX_STATA_BYTE),
        ]
        .into_iter()
        .chain(ALL_MISSING.into_iter().map(PackedByte::missing))
        .collect();
        let i: PackedCol<PackedInt> = [
            PackedInt::finite(MIN_STATA_INT),
            PackedInt::finite(0),
            PackedInt::finite(MAX_STATA_INT),
        ]
        .into_iter()
        .chain(ALL_MISSING.into_iter().map(PackedInt::missing))
        .collect();
        let l: PackedCol<PackedLong> = [
            PackedLong::finite(MIN_STATA_LONG),
            PackedLong::finite(0),
            PackedLong::finite(MAX_STATA_LONG),
        ]
        .into_iter()
        .chain(ALL_MISSING.into_iter().map(PackedLong::missing))
        .collect();
        let f: PackedCol<PackedFloat> = [
            PackedFloat::finite(MIN_STATA_FLOAT),
            PackedFloat::finite(-0.0),
            PackedFloat::finite(0.0),
            PackedFloat::finite(MAX_STATA_FLOAT),
        ]
        .into_iter()
        .chain(ALL_MISSING.into_iter().map(PackedFloat::missing))
        .collect();
        let d: PackedCol<PackedDouble> = [
            PackedDouble::finite(MIN_STATA_DOUBLE),
            PackedDouble::finite(-0.0),
            PackedDouble::finite(0.0),
            PackedDouble::finite(MAX_STATA_DOUBLE),
        ]
        .into_iter()
        .chain(ALL_MISSING.into_iter().map(PackedDouble::missing))
        .collect();

        let mut s_small = FixedStrColumn::with_capacity(4, 3);
        s_small.push_bytes(&[0xC3]);
        s_small.push_bytes(b"");
        s_small.push_bytes(b"abcd");

        let mut s_wide = FixedStrColumn::with_capacity(80, 3);
        s_wide.push_bytes(&[0xC3, 0xFF]);
        s_wide.push_bytes(b"");
        s_wide.push_bytes(b"longer utf8 value \xC3\xA9");

        let cols = [
            ColumnData::Byte(b),
            ColumnData::Int(i),
            ColumnData::Long(l),
            ColumnData::Float(f),
            ColumnData::Double(d),
            ColumnData::Str(s_small),
            ColumnData::Str(s_wide),
        ];
        for col in cols {
            col.validate().expect("valid column");
            let json = serde_json::to_string(&col).expect("serialize");
            let back: ColumnData = serde_json::from_str(&json).expect("deserialize");
            back.validate().expect("round-tripped column valid");
            assert_eq!(back, col);
        }
    }

    #[test]
    fn double_zero_copy_slice_and_missing_hint_tracking() {
        let mut col = PackedCol::from_iter([
            PackedDouble::finite(1.5),
            PackedDouble::finite(-2.25),
            PackedDouble::finite(-0.0),
        ]);
        assert_eq!(col.known_has_missing(), Some(false));
        assert_eq!(
            col.as_finite_f64_slice(),
            Some([1.5, -2.25, 0.0].as_slice())
        );
        assert_eq!(col[2].to_bits(), 0.0_f64.to_bits());

        col.set(1, PackedDouble::missing(StataMissing::A));
        assert_eq!(col.known_has_missing(), Some(true));
        assert!(col.as_finite_f64_slice().is_none());

        col.set(1, PackedDouble::finite(4.0));
        assert_eq!(col.known_has_missing(), None);
        assert_eq!(col.as_finite_f64_slice(), Some([1.5, 4.0, 0.0].as_slice()));
        assert_eq!(col.known_has_missing(), Some(false));
    }

    #[test]
    fn arena_set_retain_widen_and_compaction() {
        let mut col = FixedStrColumn::empty(64, 4);
        col.set_bytes(0, b"first_long_string_payload");
        col.set_bytes(1, b"second");
        col.set_bytes(2, &[0xC3, 0x28]);
        col.set_bytes(3, b"");
        // Overwrite shorter in place, then alternate short/long payloads so dead bytes grow past
        // the 64 KiB compaction threshold and exercise `compact_arena`.
        col.set_bytes(0, b"short");
        assert_eq!(col.bytes_at(0), b"short");
        let mut saw_compaction = false;
        let mut prev_arena_len = 0usize;
        for i in 0..4_000 {
            if i % 2 == 0 {
                col.set_bytes(1, b"tiny");
            } else {
                let s = format!("payload_iteration_{i:06}_abcdefghij_0123456789_klmnopqr");
                col.set_bytes(1, s.as_bytes());
            }
            if let FixedStrStorage::Arena { ref bytes, .. } = col.storage {
                if bytes.len() < prev_arena_len {
                    saw_compaction = true;
                }
                prev_arena_len = bytes.len();
            }
        }
        assert!(
            saw_compaction,
            "alternating short/long overwrites must trigger arena compaction"
        );
        assert_eq!(col.bytes_at(0), b"short");
        assert_eq!(
            col.bytes_at(1),
            b"payload_iteration_003999_abcdefghij_0123456789_klmnopqr"
        );
        assert_eq!(col.bytes_at(2), &[0xC3, 0x28]);
        assert_eq!(col.bytes_at(3), b"");

        let wide = col.recast_width(128);
        assert_eq!(wide.width(), 128);
        assert_eq!(
            wide.bytes_at(1),
            b"payload_iteration_003999_abcdefghij_0123456789_klmnopqr"
        );

        col.retain_by_mask(&[true, false, true, false]);
        assert_eq!(col.len(), 2);
        assert_eq!(col.bytes_at(0), b"short");
        assert_eq!(col.bytes_at(1), &[0xC3, 0x28]);
    }

    #[test]
    fn validation_rejects_invalid_native_bit_patterns() {
        assert!(PackedByte::try_finite(101).is_none());
        assert!(PackedByte::try_finite(i8::MIN).is_none());
        assert_eq!(
            ColumnData::Byte(PackedCol::from(vec![PackedByte::from_raw(i8::MIN)]))
                .validate()
                .unwrap_err()
                .rc(),
            198
        );
        assert_eq!(
            ColumnData::Int(PackedCol::from(vec![PackedInt::from_raw(i16::MIN)]))
                .validate()
                .unwrap_err()
                .rc(),
            198
        );
        assert_eq!(
            ColumnData::Long(PackedCol::from(vec![PackedLong::from_raw(i32::MIN)]))
                .validate()
                .unwrap_err()
                .rc(),
            198
        );
        assert_eq!(
            ColumnData::Float(PackedCol::from(vec![PackedFloat::from_raw(f32::NAN)]))
                .validate()
                .unwrap_err()
                .rc(),
            198
        );
        assert_eq!(
            ColumnData::Float(PackedCol::from(vec![PackedFloat::from_raw(
                f32::from_bits(FLOAT_MISSING_BASE_BITS + 1)
            )]))
            .validate()
            .unwrap_err()
            .rc(),
            198
        );
        assert_eq!(
            ColumnData::Double(PackedCol::from(vec![PackedDouble::from_raw(f64::INFINITY)]))
                .validate()
                .unwrap_err()
                .rc(),
            198
        );
        assert_eq!(
            ColumnData::Double(PackedCol::from(vec![PackedDouble::from_raw(
                f64::from_bits(DOUBLE_MISSING_BASE_BITS + 1)
            )]))
            .validate()
            .unwrap_err()
            .rc(),
            198
        );
        assert_eq!(
            ColumnData::Str(FixedStrColumn {
                width: 0,
                storage: FixedStrStorage::Fixed {
                    bytes: vec![],
                    lens: vec![0]
                }
            })
            .validate()
            .unwrap_err()
            .rc(),
            198
        );
    }

    /// Put each of `cells` into a long column of `common` numbers and test them cell by cell.
    fn check_validation<P: PackedNum>(common: P, cells: &[P])
    where
        PackedCol<P>: From<Vec<P>>,
    {
        assert!(common.is_number());
        for &cell in cells {
            let expected = cell.validate(0).is_ok();
            assert_eq!(cell.is_number(), expected && !cell.is_missing(), "{cell:?}");
            for row in [0, 255, 256, 599] {
                let mut column = vec![common; 600];
                column[row] = cell;
                let column = PackedCol::from(column);
                match column.validate() {
                    Ok(()) => {
                        assert!(expected, "{cell:?}");
                        assert_eq!(column.known_has_missing(), Some(cell.is_missing()));
                    }
                    Err(err) => {
                        assert!(!expected, "{cell:?}");
                        assert!(err.to_string().contains(&format!(" at row {row} ")));
                    }
                }
            }
        }
    }

    #[test]
    fn validation_finds_a_bad_number_in_any_block() {
        let all: Vec<PackedByte> = (i8::MIN..=i8::MAX).map(PackedByte::from_raw).collect();
        check_validation(PackedByte::finite(1), &all);
        let edges = [i16::MIN, -32_767, -1, 0, 32_740, 32_741, 32_767];
        check_validation(PackedInt::finite(1), &edges.map(PackedInt::from_raw));
        let edges = [i32::MIN, -i32::MAX, -1, 0, 2_147_483_620, 2_147_483_621];
        check_validation(PackedLong::finite(1), &edges.map(PackedLong::from_raw));

        let sign = 1 << 31;
        let base = FLOAT_MISSING_BASE_BITS;
        let edges = [
            0,
            1,
            base - 1,
            base,
            base + 1,
            base + FLOAT_MISSING_STEP_BITS,
        ];
        let edges = edges
            .into_iter()
            .chain([FLOAT_MISSING_MAX_BITS + 1, 0x7F80_0000, 0x7FC0_0000]);
        let cells: Vec<PackedFloat> = (edges.flat_map(|bits| [bits, bits | sign]))
            .map(|bits| PackedFloat::from_raw(f32::from_bits(bits)))
            .collect();
        check_validation(PackedFloat::finite(1.5), &cells);

        let sign = 1 << 63;
        let base = DOUBLE_MISSING_BASE_BITS;
        let edges = [
            0,
            1,
            base - 1,
            base,
            base + 1,
            base + DOUBLE_MISSING_STEP_BITS,
        ];
        let edges =
            edges
                .into_iter()
                .chain([DOUBLE_MISSING_MAX_BITS + 1, 0x7FF0 << 48, 0x7FF8 << 48]);
        let cells: Vec<PackedDouble> = (edges.flat_map(|bits| [bits, bits | sign]))
            .map(|bits| PackedDouble::from_raw(f64::from_bits(bits)))
            .collect();
        check_validation(PackedDouble::finite(1.5), &cells);
    }

    #[test]
    fn packed_doubles_change_their_type_as_numbers_do() {
        let check = |value: f64| {
            let (packed, number) = (
                PackedDouble::from_raw(value),
                PackedDouble::from_raw(value).to_stata_num(),
            );
            let float = |cell: PackedFloat| cell.raw().to_bits();
            let bits = value.to_bits();
            assert_eq!(
                float(packed.to_packed_float()),
                float(number.to_packed_float()),
                "{bits:x}"
            );
            assert_eq!(packed.to_packed_long(), number.to_packed_long(), "{bits:x}");
            assert_eq!(packed.to_packed_int(), number.to_packed_int(), "{bits:x}");
            assert_eq!(packed.to_packed_byte(), number.to_packed_byte(), "{bits:x}");
        };
        let float_step = f64::from(MAX_STATA_FLOAT) - f64::from(MAX_STATA_FLOAT.next_down());
        let limits = [
            f64::from(MIN_STATA_BYTE),
            f64::from(MAX_STATA_BYTE),
            f64::from(MIN_STATA_INT),
            f64::from(MAX_STATA_INT),
            f64::from(MIN_STATA_LONG),
            f64::from(MAX_STATA_LONG),
            f64::from(MAX_STATA_FLOAT),
            f64::from(MAX_STATA_FLOAT) + float_step / 2.0,
            f64::from(MAX_STATA_FLOAT) + float_step,
            f64::from(f32::MIN_POSITIVE),
            f64::from(f32::from_bits(1)) / 2.0,
            f64::from(f32::MAX),
            MAX_STATA_DOUBLE,
            0.0,
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        for limit in limits {
            for sign in [limit, -limit] {
                for near in [-1.0, -0.5, 0.0, 0.5, 1.0].map(|step| sign + step) {
                    for value in [near.next_down(), near, near.next_up()] {
                        check(value);
                    }
                }
            }
        }
        // The codes of missing values and what stands beside them.
        for tag in 0..=27 {
            let code = DOUBLE_MISSING_BASE_BITS + tag * DOUBLE_MISSING_STEP_BITS;
            for bits in [code - 1, code, code + 1, code + (1 << 29), code + (1 << 39)] {
                check(f64::from_bits(bits));
                check(f64::from_bits(bits | 1 << 63));
            }
        }
        // Any bits, many of them with an exponent near the limits of the types.
        let mut bits = 1_u64;
        for step in 0..200_000_u64 {
            bits = bits
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E_F767_814F);
            check(f64::from_bits(bits));
            let exponent = [1023, 1030, 1037, 1054, 1149, 1150, 2045, 2046][(step % 8) as usize];
            check(f64::from_bits(bits & !(0x7FF << 52) | exponent << 52));
        }
    }

    #[test]
    fn validation_finds_a_zero_byte_in_a_text_of_any_width() {
        for width in 1..=32_u16 {
            let slot = usize::from(width);
            let lens: Vec<u8> = (0..40).map(|row| (row * 7 % (slot + 1)) as u8).collect();
            // What stands behind a text does not count.
            for behind in [0, b'x'] {
                let mut bytes = vec![b'a'; slot * lens.len()];
                for (cell, &len) in bytes.chunks_exact_mut(slot).zip(&lens) {
                    cell[usize::from(len)..].fill(behind);
                }
                let column = |bytes: &[u8], lens: &[u8]| {
                    FixedStrColumn::from_fixed_raw_parts(width, bytes.to_vec(), lens.to_vec())
                };
                assert!(column(&bytes, &lens).validate().is_ok());
                for row in [0, 1, 17, 39] {
                    let mut bad = lens.clone();
                    bad[row] = width as u8 + 1;
                    assert!(column(&bytes, &bad).validate().is_err());
                    for at in 0..slot {
                        let mut bytes = bytes.clone();
                        bytes[row * slot + at] = 0;
                        let inside = at < usize::from(lens[row]);
                        assert_eq!(column(&bytes, &lens).validate().is_err(), inside);
                    }
                }
            }
        }
    }

    #[test]
    fn sort_keys_match_cmp_rows_exhaustively() {
        let mut bytes: Vec<PackedByte> = vec![
            PackedByte::finite(MIN_STATA_BYTE),
            PackedByte::finite(-1),
            PackedByte::finite(0),
            PackedByte::finite(1),
            PackedByte::finite(MAX_STATA_BYTE),
        ];
        let mut ints: Vec<PackedInt> = vec![
            PackedInt::finite(MIN_STATA_INT),
            PackedInt::finite(-1),
            PackedInt::finite(0),
            PackedInt::finite(1),
            PackedInt::finite(MAX_STATA_INT),
        ];
        let mut longs: Vec<PackedLong> = vec![
            PackedLong::finite(MIN_STATA_LONG),
            PackedLong::finite(-1),
            PackedLong::finite(0),
            PackedLong::finite(1),
            PackedLong::finite(MAX_STATA_LONG),
        ];
        let mut floats: Vec<PackedFloat> = vec![
            PackedFloat::finite(MIN_STATA_FLOAT),
            PackedFloat::finite(-1.5),
            PackedFloat::finite(-f32::MIN_POSITIVE),
            PackedFloat::finite(-0.0),
            PackedFloat::finite(0.0),
            PackedFloat::finite(f32::MIN_POSITIVE),
            PackedFloat::finite(1.5),
            PackedFloat::finite(MAX_STATA_FLOAT),
        ];
        let mut doubles: Vec<PackedDouble> = vec![
            PackedDouble::finite(MIN_STATA_DOUBLE),
            PackedDouble::finite(-1e100),
            PackedDouble::finite(-1.0),
            PackedDouble::finite(-f64::MIN_POSITIVE),
            PackedDouble::finite(-0.0),
            PackedDouble::finite(0.0),
            PackedDouble::finite(f64::MIN_POSITIVE),
            PackedDouble::finite(1.0),
            PackedDouble::finite(1e100),
            PackedDouble::finite(MAX_STATA_DOUBLE),
        ];
        for m in ALL_MISSING {
            bytes.push(PackedByte::missing(m));
            ints.push(PackedInt::missing(m));
            longs.push(PackedLong::missing(m));
            floats.push(PackedFloat::missing(m));
            doubles.push(PackedDouble::missing(m));
        }

        let cols = [
            ColumnData::Byte(bytes.into()),
            ColumnData::Int(ints.into()),
            ColumnData::Long(longs.into()),
            ColumnData::Float(floats.into()),
            ColumnData::Double(doubles.into()),
        ];
        for col in &cols {
            let n = col.len();
            assert!(col.is_sorted_range(0, n));
            for i in 0..n {
                let ki = col.native_num_sort_key(i).unwrap();
                let ci = col.canonical_num_sort_key(i).unwrap();
                for j in 0..n {
                    let kj = col.native_num_sort_key(j).unwrap();
                    let cj = col.canonical_num_sort_key(j).unwrap();
                    let expected = col.cmp_rows(i, j);
                    assert_eq!(ki.cmp(&kj), expected, "native key mismatch at ({i},{j})");
                    assert_eq!(ci.cmp(&cj), expected, "canonical key mismatch at ({i},{j})");
                }
            }
        }
        // Cross-column comparison between Byte(1) and Double(1.0) must be Equal.
        let b1 = ColumnData::Byte(
            vec![PackedByte::finite(1), PackedByte::missing(StataMissing::A)].into(),
        );
        let d1 = ColumnData::Double(
            vec![
                PackedDouble::finite(1.0),
                PackedDouble::missing(StataMissing::A),
            ]
            .into(),
        );
        assert_eq!(b1.cmp_cross_rows(0, &d1, 0), Ordering::Equal);
        assert_eq!(b1.cmp_cross_rows(1, &d1, 1), Ordering::Equal);
    }

    #[test]
    fn native_missing_sentinels_match_stata_dta_wire_bytes_for_all_27_codes() {
        use std::io::Cursor;

        use dta::stata::dta::byte_order::ByteOrder;
        use dta::stata::dta::dta_writer::DtaWriter;
        use dta::stata::dta::header::Header;
        use dta::stata::dta::release::Release;
        use dta::stata::dta::schema::Schema;
        use dta::stata::dta::value::Value;
        use dta::stata::dta::variable::Variable;
        use dta::stata::dta::variable_type::VariableType;
        use dta::stata::missing_value::MissingValue;
        use dta::stata::stata_byte::StataByte;
        use dta::stata::stata_double::StataDouble;
        use dta::stata::stata_float::StataFloat;
        use dta::stata::stata_int::StataInt;
        use dta::stata::stata_long::StataLong;

        let dta_missing = [
            MissingValue::System,
            MissingValue::A,
            MissingValue::B,
            MissingValue::C,
            MissingValue::D,
            MissingValue::E,
            MissingValue::F,
            MissingValue::G,
            MissingValue::H,
            MissingValue::I,
            MissingValue::J,
            MissingValue::K,
            MissingValue::L,
            MissingValue::M,
            MissingValue::N,
            MissingValue::O,
            MissingValue::P,
            MissingValue::Q,
            MissingValue::R,
            MissingValue::S,
            MissingValue::T,
            MissingValue::U,
            MissingValue::V,
            MissingValue::W,
            MissingValue::X,
            MissingValue::Y,
            MissingValue::Z,
        ];
        let header = Header::builder(Release::V118, ByteOrder::LittleEndian).build();
        let schema = Schema::builder()
            .add_variable(Variable::builder(VariableType::Byte, "b"))
            .add_variable(Variable::builder(VariableType::Int, "i"))
            .add_variable(Variable::builder(VariableType::Long, "l"))
            .add_variable(Variable::builder(VariableType::Float, "f"))
            .add_variable(Variable::builder(VariableType::Double, "d"))
            .build()
            .unwrap();
        let mut rw = DtaWriter::new()
            .from_writer(Cursor::new(Vec::<u8>::new()))
            .write_header(header)
            .unwrap()
            .write_schema(schema)
            .unwrap()
            .into_record_writer()
            .unwrap();
        for &m in &dta_missing {
            rw.write_record(&[
                Value::Byte(StataByte::Missing(m)),
                Value::Int(StataInt::Missing(m)),
                Value::Long(StataLong::Missing(m)),
                Value::Float(StataFloat::Missing(m)),
                Value::Double(StataDouble::Missing(m)),
            ])
            .unwrap();
        }
        let bytes = rw
            .into_long_string_writer()
            .unwrap()
            .into_value_label_writer()
            .unwrap()
            .finish()
            .unwrap()
            .into_inner();
        let data_pos = bytes
            .windows(b"<data>".len())
            .position(|w| w == b"<data>")
            .expect("<data>")
            + b"<data>".len();
        let row_len = 1 + 2 + 4 + 4 + 8;
        for (idx, &tag) in ALL_MISSING.iter().enumerate() {
            let row = &bytes[data_pos + idx * row_len..data_pos + (idx + 1) * row_len];
            let b_raw = row[0] as i8;
            let i_raw = i16::from_le_bytes(row[1..3].try_into().unwrap());
            let l_raw = i32::from_le_bytes(row[3..7].try_into().unwrap());
            let f_bits = u32::from_le_bytes(row[7..11].try_into().unwrap());
            let d_bits = u64::from_le_bytes(row[11..19].try_into().unwrap());

            assert_eq!(PackedByte::missing(tag).raw(), b_raw, "byte {tag:?}");
            assert_eq!(PackedInt::missing(tag).raw(), i_raw, "int {tag:?}");
            assert_eq!(PackedLong::missing(tag).raw(), l_raw, "long {tag:?}");
            assert_eq!(PackedFloat::missing(tag).to_bits(), f_bits, "float {tag:?}");
            assert_eq!(
                PackedDouble::missing(tag).to_bits(),
                d_bits,
                "double {tag:?}"
            );
        }
    }

    #[test]
    fn permute_in_place_matches_permuted_copy_on_all_column_types() {
        let perm = vec![4, 0, 2, 1, 6, 3, 5];
        let cols = [
            ColumnData::Byte((0..7).map(|i| PackedByte::finite(i as i8)).collect()),
            ColumnData::Double(
                (0..7)
                    .map(|i| PackedDouble::finite(i as f64 * 0.5))
                    .collect(),
            ),
            ColumnData::fixed_strings(8, ["a", "bb", "ccc", "", "dddd", "e", "ff"]),
            ColumnData::fixed_strings(64, ["a", "bb", "ccc", "", "dddd", "e", "ff"]),
            ColumnData::StrL(vec![
                StrLValue::Text("zero".into()),
                StrLValue::Binary(vec![0, 1, 2]),
                StrLValue::Text("two".into()),
                StrLValue::Text(String::new()),
                StrLValue::Text("four".into()),
                StrLValue::Text("five".into()),
                StrLValue::Text("six".into()),
            ]),
        ];
        for col in cols {
            let expected = col.permuted_copy(&perm);
            let mut actual = col;
            actual.permute(&perm);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn fixed_str_column_deserialize_rejects_invalid_width_and_nul() {
        assert!(
            serde_json::from_str::<FixedStrColumn>(r#"{"width":0,"lens":[0],"bytes":[]}"#).is_err()
        );
        assert!(
            serde_json::from_str::<FixedStrColumn>(r#"{"width":2046,"lens":[0],"bytes":[]}"#)
                .is_err()
        );
        assert!(
            serde_json::from_str::<FixedStrColumn>(r#"{"width":8,"lens":[3],"bytes":[97,0,98]}"#)
                .is_err()
        );
        assert!(
            serde_json::from_str::<FixedStrColumn>(r#"{"width":2,"lens":[3],"bytes":[97,98,99]}"#)
                .is_err()
        );
        assert!(
            serde_json::from_str::<FixedStrColumn>(r#"{"width":8,"lens":[2],"bytes":[97]}"#)
                .is_err()
        );
    }

    #[test]
    fn numeric_deserialize_rejects_invalid_bit_patterns_and_canonicalizes_neg_zero() {
        assert!(serde_json::from_str::<PackedByte>("-128").is_err());
        assert!(serde_json::from_str::<PackedInt>("-32768").is_err());
        assert!(serde_json::from_str::<PackedLong>("-2147483648").is_err());

        // Non-finite, out-of-range, and unaligned sentinel bits must be rejected.
        assert!(serde_json::from_str::<PackedFloat>(&f32::NAN.to_bits().to_string()).is_err());
        assert!(serde_json::from_str::<PackedFloat>(&f32::INFINITY.to_bits().to_string()).is_err());
        assert!(
            serde_json::from_str::<PackedFloat>(&(FLOAT_MISSING_BASE_BITS + 1).to_string())
                .is_err()
        );
        assert!(serde_json::from_str::<PackedDouble>(&f64::NAN.to_bits().to_string()).is_err());
        assert!(
            serde_json::from_str::<PackedDouble>(&f64::NEG_INFINITY.to_bits().to_string()).is_err()
        );
        assert!(serde_json::from_str::<PackedDouble>(&1e308_f64.to_bits().to_string()).is_err());
        assert!(
            serde_json::from_str::<PackedDouble>(&(DOUBLE_MISSING_BASE_BITS + 1).to_string())
                .is_err()
        );

        // `-0.0` bits canonicalize to `+0.0`.
        let f_zero: PackedFloat =
            serde_json::from_str(&(-0.0_f32).to_bits().to_string()).expect("-0.0 float");
        assert_eq!(f_zero.to_bits(), 0);
        let d_zero: PackedDouble =
            serde_json::from_str(&(-0.0_f64).to_bits().to_string()).expect("-0.0 double");
        assert_eq!(d_zero.to_bits(), 0);

        // NaN / -inf / <-MAX_STATA_DOUBLE via from_raw are never treated as finite.
        for bad in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1e308] {
            let p = PackedDouble::from_raw(bad);
            assert!(p.is_missing());
            assert!(p.finite_value().is_none());
            assert!(p.missing_tag().is_none());
        }
    }
}
