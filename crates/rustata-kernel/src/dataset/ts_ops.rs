//! Time-series operators (`L.`, `F.`, `D.`, `S.` with `tsset`/`xtset` `delta()`) and
//! time-series dataset commands (`tsfill`, `tsappend`).
//!
//! Every behavior here is pinned by black-box differential execution against Stata/SE 19.5
//! (`crates/rustata-stata-test/tests/data_parity/vars_egen_ts.rs`):
//!
//! - Operators act on **calendar time**, not on row positions: `L#.x` at time `t` is the value of
//!   `x` in the same panel at time `t - #*delta` (missing when that time is absent), so gaps in
//!   the time variable propagate missing values exactly like Stata.
//! - Operator chains compose algebraically: lags and leads collapse into one net shift
//!   (`L.F.x` is `x`, `F.L2.x` is `L.x`), differences add up (`D.D.x` is `D2.x`), and canonical
//!   names order the net shift first, then `D#`, then `S#` (`D.L.x` is `LD.x`, `S2.D.x` is
//!   `DS2.x`). Order `1` is never written (`L1.x` is `L.x`).
//! - A chain evaluates in layers: `D#` is `#` one-period differences (`D2.x` is `D.x - L.(D.x)`),
//!   then each seasonal difference from the largest period down (`S2.S3.x` and `S3.S2.x` are
//!   both `S2(S3(x))`), then the net shift (`L2D.x` is `L2.(D.x)`). Every link resolves its
//!   target time `t - k*delta` in double precision and matches it exactly. Beyond `2^53` the
//!   target can round (at `t = 2^53 + 2`, `t - 1` is `2^53`) or round back to `t` itself; an
//!   observation is then never its own lag or lead, except that the dataset's first observation
//!   is its own lag and its last observation is its own lead.
//! - No declared time variable is `_rc = 111`; data not sorted by `panelvar timevar` (the
//!   `tsset`/`xtset` order) is `_rc = 5`.
//! - Operators applied to a string variable evaluate to numeric missing.
//! - Estimation commands and `predict` evaluate time-series terms through temporary columns
//!   named by the canonical term (for example `L.x`, `LD.x`), stored as `double` when the
//!   source is `long`/`double` and `float` otherwise (matching Stata's temporary variables).
//!   These columns exist only for the duration of the command ([`with_ts_columns`]).
//!
//! `tsfill` and `tsappend` return an explicit `_rc = 199` diagnostic naming this module.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use super::derived::Derived;
use crate::dataset::{
    CHAR_TARGET_DTA, ColumnData, PackedDouble, StataDataset, StataNum, StataStorageType,
    StataValue, StataVariable,
};
use crate::session::{SessionError, StataMissing, StataSession};

mod blocks;

/// Module path embedded in this module's `_rc = 199` diagnostics.
pub const STUB_MODULE: &str = "dataset::ts_ops";

/// Dataset characteristic (`_dta[_TSdelta]`) holding the `%21x`-encoded `delta()`.
pub const CHAR_TS_DELTA: &str = "_TSdelta";

/// One time-series operator with its order (`L2.` is `Lag(2)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TsOperator {
    Lag(u32),
    Lead(u32),
    Difference(u32),
    SeasonalDifference(u32),
}

/// Normalized operator chain: net lag (`shift > 0`) or lead (`shift < 0`), total difference
/// order, and seasonal-difference orders.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct TsChain {
    pub shift: i64,
    pub diff: u32,
    pub seasonal: Vec<u32>,
}

impl TsChain {
    /// Compose `ops` (outermost first; composition is commutative). A total difference order
    /// beyond [`MAX_DIFFERENCE_ORDER`] collapses to the bare shift, as Stata evaluates it.
    #[must_use]
    pub fn from_ops(ops: &[TsOperator]) -> Self {
        let mut chain = Self::default();
        for op in ops {
            match *op {
                TsOperator::Lag(k) => chain.shift += i64::from(k),
                TsOperator::Lead(k) => chain.shift -= i64::from(k),
                TsOperator::Difference(k) => chain.diff = chain.diff.saturating_add(k),
                TsOperator::SeasonalDifference(k) => {
                    if k > 0 {
                        chain.seasonal.push(k);
                    }
                }
            }
        }
        if chain.diff > MAX_DIFFERENCE_ORDER {
            chain.diff = 0;
            chain.seasonal.clear();
        }
        chain
    }

    /// True when the chain leaves the variable unchanged (`L0.x`, `L.F.x`).
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.shift == 0 && self.diff == 0 && self.seasonal.is_empty()
    }

    /// True when the chain only shifts time (no `D`/`S`), so values are copied verbatim.
    #[must_use]
    pub fn is_pure_shift(&self) -> bool {
        self.diff == 0 && self.seasonal.is_empty()
    }

    /// Canonical Stata operator prefix (`L`, `L2D`, `FD`, `DS12`; empty for the identity).
    #[must_use]
    pub fn prefix(&self) -> String {
        let mut out = String::new();
        let push = |out: &mut String, letter: char, k: u64| {
            out.push(letter);
            if k != 1 {
                out.push_str(&k.to_string());
            }
        };
        match self.shift.cmp(&0) {
            Ordering::Greater => push(&mut out, 'L', self.shift.unsigned_abs()),
            Ordering::Less => push(&mut out, 'F', self.shift.unsigned_abs()),
            Ordering::Equal => {}
        }
        if self.diff > 0 {
            push(&mut out, 'D', u64::from(self.diff));
        }
        for &s in &self.seasonal {
            push(&mut out, 'S', u64::from(s));
        }
        out
    }
}

/// A time-series-operated variable reference (`L2D.x`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TsVarRef {
    pub chain: TsChain,
    pub var: String,
}

impl TsVarRef {
    /// Canonical Stata name (`L.x`, `LD.x`, or plain `x` for the identity chain).
    #[must_use]
    pub fn canonical_name(&self) -> String {
        if self.chain.is_identity() {
            self.var.clone()
        } else {
            format!("{}.{}", self.chain.prefix(), self.var)
        }
    }
}

/// Largest difference order Stata evaluates. One `D#` operator beyond it (`D21.x`, `LD21.x`,
/// `d21.x`) is `_rc = 198`; a chain whose `D` orders sum beyond it (`D11.D10.x`, 21 chained `D1`)
/// parses but drops every difference and seasonal difference, keeping only the net shift
/// (`L2.D11.D10.x` is `L2.x`, `S2.D11.D10.x` is `x`). Both observed black-box in Stata 19.5.
pub const MAX_DIFFERENCE_ORDER: u32 = 20;

/// Parse one operator chunk (`L`, `l2`, `LD`, `L2D`, `DS12`, `F1`) into operators. `None` when
/// the chunk is not an operator chunk, including a `D#` beyond [`MAX_DIFFERENCE_ORDER`].
#[must_use]
pub fn parse_op_chunk(chunk: &str) -> Option<Vec<TsOperator>> {
    let bytes = chunk.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut ops = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let letter = bytes[i].to_ascii_uppercase();
        if !matches!(letter, b'L' | b'F' | b'D' | b'S') {
            return None;
        }
        i += 1;
        let digits_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let order: u32 = if i == digits_start {
            1
        } else {
            chunk[digits_start..i].parse().ok()?
        };
        ops.push(match letter {
            b'L' => TsOperator::Lag(order),
            b'F' => TsOperator::Lead(order),
            b'D' if order > MAX_DIFFERENCE_ORDER => return None,
            b'D' => TsOperator::Difference(order),
            _ => TsOperator::SeasonalDifference(order),
        });
    }
    Some(ops)
}

/// True for a valid Stata variable identifier (ASCII or Unicode letters, `_`, and digits).
fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_alphabetic() || first == '_')
        && chars.all(|c| c.is_alphabetic() || c.is_ascii_digit() || c == '_')
}

/// Parse a dot-separated operated name (`L.x`, `l2.x`, `L.D.x`, `LD.x`, `F.L2.x`) whose
/// operator segments are all time-series chunks. Returns `None` for anything else (including
/// plain names and factor-variable operators).
#[must_use]
pub fn parse_ts_varname(token: &str) -> Option<TsVarRef> {
    let trimmed = token.trim();
    let mut segments: Vec<&str> = trimmed.split('.').collect();
    if segments.len() < 2 {
        return None;
    }
    let var = segments.pop()?;
    if !is_identifier(var) {
        return None;
    }
    let mut ops = Vec::new();
    for seg in segments {
        ops.extend(parse_op_chunk(seg)?);
    }
    Some(TsVarRef {
        chain: TsChain::from_ops(&ops),
        var: var.to_string(),
    })
}

/// Canonicalize a variable token (`l1.y` -> `L.y`, `D.L.y` -> `LD.y`); other tokens are
/// returned unchanged.
#[must_use]
pub fn canonical_term(token: &str) -> String {
    match parse_ts_varname(token) {
        Some(reference) => reference.canonical_name(),
        None => token.trim().to_string(),
    }
}

/// True when `name` is a canonical time-series temporary column name (it contains `.`).
#[must_use]
pub fn is_ts_column_name(name: &str) -> bool {
    name.contains('.') && parse_ts_varname(name).is_some()
}

/// Whether `word` of a command may stand for the column `name`. Black-box Stata 19.5: `L`, `L*`, `*`
/// and `_all` never mean the temporary column of an `L.x` in the same command.
#[must_use]
pub(crate) fn may_stand_for(word: &str, name: &str) -> bool {
    word.contains('.') || !name.contains('.')
}

// ---------------------------------------------------------------------------------------------
// `delta()` encoding (`%21x`)
// ---------------------------------------------------------------------------------------------

/// Encode `value` in Stata's `%21x` hexadecimal format (`+1.c000000000000X+002` for 7).
#[must_use]
pub fn format_hex21(value: f64) -> String {
    if value == 0.0 {
        return "+0.0000000000000X-3ff".to_string();
    }
    let sign = if value.is_sign_negative() { '-' } else { '+' };
    let bits = value.abs().to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i64;
    let mantissa = bits & 0x000f_ffff_ffff_ffff;
    let (lead, exp) = if raw_exp == 0 {
        (0, -1022)
    } else {
        (1, raw_exp - 1023)
    };
    let exp_sign = if exp < 0 { '-' } else { '+' };
    format!(
        "{sign}{lead}.{mantissa:013x}X{exp_sign}{:03x}",
        exp.unsigned_abs()
    )
}

/// Decode Stata's `%21x` hexadecimal format (`+1.0000000000000X+001` is 2).
#[must_use]
pub fn parse_hex21(raw: &str) -> Option<f64> {
    let s = raw.trim();
    let (sign, rest) = match s.as_bytes().first()? {
        b'+' => (1.0, &s[1..]),
        b'-' => (-1.0, &s[1..]),
        _ => (1.0, s),
    };
    let x_pos = rest.find(['X', 'x'])?;
    let (mant, exp_part) = (&rest[..x_pos], &rest[x_pos + 1..]);
    let (lead, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let lead = u64::from_str_radix(lead, 16).ok()? as f64;
    let mut value = lead;
    let mut scale = 1.0 / 16.0;
    for ch in frac.chars() {
        value += f64::from(ch.to_digit(16)?) * scale;
        scale /= 16.0;
    }
    let (exp_sign, exp_digits) = match exp_part.as_bytes().first()? {
        b'+' => (1i32, &exp_part[1..]),
        b'-' => (-1i32, &exp_part[1..]),
        _ => (1i32, exp_part),
    };
    let exp = i32::from_str_radix(exp_digits, 16).ok()? * exp_sign;
    Some(sign * value * 2f64.powi(exp))
}

/// Declared `delta()` of the dataset (`1` when absent or unreadable).
/// Accepts both Stata's canonical `%21x` hex format (`+1.0000000000000X+001`) and plain decimal
/// values (`"2"`, e.g. from legacy datasets or manual `char _dta[_TSdelta]`).
#[must_use]
pub fn ts_delta(dataset: &StataDataset) -> f64 {
    dataset
        .characteristic(CHAR_TARGET_DTA, CHAR_TS_DELTA)
        .and_then(|raw| parse_hex21(raw).or_else(|| raw.trim().parse::<f64>().ok()))
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(1.0)
}

/// Persist `delta` into `_dta[_TSdelta]`.
pub fn set_ts_delta(dataset: &mut StataDataset, delta: f64) {
    dataset.set_characteristic(CHAR_TARGET_DTA, CHAR_TS_DELTA, format_hex21(delta));
}

// ---------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------

/// Validated time-series layout of a dataset (declared, existing, and sorted).
#[derive(Debug, Clone, Copy)]
pub struct TsLayout {
    time_idx: usize,
    panel_idx: Option<usize>,
    delta: f64,
}

/// Resolve the declared panel/time layout: `_rc = 111` when no time variable is set and
/// `_rc = 5` when the data are not sorted by `panelvar timevar`.
pub fn resolve_layout(dataset: &StataDataset) -> Result<TsLayout, SessionError> {
    let Some(tvar) = dataset.ts_var() else {
        return Err(SessionError::runtime(111, "time variable not set"));
    };
    let time_idx = dataset
        .variable_index(tvar)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {tvar} not found")))?;
    let panel_var = dataset.ts_panel();
    let panel_idx = match panel_var {
        Some(p) => Some(
            dataset
                .variable_index(p)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {p} not found")))?,
        ),
        None => None,
    };
    let expected: Vec<&str> = panel_var.into_iter().chain(std::iter::once(tvar)).collect();
    let keys = dataset.sort_keys();
    if keys.len() < expected.len() || keys.iter().zip(&expected).any(|(k, e)| k != e) {
        return Err(SessionError::runtime(5, "not sorted"));
    }
    Ok(TsLayout {
        time_idx,
        panel_idx,
        delta: ts_delta(dataset),
    })
}

fn num_at(col: &ColumnData, row: usize) -> StataNum {
    col.get_num(row)
        .unwrap_or(StataNum::Missing(StataMissing::Dot))
}

/// A time-series reference (`L.x`, `D2S4.x`) resolved against a dataset: the columns it reads and
/// how it combines them. It holds no values, so evaluating it always sees the current cells
/// (`replace x = L.x` reads the rows it has already changed).
#[derive(Debug, Clone)]
pub(crate) struct BoundTsRef {
    var_idx: usize,
    layout: TsLayout,
    chain: TsChain,
    /// Seasonal periods in evaluation order ([`seasonal_order`]).
    seasonal: Vec<u32>,
}

impl BoundTsRef {
    fn new(layout: TsLayout, var_idx: usize, chain: &TsChain) -> Self {
        Self {
            var_idx,
            layout,
            seasonal: seasonal_order(&chain.seasonal),
            chain: chain.clone(),
        }
    }

    /// Resolve `chain` applied to `var`, with the errors of [`resolve_layout`] and of an unknown
    /// or ambiguous name.
    pub(crate) fn bind(
        dataset: &StataDataset,
        chain: &TsChain,
        var: &str,
    ) -> Result<Self, SessionError> {
        let layout = resolve_layout(dataset)?;
        let var_idx = resolve_ts_base_var_index(dataset, var)?;
        Ok(Self::new(layout, var_idx, chain))
    }

    /// Every column the reference reads: the variable, the time variable and the panel variable.
    pub(crate) fn columns(&self) -> impl Iterator<Item = usize> {
        [self.var_idx, self.layout.time_idx]
            .into_iter()
            .chain(self.layout.panel_idx)
    }

    /// Attach the columns, looked up by variable index.
    pub(crate) fn reader<'a>(
        &'a self,
        n_obs: usize,
        col: impl Fn(usize) -> &'a ColumnData,
    ) -> TsReader<'a> {
        TsReader {
            term: self,
            value: col(self.var_idx),
            time: col(self.layout.time_idx),
            panel: self.layout.panel_idx.map(col),
            n_obs,
        }
    }
}

/// A [`BoundTsRef`] with its columns attached, evaluated one observation at a time.
pub(crate) struct TsReader<'a> {
    term: &'a BoundTsRef,
    value: &'a ColumnData,
    time: &'a ColumnData,
    panel: Option<&'a ColumnData>,
    n_obs: usize,
}

impl TsReader<'_> {
    /// Value of the reference at observation `row`; `.` for a string variable.
    pub(crate) fn eval(&self, row: usize) -> StataNum {
        let missing = StataNum::Missing(StataMissing::Dot);
        let chain = &self.term.chain;
        if chain.is_identity() {
            return num_at(self.value, row);
        }
        let Some(start) = self.link(row, chain.shift) else {
            return missing;
        };
        if chain.is_pure_shift() {
            return num_at(self.value, start);
        }
        let link = |r: usize, periods: i64| self.link(r, periods);
        let value = |r: usize| num_at(self.value, r).finite();
        match eval_chain(start, chain.diff, &self.term.seasonal, &link, &value) {
            Some(v) => StataNum::from_f64(v),
            None => missing,
        }
    }

    /// Row of `row`'s panel whose time is exactly the `periods`-shifted target of `row`'s time (the
    /// first such row), under the [`self_link_allowed`] rule; `None` when the target time is absent
    /// from the panel. A missing time goes by [`missing_time_link`]. This is the single-row form of
    /// [`time_links`].
    ///
    /// The data are sorted by panel and time, so the rows before the target come first. Without
    /// calendar gaps the target is exactly `periods` rows away, and that row is tried first.
    /// Otherwise it still bounds the binary search: to fewer than `periods` rows where the time
    /// variable has a gap or the panel starts or ends.
    fn link(&self, row: usize, periods: i64) -> Option<usize> {
        if periods == 0 {
            return Some(row);
        }
        let same_panel = |r: usize| {
            self.panel
                .is_none_or(|panel| panel.cmp_rows(r, row) == Ordering::Equal)
        };
        let time = num_at(self.time, row);
        let StataNum::Finite(t) = time else {
            let in_run = |r: usize| same_panel(r) && num_at(self.time, r) == time;
            return missing_time_link(row, periods, self.n_obs, in_run);
        };
        let target = shift_target(t, periods, self.term.layout.delta);
        // Missing times sort last within a panel: they are never before a target.
        let before = |r: usize| {
            if same_panel(r) {
                matches!(num_at(self.time, r), StataNum::Finite(tr) if tr < target)
            } else {
                r < row
            }
        };
        // The first row that is not before the target is in `lo..=hi`.
        let (mut lo, mut hi) = if t < target {
            (row + 1, self.n_obs)
        } else {
            (0, row)
        };
        let steps = usize::try_from(periods.unsigned_abs()).unwrap_or(usize::MAX);
        let expected = if periods > 0 {
            row.checked_sub(steps)
        } else {
            row.checked_add(steps).filter(|&r| r < self.n_obs)
        };
        if let Some(expected) = expected {
            if before(expected) {
                lo = lo.max(expected + 1);
            } else {
                hi = hi.min(expected);
                if hi > lo && before(hi - 1) {
                    lo = hi;
                }
            }
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if before(mid) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo < self.n_obs
            && same_panel(lo)
            && num_at(self.time, lo) == StataNum::Finite(target)
            && (lo != row || self_link_allowed(row, periods, self.n_obs)))
        .then_some(lo)
    }
}

/// Evaluate `chain` applied to column `var_idx` at observation `row`.
#[must_use]
pub fn eval_at(
    dataset: &StataDataset,
    layout: &TsLayout,
    var_idx: usize,
    chain: &TsChain,
    row: usize,
) -> StataNum {
    BoundTsRef::new(*layout, var_idx, chain)
        .reader(dataset.n_obs(), |idx| dataset.variables()[idx].data())
        .eval(row)
}

/// True when observation `row` may be the target of its own `periods` shift. That happens only
/// when `t - periods*delta` rounds back to `t` (`|t| >= 2^53`); Stata 19.5 (black-box) then
/// resolves no lag or lead to the observation itself, except the dataset's first observation as
/// its own lag and its last observation as its own lead.
fn self_link_allowed(row: usize, periods: i64, n: usize) -> bool {
    periods == 0 || (periods > 0 && row == 0) || (periods < 0 && row + 1 == n)
}

/// Row that a shift reads from a row whose time is missing.
///
/// Stata 19.5 (black-box, all of 4,896 measured cells): the row that is `periods` back or ahead, but
/// not outside the data, if it has the same missing time in the same panel (`in_run`). Otherwise the
/// first such row that a halving of the way to it meets, so a long lag may read any row of the run.
/// `delta()` does not count.
fn missing_time_link(
    row: usize,
    periods: i64,
    n: usize,
    in_run: impl Fn(usize) -> bool,
) -> Option<usize> {
    let steps = usize::try_from(periods.unsigned_abs()).unwrap_or(usize::MAX);
    let mut far = match periods > 0 {
        true => row.saturating_sub(steps),
        false => row.saturating_add(steps).min(n - 1),
    };
    if in_run(far) {
        return Some(far);
    }
    while row.abs_diff(far) > 1 {
        // Rows count from 1 where the middle is rounded.
        far = (row + far + 2) / 2 - 1;
        if in_run(far) {
            return Some(far);
        }
    }
    None
}

/// Target time of a `periods` shift (lag when positive) from time `t`: `t - periods*delta` in
/// double precision, as Stata resolves it (beyond `2^53` the target rounds, possibly to `t`).
fn shift_target(t: f64, periods: i64, delta: f64) -> f64 {
    t - (periods as f64) * delta
}

/// Seasonal periods in evaluation order (innermost first). Stata 19.5 (black-box) applies them
/// from the largest period down whatever order they are written in: `S2.S3.x` and `S3.S2.x` give
/// the same values, both `S2(S3(x))`, observed where the order changes which observations the
/// rounded links reach (times beyond `2^53`).
fn seasonal_order(seasonal: &[u32]) -> Vec<u32> {
    let mut order = seasonal.to_vec();
    order.sort_unstable_by(|a, b| b.cmp(a));
    order
}

/// Evaluate the layered chain `S_{s_q} ... S_{s_1} D^diff x` at row `start` (the net shift is
/// already applied by the caller), from `link(row, periods)` (the row whose time is the
/// `periods`-shifted target, [`TsReader::link`]) and `value(row)` (`None` when missing). `seasonal` is
/// in evaluation order ([`seasonal_order`], innermost first); any absent operand makes the result
/// missing.
///
/// This is the single-observation form of [`chain_column`], with the same operands and the same
/// subtractions in the same order, so the two are bit-identical. `D^diff` at row `r` reads the
/// `diff + 1` rows of the one-period link chain `r, link(r, 1), link(link(r, 1), 1), ...`
/// (stopping at the first absent one) and reduces them with the in-place difference triangle
/// `a[j] = a[j] - a[j + 1]`, whose level `m` holds `D^m` at the `j`-th chain row: exactly the
/// column layer `D^m[r] = D^(m-1)[r] - D^(m-1)[link(r, 1)]`. Seasonal differences
/// `S_s y[r] = y[r] - y[link(r, s)]` wrap it, memoized per row. One observation costs
/// `O(diff)` lookups and `O(diff^2)` arithmetic; whole columns ([`ts_column`]) share the
/// intermediate layers across observations for `O(diff)` work per observation.
fn eval_chain(
    start: usize,
    diff: u32,
    seasonal: &[u32],
    link: &dyn Fn(usize, i64) -> Option<usize>,
    value: &dyn Fn(usize) -> Option<f64>,
) -> Option<f64> {
    // Without two seasonal differences no operand is read twice, so nothing needs a memo.
    match *seasonal {
        [] => return difference_at(start, diff, link, value),
        [s] => {
            let now = difference_at(start, diff, link, value)?;
            let back = link(start, i64::from(s))?;
            return Some(now - difference_at(back, diff, link, value)?);
        }
        _ => {}
    }
    let mut eval = ChainEval {
        diff,
        seasonal,
        link,
        value,
        diffs: HashMap::new(),
        seasonal_memo: HashMap::new(),
    };
    eval.seasonal_at(start, seasonal.len())
}

/// `D^diff` at `row` via the difference triangle over its one-period link chain.
fn difference_at(
    row: usize,
    diff: u32,
    link: &dyn Fn(usize, i64) -> Option<usize>,
    value: &dyn Fn(usize) -> Option<f64>,
) -> Option<f64> {
    let first = value(row)?;
    match diff {
        0 => return Some(first),
        1 => return Some(first - value(link(row, 1)?)?),
        _ => {}
    }
    let width = diff as usize + 1;
    let mut values = Vec::with_capacity(width);
    values.push(first);
    let mut at = row;
    while values.len() < width {
        at = link(at, 1)?;
        values.push(value(at)?);
    }
    for level in 1..width {
        for j in 0..width - level {
            values[j] -= values[j + 1];
        }
    }
    Some(values[0])
}

/// Memoized state of one [`eval_chain`] evaluation (keyed by row).
struct ChainEval<'a> {
    diff: u32,
    seasonal: &'a [u32],
    link: &'a dyn Fn(usize, i64) -> Option<usize>,
    value: &'a dyn Fn(usize) -> Option<f64>,
    diffs: HashMap<usize, Option<f64>>,
    seasonal_memo: HashMap<(usize, usize), Option<f64>>,
}

impl ChainEval<'_> {
    /// [`difference_at`] of the chain's order, at `row`.
    fn diff_at(&mut self, row: usize) -> Option<f64> {
        let (diff, link, value) = (self.diff, self.link, self.value);
        *self
            .diffs
            .entry(row)
            .or_insert_with(|| difference_at(row, diff, link, value))
    }

    /// The first `k` seasonal differences (in evaluation order) applied to `D^diff` at `row`.
    fn seasonal_at(&mut self, row: usize, k: usize) -> Option<f64> {
        if k == 0 {
            return self.diff_at(row);
        }
        if let Some(v) = self.seasonal_memo.get(&(row, k)) {
            return *v;
        }
        let s = i64::from(self.seasonal[k - 1]);
        let result = match self.seasonal_at(row, k - 1) {
            Some(now) => (self.link)(row, s)
                .and_then(|back| self.seasonal_at(back, k - 1))
                .map(|before| now - before),
            None => None,
        };
        self.seasonal_memo.insert((row, k), result);
        result
    }
}

/// Resolve a base variable name (exact match, then unique Stata abbreviation when `varabbrev`
/// is enabled).
pub(crate) fn resolve_ts_base_var_index(
    dataset: &StataDataset,
    var: &str,
) -> Result<usize, SessionError> {
    if let Some(idx) = dataset.variable_index(var) {
        return Ok(idx);
    }
    crate::commands::abbreviated_variable_index(dataset, var)
}

/// Evaluate a normalized chain on `var` at `row` (first observation when `None`).
pub fn eval_ts_chain(
    dataset: &StataDataset,
    chain: &TsChain,
    var: &str,
    row: Option<usize>,
) -> Result<StataValue, SessionError> {
    let layout = resolve_layout(dataset)?;
    let var_idx = resolve_ts_base_var_index(dataset, var)?;
    let target = match row {
        Some(r) => r,
        None if dataset.n_obs() > 0 => 0,
        None => return Ok(StataValue::Numeric(StataNum::Missing(StataMissing::Dot))),
    };
    Ok(StataValue::Numeric(eval_at(
        dataset, &layout, var_idx, chain, target,
    )))
}

/// Full column of `reference` values over every observation.
pub fn ts_column(dataset: &StataDataset, reference: &TsVarRef) -> Result<ColumnData, SessionError> {
    shared_ts_column(dataset, reference).map(Arc::unwrap_or_clone)
}

/// All that the values of a lagged column depend on. The cells are given by their tokens
/// ([`StataVariable::cells_epoch`]).
#[derive(PartialEq)]
pub(super) struct LagSource {
    chain: TsChain,
    variable: u64,
    time: u64,
    panel: Option<u64>,
    delta: u64,
}

/// The lagged columns that the last commands asked for, the latest one at the end. One that was asked
/// for only once is not there itself.
pub(super) type LaggedColumns = Derived<Vec<(LagSource, Option<Arc<ColumnData>>)>>;

/// Shorter columns are computed again each time.
const MIN_KEPT_ROWS: usize = 1024;
/// The number of lagged columns that are kept at one time, and how much memory they may take.
const MAX_KEPT_COLUMNS: usize = 8;
const MAX_KEPT_BYTES: usize = 1 << 28;

/// [`ts_column`], which a loop over groups asks for in every round (`regress y L.x if id == 7`): from
/// the second time on the data keep the column until its cells change.
fn shared_ts_column(
    dataset: &StataDataset,
    reference: &TsVarRef,
) -> Result<Arc<ColumnData>, SessionError> {
    let var_idx = resolve_ts_base_var_index(dataset, &reference.var)?;
    let layout = resolve_layout(dataset)?;
    let compute = || {
        Arc::new(compute_ts_column(
            dataset,
            &layout,
            var_idx,
            &reference.chain,
        ))
    };
    if dataset.n_obs() < MIN_KEPT_ROWS {
        return Ok(compute());
    }
    let cells_of = |column: usize| dataset.variables()[column].cells_epoch();
    let source = LagSource {
        chain: reference.chain.clone(),
        variable: cells_of(var_idx),
        time: cells_of(layout.time_idx),
        panel: layout.panel_idx.map(cells_of),
        delta: layout.delta.to_bits(),
    };
    let mut kept = dataset.lagged_columns.0.borrow_mut();
    let known = kept.iter().position(|(of, _)| *of == source);
    let (is_new, found) = match known {
        Some(at) => (false, kept.remove(at).1),
        None => (true, None),
    };
    let column = found.unwrap_or_else(compute);
    // Nobody asks for cells again that are gone. What the others hold is not read here.
    let is_current = |of: &LagSource| {
        let has = |cells: u64| dataset.tokens_unnoted().any(|token| token == cells);
        has(of.variable) && has(of.time) && of.panel.is_none_or(has)
    };
    kept.retain(|(of, _)| is_current(of));
    kept.push((source, (!is_new).then(|| Arc::clone(&column))));
    let bytes = |kept: &[(LagSource, Option<Arc<ColumnData>>)]| -> usize {
        let columns = kept.iter().filter_map(|(_, column)| column.as_ref());
        columns.map(|column| column.bytes()).sum()
    };
    while kept.len() > MAX_KEPT_COLUMNS || bytes(&kept) > MAX_KEPT_BYTES {
        kept.remove(0);
    }
    Ok(column)
}

fn compute_ts_column(
    dataset: &StataDataset,
    layout: &TsLayout,
    var_idx: usize,
    chain: &TsChain,
) -> ColumnData {
    let n = dataset.n_obs();
    let is_double = matches!(
        dataset.variables()[var_idx].storage_type(),
        StataStorageType::Long | StataStorageType::Double
    );
    let term = BoundTsRef::new(*layout, var_idx, chain);
    if term.takes_blocks() {
        let mut values = vec![0.0; n];
        term.reader(n, |idx| dataset.variables()[idx].data())
            .fill(0, &mut values);
        let values = values.into_iter().map(PackedDouble::from_raw);
        return if is_double {
            ColumnData::Double(values.collect())
        } else {
            ColumnData::Float(values.map(PackedDouble::to_packed_float).collect())
        };
    }
    let mut subtractions = 0usize;
    let values = chain_column(dataset, layout, var_idx, chain, &mut subtractions);
    let layers = chain.diff as usize + chain.seasonal.len();
    debug_assert!(
        subtractions <= n * layers,
        "{subtractions} > {n} * {layers}"
    );
    let values = values.into_iter();
    if is_double {
        ColumnData::Double(values.map(StataNum::to_packed_double).collect())
    } else {
        ColumnData::Float(values.map(StataNum::to_packed_float).collect())
    }
}

/// Half-open row ranges of the panels (runs of equal panel values; the data are sorted by
/// `panelvar timevar`), or the whole dataset without a panel variable.
fn panel_segments(dataset: &StataDataset, layout: &TsLayout) -> Vec<(usize, usize)> {
    let n = dataset.n_obs();
    let Some(pidx) = layout.panel_idx else {
        return if n == 0 { Vec::new() } else { vec![(0, n)] };
    };
    let col = dataset.variables()[pidx].data();
    let mut segments = Vec::new();
    let mut lo = 0usize;
    for row in 1..n {
        if col.cmp_rows(row, row - 1) != Ordering::Equal {
            segments.push((lo, row));
            lo = row;
        }
    }
    if n > 0 {
        segments.push((lo, n));
    }
    segments
}

/// Panel time-index map for one period offset: for every row, the row of the same panel whose
/// time is exactly the target `t - periods*delta` ([`shift_target`]; the first such row, as
/// [`TsReader::link`] resolves it) under the [`self_link_allowed`] rule, or `None` when the target
/// is absent from the panel (a calendar gap, or before/after the panel's history). Missing times
/// go by [`missing_time_link`]. Times ascend within a panel and the targets never descend with them
/// (double rounding is monotone, so this holds beyond `2^53` too), so one linear two-pointer pass
/// per panel builds the map in `O(n)` for every finite time column.
fn time_links(
    time_col: &ColumnData,
    segments: &[(usize, usize)],
    delta: f64,
    periods: i64,
) -> Vec<Option<usize>> {
    let n = segments.last().map_or(0, |&(_, hi)| hi);
    let mut links = vec![None; n];
    for &(lo, hi) in segments {
        let mut j = lo;
        for (row, link) in links.iter_mut().enumerate().take(hi).skip(lo) {
            let time = num_at(time_col, row);
            let StataNum::Finite(t) = time else {
                let in_run = |r: usize| (lo..hi).contains(&r) && num_at(time_col, r) == time;
                *link = missing_time_link(row, periods, n, in_run);
                continue;
            };
            let target = shift_target(t, periods, delta);
            while j < hi && matches!(num_at(time_col, j), StataNum::Finite(tj) if tj < target) {
                j += 1;
            }
            if j < hi
                && num_at(time_col, j) == StataNum::Finite(target)
                && (j != row || self_link_allowed(row, periods, n))
            {
                *link = Some(j);
            }
        }
    }
    links
}

/// One difference layer over the whole column: `out[r] = layer[r] - layer[back[r]]`, missing when
/// either operand is. Exactly one subtraction per observation with both operands present.
fn difference_layer(
    layer: &[Option<f64>],
    back: &[Option<usize>],
    subtractions: &mut usize,
) -> Vec<Option<f64>> {
    layer
        .iter()
        .zip(back)
        .map(|(&now, &before)| {
            let (now, before) = (now?, layer[before?]?);
            *subtractions += 1;
            Some(now - before)
        })
        .collect()
}

/// Evaluate `chain` on column `var_idx` for every observation at once, counting the
/// subtractions performed in `subtractions`.
///
/// `D^diff` is built layer by layer across the column (`layer 0 -> 1 -> ... -> diff`), each layer
/// one pass `D^m[r] = D^(m-1)[r] - D^(m-1)[r(t - delta)]` through the panel time-index map, so a
/// column costs `O(n * diff)` arithmetic (at most `n` subtractions per layer). The seasonal
/// differences are further layers through the `t - s*delta` maps (largest period first,
/// [`seasonal_order`]), and the net shift is a final gather through the `t - shift*delta` map.
/// This layering is Stata's own definition of the chain, so it holds for every finite time
/// column, including times at or beyond `±2^53` whose link targets round: there is no per-row
/// fallback, and every subtraction is counted. Each layer performs the same subtractions as
/// [`eval_chain`]'s difference triangle, so results are bit-identical to [`eval_at`], including
/// panel boundaries, `delta()`, calendar-gap missingness and rounded links.
fn chain_column(
    dataset: &StataDataset,
    layout: &TsLayout,
    var_idx: usize,
    chain: &TsChain,
    subtractions: &mut usize,
) -> Vec<StataNum> {
    let n = dataset.n_obs();
    let missing = StataNum::Missing(StataMissing::Dot);
    let var_col = dataset.variables()[var_idx].data();
    if !var_col.storage_type().is_numeric() {
        return vec![missing; n];
    }
    if chain.is_identity() {
        return (0..n).map(|row| num_at(var_col, row)).collect();
    }
    let time_col = dataset.variables()[layout.time_idx].data();
    let segments = panel_segments(dataset, layout);
    let links = |periods: i64| time_links(time_col, &segments, layout.delta, periods);
    if chain.is_pure_shift() {
        // Shifted values are copied verbatim (extended missing values included).
        return links(chain.shift)
            .into_iter()
            .map(|r| r.map_or(missing, |r| num_at(var_col, r)))
            .collect();
    }
    // Layer 0: the value at each observation.
    let mut layer: Vec<Option<f64>> = (0..n).map(|row| num_at(var_col, row).finite()).collect();
    if chain.diff > 0 {
        let previous = links(1);
        for _ in 0..chain.diff {
            layer = difference_layer(&layer, &previous, subtractions);
        }
    }
    for s in seasonal_order(&chain.seasonal) {
        layer = difference_layer(&layer, &links(i64::from(s)), subtractions);
    }
    if chain.shift != 0 {
        layer = links(chain.shift)
            .into_iter()
            .map(|r| r.and_then(|r| layer[r]))
            .collect();
    }
    layer
        .into_iter()
        .map(|v| v.map_or(missing, StataNum::from_f64))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Temporary estimation columns
// ---------------------------------------------------------------------------------------------

/// Add a temporary column (named by the canonical term) for every time-series name in `names`
/// that is not already present. Plain names are ignored. Rejects string base variables with
/// `r(109)` (type mismatch), matching Stata 19.5 command varlists (`list L.s`, `summarize L.s`,
/// `collapse (count) L.s`, `twoway line L.s t`).
pub fn materialize_ts_columns(
    session: &mut StataSession,
    names: &[String],
) -> Result<(), SessionError> {
    for name in names {
        let Some(reference) = parse_ts_varname(name) else {
            continue;
        };
        if reference.chain.is_identity() {
            continue;
        }
        let base_idx = resolve_ts_base_var_index(session.dataset(), &reference.var)?;
        if !session.dataset().variables()[base_idx]
            .storage_type()
            .is_numeric()
        {
            return Err(SessionError::type_mismatch(format!(
                "time-series operators not allowed on string variable {}",
                reference.var
            )));
        }
        let canonical = reference.canonical_name();
        if session.dataset().variable_index(&canonical).is_some() {
            continue;
        }
        debug_assert!(
            TS_SCOPE_DEPTH.with(|d| d.get() > 0),
            "materialize_ts_columns must be called inside with_ts_columns (leaked {canonical})"
        );
        let col = shared_ts_column(session.dataset(), &reference)?;
        session
            .dataset_mut()
            .add_variable_unchecked_valid(StataVariable::with_arc(canonical, col))?;
    }
    Ok(())
}

/// The column that [`materialize_ts_columns`] adds under this `name`, made again. `None` if it adds
/// none.
pub(crate) fn temporary_column(dataset: &StataDataset, name: &str) -> Option<Arc<ColumnData>> {
    let reference = parse_ts_varname(name).filter(|reference| !reference.chain.is_identity())?;
    let base = resolve_ts_base_var_index(dataset, &reference.var).ok()?;
    let is_numeric = dataset.variables()[base].storage_type().is_numeric();
    is_numeric.then(|| shared_ts_column(dataset, &reference).ok())?
}

std::thread_local! {
    /// Active nesting depth of [`with_ts_columns`] on the current thread.
    static TS_SCOPE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether this thread runs a command that has temporary time-series columns.
pub(crate) fn is_in_ts_scope() -> bool {
    TS_SCOPE_DEPTH.with(|depth| depth.get() > 0)
}

struct TsScopeGuard;

impl Drop for TsScopeGuard {
    fn drop(&mut self) {
        TS_SCOPE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Remove every temporary time-series column; returns whether any column was removed.
pub fn drop_ts_columns(session: &mut StataSession) -> bool {
    drop_ts_columns_except(session, &std::collections::HashSet::new())
}

fn drop_ts_columns_except(
    session: &mut StataSession,
    keep: &std::collections::HashSet<String>,
) -> bool {
    let names: Vec<String> = session
        .dataset()
        .variables()
        .iter()
        .filter(|v| v.name.contains('.') && !keep.contains(&v.name))
        .map(|v| v.name.clone())
        .collect();
    for name in &names {
        let _ = session.dataset_mut().remove_variable(name);
    }
    !names.is_empty()
}

/// Run `f` with temporary time-series columns allowed; every column added during `f` is removed
/// afterwards (on success or error). Re-entrant: nested scopes keep dotted columns materialized
/// by outer scopes so the outermost `data_unchanged` scope always drops them and restores a
/// clean `c(changed) == 0` state (`correlate L.x x`), while an outermost scope drops every
/// dotted column so leaked temporary columns can never survive into user datasets.
pub fn with_ts_columns<T>(
    session: &mut StataSession,
    data_unchanged: bool,
    f: impl FnOnce(&mut StataSession) -> Result<T, SessionError>,
) -> Result<T, SessionError> {
    let was_dirty = session.dataset().is_dirty();
    let outer_depth = TS_SCOPE_DEPTH.with(|d| {
        let cur = d.get();
        d.set(cur + 1);
        cur
    });
    let _guard = TsScopeGuard;
    let pre_existing: std::collections::HashSet<String> = if outer_depth > 0 {
        session
            .dataset()
            .variables()
            .iter()
            .filter(|v| v.name.contains('.'))
            .map(|v| v.name.clone())
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    let result = f(session);
    let removed = if outer_depth > 0 {
        drop_ts_columns_except(session, &pre_existing)
    } else {
        drop_ts_columns(session)
    };
    if removed && !was_dirty && (data_unchanged || result.is_err()) {
        session.dataset_mut().mark_clean();
    }
    result
}

// ---------------------------------------------------------------------------------------------
// Command varlist TS rewriting (`summarize`, `list`, `pwcorr`, `correlate`, `xtsum`,
// `dfuller`, `pperron`, `corrgram`, `collapse`, `twoway`/`tsline`)
// ---------------------------------------------------------------------------------------------

/// Expand a TS operator prefix (`d`, `L2`, `L.D`, `L(1/2)`, `L(0/2).D`) into one or more
/// normalized [`TsChain`]s. Returns `None` if `prefix` is not a valid pure time-series operator.
fn expand_ts_prefix_chains(prefix: &str) -> Option<Vec<TsChain>> {
    // Black-box Stata 19.5: one number list at most, `L(1)F(1).x` is an error.
    if prefix.is_empty() || crate::runtime::ado_loader::n_ts_number_lists(prefix) > 1 {
        return None;
    }
    let mut chains: Vec<Vec<TsOperator>> = vec![Vec::new()];
    // Split on top-level `.` outside `(...)`.
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut chunks = Vec::new();
    for (i, ch) in prefix.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => {
                chunks.push(&prefix[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    chunks.push(&prefix[start..]);

    for chunk in chunks {
        // `L(-1/1)` is a lead, the variable itself and a lag.
        let mut more = Vec::new();
        for operators in crate::runtime::ado_loader::expand_ts_ops(chunk)? {
            more.push(match &*operators {
                "" => Vec::new(),
                operators => parse_op_chunk(operators)?,
            });
        }
        let with_more = |chain: Vec<TsOperator>| {
            more.iter()
                .map(move |ops| [&chain[..], ops].concat())
                .collect::<Vec<_>>()
        };
        chains = chains.into_iter().flat_map(with_more).collect();
    }

    Some(
        chains
            .into_iter()
            .map(|ops| TsChain::from_ops(&ops))
            .collect(),
    )
}

fn last_top_level_dot_ts(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut last = None;
    for (i, ch) in text.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            '.' if depth == 0 => last = Some(i),
            _ => {}
        }
    }
    last
}

/// Black-box Stata 19.5: the dot behind the number list of an operator may be left out, `L(1/2)x`
/// is `L(1/2).x` and `L(1/2)(x z)` is `L(1/2).(x z)`. Puts it into each word of `list`. `L(x)z` has
/// no number list, it is `L.x z`.
pub(crate) fn dot_number_lists(list: &str) -> String {
    let mut words = Vec::new();
    let mut at = 0;
    while at < list.len() {
        let end = next_paren_aware_token(list, at);
        words.push(dot_number_list(&list[at..end]));
        at = end + 1;
    }
    words.join(" ")
}

fn dot_number_list(token: &str) -> String {
    let with_dot = || {
        let open = token.find('(')?;
        let operators = token[..open]
            .bytes()
            .all(|b| b"LFDSlfdsci0123456789.".contains(&b));
        let bytes = token.as_bytes();
        let close = crate::estimation::postest::matching_close(bytes, open, b'(', b')')?;
        let (list, names) = token.split_at(close + 1);
        let glued = !names.is_empty() && !names.starts_with('#');
        let is_list = |at: usize| crate::runtime::ado_loader::expand_ts_ops(&list[at..]).is_some();
        (operators && glued && last_top_level_dot_ts(names).is_none() && is_list(open.max(1) - 1))
            .then(|| format!("{list}.{names}"))
    };
    with_dot().unwrap_or_else(|| token.to_string())
}

type TsVarlistExpansion = (Vec<String>, Vec<String>);

/// Expand a single TS-operated varlist token (`d.x`, `L(1/2).x`, `L.x*`, `L.(x1 x2)`, `d.abbr`)
/// into `(rewritten_tokens, ts_temp_columns_to_materialize)`. Returns `Ok(None)` for non-TS tokens.
fn expand_ts_varlist_token(
    dataset: &StataDataset,
    tok: &str,
) -> Result<Option<TsVarlistExpansion>, SessionError> {
    let Some(dot) = last_top_level_dot_ts(tok) else {
        return Ok(None);
    };
    let (ops_prefix, tail) = (&tok[..dot], &tok[dot + 1..]);
    if !ops_prefix.contains('#') && crate::runtime::ado_loader::n_ts_number_lists(ops_prefix) > 1 {
        return Err(SessionError::syntax(format!("{tok} invalid name")));
    }
    let Some(chains) = expand_ts_prefix_chains(ops_prefix) else {
        return Ok(None);
    };

    let vars: Vec<String> = if tail.starts_with('(') && tail.ends_with(')') && tail.len() >= 2 {
        let inner = &tail[1..tail.len() - 1];
        let mut expanded = Vec::new();
        for piece in inner.split_whitespace() {
            if piece.contains(['*', '?', '~', '-']) {
                expanded.extend(crate::commands::resolve_varlist(dataset, piece, false)?);
            } else if is_identifier(piece) {
                let resolved = resolve_ts_base_var_index(dataset, piece).map_or_else(
                    |_| piece.to_string(),
                    |idx| dataset.variables()[idx].name.clone(),
                );
                expanded.push(resolved);
            } else {
                return Ok(None);
            }
        }
        expanded
    } else if !tail.contains(['(', ')']) && tail.contains(['*', '?', '~', '-']) {
        crate::commands::resolve_varlist(dataset, tail, false)?
    } else if is_identifier(tail) {
        let resolved = resolve_ts_base_var_index(dataset, tail).map_or_else(
            |_| tail.to_string(),
            |idx| dataset.variables()[idx].name.clone(),
        );
        vec![resolved]
    } else {
        return Ok(None);
    };

    let mut rewritten = Vec::with_capacity(chains.len() * vars.len());
    let mut terms = Vec::new();
    // Black-box Stata 19.5: `L(1/2).(y x)` is `L.y L2.y L.x L2.x`.
    for var in &vars {
        for chain in &chains {
            if chain.is_identity() {
                rewritten.push(var.clone());
            } else {
                let canon = TsVarRef {
                    chain: chain.clone(),
                    var: var.clone(),
                }
                .canonical_name();
                rewritten.push(canon.clone());
                terms.push(canon);
            }
        }
    }
    Ok(Some((rewritten, terms)))
}

/// Split leading varlist tokens up to top-level `if`, `in`, or `[`, keeping parenthesized groups
/// (`L(1/2).x`, `L.(x1 x2)`) intact.
fn next_paren_aware_token(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let mut idx = start;
    let mut depth = 0usize;
    while idx < bytes.len() {
        match bytes[idx] {
            b'(' => {
                depth += 1;
                idx += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                idx += 1;
            }
            b if b.is_ascii_whitespace() && depth == 0 => break,
            _ => idx += 1,
        }
    }
    idx
}

/// Rewrite time-series operator tokens (`d.x`, `L(1/2).x`, `L.x*`, `L.(x1 x2)`, `d.abbr`) in a
/// command's leading varlist to canonical temporary-column names. Returns `Ok(None)` when the
/// varlist contains no TS operator tokens.
///
/// Whenever any TS token is present, plain wildcard/range tokens (`*`, `*x`, `x?`, `a-c`, `_all`)
/// in the same varlist are expanded against `dataset` up front so temporary TS columns never leak
/// into downstream wildcard resolution (`corr *x L.x`, `summarize L.x *`, `pwcorr L.x *`).
pub(crate) fn rewrite_ts_varlist(
    dataset: &StataDataset,
    rest: &str,
    numeric_only_wildcards: bool,
) -> Result<Option<(String, Vec<String>)>, SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let bytes = main.as_bytes();
    let mut idx = 0usize;
    let mut varlist_end = main.len();
    // Collect `(leading_ws, token_or_expanded, was_ts)` before deciding whether to expand plain
    // wildcards against the pre-materialization dataset.
    let mut parts: Vec<(&str, String, bool)> = Vec::new();
    let mut terms = Vec::new();
    let mut any_rewritten = false;
    while idx < bytes.len() {
        let ws_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() {
            break;
        }
        let start = idx;
        idx = next_paren_aware_token(main, start);
        let tok = &main[start..idx];
        if tok == "if" || tok.starts_with("if(") || tok == "in" || tok.starts_with('[') {
            varlist_end = ws_start;
            break;
        }
        let ws = &main[ws_start..start];
        if let Some((expanded, ts_terms)) = expand_ts_varlist_token(dataset, tok)? {
            any_rewritten = true;
            parts.push((ws, expanded.join(" "), true));
            terms.extend(ts_terms);
        } else {
            parts.push((ws, tok.to_string(), false));
        }
    }
    if !any_rewritten {
        return Ok(None);
    }
    let mut out = String::new();
    for (ws, tok, is_ts) in parts {
        out.push_str(ws);
        if !is_ts
            && !tok.contains(['.', '(', ')'])
            && (tok == "_all" || tok.contains(['*', '?', '~', '-']))
            && let Ok(mut expanded) = crate::commands::resolve_varlist(dataset, &tok, false)
        {
            if numeric_only_wildcards {
                expanded.retain(|v| {
                    dataset
                        .variable(v)
                        .is_some_and(|var| var.storage_type().is_numeric())
                });
            }
            out.push_str(&expanded.join(" "));
        } else {
            out.push_str(&tok);
        }
    }
    terms.sort();
    terms.dedup();
    out.push_str(&main[varlist_end.min(main.len())..]);
    if !opts.trim().is_empty() {
        out.push_str(", ");
        out.push_str(opts);
    }
    Ok(Some((out, terms)))
}

/// Tokenize the leading clause of `collapse`, splitting a leading `(stat)` group even when
/// attached directly to the following varname (`(mean)L.x (sd)sx=L.x`) while preserving Stata's
/// rejection of missing spaces before a subsequent `(stat)`.
fn next_collapse_token(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    if bytes.get(start) == Some(&b'(') {
        let mut idx = start + 1;
        let mut depth = 1usize;
        while idx < bytes.len() && depth > 0 {
            match bytes[idx] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            idx += 1;
        }
        return idx;
    }
    next_paren_aware_token(text, start)
}

/// The variable `word` of `collapse new=word` when it has time-series operators: its name and the
/// temporary columns it needs.
///
/// Black-box Stata 19.5: `new=` takes one variable without a wildcard, a range or a list, so that
/// `L.x*`, `L.x-z` and `L.(x z)` are r(198), also where they find one variable. A number list of
/// several numbers in front of one variable is r(103).
fn expand_ts_source(
    dataset: &StataDataset,
    word: &str,
) -> Result<Option<(String, Vec<String>)>, SessionError> {
    let Some((names, terms)) = expand_ts_varlist_token(dataset, word)? else {
        return Ok(None);
    };
    let source = &word[last_top_level_dot_ts(word).map_or(0, |dot| dot + 1)..];
    if word.contains(char::is_whitespace) || source.contains(['*', '?', '-']) {
        return Err(SessionError::syntax(format!("{word} invalid name")));
    }
    let name = source.trim_matches(['(', ')']);
    let at = resolve_ts_base_var_index(dataset, name)?;
    if !dataset.variables()[at].storage_type().is_numeric() {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    match &names[..] {
        [name] => Ok(Some((name.clone(), terms))),
        _ => Err(SessionError::runtime(103, "too many variables specified")),
    }
}

/// Rewrite TS-operated source variables in `collapse (stat) [target=]tsvar ...` (black-box Stata
/// 19.5: bare `d.my_x` defaults its output variable name to `Dmy_x` = canonical TS name without
/// `.`, while `dx = d.my_x` keeps `dx`).
pub(crate) fn rewrite_ts_collapse(
    dataset: &StataDataset,
    rest: &str,
) -> Result<Option<(String, Vec<String>)>, SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let bytes = main.as_bytes();
    let mut idx = 0usize;
    let mut varlist_end = main.len();
    let mut out = String::new();
    let mut terms = Vec::new();
    let mut any_rewritten = false;
    let mut after_eq = false;
    while idx < bytes.len() {
        let ws_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() {
            break;
        }
        let start = idx;
        idx = next_collapse_token(main, start);
        let tok = &main[start..idx];
        if tok == "if" || tok.starts_with("if(") || tok == "in" || tok.starts_with('[') {
            varlist_end = ws_start;
            break;
        }
        let ws = &main[ws_start..start];
        if ws.is_empty() && !out.is_empty() && !out.ends_with([' ', '\t']) {
            out.push(' ');
        } else {
            out.push_str(ws);
        }
        if tok == "=" {
            out.push('=');
            after_eq = true;
            continue;
        }
        if tok.starts_with('(') && tok.ends_with(')') {
            out.push_str(tok);
            after_eq = false;
            continue;
        }
        if let Some((lhs, rhs)) = tok.split_once('=') {
            let rhs_trim = rhs.trim();
            if rhs_trim.is_empty() {
                out.push_str(tok);
                after_eq = true;
                continue;
            }
            if let Some((one, ts_terms)) = expand_ts_source(dataset, rhs_trim)? {
                any_rewritten = true;
                out.push_str(lhs);
                out.push('=');
                out.push_str(&one);
                terms.extend(ts_terms);
                after_eq = false;
                continue;
            }
            out.push_str(tok);
            after_eq = false;
            continue;
        }
        if after_eq && let Some((one, ts_terms)) = expand_ts_source(dataset, tok)? {
            any_rewritten = true;
            out.push_str(&one);
            terms.extend(ts_terms);
            after_eq = false;
            continue;
        }
        if let Some((expanded, ts_terms)) = expand_ts_varlist_token(dataset, tok)? {
            any_rewritten = true;
            let mut pairs = Vec::with_capacity(expanded.len());
            for item in &expanded {
                let name = item.rsplit('.').next().unwrap_or(item);
                let variable = dataset.variable(name);
                if variable.is_some_and(|v| !v.storage_type().is_numeric()) {
                    return Err(SessionError::runtime(109, "type mismatch"));
                }
                if item.contains('.') {
                    let target = item.replace('.', "");
                    pairs.push(format!("{target}={item}"));
                } else {
                    pairs.push(item.clone());
                }
            }
            out.push_str(&pairs.join(" "));
            terms.extend(ts_terms);
            after_eq = false;
            continue;
        }
        out.push_str(tok);
        after_eq = false;
    }
    if !any_rewritten {
        return Ok(None);
    }
    terms.sort();
    terms.dedup();
    out.push_str(&main[varlist_end.min(main.len())..]);
    if !opts.trim().is_empty() {
        out.push_str(", ");
        out.push_str(opts);
    }
    Ok(Some((out, terms)))
}

/// The variables under time-series operators in `list`, a list of variables of a graph command
/// (with groups in parentheses and statistics such as `(mean)`): the list with the names of their
/// temporary columns, and the columns it needs.
pub(crate) fn rewrite_ts_list(
    dataset: &StataDataset,
    list: &str,
) -> Result<(String, Vec<String>), SessionError> {
    let mut out = String::with_capacity(list.len());
    let mut terms = Vec::new();
    let mut rest = list;
    while let Some(first) = rest.chars().next() {
        let mut depth = 0usize;
        // A blank or a parenthesis, or a word with its own parentheses (`L(1/2).x`, `L.(x y)`).
        let end = if first.is_whitespace() || matches!(first, '(' | ')') {
            first.len_utf8()
        } else {
            let after = rest.find(|c: char| match c {
                '(' => {
                    depth += 1;
                    false
                }
                ')' if depth > 0 => {
                    depth -= 1;
                    false
                }
                _ => depth == 0 && (c.is_whitespace() || c == ')'),
            });
            after.unwrap_or(rest.len())
        };
        let (word, tail) = rest.split_at(end);
        if let Some((names, columns)) = expand_ts_varlist_token(dataset, word)? {
            out.push_str(&names.join(" "));
            terms.extend(columns);
        } else {
            out.push_str(word);
        }
        rest = tail;
    }
    terms.sort();
    terms.dedup();
    Ok((out, terms))
}

// ---------------------------------------------------------------------------------------------
// Dataset commands
// ---------------------------------------------------------------------------------------------

/// Command words (already lowercased) routed to [`exec_ts_command`].
#[must_use]
pub fn is_ts_command(cmd_lower: &str) -> bool {
    matches!(cmd_lower, "tsfill" | "tsappend")
}

/// Execute a time-series dataset command (`tsfill`, `tsappend`).
pub fn exec_ts_command(
    session: &mut StataSession,
    command: &str,
    rest: &str,
) -> Result<(), SessionError> {
    let _ = (session, rest);
    Err(SessionError::not_implemented(format!(
        "{command} ({STUB_MODULE}::exec_ts_command)"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifts_from_missing_times_halve_the_way() {
        // Rows 4 to 13 of 60 have the same missing time; measured in Stata 19.5.
        let link = |row, periods| missing_time_link(row, periods, 60, |r| (4..=13).contains(&r));
        let of_run = |periods| {
            (4..=13)
                .map(|row| link(row, periods).unwrap_or(0))
                .collect::<Vec<_>>()
        };
        assert_eq!(of_run(1), [0, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(of_run(7), [0, 4, 4, 5, 4, 5, 6, 4, 5, 6]);
        assert_eq!(of_run(-5), [9, 10, 11, 12, 13, 11, 12, 13, 13, 0]);
        assert_eq!(link(9, i64::MIN), link(9, -51));
        // The first and the last row of the data are their own lag and lead.
        let all = |row, periods| missing_time_link(row, periods, 3, |_| true);
        assert_eq!([all(0, 1), all(2, -1)], [Some(0), Some(2)]);
    }

    #[test]
    fn dots_go_only_behind_number_lists() {
        for (list, dotted) in [
            ("L(1/2)x c.L(1(1)3)(x z)", "L(1/2).x c.L(1(1)3).(x z)"),
            (
                "L(x)#g d(x)z L(x z)g D(x)(z)",
                "L(x)#g d(x)z L(x z)g D(x)(z)",
            ),
            ("c.L(1)##g L(1/2).x (x z)g", "c.L(1)##g L(1/2).x (x z)g"),
        ] {
            assert_eq!(dot_number_lists(list), dotted);
        }
    }

    #[test]
    fn canonical_names_follow_stata_ordering() {
        let name = |t: &str| parse_ts_varname(t).map(|r| r.canonical_name());
        assert_eq!(name("L.x").as_deref(), Some("L.x"));
        assert_eq!(name("l1.x").as_deref(), Some("L.x"));
        assert_eq!(name("D.L.x").as_deref(), Some("LD.x"));
        assert_eq!(name("S2.D.x").as_deref(), Some("DS2.x"));
        assert_eq!(name("F.L2.x").as_deref(), Some("L.x"));
        assert_eq!(name("L.F.x").as_deref(), Some("x"));
        assert_eq!(name("D.D.x").as_deref(), Some("D2.x"));
        assert_eq!(name("F.D.x").as_deref(), Some("FD.x"));
        assert_eq!(name("L2.D.x").as_deref(), Some("L2D.x"));
        assert_eq!(name("x"), None);
        assert_eq!(name("c.x"), None);
        assert_eq!(name("i.g"), None);
    }

    /// Column-wise iterative differencing `D^m[t] = D^(m-1)[t] - D^(m-1)[t-1]` over row order.
    fn iterative_difference(xs: &[Option<f64>], d: u32) -> Vec<Option<f64>> {
        let mut col = xs.to_vec();
        for _ in 0..d {
            col = (0..col.len())
                .map(|t| match t {
                    0 => None,
                    _ => Some(col[t]? - col[t - 1]?),
                })
                .collect();
        }
        col
    }

    fn series(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * i) % 17) as f64 * 1.5 - (i as f64).sqrt() + 0.1 * i as f64)
            .collect()
    }

    fn session_with(script: &str) -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session.run_script(script).expect("setup script");
        session
    }

    /// `r(rho)` belongs to the first two terms; the numbers are Stata 19.5's.
    #[test]
    fn a_list_holds_every_lag_of_its_first_variable_first() {
        session_with(
            "set obs 60\ngen t = _n\ntsset t
gen x = 20 + mod(_n * 17, 41)\ngen y = 5 + mod(_n * 13, 29)
correlate L(1/2).(y x)\nassert abs(r(rho) + .485714) < 1e-6
correlate L(0/1).(y x)\nassert abs(r(rho) + .480260) < 1e-6
correlate LD(1/2).(y x)\nassert abs(r(rho) - .958830) < 1e-6
collapse (mean) L(1/2).(y x)\nunab all : _all\nassert \"`all'\" == \"Ly L2y Lx L2x\"",
        );
    }

    fn ts_values(session: &StataSession, term: &str) -> Vec<Option<f64>> {
        let reference = parse_ts_varname(term).expect("time-series term");
        let col = ts_column(session.dataset(), &reference).expect("ts column");
        (0..session.dataset().n_obs())
            .map(|r| col.get_num(r).and_then(StataNum::finite))
            .collect()
    }

    #[test]
    fn a_lagged_column_is_kept_from_the_second_request_on() {
        let mut session = session_with(
            "set obs 1200\ngen t = _n\ntsset t\ngen double x = mod(_n * 17, 41)\ngen y = x + 1",
        );
        let ask = |session: &StataSession, term: &str| {
            let reference = parse_ts_varname(term).expect("time-series term");
            shared_ts_column(session.dataset(), &reference).expect("ts column")
        };
        let first = ask(&session, "L.x");
        let second = ask(&session, "L.x");
        assert!(!Arc::ptr_eq(&first, &second), "one request keeps nothing");
        assert!(Arc::ptr_eq(&second, &ask(&session, "L.x")));
        assert!(*first == *second);
        // Other variables do not matter, the cells and the time do.
        session
            .run_script("replace y = 0 in 5\ngen z = 1")
            .expect("changes");
        assert!(Arc::ptr_eq(&second, &ask(&session, "L.x")));
        for change in [
            "replace x = 5 in 7",
            "replace t = 5000 in 1200\nsort t",
            "replace t = 2 * t\ntsset t, delta(2)",
        ] {
            let before = ask(&session, "L.x");
            session.run_script(change).expect(change);
            let after = ask(&session, "L.x");
            assert!(!Arc::ptr_eq(&before, &after), "{change}");
            let fresh = ask(&session.clone(), "L.x");
            assert!(*after == *fresh, "{change}");
        }
        // Not more than a few are kept.
        for lag in (1..=20).chain(1..=20) {
            ask(&session, &format!("L{lag}.x"));
        }
        let kept = session.dataset().lagged_columns.0.borrow().len();
        assert_eq!(kept, MAX_KEPT_COLUMNS);
    }

    #[test]
    fn high_order_difference_reads_each_leaf_once_and_matches_iterative_differencing() {
        use std::cell::Cell;
        let xs = series(40);
        let d = 25u32;
        let expected = iterative_difference(&xs.iter().copied().map(Some).collect::<Vec<_>>(), d);
        // Rows are consecutive periods: row `r`'s `p`-period lag is row `r - p`.
        let (values, links) = (Cell::new(0usize), Cell::new(0usize));
        let link = |r: usize, p: i64| -> Option<usize> {
            links.set(links.get() + 1);
            let idx = r as i64 - p;
            (0..xs.len() as i64).contains(&idx).then_some(idx as usize)
        };
        let value = |r: usize| -> Option<f64> {
            values.set(values.get() + 1);
            Some(xs[r])
        };
        for (t, want) in expected.iter().enumerate() {
            values.set(0);
            links.set(0);
            let got = eval_chain(t, d, &[], &link, &value);
            // The recursive definition would read 2^25 leaves per observation.
            assert!(
                values.get() <= d as usize + 1,
                "t={t}: {} reads",
                values.get()
            );
            assert!(links.get() <= d as usize, "t={t}: {} links", links.get());
            assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "t={t}");
        }
        // Seasonal chains memoize per row: D2S3S2 at row 30 evaluates `D2` at 4 rows (3 reads
        // each) and S3 (innermost, [`seasonal_order`]) at 2.
        values.set(0);
        let got = eval_chain(30, 2, &seasonal_order(&[2, 3]), &link, &value);
        assert!(values.get() <= 12, "{} reads", values.get());
        let x = |o: usize| xs[30 - o];
        let d2 = |o: usize| (x(o) - x(o + 1)) - (x(o + 1) - x(o + 2));
        let s3 = |o: usize| d2(o) - d2(o + 3);
        assert_eq!(got.map(f64::to_bits), Some((s3(0) - s3(2)).to_bits()));
        assert_eq!(
            got,
            eval_chain(30, 2, &seasonal_order(&[3, 2]), &link, &value)
        );
    }

    /// Bit-exact identity of a value (finite bits or the missing code).
    fn num_key(v: StataNum) -> String {
        match v {
            StataNum::Finite(f) => format!("{:016x}", f.to_bits()),
            StataNum::Missing(m) => format!("{m:?}"),
        }
    }

    /// Reference: iterative differencing on calendar time, layer by layer over a
    /// `(panel, time) -> row` map, `D^m(p, t) = D^(m-1)(p, t) - D^(m-1)(p, t - delta)` with
    /// `t - delta` in double precision, where an observation is its own lag only as the first
    /// observation (`rows` in dataset order; independent of both evaluators).
    fn calendar_difference(
        rows: &[(f64, f64, Option<f64>)],
        delta: f64,
        d: u32,
    ) -> Vec<Option<f64>> {
        let index: HashMap<(u64, u64), usize> = rows
            .iter()
            .enumerate()
            .map(|(i, &(p, t, _))| ((p.to_bits(), t.to_bits()), i))
            .collect();
        let mut layer: Vec<Option<f64>> = rows.iter().map(|r| r.2).collect();
        for _ in 0..d {
            layer = rows
                .iter()
                .enumerate()
                .map(|(i, &(p, t, _))| {
                    let j = *index.get(&(p.to_bits(), (t - delta).to_bits()))?;
                    if j == i && i != 0 {
                        return None;
                    }
                    Some(layer[i]? - layer[j]?)
                })
                .collect();
        }
        layer
    }

    #[test]
    fn d20_column_is_o_n_d_and_bit_identical_across_panels_and_calendar_gaps() {
        // 100 observations in three panels: panel 1 has a calendar gap at period 23, panel 2 a
        // missing value at period 3, panel 3 starts at period 3. Checked under delta(1) and
        // delta(2) (times are period * delta).
        let mut layout_rows: Vec<(u32, u32)> = Vec::new();
        layout_rows.extend((1..=46).filter(|&k| k != 23).map(|k| (1, k)));
        layout_rows.extend((1..=30).map(|k| (2, k)));
        layout_rows.extend((3..=27).map(|k| (3, k)));
        let n = layout_rows.len();
        assert_eq!(n, 100);
        for delta in [1u32, 2] {
            let mut script =
                format!("clear\nset obs {n}\ngen id = .\ngen t = .\ngen double x = .\n");
            for (i, &(id, k)) in layout_rows.iter().enumerate() {
                let v = ((i * i) % 17) as f64 * 1.5 - (i as f64).sqrt() + 0.1 * i as f64;
                let x = if (id, k) == (2, 3) {
                    ".".to_string()
                } else {
                    format!("{v:e}")
                };
                script.push_str(&format!(
                    "replace id = {id} in {r}\nreplace t = {t} in {r}\nreplace x = {x} in {r}\n",
                    r = i + 1,
                    t = k * delta
                ));
            }
            script.push_str(&format!("xtset id t, delta({delta})\n"));
            let session = session_with(&script);
            let dataset = session.dataset();
            let layout = resolve_layout(dataset).unwrap();
            assert_eq!(layout.delta, f64::from(delta));
            let var_idx = dataset.variable_index("x").unwrap();
            let col = |name: &str| {
                let data = dataset.variable(name).unwrap().data();
                (0..n)
                    .map(|r| data.get_num(r).and_then(StataNum::finite))
                    .collect::<Vec<_>>()
            };
            let (ids, times, xs) = (col("id"), col("t"), col("x"));
            let rows: Vec<(f64, f64, Option<f64>)> = (0..n)
                .map(|r| (ids[r].unwrap(), times[r].unwrap(), xs[r]))
                .collect();

            let chain = parse_ts_varname("D20.x").unwrap().chain;
            let mut subtractions = 0usize;
            let got = chain_column(dataset, &layout, var_idx, &chain, &mut subtractions);
            assert!(
                subtractions <= n * 20,
                "delta({delta}): {subtractions} subtractions for D20.x on {n} rows"
            );
            let per_row: Vec<String> = (0..n)
                .map(|r| num_key(eval_at(dataset, &layout, var_idx, &chain, r)))
                .collect();
            let reference: Vec<String> = calendar_difference(&rows, f64::from(delta), 20)
                .into_iter()
                .map(|v| {
                    v.map_or_else(
                        || num_key(StataNum::Missing(StataMissing::Dot)),
                        |f| num_key(StataNum::Finite(f)),
                    )
                })
                .collect();
            let got_keys: Vec<String> = got.iter().copied().map(num_key).collect();
            assert_eq!(
                got_keys, reference,
                "delta({delta}): D20.x vs iterative differencing"
            );
            assert_eq!(
                got_keys, per_row,
                "delta({delta}): D20.x vs per-row evaluation"
            );
            // Present exactly where 21 consecutive periods with values exist in one panel.
            let present: Vec<(u32, u32)> = (0..n)
                .filter(|&r| got[r].finite().is_some())
                .map(|r| layout_rows[r])
                .collect();
            let mut want: Vec<(u32, u32)> = vec![(1, 21), (1, 22), (1, 44), (1, 45), (1, 46)];
            want.extend((24..=30).map(|k| (2, k)));
            want.extend((23..=27).map(|k| (3, k)));
            assert_eq!(present, want, "delta({delta})");

            // Shifts, seasonal differences and leads take the same column path, bit-identically.
            for term in [
                "D.x",
                "L3.x",
                "F2.x",
                "FD20.x",
                "L2D3S4.x",
                "F3D2S1.x",
                "DS12.x",
                "S2S3.x",
                "D10.D10.S1.x",
            ] {
                let chain = parse_ts_varname(term).unwrap().chain;
                let mut count = 0usize;
                let got: Vec<String> = chain_column(dataset, &layout, var_idx, &chain, &mut count)
                    .into_iter()
                    .map(num_key)
                    .collect();
                let per_row: Vec<String> = (0..n)
                    .map(|r| num_key(eval_at(dataset, &layout, var_idx, &chain, r)))
                    .collect();
                assert_eq!(got, per_row, "delta({delta}): {term}");
                let layers = chain.diff as usize + chain.seasonal.len();
                assert!(
                    count <= n * layers,
                    "delta({delta}): {term}: {count} subtractions"
                );
            }
        }
    }

    #[test]
    fn d20_column_with_two_pow_53_times_is_o_n_d_on_every_path_and_matches_stata_links() {
        // a time column containing 2^53 used to send the whole column to the
        // per-row O(n * d^2) fallback. 100 observations in three panels: panel 1 starts the
        // dataset at -2^53, panel 2 is ordinary (periods 1..=30, missing value at period 3),
        // panel 3 runs up to 2^53 with a calendar gap at 2^53 - 23*delta, then on past it to
        // 2^53 + 8 (in steps of 2, where delta(1) targets round) and ends the dataset.
        const P: f64 = 9_007_199_254_740_992.0; // 2^53
        let term = |base: &str, k: i64| match k {
            0 => base.to_string(),
            k if k > 0 => format!("{base} + {k}"),
            k => format!("{base} - {}", -k),
        };
        for delta in [1i64, 2] {
            let mut layout_rows: Vec<(u32, String, f64)> = Vec::new();
            for k in 0..=20 {
                let t = term("-(2^53)", k * delta);
                layout_rows.push((1, t, -P + (k * delta) as f64));
            }
            for k in 1..=30 {
                layout_rows.push((2, (k * delta).to_string(), (k * delta) as f64));
            }
            for k in (-45..=0).filter(|&k| k != -23) {
                layout_rows.push((3, term("2^53", k * delta), P + (k * delta) as f64));
            }
            for j in 1..=4 {
                layout_rows.push((3, term("2^53", 2 * j), P + (2 * j) as f64));
            }
            let n = layout_rows.len();
            assert_eq!(n, 100);
            let mut script =
                format!("clear\nset obs {n}\ngen id = .\ngen double t = .\ngen double x = .\n");
            for (i, (id, t, _)) in layout_rows.iter().enumerate() {
                let v = ((i * i) % 17) as f64 * 1.5 - (i as f64).sqrt() + 0.1 * i as f64;
                let x = if *id == 2 && i == 21 + 2 {
                    ".".to_string()
                } else {
                    format!("{v:e}")
                };
                script.push_str(&format!(
                    "replace id = {id} in {r}\nreplace t = {t} in {r}\nreplace x = {x} in {r}\n",
                    r = i + 1
                ));
            }
            script.push_str(&format!("xtset id t, delta({delta})\n"));
            let session = session_with(&script);
            let dataset = session.dataset();
            let layout = resolve_layout(dataset).unwrap();
            assert_eq!(layout.delta, delta as f64);
            let var_idx = dataset.variable_index("x").unwrap();
            let col = |name: &str| {
                let data = dataset.variable(name).unwrap().data();
                (0..n)
                    .map(|r| data.get_num(r).and_then(StataNum::finite))
                    .collect::<Vec<_>>()
            };
            let (ids, times, xs) = (col("id"), col("t"), col("x"));
            for (r, row) in layout_rows.iter().enumerate() {
                assert_eq!(times[r].map(f64::to_bits), Some(row.2.to_bits()), "row {r}");
            }
            assert_eq!(times[n - 1], Some(P + 8.0));
            let rows: Vec<(f64, f64, Option<f64>)> = (0..n)
                .map(|r| (ids[r].unwrap(), times[r].unwrap(), xs[r]))
                .collect();
            let missing_key = num_key(StataNum::Missing(StataMissing::Dot));

            // D20.x: one counted pass per layer over the whole column, at most n * d = 2000
            // subtractions, bit-identical to iterative differencing and to per-row evaluation.
            let chain = parse_ts_varname("D20.x").unwrap().chain;
            let mut subtractions = 0usize;
            let got = chain_column(dataset, &layout, var_idx, &chain, &mut subtractions);
            assert!(
                subtractions <= n * 20 && subtractions <= 2000,
                "delta({delta}): {subtractions} subtractions for D20.x on {n} rows"
            );
            let got_keys: Vec<String> = got.iter().copied().map(num_key).collect();
            let reference: Vec<String> = calendar_difference(&rows, delta as f64, 20)
                .into_iter()
                .map(|v| v.map_or_else(|| missing_key.clone(), |f| num_key(StataNum::Finite(f))))
                .collect();
            assert_eq!(got_keys, reference, "delta({delta}): D20.x vs iterative");
            let per_row: Vec<String> = (0..n)
                .map(|r| num_key(eval_at(dataset, &layout, var_idx, &chain, r)))
                .collect();
            assert_eq!(got_keys, per_row, "delta({delta}): D20.x vs per-row");
            let row_of = |id: f64, t: f64| rows.iter().position(|r| (r.0, r.1) == (id, t));
            let at = |id: f64, t: f64| got[row_of(id, t).unwrap()].finite();
            // Panel 3 reaches 2^53 itself, and (delta(1)) rounded links past it: `t - 1` at
            // 2^53 + 2 is 2^53, while at 2^53 + 4 it rounds back to the observation itself.
            assert!(at(3.0, P).is_some(), "delta({delta}): D20.x at 2^53");
            assert!(at(3.0, P + 2.0).is_some(), "delta({delta})");
            assert_eq!(at(3.0, P + 4.0).is_some(), delta == 2, "delta({delta})");
            assert_eq!(at(3.0, P + 8.0).is_some(), delta == 2, "delta({delta})");
            // Panel 1 (delta(1)): the dataset's first observation is its own lag at -2^53.
            assert_eq!(
                got[0].finite(),
                (delta == 1).then_some(0.0),
                "delta({delta})"
            );
            assert_eq!(
                got[1..21].iter().filter(|v| v.finite().is_some()).count(),
                if delta == 1 { 20 } else { 1 },
                "delta({delta})"
            );

            // Shifts, leads, seasonal differences and mixed chains: column == per-row, with at
            // most one subtraction per observation per layer.
            for term in [
                "L.x",
                "F.x",
                "L3.x",
                "F2.x",
                "D.x",
                "LD.x",
                "FD20.x",
                "L2D3S4.x",
                "F3D2S1.x",
                "DS2.x",
                "S2S3.x",
                "S3S2.x",
                "D10.D10.S1.x",
            ] {
                let chain = parse_ts_varname(term).unwrap().chain;
                let mut count = 0usize;
                let got: Vec<String> = chain_column(dataset, &layout, var_idx, &chain, &mut count)
                    .into_iter()
                    .map(num_key)
                    .collect();
                let per_row: Vec<String> = (0..n)
                    .map(|r| num_key(eval_at(dataset, &layout, var_idx, &chain, r)))
                    .collect();
                assert_eq!(got, per_row, "delta({delta}): {term}");
                let layers = chain.diff as usize + chain.seasonal.len();
                assert!(
                    count <= n * layers,
                    "delta({delta}): {term}: {count} subtractions"
                );
            }

            // Links resolved as Stata 19.5 resolves them (black-box): `L.t`/`F.t` per row.
            let lt = ts_values(&session, "L.t");
            let ft = ts_values(&session, "F.t");
            let r = |t: f64| row_of(3.0, t).unwrap();
            if delta == 1 {
                assert_eq!(lt[r(P + 2.0)], Some(P), "t - 1 rounds to 2^53");
                assert_eq!(lt[r(P + 4.0)], None, "never its own lag mid-dataset");
                assert_eq!(lt[r(P + 6.0)], Some(P + 4.0));
                assert_eq!(ft[r(P)], None, "never its own lead mid-dataset");
                assert_eq!(ft[r(P + 2.0)], Some(P + 4.0), "t + 1 rounds up");
                assert_eq!(ft[n - 1], Some(P + 8.0), "last observation is its own lead");
                assert_eq!(lt[0], Some(-P), "first observation is its own lag");
            } else {
                assert_eq!(lt[r(P + 2.0)], Some(P));
                assert_eq!(lt[r(P + 4.0)], Some(P + 2.0));
                assert_eq!(ft[n - 1], None);
                assert_eq!(lt[0], None);
            }
        }
    }

    #[test]
    fn calendar_gaps_make_differences_missing() {
        // Times 1..=10 without 5: every difference whose window covers t = 5 is missing.
        let session =
            session_with("clear\nset obs 9\ngen t = _n + (_n >= 5)\ngen x = t^2\ntsset t\n");
        let times: Vec<f64> = (0..9)
            .map(|r| {
                session.dataset().variables()[0]
                    .data()
                    .get_num(r)
                    .and_then(StataNum::finite)
                    .unwrap()
            })
            .collect();
        let d2 = ts_values(&session, "D2.x");
        for (r, &t) in times.iter().enumerate() {
            let covered = (0..=2).all(|k| {
                let need = t - f64::from(k);
                need >= 1.0 && need != 5.0
            });
            assert_eq!(d2[r].is_some(), covered, "t={t}");
            if covered {
                assert_eq!(d2[r], Some(2.0), "t={t}");
            }
        }
        // A lead difference across the gap is missing too.
        let fd = ts_values(&session, "FD.x");
        assert_eq!(fd[3], None, "FD.x at t = 4 needs t = 5");
        assert_eq!(fd[0], Some(3.0), "FD.x at t = 1 is x(2) - x(1)");
    }

    #[test]
    fn differences_beyond_panel_history_short_circuit_to_missing() {
        let session = session_with(
            "clear\nset obs 20\ngen id = 1 + (_n > 10)\nbysort id: gen t = _n\ngen x = _n\nxtset id t\n",
        );
        let start = std::time::Instant::now();
        assert!(ts_values(&session, "D20.x").iter().all(Option::is_none));
        assert!(
            ts_values(&session, "D10.D10.S5.x")
                .iter()
                .all(Option::is_none)
        );
        assert!(ts_values(&session, "D9S1.x").iter().all(Option::is_none));
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        // Within history the panel boundary still applies: D9.x exists only at each panel's t = 10.
        let d9 = ts_values(&session, "D9.x");
        let present: Vec<usize> = (0..20).filter(|&r| d9[r].is_some()).collect();
        assert_eq!(present, vec![9, 19]);
        // A chain longer than the panel stops at the panel's first observation, on both paths.
        let dataset = session.dataset();
        let layout = resolve_layout(dataset).unwrap();
        let x = dataset.variable_index("x").unwrap();
        let chain = TsChain {
            shift: 0,
            diff: 100,
            seasonal: Vec::new(),
        };
        let mut subtractions = 0usize;
        let column = chain_column(dataset, &layout, x, &chain, &mut subtractions);
        assert!(subtractions <= 20 * 100, "{subtractions}");
        assert_eq!(column.len(), 20);
        for (row, value) in column.iter().enumerate() {
            assert_eq!(value.finite(), None);
            assert_eq!(eval_at(dataset, &layout, x, &chain, row).finite(), None);
        }
    }

    #[test]
    fn difference_order_is_capped_per_operator_not_per_chain() {
        assert!(parse_op_chunk("D20").is_some());
        for chunk in ["D21", "LD21", "d21", "D021", "D21S1", "D4294967296"] {
            assert!(parse_op_chunk(chunk).is_none(), "{chunk}");
        }
        assert_eq!(parse_ts_varname("D21.x"), None);
        assert!(parse_op_chunk("L100").is_some());
        assert!(parse_op_chunk("S25").is_some());
        // Chains sum their orders; up to 20 they difference, beyond it only the shift survives.
        let chain = |term: &str| parse_ts_varname(term).unwrap().chain;
        assert_eq!(chain("D10.D10.S1.S1.x").diff, 20);
        assert_eq!(chain("D10.D10.S1.S1.x").seasonal, vec![1, 1]);
        assert!(chain("D11.D10.x").is_identity());
        assert!(chain("S2.D11.D10.x").is_identity());
        assert!(chain(&format!("{}x", "D1.".repeat(21))).is_identity());
        assert_eq!(
            chain("L2.D11.D10.x"),
            TsChain {
                shift: 2,
                diff: 0,
                seasonal: Vec::new()
            }
        );
        assert_eq!(chain("D11.L1.F3.D10.x").shift, -2);
    }

    /// The row lookup against a scan of the whole dataset, where the expected row (`periods` rows
    /// away) is right, too far, not far enough, in another panel or outside the data.
    #[test]
    fn row_lookup_matches_a_full_scan() {
        let gaps = "gen t = mod(_n - 1, 12) + 2 * (mod(_n - 1, 12) > 4) + (mod(_n - 1, 12) > 8)\n";
        let missing = "gen t = cond(mod(_n, 5) == 0, ., _n)\n";
        let ids = "gen id = 1 + int((_n - 1) / 12)\nreplace id = . if id == 4\nreplace id = .b if id == 5\n";
        for script in [
            format!("{ids}{gaps}xtset id t\n"),
            format!("{ids}{missing}xtset id t\n"),
            // Repeated times: possible once the data have changed after `xtset`.
            format!("{ids}{gaps}xtset id t\nexpand 3 if mod(_n, 4) == 0\nsort id t\n"),
            "gen t = 2 * _n + 2 * (_n > 20)\ntsset t, delta(2)\n".to_string(),
            "gen id = _n\ngen t = mod(_n, 3)\nxtset id t\n".to_string(),
            "gen double t = 2^53 - 30 + cond(_n > 30, 2 * (_n - 15), _n)\ntsset t\n".to_string(),
        ] {
            let session = session_with(&format!("clear\nset obs 60\n{script}gen x = _n\n"));
            let dataset = session.dataset();
            let term = BoundTsRef::bind(dataset, &parse_ts_varname("L.x").unwrap().chain, "x")
                .expect("bind");
            let reader = term.reader(dataset.n_obs(), |idx| dataset.variables()[idx].data());
            for row in 0..dataset.n_obs() {
                for periods in (-9..=9i64).chain([-200, 200]) {
                    let same_panel = |r: usize| {
                        let panel = reader.panel;
                        panel.is_none_or(|p| p.cmp_rows(r, row) == Ordering::Equal)
                    };
                    let time = num_at(reader.time, row);
                    let StataNum::Finite(t) = time else {
                        // Which of them: `shifts_from_missing_times_halve_the_way`.
                        let in_run = |r| same_panel(r) && num_at(reader.time, r) == time;
                        assert!(reader.link(row, periods).is_none_or(in_run));
                        continue;
                    };
                    let target = StataNum::Finite(shift_target(t, periods, term.layout.delta));
                    let scan = (0..dataset.n_obs())
                        .find(|&r| num_at(reader.time, r) == target && same_panel(r));
                    let scan = if periods == 0 {
                        Some(row)
                    } else {
                        scan.filter(|&r| {
                            r != row || self_link_allowed(row, periods, dataset.n_obs())
                        })
                    };
                    assert_eq!(
                        reader.link(row, periods),
                        scan,
                        "row {row}, periods {periods}, {script}"
                    );
                }
            }
        }
    }

    #[test]
    fn hex21_round_trips_stata_encodings() {
        assert_eq!(format_hex21(1.0), "+1.0000000000000X+000");
        assert_eq!(format_hex21(2.0), "+1.0000000000000X+001");
        assert_eq!(format_hex21(7.0), "+1.c000000000000X+002");
        assert_eq!(format_hex21(65536.0), "+1.0000000000000X+010");
        for v in [1.0, 2.0, 7.0, 65536.0, 12.0, 0.5] {
            assert_eq!(parse_hex21(&format_hex21(v)), Some(v));
        }
    }
}
