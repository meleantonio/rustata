use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use super::StataSession;
use super::scalar_map::{LaterNumber, ScalarMap};
use crate::estimation::result::{MatrixNotes, NameNotes};

/// Kind of non-builtin code executed by a session, recorded in the structured execution trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceKind {
    /// A program autoloaded from a disk `.ado` file.
    DiskAdo,
    /// A user Mata function executed by the session.
    MataFn,
}

impl TraceKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DiskAdo => "disk_ado",
            Self::MataFn => "mata_fn",
        }
    }
}

impl fmt::Display for TraceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One structured execution-trace record (disk `.ado` program or Mata function invocation).
///
/// `source_sha256` is the lowercase hex SHA-256 of the executed source text so differential
/// harnesses can prove exactly which hash-pinned project-local source ran.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionTraceEntry {
    pub kind: TraceKind,
    pub name: String,
    #[serde(default)]
    pub source_path: Option<PathBuf>,
    pub source_sha256: String,
}

/// All 27 Stata numeric missing value tags ordered as `. < .a < .b < ... < .z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StataMissing {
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

impl StataMissing {
    /// All 27 Stata missing tags in canonical order (`.` then `.a`..`.z`).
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

    /// Canonical 0..27 index matching [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Dot => 0,
            Self::A => 1,
            Self::B => 2,
            Self::C => 3,
            Self::D => 4,
            Self::E => 5,
            Self::F => 6,
            Self::G => 7,
            Self::H => 8,
            Self::I => 9,
            Self::J => 10,
            Self::K => 11,
            Self::L => 12,
            Self::M => 13,
            Self::N => 14,
            Self::O => 15,
            Self::P => 16,
            Self::Q => 17,
            Self::R => 18,
            Self::S => 19,
            Self::T => 20,
            Self::U => 21,
            Self::V => 22,
            Self::W => 23,
            Self::X => 24,
            Self::Y => 25,
            Self::Z => 26,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dot => ".",
            Self::A => ".a",
            Self::B => ".b",
            Self::C => ".c",
            Self::D => ".d",
            Self::E => ".e",
            Self::F => ".f",
            Self::G => ".g",
            Self::H => ".h",
            Self::I => ".i",
            Self::J => ".j",
            Self::K => ".k",
            Self::L => ".l",
            Self::M => ".m",
            Self::N => ".n",
            Self::O => ".o",
            Self::P => ".p",
            Self::Q => ".q",
            Self::R => ".r",
            Self::S => ".s",
            Self::T => ".t",
            Self::U => ".u",
            Self::V => ".v",
            Self::W => ".w",
            Self::X => ".x",
            Self::Y => ".y",
            Self::Z => ".z",
        }
    }

    #[must_use]
    pub fn parse_tag(tag: &str) -> Option<Self> {
        match tag {
            "." => Some(Self::Dot),
            ".a" => Some(Self::A),
            ".b" => Some(Self::B),
            ".c" => Some(Self::C),
            ".d" => Some(Self::D),
            ".e" => Some(Self::E),
            ".f" => Some(Self::F),
            ".g" => Some(Self::G),
            ".h" => Some(Self::H),
            ".i" => Some(Self::I),
            ".j" => Some(Self::J),
            ".k" => Some(Self::K),
            ".l" => Some(Self::L),
            ".m" => Some(Self::M),
            ".n" => Some(Self::N),
            ".o" => Some(Self::O),
            ".p" => Some(Self::P),
            ".q" => Some(Self::Q),
            ".r" => Some(Self::R),
            ".s" => Some(Self::S),
            ".t" => Some(Self::T),
            ".u" => Some(Self::U),
            ".v" => Some(Self::V),
            ".w" => Some(Self::W),
            ".x" => Some(Self::X),
            ".y" => Some(Self::Y),
            ".z" => Some(Self::Z),
            _ => None,
        }
    }
}

impl fmt::Display for StataMissing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for StataMissing {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for StataMissing {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse_tag(&s)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid Stata missing tag: {s:?}")))
    }
}

/// Scalar value stored in `scalar`, `r()`, `e()`, or `s()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum StataScalar {
    Float(#[serde(with = "super::json_form::number")] f64),
    Missing(StataMissing),
    String(String),
}

impl StataScalar {
    #[must_use]
    pub fn from_f64(value: f64) -> Self {
        if value.is_finite() {
            // Canonicalize IEEE-754 negative zero to +0.0 per Stata numeric semantics.
            Self::Float(if value == 0.0 { 0.0 } else { value })
        } else {
            Self::Missing(StataMissing::Dot)
        }
    }

    #[must_use]
    pub fn is_missing(&self) -> bool {
        match self {
            Self::Missing(_) => true,
            Self::String(s) => s.is_empty(),
            Self::Float(_) => false,
        }
    }

    #[must_use]
    pub fn is_numeric(&self) -> bool {
        matches!(self, Self::Float(_) | Self::Missing(_))
    }

    /// Format scalar as compact Stata text (`format_stata_number` for finite values).
    #[must_use]
    pub fn to_stata_string(&self) -> String {
        match self {
            Self::Float(v) => format_stata_number(*v),
            Self::Missing(tag) => tag.as_str().to_string(),
            Self::String(s) => s.clone(),
        }
    }

    /// Format scalar the way Stata stores it in a macro (`local x = exp`, `` `=exp' ``,
    /// `` `r(name)' ``): see [`format_macro_number`]. A text ends at its first zero byte.
    #[must_use]
    pub fn to_macro_string(&self) -> String {
        match self {
            Self::Float(v) => format_macro_number(*v),
            Self::Missing(tag) => tag.as_str().to_string(),
            Self::String(s) => crate::byte_text::text_before_nul(s).to_string(),
        }
    }
}

impl fmt::Display for StataScalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_stata_string())
    }
}

/// Format an `f64` cleanly in Stata's default compact numeric style.
#[must_use]
pub fn format_stata_number(v: f64) -> String {
    if !v.is_finite() {
        return ".".to_string();
    }
    let normalized = if v == 0.0 { 0.0 } else { v };
    if normalized.fract() == 0.0 && normalized.abs() < 1e15 {
        format!("{normalized:.0}")
    } else {
        format!("{normalized}")
    }
}

/// Rounds an exact tie away from zero, as Stata does (black-box). `text` was rounded to the even
/// digit and `exact` has one digit more, all there are: where the 5 was dropped, the last digit
/// is even and goes up by one.
fn tie_away_from_zero(text: &mut String, exact: &str) {
    let dropped = exact
        .strip_suffix('5')
        .map(|kept| kept.trim_end_matches('.'));
    if dropped == Some(text.as_str())
        && let Some(last) = text.pop()
    {
        text.push(char::from(last as u8 + 1));
    }
}

/// Format a finite number exactly as Stata stores it in a macro (`local x = exp`, `` `=exp' ``,
/// `` `r(name)' ``, `forvalues` values).
///
/// Values with `1e-5 <= |v| < 1e16` use fixed notation in a 17-character field: 16 decimals
/// below 1 (`.1` for `0.09999999999999998`, `.6666666666666666`), otherwise `16 - integer
/// digits` decimals; trailing zeros are trimmed and the leading `0` of a pure fraction dropped
/// (`.25`, `-.3333333333333333`). Every other magnitude uses `%.11e` with a signed two-digit
/// exponent (`1.00000000000e+20`, `1.00000000000e-06`). Non-finite input renders as `.`.
#[must_use]
pub fn format_macro_number(v: f64) -> String {
    // A whole number of at most 16 digits, the usual case. Zero has no sign.
    if v.abs() < 1e16 && v.trunc() == v {
        return (v as i64).to_string();
    }
    if !v.is_finite() {
        return ".".to_string();
    }
    // Decimal exponent after rounding to 16 significant digits.
    let sci = format!("{:.15e}", v.abs());
    let exponent: i32 = sci
        .split_once('e')
        .and_then(|(_, exp)| exp.parse().ok())
        .unwrap_or(0);
    if (-5..16).contains(&exponent) {
        let decimals = if exponent < 0 {
            16
        } else {
            usize::try_from(15 - exponent).unwrap_or(0)
        };
        let mut text = format!("{v:.decimals$}");
        // Only a multiple of `2^-more` ends within `more` decimals.
        let more = decimals + 1;
        if (v * 2f64.powi(more as i32)).fract() == 0.0 {
            tie_away_from_zero(&mut text, &format!("{v:.more$}"));
        }
        if text.contains('.') {
            let trimmed_len = text.trim_end_matches('0').trim_end_matches('.').len();
            text.truncate(trimmed_len);
        }
        if let Some(rest) = text.strip_prefix("0.") {
            text = format!(".{rest}");
        } else if let Some(rest) = text.strip_prefix("-0.") {
            text = format!("-.{rest}");
        }
        return text;
    }
    let sci = format!("{v:.11e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let mut mantissa = mantissa.to_string();
    let twelve = format!("{v:.12e}");
    if let Some((exact, _)) = twelve.split_once('e')
        && format!("{v:.60e}") == format!("{exact}{:048}e{exp}", 0)
    {
        tie_away_from_zero(&mut mantissa, exact);
    }
    let exp: i32 = exp.parse().unwrap_or(0);
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exp.abs())
}

/// `restore` variants: plain `restore`, `restore, preserve`, and `restore, not`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreMode {
    /// Restore the preserved dataset and discard the snapshot.
    Restore,
    /// Restore the preserved dataset but keep the snapshot for a later `restore`.
    KeepSnapshot,
    /// Discard the snapshot without touching the data in memory.
    Discard,
}

/// Access mode of an open `file` handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileHandleMode {
    Read,
    Write,
}

/// Open `file open` handle. Read handles buffer the whole file; what write handles have collected
/// for their file is in [`super::write_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileHandle {
    pub path: PathBuf,
    pub mode: FileHandleMode,
    /// Buffered contents (read handles only).
    pub contents: Vec<u8>,
    /// Byte offset of the next `file read` (read handles only).
    pub position: usize,
}

/// Individual matrix entry distinguishing finite floats from tagged Stata missings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum MatrixCell {
    Finite(#[serde(with = "super::json_form::number")] f64),
    Missing(StataMissing),
}

/// Stata matrix with ordered `(equation, term)` row and column stripes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StataMatrix {
    pub rows: usize,
    pub cols: usize,
    pub row_stripes: Vec<(String, String)>,
    pub col_stripes: Vec<(String, String)>,
    /// Row-major cells (`rows * cols`).
    pub values: Vec<MatrixCell>,
    /// Bookkeeping only: ignored by equality.
    #[serde(default, skip_serializing_if = "MatrixNotes::is_unknown")]
    pub notes: MatrixNotes,
}

impl PartialEq for StataMatrix {
    fn eq(&self, other: &Self) -> bool {
        (self.rows, self.cols) == (other.rows, other.cols)
            && self.row_stripes == other.row_stripes
            && self.col_stripes == other.col_stripes
            && self.values == other.values
    }
}

impl StataMatrix {
    #[must_use]
    pub fn new(
        rows: usize,
        cols: usize,
        row_stripes: Vec<(String, String)>,
        col_stripes: Vec<(String, String)>,
        values: Vec<MatrixCell>,
    ) -> Self {
        Self {
            rows,
            cols,
            row_stripes,
            col_stripes,
            values,
            notes: MatrixNotes::default(),
        }
    }

    /// The matrix with the notes of the matrices that its names come from.
    #[must_use]
    pub(crate) fn with_notes(mut self, rows: &NameNotes, cols: &NameNotes) -> Self {
        self.notes = MatrixNotes {
            rows: rows.clone(),
            cols: cols.clone(),
        };
        self
    }

    /// A copy without the cells.
    pub(crate) fn without_cells(&self) -> Self {
        let (rows, columns) = (self.row_stripes.clone(), self.col_stripes.clone());
        Self::new(self.rows, self.cols, rows, columns, Vec::new())
            .with_notes(&self.notes.rows, &self.notes.cols)
    }
}

/// Structured return namespace (`r()`, `e()`, or `s()`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReturnStore {
    pub scalars: ScalarMap,
    pub macros: BTreeMap<String, String>,
    pub matrices: BTreeMap<String, StataMatrix>,
    /// Order in which `scalars` were first posted through [`Self::set_scalar`] (Stata lists
    /// `: e(scalars)` in posting order). Bookkeeping only: ignored by equality.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scalar_order: Vec<String>,
    /// Fit/replay-time confidence level recorded for `etable` (bookkeeping only; invisible to `e()`
    /// inspection and ignored by equality).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    etable_display_level: Option<f64>,
    /// Fit/replay-time exponentiated-display flag recorded for `etable` (bookkeeping only;
    /// invisible to `e()` inspection and ignored by equality).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    etable_display_eform: Option<bool>,
    /// The notes of the names of `e(b)`, once somebody has looked them up in the estimates.
    #[serde(skip)]
    pub(crate) fit_notes: OnceLock<NameNotes>,
    /// Whether `estimates use` read them from a file.
    #[serde(skip)]
    pub(crate) is_from_file: bool,
    /// See [`Self::is_from_before`].
    #[serde(skip)]
    from_before: bool,
}

impl StataSession {
    /// Sets the notes of a matrix in `r()`. The table on display stays the one of these results.
    pub(crate) fn set_result_notes(&mut self, name: &str, notes: MatrixNotes) {
        if let Some(matrix) = self.r_returns.matrices.get_mut(name) {
            matrix.notes = notes;
        }
    }
}

impl PartialEq for ReturnStore {
    fn eq(&self, other: &Self) -> bool {
        self.scalars == other.scalars
            && self.macros == other.macros
            && self.matrices == other.matrices
    }
}

impl ReturnStore {
    pub fn clear(&mut self) {
        self.scalars.clear();
        self.macros.clear();
        self.matrices.clear();
        self.scalar_order.clear();
        self.etable_display_level = None;
        self.etable_display_eform = None;
        self.fit_notes = OnceLock::new();
        self.is_from_file = false;
        self.from_before = false;
    }

    /// A copy whose matrices have no cells.
    pub(super) fn without_cells(&self) -> Self {
        let matrices = self.matrices.iter();
        Self {
            scalars: self.scalars.clone(),
            macros: self.macros.clone(),
            matrices: matrices
                .map(|(name, matrix)| (name.clone(), matrix.without_cells()))
                .collect(),
            scalar_order: self.scalar_order.clone(),
            etable_display_level: self.etable_display_level,
            etable_display_eform: self.etable_display_eform,
            fit_notes: self.fit_notes.clone(),
            is_from_file: self.is_from_file,
            from_before: self.from_before,
        }
    }

    /// Marks the results as those from before the run of a program that is watched, or not.
    pub(super) fn mark_from_before(&mut self, yes: bool) {
        self.from_before = yes;
    }

    /// Whether they were there when [`Self::mark_from_before`] was called. The mark goes wherever
    /// the results go, and ends with them.
    pub(super) fn is_from_before(&self) -> bool {
        self.from_before
    }

    /// Whether what [`PartialEq`] ignores is the same, too.
    pub(super) fn has_same_notes(&self, other: &Self) -> bool {
        // No `..` here: whoever adds a field has to compare it.
        let Self {
            scalars: _,
            macros: _,
            matrices: _,
            from_before: _,
            scalar_order,
            etable_display_level,
            etable_display_eform,
            fit_notes,
            is_from_file,
        } = self;
        *scalar_order == other.scalar_order
            && *etable_display_level == other.etable_display_level
            && *etable_display_eform == other.etable_display_eform
            && *fit_notes == other.fit_notes
            && *is_from_file == other.is_from_file
    }

    pub(crate) fn set_etable_display_meta(&mut self, level: f64, eform: bool) {
        self.set_etable_display_level(level);
        self.etable_display_eform = Some(eform);
    }

    pub(crate) fn set_etable_display_level(&mut self, level: f64) {
        if level.is_finite() && (10.0..100.0).contains(&level) {
            self.etable_display_level = Some(level);
        }
    }

    pub(crate) fn set_etable_display_eform(&mut self, eform: bool) {
        self.etable_display_eform = Some(eform);
    }

    #[must_use]
    pub(crate) fn etable_display_level(&self) -> Option<f64> {
        self.etable_display_level
    }

    #[must_use]
    pub(crate) fn etable_display_eform(&self) -> Option<bool> {
        self.etable_display_eform
    }

    /// A copy with other matrices.
    pub(super) fn with_matrices(&self, matrices: BTreeMap<String, StataMatrix>) -> Self {
        Self {
            scalars: self.scalars.clone(),
            macros: self.macros.clone(),
            matrices,
            scalar_order: self.scalar_order.clone(),
            etable_display_level: self.etable_display_level,
            etable_display_eform: self.etable_display_eform,
            fit_notes: self.fit_notes.clone(),
            is_from_file: self.is_from_file,
            from_before: self.from_before,
        }
    }

    pub fn set_scalar(&mut self, name: impl Into<String>, value: StataScalar) {
        let name = name.into();
        if !self.scalars.contains_key(&name) {
            self.scalar_order.retain(|n| n != &name);
            self.scalar_order.push(name.clone());
        }
        self.scalars.insert(name, value);
    }

    /// Posts a number that is worked out when somebody reads it, in the place that the order of the
    /// names gives it.
    pub(crate) fn set_later_scalar(&mut self, name: &str, number: Arc<LaterNumber>) {
        self.scalar_order.retain(|known| known != name);
        let before = |known: &String| known.as_str() < name;
        let place = self.scalar_order.iter().rposition(before);
        let place = place.map_or(0, |at| at + 1);
        self.scalar_order.insert(place, name.to_string());
        self.scalars.insert_later(name, number);
    }

    /// Scalar names in posting order: those posted through [`Self::set_scalar`] first (in the
    /// order posted), then any inserted directly into the map, sorted.
    #[must_use]
    pub fn scalar_names_in_posting_order(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::with_capacity(self.scalars.len());
        for name in &self.scalar_order {
            if self.scalars.contains_key(name) && !out.contains(&name.as_str()) {
                out.push(name.as_str());
            }
        }
        for name in self.scalars.keys() {
            if !out.contains(&name.as_str()) {
                out.push(name.as_str());
            }
        }
        out
    }

    pub fn set_macro(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.macros.insert(name.into(), value.into());
    }

    pub fn set_matrix(&mut self, name: impl Into<String>, matrix: StataMatrix) {
        let name = name.into();
        if name == "b" {
            self.fit_notes = OnceLock::new();
        }
        self.matrices.insert(name, matrix);
    }

    #[must_use]
    pub fn get_scalar(&self, name: &str) -> Option<&StataScalar> {
        self.scalars.get(name)
    }

    #[must_use]
    pub fn get_macro(&self, name: &str) -> Option<&str> {
        self.macros.get(name).map(String::as_str)
    }

    #[must_use]
    pub fn get_matrix(&self, name: &str) -> Option<&StataMatrix> {
        self.matrices.get(name)
    }

    /// The macro `name`, if its text is a number. Black-box Stata 19.5: `test`, `margins` and
    /// `pwcompare` take `e(df_r)` from a program's `ereturn local` too.
    #[must_use]
    pub fn macro_number(&self, name: &str) -> Option<f64> {
        let number: f64 = self.get_macro(name)?.trim().parse().ok()?;
        number.is_finite().then_some(number)
    }

    /// Look up either a numeric/string scalar or a return macro as a `StataScalar`.
    #[must_use]
    pub fn get_value(&self, name: &str) -> Option<StataScalar> {
        if let Some(s) = self.scalars.get(name) {
            return Some(s.clone());
        }
        self.macros
            .get(name)
            .map(|m| StataScalar::String(m.clone()))
    }
}

/// Stata program return-class attribute declared via `program define <name>, <class>`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramClass {
    #[default]
    NClass,
    RClass,
    EClass,
    SClass,
}

impl ProgramClass {
    #[must_use]
    pub const fn as_option(self) -> Option<&'static str> {
        match self {
            Self::NClass => None,
            Self::RClass => Some("rclass"),
            Self::EClass => Some("eclass"),
            Self::SClass => Some("sclass"),
        }
    }
}

/// One stored line inside a session-defined `program`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramLine {
    pub line_number: usize,
    pub raw_source: String,
}

/// User-defined Stata `program` registered in `StataSession`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserProgram {
    pub name: String,
    #[serde(default)]
    pub class: ProgramClass,
    #[serde(default)]
    pub delimit_semicolon: bool,
    pub source_name: String,
    pub definition_line: usize,
    pub lines: Vec<ProgramLine>,
}

impl UserProgram {
    /// Render the program back as a replayable `program define ... end` block.
    #[must_use]
    pub fn render_definition(&self) -> String {
        let mut out = String::new();
        if self.delimit_semicolon {
            out.push_str("#delimit ;\n");
        }
        out.push_str("program define ");
        out.push_str(&self.name);
        if let Some(opt) = self.class.as_option() {
            out.push_str(", ");
            out.push_str(opt);
        }
        if self.delimit_semicolon {
            out.push(';');
        }
        for line in &self.lines {
            out.push('\n');
            out.push_str(&line.raw_source);
        }
        if self.delimit_semicolon {
            out.push_str("\nend;\n#delimit cr");
        } else {
            out.push_str("\nend");
        }
        out
    }
}

/// Stored estimation slot (sample mask lives on `StataDataset::stored_samples` so row
/// permutations and filtering update it atomically alongside active `e(sample)`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StoredEstimateSlot {
    pub name: String,
    pub e_returns: ReturnStore,
    #[serde(default)]
    pub estimation: Option<crate::estimation::EstimationResult>,
    /// Physical dataset byte variable holding the estimation sample mask (`None` defaults to
    /// `_est_<name>` for `estimates store` and older checkpoints; `_estimates hold ...,
    /// estimates [varname(v)]` records its custom or bare `<name>` variable here).
    #[serde(default)]
    pub sample_var: Option<String>,
}

impl StoredEstimateSlot {
    /// Physical dataset variable name holding this stored slot's estimation sample mask.
    #[must_use]
    pub fn effective_sample_var(&self) -> String {
        self.sample_var
            .clone()
            .unwrap_or_else(|| format!("_est_{}", self.name))
    }
}

/// Result returned by `StataSession::{eval, run_script, run_do_file}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionOutcome {
    pub rc: i32,
    pub executed_commands: usize,
    pub output: String,
    /// True when execution terminated early via `exit` before reaching end-of-source.
    pub exited_early: bool,
}

/// Unified session error with authentic Stata return codes (`_rc`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    NotImplemented { command: String, rc: i32 },
    SyntaxError { message: String, rc: i32 },
    TypeMismatch { message: String, rc: i32 },
    MacroError { message: String, rc: i32 },
    ProgramError { message: String, rc: i32 },
    IoError { message: String, rc: i32 },
    RuntimeError { message: String, rc: i32 },
}

impl SessionError {
    #[must_use]
    pub fn not_implemented(command: impl Into<String>) -> Self {
        Self::NotImplemented {
            command: command.into(),
            rc: 199,
        }
    }

    #[must_use]
    pub fn syntax(message: impl Into<String>) -> Self {
        Self::SyntaxError {
            message: message.into(),
            rc: 198,
        }
    }

    #[must_use]
    pub fn type_mismatch(message: impl Into<String>) -> Self {
        Self::TypeMismatch {
            message: message.into(),
            rc: 109,
        }
    }

    #[must_use]
    pub fn runtime(rc: i32, message: impl Into<String>) -> Self {
        Self::RuntimeError {
            message: message.into(),
            rc,
        }
    }

    /// `r(198)` for an option the command does not know.
    #[must_use]
    pub fn option_not_allowed(name: &str) -> Self {
        Self::runtime(198, format!("option {name} not allowed"))
    }

    /// Whether a command that runs another one many times has to stop, and not only count this run
    /// as a failed one: an interruption, or random numbers that Stata would have drawn.
    pub(crate) fn ends_repetitions(&self) -> bool {
        let no_draws = rustata_mata::stdlib::random::NO_DRAWS;
        self.is_interrupted()
            || matches!(self, Self::NotImplemented { command, .. } if command.contains(no_draws))
    }

    #[must_use]
    pub const fn rc(&self) -> i32 {
        match self {
            Self::NotImplemented { rc, .. }
            | Self::SyntaxError { rc, .. }
            | Self::TypeMismatch { rc, .. }
            | Self::MacroError { rc, .. }
            | Self::ProgramError { rc, .. }
            | Self::IoError { rc, .. }
            | Self::RuntimeError { rc, .. } => *rc,
        }
    }
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotImplemented { command, rc } => {
                write!(f, "not implemented: {command} (r({rc}))")
            }
            Self::SyntaxError { message, rc }
            | Self::TypeMismatch { message, rc }
            | Self::MacroError { message, rc }
            | Self::ProgramError { message, rc }
            | Self::IoError { message, rc }
            | Self::RuntimeError { message, rc } => write!(f, "{message} (r({rc}))"),
        }
    }
}

impl Error for SessionError {}

#[cfg(test)]
mod numeric_serialization_policy_tests {
    use super::{format_macro_number, format_stata_number};

    #[test]
    fn golden_ieee754_stata_number_serialization_is_lossless_and_target_invariant() {
        // Policy ADR `2026-12-13-cross-target-numeric-policy.md`:
        // Identical IEEE-754 f64 bit patterns must serialize identically across native & wasm32
        // and round-trip losslessly through `str::parse::<f64>()`.
        let cases: &[(u64, &str)] = &[
            (0.0_f64.to_bits(), "0"),
            ((-0.0_f64).to_bits(), "0"),
            (1.0_f64.to_bits(), "1"),
            ((-42.0_f64).to_bits(), "-42"),
            (999_999_999_999_999.0_f64.to_bits(), "999999999999999"),
            (1e15_f64.to_bits(), "1000000000000000"),
            (0x3fd4_a5bd_3660_0259, "0.32261591253339855"),
            (0x3fd4_a5bd_3660_0258, "0.3226159125333985"),
            (0x3fb9_9999_9999_999a, "0.1"),
            (0x3fd5_5555_5555_5555, "0.3333333333333333"),
            (1e-12_f64.to_bits(), "0.000000000001"),
        ];

        for &(bits, expected) in cases {
            let v = f64::from_bits(bits);
            let formatted = format_stata_number(v);
            assert_eq!(
                formatted, expected,
                "format_stata_number mismatch for bits=0x{bits:016x}"
            );
            let reparsed: f64 = formatted.parse().expect("finite output must parse as f64");
            let expected_bits = if v == 0.0 { 0.0_f64.to_bits() } else { bits };
            assert_eq!(
                reparsed.to_bits(),
                expected_bits,
                "format_stata_number failed lossless round-trip for bits=0x{bits:016x}"
            );
        }

        // Extreme IEEE-754 finite magnitudes (subnormals, MIN_POSITIVE, MAX) also round-trip losslessly.
        for bits in [1_u64, f64::MIN_POSITIVE.to_bits(), f64::MAX.to_bits()] {
            let formatted = format_stata_number(f64::from_bits(bits));
            let reparsed: f64 = formatted.parse().expect("extreme finite output must parse");
            assert_eq!(reparsed.to_bits(), bits);
        }

        // Non-finite IEEE-754 values always serialize as Stata system missing `.`.
        assert_eq!(format_stata_number(f64::NAN), ".");
        assert_eq!(format_stata_number(f64::INFINITY), ".");
        assert_eq!(format_stata_number(f64::NEG_INFINITY), ".");
    }

    #[test]
    fn golden_ieee754_macro_number_serialization_is_target_invariant() {
        let cases: &[(f64, &str)] = &[
            (0.0, "0"),
            (-0.0, "0"),
            (0.25, ".25"),
            (-1.0 / 3.0, "-.3333333333333333"),
            (-7.0, "-7"),
            (999_999_999_999_999.0, "999999999999999"),
            (1e15, "1000000000000000"),
            (-9_999_999_999_999_998.0, "-9999999999999998"),
            (1e16, "1.00000000000e+16"),
            (1e-5, ".00001"),
            (1e-6, "1.00000000000e-06"),
            (1e20, "1.00000000000e+20"),
            (f64::NAN, "."),
            (f64::INFINITY, "."),
        ];
        for &(val, expected) in cases {
            assert_eq!(format_macro_number(val), expected);
        }
    }
}
