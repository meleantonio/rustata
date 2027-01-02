//! The `.ado` wrapper "language spine": the small StataCorp utilities that wrapper programs call
//! around their real work.
//!
//! * `_estimates hold|unhold|drop|clear|dir`, `_return hold|restore|drop|dir`
//! * `_parse comma|expand|combine`, `_vce_parserun`, `_assert`, `cscript`
//! * `findfile`, `sysdir`, `creturn list`, the `c()` preamble values, `set level`
//! * `_coef_table`, `_coef_table_header`, `_bs_display`
//! * the `byable(recall|onecall)` program state behind `_by()`, `_byindex()`, `_byn1()`,
//!   `_byn2()`, `` `_byvars' `` and `` `_byrc0' ``, and `has_eprop()`
//!
//! Every observable (return codes, `r()`/`e()`/`s()` contents, macro text) was established by
//! black-box differential execution against StataNow/SE 19.5
//! (`crates/rustata-stata-test/tests/mata_lang_parity/ado_spine_parity.rs`).

use std::collections::BTreeMap;

use crate::commands::{
    extract_if_in, is_reserved_stata_name, is_valid_stata_name_syntax, parse_options,
    resolve_varlist, resolve_varlist_repeats, split_options,
};
use crate::dataset::{ColumnData, StataNum, StataStorageType, StataValue, StataVariable};
use crate::estimation::estimates::with_changed_flag_kept;
use crate::session::{
    AdoPathEntry, AdoSysdirs, EstimationSnapshot, MatrixCell, ReturnStore, SessionError,
    StataMatrix, StataMissing, StataScalar, StataSession,
};

use super::ado_loader::{bind_command_line, check_brackets, quoted_end, strip_enclosing_quotes};
use super::ado_support::{bound, settle_result_notes};
use super::by_groups::{GroupRows, MarkedGroup};
use super::source::is_valid_stata_name;

// =============================================================================================
// Session state
// =============================================================================================

/// One `_estimates hold` slot.
#[derive(Debug, Clone)]
struct HeldEstimate {
    name: String,
    snapshot: EstimationSnapshot,
    /// `varname()`: the variable holding `e(sample)` while the results are held.
    varname: Option<String>,
    /// `restore`: program-frame depth at whose exit the results come back automatically.
    restore_depth: Option<usize>,
}

/// How a `byable()` program was invoked by a `by` prefix.
#[derive(Debug, Clone, Default)]
pub(crate) struct ByCall {
    /// The `by` grouping variables as resolved (`` `_byvars' ``).
    pub byvars: String,
    /// `by ..., rc0` (`` `_byrc0' `` is `, rc0` for `byable(onecall)` programs only).
    pub rc0: bool,
    /// `byable(onecall)`: called once for the whole dataset.
    pub onecall: bool,
    /// 1-based group number (`_byindex()`).
    pub index: usize,
    /// Whether no call follows for a later group (`_bylastcall()`).
    pub last: bool,
    /// First and last observation (1-based) of the group (`_byn1()`, `_byn2()`).
    pub n1: usize,
    pub n2: usize,
    /// `byable(recall)`: the rows of the group, for `mark` and `marksample`.
    pub rows: Option<GroupRows>,
}

/// Per-program-call state (aligned with executing user programs).
#[derive(Debug, Clone, Default)]
struct ProgramFrame {
    by: Option<ByCall>,
    /// `_caller()` outside the program.
    outer_caller: f64,
}

/// Maximum 1-based class-array index permitted without aborting (black-box Stata 19.5 accepts
/// `1_000_000` and rejects `3_000_000_000` with `r(4026)`).
const MAX_ARRAY_LEN: usize = 1_000_000;

/// Maximum `_tab` column count permitted without OOM/SIGABRT (black-box Stata 19.5 rejects
/// out-of-range integer `col()` with `r(198)`).
const MAX_TAB_COLS: usize = 10_000;

/// Tracked Stata class-system object (`._tab`, `._b_table`, `._b_diparm`, dynamic array `{}`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum TabObjectKind {
    Tab,
    BTable,
    BDiparm,
    /// `.clockdir`: a position on the clock face, 0 for the middle.
    ClockDir(Option<u8>),
    Array(Vec<Option<String>>),
}

#[derive(Debug, Clone)]
struct TabObject {
    kind: TabObjectKind,
    columns: usize,
    columns_initialized: bool,
    widths: Vec<i64>,
    internal_bars: usize,
}

impl TabObject {
    fn new_tab(columns: usize, col_width: i64, initialized: bool) -> Self {
        Self {
            kind: TabObjectKind::Tab,
            columns,
            columns_initialized: initialized,
            // Black-box Stata 19.5: `._tab.new, col(N)` initializes `N + 1` width slots to
            // `col_width`; `.reset, col(K)` does not re-dimension widths, so growing by 1 column
            // still sums cleanly while growing by 2+ columns leaves `width_of_table` empty.
            widths: vec![col_width; columns.saturating_add(1)],
            internal_bars: 0,
        }
    }

    fn new_other(kind: TabObjectKind) -> Self {
        Self {
            kind,
            columns: 0,
            columns_initialized: true,
            widths: Vec::new(),
            internal_bars: 0,
        }
    }
}

fn trim_array_tail(elems: &mut Vec<Option<String>>) {
    while matches!(elems.last(), Some(None)) {
        elems.pop();
    }
}

/// Session state of the `.ado` language spine.
#[derive(Debug, Clone, Default)]
pub struct AdoSpineState {
    held_estimates: Vec<HeldEstimate>,
    /// Stored-slot estimates created via `_estimates hold ..., estimates restore` inside a
    /// program frame: `(slot_name, program_depth)` auto-unheld when exiting `program_depth`.
    restore_stored_estimates: Vec<(String, usize)>,
    held_returns: Vec<(String, ReturnStore)>,
    /// `set level #` (`c(level)`); `None` is Stata's default 95.
    level: Option<f64>,
    /// Cached string form of `c(level)` for legacy system global `$S_level`.
    level_str: Option<String>,
    /// `sysdir set STATA|BASE|SITE path` overrides (display only; never searched).
    sysdir_overrides: BTreeMap<String, String>,
    program_frames: Vec<ProgramFrame>,
    /// By-call information handed to the next program frame.
    pending_by: Option<ByCall>,
    /// `constraint define` store `(number, text)`, in definition order.
    pub(crate) constraints: Vec<(u32, String)>,
    /// Live class-system table objects (`._tab`, `._b_table`, `._b_diparm`), keyed by object name.
    tab_objects: BTreeMap<String, TabObject>,
    /// The sersets in memory (`serset`).
    pub(crate) sersets: super::serset::Sersets,
    /// `set graphics off`. Graphs are made and kept all the same, as in Stata.
    pub(crate) graphics_off: bool,
    /// `set checksum on`, which Stata only heeds for files from the internet.
    pub(crate) checksum_on: bool,
}

/// `set level` and the constraints: all that a fit may read of [`AdoSpineState`]. Whoever asks
/// [`StataSession::spine_settings`] for them is not noted, so `kept_fits` compares each of them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpineSettings<'a> {
    pub(crate) level: Option<f64>,
    /// `clear` takes back `level` alone.
    pub(crate) level_str: &'a str,
    pub(crate) constraints: &'a [(u32, String)],
}

impl AdoSpineState {
    /// No `..` here: whoever adds a field has to say whether a fit may read it. If in doubt it may
    /// not: a fit that uses any other field, with [`StataSession::ado_spine`], is not kept.
    pub(crate) fn settings(&self) -> SpineSettings<'_> {
        let Self {
            level,
            level_str: _,
            constraints,
            // Results that a program has put aside.
            held_estimates: _,
            restore_stored_estimates: _,
            held_returns: _,
            // What belongs to programs, tables, graphs and folders.
            sysdir_overrides: _,
            program_frames: _,
            pending_by: _,
            tab_objects: _,
            sersets: _,
            graphics_off: _,
            checksum_on: _,
        } = self;
        SpineSettings {
            level: *level,
            level_str: self.level_str(),
            constraints,
        }
    }

    /// The results that `_estimates hold` keeps here.
    pub(crate) fn held_results(&self) -> impl Iterator<Item = &ReturnStore> {
        self.held_estimates
            .iter()
            .map(|held| &held.snapshot.e_returns)
    }

    /// `clear all`: constraints, held results, holds, and class table objects go.
    pub(crate) fn clear_all(&mut self) {
        self.held_estimates.clear();
        self.restore_stored_estimates.clear();
        self.held_returns.clear();
        self.constraints.clear();
        self.tab_objects.clear();
        self.sersets = super::serset::Sersets::default();
    }

    /// Frame exit: estimation results (`_estimates hold`), `r()` results (`_return hold`), and
    /// table objects held under one of the exiting frame's temporary names are dropped (black-box
    /// Stata 19.5: calling a tempname `_tab` after program exit gives `r(4018)`).
    pub(crate) fn drop_temporary_holds(&mut self, temps: &[&String]) {
        self.held_estimates
            .retain(|h| !temps.iter().any(|t| **t == h.name));
        self.restore_stored_estimates
            .retain(|(name, _)| !temps.iter().any(|t| **t == *name));
        self.held_returns.retain(|(name, _)| !temps.contains(&name));
        self.tab_objects
            .retain(|name, _| !temps.iter().any(|t| **t == *name));
    }
    /// Formatted `c(level)` for legacy system global `$S_level` (defaults to `"95"`).
    #[must_use]
    pub(crate) fn level_str(&self) -> &str {
        self.level_str.as_deref().unwrap_or("95")
    }
}

/// `c(level)`: the default confidence level (`set level`).
#[must_use]
pub fn confidence_level(session: &StataSession) -> f64 {
    session
        .spine_settings()
        .level
        .unwrap_or(crate::estimation::result::DEFAULT_CONFIDENCE_LEVEL)
}

// =============================================================================================
// Program frames and byable state
// =============================================================================================

/// Hand by-call information to the next program call.
pub(crate) fn set_pending_by(session: &mut StataSession, by: ByCall) {
    session.ado_spine_mut().pending_by = Some(by);
}

/// Drop by-call information no program consumed.
pub(crate) fn clear_pending_by(session: &mut StataSession) {
    session.ado_spine_mut().pending_by = None;
}

/// Called on entry to a user program (after its local frame is pushed): installs the by-call
/// state and the `` `_byvars' `` / `` `_byrc0' `` locals.
pub(crate) fn enter_program(session: &mut StataSession) {
    let by = session.ado_spine_mut().pending_by.take();
    if let Some(by) = &by {
        session.set_local_macro("_byvars", by.byvars.clone());
        if let Some(rows) = &by.rows {
            session.set_local_macro("_byindex", rows.variable.clone());
        }
        if by.onecall && by.rc0 {
            session.set_local_macro("_byrc0", ", rc0");
        }
    }
    let outer_caller = session.replace_caller_version(session.version_num());
    let frame = ProgramFrame { by, outer_caller };
    session.ado_spine_mut().program_frames.push(frame);
}

/// Called on exit from a user program (before its local frame is popped): restores the
/// `_estimates hold ..., restore` results held by this program.
pub(crate) fn exit_program(session: &mut StataSession) {
    let depth = session.ado_spine().program_frames.len();
    let mut due: Vec<String> = session
        .ado_spine()
        .held_estimates
        .iter()
        .filter(|h| h.restore_depth == Some(depth))
        .map(|h| h.name.clone())
        .collect();
    let stored_due: Vec<String> = session
        .ado_spine()
        .restore_stored_estimates
        .iter()
        .filter(|(_, d)| *d == depth)
        .map(|(n, _)| n.clone())
        .collect();
    session
        .ado_spine_mut()
        .restore_stored_estimates
        .retain(|(_, d)| *d != depth);
    due.extend(stored_due);
    for name in due {
        let _ = with_changed_flag_kept(session, |session| unhold_estimates(session, &name));
    }
    if let Some(frame) = session.ado_spine_mut().program_frames.pop() {
        session.replace_caller_version(frame.outer_caller);
    }
}

fn current_by(session: &StataSession) -> Option<&ByCall> {
    session
        .ado_spine()
        .program_frames
        .last()
        .and_then(|f| f.by.as_ref())
}

/// The rows of the current `byable(recall)` group, for `mark` and `marksample` without `noby`.
pub(crate) fn rows_of_by_group(
    session: &StataSession,
) -> Result<Option<MarkedGroup>, SessionError> {
    let rows = current_by(session).and_then(|by| by.rows.as_ref());
    rows.map(|rows| rows.now(session)).transpose()
}

/// `_by()`, `_byindex()`, `_byn1()`, `_byn2()`; `None` for any other function name.
#[must_use]
pub(crate) fn by_function(session: &StataSession, name: &str) -> Option<f64> {
    let by = current_by(session);
    let value = match name {
        "_by" => usize::from(by.is_some()),
        "_byindex" => by.map_or(1, |b| b.index),
        "_byn1" => by.map_or(1, |b| b.n1),
        "_byn2" => by.map_or(1, |b| b.n2),
        "_bylastcall" => by.map_or(1, |b| usize::from(b.last)),
        _ => return None,
    };
    Some(value as f64)
}

/// `has_eprop(name)`: whether `name` is a word of `e(properties)`.
#[must_use]
pub(crate) fn has_eprop(session: &StataSession, name: &str) -> bool {
    session
        .e_returns()
        .get_macro("properties")
        .is_some_and(|props| props.split_whitespace().any(|w| w == name))
}

// =============================================================================================
// Command dispatch
// =============================================================================================

/// Evaluate a bracketed class-array index expression (`1`, `1+1`, `1.5`, etc.) for read-only
/// macro expansion (returning `None` on invalid, non-positive, or out-of-range indices).
fn eval_array_index_opt(session: &StataSession, idx_str: &str) -> Option<usize> {
    let trimmed = idx_str.trim();
    if let Ok(n) = trimmed.parse::<usize>() {
        return (1..=MAX_ARRAY_LEN).contains(&n).then_some(n);
    }
    let val = super::expr::eval_inline_expr(session, trimmed).ok()?;
    let StataScalar::Float(v) = val else {
        return None;
    };
    let t = v.trunc();
    if !t.is_finite() || t < 1.0 || t > MAX_ARRAY_LEN as f64 {
        return None;
    }
    Some(t as usize)
}

/// Evaluate a bracketed class-array index expression for mutating statements (`.a[i] = ...`,
/// `.a[i].Arrdropel`): non-positive / invalid expressions give `r(198)`, and indices above
/// `MAX_ARRAY_LEN` give `r(4026)` (matching Stata 19.5 without OOM/abort).
fn eval_array_index_checked(session: &StataSession, idx_str: &str) -> Result<usize, SessionError> {
    let trimmed = idx_str.trim();
    if trimmed.is_empty() {
        return Err(opt_err("invalid array index"));
    }
    let val = super::expr::eval_inline_expr(session, trimmed)
        .map_err(|_| opt_err("invalid array index"))?;
    let StataScalar::Float(v) = val else {
        return Err(opt_err("invalid array index"));
    };
    let t = v.trunc();
    if !t.is_finite() || t < 1.0 {
        return Err(opt_err("invalid array index"));
    }
    if t > MAX_ARRAY_LEN as f64 {
        return Err(SessionError::runtime(4026, "array index out of range"));
    }
    Ok(t as usize)
}

/// Resolve class-system macro references (`` `.obj.arrnels' ``, `` `.obj[i]' ``,
/// `` `.obj.arrindexof "..."' ``, `` `.obj.width_of_table' ``, `` `.obj.classname' ``,
/// `` `.obj.isa' ``, `` `.obj.objtype' ``, `` `.obj.isofclass ...' ``, `` `.obj.ref_n' ``)
/// against tracked class objects in [`AdoSpineState`]. Returns `None` when `trimmed` does not
/// name a tracked class member (letting normal local lookup fall back to empty).
#[must_use]
pub(crate) fn lookup_class_macro(session: &StataSession, trimmed: &str) -> Option<String> {
    let body = trimmed.strip_prefix('.')?;
    let body = body.strip_prefix("Global.").unwrap_or(body);
    // Indexed array read: `.obj[i]` (supports index expressions such as `.obj[1+1]`, `.obj[1.5]`)
    if let Some((obj_name, idx_str)) = split_array_index(body) {
        let obj = session.ado_spine().tab_objects.get(obj_name)?;
        if let TabObjectKind::Array(elems) = &obj.kind {
            let val = eval_array_index_opt(session, idx_str)
                .filter(|&i| i >= 1 && i <= elems.len())
                .and_then(|i| elems[i - 1].clone())
                .unwrap_or_default();
            return Some(val);
        }
        return Some(String::new());
    }
    let (obj_name, member_rest) = body.split_once('.')?;
    let obj = session.ado_spine().tab_objects.get(obj_name)?;
    let (member, arg) = first_word(member_rest);
    match member {
        "arrnels" => match &obj.kind {
            TabObjectKind::Array(elems) => Some(elems.len().to_string()),
            _ => Some(String::new()),
        },
        "arrindexof" => match &obj.kind {
            TabObjectKind::Array(elems) => {
                let needle = unquote_tab_token(arg.trim());
                let pos = elems
                    .iter()
                    .position(|e| e.as_deref().unwrap_or("") == needle)
                    .map_or(0, |idx| idx + 1);
                Some(pos.to_string())
            }
            _ => Some(String::new()),
        },
        "width_of_table" => match &obj.kind {
            TabObjectKind::Tab if obj.columns_initialized && obj.columns <= obj.widths.len() => {
                let total: i64 =
                    obj.widths[..obj.columns].iter().sum::<i64>() + obj.internal_bars as i64;
                Some(total.to_string())
            }
            _ => Some(String::new()),
        },
        "classname" => Some(
            match &obj.kind {
                TabObjectKind::Tab => "_tab",
                TabObjectKind::BTable => "_b_table",
                TabObjectKind::BDiparm => "_b_diparm",
                TabObjectKind::ClockDir(_) => "clockdir",
                TabObjectKind::Array(_) => "",
            }
            .to_string(),
        ),
        "setting" | "relative_position" => {
            let TabObjectKind::ClockDir(Some(hour)) = obj.kind else {
                return Some(String::new());
            };
            let side = match hour {
                0 => "on",
                2..=4 => "rightof",
                5..=7 => "below",
                8..=10 => "leftof",
                _ => "above",
            };
            Some(if member == "setting" {
                hour.to_string()
            } else {
                side.to_string()
            })
        }
        "superclass" => Some(String::new()),
        "isa" => Some(
            match &obj.kind {
                TabObjectKind::Array(_) => "array",
                _ => "class",
            }
            .to_string(),
        ),
        "objtype" => Some(
            match &obj.kind {
                TabObjectKind::Array(_) => "array",
                TabObjectKind::Tab => "_tab",
                TabObjectKind::BTable => "_b_table",
                TabObjectKind::BDiparm => "_b_diparm",
                TabObjectKind::ClockDir(_) => "clockdir",
            }
            .to_string(),
        ),
        "isofclass" => {
            let want = unquote_tab_token(arg.trim());
            let matched = match &obj.kind {
                TabObjectKind::Tab => matches!(want, "_tab" | "object"),
                TabObjectKind::BTable => want == "_b_table",
                TabObjectKind::BDiparm => want == "_b_diparm",
                TabObjectKind::ClockDir(_) => matches!(want, "clockdir" | "object"),
                TabObjectKind::Array(_) => false,
            };
            Some(if matched { "1" } else { "0" }.to_string())
        }
        "ref_n" => Some("1".to_string()),
        _ => None,
    }
}

/// Find the first `=` in `s` outside `[...]`.
fn find_eq_outside_brackets(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'[' => depth += 1,
            b']' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

/// Split glued assignment (`.t=._tab.new`, `.t==._tab.new`, `.a[1]="x"`) into `(lhs, "=...")`.
pub(crate) fn exec_tab_object(
    session: &mut StataSession,
    cmd_word: &str,
    rest: &str,
) -> Result<(), SessionError> {
    let after_dot = &cmd_word[1..];
    let unsupported = || {
        SessionError::not_implemented(format!(
            "class-system statement {cmd_word}{} (only `_tab` / `_b_table` / array class objects are supported)",
            class_words(rest)
        ))
    };

    // Split glued assignment (`.t=._tab.new`, `.t==._tab.new`, `.a[1]="x"`) into `(lhs, "=...")`.
    let (lhs, tail_owned);
    let tail: &str = if let Some(eq_pos) = find_eq_outside_brackets(after_dot) {
        lhs = &after_dot[..eq_pos];
        tail_owned = format!("{}{rest}", &after_dot[eq_pos..]);
        tail_owned.as_str()
    } else {
        lhs = after_dot;
        rest
    };

    // 1a. Indexed array element assignment: `.arr[i] = val`
    if let Some((arr_name, idx_str)) = split_array_index(lhs)
        && tail.trim_start().starts_with('=')
    {
        if !is_valid_stata_name(arr_name) {
            return Err(unsupported());
        }
        let after_eq = tail.trim_start();
        let rhs = after_eq
            .strip_prefix("==")
            .or_else(|| after_eq.strip_prefix('='))
            .unwrap_or("")
            .trim();
        let idx = eval_array_index_checked(session, idx_str)?;
        // Validate target exists and is an array before mutating.
        match session.ado_spine().tab_objects.get(arr_name) {
            None => {
                // Black-box Stata 19.5: `.uninit[1] = "x"` on an undeclared object is r(198).
                return Err(opt_err(format!("class object {arr_name} not found")));
            }
            Some(obj) if !matches!(obj.kind, TabObjectKind::Array(_)) => {
                return Err(SessionError::runtime(
                    4020,
                    format!("{arr_name}: not an array"),
                ));
            }
            Some(_) => {}
        }
        let val = eval_array_assign_rvalue(session, rhs)?;
        if let Some(obj) = session.ado_spine_mut().tab_objects.get_mut(arr_name)
            && let TabObjectKind::Array(elems) = &mut obj.kind
        {
            if elems.len() < idx {
                elems.resize(idx, None);
            }
            elems[idx - 1] = Some(val);
        }
        return Ok(());
    }

    // 1b. Indexed array element drop: `.arr[i].Arrdropel`
    if let Some((indexed, meth)) = lhs.rsplit_once('.')
        && meth == "Arrdropel"
        && let Some((arr_name, idx_str)) = split_array_index(indexed)
        && is_valid_stata_name(arr_name)
    {
        let idx = eval_array_index_checked(session, idx_str)?;
        let Some(obj) = session.ado_spine_mut().tab_objects.get_mut(arr_name) else {
            return Err(SessionError::runtime(
                4018,
                format!("class object {arr_name} not found"),
            ));
        };
        let TabObjectKind::Array(elems) = &mut obj.kind else {
            return Err(SessionError::runtime(
                4020,
                format!("{arr_name}: not an array"),
            ));
        };
        if idx <= elems.len() {
            elems[idx - 1] = None;
            trim_array_tail(elems);
        }
        return Ok(());
    }

    // 1c. Object instantiation or copy assignment: `.obj = ...` / `.obj == ...`
    if !lhs.contains('.') && tail.trim_start().starts_with('=') {
        if !is_valid_stata_name(lhs) {
            return Err(unsupported());
        }
        let after_eq = tail.trim_start();
        let rhs = after_eq
            .strip_prefix("==")
            .or_else(|| after_eq.strip_prefix('='))
            .unwrap_or("")
            .trim_start();
        return exec_tab_assign(session, lhs, rhs, unsupported);
    }

    // 2. Method invocation: `.obj.method args`, `.obj method args`, `.obj .method args`, or `.obj`.
    let (object, method, method_rest): (&str, Option<&str>, &str) =
        if let Some((obj, meth)) = lhs.split_once('.') {
            (obj, Some(meth), tail)
        } else {
            let trimmed = tail.trim_start();
            if trimmed.is_empty() {
                (lhs, None, "")
            } else {
                let (tok, rem) = first_word(trimmed);
                let meth = tok.strip_prefix('.').unwrap_or(tok);
                (lhs, Some(meth), rem)
            }
        };

    if !is_valid_stata_name(object) {
        return Err(unsupported());
    }

    let Some(method) = method else {
        return if session.ado_spine().tab_objects.contains_key(object) {
            // Black-box Stata 19.5: bare `.obj` clears `r()`.
            session.r_returns_mut().clear();
            Ok(())
        } else {
            Err(unsupported())
        };
    };

    let Some(existing) = session.ado_spine().tab_objects.get(object).cloned() else {
        if is_known_tab_method(method) {
            return Err(SessionError::runtime(
                4018,
                format!("class object {object} not found"),
            ));
        }
        return Err(unsupported());
    };

    match existing.kind {
        TabObjectKind::Tab => exec_tab_method(session, object, existing, method, method_rest),
        TabObjectKind::BTable => exec_btable_method(session, object, method, method_rest),
        TabObjectKind::BDiparm => exec_bdiparm_method(session, object, method),
        TabObjectKind::ClockDir(_) => exec_clockdir_method(session, object, method, method_rest),
        TabObjectKind::Array(elems) => {
            exec_array_method(session, object, elems, method, method_rest)
        }
    }
}

/// The class or method a refused statement asks for (` = .color.new`), without its arguments.
fn class_words(rest: &str) -> String {
    let rest = rest.trim_start();
    let (sign, body) = match rest.strip_prefix('=') {
        Some(body) => (" = ", body.trim_start_matches(['=', ' '])),
        None => (" ", rest),
    };
    let word: String = body
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_'))
        .collect();
    if word.contains('.') || !sign.contains('=') && !word.is_empty() {
        format!("{sign}{word}")
    } else {
        String::new()
    }
}

fn split_array_index(lhs: &str) -> Option<(&str, &str)> {
    let open = lhs.find('[')?;
    let rest = &lhs[open + 1..];
    let inner = rest.strip_suffix(']')?;
    Some((&lhs[..open], inner))
}

fn is_known_tab_method(method: &str) -> bool {
    matches!(
        method,
        "new"
            | "reset"
            | "width"
            | "titlefmt"
            | "strfmt"
            | "numfmt"
            | "pad"
            | "strcolor"
            | "numcolor"
            | "titlecolor"
            | "ignore"
            | "sep"
            | "titles"
            | "row"
            | "width_of_table"
            | "copy"
            | "ref"
            | "objkey"
            | "classname"
            | "isa"
            | "isofclass"
            | "superclass"
            | "objtype"
            | "ref_n"
            | "instancemv"
            | "Declare"
            | "display_titles"
            | "display_eq"
            | "finish"
            | "setstyle"
            | "setting"
            | "relative_position"
            | "Arrpush"
            | "Arrpop"
            | "Arrdropall"
            | "arrnels"
            | "arrindexof"
    )
}

fn exec_tab_assign(
    session: &mut StataSession,
    lhs: &str,
    rhs: &str,
    unsupported: impl Fn() -> SessionError,
) -> Result<(), SessionError> {
    // Strip optional `.Global` root prefix (`.Global._tab.new` / `.Global._tab`).
    let normalized = rhs
        .strip_prefix(".Global.")
        .map(|s| format!(".{s}"))
        .unwrap_or_else(|| rhs.to_string());
    let rhs = normalized.as_str();

    // Dynamic class array literal: `.arr = {}` or `.arr = {"a", "b"}` (preserves `r()`).
    if let Some(inner) = rhs
        .strip_prefix('{')
        .and_then(|s| s.trim_end().strip_suffix('}'))
    {
        let elems = parse_array_literal(session, inner)?;
        session.ado_spine_mut().tab_objects.insert(
            lhs.to_string(),
            TabObject::new_other(TabObjectKind::Array(elems)),
        );
        return Ok(());
    }

    // `._tab` / `._tab.new` / `._tab .new` / `._tab.copy`
    if let Some(after_cls) = strip_class_head(rhs, "._tab") {
        let after_cls = after_cls.trim_start();
        if after_cls.is_empty() || strip_class_head(after_cls, ".copy").is_some() {
            session.r_returns_mut().clear();
            session
                .ado_spine_mut()
                .tab_objects
                .insert(lhs.to_string(), TabObject::new_tab(2, 12, false));
            return Ok(());
        }
        if after_cls.starts_with(',') {
            // Black-box Stata 19.5: `.t = ._tab, col(2)` without `.new` (once `_tab` is loaded)
            // returns r(4023) and preserves `r()`.
            return Err(SessionError::runtime(
                4023,
                "class member function not found",
            ));
        }
        if let Some(after_new) = strip_class_head(after_cls, ".new") {
            // Black-box Stata 19.5: `._tab.new` clears `r()` before option validation.
            session.r_returns_mut().clear();
            let (cols, col_width) = parse_tab_new_or_reset_args(after_new, 2, false)?;
            session.ado_spine_mut().tab_objects.insert(
                lhs.to_string(),
                TabObject::new_tab(cols, col_width.unwrap_or(12), true),
            );
            return Ok(());
        }
        return Err(unsupported());
    }

    // `._b_table` / `._b_table.new`
    if let Some(after_cls) = strip_class_head(rhs, "._b_table") {
        let after_cls = after_cls.trim_start();
        session.r_returns_mut().clear();
        let new_tail = if after_cls.is_empty() {
            ""
        } else if let Some(rest_new) = strip_class_head(after_cls, ".new") {
            rest_new
        } else {
            return Err(opt_err("invalid syntax"));
        };
        validate_btable_new_args(new_tail)?;
        if !session.has_estimation_results() || session.e_returns().get_matrix("b").is_none() {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        session
            .ado_spine_mut()
            .tab_objects
            .insert(lhs.to_string(), TabObject::new_other(TabObjectKind::BTable));
        return Ok(());
    }

    // `._b_diparm` / `._b_diparm.new`
    if let Some(after_cls) = strip_class_head(rhs, "._b_diparm") {
        let after_cls = after_cls.trim_start();
        if after_cls.is_empty() || strip_class_head(after_cls, ".new").is_some() {
            session.r_returns_mut().clear();
            session.ado_spine_mut().tab_objects.insert(
                lhs.to_string(),
                TabObject::new_other(TabObjectKind::BDiparm),
            );
            return Ok(());
        }
    }

    // `.clockdir` / `.clockdir.new[, style(#)]`
    if let Some(after_cls) = strip_class_head(rhs, ".clockdir") {
        let after_cls = after_cls.trim();
        let after_new = strip_class_head(after_cls, ".new");
        if after_new.is_none() && !matches!(after_cls, "" | ".copy") {
            let message = "class member function not found";
            return Err(SessionError::runtime(4023, message));
        }
        session.r_returns_mut().clear();
        let hour = clock_hour(session, after_new.unwrap_or_default())?;
        let objects = &mut session.ado_spine_mut().tab_objects;
        if (objects.get(lhs)).is_some_and(|old| !matches!(old.kind, TabObjectKind::ClockDir(_))) {
            return Err(SessionError::runtime(4019, "class type mismatch"));
        }
        let object = TabObject::new_other(TabObjectKind::ClockDir(hour));
        objects.insert(lhs.to_string(), object);
        return Ok(());
    }

    // Copy or assign from an existing tracked table object: `.t2 = .t1` / `.t2 = .t1.copy`.
    if let Some(src_body) = rhs.strip_prefix('.') {
        let src_trimmed = src_body.trim();
        let (src_name, is_ref) = if let Some(base) = src_trimmed.strip_suffix(".copy") {
            (base, false)
        } else if let Some(base) = src_trimmed.strip_suffix(".ref") {
            (base, true)
        } else {
            (src_trimmed, false)
        };
        if is_valid_stata_name(src_name)
            && let Some(cloned) = session.ado_spine().tab_objects.get(src_name).cloned()
        {
            if is_ref {
                return Err(SessionError::not_implemented(
                    "class reference assignment (.ref) is not implemented",
                ));
            }
            session.r_returns_mut().clear();
            session
                .ado_spine_mut()
                .tab_objects
                .insert(lhs.to_string(), cloned);
            return Ok(());
        }
    }

    Err(unsupported())
}

/// Validate options passed to `._b_table.new[, options]` (black-box Stata 19.5 rejects unknown
/// options like `bogus` with `r(198)` while accepting standard estimation display options).
fn validate_btable_new_args(raw: &str) -> Result<(), SessionError> {
    let mut s = raw.trim();
    if let Some(after_parens) = s.strip_prefix("()") {
        s = after_parens.trim();
    }
    if s.is_empty() {
        return Ok(());
    }
    let (main, opts) = split_options(s);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(101, "arguments not allowed"));
    }
    for opt in parse_options(opts)? {
        let name = opt.raw_name.as_str();
        let ok = abbrev(name, "level", 1)
            || matches!(
                name,
                "cformat"
                    | "pformat"
                    | "sformat"
                    | "eform"
                    | "baselevels"
                    | "allbaselevels"
                    | "noemptycells"
                    | "emptycells"
                    | "noomitted"
                    | "omitted"
                    | "vsquish"
                    | "fvlabel"
                    | "nofvlabel"
                    | "fvwrap"
                    | "fvwrapon"
                    | "nopvalues"
                    | "noci"
                    | "coeflegend"
                    | "coefl"
                    | "nocnsreport"
                    | "fullcnsreport"
                    | "noheader"
                    | "notable"
                    | "nolegend"
                    | "plus"
                    | "showeqns"
                    | "neq"
                    | "nolstretch"
                    | "lstretch"
                    | "bmatrix"
                    | "vmatrix"
                    | "cnsmatrix"
                    | "ematrix"
                    | "dfmatrix"
                    | "cmdextras"
                    | "offsetonly"
                    | "diparm"
                    | "sort"
                    | "mark"
                    | "rowtitle"
                    | "coeftitle"
                    | "citype"
                    | "citop"
                    | "nocompare"
                    | "compare"
            );
        if !ok {
            return Err(opt_err(format!("option {} not allowed", opt.name)));
        }
    }
    Ok(())
}

/// Strip `prefix` from `text` only when followed by end-of-string, whitespace, `.`, `,`, or `(`.
fn strip_class_head<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = text.strip_prefix(prefix)?;
    match rest.as_bytes().first() {
        None | Some(b' ' | b'\t' | b'.' | b',' | b'(') => Some(rest),
        _ => None,
    }
}

/// Parse options for `._tab.new` / `.t.reset`, returning `(columns, explicit_width_opt)`.
fn parse_tab_new_or_reset_args(
    raw: &str,
    default_cols: usize,
    is_reset: bool,
) -> Result<(usize, Option<i64>), SessionError> {
    let mut s = raw.trim();
    if let Some(after_parens) = s.strip_prefix("()") {
        s = after_parens.trim();
    }
    if s.is_empty() {
        return Ok((default_cols, None));
    }
    let (main, opts) = split_options(s);
    if !main.trim().is_empty() {
        return Err(SessionError::runtime(101, "arguments not allowed"));
    }
    let parse_int =
        |arg: Option<&str>, label: &str, min: i64, max: i64| -> Result<i64, SessionError> {
            let n: i64 = arg
                .ok_or_else(|| opt_err(format!("{label}() invalid")))?
                .trim()
                .parse()
                .map_err(|_| opt_err(format!("{label}() invalid")))?;
            if n < min || n > max {
                return Err(opt_err(format!("{label}() out of range")));
            }
            Ok(n)
        };
    let mut cols = default_cols;
    let mut seen_col = false;
    let mut col_width = None;
    for opt in parse_options(opts)? {
        let name = opt.raw_name.as_str();
        if abbrev(name, "columns", 3) {
            if seen_col {
                return Err(opt_err("option columns() multiply specified"));
            }
            seen_col = true;
            cols = parse_int(opt.arg.as_deref(), "columns", 1, MAX_TAB_COLS as i64)? as usize;
        } else if abbrev(name, "lmargin", 2) {
            let _ = parse_int(opt.arg.as_deref(), "lmargin", 0, i64::from(i32::MAX))?;
        } else if abbrev(name, "ignore", 2) {
            if opt.arg.is_none() {
                return Err(opt_err("ignore() invalid"));
            }
        } else if matches!(name, "comma" | "nocomma") && opt.arg.is_none() {
            // Accepted boolean formatting toggle.
        } else if name == "sep" {
            let _ = parse_int(opt.arg.as_deref(), "sep", 0, i64::from(i32::MAX))?;
        } else if name == "width" && !is_reset {
            let n = parse_int(opt.arg.as_deref(), "width", 0, i64::from(i32::MAX))?;
            col_width = Some(n);
        } else {
            return Err(opt_err(format!("option {} not allowed", opt.name)));
        }
    }
    Ok((cols, col_width))
}

fn exec_tab_method(
    session: &mut StataSession,
    object: &str,
    mut obj: TabObject,
    method: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match method {
        "new" => {
            session.r_returns_mut().clear();
            let (parsed_cols, parsed_width) =
                parse_tab_new_or_reset_args(rest, obj.columns, false)?;
            // Black-box Stata 19.5: `.t.new, col(k)` after `.t.reset, col(m)` keeps `m`;
            // on a bare `.t = ._tab`, `.t.new, col(k)` initializes `columns`.
            if !obj.columns_initialized {
                obj = TabObject::new_tab(parsed_cols, parsed_width.unwrap_or(12), true);
                session
                    .ado_spine_mut()
                    .tab_objects
                    .insert(object.to_string(), obj);
            }
            Ok(())
        }
        "reset" => {
            let (cols, _) = parse_tab_new_or_reset_args(rest, obj.columns, true)?;
            // Black-box Stata 19.5: `.t.reset, col(K)` updates `columns` without resizing
            // `widths` (shrink-then-regrow keeps previously set widths; growing beyond
            // `widths.len()` leaves `width_of_table` empty until `.width` sets them).
            obj.columns = cols;
            obj.internal_bars = obj.internal_bars.min(cols.saturating_sub(1));
            obj.columns_initialized = true;
            session
                .ado_spine_mut()
                .tab_objects
                .insert(object.to_string(), obj);
            Ok(())
        }
        "width" => {
            // Black-box Stata 19.5: the lines between the columns go first, whatever follows.
            obj.internal_bars = 0;
            let result =
                bind_command_line(session, "[anything] [, REFormat]", rest).and_then(|args| {
                    let spec = bound(&args, "anything");
                    if check_brackets(spec).is_err() {
                        return Err(opt_err("unmatched parentheses or quotes"));
                    }
                    obj.set_widths(spec)
                });
            session
                .ado_spine_mut()
                .tab_objects
                .insert(object.to_string(), obj);
            result
        }
        "titlefmt" | "strfmt" | "numfmt" => {
            let toks = split_tab_tokens(rest)?;
            if toks.len() != obj.columns {
                return Err(opt_err(format!("invalid {method} specification")));
            }
            for tok in toks {
                let t = unquote_tab_token(&tok);
                if t != "." && !is_valid_tab_format(t) {
                    return Err(SessionError::runtime(120, format!("invalid %format {t}")));
                }
            }
            Ok(())
        }
        "pad" => {
            let toks = split_tab_tokens(rest)?;
            if toks.len() != obj.columns {
                return Err(opt_err("invalid pad specification"));
            }
            for tok in toks {
                let t = unquote_tab_token(&tok);
                if t != "." && t.parse::<f64>().is_err() {
                    return Err(SessionError::runtime(
                        7,
                        format!("'{t}' found where number expected"),
                    ));
                }
            }
            Ok(())
        }
        "strcolor" | "numcolor" | "titlecolor" => {
            let toks = split_tab_tokens(rest)?;
            if toks.len() != obj.columns {
                return Err(opt_err(format!("invalid {method} specification")));
            }
            for tok in toks {
                let t = unquote_tab_token(&tok);
                if !is_valid_tab_color(t) {
                    return Err(opt_err(format!("invalid color `{t}`")));
                }
            }
            Ok(())
        }
        "ignore" => {
            let toks = split_tab_tokens(rest)?;
            if toks.len() != obj.columns {
                return Err(opt_err("invalid ignore specification"));
            }
            Ok(())
        }
        "sep" => {
            let (main, opts) = split_options(rest);
            if !main.trim().is_empty() {
                return Err(SessionError::runtime(101, "arguments not allowed"));
            }
            for opt in parse_options(opts)? {
                let name = opt.raw_name.as_str();
                let ok = opt.arg.is_none()
                    && (abbrev(name, "top", 1)
                        || abbrev(name, "middle", 1)
                        || abbrev(name, "bottom", 1));
                if !ok {
                    return Err(opt_err(format!("option {} not allowed", opt.name)));
                }
            }
            session.write_output_line(&"-".repeat(78));
            Ok(())
        }
        "titles" => {
            let toks = split_tab_tokens(rest)?;
            if toks.len() != obj.columns {
                return Err(opt_err("invalid titles specification"));
            }
            let rendered: Vec<&str> = toks.iter().map(|t| unquote_tab_token(t)).collect();
            session.write_output_line(&rendered.join(" "));
            Ok(())
        }
        "row" => {
            let toks = split_tab_tokens(rest)?;
            if toks.len() != obj.columns {
                return Err(opt_err("invalid row specification"));
            }
            let mut rendered = Vec::with_capacity(toks.len());
            for tok in &toks {
                if is_quoted_tab_token(tok) {
                    rendered.push(unquote_tab_token(tok).to_string());
                } else {
                    let val = super::expr::eval_inline_expr(session, tok)?;
                    rendered.push(val.to_macro_string());
                }
            }
            session.write_output_line(&rendered.join(" "));
            Ok(())
        }
        "width_of_table" | "copy" | "ref" | "objkey" | "classname" | "isa" | "isofclass"
        | "superclass" | "objtype" | "ref_n" | "instancemv" | "Declare" => Ok(()),
        "Arrpush" | "Arrpop" | "Arrdropall" | "Arrdropel" | "arrnels" | "arrindexof" => Err(
            SessionError::runtime(4020, format!("{object}.{method}: not an array")),
        ),
        _ => Err(SessionError::runtime(
            4023,
            format!("{object}.{method}: class member function not found"),
        )),
    }
}

/// Scan a leading quoted token (`"..."` or `` `"..."' ``) from `s`, returning
/// `(inner_unquoted, rest_after_closing_quote)`. Returns `Ok(None)` when `s` does not start with
/// a quote, and `Err(r(198))` when the quote is unclosed.
fn scan_leading_quoted_token(s: &str) -> Result<Option<(&str, &str)>, SessionError> {
    let bytes = s.as_bytes();
    if bytes.starts_with(b"`\"") {
        let mut depth = 1usize;
        let mut i = 2usize;
        while i < bytes.len() && depth > 0 {
            if bytes[i..].starts_with(b"`\"") {
                depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"\"'") {
                depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        if depth != 0 {
            return Err(opt_err("unmatched compound quote"));
        }
        Ok(Some((&s[2..i - 2], &s[i..])))
    } else if bytes.starts_with(b"\"") {
        let mut i = 1usize;
        while i < bytes.len() && bytes[i] != b'"' {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(opt_err("unmatched quote"));
        }
        Ok(Some((&s[1..i], &s[i + 1..])))
    } else {
        Ok(None)
    }
}

/// Evaluate a class-array element rvalue (`.a[i] = <rhs>` or unquoted literal element in `{...}`).
///
/// Black-box verified against StataNow/SE 19.5:
/// - Empty rvalue -> `r(4026)`; bare `.` -> `r(199)`.
/// - Class paths (`.obj[i]`, `.obj.arrnels`, `.t.width_of_table`, bare tracked `.obj`) resolve
///   against tracked objects (out-of-bounds/empty slot or unknown object -> `r(198)`).
/// - Single quoted string (`"..."` or `` `"..."' ``) stores the unquoted text; quoted expressions
///   (`"a" + "b"`) and unquoted expressions (`2+3`, `num_s`, `substr(...)`) evaluate via
///   [`super::expr::eval_inline_expr`].
/// - Multi-token junk (`"x" "y"`, `1 2`) fails with `r(198)`; undefined bare identifiers (`abc`)
///   fail with `r(4026)`.
fn eval_array_assign_rvalue(session: &StataSession, rhs: &str) -> Result<String, SessionError> {
    let rhs = rhs.trim();
    if rhs.is_empty() {
        return Err(SessionError::runtime(
            4026,
            "invalid class array assignment",
        ));
    }
    if rhs == "." {
        return Err(SessionError::not_implemented("class-system rvalue ."));
    }
    if let Some(after_dot) = rhs.strip_prefix('.') {
        let body = after_dot.strip_prefix("Global.").unwrap_or(after_dot);
        if let Some((obj_name, idx_str)) = split_array_index(body) {
            let Some(obj) = session.ado_spine().tab_objects.get(obj_name) else {
                return Err(opt_err(format!("class object {obj_name} not found")));
            };
            let TabObjectKind::Array(elems) = &obj.kind else {
                return Err(opt_err(format!("{obj_name}: not an array")));
            };
            let idx = eval_array_index_checked(session, idx_str)?;
            return elems
                .get(idx - 1)
                .and_then(Option::as_ref)
                .cloned()
                .ok_or_else(|| opt_err("array element not found"));
        }
        if let Some(val) = lookup_class_macro(session, rhs) {
            return Ok(val);
        }
        if is_valid_stata_name(body) && session.ado_spine().tab_objects.contains_key(body) {
            return Ok(String::new());
        }
        return Err(opt_err(format!("invalid class rvalue `{rhs}`")));
    }
    if let Some((inner, trailing)) = scan_leading_quoted_token(rhs)?
        && trailing.trim().is_empty()
    {
        return Ok(inner.to_string());
    }
    match super::expr::eval_inline_expr(session, rhs) {
        Ok(val) => Ok(val.to_macro_string()),
        Err(err) if err.rc() == 111 => Err(SessionError::runtime(4026, err.to_string())),
        Err(err) => Err(err),
    }
}

fn parse_array_literal(
    session: &StataSession,
    inner: &str,
) -> Result<Vec<Option<String>>, SessionError> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = trimmed.as_bytes();
    let mut raw_elems = Vec::new();
    let mut start = 0usize;
    let mut in_quote = false;
    let mut compound = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && bytes[i] == b'"' {
            in_quote = !in_quote;
        } else if compound == 0 && !in_quote {
            match bytes[i] {
                b'(' => paren += 1,
                b')' => paren = paren.saturating_sub(1),
                b'[' => bracket += 1,
                b']' => bracket = bracket.saturating_sub(1),
                b',' if paren == 0 && bracket == 0 => {
                    raw_elems.push(trimmed[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if in_quote || compound > 0 {
        return Err(opt_err("unmatched quote in array literal"));
    }
    raw_elems.push(trimmed[start..].trim());

    let mut elems = Vec::with_capacity(raw_elems.len());
    for seg in raw_elems {
        if seg.is_empty() {
            // Black-box Stata 19.5: `{,}` -> 0 elements; `{"a", "b", }` -> 2 elements.
            continue;
        }
        if let Some((quoted_inner, _trailing)) = scan_leading_quoted_token(seg)? {
            // Black-box Stata 19.5: a leading quoted token in `{...}` yields that token.
            elems.push(Some(quoted_inner.to_string()));
            continue;
        }
        match eval_array_assign_rvalue(session, seg) {
            Ok(val) => elems.push(Some(val)),
            Err(err) if err.rc() == 198 => {
                // Black-box Stata 19.5: `{foo bar}` starting with an undefined bare identifier
                // fails with `r(4026)`, whereas `{1 2}` fails with `r(198)`.
                let (head, _) = first_word(seg);
                if is_valid_stata_name(head)
                    && session.scalar(head).is_none()
                    && session.dataset().variable(head).is_none()
                    && !matches!(head, "_pi" | "_rc" | "_cons" | "_n" | "_N")
                {
                    return Err(SessionError::runtime(4026, err.to_string()));
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        }
    }
    Ok(elems)
}

fn exec_array_method(
    session: &mut StataSession,
    object: &str,
    mut elems: Vec<Option<String>>,
    method: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match method {
        "Arrpush" => {
            let trimmed = rest.trim();
            let val = if trimmed.is_empty() {
                String::new()
            } else if let Some((inner, trailing)) = scan_leading_quoted_token(trimmed)? {
                if !trailing.trim().is_empty() {
                    return Err(opt_err("invalid Arrpush argument"));
                }
                inner.to_string()
            } else {
                // Black-box Stata 19.5: unquoted `Arrpush` text is stored literally.
                trimmed.to_string()
            };
            if elems.len() >= MAX_ARRAY_LEN {
                return Err(SessionError::runtime(4026, "array size limit exceeded"));
            }
            elems.push(Some(val));
            session.ado_spine_mut().tab_objects.insert(
                object.to_string(),
                TabObject::new_other(TabObjectKind::Array(elems)),
            );
            Ok(())
        }
        "Arrpop" => {
            elems.pop();
            trim_array_tail(&mut elems);
            session.ado_spine_mut().tab_objects.insert(
                object.to_string(),
                TabObject::new_other(TabObjectKind::Array(elems)),
            );
            Ok(())
        }
        "Arrdropall" => {
            elems.clear();
            session.ado_spine_mut().tab_objects.insert(
                object.to_string(),
                TabObject::new_other(TabObjectKind::Array(elems)),
            );
            Ok(())
        }
        "Arrdropel" => Err(SessionError::runtime(
            4020,
            format!("{object}.Arrdropel: invalid array operation"),
        )),
        "arrnels" | "arrindexof" | "copy" | "ref" | "objkey" | "classname" | "isa"
        | "isofclass" | "superclass" | "objtype" | "ref_n" => Ok(()),
        _ => Err(SessionError::runtime(
            4023,
            format!("{object}.{method}: class member function not found"),
        )),
    }
}

fn exec_btable_method(
    session: &mut StataSession,
    object: &str,
    method: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match method {
        "new" => {
            session.r_returns_mut().clear();
            validate_btable_new_args(rest)?;
            Ok(())
        }
        "display_titles" => {
            session.r_returns_mut().clear();
            let mut s = rest.trim();
            if let Some(after) = s.strip_prefix("()") {
                s = after.trim();
            }
            if !s.is_empty() {
                return Err(opt_err("invalid display_titles syntax"));
            }
            Ok(())
        }
        "display_eq" => {
            session.r_returns_mut().clear();
            let (_, opts) = split_options(rest);
            if !opts.trim().is_empty() {
                return Err(opt_err("option not allowed"));
            }
            Ok(())
        }
        "finish" => Ok(()),
        "sep" => {
            session.write_output_line(&"-".repeat(78));
            Ok(())
        }
        "copy" | "ref" | "objkey" | "classname" | "isa" | "isofclass" | "superclass"
        | "objtype" | "ref_n" => Ok(()),
        _ => Err(SessionError::not_implemented(format!(
            "class-system method {object}.{method} on _b_table"
        ))),
    }
}

fn exec_bdiparm_method(
    session: &mut StataSession,
    object: &str,
    method: &str,
) -> Result<(), SessionError> {
    match method {
        "new" => {
            session.r_returns_mut().clear();
            Ok(())
        }
        "copy" | "ref" | "objkey" | "classname" | "isa" | "isofclass" | "superclass"
        | "objtype" | "ref_n" => Ok(()),
        _ => Err(SessionError::not_implemented(format!(
            "class-system method {object}.{method} on _b_diparm"
        ))),
    }
}

/// The position that `style(#)` of `.clockdir.new` and `.obj.setstyle` names, `None` without
/// the option. Black-box Stata 19.5: `center`, `right`, `bottom` and `left` may be cut down to one
/// letter; anything else but a whole number from 0 to 12 is 12.
fn clock_hour(session: &StataSession, rest: &str) -> Result<Option<u8>, SessionError> {
    let args = bind_command_line(session, "[, Style(string)]", rest)?;
    let typed = strip_enclosing_quotes(bound(&args, "style").trim()).trim();
    let sides = [("center", 0), ("right", 3), ("bottom", 6), ("left", 9)];
    let named = |word: &str| sides.iter().find(|(name, _)| name.starts_with(word));
    if typed.contains(' ') && typed.split_whitespace().any(|word| named(word).is_some()) {
        let refused = format!("clockdir style({typed})");
        return Err(SessionError::not_implemented(refused));
    }
    let hour = (0..12).find(|hour: &u8| hour.to_string() == typed);
    let hour = hour.or_else(|| Some(named(typed)?.1)).unwrap_or(12);
    Ok((!typed.is_empty()).then_some(hour))
}

fn exec_clockdir_method(
    session: &mut StataSession,
    object: &str,
    method: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match method {
        "setstyle" => {
            session.r_returns_mut().clear();
            if let Some(hour) = clock_hour(session, rest)? {
                let set = TabObject::new_other(TabObjectKind::ClockDir(Some(hour)));
                let objects = &mut session.ado_spine_mut().tab_objects;
                objects.insert(object.to_string(), set);
            }
            Ok(())
        }
        "setting" if rest.trim_start().starts_with('=') => Err(opt_err("invalid assignment")),
        "new" | "setting" | "relative_position" | "copy" | "ref" | "objkey" | "classname"
        | "isa" | "isofclass" | "superclass" | "objtype" | "ref_n" => Ok(()),
        _ => Err(SessionError::runtime(
            4023,
            format!("{object}.{method}: class member function not found"),
        )),
    }
}

fn is_valid_tab_format(fmt: &str) -> bool {
    let Some(body) = fmt.strip_prefix('%') else {
        return false;
    };
    if is_numeric_display_format(fmt)
        || super::expr_ext::format_display(StataNum::Finite(1.0), fmt).is_some()
    {
        return true;
    }
    let unsigned = body.strip_prefix('-').unwrap_or(body);
    // Stata hex numeric formats (`%21x`, `%16H`, `%16L`, `%8H`, `%8L`) and generic date `%tg`.
    if matches!(unsigned, "21x" | "16H" | "16L" | "8H" | "8L" | "tg") {
        return true;
    }
    // String formats: `%[-][~]<width>s` (including `%~10s` centered title/string formats).
    let s = unsigned.strip_prefix('~').unwrap_or(unsigned);
    s.strip_suffix('s')
        .is_some_and(|w| !w.is_empty() && w.bytes().all(|b| b.is_ascii_digit()))
}

fn is_valid_tab_color(tok: &str) -> bool {
    matches!(
        tok,
        "." | "text"
            | "txt"
            | "result"
            | "res"
            | "input"
            | "inp"
            | "error"
            | "err"
            | "red"
            | "r"
            | "green"
            | "g"
            | "yellow"
            | "y"
            | "white"
            | "w"
    )
}

impl TabObject {
    /// `.t.width [|] {#|.} [|] ...`: set the widths and the vertical lines between the columns;
    /// `.` keeps a width.
    ///
    /// Black-box Stata 19.5: the words are used one by one, so those before an error count. One
    /// that is not an integer is r(7). Too many or too few widths are r(198), after all words.
    fn set_widths(&mut self, spec: &str) -> Result<(), SessionError> {
        if self.widths.len() < self.columns {
            self.widths.resize(self.columns, 12);
        }
        self.columns_initialized = true;
        let mut column = 0usize;
        // Lines before the first column and after the last one do not add to the width.
        let mut has_bar = true;
        for word in tab_width_words(spec) {
            if word == "|" {
                if !has_bar && column < self.columns {
                    self.internal_bars += 1;
                    has_bar = true;
                }
                continue;
            }
            if word != "." {
                let width = word.parse().map_err(|_| {
                    SessionError::runtime(7, format!("'{word}' found where number expected"))
                })?;
                if column < self.columns {
                    self.widths[column] = width;
                }
            }
            column += 1;
            has_bar = false;
        }
        if column == self.columns {
            Ok(())
        } else {
            Err(opt_err("invalid width specification"))
        }
    }
}

/// The words of a `.t.width` specification: `|` is one of its own, quotes are dropped.
fn tab_width_words(spec: &str) -> Vec<&str> {
    let bytes = spec.as_bytes();
    let mut words = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'"' || bytes[i..].starts_with(b"`\"") {
            i = quoted_end(bytes, i);
            words.push(strip_enclosing_quotes(&spec[start..i]));
            continue;
        }
        i += 1;
        while bytes[start] != b'|'
            && i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'|'
        {
            i += 1;
        }
        words.push(&spec[start..i]);
    }
    words
}

/// Tokenize whitespace-separated `_tab` method arguments, keeping `"..."`, `` `"..."' ``,
/// and balanced `(...)` / `[...]` chunks intact.
fn split_tab_tokens(input: &str) -> Result<Vec<String>, SessionError> {
    let bytes = input.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i..].starts_with(b"`\"") {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i..].starts_with(b"`\"") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"\"'") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth != 0 {
                return Err(opt_err("unmatched compound quote"));
            }
            out.push(input[start..i].to_string());
        } else if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            if i >= bytes.len() {
                return Err(opt_err("unmatched quote"));
            }
            i += 1;
            out.push(input[start..i].to_string());
        } else {
            let mut paren = 0usize;
            let mut bracket = 0usize;
            let mut in_quote = false;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'"' {
                    in_quote = !in_quote;
                } else if !in_quote {
                    match b {
                        b'(' => paren += 1,
                        b')' => paren = paren.saturating_sub(1),
                        b'[' => bracket += 1,
                        b']' => bracket = bracket.saturating_sub(1),
                        c if c.is_ascii_whitespace() && paren == 0 && bracket == 0 => break,
                        _ => {}
                    }
                }
                i += 1;
            }
            out.push(input[start..i].to_string());
        }
    }
    Ok(out)
}

fn is_quoted_tab_token(tok: &str) -> bool {
    (tok.starts_with("`\"") && tok.ends_with("\"'") && tok.len() >= 4)
        || (tok.starts_with('"') && tok.ends_with('"') && tok.len() >= 2)
}

fn unquote_tab_token(tok: &str) -> &str {
    if tok.starts_with("`\"") && tok.ends_with("\"'") && tok.len() >= 4 {
        &tok[2..tok.len() - 2]
    } else if tok.starts_with('"') && tok.ends_with('"') && tok.len() >= 2 {
        &tok[1..tok.len() - 1]
    } else {
        tok
    }
}

/// Whether `cmd_lower` is a spine command implemented by [`exec`].
#[must_use]
pub(crate) fn handles(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "_est"
            | "_esti"
            | "_estim"
            | "_estima"
            | "_estimat"
            | "_estimate"
            | "_estimates"
            | "_return"
            | "_parse"
            | "_vce_parse"
            | "_vce_parserun"
            | "_assert"
            | "_marg_save"
            | "_mkvec"
            | "cscript"
            | "findfile"
            | "sysdir"
            | "creturn"
            | "_coef_table"
            | "_coef_table_header"
            | "_bs_display"
            | "_get_diopts"
            | "_diparm"
            | "serset"
            | "more"
            | "mor"
            | "renpfix"
            | "unabbrev"
    )
}

/// Run spine command `cmd_lower` (see [`handles`]).
pub(crate) fn exec(
    session: &mut StataSession,
    cmd_lower: &str,
    rest: &str,
    depth: usize,
) -> Result<(), SessionError> {
    match cmd_lower {
        // `_est` is the shortest accepted abbreviation (boottest writes `_est hold`).
        "_est" | "_esti" | "_estim" | "_estima" | "_estimat" | "_estimate" | "_estimates" => {
            exec_estimates(session, rest)
        }
        "_return" => exec_return(session, rest),
        "_parse" => exec_parse(session, rest),
        "_vce_parse" => exec_vce_parse(session, rest),
        "_vce_parserun" => exec_vce_parserun(session, rest, depth),
        "_assert" => exec_assert(session, rest),
        "_marg_save" => crate::estimation::margins::exec_marg_save(session, rest),
        "_mkvec" => super::ado_vectors::exec_mkvec(session, rest),
        "cscript" => exec_cscript(session, rest),
        "findfile" => exec_findfile(session, rest),
        "sysdir" => exec_sysdir(session, rest),
        "creturn" => exec_creturn(session, rest),
        "_coef_table" => exec_coef_table(session, rest, false),
        "_bs_display" => exec_coef_table(session, rest, true),
        "_coef_table_header" => exec_coef_table_header(session, rest),
        "_get_diopts" => exec_get_diopts(session, rest),
        "_diparm" => exec_diparm(session, rest),
        "serset" => super::serset::exec(session, rest),
        // Nothing to wait for: there is no screen that could be full.
        "more" | "mor" if rest.trim().is_empty() => Ok(()),
        "more" | "mor" => Err(opt_err("invalid syntax")),
        "renpfix" => exec_renpfix(session, rest),
        "unabbrev" => exec_unabbrev(session, rest),
        other => Err(SessionError::not_implemented(other.to_string())),
    }
}

fn opt_err(msg: impl Into<String>) -> SessionError {
    SessionError::runtime(198, msg)
}

/// Split `sub rest` (first word).
fn first_word(text: &str) -> (&str, &str) {
    let t = text.trim_start();
    let end = t
        .find(|c: char| c.is_whitespace() || c == ',')
        .unwrap_or(t.len());
    (&t[..end], t[end..].trim_start())
}

/// `true` when `word` abbreviates `full` to at least `min` characters.
fn abbrev(word: &str, full: &str, min: usize) -> bool {
    word.len() >= min && full.starts_with(word)
}

/// `renpfix old [new]`: names that start with `old` start with `new` instead. The variables are
/// renamed one after the other, so those before an error keep their new names.
fn exec_renpfix(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let words = super::tokenize_program_args(rest);
    if words.len() > 2 {
        return Err(opt_err("invalid syntax"));
    }
    let word = |at: usize| words.get(at).map_or("", String::as_str);
    let (old, new) = (word(0), word(1).trim_start());
    let refused = match old {
        _ if old.starts_with([',', '[']) => 100,
        _ if old.contains(['.', '=']) => 101,
        _ if old.contains(['(', ')']) => 198,
        _ => 0,
    };
    if refused != 0 {
        return Err(SessionError::runtime(
            refused,
            format!("{old} invalid name"),
        ));
    }
    let data = session.dataset();
    let names = if old.contains(['*', '?', '-', '~']) {
        resolve_varlist(data, &format!("{old}*"), false)?
    } else {
        let names = data.variables().iter().map(|variable| &variable.name);
        names
            .filter(|name| name.starts_with(old))
            .cloned()
            .collect()
    };
    if names.is_empty() {
        return Err(SessionError::runtime(111, "no variables defined"));
    }
    let mut renamed = Vec::new();
    for name in names {
        let tail = name.chars().skip(old.chars().count());
        let target: String = new.chars().chain(tail).collect();
        let starts_name = target.starts_with(|c: char| c.is_alphabetic() || c == '_');
        let ends_name = |c: char| !(c.is_alphanumeric() || matches!(c, '_' | '.'));
        let (rc, message) = if target.is_empty() {
            (100, "new variable name required".to_string())
        } else if starts_name && target.contains(ends_name) {
            (101, format!("{target}: one new variable name expected"))
        } else if !is_valid_stata_name_syntax(&target) || is_reserved_stata_name(&target) {
            (198, format!("{target} invalid name"))
        } else if session.dataset().variable(&target).is_some() {
            (110, format!("variable {target} already defined"))
        } else {
            session.dataset_mut().rename_variable(&name, &target)?;
            renamed.push(target);
            continue;
        };
        return Err(SessionError::runtime(rc, message));
    }
    session
        .r_returns_mut()
        .set_macro("varlist", renamed.join(" "));
    Ok(())
}

/// `unabbrev varlist [, min(#) max(#)]`: the full names go to `$S_1` and their number to `$S_2`,
/// also when it is out of bounds.
fn exec_unabbrev(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, options) = split_options(rest);
    let (list, condition, range) = extract_if_in(main)?;
    let list = strip_enclosing_quotes(list.trim());
    if condition.is_some() || range.is_some() || list.contains(['[', '=', '.', '#']) {
        return Err(SessionError::runtime(101, "only a varlist is allowed"));
    }
    if list.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let names = match resolve_varlist_repeats(session.dataset(), list) {
        // Without variables only `_all` is right.
        Err(error) if error.rc() == 102 && list == "_all" => Vec::new(),
        Err(error) if error.rc() == 102 => {
            return Err(SessionError::runtime(111, "variable not found"));
        }
        names => names?,
    };
    let mut bounds = [
        ("min", None, "<", 102, "too few variables specified"),
        ("max", None, ">", 103, "too many variables specified"),
    ];
    for option in parse_options(options)? {
        let bound = bounds.iter_mut().find(|bound| bound.0 == option.raw_name);
        match (bound, option.arg) {
            (Some((_, bound @ None, ..)), Some(arg)) => *bound = Some(arg),
            _ => return Err(opt_err(format!("option {} not allowed", option.raw_name))),
        }
    }
    let count = names.len();
    session.set_global_macro("S_1", names.join(" "));
    session.set_global_macro("S_2", count.to_string());
    for (_, bound, operator, rc, message) in bounds {
        let Some(bound) = bound.filter(|bound| !bound.trim().is_empty()) else {
            continue;
        };
        let outside = format!("{count} {operator} {bound}");
        let outside = crate::runtime::expr::eval_scalar_expr(session, &outside)?;
        if matches!(outside, StataScalar::Float(value) if value != 0.0) {
            return Err(SessionError::runtime(rc, message));
        }
    }
    Ok(())
}

// =============================================================================================
// _estimates
// =============================================================================================

pub(crate) fn exec_estimates(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    with_changed_flag_kept(session, |session| exec_estimates_subcommand(session, rest))
}

fn exec_estimates_subcommand(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let (sub, args) = first_word(main);
    match sub {
        "h" | "ho" | "hol" | "hold" => {
            let name = single_name(args).map_err(|error| match args.trim().find(['[', ' ']) {
                Some(1..) => SessionError::runtime(101, "one name expected"),
                _ => error,
            })?;
            let mut copy = false;
            let mut restore = false;
            let mut nullok = false;
            let mut as_estimates = false;
            let mut varname: Option<String> = None;
            for opt in parse_options(opts)? {
                match opt.raw_name.as_str() {
                    o if abbrev(o, "copy", 1) && opt.arg.is_none() => copy = true,
                    o if abbrev(o, "restore", 1) && opt.arg.is_none() => restore = true,
                    o if abbrev(o, "nullok", 1) && opt.arg.is_none() => nullok = true,
                    "estsystem" if opt.arg.is_none() => {}
                    "estimates" if opt.arg.is_none() => as_estimates = true,
                    o if abbrev(o, "varname", 3) => {
                        let v = opt.arg.as_deref().unwrap_or("").trim().to_string();
                        if !is_valid_stata_name(&v) {
                            return Err(opt_err("varname() invalid"));
                        }
                        varname = Some(v);
                    }
                    other => return Err(opt_err(format!("option {other} not allowed"))),
                }
            }
            if session
                .ado_spine()
                .held_estimates
                .iter()
                .any(|h| h.name == name)
                || session.stored_estimates().contains_key(&name)
            {
                return Err(SessionError::runtime(
                    110,
                    format!("estimation results {name} already exist"),
                ));
            }
            if !session.has_estimation_results() && !nullok {
                return Err(SessionError::runtime(301, "last estimates not found"));
            }
            settle_result_notes(session);
            if as_estimates {
                // Black-box Stata 19.5: `_estimates hold name, estimates` stores its byte sample
                // variable under `varname()` when specified, otherwise `<name>` (NOT `_est_<name>`).
                let sample_var = varname.unwrap_or_else(|| name.clone());
                if session.dataset().variable(&sample_var).is_some() {
                    return Err(SessionError::runtime(
                        110,
                        format!("variable {sample_var} already defined"),
                    ));
                }
                let mask: Vec<bool> = match session.e_sample() {
                    Some(mask) => mask.to_vec(),
                    None => vec![false; session.dataset().n_obs()],
                };
                write_byte_variable(session, &sample_var, &mask)?;
                session.set_stored_estimate_sample(&name, mask)?;
                let mut e_returns = session.e_returns().clone();
                e_returns.is_from_file = false;
                let mut estimation = session.active_estimation().cloned();
                e_returns.set_macro("_estimates_name", name.clone());
                if let Some(est) = estimation.as_mut() {
                    est.macros
                        .insert("_estimates_name".to_string(), name.clone());
                }
                session.store_estimate_slot(crate::session::StoredEstimateSlot {
                    name: name.clone(),
                    e_returns,
                    estimation,
                    sample_var: Some(sample_var),
                });
                if restore {
                    let depth = session.ado_spine().program_frames.len();
                    if depth > 0 {
                        session
                            .ado_spine_mut()
                            .restore_stored_estimates
                            .push((name.clone(), depth));
                    }
                }
                if !copy {
                    session.clear_estimation();
                } else {
                    session
                        .e_returns_mut()
                        .set_macro("_estimates_name", name.clone());
                }
                return Ok(());
            }
            // Black-box Stata 19.5: the held estimation sample lives in a byte variable named
            // by `varname()`, else by the hold name itself (dropped again by unhold / drop).
            let varname = varname.or_else(|| is_valid_stata_name(&name).then(|| name.clone()));
            if let Some(v) = &varname {
                if session.dataset().variable(v).is_some() {
                    return Err(SessionError::runtime(
                        110,
                        format!("variable {v} already defined"),
                    ));
                }
                let mask: Vec<bool> = match session.e_sample() {
                    Some(mask) => mask.to_vec(),
                    None => vec![false; session.dataset().n_obs()],
                };
                write_byte_variable(session, v, &mask)?;
            }
            let snapshot = session.estimation_snapshot();
            if !copy {
                session.clear_estimation();
            }
            let restore_depth = restore.then(|| session.ado_spine().program_frames.len());
            session.ado_spine_mut().held_estimates.push(HeldEstimate {
                name,
                snapshot,
                varname,
                restore_depth: restore_depth.filter(|d| *d > 0),
            });
            Ok(())
        }
        "u" | "un" | "unh" | "unho" | "unhol" | "unhold" => {
            no_options(opts)?;
            // `_b[x]` and `a b` are names that no results have.
            let name = match single_name(args) {
                Err(_) if args.trim().contains(['[', ' ']) => args.trim().to_string(),
                name => name?,
            };
            unhold_estimates(session, &name)
        }
        "drop" => {
            no_options(opts)?;
            let mut names: Vec<String> = args.split_whitespace().map(str::to_string).collect();
            if names.is_empty() {
                return Err(opt_err("name required"));
            }
            if names == ["_all"] {
                let held = session.ado_spine().held_estimates.iter();
                names = held.map(|h| h.name.clone()).collect();
                names.extend(session.stored_estimates().keys().cloned());
            }
            for name in names {
                if let Some(pos) = session
                    .ado_spine()
                    .held_estimates
                    .iter()
                    .position(|h| h.name == name)
                {
                    let held = session.ado_spine_mut().held_estimates.remove(pos);
                    if let Some(v) = held.varname {
                        let _ = session.dataset_mut().remove_variable(&v);
                    }
                } else if let Some(slot) = session.remove_stored_estimate(&name) {
                    session
                        .ado_spine_mut()
                        .restore_stored_estimates
                        .retain(|(n, _)| n != &name);
                    session.dataset_mut().remove_stored_sample(&name);
                    let var_name = slot.effective_sample_var();
                    let _ = session.dataset_mut().remove_variable(&var_name);
                } else {
                    return Err(SessionError::runtime(
                        111,
                        format!("estimation results {name} not found"),
                    ));
                }
            }
            Ok(())
        }
        "clear" => {
            let held = std::mem::take(&mut session.ado_spine_mut().held_estimates);
            for h in held {
                if let Some(v) = h.varname {
                    let _ = session.dataset_mut().remove_variable(&v);
                }
            }
            session.ado_spine_mut().restore_stored_estimates.clear();
            let sample_vars: Vec<String> = session
                .stored_estimates()
                .values()
                .map(crate::session::StoredEstimateSlot::effective_sample_var)
                .collect();
            for var_name in &sample_vars {
                let _ = session.dataset_mut().remove_variable(var_name);
            }
            session.dataset_mut().clear_stored_samples();
            session.clear_stored_estimates();
            Ok(())
        }
        "dir" => {
            let mut only_estimates = false;
            for opt in parse_options(opts)? {
                match opt.name.to_ascii_lowercase().as_str() {
                    "estimates" if opt.arg.is_none() => only_estimates = true,
                    other => return Err(opt_err(format!("option {other} not allowed"))),
                }
            }
            let mut names: Vec<String> = session.stored_estimate_names().to_vec();
            if !only_estimates {
                for h in &session.ado_spine().held_estimates {
                    if !names.contains(&h.name) {
                        names.push(h.name.clone());
                    }
                }
            }
            for name in &names {
                session.write_output_line(name);
            }
            let r = session.r_returns_mut();
            r.clear();
            if !names.is_empty() {
                r.set_macro("names", names.join(" "));
            }
            Ok(())
        }
        _ => Err(opt_err(format!("_estimates {sub}: invalid subcommand"))),
    }
}

fn single_name(args: &str) -> Result<String, SessionError> {
    let mut words = args.split_whitespace();
    let (Some(name), None) = (words.next(), words.next()) else {
        return Err(opt_err("one name required"));
    };
    if !is_valid_stata_name(name) {
        return Err(opt_err(format!("{name} invalid name")));
    }
    Ok(name.to_string())
}

fn no_options(opts: &str) -> Result<(), SessionError> {
    if opts.trim().is_empty() {
        Ok(())
    } else {
        Err(opt_err("options not allowed"))
    }
}

fn unhold_estimates(session: &mut StataSession, name: &str) -> Result<(), SessionError> {
    if let Some(pos) = session
        .ado_spine()
        .held_estimates
        .iter()
        .position(|h| h.name == name)
    {
        let held = session.ado_spine_mut().held_estimates.remove(pos);
        session.restore_estimation_snapshot(held.snapshot);
        if let Some(v) = held.varname
            && let Some(var) = session.dataset().variable(&v)
        {
            let mask: Vec<bool> = (0..session.dataset().n_obs())
                .map(|row| {
                    matches!(var.data().get(row), Some(StataValue::Numeric(StataNum::Finite(x))) if x != 0.0)
                })
                .collect();
            if session.has_estimation_results() {
                let _ = session.set_e_sample(Some(mask));
            }
            let _ = session.dataset_mut().remove_variable(&v);
        }
        return Ok(());
    }
    if let Some(mut slot) = session.remove_stored_estimate(name) {
        session
            .ado_spine_mut()
            .restore_stored_estimates
            .retain(|(n, _)| n != name);
        let n_obs = session.dataset().n_obs();
        let var_name = slot.effective_sample_var();
        let mask: Vec<bool> = if let Some(var) = session.dataset().variable(&var_name) {
            (0..n_obs)
                .map(|row| {
                    matches!(var.data().get(row), Some(StataValue::Numeric(StataNum::Finite(x))) if x != 0.0)
                })
                .collect()
        } else {
            vec![false; n_obs]
        };
        let _ = session.dataset_mut().remove_variable(&var_name);
        session.dataset_mut().remove_stored_sample(name);
        slot.e_returns
            .set_macro("_estimates_name", name.to_string());
        *session.e_returns_mut() = slot.e_returns;
        let mut active_est = slot.estimation;
        if let Some(est) = active_est.as_mut() {
            est.macros
                .insert("_estimates_name".to_string(), name.to_string());
            est.esample = mask.clone();
        }
        session.set_active_estimation(active_est);
        let _ = session.set_e_sample(Some(mask));
        return Ok(());
    }
    Err(SessionError::runtime(
        111,
        format!("estimation results {name} not found"),
    ))
}

fn write_byte_variable(
    session: &mut StataSession,
    name: &str,
    mask: &[bool],
) -> Result<(), SessionError> {
    let n = session.dataset().n_obs();
    let mut col = ColumnData::empty_of_type(StataStorageType::Byte, n);
    for row in 0..n {
        let v = if mask.get(row).copied().unwrap_or(false) {
            1.0
        } else {
            0.0
        };
        col.set_value(row, StataValue::Numeric(StataNum::Finite(v)))?;
    }
    session
        .dataset_mut()
        .add_variable(StataVariable::new(name, col))
}

// =============================================================================================
// _return
// =============================================================================================

fn exec_return(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let (sub, args) = first_word(main);
    let find = |session: &StataSession, name: &str| {
        session
            .ado_spine()
            .held_returns
            .iter()
            .position(|(n, _)| n == name)
    };
    match sub {
        "hold" => {
            no_options(opts)?;
            let name = single_name(args)?;
            if find(session, &name).is_some() {
                return Err(SessionError::runtime(
                    110,
                    format!("results {name} already exist"),
                ));
            }
            let held = std::mem::take(session.r_returns_mut());
            session.ado_spine_mut().held_returns.push((name, held));
            Ok(())
        }
        "restore" => {
            let mut keep = false;
            for opt in parse_options(opts)? {
                match opt.name.to_ascii_lowercase().as_str() {
                    "hold" => keep = true,
                    other => return Err(opt_err(format!("option {other} not allowed"))),
                }
            }
            let name = single_name(args)?;
            let Some(pos) = find(session, &name) else {
                return Err(SessionError::runtime(
                    111,
                    format!("results {name} not found"),
                ));
            };
            let store = if keep {
                session.ado_spine().held_returns[pos].1.clone()
            } else {
                session.ado_spine_mut().held_returns.remove(pos).1
            };
            *session.r_returns_mut() = store;
            Ok(())
        }
        "drop" => {
            no_options(opts)?;
            let args = args.trim();
            if args == "_all" {
                session.ado_spine_mut().held_returns.clear();
                return Ok(());
            }
            let name = single_name(args)?;
            let Some(pos) = find(session, &name) else {
                return Err(SessionError::runtime(
                    111,
                    format!("results {name} not found"),
                ));
            };
            session.ado_spine_mut().held_returns.remove(pos);
            Ok(())
        }
        "dir" => {
            let names: Vec<String> = session
                .ado_spine()
                .held_returns
                .iter()
                .map(|(n, _)| n.clone())
                .collect();
            for name in names {
                session.write_output_line(&name);
            }
            Ok(())
        }
        _ => Err(opt_err(format!("_return {sub}: invalid subcommand"))),
    }
}

// =============================================================================================
// _parse
// =============================================================================================

/// Byte offset of the first top-level `,` (outside quotes, compound quotes, parens, brackets).
fn top_level_comma(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let (mut paren, mut bracket, mut compound) = (0usize, 0usize, 0usize);
    let mut in_quote = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i];
        if bytes[i..].starts_with(b"`\"") {
            compound += 1;
            i += 2;
            continue;
        }
        if compound > 0 && bytes[i..].starts_with(b"\"'") {
            compound -= 1;
            i += 2;
            continue;
        }
        if compound == 0 && c == b'"' {
            in_quote = !in_quote;
        } else if !in_quote && compound == 0 {
            match c {
                b'(' => paren += 1,
                b')' => paren = paren.saturating_sub(1),
                b'[' => bracket += 1,
                b']' => bracket = bracket.saturating_sub(1),
                b',' if paren == 0 && bracket == 0 => return Some(i),
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Index just past the `)` matching the `(` at `open` (quotes respected).
fn matching_paren(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_quote = false;
    let mut i = open;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quote = !in_quote,
            b'(' if !in_quote => depth += 1,
            b')' if !in_quote => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// `_parse <sub> names : lmacname [, options]`: returns the target names, the source macro's
/// contents, and the options.
fn parse_targets(
    session: &StataSession,
    rest: &str,
) -> Result<(Vec<String>, String, String), SessionError> {
    let Some((names, src)) = rest.split_once(':') else {
        return Err(opt_err("colon required"));
    };
    let (src, opts) = split_options(src);
    let src = src.trim();
    if src.split_whitespace().count() != 1 {
        return Err(opt_err("one local macro name required after the colon"));
    }
    let value = session.local_macro(src).unwrap_or_default().to_string();
    Ok((
        names.split_whitespace().map(str::to_string).collect(),
        value,
        opts.to_string(),
    ))
}

fn exec_parse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (sub, args) = first_word(rest);
    match sub {
        "comma" => {
            let (names, value, _) = parse_targets(session, args)?;
            let [lhs, rhs] = names.as_slice() else {
                return Err(opt_err("_parse comma: two local macro names required"));
            };
            let (l, r) = match top_level_comma(&value) {
                Some(pos) => (value[..pos].trim().to_string(), value[pos..].to_string()),
                None => (value.trim().to_string(), String::new()),
            };
            session.set_local_macro(lhs.clone(), l);
            session.set_local_macro(rhs.clone(), r);
            Ok(())
        }
        "combine" => {
            let (names, value, _) = parse_targets(session, args)?;
            let [target] = names.as_slice() else {
                return Err(opt_err("_parse combine: one local macro name required"));
            };
            session.set_local_macro(target.clone(), value.trim().to_string());
            Ok(())
        }
        "expand" => exec_parse_expand(session, args),
        _ => Err(SessionError::runtime(
            197,
            format!("_parse {sub}: invalid subcommand"),
        )),
    }
}

/// One equation's text: whitespace before a top-level comma is dropped (`y x1 , a` is
/// `y x1, a`).
fn normalize_equation(inner: &str) -> String {
    let inner = inner.trim();
    match top_level_comma(inner) {
        Some(pos) => format!("{}{}", inner[..pos].trim_end(), &inner[pos..]),
        None => inner.to_string(),
    }
}

/// Whether `text` starts with keyword `kw` followed by whitespace or end.
fn starts_with_keyword(text: &str, kw: &str) -> bool {
    text.strip_prefix(kw)
        .is_some_and(|r| r.is_empty() || r.starts_with(char::is_whitespace))
}

/// End of the clause starting at the beginning of `text` (an `if`/`in` qualifier or a
/// non-parenthesised equation): the next top-level ` if `/` in `/`,` (or the end).
fn clause_end(text: &str, stop_if: bool, stop_in: bool) -> usize {
    let comma = top_level_comma(text).unwrap_or(text.len());
    let mut end = comma;
    let bytes = text.as_bytes();
    let mut in_quote = false;
    let mut paren = 0usize;
    for i in 1..comma {
        match bytes[i] {
            b'"' => in_quote = !in_quote,
            b'(' if !in_quote => paren += 1,
            b')' if !in_quote => paren = paren.saturating_sub(1),
            _ => {}
        }
        if in_quote || paren > 0 || !bytes[i - 1].is_ascii_whitespace() {
            continue;
        }
        let tail = &text[i..];
        if (stop_if && starts_with_keyword(tail, "if"))
            || (stop_in && starts_with_keyword(tail, "in"))
        {
            end = i;
            break;
        }
    }
    end
}

fn exec_parse_expand(session: &mut StataSession, args: &str) -> Result<(), SessionError> {
    let (names, value, opts) = parse_targets(session, args)?;
    let [eq_stub, gl_stub] = names.as_slice() else {
        return Err(opt_err("_parse expand: two stubs required"));
    };
    let mut gweight = false;
    for opt in parse_options(&opts)? {
        match opt.name.to_ascii_lowercase().as_str() {
            "gweight" => gweight = true,
            "common" => {}
            other => return Err(opt_err(format!("option {other} not allowed"))),
        }
    }
    let mut eqs: Vec<String> = Vec::new();
    let (mut gl_if, mut gl_in, mut gl_op, mut gl_wt) =
        (String::new(), String::new(), String::new(), String::new());
    // Trailing blanks survive in the global options (`, opt ` gives `opt `).
    let text = value.trim_start();
    if !text.starts_with('(') {
        if !text.is_empty() {
            eqs.push(text.trim_end().to_string());
        }
    } else {
        let mut pos = 0usize;
        loop {
            let rest = &text[pos..];
            let skipped = rest.len() - rest.trim_start().len();
            pos += skipped;
            let rest = &text[pos..];
            if rest.is_empty() {
                break;
            }
            if rest.starts_with('(') {
                let Some(end) = matching_paren(rest, 0) else {
                    return Err(opt_err("unmatched parenthesis"));
                };
                eqs.push(normalize_equation(&rest[1..end - 1]));
                pos += end;
                continue;
            }
            if gweight && rest.starts_with('[') && gl_wt.is_empty() {
                let Some(end) = rest.find(']') else {
                    return Err(opt_err("unmatched bracket"));
                };
                gl_wt = rest[..=end].to_string();
                pos += end + 1;
                continue;
            }
            if let Some(after) = rest.strip_prefix(',') {
                gl_op = after.trim_start().to_string();
                break;
            }
            if starts_with_keyword(rest, "if") {
                let end = clause_end(rest, false, true);
                gl_if = rest[..end].trim().to_string();
                pos += end;
                continue;
            }
            if starts_with_keyword(rest, "in") {
                let end = clause_end(rest, true, false);
                gl_in = rest[..end].trim().to_string();
                pos += end;
                continue;
            }
            let end = clause_end(rest, true, true);
            eqs.push(normalize_equation(&rest[..end]));
            pos += end;
        }
    }
    session.set_local_macro(format!("{eq_stub}_n"), eqs.len().to_string());
    for (i, eq) in eqs.into_iter().enumerate() {
        session.set_local_macro(format!("{eq_stub}_{}", i + 1), eq);
    }
    session.set_local_macro(format!("{gl_stub}_if"), gl_if);
    session.set_local_macro(format!("{gl_stub}_in"), gl_in);
    session.set_local_macro(format!("{gl_stub}_op"), gl_op);
    if gweight {
        session.set_local_macro(format!("{gl_stub}_wt"), gl_wt);
    }
    Ok(())
}

// =============================================================================================
// _vce_parserun
// =============================================================================================

/// `_vce_parserun cmdname [, options] : command-arguments`: when the arguments request a
/// replication VCE (`vce(bootstrap ...)` / `vce(jackknife ...)`), run `cmdname` under that
/// prefix and set `s(exit)` to `exit` (the caller then exits). Otherwise `s()` is reset to
/// `s(before)` (the text before the colon), `s(after)` (the text after it, verbatim), and, for a
/// nonempty `vce()`, `s(vcetype)` (its first word, `r`/`cl` abbreviations expanded).
fn exec_vce_parserun(
    session: &mut StataSession,
    rest: &str,
    depth: usize,
) -> Result<(), SessionError> {
    let Some(colon) = rest.find(':') else {
        return Err(opt_err("_vce_parserun: colon required"));
    };
    let (head, tail) = (&rest[..colon], &rest[colon + 1..]);
    let (cmd, _) = split_options(head);
    let cmd = cmd.trim();
    if cmd.is_empty() || cmd.split_whitespace().count() != 1 {
        return Err(opt_err("_vce_parserun: command name required"));
    }
    let (main, opts) = split_options(tail);
    let mut vce: Option<String> = None;
    let mut kept: Vec<String> = Vec::new();
    for tok in super::ado_loader::split_option_tokens(opts) {
        if tok.arg.is_some() && abbrev(&tok.name.to_ascii_lowercase(), "vce", 3) {
            vce = tok.arg.clone();
        } else {
            kept.push(tok.raw.clone());
        }
    }
    let (vtype, vopts) = split_options(vce.as_deref().unwrap_or(""));
    let vtype_word = vtype.split_whitespace().next().unwrap_or("");
    let vtype = vtype_word.to_ascii_lowercase();
    let prefix = if abbrev(&vtype, "bootstrap", 4) {
        "bootstrap"
    } else if abbrev(&vtype, "jackknife", 4) || vtype == "jknife" {
        "jackknife"
    } else {
        let s = session.s_returns_mut();
        s.clear();
        s.set_macro("before", head.trim_start());
        s.set_macro("after", tail);
        if !vtype.is_empty() {
            let shown = if abbrev(&vtype, "robust", 1) {
                "robust"
            } else if abbrev(&vtype, "cluster", 2) {
                "cluster"
            } else {
                vtype_word
            };
            s.set_macro("vcetype", shown);
        }
        return Ok(());
    };
    let mut line = String::from(prefix);
    if !vopts.trim().is_empty() {
        line.push_str(", ");
        line.push_str(vopts.trim());
    }
    line.push_str(": ");
    line.push_str(cmd);
    line.push(' ');
    line.push_str(main.trim());
    if !kept.is_empty() {
        line.push_str(", ");
        line.push_str(&kept.join(" "));
    }
    super::execute_source_at_depth(session, "_vce_parserun", &line, None, depth + 1, false)?;
    let s = session.s_returns_mut();
    s.clear();
    s.set_macro("exit", "exit");
    Ok(())
}

// =============================================================================================
// _vce_parse
// =============================================================================================

/// Parse a Stata capital-prefix abbreviation token (e.g. `CLuster` -> `("cluster", 2)`,
/// `Robust` -> `("robust", 1)`, `OIM` -> `("oim", 3)`, `conventional` -> `("conventional", 12)`).
fn parse_vce_spec_token(tok: &str) -> (String, usize) {
    let leading_upper = tok.bytes().take_while(|b| b.is_ascii_uppercase()).count();
    let min_len = if leading_upper == 0 {
        tok.len()
    } else {
        leading_upper
    };
    (tok.to_ascii_lowercase(), min_len)
}

/// Resolve space-separated variable names (allowing string variables, rejecting nonexistent vars
/// with `r(111)`).
fn resolve_cluster_varlist(session: &StataSession, raw: &str) -> Result<String, SessionError> {
    let toks: Vec<&str> = raw.split_whitespace().collect();
    if toks.is_empty() {
        return Err(opt_err("cluster variable required"));
    }
    let mut resolved = Vec::with_capacity(toks.len());
    for tok in toks {
        resolved.push(super::ado_loader::resolve_var_abbrev(session, tok)?);
    }
    Ok(resolved.join(" "))
}

/// `_vce_parse [touse] [, optlist(list) argoptlist(list) pwallowed(list) old] : [weight] [, vce(...) robust cluster(...)]`:
/// parse and validate `vce()` / legacy `robust` / `cluster()` options, mark out rows with
/// missing cluster values in optional `touse`, and store canonical `r(vce)`, `r(vceopt)`,
/// `r(vceargs)`, `r(cluster)`, `r(robust)` macros.
fn exec_vce_parse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    session.r_returns_mut().clear();
    let Some(colon) = rest.find(':') else {
        return Err(opt_err("_vce_parse: colon required"));
    };
    let (head, tail) = (&rest[..colon], &rest[colon + 1..]);
    let (head_main, head_opts) = split_options(head);
    let touse_var = {
        let toks: Vec<&str> = head_main.split_whitespace().collect();
        match toks.as_slice() {
            [] => None,
            [tok] => {
                let resolved = super::ado_loader::resolve_var_abbrev(session, tok)?;
                if session
                    .dataset()
                    .variable(&resolved)
                    .is_some_and(|v| v.storage_type().is_string())
                {
                    return Err(opt_err("type mismatch"));
                }
                Some(resolved)
            }
            ["if" | "in", ..] => {
                return Err(SessionError::runtime(101, "if and in not allowed"));
            }
            _ => {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
        }
    };

    let mut opt_specs: Vec<(String, usize)> = Vec::new();
    let mut argopt_specs: Vec<(String, usize)> = Vec::new();
    let mut pwallowed_specs: Option<Vec<(String, usize)>> = None;
    let mut saw_opt = false;
    let mut saw_argopt = false;
    let mut allow_old = false;

    for opt in parse_options(head_opts)? {
        let name = opt.raw_name.as_str();
        match name {
            n if n.len() >= 3 && "optlist".starts_with(n) => {
                if saw_opt {
                    return Err(opt_err("option opt() specified more than once"));
                }
                let Some(arg) = opt.arg else {
                    return Err(opt_err("option opt() requires argument"));
                };
                saw_opt = true;
                opt_specs = arg.split_whitespace().map(parse_vce_spec_token).collect();
            }
            n if n.len() >= 6 && "argoptlist".starts_with(n) => {
                if saw_argopt {
                    return Err(opt_err("option argopt() specified more than once"));
                }
                let Some(arg) = opt.arg else {
                    return Err(opt_err("option argopt() requires argument"));
                };
                saw_argopt = true;
                argopt_specs = arg.split_whitespace().map(parse_vce_spec_token).collect();
            }
            n if n.len() >= 2 && "pwallowed".starts_with(n) => {
                if pwallowed_specs.is_some() {
                    return Err(opt_err("option pwallowed() specified more than once"));
                }
                let Some(arg) = opt.arg else {
                    return Err(opt_err("option pwallowed() requires argument"));
                };
                pwallowed_specs = Some(arg.split_whitespace().map(parse_vce_spec_token).collect());
            }
            "old" => {
                if opt.arg.is_some() {
                    return Err(opt_err("option old takes no argument"));
                }
                if allow_old {
                    return Err(opt_err("option old specified more than once"));
                }
                allow_old = true;
            }
            other => return Err(opt_err(format!("option {other} not allowed"))),
        }
    }

    let (tail_main, tail_opts) = split_options(tail);
    let (tail_no_wt, weight) = crate::estimation::sample::extract_weight_clause(tail_main)?;
    if !tail_no_wt.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist/if/in not allowed"));
    }
    let is_pweight = weight
        .as_ref()
        .is_some_and(|w| matches!(w.kind, crate::estimation::sample::WeightKind::Probability));

    let mut vce_raw: Option<String> = None;
    let mut old_robust = false;
    let mut old_cluster: Option<String> = None;
    for opt in parse_options(tail_opts)? {
        let name = opt.raw_name.as_str();
        if name == "vce" {
            if vce_raw.is_some() {
                return Err(opt_err("option vce() specified more than once"));
            }
            let Some(arg) = opt.arg else {
                return Err(opt_err("option vce() requires argument"));
            };
            if arg.is_empty() && opt.raw_arg.is_some_and(|raw| !raw.is_empty()) {
                return Err(opt_err("invalid vce() option"));
            }
            vce_raw = Some(arg);
        } else if allow_old && !name.is_empty() && "robust".starts_with(name) {
            if opt.arg.is_some() {
                return Err(opt_err("option robust takes no argument"));
            }
            if old_robust {
                return Err(opt_err("option robust specified more than once"));
            }
            old_robust = true;
        } else if allow_old && name.len() >= 2 && "cluster".starts_with(name) {
            if old_cluster.is_some() {
                return Err(opt_err("option cluster() specified more than once"));
            }
            let Some(arg) = opt.arg else {
                return Err(opt_err("option cluster() requires argument"));
            };
            // Black-box Stata 19.5: `cluster()` takes one variable, and an empty one counts as not
            // given.
            if arg.split_whitespace().nth(1).is_some() {
                return Err(SessionError::runtime(103, "cluster(): too many variables"));
            }
            old_cluster = Some(arg);
        } else {
            return Err(opt_err(format!("option {name} not allowed")));
        }
    }

    let old_cluster = old_cluster.filter(|arg| !arg.trim().is_empty());
    let chosen: Option<(String, Option<String>)> = match vce_raw.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => {
            let (first, args_rest) = match raw.find(|c: char| c.is_ascii_whitespace() || c == ',') {
                Some(idx) => (&raw[..idx], raw[idx..].trim()),
                None => (raw, ""),
            };
            // Black-box Stata 19.5: `vce()` names match case-sensitively in lowercase, and when
            // multiple `opt()`/`argopt()` entries match an abbreviation (e.g. `opt(HC2 HC3)` with
            // `vce(hc)`), the first listed entry wins.
            if first.is_empty() || first.bytes().any(|b| b.is_ascii_uppercase()) {
                return Err(opt_err(format!("vcetype '{first}' not allowed")));
            }
            let mut matches_found: Vec<(String, bool)> = Vec::new();
            for (canon, min_len) in &opt_specs {
                if first.len() >= *min_len && canon.starts_with(first) {
                    matches_found.push((canon.clone(), false));
                }
            }
            for (canon, min_len) in &argopt_specs {
                if first.len() >= *min_len && canon.starts_with(first) {
                    matches_found.push((canon.clone(), true));
                }
            }
            if matches_found.is_empty() {
                return Err(opt_err(format!("vcetype '{first}' not allowed")));
            }
            let (canon, takes_arg) = matches_found.remove(0);
            let resolved_args = if takes_arg {
                if args_rest.is_empty() {
                    return Err(opt_err(format!("vce({canon}) requires an argument")));
                }
                if canon == "cluster" {
                    if args_rest.contains(',') {
                        return Err(opt_err(format!("invalid vce({raw})")));
                    }
                    Some(resolve_cluster_varlist(session, args_rest)?)
                } else {
                    Some(args_rest.split_whitespace().collect::<Vec<_>>().join(" "))
                }
            } else {
                if !args_rest.is_empty() {
                    return Err(opt_err(format!("vce({canon}) takes no argument")));
                }
                None
            };

            if old_robust && !matches!(canon.as_str(), "oim" | "robust" | "cluster") {
                return Err(opt_err("options robust and vce() may not be combined"));
            }
            if let Some(ref ocl) = old_cluster {
                let resolved_ocl = resolve_cluster_varlist(session, ocl)?;
                if canon == "oim" {
                    // Stata 19.5 allows `cluster(...) vce(oim)` with `vce(oim)` winning.
                } else if canon == "cluster" {
                    if resolved_args.as_deref() != Some(resolved_ocl.as_str()) {
                        return Err(SessionError::runtime(
                            100,
                            "options cluster() and vce(cluster ...) conflict",
                        ));
                    }
                } else {
                    return Err(opt_err("options cluster() and vce() may not be combined"));
                }
            }
            Some((canon, resolved_args))
        }
        _ => {
            if let Some(ref ocl) = old_cluster {
                if !argopt_specs.iter().any(|(c, _)| c == "cluster") {
                    return Err(opt_err("option cluster() not allowed"));
                }
                let resolved_ocl = resolve_cluster_varlist(session, ocl)?;
                Some(("cluster".to_string(), Some(resolved_ocl)))
            } else if old_robust {
                if !opt_specs.iter().any(|(c, _)| c == "robust") {
                    return Err(opt_err("option robust not allowed"));
                }
                Some(("robust".to_string(), None))
            } else if is_pweight {
                Some(("robust".to_string(), None))
            } else {
                None
            }
        }
    };

    if let Some((vce, args)) = chosen {
        if is_pweight {
            // Black-box Stata 19.5: `pwallowed()` extends the default `{robust, cluster}` set
            // allowed with pweights; it does not revoke `robust` or `cluster`.
            let allowed = matches!(vce.as_str(), "robust" | "cluster")
                || pwallowed_specs
                    .as_ref()
                    .is_some_and(|specs| specs.iter().any(|(c, _)| c == &vce));
            if !allowed {
                return Err(opt_err(format!("vce({vce}) is not allowed with pweights")));
            }
        }
        if vce == "cluster"
            && let Some(ref cl_args) = args
            && let Some(ref touse_name) = touse_var
        {
            let cl_vars: Vec<&str> = cl_args.split_whitespace().collect();
            let n_obs = session.dataset().n_obs();
            let mut to_zero: Vec<usize> = Vec::new();
            for row in 0..n_obs {
                let any_missing = cl_vars.iter().any(|cv| {
                    session
                        .dataset()
                        .variable(cv)
                        .and_then(|v| v.data().get(row))
                        .is_none_or(|val| match val {
                            StataValue::Numeric(StataNum::Finite(_)) => false,
                            StataValue::Numeric(StataNum::Missing(_)) => true,
                            other => other.as_bytes_if_string().is_none_or(<[u8]>::is_empty),
                        })
                });
                if any_missing {
                    to_zero.push(row);
                }
            }
            for row in to_zero {
                session.dataset_mut().set_cell(
                    touse_name,
                    row,
                    StataValue::Numeric(StataNum::Finite(0.0)),
                )?;
            }
        }
        let r = session.r_returns_mut();
        r.set_macro("vce", &vce);
        if let Some(args) = args {
            r.set_macro("vceopt", format!("vce({vce} {args})"));
            r.set_macro("vceargs", &args);
            if vce == "cluster" {
                r.set_macro("cluster", &args);
                r.set_macro("robust", "robust");
            }
        } else {
            r.set_macro("vceopt", format!("vce({vce})"));
            if vce == "robust" {
                r.set_macro("robust", "robust");
            }
        }
    }
    Ok(())
}

// =============================================================================================
// _assert, cscript
// =============================================================================================

fn exec_assert(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let spec = "anything(equalok) [, rc(string) msg(string)]";
    let line = super::ado_loader::bind_command_line(session, spec, rest)?;
    let bound = |name| super::ado_support::bound(&line, name);
    // Black-box Stata 19.5: the expression goes to `assert`. Any error of `assert` is reported as
    // `rc()`, an expression that is evaluated only then.
    let checked = check_assertion(session, bound("anything"));
    let Err(error) = checked else { return Ok(()) };
    let rc = match bound("rc") {
        "" => error.rc(),
        exp => match super::expr::eval_inline_expr(session, exp)? {
            // A number that is no 32-bit integer becomes the smallest one, as a missing value does.
            StataScalar::Float(rc)
                if (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&rc.trunc()) =>
            {
                rc as i32
            }
            StataScalar::Float(_) | StataScalar::Missing(_) => i32::MIN,
            StataScalar::String(_) => return Err(SessionError::runtime(111, "rc() invalid")),
        },
    };
    let message = match bound("msg") {
        "" => error.to_string(),
        msg => msg.to_string(),
    };
    Err(SessionError::runtime(rc, message))
}

/// Black-box Stata 19.5: a condition with a part that belongs to an observation has to hold in all of
/// them (without data it does). Any other condition, also one with random draws, is evaluated once.
fn check_assertion(session: &mut StataSession, exp: &str) -> Result<(), SessionError> {
    super::ado_loader::check_whole_expression(session, exp, true)?;
    let statement = format!("assert {exp}");
    let statement = crate::estimation::postest::rewrite_statement_refs(session, &statement)?
        .unwrap_or(statement);
    let condition = super::expr::parse_expr(&statement["assert ".len()..])?;
    let n_obs = session.dataset().n_obs();
    let message = if is_per_observation(session, &condition) {
        let holds = crate::commands::eval_row_selection_from_ast(session, Some(&condition), None)?;
        match n_obs - holds.count() {
            0 => return Ok(()),
            1 => "1 contradiction in assertion".to_string(),
            n => format!("{n} contradictions in assertion"),
        }
    } else {
        let row = (n_obs > 0).then_some(0);
        let value = super::expr::eval_expr(&condition, session, row)?;
        if value.as_num()?.is_truthy() {
            return Ok(());
        }
        "assertion is false".to_string()
    };
    Err(SessionError::runtime(9, message))
}

/// Whether an expression has a part that belongs to an observation: `_n`, a variable without a
/// fixed subscript, `sum()` or the `e(sample)` of the current results. `_N`, `x[1]` and random
/// draws are no such parts.
fn is_per_observation(session: &StataSession, expr: &super::expr::Expr) -> bool {
    use super::expr::Expr;
    let check = |expr| is_per_observation(session, expr);
    match expr {
        Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => false,
        Expr::TsVar { .. } => true,
        Expr::Ident(name) => match name.as_str() {
            "_n" => true,
            "_N" | "_pi" | "_rc" | "_cons" => false,
            name => {
                crate::estimation::postest::resolve_dataset_var_is_string(session, name).is_some()
            }
        },
        Expr::Subscript { index: expr, .. } | Expr::Unary { expr, .. } => check(expr),
        Expr::Binary { left, right, .. } => check(left) || check(right),
        Expr::Call { name, args } => match name.as_str() {
            "e" if matches!(args.as_slice(), [Expr::Ident(name)] if name == "sample") => {
                session.e_sample().is_some()
            }
            "e" | "r" | "return" | "s" | "c" | "scalar" | "has_eprop" => false,
            "sum" | "tin" | "twithin" | "__stata_fv_expr" => true,
            _ => args.iter().any(check),
        },
    }
}

/// `cscript [title] [adofile names]`: certification-script preamble — `clear all` and a title
/// line.
fn exec_cscript(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    crate::commands::data::exec_clear(session, "all")?;
    // Black-box verified: unlike `clear all`, `cscript` also drops every global macro.
    session.clear_globals();
    session.ado_spine_mut().clear_all();
    session.margins_runs.clear();
    session.ado_spine_mut().level = None;
    let title = rest.trim();
    session.write_output_line(&"-".repeat(78));
    if !title.is_empty() {
        session.write_output_line(title);
    }
    Ok(())
}

// =============================================================================================
// findfile, sysdir
// =============================================================================================

/// Codeword (`STATA` `BASE` `SITE` `PLUS` `PERSONAL` `OLDPLACE`) value with a trailing `/`.
fn sysdir_value(session: &StataSession, codeword: &str) -> Option<String> {
    let upper = codeword.to_ascii_uppercase();
    if let Some(v) = session.ado_spine().sysdir_overrides.get(&upper) {
        return Some(v.clone());
    }
    let dirs = session.ado_sysdirs();
    let with_slash = |p: &Option<std::path::PathBuf>| {
        p.as_ref()
            .map(|p| {
                let s = p.display().to_string();
                if s.ends_with('/') { s } else { format!("{s}/") }
            })
            .unwrap_or_default()
    };
    match upper.as_str() {
        "STATA" | "BASE" => Some(String::new()),
        "SITE" => Some(with_slash(&session.site_ado_dir().cloned())),
        "PLUS" => Some(with_slash(&dirs.plus)),
        "PERSONAL" => Some(with_slash(&dirs.personal)),
        "OLDPLACE" => Some(with_slash(&dirs.oldplace)),
        _ => None,
    }
}

/// `` `: sysdir CODEWORD' ``.
pub(crate) fn ext_sysdir(session: &StataSession, rest: &str) -> Result<String, SessionError> {
    let word = rest.trim();
    sysdir_value(session, word)
        .ok_or_else(|| SessionError::runtime(198, format!("{word} invalid sysdir codeword")))
}

fn exec_sysdir(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (sub, args) = first_word(rest);
    match sub.to_ascii_lowercase().as_str() {
        "" | "l" | "li" | "lis" | "list" => {
            for code in ["STATA", "BASE", "SITE", "PLUS", "PERSONAL", "OLDPLACE"] {
                let value = sysdir_value(session, code).unwrap_or_default();
                session.write_output_line(&format!("{code:>10}:  {value}"));
            }
            Ok(())
        }
        "set" => {
            let (code, path) = first_word(args);
            let path = path.trim();
            let path = path
                .strip_prefix('"')
                .and_then(|p| p.strip_suffix('"'))
                .unwrap_or(path);
            if path.is_empty() {
                return Err(opt_err("sysdir set: directory required"));
            }
            let upper = code.to_ascii_uppercase();
            let mut dirs: AdoSysdirs = session.ado_sysdirs().clone();
            let dir = std::path::PathBuf::from(path.trim_end_matches('/'));
            match upper.as_str() {
                "PLUS" => dirs.plus = Some(dir),
                "PERSONAL" => dirs.personal = Some(dir),
                "OLDPLACE" => dirs.oldplace = Some(dir),
                "STATA" | "BASE" | "SITE" => {
                    let shown = if path.ends_with('/') {
                        path.to_string()
                    } else {
                        format!("{path}/")
                    };
                    session
                        .ado_spine_mut()
                        .sysdir_overrides
                        .insert(upper, shown);
                    return Ok(());
                }
                _ => return Err(opt_err(format!("{code} invalid sysdir codeword"))),
            }
            session.set_ado_sysdirs(dirs);
            Ok(())
        }
        _ => Err(opt_err(format!("sysdir {sub}: invalid subcommand"))),
    }
}

/// `findfile filename [, path(pathlist) nodescend all]`: search the ado path (or `path()`) for
/// `filename` and the `<letter>/filename` subdirectory form; saves `r(fn)` (601 when absent).
fn exec_findfile(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    let mut path_opt: Option<String> = None;
    let mut nodescend = false;
    let mut all = false;
    for opt in parse_options(opts)? {
        match opt.name.to_ascii_lowercase().as_str() {
            "path" => path_opt = Some(opt.arg.unwrap_or_default()),
            "nodescend" => nodescend = true,
            "all" => all = true,
            other => return Err(opt_err(format!("option {other} not allowed"))),
        }
    }
    let raw = main.trim();
    let name = raw
        .strip_prefix('"')
        .and_then(|n| n.strip_suffix('"'))
        .unwrap_or(raw);
    if name.is_empty() || name.contains(['/', '\\']) {
        return Err(opt_err("findfile: one file name required"));
    }
    let saved_path = session.ado_path().to_vec();
    if let Some(list) = &path_opt {
        let list = list.trim().trim_matches('"');
        if !list.is_empty() {
            let entries: Vec<AdoPathEntry> = list
                .split(';')
                .map(str::trim)
                .filter(|e| !e.is_empty())
                .map(|e| match e.to_ascii_uppercase().as_str() {
                    "BASE" | "STATA" => AdoPathEntry::Base,
                    "SITE" => AdoPathEntry::Site,
                    "PLUS" => AdoPathEntry::Plus,
                    "PERSONAL" => AdoPathEntry::Personal,
                    "OLDPLACE" => AdoPathEntry::Oldplace,
                    "." => AdoPathEntry::Cwd,
                    _ => AdoPathEntry::Dir(e.trim_matches('"').to_string()),
                })
                .collect();
            if !entries.is_empty() {
                session.set_ado_path(entries);
            }
        }
    }
    let dirs = super::ado_loader::open_ado_search_dirs(session);
    let wd = session.working_directory().to_path_buf();
    session.set_ado_path(saved_path);
    let letter = name
        .chars()
        .next()
        .filter(char::is_ascii_alphabetic)
        .map_or_else(|| "_".to_string(), |c| c.to_ascii_lowercase().to_string());
    let mut found: Vec<String> = Vec::new();
    let check = &super::ado_loader::clean_room_source_check;
    for dir in &dirs {
        let base = if dir.display() == wd.as_path() {
            std::path::PathBuf::from(".")
        } else {
            dir.display().to_path_buf()
        };
        if dir.open_file(name, check).is_ok() {
            found.push(display_found(&base.join(name)));
        } else if !nodescend
            && let Ok(sub) = dir.walk(
                std::path::Path::new(&letter),
                &super::ado_loader::clean_room_dir_check,
            )
            && sub.open_file(name, check).is_ok()
        {
            found.push(display_found(&base.join(&letter).join(name)));
        }
        if !all && !found.is_empty() {
            break;
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    if found.is_empty() {
        return Err(SessionError::runtime(
            601,
            format!("file \"{name}\" not found"),
        ));
    }
    let fn_value = if all {
        found
            .iter()
            .map(|f| format!("\"{f}\""))
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        found[0].clone()
    };
    r.set_macro("fn", fn_value);
    for f in found {
        session.write_output_line(&f);
    }
    Ok(())
}

fn display_found(path: &std::path::Path) -> String {
    let text = path.display().to_string();
    text.strip_prefix("./")
        .map_or(text.clone(), |t| format!("./{t}"))
}

// =============================================================================================
// c() values, creturn list
// =============================================================================================

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const WEEKDAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

/// The UTC offset (seconds) of the local time zone at Unix time `now`, read from the TZif data
/// `TZ` names (`:Area/City` or `Area/City`) or `/etc/localtime`; `0` (UTC) when unavailable.
fn local_utc_offset(now: i64) -> i64 {
    let path = match std::env::var("TZ") {
        Ok(tz) if !tz.is_empty() => {
            let tz = tz.trim_start_matches(':');
            if tz.starts_with('/') {
                std::path::PathBuf::from(tz)
            } else {
                std::path::Path::new("/usr/share/zoneinfo").join(tz)
            }
        }
        _ => std::path::PathBuf::from("/etc/localtime"),
    };
    std::fs::read(path)
        .ok()
        .and_then(|bytes| tzif_offset(&bytes, now))
        .unwrap_or(0)
}

/// UTC offset from TZif data at `now` (the last transition at or before `now`).
fn tzif_offset(data: &[u8], now: i64) -> Option<i64> {
    fn be32(d: &[u8], at: usize) -> Option<i64> {
        d.get(at..at + 4)
            .map(|b| i64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])))
    }
    fn header(d: &[u8], at: usize) -> Option<[usize; 6]> {
        if d.get(at..at + 4)? != b"TZif" {
            return None;
        }
        let mut out = [0usize; 6];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = usize::try_from(be32(d, at + 20 + 4 * i)?).ok()?;
        }
        Some(out)
    }
    let [isutc, isstd, leap, timecnt, typecnt, charcnt] = header(data, 0)?;
    let version = *data.get(4)?;
    let v1_len = timecnt * 5 + typecnt * 6 + charcnt + leap * 8 + isstd + isutc;
    let (base, tsize, counts) = if version >= b'2' {
        let at = 44 + v1_len;
        (at + 44, 8usize, header(data, at)?)
    } else {
        (
            44usize,
            4usize,
            [isutc, isstd, leap, timecnt, typecnt, charcnt],
        )
    };
    let [_, _, _, timecnt, typecnt, _] = counts;
    if typecnt == 0 {
        return None;
    }
    let times_at = base;
    let idx_at = times_at + timecnt * tsize;
    let types_at = idx_at + timecnt;
    let mut type_idx = 0usize;
    for i in 0..timecnt {
        let t = if tsize == 8 {
            let b = data.get(times_at + 8 * i..times_at + 8 * i + 8)?;
            i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        } else {
            be32(data, times_at + 4 * i)?
        };
        if t > now {
            break;
        }
        type_idx = usize::from(*data.get(idx_at + i)?);
    }
    be32(data, types_at + 6 * type_idx)
}

/// Local `(year, month, day, weekday, hh, mm, ss)` now.
fn local_now() -> (i64, u32, u32, usize, i64, i64, i64) {
    #[cfg(not(target_arch = "wasm32"))]
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0));
    #[cfg(target_arch = "wasm32")]
    let now = web_time::SystemTime::now()
        .duration_since(web_time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(0));
    let local = now + local_utc_offset(now);
    let days = local.div_euclid(86_400);
    let secs = local.rem_euclid(86_400);
    // `civil_from_days` counts from 01jan1960; 01jan1970 is day 3653.
    let (y, m, d) = super::expr_ext::civil_from_days(days + 3653);
    // 1970-01-01 was a Thursday.
    let weekday = usize::try_from((days + 4).rem_euclid(7)).unwrap_or(0);
    (y, m, d, weekday, secs / 3600, (secs / 60) % 60, secs % 60)
}

/// Machine host name (`c(hostname)`).
fn host_name() -> String {
    ["/proc/sys/kernel/hostname", "/etc/hostname"]
        .iter()
        .find_map(|path| {
            std::fs::read_to_string(path)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            ["HOSTNAME", "COMPUTERNAME"]
                .iter()
                .find_map(|var| std::env::var(var).ok().filter(|s| !s.is_empty()))
        })
        .unwrap_or_default()
}

fn num(v: f64) -> StataValue {
    StataValue::Numeric(StataNum::Finite(v))
}

fn text(v: impl Into<String>) -> StataValue {
    StataValue::Str(v.into())
}

/// Spine `c()` values (`None` for names this module does not define).
/// `c(born_date)`: the build date of the emulated Stata 19.5 executable.
pub(crate) const BORN_DATE: &str = "04 Nov 2026";
/// [`BORN_DATE`] as a `%td` day number (what `query born` leaves in `$S_1`).
pub(crate) const BORN_DATE_TD: i64 = 24_414;

/// Format local current date/time in Stata's 17-character `.dta` / `c(filedate)` format
/// (`dd Mon yyyy HH:MM`, space-padded single-digit day matching `c(current_date)`).
#[must_use]
pub(crate) fn current_filedate() -> String {
    let (y, m, d, _, hh, mm, _) = local_now();
    format!(
        "{d:>2} {} {y:04} {hh:02}:{mm:02}",
        &MONTHS[(m - 1) as usize][..3]
    )
}

#[must_use]
pub(crate) fn c_value(session: &StataSession, name: &str) -> Option<StataValue> {
    let os_is_mac = cfg!(target_os = "macos");
    let os_is_windows = cfg!(target_os = "windows");
    let folder = |path: &std::path::Path| text(super::macros::path_text(path));
    Some(match name {
        "pwd" => folder(&super::absolute_directory(session.working_directory())),
        "tmpdir" => folder(&std::env::temp_dir()),
        "dirsep" => text("/"),
        "version_rng" => num(14.0),
        // Black-box Stata 19.5: empty until they are set, which Rustata refuses.
        "copycolor" | "locale_ui" | "lstretch" | "showbaselevels" | "showemptycells"
        | "showomitted" | "tracehilite" => text(""),
        "stata_version" => num(19.5),
        "frame" => text(session.current_frame_name().to_string()),
        "frames" => text(session.frame_names().join(" ")),
        "level" => num(confidence_level(session)),
        // The order of the runs shows in the time.
        "current_date" => {
            session.note_refused();
            let (y, m, d, ..) = local_now();
            text(format!("{d:>2} {} {y}", &MONTHS[(m - 1) as usize][..3]))
        }
        "current_time" => {
            session.note_refused();
            let (.., hh, mm, ss) = local_now();
            text(format!("{hh:02}:{mm:02}:{ss:02}"))
        }
        "born_date" => text(BORN_DATE),
        "flavor" => text("IC"),
        "edition" => text("BE"),
        "edition_real" => text("SE"),
        "SE" => num(1.0),
        "bit" => num(64.0),
        "os" => text(if os_is_mac {
            "MacOSX"
        } else if os_is_windows {
            "Windows"
        } else {
            "Unix"
        }),
        "osdtl" => text(""),
        "machine_type" => text(match (os_is_mac, cfg!(target_arch = "aarch64")) {
            (true, true) => "Mac (Apple Silicon)",
            (true, false) => "Mac (Intel 64-bit)",
            (false, true) => "PC (64-bit ARM)",
            (false, false) => "PC (64-bit x86-64)",
        }),
        "byteorder" => text("lohi"),
        "type" => text(
            if matches!(session.default_numeric_type(), StataStorageType::Double) {
                "double"
            } else {
                "float"
            },
        ),
        "hostname" => text(host_name()),
        "username" => text(
            std::env::var("USER")
                .or_else(|_| std::env::var("LOGNAME"))
                .or_else(|_| std::env::var("USERNAME"))
                .unwrap_or_default(),
        ),
        "sysdir_stata" => text(sysdir_value(session, "STATA").unwrap_or_default()),
        "sysdir_base" => text(sysdir_value(session, "BASE").unwrap_or_default()),
        "sysdir_site" => text(sysdir_value(session, "SITE").unwrap_or_default()),
        "sysdir_plus" => text(sysdir_value(session, "PLUS").unwrap_or_default()),
        "sysdir_personal" => text(sysdir_value(session, "PERSONAL").unwrap_or_default()),
        "sysdir_oldplace" => text(sysdir_value(session, "OLDPLACE").unwrap_or_default()),
        // The ado-path as Stata reports it: `;`-separated entries, system directories by
        // codeword (`BASE;SITE;.;PERSONAL;PLUS;OLDPLACE` by default), `adopath +` / `++`
        // directories as typed (what `ms_get_version` hands to Mata `findfile()`).
        "adopath" => text(
            session
                .ado_path()
                .iter()
                .map(|entry| match entry {
                    AdoPathEntry::Base => "BASE".to_string(),
                    AdoPathEntry::Site => "SITE".to_string(),
                    AdoPathEntry::Cwd => ".".to_string(),
                    AdoPathEntry::Personal => "PERSONAL".to_string(),
                    AdoPathEntry::Plus => "PLUS".to_string(),
                    AdoPathEntry::Oldplace => "OLDPLACE".to_string(),
                    AdoPathEntry::Dir(raw) => raw.clone(),
                })
                .collect::<Vec<_>>()
                .join(";"),
        ),
        "mode" => text("batch"),
        "console" => text("console"),
        "more" | "rmsg" | "trace" => text("off"),
        "varabbrev" => text(if session.varabbrev() { "on" } else { "off" }),
        "checksum" => text(if session.ado_spine().checksum_on {
            "on"
        } else {
            "off"
        }),
        "graphics" => text(if session.ado_spine().graphics_off {
            "off"
        } else {
            "on"
        }),
        "maxvar" => num(5000.0),
        // The smallest type that holds the number of every row.
        "obs_t" => text(match session.dataset().n_obs() {
            0..=100 => "byte",
            101..=32_740 => "int",
            _ => "long",
        }),
        "changed" => num(f64::from(u8::from(session.dataset().is_dirty()))),
        "filename" => text(session.dataset().source_path().unwrap_or("")),
        "filedate" => text(session.dataset().file_date().unwrap_or("")),
        "alpha" => text("a b c d e f g h i j k l m n o p q r s t u v w x y z"),
        "ALPHA" => text("A B C D E F G H I J K L M N O P Q R S T U V W X Y Z"),
        "Mons" => text(MONTHS.iter().map(|m| &m[..3]).collect::<Vec<_>>().join(" ")),
        "Months" => text(MONTHS.join(" ")),
        "Wdays" => text(
            WEEKDAYS
                .iter()
                .map(|d| &d[..3])
                .collect::<Vec<_>>()
                .join(" "),
        ),
        "Weekdays" => text(WEEKDAYS.join(" ")),
        "rc" => num(f64::from(session.last_rc())),
        "epsdouble" => num(f64::EPSILON),
        "smallestdouble" => num(f64::MIN_POSITIVE),
        "epsfloat" => num(f64::from(f32::EPSILON)),
        "max_N_theory" => num(2_147_483_620.0),
        "dp" => text("period"),
        "linesize" => num(session.linesize() as f64),
        "pagesize" => num(23.0),
        "emptycells" => text("keep"),
        "maxiter" => num(300.0),
        "searchdefault" => text("all"),
        "noisily" => num(if session.output_enabled() { 1.0 } else { 0.0 }),
        "sortseed" | "sortrngstate" => text(session.sort_stream().code()),
        "rng" => text(session.rng_state().setting().name()),
        "rng_current" => text(session.rng_state().current().name()),
        "niceness" => num(5.0),
        "width" => num(session
            .dataset()
            .variables()
            .iter()
            .map(|v| match v.storage_type() {
                StataStorageType::Byte => 1.0,
                StataStorageType::Int => 2.0,
                StataStorageType::Long | StataStorageType::Float => 4.0,
                StataStorageType::Double | StataStorageType::StrL => 8.0,
                StataStorageType::Str(n) => f64::from(n),
            })
            .sum()),
        _ => return super::system_settings::value(session, name),
    })
}

/// `creturn list`: a listing of the spine and kernel `c()` values.
fn exec_creturn(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let sub = rest.trim().to_ascii_lowercase();
    if !matches!(sub.as_str(), "list" | "l" | "li" | "lis") {
        return Err(opt_err("creturn list required"));
    }
    const NAMES: &[&str] = &[
        "current_date",
        "current_time",
        "rmsg",
        "stata_version",
        "version",
        "born_date",
        "flavor",
        "bit",
        "SE",
        "MP",
        "processors",
        "processors_max",
        "processors_lic",
        "processors_mach",
        "os",
        "osdtl",
        "machine_type",
        "byteorder",
        "sysdir_stata",
        "sysdir_base",
        "sysdir_site",
        "sysdir_plus",
        "sysdir_personal",
        "sysdir_oldplace",
        "N",
        "k",
        "width",
        "changed",
        "filename",
        "filedate",
        "level",
        "seed",
        "matsize",
        "rc",
        "pi",
        "alpha",
        "ALPHA",
        "Mons",
        "Months",
        "Wdays",
        "Weekdays",
    ];
    for name in NAMES {
        let value = super::expr::eval_scalar_expr(session, &format!("c({name})"))
            .map(|v| match v {
                StataScalar::String(s) if s.len() > 60 => format!("\"{}...\"", &s[..60]),
                StataScalar::String(s) => format!("\"{s}\""),
                other => other.to_macro_string(),
            })
            .unwrap_or_default();
        session.write_output_line(&format!("{:>20} = {value}", format!("c({name})")));
    }
    Ok(())
}

// =============================================================================================
// set level
// =============================================================================================

/// `set level #` (10..=99.99, at most two decimals).
pub(crate) fn exec_set_level(session: &mut StataSession, value: &str) -> Result<(), SessionError> {
    let v = match super::expr::eval_scalar_expr(session, value.trim()) {
        Ok(StataScalar::Float(v)) => v,
        _ => return Err(opt_err("set level: number required")),
    };
    if !(10.0..=99.99).contains(&v) || ((v * 100.0).round() - v * 100.0).abs() > 1e-6 {
        return Err(opt_err(
            "level() must be between 10 and 99.99 inclusive with at most two decimals",
        ));
    }
    session.ado_spine_mut().level = Some(v);
    let formatted = if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    };
    session.ado_spine_mut().level_str = Some(formatted);
    Ok(())
}

// =============================================================================================
// _coef_table, _coef_table_header, _bs_display
// =============================================================================================

fn missing_cell() -> MatrixCell {
    MatrixCell::Missing(StataMissing::Dot)
}

fn finite_cell(v: Option<f64>) -> MatrixCell {
    match v {
        Some(x) if x.is_finite() => MatrixCell::Finite(x),
        _ => missing_cell(),
    }
}

fn cell_value(c: &MatrixCell) -> Option<f64> {
    match c {
        MatrixCell::Finite(x) => Some(*x),
        MatrixCell::Missing(_) => None,
    }
}

/// Black-box Stata 19.5: no coefficient table with an `e(error)` that does not fit `e(b)`.
pub(crate) fn check_error_codes(session: &mut StataSession) -> Result<(), SessionError> {
    let e = session.e_returns();
    let Some(k) = e.get_matrix("b").map(|b| b.cols) else {
        return Ok(());
    };
    let shape = |name: &str| e.get_matrix(name).map(|m| (m.rows, m.cols));
    let is_imputed = e.get_macro("mi") == Some("mi");
    let rc = match (shape("error"), shape("df_mi")) {
        (Some((_, cols)), _) if cols != k => 503,
        (Some((rows, _)), _) if rows != 1 => 3201,
        (_, df) if is_imputed && df.is_none_or(|(_, cols)| cols != k) => 503,
        (_, Some((rows, _))) if is_imputed && rows != 1 => 3201,
        _ => return Ok(()),
    };
    session.r_returns_mut().clear();
    Err(SessionError::runtime(rc, "conformability error"))
}

/// The code of coefficient `i` in `e(error)`.
pub(crate) fn error_code(e: &ReturnStore, i: usize) -> Option<f64> {
    let errors = e.get_matrix("error")?;
    let is_conformable = errors.cols == e.get_matrix("b")?.cols;
    is_conformable.then(|| cell_value(&errors.values[i]))?
}

/// Stata's 9-row `r(table)` from `e(b)`, `e(V)`, and `e(df_r)` at `level`.
///
/// Black-box Stata 19.5, for any `e(cmd)`: the codes of `e(error)` 2, 3, 4 and 8 hide the estimate
/// and its standard error, 1 the standard error. After `mi estimate, post` each coefficient has its
/// own degrees of freedom, `e(df_mi)`; a missing one stands for the normal distribution.
pub(crate) fn generic_coef_table(session: &StataSession, level: f64) -> Option<StataMatrix> {
    let e = session.e_returns();
    let b = e.get_matrix("b")?;
    let k = b.cols;
    let v = e.get_matrix("V");
    let imputed = e.get_matrix("df_mi");
    let imputed = imputed.filter(|df| e.get_macro("mi") == Some("mi") && df.values.len() == k);
    let df = match e.get_scalar("df_r") {
        Some(StataScalar::Float(d)) if d.is_finite() && *d > 0.0 => Some(*d),
        _ => None,
    };
    use crate::estimation::result::{normal_critical_value, tail_at_level};
    use rustata_mata::stdlib::{Numeric, numeric_function};
    let critical = |df: Option<f64>| match df {
        Some(d) => Some(crate::estimation::postest::invttail(
            d,
            tail_at_level(level),
        )),
        None => Some(normal_critical_value(level)),
    };
    let common = (df, critical(df));
    let mut rows: [Vec<MatrixCell>; 9] = Default::default();
    for i in 0..k {
        let (df, crit) = imputed.map_or(common, |own| {
            let df = cell_value(&own.values[i]);
            (df, critical(df).filter(|_| df != Some(0.0)))
        });
        let error = error_code(e, i);
        let hidden = error.is_some_and(|code| [2.0, 3.0, 4.0, 8.0].contains(&code));
        let bi = cell_value(&b.values[i]).filter(|_| !hidden);
        let var = v.and_then(|v| {
            (v.rows == k && v.cols == k)
                .then(|| cell_value(&v.values[i * k + i]))
                .flatten()
        });
        let var = var.filter(|_| !hidden && error != Some(1.0));
        let se = var.filter(|x| *x > 0.0 && x.is_finite()).map(f64::sqrt);
        let stat = match (bi, se) {
            (Some(b), Some(s)) => Some(b / s),
            _ => None,
        };
        let p = stat.map(|t| match (df, numeric_function("ttail", 2)) {
            // `e(df_mi)` can be 1e8, where `two_sided_tail` has lost half of its digits. `ttail`
            // has no value above 2e17.
            (Some(df), Some(Numeric::Two(tail))) if imputed.is_some() && df <= 1e17 => {
                2.0 * tail(df, t.abs())
            }
            (df, _) => crate::estimation::result::two_sided_tail(t, df.filter(|df| *df <= 1e17)),
        });
        let p = p.map(|p| if p < f64::MIN_POSITIVE { 0.0 } else { p });
        let (ll, ul) = match (bi, se, crit) {
            (Some(b), Some(s), Some(c)) => (Some(b - c * s), Some(b + c * s)),
            _ => (None, None),
        };
        rows[0].push(finite_cell(bi));
        rows[1].push(finite_cell(se));
        rows[2].push(finite_cell(stat));
        rows[3].push(finite_cell(p));
        rows[4].push(finite_cell(ll));
        rows[5].push(finite_cell(ul));
        rows[6].push(finite_cell(df));
        rows[7].push(finite_cell(crit));
        rows[8].push(MatrixCell::Finite(0.0));
    }
    let stat_name = match df.is_some() || imputed.is_some() {
        true => "t",
        false => "z",
    };
    Some(StataMatrix {
        rows: 9,
        cols: k,
        row_stripes: [
            "b", "se", stat_name, "pvalue", "ll", "ul", "df", "crit", "eform",
        ]
        .iter()
        .map(|n| (String::new(), (*n).to_string()))
        .collect(),
        col_stripes: b.col_stripes.clone(),
        values: rows.into_iter().flatten().collect(),
        notes: Default::default(),
    })
}

/// `_coef_table [, level(#) eform(str) ...]` and `_bs_display` (replication results only):
/// display the coefficient table. `_coef_table` saves `r(table)`, `r(level)`, `r(k_eform)`;
/// `_bs_display` (black-box Stata 19.5) leaves only the header's
/// `r(is_svysum) = 0` (also with `noheader`, `nolegend` or `quietly`), and with `notable`
/// leaves `r()` untouched.
fn exec_coef_table(
    session: &mut StataSession,
    rest: &str,
    replication: bool,
) -> Result<(), SessionError> {
    let (main, opts) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(opt_err("varlist not allowed"));
    }
    let mut level = confidence_level(session);
    let mut eform = false;
    let mut notable = false;
    for opt in parse_options(opts)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "notable" if replication => notable = true,
            n if abbrev(n, "level", 1) && opt.arg.is_some() => {
                level = opt
                    .arg
                    .as_deref()
                    .and_then(|a| a.trim().parse::<f64>().ok())
                    .filter(|l| (10.0..=99.99).contains(l))
                    .ok_or_else(|| opt_err("level() invalid"))?;
            }
            "eform" | "or" | "hr" | "shr" | "irr" | "rrr" => eform = true,
            _ => {}
        }
    }
    let vce = session
        .e_returns()
        .get_macro("vce")
        .unwrap_or_default()
        .to_string();
    if replication && !matches!(vce.as_str(), "bootstrap" | "jackknife") {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    if !session.has_estimation_results() || session.e_returns().get_matrix("b").is_none() {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    check_error_codes(session)?;
    let mut table = match session.active_estimation() {
        Some(est) if !replication => est.coefficient_table(level),
        _ => generic_coef_table(session, level)
            .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?,
    };
    if eform {
        let k = table.cols;
        for j in 0..k {
            let b = cell_value(&table.values[j]);
            let eb = b.map(f64::exp);
            table.values[j] = finite_cell(eb);
            let se = cell_value(&table.values[k + j]);
            table.values[k + j] = finite_cell(match (se, eb) {
                (Some(s), Some(e)) => Some(s * e),
                _ => None,
            });
            for row in [4usize, 5] {
                let v = cell_value(&table.values[row * k + j]);
                table.values[row * k + j] = finite_cell(v.map(f64::exp));
            }
            table.values[8 * k + j] = MatrixCell::Finite(1.0);
        }
    }
    if notable {
        return Ok(());
    }
    write_coef_table(session, &table);
    let r = session.r_returns_mut();
    r.clear();
    if replication {
        r.set_scalar("is_svysum", StataScalar::from_f64(0.0));
        return Ok(());
    }
    r.set_scalar("level", StataScalar::from_f64(level));
    r.set_scalar("k_eform", StataScalar::from_f64(1.0));
    r.set_matrix("table", table);
    Ok(())
}

fn write_coef_table(session: &mut StataSession, table: &StataMatrix) {
    let k = table.cols;
    let stat = table
        .row_stripes
        .get(2)
        .map_or("z", |(_, n)| n.as_str())
        .to_string();
    session.write_output_line(&"-".repeat(78));
    session.write_output_line(&format!(
        "{:>12} | Coefficient  Std. err.  {:>8}    P>|{stat}|",
        "", stat
    ));
    session.write_output_line(&format!("{}+{}", "-".repeat(13), "-".repeat(64)));
    for j in 0..k {
        let cell = |row: usize| {
            cell_value(&table.values[row * k + j])
                .map_or_else(|| ".".to_string(), |v| format!("{v:.7}"))
        };
        let (eq, name) = &table.col_stripes[j];
        let label = if eq.is_empty() || eq == "_" {
            name.clone()
        } else {
            format!("{eq}:{name}")
        };
        session.write_output_line(&format!(
            "{label:>12} | {:>10} {:>10} {:>8} {:>8}",
            cell(0),
            cell(1),
            cell(2),
            cell(3)
        ));
    }
    session.write_output_line(&"-".repeat(78));
}

/// `_coef_table_header`: the estimation-results header (`r(is_svysum)` = 0). Under `quietly`
/// it leaves `r()` untouched (black-box Stata 19.5).
fn exec_coef_table_header(session: &mut StataSession, _rest: &str) -> Result<(), SessionError> {
    if !session.has_estimation_results() {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }
    if !session.output_enabled() {
        return Ok(());
    }
    let title = session
        .e_returns()
        .get_macro("title")
        .unwrap_or_default()
        .to_string();
    if !title.is_empty() {
        session.write_output_line(&title);
    }
    if let Some(StataScalar::Float(n)) = session.e_returns().get_scalar("N").cloned() {
        session.write_output_line(&format!("{:>60} = {n:>10}", "Number of obs"));
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("is_svysum", StataScalar::from_f64(0.0));
    Ok(())
}

/// The coefficient-table display options `_get_diopts` recognizes, in the order it writes
/// them: `(full name, minimum abbreviation, takes an argument)`.
const DISPLAY_OPTIONS: [(&str, usize, bool); 25] = [
    ("level", 3, true),
    ("vsquish", 7, false),
    ("noci", 4, false),
    ("nopvalues", 9, false),
    ("nocnsreport", 11, false),
    ("cnsreport", 9, false),
    ("noomitted", 6, false),
    ("omitted", 7, false),
    ("noemptycells", 12, false),
    ("emptycells", 10, false),
    ("baselevels", 4, false),
    ("allbaselevels", 7, false),
    ("nofvlabel", 7, false),
    ("fvlabel", 7, false),
    ("fvwrap", 6, true),
    ("fvwrapon", 8, true),
    ("cformat", 7, true),
    ("pformat", 7, true),
    ("sformat", 7, true),
    ("nolstretch", 10, false),
    ("lstretch", 8, false),
    ("coeflegend", 5, false),
    ("selegend", 8, false),
    ("citype", 6, true),
    ("markdown", 8, false),
];

/// `_get_diopts dmacname [omacname] [, options]` (single-spaced; Stata pads gaps between
/// recognized options with blanks): split `options` into the standard
/// coefficient-table display options (stored, normalized, in `dmacname`) and the rest (in
/// `omacname`, in their typed order). Black-box Stata 19.5: abbreviations normalize
/// (`lev(80)` -> `level(80)`, `noomit` -> `noomitted`, `base` -> `baselevels`), `cnsreport`
/// is accepted and dropped, an unrecognized option without `omacname` is r(198), as are a
/// repeated `level()`, a `level()` outside [10, 99.99] and `noci` with `nopvalues`; an invalid
/// `cformat()` / `pformat()` / `sformat()` is r(7).
fn exec_get_diopts(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts) = crate::commands::split_options(rest);
    let names: Vec<&str> = main.split_whitespace().collect();
    if names.is_empty() || names.len() > 2 {
        return Err(SessionError::syntax(
            "_get_diopts: one or two local macro names required",
        ));
    }
    let mut found: Vec<Option<String>> = vec![None; DISPLAY_OPTIONS.len()];
    let mut others: Vec<String> = Vec::new();
    for tok in super::ado_loader::split_option_tokens(opts) {
        if super::ado_loader::has_unquoted_comma(&tok.name)
            || (tok.arg.is_none() && super::ado_loader::has_unquoted_comma(&tok.raw))
        {
            return Err(opt_err(format!("option {} not allowed", tok.name)));
        }
        let lower = tok.name.to_ascii_lowercase();
        let hit = DISPLAY_OPTIONS.iter().position(|(full, min, takes_arg)| {
            lower.len() >= *min
                && full.starts_with(lower.as_str())
                && *takes_arg == tok.arg.is_some()
        });
        let Some(idx) = hit else {
            others.push(tok.raw.clone());
            continue;
        };
        let (full, _, _) = DISPLAY_OPTIONS[idx];
        if found[idx].is_some() {
            return Err(opt_err(format!("option {full}() specified more than once")));
        }
        let rendered = match tok.arg.as_deref().map(str::trim) {
            Some(arg) => {
                match full {
                    "level" => {
                        let ok = arg
                            .parse::<f64>()
                            .is_ok_and(|l| (10.0..=99.99).contains(&l));
                        if !ok {
                            return Err(opt_err("level() must be between 10 and 99.99 inclusive"));
                        }
                    }
                    "cformat" | "pformat" | "sformat" if !is_numeric_display_format(arg) => {
                        return Err(SessionError::runtime(7, format!("invalid format {arg}")));
                    }
                    _ => {}
                }
                format!("{full}({arg})")
            }
            None => full.to_string(),
        };
        found[idx] = Some(rendered);
    }
    let has = |name: &str| {
        DISPLAY_OPTIONS
            .iter()
            .position(|(full, _, _)| *full == name)
            .is_some_and(|i| found[i].is_some())
    };
    if has("noci") && has("nopvalues") {
        return Err(opt_err("options noci and nopvalues may not be combined"));
    }
    if names.len() == 1
        && let Some(first) = others.first()
    {
        return Err(opt_err(format!("option {first} not allowed")));
    }
    let diopts: Vec<String> = DISPLAY_OPTIONS
        .iter()
        .zip(found)
        .filter(|((full, _, _), _)| *full != "cnsreport")
        .filter_map(|(_, value)| value)
        .collect();
    session.set_local_macro(names[0].to_string(), diopts.join(" "));
    if let Some(other) = names.get(1) {
        session.set_local_macro((*other).to_string(), others.join(" "));
    }
    Ok(())
}

/// `%[-]w[.d]{f|g|e}[c]`: the numeric display formats `cformat()` and its siblings accept.
pub(crate) fn is_numeric_display_format(fmt: &str) -> bool {
    let Some(body) = fmt.strip_prefix('%') else {
        return false;
    };
    let body = body.strip_prefix('-').unwrap_or(body);
    let body = body.strip_suffix('c').unwrap_or(body);
    let Some(kind) = body.chars().last() else {
        return false;
    };
    if !matches!(kind, 'f' | 'g' | 'e') {
        return false;
    }
    let digits = &body[..body.len() - 1];
    let (w, d) = digits.split_once('.').unwrap_or((digits, "0"));
    !w.is_empty() && w.bytes().all(|b| b.is_ascii_digit()) && d.bytes().all(|b| b.is_ascii_digit())
}

// =============================================================================================
// _diparm
// =============================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiparmCi {
    Normal,
    Log,
    Logit,
    Atanh,
    Probit,
}

#[derive(Debug, Clone)]
enum DiparmTransform {
    Identity,
    Exp,
    Tanh,
    Invlogit,
    Function {
        f_expr: String,
        d_exprs: Vec<String>,
    },
}

/// Strip one pair of enclosing compound (`` `"..."' ``) or double (`"..."`) quotes if the entire
/// trimmed string is a single quoted literal (no unnested closing quote before the end).
fn strip_single_outer_quotes(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix("`\"").and_then(|t| t.strip_suffix("\"'")) {
        let bytes = inner.as_bytes();
        let mut depth = 1usize;
        let mut i = 0;
        let mut closed_early = false;
        while i + 1 < bytes.len() {
            if bytes[i] == b'`' && bytes[i + 1] == b'"' {
                depth += 1;
                i += 2;
            } else if bytes[i] == b'"' && bytes[i + 1] == b'\'' {
                depth -= 1;
                if depth == 0 {
                    closed_early = true;
                    break;
                }
                i += 2;
            } else {
                i += 1;
            }
        }
        if !closed_early && depth == 1 {
            return inner;
        }
    }
    if let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"'))
        && !inner.contains('"')
    {
        return inner;
    }
    s
}

/// Substitute `@` (when `vals.len() == 1`) or `@1`, `@2`, ... with parenthesized numeric literals
/// outside string quotes.
fn subst_diparm_placeholders(expr: &str, vals: &[f64]) -> Result<String, SessionError> {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() + 32);
    let mut i = 0usize;
    let mut in_quote = false;
    while i < bytes.len() {
        let ch = bytes[i];
        if ch == b'"' {
            in_quote = !in_quote;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_quote && ch == b'@' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 {
                let idx: usize = expr[i + 1..j]
                    .parse()
                    .map_err(|_| opt_err("invalid placeholder in _diparm expression"))?;
                if idx == 0 || idx > vals.len() {
                    return Err(opt_err(format!(
                        "placeholder @{idx} out of range for {} equation(s)",
                        vals.len()
                    )));
                }
                out.push_str(&format!("({:.17e})", vals[idx - 1]));
                i = j;
                continue;
            }
            if vals.len() == 1 {
                out.push_str(&format!("({:.17e})", vals[0]));
                i += 1;
                continue;
            }
            return Err(opt_err(
                "bare @ placeholder requires a single equation in _diparm",
            ));
        }
        let s = expr[i..].chars().next().expect("valid utf-8 char");
        out.push(s);
        i += s.len_utf8();
    }
    Ok(out)
}

fn eval_diparm_expr(
    session: &StataSession,
    expr_tpl: &str,
    vals: &[f64],
) -> Result<f64, SessionError> {
    let rendered = subst_diparm_placeholders(expr_tpl, vals)?;
    match super::expr::eval_inline_expr(session, &rendered)? {
        StataScalar::Float(v) => Ok(v),
        StataScalar::Missing(_) => Ok(f64::NAN),
        StataScalar::String(_) => Err(SessionError::runtime(198, "invalid expression in _diparm")),
    }
}

/// `_diparm eqname [eqname2 ...] [, exp tanh invlogit f(exp) d(exp) ci(...) prob noprob
/// dof(#) level(#) label(str) notab ...]` and `_diparm __sep__` / `_diparm __bot__`.
#[allow(clippy::too_many_lines)]
fn exec_diparm(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

    let (main, opts_raw) = split_options(rest);
    let eq_raws: Vec<&str> = main.split_whitespace().collect();
    if eq_raws.is_empty() {
        return Err(opt_err("_diparm requires at least one equation name"));
    }
    if eq_raws.len() == 1 && matches!(eq_raws[0], "__sep__" | "__bot__" | "__lab__") {
        // Black-box StataNow/SE 19.5: `__sep__`, `__bot__`, and `__lab__` require active
        // estimation results (`r(301)` if missing) and clear `r()`.
        if session.e_returns().get_matrix("b").is_none() {
            return Err(SessionError::runtime(301, "last estimates not found"));
        }
        let mut lab_text = String::new();
        for opt in parse_options(opts_raw)? {
            let l = opt.name.to_ascii_lowercase();
            if eq_raws[0] == "__lab__" && abbrev(&l, "label", 3) {
                lab_text = opt
                    .arg
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .trim_matches('"')
                    .to_string();
            } else if abbrev(&l, "comment", 4)
                || matches!(
                    l.as_str(),
                    "cformat"
                        | "pformat"
                        | "sformat"
                        | "noci"
                        | "nopvalues"
                        | "vsquish"
                        | "nolstretch"
                        | "nolabel"
                        | "notab"
                )
            {
                // Accepted display flags.
            } else {
                return Err(opt_err(format!("option {} not allowed", opt.raw_name)));
            }
        }
        session.r_returns_mut().clear();
        if session.output_enabled() {
            let line = match eq_raws[0] {
                "__sep__" => format!("{}+{}", "-".repeat(13), "-".repeat(64)),
                "__bot__" => "-".repeat(78),
                "__lab__" => format!("{lab_text:>12} |"),
                _ => unreachable!(),
            };
            session.write_output_line(&line);
        }
        return Ok(());
    }

    let mut transform_kind: Option<&'static str> = None;
    let mut f_opt: Option<String> = None;
    let mut d_opt: Option<String> = None;
    let mut ci_opt: Option<DiparmCi> = None;
    let mut prob = false;
    let mut noprob = false;
    let mut dof_opt: Option<f64> = None;
    let mut level = confidence_level(session);
    let mut label_opt: Option<String> = None;
    let mut notab = false;

    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "exp" {
            if opt.arg.is_some() || transform_kind.replace("exp").is_some() {
                return Err(opt_err("invalid or duplicate transform option in _diparm"));
            }
        } else if l == "tanh" {
            if opt.arg.is_some() || transform_kind.replace("tanh").is_some() {
                return Err(opt_err("invalid or duplicate transform option in _diparm"));
            }
        } else if l == "invlogit" || l == "ilogit" {
            if opt.arg.is_some() || transform_kind.replace("invlogit").is_some() {
                return Err(opt_err("invalid or duplicate transform option in _diparm"));
            }
        } else if abbrev(&l, "function", 1) {
            let arg = opt
                .arg
                .as_deref()
                .map(strip_single_outer_quotes)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| opt_err("function() requires an expression"))?;
            if f_opt.replace(arg.to_string()).is_some() {
                return Err(opt_err("option function() specified more than once"));
            }
        } else if abbrev(&l, "derivative", 1) {
            let arg = opt
                .arg
                .as_deref()
                .map(strip_single_outer_quotes)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| opt_err("derivative() requires an expression"))?;
            if d_opt.replace(arg.to_string()).is_some() {
                return Err(opt_err("option derivative() specified more than once"));
            }
        } else if l == "ci" {
            let raw = opt.arg.as_deref().unwrap_or("").trim().to_ascii_lowercase();
            let parsed = match raw.as_str() {
                "normal" => DiparmCi::Normal,
                "log" => DiparmCi::Log,
                "logit" => DiparmCi::Logit,
                "atanh" => DiparmCi::Atanh,
                "probit" => DiparmCi::Probit,
                _ => return Err(opt_err(format!("invalid ci({raw})"))),
            };
            ci_opt = Some(parsed);
        } else if abbrev(&l, "prob", 2) {
            if opt.arg.is_some() {
                return Err(opt_err("prob takes no argument"));
            }
            prob = true;
        } else if l == "noprob" {
            if opt.arg.is_some() {
                return Err(opt_err("noprob takes no argument"));
            }
            noprob = true;
        } else if l == "dof" {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| opt_err(format!("invalid dof({raw})")))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(opt_err("dof() must be positive"));
            }
            dof_opt = Some(v);
        } else if abbrev(&l, "level", 1) && opt.arg.is_some() {
            let raw = opt.arg.as_deref().unwrap_or("").trim();
            let v: f64 = raw
                .parse()
                .map_err(|_| opt_err(format!("invalid level({raw})")))?;
            if !(10.0..=99.99).contains(&v) {
                return Err(opt_err("level() must be between 10 and 99.99 inclusive"));
            }
            level = v;
        } else if abbrev(&l, "label", 3) {
            let arg = opt.arg.as_deref().unwrap_or("").trim();
            label_opt = Some(arg.trim_matches('"').to_string());
        } else if l == "notab" {
            if opt.arg.is_some() {
                return Err(opt_err("notab takes no argument"));
            }
            notab = true;
        } else if abbrev(&l, "comment", 4)
            || matches!(
                l.as_str(),
                "cformat"
                    | "pformat"
                    | "sformat"
                    | "noci"
                    | "nopvalues"
                    | "vsquish"
                    | "nolstretch"
                    | "nolabel"
                    | "eform"
            )
        {
            // Display formatting options accepted.
        } else {
            return Err(opt_err(format!("option {} not allowed", opt.raw_name)));
        }
    }

    if label_opt.is_some() && notab {
        return Err(opt_err("options label() and notab may not be combined"));
    }
    if prob && noprob {
        return Err(opt_err("options prob and noprob may not be combined"));
    }
    if f_opt.is_some() != d_opt.is_some() {
        return Err(opt_err(
            "options function() and derivative() must be specified together",
        ));
    }
    if f_opt.is_some() && transform_kind.is_some() {
        return Err(opt_err(
            "function() may not be combined with exp, tanh, or invlogit",
        ));
    }

    let m = eq_raws.len();
    let transform = if let (Some(f_expr), Some(d_raw)) = (f_opt, d_opt) {
        let d_exprs = if m == 1 {
            vec![d_raw]
        } else {
            let parts: Vec<String> = d_raw
                .split_whitespace()
                .map(|tok| strip_single_outer_quotes(tok).trim().to_string())
                .collect();
            if parts.len() != m || parts.iter().any(|p| p.is_empty()) {
                return Err(opt_err(format!(
                    "derivative() requires {m} expression(s), found {}",
                    parts.len()
                )));
            }
            parts
        };
        DiparmTransform::Function { f_expr, d_exprs }
    } else if let Some(kind) = transform_kind {
        if m != 1 {
            return Err(opt_err(format!(
                "option {kind} allowed only with a single equation"
            )));
        }
        match kind {
            "exp" => DiparmTransform::Exp,
            "tanh" => DiparmTransform::Tanh,
            "invlogit" => DiparmTransform::Invlogit,
            _ => unreachable!(),
        }
    } else {
        if m != 1 {
            return Err(opt_err(
                "function() and derivative() required with multiple equations",
            ));
        }
        DiparmTransform::Identity
    };

    let b_mat = session
        .e_returns()
        .get_matrix("b")
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let v_mat = session
        .e_returns()
        .get_matrix("V")
        .cloned()
        .ok_or_else(|| SessionError::runtime(301, "last estimates not found"))?;
    let k = b_mat.cols;
    if b_mat.rows != 1 || v_mat.rows != k || v_mat.cols != k {
        return Err(SessionError::runtime(301, "last estimates not found"));
    }

    // Resolve each equation name against `eq:_cons` or `/:eq` (free parameter).
    let mut indices = Vec::with_capacity(m);
    let mut b_vals = Vec::with_capacity(m);
    for &raw in &eq_raws {
        let target = raw.strip_prefix('/').unwrap_or(raw);
        let found = b_mat
            .col_stripes
            .iter()
            .position(|(eq, name)| eq == target && name == "_cons")
            .or_else(|| {
                b_mat
                    .col_stripes
                    .iter()
                    .position(|(eq, name)| eq == "/" && name == target)
            });
        let Some(idx) = found else {
            return Err(SessionError::runtime(
                322,
                format!("equation {raw} not found"),
            ));
        };
        let val = match b_mat.values.get(idx) {
            Some(MatrixCell::Finite(v)) => *v,
            _ => f64::NAN,
        };
        indices.push(idx);
        b_vals.push(val);
    }

    let mut v_sub = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            v_sub[i * m + j] = match v_mat.values.get(indices[i] * k + indices[j]) {
                Some(MatrixCell::Finite(v)) => *v,
                _ => f64::NAN,
            };
        }
    }

    let eval_f = |vals: &[f64]| -> Result<f64, SessionError> {
        if vals.iter().any(|v| !v.is_finite()) {
            return Ok(f64::NAN);
        }
        match &transform {
            DiparmTransform::Identity => Ok(vals[0]),
            DiparmTransform::Exp => Ok(vals[0].exp()),
            DiparmTransform::Tanh => Ok(vals[0].tanh()),
            DiparmTransform::Invlogit => Ok(1.0 / (1.0 + (-vals[0]).exp())),
            DiparmTransform::Function { f_expr, .. } => eval_diparm_expr(session, f_expr, vals),
        }
    };
    let est = eval_f(&b_vals)?;
    let grad: Vec<f64> = if b_vals.iter().any(|v| !v.is_finite()) {
        vec![f64::NAN; m]
    } else {
        match &transform {
            DiparmTransform::Identity => vec![1.0],
            DiparmTransform::Exp => vec![est],
            DiparmTransform::Tanh => vec![1.0 - est * est],
            DiparmTransform::Invlogit => vec![est * (1.0 - est)],
            DiparmTransform::Function { d_exprs, .. } => d_exprs
                .iter()
                .map(|d| eval_diparm_expr(session, d, &b_vals))
                .collect::<Result<Vec<_>, _>>()?,
        }
    };

    let mut var_est = 0.0_f64;
    for i in 0..m {
        for j in 0..m {
            var_est += grad[i] * v_sub[i * m + j] * grad[j];
        }
    }
    // Black-box StataNow/SE 19.5: for single-equation `_diparm`, an unconstrained parameter
    // (`V[0,0] > 0`) whose derivative vanishes (`f'(b) == 0`, e.g. `f(@^2) d(2*@)` at `b = 0`)
    // posts `r(se) = 0` and computes endpoint CIs `[f(b - crit*se_b), f(b + crit*se_b)]`;
    // for multi-equation (`m >= 2`) or constrained (`V[0,0] == 0`), `var_est == 0` posts `r(se) = .`.
    let has_pos_v = m == 1 && v_sub[0].is_finite() && v_sub[0] > 0.0;
    let se_opt = if var_est.is_finite() && var_est > 0.0 {
        Some(var_est.sqrt())
    } else if has_pos_v && var_est.is_finite() && var_est >= 0.0 {
        Some(0.0)
    } else {
        None
    };

    let df_opt = dof_opt.or_else(|| match session.e_returns().get_scalar("df_r") {
        Some(StataScalar::Float(d)) if d.is_finite() && *d > 0.0 => Some(*d),
        _ => None,
    });
    let alpha = 1.0 - level / 100.0;
    let norm = Normal::new(0.0, 1.0).expect("standard normal");
    let crit = match df_opt {
        Some(df) => crate::estimation::postest::invttail(df, 0.5 * alpha),
        None => norm.inverse_cdf(1.0 - 0.5 * alpha),
    };

    let (lb_opt, ub_opt) = if let Some(se) = se_opt
        && est.is_finite()
    {
        if m == 1
            && !matches!(transform, DiparmTransform::Identity)
            && v_sub[0].is_finite()
            && v_sub[0] > 0.0
        {
            let se_b = v_sub[0].sqrt();
            let lo_v = eval_f(&[b_vals[0] - crit * se_b])?;
            let hi_v = eval_f(&[b_vals[0] + crit * se_b])?;
            if lo_v.is_finite() && hi_v.is_finite() {
                (Some(lo_v.min(hi_v)), Some(lo_v.max(hi_v)))
            } else {
                (None, None)
            }
        } else if se > 0.0 {
            match ci_opt.unwrap_or(DiparmCi::Normal) {
                DiparmCi::Normal => (Some(est - crit * se), Some(est + crit * se)),
                DiparmCi::Log => {
                    if est > 0.0 {
                        let l = est.ln();
                        let d = crit * se / est;
                        (Some((l - d).exp()), Some((l + d).exp()))
                    } else {
                        (None, None)
                    }
                }
                DiparmCi::Logit => {
                    if 0.0 < est && est < 1.0 {
                        let l = (est / (1.0 - est)).ln();
                        let d = crit * se / (est * (1.0 - est));
                        let inv = |x: f64| 1.0 / (1.0 + (-x).exp());
                        (Some(inv(l - d)), Some(inv(l + d)))
                    } else {
                        (None, None)
                    }
                }
                DiparmCi::Atanh => {
                    if -1.0 < est && est < 1.0 {
                        let l = est.atanh();
                        let d = crit * se / (1.0 - est * est);
                        (Some((l - d).tanh()), Some((l + d).tanh()))
                    } else {
                        (None, None)
                    }
                }
                DiparmCi::Probit => {
                    if 0.0 < est && est < 1.0 {
                        let l = norm.inverse_cdf(est);
                        let phi = (-0.5 * l * l).exp() / (2.0 * std::f64::consts::PI).sqrt();
                        if phi > 0.0 {
                            let d = crit * se / phi;
                            (Some(norm.cdf(l - d)), Some(norm.cdf(l + d)))
                        } else {
                            (None, None)
                        }
                    } else {
                        (None, None)
                    }
                }
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // Black-box StataNow/SE 19.5: bare untransformed `_diparm eq` computes z and p by default
    // unless `noprob` is given; transformed `_diparm` computes z and p only when `prob` is given.
    let want_prob = if matches!(transform, DiparmTransform::Identity) {
        !noprob
    } else {
        prob
    };
    let (z_opt, p_opt) = if want_prob
        && let Some(se) = se_opt
        && se > 0.0
        && est.is_finite()
    {
        let z = est / se;
        let p = match df_opt {
            Some(df) => StudentsT::new(0.0, 1.0, df)
                .map(|d| 2.0 * (1.0 - d.cdf(z.abs())))
                .unwrap_or_else(|_| 2.0 * (1.0 - norm.cdf(z.abs()))),
            None => 2.0 * (1.0 - norm.cdf(z.abs())),
        };
        (Some(z), Some(p))
    } else {
        (None, None)
    };

    let to_sc = |v: Option<f64>| match v {
        Some(x) if x.is_finite() => StataScalar::Float(x),
        _ => StataScalar::Missing(StataMissing::Dot),
    };
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("est", to_sc(est.is_finite().then_some(est)));
    r.set_scalar("se", to_sc(se_opt));
    r.set_scalar("lb", to_sc(lb_opt));
    r.set_scalar("ub", to_sc(ub_opt));
    r.set_scalar("z", to_sc(z_opt));
    r.set_scalar("p", to_sc(p_opt));
    r.set_scalar("crit", to_sc(crit.is_finite().then_some(crit)));
    r.set_scalar("df", to_sc(df_opt));
    r.set_scalar("cns", StataScalar::Float(0.0));
    r.set_scalar("i", StataScalar::Float(0.0));

    if !notab && session.output_enabled() {
        let lbl = label_opt.unwrap_or_else(|| eq_raws[0].to_string());
        let fmt_v = |v: Option<f64>| match v {
            Some(x) if x.is_finite() => format!("{x:10.7}"),
            _ => format!("{:>10}", "."),
        };
        session.write_output_line(&format!(
            "{lbl:>12} | {} {} {} {}",
            fmt_v(est.is_finite().then_some(est)),
            fmt_v(se_opt),
            fmt_v(lb_opt),
            fmt_v(ub_opt),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> StataSession {
        StataSession::new(std::env::temp_dir())
    }

    #[test]
    fn tzif_offset_reads_fixed_offset_zone() {
        // Minimal v1 TZif: no transitions, one type with +19800 s (IST).
        let mut data = b"TZif".to_vec();
        data.push(0);
        data.extend([0u8; 15]);
        for count in [0u32, 0, 0, 0, 1, 4] {
            data.extend(count.to_be_bytes());
        }
        data.extend(19_800i32.to_be_bytes());
        data.extend([0u8, 0]);
        data.extend(b"IST\0");
        assert_eq!(tzif_offset(&data, 1_700_000_000), Some(19_800));
    }

    #[test]
    fn sysdir_set_and_list_round_trip() {
        let mut s = session();
        exec_sysdir(&mut s, "set PLUS \"/tmp/rustata-plus\"").unwrap();
        assert_eq!(ext_sysdir(&s, "PLUS").unwrap(), "/tmp/rustata-plus/");
        assert_eq!(c_value(&s, "sysdir_plus"), Some(text("/tmp/rustata-plus/")));
        exec_sysdir(&mut s, "set SITE /opt/site").unwrap();
        assert_eq!(ext_sysdir(&s, "SITE").unwrap(), "/opt/site/");
        assert_eq!(ext_sysdir(&s, "nosuch").unwrap_err().rc(), 198);
        exec_sysdir(&mut s, "list").unwrap();
        assert_eq!(exec_sysdir(&mut s, "set NOSUCH /x").unwrap_err().rc(), 198);
    }

    #[test]
    fn findfile_searches_letter_directories() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("m")).unwrap();
        std::fs::write(root.join("m").join("myhelper.ado"), "*! test\n").unwrap();
        std::fs::write(root.join("top.txt"), "x\n").unwrap();
        let mut s = StataSession::new(&root);
        s.eval("findfile top.txt").unwrap();
        assert_eq!(s.r_returns().get_macro("fn"), Some("./top.txt"));
        s.eval("findfile myhelper.ado").unwrap();
        assert_eq!(s.r_returns().get_macro("fn"), Some("./m/myhelper.ado"));
        let err = s.eval("findfile myhelper.ado, nodescend").unwrap_err();
        assert_eq!(err.rc(), 601);
        let err = s.eval("findfile nosuch.ado").unwrap_err();
        assert_eq!(err.rc(), 601);
        let sub = root.join("m").display().to_string();
        s.eval(&format!("findfile myhelper.ado, path(\"{sub}\")"))
            .unwrap();
        assert!(
            s.r_returns()
                .get_macro("fn")
                .unwrap()
                .ends_with("m/myhelper.ado")
        );
        s.eval("findfile top.txt, all").unwrap();
        assert_eq!(s.r_returns().get_macro("fn"), Some("\"./top.txt\""));
    }

    #[test]
    fn creturn_and_c_preamble_values() {
        let mut s = session();
        s.eval("creturn list").unwrap();
        assert_eq!(c_value(&s, "stata_version"), Some(num(19.5)));
        assert_eq!(c_value(&s, "level"), Some(num(95.0)));
        exec_set_level(&mut s, "90").unwrap();
        assert_eq!(c_value(&s, "level"), Some(num(90.0)));
        assert_eq!(exec_set_level(&mut s, "5").unwrap_err().rc(), 198);
        let Some(StataValue::Str(date)) = c_value(&s, "current_date") else {
            panic!("current_date")
        };
        assert_eq!(date.len(), 11);
        let Some(StataValue::Str(time)) = c_value(&s, "current_time") else {
            panic!("current_time")
        };
        assert_eq!(time.len(), 8);
        assert_eq!(s.eval("creturn nosuch").unwrap_err().rc(), 198);
    }

    #[test]
    fn unsupported_non_table_class_statements_fail_closed_with_r199() {
        let mut s = session();
        for stmt in [
            ".u = .serset.new",
            ".u = ._nonexistent_class.new",
            ".u.draw",
            ".untracked_obj",
        ] {
            let err = s.eval(stmt).expect_err(stmt);
            assert_eq!(err.rc(), 199, "{stmt}: {err:?}");
        }
        // `.ref` assignment and unimplemented `_b_table`/`_b_diparm` methods fail closed with r(199).
        s.eval(".a = {}").unwrap();
        assert_eq!(s.eval(".b = .a.ref").unwrap_err().rc(), 199);
        s.eval("set obs 10").unwrap();
        s.eval("gen double y = _n").unwrap();
        s.eval("gen double x = _n * 2 + mod(_n, 3)").unwrap();
        s.eval("regress y x").unwrap();
        s.eval(".bt = ._b_table.new").unwrap();
        assert_eq!(s.eval(".bt.unimplemented_method").unwrap_err().rc(), 199);
        s.eval(".bd = ._b_diparm.new").unwrap();
        assert_eq!(s.eval(".bd.unimplemented_method").unwrap_err().rc(), 199);
    }
}
