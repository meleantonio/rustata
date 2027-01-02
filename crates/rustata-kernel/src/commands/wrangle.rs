//! Dataset-combining and reshaping commands (`merge`, `append`, `collapse`, `reshape`) and
//! `by`/`bysort` group preparation.
//!
//! Every behavior here is pinned by black-box differential execution against Stata/SE 19.5
//! (`crates/rustata-stata-test/tests/data_parity/wrangle.rs`):
//!
//! - `merge` pairs rows in two phases. Phase 1 walks the master in key order and pairs the
//!   `j`-th master row of a key with the `min(j, nu - 1)`-th using row of that key (or leaves it
//!   master-only). Phase 2 appends, in using key order, every using row not consumed in phase 1,
//!   paired with the key's last master row (or using-only when the key has no master rows). The
//!   master is sorted by the keys before any other check (so it stays sorted when the merge
//!   fails), and only a 1:1 merge with no surviving phase-2 row declares the key sort order.
//! - `append`, `merge` promote storage types along Stata's ladder and keep master metadata.
//! - `collapse` and `reshape` rebuild the dataset; stored `_est_<name>` masks survive `reshape`
//!   through their physical `_est_<name>` variables.
//! - Estimation samples are tri-state: rows added by `merge`/`append` are outside the active
//!   `e(sample)` and missing (`.`) in every stored `_est_<name>` mask.
//!
//! - `isid`, `expand`, `contract`, `fillin`, `joinby`, `collapse (percent)` and `reshape
//!   j(varname values)` follow the black-box contracts
//!   (`crates/rustata-stata-test/tests/data_parity/data_glue_fn_parity.rs`): `expand` rounds its count and
//!   appends copies at the end; `joinby` keeps master variables first, then `_merge` (format
//!   `%41.0g`, label `__MERGE`), then using-only variables; `contract` compresses its integer
//!   counts while keeping the `%12.0g`/`%10.0g` display formats; `reshape` value lists are taken
//!   literally (a non-integer value makes `j` a string) and recorded in `_dta[ReS_jv]`.
//!
//! The remaining routed commands (`cross`, `xpose`, `sample`, ...) return an explicit
//! `_rc = 199` diagnostic naming this module until implemented.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::byte_text::display_text;
use crate::commands::community_helpers::format_cell;
use crate::commands::data_glue::{collapse_percentile, detail_percentile};
use crate::commands::inspect::{fit_cell, screen_width};
use crate::commands::vars_egen::lookup_value_label;
use crate::commands::{
    RowSelection, abbreviated_variable_index, eval_row_mask, eval_row_selection, extract_if_in,
    is_valid_stata_varname, join_range_spacing, parse_options, resolve_varlist, split_file_tokens,
    split_options, split_quoted_tokens, unquote_stata_string,
};
use crate::dataset::dta_io::{DtaSelector, DtaSubset};
use crate::dataset::{
    CHAR_TARGET_DTA, CHAR_TS_PANEL, CHAR_TS_VAR, Characteristics, ColumnData, MAX_STATA_BYTE,
    MAX_STATA_INT, MAX_STATA_LONG, PackedByte, PackedCol, PackedDouble, PackedInt, PackedLong,
    RowGroups, StataDataset, StataNum, StataStorageType, StataValue, StataVariable, StoredSamples,
    ValueLabels, cast_column, choose_rows, concat_cast_owned_column, gather_column,
    gather_merged_column, gather_merged_column_update, of_target, preflight_concat_cast_capacity,
    promote_storage_types, sort_key_row_pairs_with_threads, widen_string_format,
};
use crate::estimation::sample::{WeightKind, WeightSpec, extract_weight_clause};
use crate::runtime::ByPrefix;
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, ByGroupContext, RowNumbers, checked_draw, eval_expr, parse_expr,
};
use crate::session::inner_sorts::sort_keys;
use crate::session::{SessionError, StataMissing, StataScalar, StataSession, format_stata_number};

/// Module path embedded in this module's `_rc = 199` diagnostics.
pub const STUB_MODULE: &str = "commands::wrangle";

/// Command words (already lowercased, full or abbreviated) routed to [`exec_wrangle_command`].
#[must_use]
pub fn is_wrangle_command(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "mer"
            | "merg"
            | "merge"
            | "append"
            | "reshape"
            | "collapse"
            | "contract"
            | "expand"
            | "fillin"
            | "joinby"
            | "cross"
            | "preserve"
            | "restore"
            | "order"
            | "gsort"
            | "isid"
            | "xpose"
            | "sample"
    )
}

/// Execute a dataset-combining or reshaping command.
pub fn exec_wrangle_command(
    session: &mut StataSession,
    command: &str,
    rest: &str,
) -> Result<(), SessionError> {
    let had_rows = session.dataset().n_obs() > 0;
    let former_row = session.dataset().former_row();
    exec_wrangle_word(session, command, rest)?;
    if session.dataset().n_obs() == 0 {
        let keeps_place = matches!(command, "append" | "expand" | "isid" | "sample");
        if keeps_place && !had_rows {
            session.dataset_mut().set_former_row(former_row);
        } else {
            session.dataset_mut().forget_former_row();
        }
    }
    Ok(())
}

fn exec_wrangle_word(
    session: &mut StataSession,
    command: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match command {
        "mer" | "merg" | "merge" => exec_merge(session, rest),
        "append" => exec_append(session, rest),
        "collapse" => exec_collapse(session, rest),
        "reshape" => exec_reshape(session, rest),
        "isid" => exec_isid(session, rest),
        "expand" => exec_expand(session, rest),
        "contract" => exec_contract(session, rest),
        "fillin" => exec_fillin(session, rest),
        "joinby" => exec_joinby(session, rest),
        "cross" => exec_cross(session, rest),
        "xpose" => exec_xpose(session, rest),
        "sample" => exec_sample(session, rest),
        _ => Err(SessionError::not_implemented(format!(
            "{command} ({STUB_MODULE}::exec_wrangle_command)"
        ))),
    }
}

/// Validate (or, for `bysort`/`by ..., sort`, establish) the sort order required by a `by`
/// prefix and return the group context the prefixed command executes under.
///
/// `by g (x):` requires the declared sort order to start with `g x`; `bysort`/`, sort` sorts only
/// when it does not (an already-sorted dataset keeps its longer declared order). Otherwise an
/// unsorted dataset is `_rc = 5` (`not sorted`).
pub fn prepare_by_groups(
    session: &mut StataSession,
    prefix: &ByPrefix,
) -> Result<ByGroupContext, SessionError> {
    let by_vars = resolve_varlist(session.dataset(), &prefix.by_vars.join(" "), false)?;
    let sort_vars = if prefix.sort_vars.is_empty() {
        Vec::new()
    } else {
        resolve_varlist(session.dataset(), &prefix.sort_vars.join(" "), false)?
    };
    let mut order = by_vars.clone();
    for name in sort_vars {
        if !order.contains(&name) {
            order.push(name);
        }
    }
    let declared = session.dataset().sort_keys();
    let sorted = declared.len() >= order.len() && declared[..order.len()] == order[..];
    if !sorted {
        if !prefix.sort {
            return Err(SessionError::runtime(5, "not sorted"));
        }
        crate::commands::data::exec_sort(session, &order.join(" "))?;
    }
    ByGroupContext::from_contiguous_keys(session, &by_vars)
}

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------

/// One comparable cell: numeric in exact Stata order (`finite < . < .a < ... < .z`), strings
/// bytewise.
#[derive(Debug, Clone)]
enum Cell {
    Num(StataNum),
    Str(Vec<u8>),
}

impl Cell {
    fn of(col: &ColumnData, row: usize) -> Self {
        match col {
            ColumnData::Str(col) => Self::Str(col.bytes_at(row).to_vec()),
            ColumnData::StrL(values) => Self::Str(values[row].as_bytes().to_vec()),
            _ => Self::Num(col.get_num(row).expect("numeric row in range")),
        }
    }

    fn is_missing(&self) -> bool {
        match self {
            Self::Num(n) => n.is_missing(),
            Self::Str(b) => b.is_empty(),
        }
    }

    fn text(&self) -> String {
        match self {
            Self::Num(StataNum::Finite(v)) => format_stata_number(*v),
            Self::Num(StataNum::Missing(tag)) => tag.as_str().to_string(),
            Self::Str(b) => crate::byte_text::bytes_to_text(b).into_owned(),
        }
    }
}

impl Ord for Cell {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Num(a), Self::Num(b)) => a.cmp_stata(*b),
            (Self::Str(a), Self::Str(b)) => a.cmp(b),
            (Self::Num(_), Self::Str(_)) => Ordering::Less,
            (Self::Str(_), Self::Num(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for Cell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Cell {}

/// Resolve variable names to column indices (all must exist in `ds`).
fn resolve_col_indices(ds: &StataDataset, vars: &[String]) -> Vec<usize> {
    vars.iter()
        .map(|name| ds.variable_index(name).expect("resolved variable"))
        .collect()
}

pub(crate) fn cell_is_missing_at(col: &ColumnData, row: usize) -> bool {
    match col {
        ColumnData::Str(col) => col.is_row_empty(row),
        ColumnData::StrL(values) => values[row].is_empty(),
        _ => col.get_num(row).expect("numeric row in range").is_missing(),
    }
}

/// Copy `src`'s name and metadata onto new column data.
fn var_like(src: &StataVariable, data: ColumnData) -> StataVariable {
    var_like_arc(src, Arc::new(data))
}

/// Copy `src`'s name and metadata onto an existing CoW [`Arc<ColumnData>`] in `O(1)`.
fn var_like_arc(src: &StataVariable, data: Arc<ColumnData>) -> StataVariable {
    let mut out = StataVariable::with_metadata_arc(
        src.name.clone(),
        src.label.clone(),
        src.display_format.clone(),
        src.value_label_name.clone(),
        data,
    );
    out.copy_label_from(src);
    out
}

/// `option` matches `full` abbreviated to at least `min` characters.
fn opt_is(option: &str, full: &str, min: usize) -> bool {
    option.len() >= min && full.starts_with(option)
}

/// Reads the variables of `list` and those named in `also` from a `using` file.
struct ReadVars<'a> {
    list: &'a str,
    also: Vec<&'a str>,
}

impl DtaSelector for ReadVars<'_> {
    fn choose(&mut self, file: &StataDataset, n_obs: usize) -> DtaSubset {
        // The command reports a list that does not fit the file, after its other checks.
        let listed = resolve_varlist(file, self.list, false).ok();
        let also = self.also.iter().map(ToString::to_string);
        DtaSubset {
            vars: listed.map(|names| names.into_iter().chain(also).collect()),
            rows: 0..n_obs,
            test_vars: None,
        }
    }
}

/// Load a `using` dataset, appending `.dta` to an extensionless name that does not exist.
pub(crate) fn load_using_file(
    session: &StataSession,
    raw: &str,
) -> Result<StataDataset, SessionError> {
    load_using_part(session, raw, None)
}

/// [`load_using_file`] for a command that uses only what `select` chooses. A file of a very old
/// format comes whole.
pub(crate) fn load_using_part(
    session: &StataSession,
    raw: &str,
    select: Option<&mut dyn DtaSelector>,
) -> Result<StataDataset, SessionError> {
    let path = unquote_stata_string(raw)?;
    if path.is_empty() {
        return Err(SessionError::syntax("using requires a filename"));
    }
    let mut resolved = session.lexical_path(&path);
    if !session.fs_exists(&resolved) && resolved.extension().is_none() {
        resolved = resolved.with_extension("dta");
    }
    // Workspace confinement applies to the final path, after extension inference.
    let resolved = session.authorize_path(&resolved, crate::session::PathAccess::Read)?;
    session.fs_read_dta_subset(&resolved, select)
}

fn type_word(ty: StataStorageType) -> String {
    ty.to_string()
}

fn byte_column(values: impl IntoIterator<Item = i8>) -> ColumnData {
    ColumnData::Byte(values.into_iter().map(PackedByte::finite).collect())
}

/// `append, generate()` source ordinals (`0` = master, `k` = k-th using file) in the smallest
/// Stata integer type whose *finite* range holds `max_id`: `byte` up to 100, `int` up to
/// 32,740, `long` up to 2,147,483,620, `double` beyond. Larger codes of each type are its
/// missing values (`101..=127` are `.`..`.z` in a `byte`), so ordinals are never clamped into them.
fn source_ordinal_column(ordinals: &[usize], max_id: usize) -> ColumnData {
    let fits = |max: i64| i64::try_from(max_id).is_ok_and(|m| m <= max);
    let narrow = |o: usize| i64::try_from(o).expect("ordinal fits the chosen storage type");
    if fits(i64::from(MAX_STATA_BYTE)) {
        ColumnData::Byte(
            ordinals
                .iter()
                .map(|&o| PackedByte::finite(narrow(o) as i8))
                .collect(),
        )
    } else if fits(i64::from(MAX_STATA_INT)) {
        ColumnData::Int(
            ordinals
                .iter()
                .map(|&o| PackedInt::finite(narrow(o) as i16))
                .collect(),
        )
    } else if fits(i64::from(MAX_STATA_LONG)) {
        ColumnData::Long(
            ordinals
                .iter()
                .map(|&o| PackedLong::finite(narrow(o) as i32))
                .collect(),
        )
    } else {
        ColumnData::Double(
            ordinals
                .iter()
                .map(|&o| PackedDouble::finite(o as f64))
                .collect(),
        )
    }
}

/// Everything needed to materialize a rebuilt dataset.
struct Assembly {
    n_obs: usize,
    vars: Vec<StataVariable>,
    label: Option<Vec<u8>>,
    value_labels: ValueLabels,
    /// Characteristics; entries targeting a variable absent from `vars` are dropped.
    chars: Characteristics,
    sort_keys: Vec<String>,
    active_sample: Option<Vec<bool>>,
    stored_samples: StoredSamples,
}

impl Assembly {
    fn build(self) -> Result<StataDataset, SessionError> {
        let mut ds = StataDataset::with_obs(self.n_obs);
        for var in self.vars {
            ds.add_variable_unchecked_valid(var)?;
        }
        ds.set_value_labels(self.value_labels);
        ds.set_characteristics(self.chars);
        ds.set_dataset_label_bytes(self.label);
        ds.set_active_sample(self.active_sample)?;
        ds.set_stored_samples(self.stored_samples)?;
        ds.set_sort_keys(self.sort_keys);
        Ok(ds)
    }
}

/// Rebuild tri-state stored masks from the physical sample variables (`_est_<name>` or custom
/// `varname()` from `_estimates hold ..., estimates`) that survived a reshape (`1` in sample,
/// `0` out, missing stays missing).
fn masks_from_physical(
    ds: &StataDataset,
    name_vars: &[(String, String)],
) -> Vec<(String, Vec<Option<bool>>)> {
    let mut out = Vec::new();
    for (name, var_name) in name_vars {
        let Some(var) = ds.variable(var_name) else {
            continue;
        };
        let col = var.data();
        if col.storage_type().is_string() {
            continue;
        }
        let mask = (0..col.len())
            .map(|row| match col.get_num(row).expect("numeric row") {
                StataNum::Finite(v) => Some(v == 1.0),
                StataNum::Missing(_) => None,
            })
            .collect();
        out.push((name.clone(), mask));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// merge
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergeKind {
    OneOne,
    ManyOne,
    OneMany,
    ManyMany,
}

/// Whether `char_name` is a Stata dataset/variable note characteristic (`note0`, `note1`, ...).
fn is_note_char_name(char_name: &str) -> bool {
    char_name
        .strip_prefix("note")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

/// What the characteristics of one variable or of the data (`master`: names and values) get from
/// those of `using`: the notes whose text they lack, with the numbers after the last one, and the
/// new count `note0` (black-box Stata 19.5 `merge`/`append`).
fn missing_notes<'a>(
    master: impl Iterator<Item = (&'a str, &'a [u8])>,
    using: impl Iterator<Item = (&'a str, &'a [u8])>,
) -> Vec<(String, Vec<u8>)> {
    let count = |value: &[u8]| -> usize {
        let text = std::str::from_utf8(value).ok();
        text.and_then(|s| s.trim().parse().ok()).unwrap_or(0)
    };
    let mut using_count = 0;
    let mut using_notes: Vec<(usize, &[u8])> = Vec::new();
    for (name, value) in using {
        if name == "note0" {
            using_count = count(value);
        } else if let Some(number) = name.strip_prefix("note")
            && !number.starts_with(['0', '+'])
            && let Ok(number) = number.parse()
        {
            using_notes.push((number, value));
        }
    }
    using_notes.retain(|(number, _)| *number <= using_count);
    if using_notes.is_empty() {
        return Vec::new();
    }
    using_notes.sort_unstable_by_key(|(number, _)| *number);

    let mut last = 0;
    let mut present: HashSet<&[u8]> = HashSet::new();
    for (name, value) in master {
        if name == "note0" {
            last = last.max(count(value));
        } else if let Some(Ok(number)) = name.strip_prefix("note").map(str::parse::<usize>)
            && number >= 1
        {
            last = last.max(number);
            present.insert(value);
        }
    }
    let new_notes = using_notes
        .iter()
        .filter(|(_, value)| !present.contains(value));
    let mut added: Vec<(String, Vec<u8>)> = Vec::new();
    for (_, value) in new_notes {
        last += 1;
        added.push((format!("note{last}"), value.to_vec()));
    }
    if !added.is_empty() {
        added.push(("note0".to_string(), last.to_string().into_bytes()));
    }
    added
}

/// Adds the notes of `target` that only `using` has to `master` (see [`missing_notes`]).
fn merge_notes(master: &mut Characteristics, target: &str, using: &Characteristics) {
    for (name, value) in missing_notes(master.of_target(target), using.of_target(target)) {
        master.set((target.to_string(), name), value);
    }
}

/// Adds the characteristics of the data and of the variables of `using` for which `takes` holds
/// to `master`, which keeps its own where both have one, and without `nonotes` the notes.
fn add_characteristics(
    master: &mut Characteristics,
    using: &Characteristics,
    nonotes: bool,
    takes: impl Fn(&str) -> bool,
) {
    let mut note_targets: BTreeSet<&str> = BTreeSet::new();
    for (key, value) in using.iter() {
        let (target, name) = key;
        if target != CHAR_TARGET_DTA && !takes(target) {
            continue;
        }
        if is_note_char_name(name) {
            note_targets.insert(target);
        } else if !master.contains(key) {
            master.set(key.clone(), value.to_vec());
        }
    }
    for target in note_targets.into_iter().filter(|_| !nonotes) {
        merge_notes(master, target, using);
    }
}

/// [`merge_notes`] for characteristics that `reshape` has taken apart.
fn merge_notes_into(
    master: &mut BTreeMap<(String, String), Vec<u8>>,
    target: &str,
    using: &BTreeMap<(String, String), Vec<u8>>,
) {
    let of_master = of_target(master, target).map(|(name, value)| (name, value.as_slice()));
    let of_using = of_target(using, target).map(|(name, value)| (name, value.as_slice()));
    for (name, value) in missing_notes(of_master, of_using) {
        master.insert((target.to_string(), name), value);
    }
}

#[derive(Debug, Default)]
struct MergeOptions {
    keepusing: Option<String>,
    generate: Option<String>,
    nogenerate: bool,
    nolabel: bool,
    nonotes: bool,
    noreport: bool,
    update: bool,
    noupdate: bool,
    replace: bool,
    noreplace: bool,
    force: bool,
    sorted: bool,
    sort: bool,
    unique: bool,
    uniqmaster: bool,
    uniqusing: bool,
    assert: Option<[bool; 6]>,
    keep: Option<[bool; 6]>,
    /// The words of `assert()` and `keep()` where one of them has several, which Stata sorts.
    sorted_words: usize,
}

/// Parse `assert()`/`keep()` result codes (`master`/`1`, `using`/`2`, `match`/`3`,
/// `match_update`/`4`, `match_conflict`/`5`).
fn parse_merge_results(raw: &str) -> Result<[bool; 6], SessionError> {
    let mut set = [false; 6];
    let mut any = false;
    for token in raw.split_whitespace() {
        let lower = token.to_ascii_lowercase();
        let code = match lower.as_str() {
            "1" => 1,
            "2" => 2,
            "3" => 3,
            "4" => 4,
            "5" => 5,
            w if opt_is(w, "master", 3) => 1,
            w if opt_is(w, "using", 2) => 2,
            w if opt_is(w, "match_update", 8) => 4,
            w if opt_is(w, "match_conflict", 9) => 5,
            w if opt_is(w, "match", 3) || w == "matched" => 3,
            _ => {
                return Err(SessionError::syntax(format!(
                    "invalid merge result code {token}"
                )));
            }
        };
        set[code] = true;
        any = true;
    }
    if !any {
        return Err(SessionError::syntax("merge result codes required"));
    }
    Ok(set)
}

/// How many words Stata sorts when it reads the list `raw`.
fn sorted_words(raw: &str) -> usize {
    match raw.split_whitespace().count() {
        1 => 0,
        words => words,
    }
}

fn parse_merge_options(raw: &str, legacy: bool) -> Result<MergeOptions, SessionError> {
    let mut opts = MergeOptions::default();
    for opt in parse_options(raw)? {
        let name = opt.name.as_str();
        match opt.arg.as_deref() {
            Some(arg) if opt_is(name, "keepusing", 5) => opts.keepusing = Some(arg.to_string()),
            Some(arg) if opt_is(name, "generate", 3) || (legacy && name == "_merge") => {
                opts.generate = Some(arg.trim().to_string());
            }
            Some(arg) if opt_is(name, "assert", 6) => {
                opts.assert = Some(parse_merge_results(arg)?);
                opts.sorted_words += sorted_words(arg);
            }
            Some(arg) if name == "keep" => {
                if legacy {
                    // Legacy Stata 9/10 `merge ..., keep(varlist)` means `keepusing(varlist)`.
                    opts.keepusing = Some(arg.to_string());
                } else {
                    opts.keep = Some(parse_merge_results(arg)?);
                    opts.sorted_words += sorted_words(arg);
                }
            }
            None if opt_is(name, "nogenerate", 5) => opts.nogenerate = true,
            None if opt_is(name, "nolabel", 3) => opts.nolabel = true,
            None if opt_is(name, "nonotes", 6) => opts.nonotes = true,
            None if opt_is(name, "noreport", 5) => opts.noreport = true,
            None if opt_is(name, "update", 6) => opts.update = true,
            None if name == "noupdate" => opts.noupdate = true,
            None if name == "replace" => opts.replace = true,
            None if name == "noreplace" => opts.noreplace = true,
            None if name == "force" => opts.force = true,
            None if opt_is(name, "sorted", 6) => opts.sorted = true,
            None if legacy && name == "sort" => opts.sort = true,
            None if legacy && opt_is(name, "unique", 4) => opts.unique = true,
            None if legacy && opt_is(name, "uniqmaster", 5) => opts.uniqmaster = true,
            None if legacy && opt_is(name, "uniqusing", 5) => opts.uniqusing = true,
            None if legacy && opt_is(name, "nokeep", 6) => {
                opts.keep = Some([false, true, false, true, true, true]);
            }
            None if legacy && name == "nosort" => {}
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    if opts.nogenerate && opts.generate.is_some() {
        return Err(SessionError::syntax(
            "options generate() and nogenerate may not be combined",
        ));
    }
    if opts.update && opts.noupdate {
        return Err(SessionError::syntax(
            "options update and noupdate may not be combined",
        ));
    }
    if opts.replace && opts.noreplace {
        return Err(SessionError::syntax(
            "options replace and noreplace may not be combined",
        ));
    }
    if opts.replace && !opts.update {
        return Err(SessionError::syntax(
            "option replace requires option update",
        ));
    }
    Ok(opts)
}

struct MergePairing {
    m_rows: Vec<Option<usize>>,
    u_rows: Vec<Option<usize>>,
    /// Present only when at least one phase-2 row exists (`None` means all rows are phase 1).
    phase2: Option<Vec<bool>>,
    /// True iff `m_rows` is exactly `[Some(0), Some(1), ..., Some(master.n_obs() - 1)]`.
    m_is_identity: bool,
    /// True iff `u_rows` is exactly `[Some(0), Some(1), ..., Some(using.n_obs() - 1)]`.
    u_is_identity: bool,
}

/// Find the Merge-Path cut `(mi, ui)` with `mi + ui == diag` on strictly increasing key sequences
/// `0..m_len` and `0..u_len` such that no matching key pair splits across the cut.
#[cfg(not(target_arch = "wasm32"))]
fn merge_path_cut(
    m_len: usize,
    u_len: usize,
    diag: usize,
    cmp_mg_ug: impl Fn(usize, usize) -> Ordering,
) -> (usize, usize) {
    let mut lo = diag.saturating_sub(u_len);
    let mut hi = diag.min(m_len);
    // Find largest `mi in lo..=hi` with `mi == lo || ui == u_len || A[mi - 1] <= B[ui]`.
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let ui = diag - mid;
        if ui == u_len || cmp_mg_ug(mid - 1, ui) != Ordering::Greater {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mi = lo;
    let mut ui = diag - mi;
    // If `A[mi - 1] == B[ui]`, pull `B[ui]` to the left side so the matching pair stays together.
    if mi > 0 && ui < u_len && cmp_mg_ug(mi - 1, ui) == Ordering::Equal {
        ui += 1;
    }
    (mi, ui)
}

/// Two-phase key pairing over pre-sorted CSR master/using groups via a fused O(G_m + G_u) merge
/// scan using zero-allocation `RowGroups` accessors and parallel Merge-Path partitioning on
/// multi-threaded runs (100% bit-identical to `threads == 1`).
fn pair_by_key_sorted(
    master: &StataDataset,
    m_idx: &[usize],
    mgroups: &RowGroups,
    using: &StataDataset,
    u_idx: &[usize],
    ugroups: &RowGroups,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
) -> MergePairing {
    let mvars = master.variables();
    let uvars = using.variables();
    let m_groups_len = mgroups.len();
    let u_groups_len = ugroups.len();
    let phase1_len = master.n_obs();

    let cmp_mg_ug = |mi: usize, ui: usize| -> Ordering {
        let mr = mgroups.first_row(mi);
        let ur = ugroups.first_row(ui);
        for (&mc, &uc) in m_idx.iter().zip(u_idx.iter()) {
            let ord = mvars[mc].data().cmp_cross_rows(mr, uvars[uc].data(), ur);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    };

    // Fallback for hypothetical > u32::MAX groups.
    if m_groups_len >= u32::MAX as usize || u_groups_len >= u32::MAX as usize {
        let mut matched_m: Vec<Option<usize>> = vec![None; u_groups_len];
        let mut m_rows = Vec::with_capacity(phase1_len.max(using.n_obs()));
        let mut u_rows = Vec::with_capacity(phase1_len.max(using.n_obs()));
        let mut m_is_identity = true;
        let mut u_is_identity = true;
        let (mut mi, mut ui) = (0usize, 0usize);
        while mi < m_groups_len {
            while ui < u_groups_len && cmp_mg_ug(mi, ui) == Ordering::Greater {
                ui += 1;
            }
            let m_len = mgroups.group_len(mi);
            if ui < u_groups_len && cmp_mg_ug(mi, ui) == Ordering::Equal {
                matched_m[ui] = Some(mi);
                let u_last = ugroups.group_len(ui) - 1;
                for j in 0..m_len {
                    let pos = m_rows.len();
                    let m = mgroups.group_nth(mi, j);
                    let u = ugroups.group_nth(ui, j.min(u_last));
                    if m != pos {
                        m_is_identity = false;
                    }
                    if u != pos {
                        u_is_identity = false;
                    }
                    m_rows.push(Some(m));
                    u_rows.push(Some(u));
                }
                ui += 1;
            } else {
                u_is_identity = false;
                for j in 0..m_len {
                    let pos = m_rows.len();
                    let m = mgroups.group_nth(mi, j);
                    if m != pos {
                        m_is_identity = false;
                    }
                    m_rows.push(Some(m));
                    u_rows.push(None);
                }
            }
            mi += 1;
        }
        for (ui, &matched) in matched_m.iter().enumerate() {
            let u_len = ugroups.group_len(ui);
            let (consumed, last_m) = match matched {
                Some(mi) => (mgroups.group_len(mi), Some(mgroups.last_row(mi))),
                None => (0, None),
            };
            if consumed < u_len {
                for j in consumed..u_len {
                    m_rows.push(last_m);
                    u_rows.push(Some(ugroups.group_nth(ui, j)));
                }
            }
        }
        let has_phase2 = m_rows.len() > phase1_len;
        m_is_identity &= !has_phase2 && m_rows.len() == master.n_obs();
        u_is_identity &= !has_phase2 && u_rows.len() == using.n_obs();
        let phase2 = if has_phase2 {
            let mut flags = vec![false; m_rows.len()];
            flags[phase1_len..].fill(true);
            Some(flags)
        } else {
            None
        };
        return MergePairing {
            m_rows,
            u_rows,
            phase2,
            m_is_identity,
            u_is_identity,
        };
    }

    // Fused Phase-1 match + row-map fill over a disjoint `(m_lo..m_hi, u_lo..u_hi)` slice.
    let pair_slice = |m_lo: usize,
                      m_hi: usize,
                      u_lo: usize,
                      u_hi: usize,
                      phase1_base: usize,
                      matched_m_slice: &mut [u32],
                      m_out: &mut [Option<usize>],
                      u_out: &mut [Option<usize>]|
     -> (bool, bool, bool) {
        let mut mi = m_lo;
        let mut ui = u_lo;
        let mut out_off = 0usize;
        let mut m_ident = true;
        let mut u_ident = true;
        let mut any_phase2 = false;
        while mi < m_hi {
            while ui < u_hi && cmp_mg_ug(mi, ui) == Ordering::Greater {
                any_phase2 = true;
                ui += 1;
            }
            let m_len = mgroups.group_len(mi);
            if ui < u_hi && cmp_mg_ug(mi, ui) == Ordering::Equal {
                matched_m_slice[ui - u_lo] = mi as u32;
                let u_len = ugroups.group_len(ui);
                let u_last = u_len - 1;
                if m_len < u_len {
                    any_phase2 = true;
                }
                for j in 0..m_len {
                    let abs_pos = phase1_base + out_off;
                    let m = mgroups.group_nth(mi, j);
                    let u = ugroups.group_nth(ui, j.min(u_last));
                    if m != abs_pos {
                        m_ident = false;
                    }
                    if u != abs_pos {
                        u_ident = false;
                    }
                    m_out[out_off] = Some(m);
                    u_out[out_off] = Some(u);
                    out_off += 1;
                }
                ui += 1;
            } else {
                u_ident = false;
                for j in 0..m_len {
                    let abs_pos = phase1_base + out_off;
                    let m = mgroups.group_nth(mi, j);
                    if m != abs_pos {
                        m_ident = false;
                    }
                    m_out[out_off] = Some(m);
                    u_out[out_off] = None;
                    out_off += 1;
                }
            }
            mi += 1;
        }
        if ui < u_hi {
            any_phase2 = true;
        }
        debug_assert_eq!(out_off, m_out.len());
        (m_ident, u_ident, any_phase2)
    };

    let mut matched_m: Vec<u32> = vec![u32::MAX; u_groups_len];
    let mut m_rows: Vec<Option<usize>> = vec![None; phase1_len];
    let mut u_rows: Vec<Option<usize>> = vec![None; phase1_len];

    #[cfg(not(target_arch = "wasm32"))]
    let par_flags = if threads > 1
        && crate::parallel::is_worth_threads(
            m_groups_len.saturating_add(u_groups_len),
            crate::parallel::PARALLEL_GROUP_THRESHOLD,
        ) {
        use rayon::prelude::*;
        let n_parts = threads.clamp(2, 32).min(m_groups_len.max(1));
        let total_groups = m_groups_len + u_groups_len;
        let mut cuts: Vec<(usize, usize)> = Vec::with_capacity(n_parts + 1);
        cuts.push((0, 0));
        for k in 1..n_parts {
            let diag = (k * total_groups) / n_parts;
            let (mut mi, mut ui) = merge_path_cut(m_groups_len, u_groups_len, diag, cmp_mg_ug);
            let &(prev_m, prev_u) = cuts.last().expect("non-empty cuts");
            mi = mi.max(prev_m);
            ui = ui.max(prev_u);
            if mi > prev_m || ui > prev_u {
                cuts.push((mi, ui));
            }
        }
        if cuts.last() != Some(&(m_groups_len, u_groups_len)) {
            cuts.push((m_groups_len, u_groups_len));
        }

        let m_offsets = mgroups.offsets();
        let mut tasks = Vec::with_capacity(cuts.len().saturating_sub(1));
        let mut rem_matched_m = matched_m.as_mut_slice();
        let mut rem_m_rows = m_rows.as_mut_slice();
        let mut rem_u_rows = u_rows.as_mut_slice();
        for w in cuts.windows(2) {
            let (m_lo, u_lo) = w[0];
            let (m_hi, u_hi) = w[1];
            let phase1_base = m_offsets[m_lo];
            let phase1_span = m_offsets[m_hi] - phase1_base;
            let (mm_slice, mm_rest) = rem_matched_m.split_at_mut(u_hi - u_lo);
            rem_matched_m = mm_rest;
            let (mr_slice, mr_rest) = rem_m_rows.split_at_mut(phase1_span);
            rem_m_rows = mr_rest;
            let (ur_slice, ur_rest) = rem_u_rows.split_at_mut(phase1_span);
            rem_u_rows = ur_rest;
            tasks.push((
                m_lo,
                m_hi,
                u_lo,
                u_hi,
                phase1_base,
                mm_slice,
                mr_slice,
                ur_slice,
            ));
        }
        crate::parallel::try_run_in_pool(threads, || {
            tasks
                .into_par_iter()
                .map(|(m_lo, m_hi, u_lo, u_hi, base, mm, mr, ur)| {
                    pair_slice(m_lo, m_hi, u_lo, u_hi, base, mm, mr, ur)
                })
                .reduce(
                    || (true, true, false),
                    |(am, au, ap), (bm, bu, bp)| (am && bm, au && bu, ap || bp),
                )
        })
    } else {
        None
    };
    #[cfg(target_arch = "wasm32")]
    let par_flags: Option<(bool, bool, bool)> = None;

    let (mut m_is_identity, mut u_is_identity, any_phase2) = par_flags.unwrap_or_else(|| {
        pair_slice(
            0,
            m_groups_len,
            0,
            u_groups_len,
            0,
            &mut matched_m,
            &mut m_rows,
            &mut u_rows,
        )
    });

    if any_phase2 {
        for (ui, &mi_raw) in matched_m.iter().enumerate() {
            let u_len = ugroups.group_len(ui);
            let (consumed, last_m) = if mi_raw != u32::MAX {
                let mi = mi_raw as usize;
                (mgroups.group_len(mi), Some(mgroups.last_row(mi)))
            } else {
                (0usize, None)
            };
            if consumed < u_len {
                for j in consumed..u_len {
                    m_rows.push(last_m);
                    u_rows.push(Some(ugroups.group_nth(ui, j)));
                }
            }
        }
    }

    let has_phase2 = m_rows.len() > phase1_len;
    m_is_identity &= !has_phase2 && m_rows.len() == master.n_obs();
    u_is_identity &= !has_phase2 && u_rows.len() == using.n_obs();
    let phase2 = if has_phase2 {
        let mut flags = vec![false; m_rows.len()];
        flags[phase1_len..].fill(true);
        Some(flags)
    } else {
        None
    };
    MergePairing {
        m_rows,
        u_rows,
        phase2,
        m_is_identity,
        u_is_identity,
    }
}

fn merge_value_label() -> BTreeMap<i32, String> {
    [
        (1, "Master only (1)"),
        (2, "Using only (2)"),
        (3, "Matched (3)"),
        (4, "Missing updated (4)"),
        (5, "Nonmissing conflict (5)"),
    ]
    .into_iter()
    .map(|(k, v)| (k, v.to_string()))
    .collect()
}

fn write_merge_report_counts(
    session: &mut StataSession,
    counts: [usize; 6],
    gen_name: Option<&str>,
    update: bool,
) {
    let var = gen_name.unwrap_or("_merge");
    let tag = |code: usize| {
        if gen_name.is_some() {
            format!("  ({var}=={code})")
        } else {
            String::new()
        }
    };
    let (m, u) = (counts[1], counts[2]);
    let rule = format!("    {}", "-".repeat(41));
    session.write_output_line("");
    session.write_output_line("    Result                      Number of obs");
    session.write_output_line(&rule);
    session.write_output_line(&format!("    Not matched{:>30}", m + u));
    if m + u > 0 {
        session.write_output_line(&format!("        from master{:>26}{}", m, tag(1)));
        session.write_output_line(&format!("        from using{:>27}{}", u, tag(2)));
        session.write_output_line("");
    }
    if update {
        session.write_output_line(&format!(
            "    Matched{:>34}",
            counts[3] + counts[4] + counts[5]
        ));
        session.write_output_line(&format!("        not updated{:>26}{}", counts[3], tag(3)));
        session.write_output_line(&format!(
            "        missing updated{:>22}{}",
            counts[4],
            tag(4)
        ));
        session.write_output_line(&format!(
            "        nonmissing conflict{:>18}{}",
            counts[5],
            tag(5)
        ));
    } else {
        session.write_output_line(&format!("    Matched{:>34}{}", counts[3], tag(3)));
    }
    session.write_output_line(&rule);
}

fn count_merge_codes(codes: &[u8]) -> [usize; 6] {
    let mut counts = [0usize; 6];
    for &c in codes {
        counts[usize::from(c)] += 1;
    }
    counts
}

/// `merge 1:1|m:1|1:m|m:m varlist|_n using filename [, options]` and legacy Stata 9/10
/// `merge [varlist] using filename [, sort unique uniqmaster uniqusing nokeep ...]`.
/// Black-box Stata 19.5: `n` is another word for `m`, and both are lowercase only.
fn exec_merge(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let tokens = split_file_tokens(main);
    let modern_kind = match tokens
        .first()
        .map(|t| crate::runtime::macros::unquote_stata_literal(t))
    {
        Some("1:1") => Some(MergeKind::OneOne),
        Some("m:1" | "n:1") => Some(MergeKind::ManyOne),
        Some("1:m" | "1:n") => Some(MergeKind::OneMany),
        Some("m:m" | "m:n" | "n:m" | "n:n") => Some(MergeKind::ManyMany),
        Some(word) if word.contains(':') => {
            return Err(SessionError::syntax("merge requires 1:1, m:1, 1:m, or m:m"));
        }
        _ => None,
    };
    let legacy = modern_kind.is_none();
    let opts = parse_merge_options(opts_raw, legacy)?;
    session.skip_sort(opts.sorted_words);
    let using_idx = tokens
        .iter()
        .position(|t| t.eq_ignore_ascii_case("using"))
        .ok_or_else(|| {
            if legacy {
                SessionError::syntax("merge requires 1:1, m:1, 1:m, or m:m")
            } else {
                SessionError::syntax("using required")
            }
        })?;
    if using_idx + 2 != tokens.len() {
        return Err(SessionError::syntax(
            "merge requires exactly one using file",
        ));
    }
    let (kind, key_spec, by_position) = if let Some(k) = modern_kind {
        let spec = tokens[1..using_idx].join(" ");
        let pos = spec.trim() == "_n";
        if pos && k != MergeKind::OneOne {
            return Err(SessionError::syntax("_n may only be used with merge 1:1"));
        }
        (k, spec, pos)
    } else {
        let spec = tokens[..using_idx].join(" ");
        if spec.trim().is_empty() {
            (MergeKind::OneOne, String::new(), true)
        } else {
            let k = if opts.unique || (opts.uniqmaster && opts.uniqusing) {
                MergeKind::OneOne
            } else if opts.uniqmaster {
                MergeKind::OneMany
            } else if opts.uniqusing {
                MergeKind::ManyOne
            } else {
                MergeKind::ManyMany
            };
            (k, spec, false)
        }
    };
    // Legacy `merge varlist using file` requires pre-sorted data unless `, sort` is given.
    let require_presorted = opts.sorted || (legacy && !opts.sort);

    let keys = if by_position {
        Vec::new()
    } else {
        resolve_varlist(session.dataset(), &key_spec, false)?
    };
    let gen_name = if opts.nogenerate {
        None
    } else {
        Some(
            opts.generate
                .clone()
                .unwrap_or_else(|| "_merge".to_string()),
        )
    };
    if let Some(gen_var) = &gen_name
        && !is_valid_stata_varname(gen_var)
    {
        return Err(SessionError::syntax(format!("{gen_var} invalid name")));
    }
    // Stata sorts the master by the keys before every later check, so the master stays sorted
    // even when the merge then fails (unless `sorted` promised it already is).
    let sorted_by_keys = |ds: &StataDataset| {
        let declared = ds.sort_keys();
        declared.len() >= keys.len() && declared[..keys.len()] == keys[..]
    };
    if !by_position {
        if require_presorted {
            if !sorted_by_keys(session.dataset()) {
                return Err(SessionError::runtime(5, "master data not sorted"));
            }
        } else if !sorted_by_keys(session.dataset()) {
            crate::commands::data::exec_sort(session, &keys.join(" "))?;
        }
    }
    let mut read = opts.keepusing.as_deref().map(|list| ReadVars {
        list,
        also: keys.iter().chain(&gen_name).map(String::as_str).collect(),
    });
    let read = read.as_mut().map(|read| read as &mut dyn DtaSelector);
    let using = load_using_part(session, &tokens[using_idx + 1], read)?;
    if require_presorted && !by_position && !sorted_by_keys(&using) {
        return Err(SessionError::runtime(5, "using data not sorted"));
    }
    let master = session.dataset();
    if let Some(gen_var) = &gen_name
        && master.variable(gen_var).is_some()
    {
        return Err(SessionError::runtime(
            110,
            format!("variable {gen_var} already defined"),
        ));
    }

    for key in &keys {
        let Some(uvar) = using.variable(key) else {
            return Err(SessionError::runtime(
                111,
                format!("variable {key} not found in using data"),
            ));
        };
        let mtype = master.variable(key).expect("resolved key").storage_type();
        if mtype.is_string() != uvar.storage_type().is_string() {
            return Err(SessionError::runtime(
                106,
                format!(
                    "key variable {key} is {} in master but {} in using data",
                    type_word(mtype),
                    type_word(uvar.storage_type())
                ),
            ));
        }
    }
    if let Some(gen_var) = &gen_name
        && using.variable(gen_var).is_some()
    {
        return Err(SessionError::runtime(
            110,
            format!("variable {gen_var} already defined in using data"),
        ));
    }
    let key_set: HashSet<&str> = keys.iter().map(String::as_str).collect();
    let kept_using: HashSet<String> = match &opts.keepusing {
        Some(list) => resolve_varlist(&using, list, false)?.into_iter().collect(),
        None => using.variables().iter().map(|v| v.name.clone()).collect(),
    };
    let brought: Vec<&StataVariable> = using
        .variables()
        .iter()
        .filter(|v| kept_using.contains(&v.name) && !key_set.contains(v.name.as_str()))
        .collect();

    let mut force_missing: HashSet<&str> = HashSet::new();
    for uvar in &brought {
        if let Some(mvar) = master.variable(&uvar.name)
            && mvar.storage_type().is_string() != uvar.storage_type().is_string()
        {
            if opts.force {
                force_missing.insert(uvar.name.as_str());
            } else {
                return Err(SessionError::runtime(
                    106,
                    format!(
                        "variable {} is {} in master but {} in using data",
                        uvar.name,
                        type_word(mvar.storage_type()),
                        type_word(uvar.storage_type())
                    ),
                ));
            }
        }
    }

    let threads = session.processors();
    let pairing = if by_position {
        let n = master.n_obs().max(using.n_obs());
        let m_rows: Vec<Option<usize>> =
            (0..n).map(|i| (i < master.n_obs()).then_some(i)).collect();
        let u_rows: Vec<Option<usize>> = (0..n).map(|i| (i < using.n_obs()).then_some(i)).collect();
        MergePairing {
            m_is_identity: master.n_obs() == n,
            u_is_identity: using.n_obs() == n,
            m_rows,
            u_rows,
            phase2: None,
        }
    } else {
        let m_idx = resolve_col_indices(master, &keys);
        let u_idx = resolve_col_indices(&using, &keys);
        #[cfg(not(target_arch = "wasm32"))]
        let (mgroups, ugroups) = if threads > 1
            && crate::parallel::is_worth_threads(
                master.n_obs().min(using.n_obs()),
                crate::parallel::PARALLEL_GROUP_THRESHOLD,
            ) {
            let m_vars = master.variables();
            let m_n = master.n_obs();
            let u_vars = using.variables();
            let u_n = using.n_obs();
            crate::parallel::try_run_in_pool(threads, || {
                rayon::join(
                    || {
                        StataDataset::group_variables_all_rows_sorted_with_threads(
                            m_vars, m_n, &m_idx, threads,
                        )
                    },
                    || {
                        StataDataset::group_variables_all_rows_sorted_with_threads(
                            u_vars, u_n, &u_idx, threads,
                        )
                    },
                )
            })
            .unwrap_or_else(|| {
                (
                    master.group_all_rows_sorted_with_threads(&m_idx, 1),
                    using.group_all_rows_sorted_with_threads(&u_idx, 1),
                )
            })
        } else {
            (
                master.group_all_rows_sorted_with_threads(&m_idx, threads),
                using.group_all_rows_sorted_with_threads(&u_idx, threads),
            )
        };
        #[cfg(target_arch = "wasm32")]
        let (mgroups, ugroups) = (
            master.group_all_rows_sorted_with_threads(&m_idx, threads),
            using.group_all_rows_sorted_with_threads(&u_idx, threads),
        );
        let ugroups = if require_presorted {
            ugroups
        } else {
            sorted_using_groups(session, &using, &u_idx, ugroups)
        };
        let key_text = keys.join(" ");
        if matches!(kind, MergeKind::OneOne | MergeKind::OneMany)
            && (0..mgroups.len()).any(|i| mgroups.group_len(i) > 1)
        {
            return Err(SessionError::runtime(
                459,
                format!(
                    "variable(s) {key_text} do not uniquely identify observations in the master data"
                ),
            ));
        }
        if matches!(kind, MergeKind::OneOne | MergeKind::ManyOne)
            && (0..ugroups.len()).any(|i| ugroups.group_len(i) > 1)
        {
            return Err(SessionError::runtime(
                459,
                format!(
                    "variable(s) {key_text} do not uniquely identify observations in the using data"
                ),
            ));
        }
        pair_by_key_sorted(master, &m_idx, &mgroups, &using, &u_idx, &ugroups, threads)
    };

    let mut m_rows = pairing.m_rows;
    let mut u_rows = pairing.u_rows;
    let mut phase2 = pairing.phase2;
    let mut m_is_identity = pairing.m_is_identity;
    let mut u_is_identity = pairing.u_is_identity;

    // Pre-filter `(m_rows, u_rows, phase2)` BEFORE gathering columns when `keep()` is requested
    // and `!opts.update` (so codes 1/2/3 depend only on row presence), unless `assert()` will fail
    // (in which case Stata leaves the full unfiltered merged dataset in memory before `r(9)`).
    let mut pre_filtered_keep = false;
    if let Some(allowed_keep) = opts.keep
        && !opts.update
    {
        let code_of = |mr: Option<usize>, ur: Option<usize>| -> u8 {
            match (mr, ur) {
                (Some(_), None) => 1,
                (None, _) => 2,
                (Some(_), Some(_)) => 3,
            }
        };
        let assert_fails = opts.assert.is_some_and(|allowed_assert| {
            m_rows
                .iter()
                .zip(&u_rows)
                .any(|(&mr, &ur)| !allowed_assert[usize::from(code_of(mr, ur))])
        });
        if !assert_fails {
            let keep_all = m_rows
                .iter()
                .zip(&u_rows)
                .all(|(&mr, &ur)| allowed_keep[usize::from(code_of(mr, ur))]);
            if !keep_all {
                let mut write = 0usize;
                for read in 0..m_rows.len() {
                    let mr = m_rows[read];
                    let ur = u_rows[read];
                    if allowed_keep[usize::from(code_of(mr, ur))] {
                        m_rows[write] = mr;
                        u_rows[write] = ur;
                        if let Some(p2) = &mut phase2 {
                            p2[write] = p2[read];
                        }
                        write += 1;
                    }
                }
                m_rows.truncate(write);
                u_rows.truncate(write);
                if let Some(p2) = &mut phase2 {
                    p2.truncate(write);
                    if !p2.iter().any(|&b| b) {
                        phase2 = None;
                    }
                }
                m_is_identity = phase2.is_none()
                    && m_rows.len() == master.n_obs()
                    && m_rows.iter().enumerate().all(|(i, &r)| r == Some(i));
                u_is_identity = phase2.is_none()
                    && u_rows.len() == using.n_obs()
                    && u_rows.iter().enumerate().all(|(i, &r)| r == Some(i));
            }
            pre_filtered_keep = true;
        }
    }

    let n = m_rows.len();
    let brought_names: HashSet<&str> = brought.iter().map(|v| v.name.as_str()).collect();
    let mut updated = if opts.update {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut conflict = if opts.update {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut vars: Vec<StataVariable> = Vec::with_capacity(master.n_vars() + brought.len() + 1);
    let mut using_only_names: HashSet<&str> = HashSet::new();

    #[cfg(not(target_arch = "wasm32"))]
    let ran_parallel_gather = if threads > 1
        && crate::parallel::is_worth_threads(
            n.saturating_mul(master.variables().len() + brought.len()),
            crate::parallel::PARALLEL_MERGE_CELL_THRESHOLD,
        ) {
        use rayon::prelude::*;
        let using_by_name: HashMap<&str, &StataVariable> = using
            .variables()
            .iter()
            .map(|v| (v.name.as_str(), v))
            .collect();
        let master_vars = master.variables();
        let build_one_master_var = |mvar: &StataVariable,
                                    chunk_upd: &mut Option<Vec<bool>>,
                                    chunk_conf: &mut Option<Vec<bool>>|
         -> Result<StataVariable, SessionError> {
            let name = mvar.name.as_str();
            let is_key = key_set.contains(name);
            if !is_key && !brought_names.contains(name) {
                let out = if m_is_identity {
                    var_like_arc(mvar, mvar.data_arc())
                } else {
                    var_like(mvar, gather_column(mvar.data(), &m_rows))
                };
                return Ok(out);
            }
            let uvar = *using_by_name
                .get(name)
                .expect("shared variable exists in using");
            let force_miss = force_missing.contains(name);
            let target = if force_miss {
                mvar.storage_type()
            } else {
                promote_storage_types(mvar.storage_type(), uvar.storage_type()).ok_or_else(
                    || SessionError::runtime(106, format!("variable {name} type mismatch")),
                )?
            };
            let mut out = if opts.update && !is_key {
                let upd = chunk_upd.get_or_insert_with(|| vec![false; n]);
                let conf = chunk_conf.get_or_insert_with(|| vec![false; n]);
                let data = gather_merged_column_update(
                    mvar.data(),
                    (!force_miss).then(|| uvar.data()),
                    &m_rows,
                    &u_rows,
                    target,
                    opts.replace,
                    upd,
                    conf,
                )?;
                var_like(mvar, data)
            } else if m_is_identity {
                if mvar.storage_type() == target {
                    var_like_arc(mvar, mvar.data_arc())
                } else {
                    var_like(mvar, cast_column(mvar.data(), target)?)
                }
            } else {
                let data = gather_merged_column(
                    mvar.data(),
                    (!force_miss).then(|| uvar.data()),
                    &m_rows,
                    &u_rows,
                    target,
                )?;
                var_like(mvar, data)
            };
            if target.is_string() && target != mvar.storage_type() {
                out.display_format = widen_string_format(&mvar.display_format, target);
            }
            Ok(out)
        };
        let ran_master_ok = if master_vars.is_empty() {
            true
        } else if opts.update {
            // Partition into at most `threads` chunks so each chunk reuses a single
            // `(chunk_upd, chunk_conf)` pair (`O(threads * n)` memory instead of `O(V * n)`),
            // while preserving deterministic variable-order `r(106)` selection.
            type ParChunkRes =
                Result<(Vec<StataVariable>, Option<(Vec<bool>, Vec<bool>)>), SessionError>;
            let chunk_len = master_vars
                .len()
                .div_ceil(threads.min(master_vars.len()).max(1))
                .max(1);
            let chunk_res_opt: Option<Vec<ParChunkRes>> =
                crate::parallel::try_run_in_pool(threads, || {
                    master_vars
                        .par_chunks(chunk_len)
                        .map(|chunk| {
                            let mut chunk_vars = Vec::with_capacity(chunk.len());
                            let mut chunk_upd: Option<Vec<bool>> = None;
                            let mut chunk_conf: Option<Vec<bool>> = None;
                            for mvar in chunk {
                                chunk_vars.push(build_one_master_var(
                                    mvar,
                                    &mut chunk_upd,
                                    &mut chunk_conf,
                                )?);
                            }
                            let flags = chunk_upd.zip(chunk_conf);
                            Ok((chunk_vars, flags))
                        })
                        .collect()
                });
            if let Some(chunk_res) = chunk_res_opt {
                for res in chunk_res {
                    let (chunk_vars, flags) = res?;
                    vars.extend(chunk_vars);
                    if let Some((col_upd, col_conf)) = flags {
                        for (dst, src) in updated.iter_mut().zip(col_upd) {
                            *dst |= src;
                        }
                        for (dst, src) in conflict.iter_mut().zip(col_conf) {
                            *dst |= src;
                        }
                    }
                }
                true
            } else {
                false
            }
        } else {
            let master_res_opt: Option<Vec<Result<StataVariable, SessionError>>> =
                crate::parallel::try_run_in_pool(threads, || {
                    master_vars
                        .par_iter()
                        .map(|mvar| build_one_master_var(mvar, &mut None, &mut None))
                        .collect()
                });
            if let Some(master_res) = master_res_opt {
                for res in master_res {
                    vars.push(res?);
                }
                true
            } else {
                false
            }
        };
        if ran_master_ok {
            let using_only: Vec<&StataVariable> = brought
                .iter()
                .copied()
                .filter(|uvar| master.variable(&uvar.name).is_none())
                .collect();
            for uvar in &using_only {
                using_only_names.insert(uvar.name.as_str());
            }
            if u_is_identity {
                for uvar in &using_only {
                    vars.push(var_like_arc(uvar, uvar.data_arc()));
                }
            } else {
                let using_vars: Vec<StataVariable> =
                    crate::parallel::try_run_in_pool(threads, || {
                        using_only
                            .par_iter()
                            .map(|uvar| var_like(uvar, gather_column(uvar.data(), &u_rows)))
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        using_only
                            .iter()
                            .map(|uvar| var_like(uvar, gather_column(uvar.data(), &u_rows)))
                            .collect()
                    });
                vars.extend(using_vars);
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_parallel_gather = false;

    if !ran_parallel_gather {
        for mvar in master.variables() {
            let name = mvar.name.as_str();
            let is_key = key_set.contains(name);
            if !is_key && !brought_names.contains(name) {
                let out = if m_is_identity {
                    var_like_arc(mvar, mvar.data_arc())
                } else {
                    var_like(mvar, gather_column(mvar.data(), &m_rows))
                };
                vars.push(out);
                continue;
            }
            let uvar = using
                .variable(name)
                .expect("shared variable exists in using");
            let force_miss = force_missing.contains(name);
            let target = if force_miss {
                mvar.storage_type()
            } else {
                promote_storage_types(mvar.storage_type(), uvar.storage_type()).ok_or_else(
                    || SessionError::runtime(106, format!("variable {name} type mismatch")),
                )?
            };
            let mut out = if opts.update && !is_key {
                let data = gather_merged_column_update(
                    mvar.data(),
                    (!force_miss).then(|| uvar.data()),
                    &m_rows,
                    &u_rows,
                    target,
                    opts.replace,
                    &mut updated,
                    &mut conflict,
                )?;
                var_like(mvar, data)
            } else if m_is_identity {
                if mvar.storage_type() == target {
                    var_like_arc(mvar, mvar.data_arc())
                } else {
                    var_like(mvar, cast_column(mvar.data(), target)?)
                }
            } else {
                let data = gather_merged_column(
                    mvar.data(),
                    (!force_miss).then(|| uvar.data()),
                    &m_rows,
                    &u_rows,
                    target,
                )?;
                var_like(mvar, data)
            };
            if target.is_string() && target != mvar.storage_type() {
                out.display_format = widen_string_format(&mvar.display_format, target);
            }
            vars.push(out);
        }
        for uvar in &brought {
            if master.variable(&uvar.name).is_some() {
                continue;
            }
            using_only_names.insert(uvar.name.as_str());
            let out = if u_is_identity {
                var_like_arc(uvar, uvar.data_arc())
            } else {
                var_like(uvar, gather_column(uvar.data(), &u_rows))
            };
            vars.push(out);
        }
    }

    let need_codes_vec = gen_name.is_some()
        || (!pre_filtered_keep && (opts.assert.is_some() || opts.keep.is_some()));
    let codes: Option<Vec<u8>> = if need_codes_vec {
        Some(
            (0..n)
                .map(|row| match (m_rows[row], u_rows[row]) {
                    (Some(_), None) => 1,
                    (None, _) => 2,
                    _ if opts.update && conflict[row] => 5,
                    _ if opts.update && updated[row] => 4,
                    _ => 3,
                })
                .collect(),
        )
    } else {
        None
    };
    if let Some(gen_var) = &gen_name {
        let code_slice = codes.as_deref().expect("codes allocated when generating");
        let codes = byte_column(code_slice.iter().map(|&c| c as i8));
        // The old syntax (`merge id using f`) leaves the variable without labels.
        vars.push(if legacy {
            StataVariable::new(gen_var.clone(), codes)
        } else {
            StataVariable::with_metadata(
                gen_var.clone(),
                Some("Matching result from merge".to_string()),
                "%23.0g",
                Some("_merge".to_string()),
                codes,
            )
        });
    }

    let mut value_labels = master.shared_value_labels();
    // Black-box Stata 19.5: a `_merge` value label the master already defines is kept untouched
    // (partial or extra values included, also under `generate()`); otherwise the standard label
    // is defined, replacing any `_merge` label brought in from the using data.
    let master_defines_merge_label = value_labels.contains("_merge");
    if !opts.nolabel {
        value_labels.add_missing(&using.shared_value_labels());
    }
    if gen_name.is_some() && !legacy && !master_defines_merge_label {
        value_labels.define("_merge", merge_value_label());
    }
    // Black-box Stata 19.5: every using characteristic (`_dta`, key vars, and `keepusing`-kept
    // variables) is added unless the master already defines that `target[name]`; dataset and
    // variable notes (`note0`, `note1`, ...) from `using` are appended after master's notes
    // (updating `note0`) unless `nonotes` is specified.
    let mut chars = master.shared_characteristics();
    let takes = |target: &str| key_set.contains(target) || brought_names.contains(target);
    add_characteristics(
        &mut chars,
        &using.shared_characteristics(),
        opts.nonotes,
        takes,
    );
    // Rows created by the merge are outside the active `e(sample)` (phase-2 rows too, even though
    // they copy their master values) and missing in stored masks unless copied from a master row.
    let active_sample = master.active_sample().map(|mask| {
        if let Some(p2) = &phase2 {
            (0..n)
                .map(|row| !p2[row] && m_rows[row].is_some_and(|r| mask[r]))
                .collect()
        } else {
            (0..n)
                .map(|row| m_rows[row].is_some_and(|r| mask[r]))
                .collect()
        }
    });
    let stored_samples = master.shared_stored_samples().pick(&m_rows);

    let master_source_path = master.source_path().map(str::to_string);
    let master_file_date = master.file_date().map(str::to_string);
    let mut merged = Assembly {
        n_obs: n,
        vars,
        label: master.dataset_label_raw_bytes().map(<[u8]>::to_vec),
        value_labels,
        chars,
        sort_keys: Vec::new(),
        active_sample,
        stored_samples,
    }
    .build()?;
    merged.set_source_path(master_source_path);
    merged.set_file_date(master_file_date);

    if !pre_filtered_keep && let Some(allowed) = opts.assert {
        let code_slice = codes.as_deref().expect("codes allocated for assert");
        if code_slice.iter().any(|&c| !allowed[usize::from(c)]) {
            if !opts.noreport {
                write_merge_report_counts(
                    session,
                    count_merge_codes(code_slice),
                    gen_name.as_deref(),
                    opts.update,
                );
            }
            session.set_dataset(merged);
            return Err(SessionError::runtime(
                9,
                "merge: after merge, not all observations satisfy assert()",
            ));
        }
    }

    let (phase2_left, report_counts) = if !pre_filtered_keep && let Some(allowed) = opts.keep {
        let code_slice = codes.as_deref().expect("codes allocated for keep");
        let keep_mask: Vec<bool> = code_slice
            .iter()
            .map(|&c| allowed[usize::from(c)])
            .collect();
        if keep_mask.iter().any(|&k| !k) {
            merged.retain_rows_with_threads(&keep_mask, threads)?;
        }
        let p2_left = phase2
            .as_ref()
            .is_some_and(|p2| p2.iter().zip(&keep_mask).any(|(&p, &k)| p && k));
        let counts = if !opts.noreport && session.output_enabled() {
            let mut c = [0usize; 6];
            for (&code, &keep) in code_slice.iter().zip(&keep_mask) {
                if keep {
                    c[usize::from(code)] += 1;
                }
            }
            Some(c)
        } else {
            None
        };
        (p2_left, counts)
    } else {
        let p2_left = phase2.is_some();
        let counts = if !opts.noreport && session.output_enabled() {
            let mut c = [0usize; 6];
            if let Some(code_slice) = codes.as_deref() {
                c = count_merge_codes(code_slice);
            } else {
                for row in 0..n {
                    let code = match (m_rows[row], u_rows[row]) {
                        (Some(_), None) => 1usize,
                        (None, _) => 2usize,
                        _ if opts.update && conflict[row] => 5usize,
                        _ if opts.update && updated[row] => 4usize,
                        _ => 3usize,
                    };
                    c[code] += 1;
                }
            }
            Some(c)
        } else {
            None
        };
        (p2_left, counts)
    };
    // Only a 1:1 key merge whose surviving rows are all in key order declares the key order.
    merged.set_sort_keys(
        if kind == MergeKind::OneOne && !by_position && !phase2_left {
            keys
        } else {
            Vec::new()
        },
    );
    if let Some(counts) = report_counts {
        write_merge_report_counts(session, counts, gen_name.as_deref(), opts.update);
    }
    session.set_dataset(merged);
    Ok(())
}

/// The groups of the using data of `merge` after Stata has sorted them by `keys`.
fn sorted_using_groups(
    session: &StataSession,
    using: &StataDataset,
    keys: &[usize],
    groups: RowGroups,
) -> RowGroups {
    if groups.is_identity() || groups.row_order().is_sorted() {
        return groups;
    }
    if groups.len() == groups.total_rows() {
        session.skip_sort(groups.total_rows());
        return groups;
    }
    let mut order = groups.row_order().to_vec();
    session.place_ties(using, &mut order, keys);
    RowGroups::from_raw_parts(order, groups.offsets().to_vec())
}

// ---------------------------------------------------------------------------------------------
// append
// ---------------------------------------------------------------------------------------------

/// `append using f1 [f2 ...] [, generate(newvar) keep(varlist) force nolabel nonotes]`.
fn exec_append(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let tokens = split_quoted_tokens(main)?;
    if tokens.len() < 2 || !tokens[0].eq_ignore_ascii_case("using") {
        return Err(SessionError::syntax("using required"));
    }
    let mut gen_name: Option<String> = None;
    let mut keep: Option<String> = None;
    let mut force = false;
    let mut nolabel = false;
    let mut nonotes = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.as_str();
        match opt.arg.as_deref() {
            Some(arg) if opt_is(name, "generate", 3) => gen_name = Some(arg.trim().to_string()),
            Some(arg) if name == "keep" => keep = Some(arg.to_string()),
            None if name == "force" => force = true,
            None if opt_is(name, "nolabel", 3) => nolabel = true,
            None if opt_is(name, "nonotes", 6) => nonotes = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }

    let master = session.dataset();
    if let Some(gen_var) = &gen_name {
        if !is_valid_stata_varname(gen_var) {
            return Err(SessionError::syntax(format!("{gen_var} invalid name")));
        }
        if master.variable(gen_var).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {gen_var} already defined"),
            ));
        }
    }
    let files: Vec<StataDataset> = tokens[1..]
        .iter()
        .map(|raw| {
            let mut read = keep.as_deref().map(|list| ReadVars {
                list,
                also: Vec::new(),
            });
            let read = read.as_mut().map(|read| read as &mut dyn DtaSelector);
            load_using_part(session, raw, read)
        })
        .collect::<Result<_, _>>()?;
    let kept: Vec<Option<HashSet<String>>> = files
        .iter()
        .map(|file| match &keep {
            Some(list) => {
                resolve_varlist(file, list, false).map(|names| Some(names.into_iter().collect()))
            }
            None => Ok(None),
        })
        .collect::<Result<_, _>>()?;
    let is_kept = |k: usize, name: &str| kept[k].as_ref().is_none_or(|set| set.contains(name));

    // Collect all metadata and validate every storage-type promotion BEFORE consuming `master` and
    // `files` so any error (`r(106)`/`r(110)`/`r(111)`) leaves the session dataset untouched.
    struct AppendVarMeta {
        name: String,
        label: Option<String>,
        label_bytes: Option<Vec<u8>>,
        display_format: String,
        value_label_name: Option<String>,
        orig_type: StataStorageType,
        target_type: StataStorageType,
    }
    let meta_from_var = |v: &StataVariable| AppendVarMeta {
        name: v.name.clone(),
        label: v.label.clone(),
        label_bytes: v.label_raw_bytes().map(<[u8]>::to_vec),
        display_format: v.display_format.clone(),
        value_label_name: v.value_label_name.clone(),
        orig_type: v.storage_type(),
        target_type: v.storage_type(),
    };
    let mut specs: Vec<AppendVarMeta> = master.variables().iter().map(meta_from_var).collect();
    let mut index: HashMap<String, usize> = specs
        .iter()
        .enumerate()
        .map(|(i, m)| (m.name.clone(), i))
        .collect();
    let mut force_missing: HashSet<(usize, String)> = HashSet::new();
    for (k, file) in files.iter().enumerate() {
        for uvar in file.variables() {
            if !is_kept(k, &uvar.name) {
                continue;
            }
            match index.get(uvar.name.as_str()).copied() {
                Some(i) => match promote_storage_types(specs[i].target_type, uvar.storage_type()) {
                    Some(ty) => specs[i].target_type = ty,
                    None if force => {
                        force_missing.insert((k, uvar.name.clone()));
                    }
                    None => {
                        return Err(SessionError::runtime(
                            106,
                            format!(
                                "variable {} is {} in master but {} in using data",
                                uvar.name,
                                type_word(specs[i].target_type),
                                type_word(uvar.storage_type())
                            ),
                        ));
                    }
                },
                None => {
                    index.insert(uvar.name.clone(), specs.len());
                    specs.push(meta_from_var(uvar));
                }
            }
        }
    }

    // Reject `generate()` colliding with any kept using variable BEFORE taking ownership of
    // `master`, leaving the session dataset untouched on `r(110)`.
    if let Some(gen_var) = &gen_name
        && index.contains_key(gen_var.as_str())
    {
        return Err(SessionError::runtime(
            110,
            format!("variable {gen_var} already defined"),
        ));
    }

    let n_master = master.n_obs();
    let n_master_vars = master.n_vars();
    let mut row_counts = Vec::with_capacity(files.len() + 1);
    row_counts.push(n_master);
    for file in &files {
        row_counts.push(file.n_obs());
    }
    let mut total: usize = 0;
    for &c in &row_counts {
        total = total.checked_add(c).ok_or_else(|| {
            SessionError::runtime(
                198,
                "append would exceed maximum representable observations",
            )
        })?;
    }
    // Preflight every column's type-widening, length, fixed-string, and Arena byte-offset
    // invariants BEFORE taking ownership of `master` so the commit phase below is infallible.
    let mut preflight_sources: Vec<Option<&ColumnData>> = vec![None; files.len() + 1];
    for spec in &specs {
        preflight_sources.fill(None);
        if let Some(mvar) = master.variable(&spec.name) {
            preflight_sources[0] = Some(mvar.data());
        }
        for (k, file) in files.iter().enumerate() {
            if is_kept(k, &spec.name)
                && !force_missing.contains(&(k, spec.name.clone()))
                && let Some(uvar) = file.variable(&spec.name)
            {
                preflight_sources[k + 1] = Some(uvar.data());
            }
        }
        preflight_concat_cast_capacity(&preflight_sources, &row_counts, spec.target_type)?;
    }

    let gen_var = gen_name.as_ref().map(|name| {
        let mut ordinals: Vec<usize> = Vec::with_capacity(total);
        ordinals.resize(n_master, 0);
        for (k, file) in files.iter().enumerate() {
            ordinals.extend(std::iter::repeat_n(k + 1, file.n_obs()));
        }
        // The display width fits the longest `_append` label ("Appended dataset N").
        let width = format!("Appended dataset {}", files.len()).len();
        StataVariable::with_metadata(
            name.clone(),
            Some("Dataset source".to_string()),
            format!("%{width}.0g"),
            Some("_append".to_string()),
            source_ordinal_column(&ordinals, files.len()),
        )
    });

    let master_label = master.dataset_label_raw_bytes().map(<[u8]>::to_vec);
    let master_source_path = master.source_path().map(str::to_string);
    let master_file_date = master.file_date().map(str::to_string);
    let mut value_labels = master.shared_value_labels();
    if !nolabel {
        for file in &files {
            value_labels.add_missing(&file.shared_value_labels());
        }
    }
    if gen_name.is_some() {
        let mut labels = BTreeMap::new();
        labels.insert(0, "Master".to_string());
        for k in 1..=files.len() {
            labels.insert(
                i32::try_from(k).unwrap_or(i32::MAX),
                format!("Appended dataset {k}"),
            );
        }
        value_labels.define("_append", labels);
    }
    // Black-box Stata 19.5: `append` merges non-note `_dta[*]` characteristics and non-note
    // variable characteristics for every kept variable from each `using` file in order,
    // preserving existing definitions (master > file 1 > file 2 > ...). Notes (`note0`,
    // `note1`, ...) are appended in file order unless `nonotes` is specified.
    let mut chars = master.shared_characteristics();
    for (k, file) in files.iter().enumerate() {
        let file_chars = file.shared_characteristics();
        add_characteristics(&mut chars, &file_chars, nonotes, |target| {
            is_kept(k, target)
        });
    }
    let active_sample = master.active_sample().map(|mask| {
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(mask);
        out.resize(total, false);
        out
    });

    // All validation and metadata collection succeeded: move column ownership out of `master` and
    // `files` so each output column can reuse unique buffers in place and drop its source `Arc`s
    // immediately upon completion (cutting peak RSS dramatically).
    let n_files = files.len();
    let mut col_sources: Vec<Vec<Option<Arc<ColumnData>>>> =
        (0..specs.len()).map(|_| vec![None; n_files + 1]).collect();
    #[cfg(not(target_arch = "wasm32"))]
    let threads = session.processors();
    let mut master_owned = session.exchange_dataset(StataDataset::new());
    let mut stored_samples = master_owned.take_stored_samples();
    stored_samples.add_rows(n_master, total);
    for var in master_owned.into_variables() {
        if let Some(&spec_idx) = index.get(var.name.as_str()) {
            col_sources[spec_idx][0] = Some(var.data_arc());
        }
    }
    for (k, file) in files.into_iter().enumerate() {
        for var in file.into_variables() {
            if is_kept(k, &var.name)
                && !force_missing.contains(&(k, var.name.clone()))
                && let Some(&spec_idx) = index.get(var.name.as_str())
            {
                col_sources[spec_idx][k + 1] = Some(var.data_arc());
            }
        }
    }

    let build_one_var =
        |(meta, sources): (AppendVarMeta, Vec<Option<Arc<ColumnData>>>)| -> StataVariable {
            let target = meta.target_type;
            let data = concat_cast_owned_column(sources, &row_counts, target)
                .expect("append column invariants pre-validated before taking master");
            let display_format = if target.is_string() && target != meta.orig_type {
                widen_string_format(&meta.display_format, target)
            } else {
                meta.display_format
            };
            let mut var = StataVariable::with_metadata(
                meta.name,
                meta.label,
                display_format,
                meta.value_label_name,
                data,
            );
            if meta.label_bytes.is_some() {
                var.set_label_bytes(meta.label_bytes);
            }
            var
        };

    let jobs: Vec<(AppendVarMeta, Vec<Option<Arc<ColumnData>>>)> =
        specs.into_iter().zip(col_sources).collect();
    let n_jobs = jobs.len();

    #[cfg(not(target_arch = "wasm32"))]
    let built_vars: Vec<StataVariable> = if threads > 1
        && n_jobs >= 2
        && crate::parallel::is_worth_threads(
            total.saturating_mul(n_jobs),
            crate::parallel::PARALLEL_MERGE_CELL_THRESHOLD,
        ) {
        use rayon::prelude::*;
        let mut jobs_opt = Some(jobs);
        match crate::parallel::try_run_in_pool(threads, || {
            jobs_opt
                .take()
                .expect("jobs present")
                .into_par_iter()
                .map(build_one_var)
                .collect()
        }) {
            Some(res) => res,
            None => jobs_opt
                .take()
                .expect("jobs present on serial fallback")
                .into_iter()
                .map(build_one_var)
                .collect(),
        }
    } else {
        jobs.into_iter().map(build_one_var).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let built_vars: Vec<StataVariable> = jobs.into_iter().map(build_one_var).collect();

    let mut vars: Vec<StataVariable> = Vec::with_capacity(n_jobs + 1);
    let mut gen_var = gen_var;
    for (i, var) in built_vars.into_iter().enumerate() {
        if i == n_master_vars
            && let Some(gvar) = gen_var.take()
        {
            vars.push(gvar);
        }
        vars.push(var);
    }
    if let Some(gvar) = gen_var.take() {
        vars.push(gvar);
    }

    let mut appended = Assembly {
        n_obs: total,
        vars,
        label: master_label,
        value_labels,
        chars,
        sort_keys: Vec::new(),
        active_sample,
        stored_samples,
    }
    .build()
    .expect("append assembly invariants pre-validated before taking master");
    appended.set_source_path(master_source_path);
    appended.set_file_date(master_file_date);
    session.set_dataset(appended);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// collapse
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stat {
    Mean,
    Median,
    Pctile(u8),
    Sd,
    SeMean,
    SeBinomial,
    SePoisson,
    Sum,
    RawSum,
    Count,
    /// Percentage of the nonmissing (weighted) observations that fall in the group.
    Percent,
    Max,
    Min,
    Iqr,
    First,
    Last,
    FirstNm,
    LastNm,
}

impl Stat {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        let lower = raw.trim().to_ascii_lowercase();
        let invalid = || SessionError::syntax(format!("{raw} is not a valid collapse statistic"));
        Ok(match lower.as_str() {
            "mean" => Self::Mean,
            "median" => Self::Median,
            "sd" => Self::Sd,
            "semean" | "sem" => Self::SeMean,
            "sebinomial" | "seb" => Self::SeBinomial,
            "sepoisson" | "sep" => Self::SePoisson,
            "sum" => Self::Sum,
            "rawsum" => Self::RawSum,
            "count" => Self::Count,
            "max" => Self::Max,
            "min" => Self::Min,
            "iqr" => Self::Iqr,
            "first" => Self::First,
            "last" => Self::Last,
            "firstnm" => Self::FirstNm,
            "lastnm" => Self::LastNm,
            "percent" => Self::Percent,
            other => {
                let digits = other.strip_prefix('p').ok_or_else(invalid)?;
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(invalid());
                }
                let k: u32 = digits.parse().map_err(|_| invalid())?;
                if !(1..=99).contains(&k) {
                    return Err(invalid());
                }
                Self::Pctile(u8::try_from(k).expect("1..=99"))
            }
        })
    }

    fn label(self) -> String {
        match self {
            Self::Mean => "mean".into(),
            Self::Median => "p 50".into(),
            Self::Pctile(k) => format!("p {k}"),
            Self::Sd => "sd".into(),
            Self::SeMean => "semean".into(),
            Self::SeBinomial => "sebinomial".into(),
            Self::SePoisson => "sepoisson".into(),
            Self::Sum => "sum".into(),
            Self::RawSum => "rawsum".into(),
            Self::Count => "count".into(),
            Self::Percent => "percent".into(),
            Self::Max => "max".into(),
            Self::Min => "min".into(),
            Self::Iqr => "iqr".into(),
            Self::First => "first".into(),
            Self::Last => "last".into(),
            Self::FirstNm => "firstnm".into(),
            Self::LastNm => "lastnm".into(),
        }
    }

    const fn picks_row(self) -> bool {
        matches!(
            self,
            Self::Max | Self::Min | Self::First | Self::Last | Self::FirstNm | Self::LastNm
        )
    }

    const fn allows_string(self) -> bool {
        matches!(
            self,
            Self::First | Self::Last | Self::FirstNm | Self::LastNm
        )
    }

    /// `_rc = 135` weight/statistic combinations Stata rejects.
    fn weight_allowed(self, kind: WeightKind) -> bool {
        !matches!(
            (kind, self),
            (
                WeightKind::Probability,
                Self::Sd | Self::SeMean | Self::SeBinomial | Self::SePoisson
            ) | (WeightKind::Analytic, Self::SeBinomial | Self::SePoisson)
                | (
                    WeightKind::Importance,
                    Self::SeMean | Self::SeBinomial | Self::SePoisson
                )
        )
    }

    fn result_type(self, source: StataStorageType, kind: Option<WeightKind>) -> StataStorageType {
        match self {
            Self::Count => match kind {
                None | Some(WeightKind::Analytic) => StataStorageType::Long,
                Some(_) => StataStorageType::Double,
            },
            Self::Sum | Self::RawSum | Self::Percent => StataStorageType::Double,
            s if s.picks_row() => source,
            _ => {
                if matches!(source, StataStorageType::Long | StataStorageType::Double) {
                    StataStorageType::Double
                } else {
                    StataStorageType::Float
                }
            }
        }
    }
}

struct CollapseItem {
    target: String,
    source: String,
    stat: Stat,
}

/// Parse `[(stat)] varlist [(stat)] target=source ...`; the default statistic is `mean`.
fn parse_clist(ds: &StataDataset, clist: &str) -> Result<Vec<CollapseItem>, SessionError> {
    let mut norm = String::with_capacity(clist.len() + 8);
    let mut chars = clist.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '(' => norm.push_str(" ("),
            ')' => norm.push_str(") "),
            '=' => {
                while norm.ends_with(char::is_whitespace) {
                    norm.pop();
                }
                norm.push('=');
                while chars.peek().is_some_and(|c| c.is_whitespace()) {
                    chars.next();
                }
            }
            _ => norm.push(ch),
        }
    }
    let mut stat = Stat::Mean;
    let mut items = Vec::new();
    for token in norm.split_whitespace() {
        if let Some(inner) = token.strip_prefix('(') {
            let inner = inner
                .strip_suffix(')')
                .ok_or_else(|| SessionError::syntax("unmatched ( in collapse"))?;
            stat = Stat::parse(inner)?;
            continue;
        }
        if let Some((target, source)) = token.split_once('=') {
            if !is_valid_stata_varname(target) {
                return Err(SessionError::syntax(format!("{target} invalid name")));
            }
            let sources = resolve_varlist(ds, source, false)?;
            if sources.len() != 1 {
                return Err(SessionError::syntax(format!(
                    "{token}: exactly one source variable required"
                )));
            }
            items.push(CollapseItem {
                target: target.to_string(),
                source: sources[0].clone(),
                stat,
            });
            continue;
        }
        for name in resolve_varlist(ds, token, false)? {
            items.push(CollapseItem {
                target: name.clone(),
                source: name,
                stat,
            });
        }
    }
    if items.is_empty() {
        return Err(SessionError::syntax("varlist required"));
    }
    Ok(items)
}

/// Zero-allocation streaming collapse statistic directly over `col` and CSR `group` slice
/// (only order statistics `Median`/`Pctile`/`Iqr` allocate a temporary sort buffer).
///
/// Exact bit-for-bit identical summation order to materializing `(value, weight)` pairs.
fn eval_collapse_numeric_group(
    stat: Stat,
    col: &ColumnData,
    finite_f64: Option<&[f64]>,
    group: &[usize],
    weights: Option<&[f64]>,
    kind: Option<WeightKind>,
) -> Option<f64> {
    macro_rules! eval {
        ($number:expr) => {
            eval_collapse_group_of($number, stat, finite_f64, group, weights, kind)
        };
    }
    match col {
        ColumnData::Double(cells) => eval!(|r: usize| cells[r].to_stata_num().finite()),
        ColumnData::Float(cells) => eval!(|r: usize| cells[r].to_stata_num().finite()),
        ColumnData::Long(cells) => eval!(|r: usize| cells[r].to_stata_num().finite()),
        ColumnData::Int(cells) => eval!(|r: usize| cells[r].to_stata_num().finite()),
        ColumnData::Byte(cells) => eval!(|r: usize| cells[r].to_stata_num().finite()),
        ColumnData::Str(_) | ColumnData::StrL(_) => eval!(|_| None),
    }
}

/// [`eval_collapse_numeric_group`] with the `number` of a row, `None` if it is missing.
fn eval_collapse_group_of(
    number: impl Fn(usize) -> Option<f64>,
    stat: Stat,
    finite_f64: Option<&[f64]>,
    group: &[usize],
    weights: Option<&[f64]>,
    kind: Option<WeightKind>,
) -> Option<f64> {
    if matches!(stat, Stat::Median | Stat::Pctile(_) | Stat::Iqr) {
        return match weights {
            None => {
                let mut sorted: Vec<f64> = if let Some(xs) = finite_f64 {
                    group.iter().map(|&r| xs[r]).collect()
                } else {
                    group.iter().filter_map(|&r| number(r)).collect()
                };
                if sorted.is_empty() {
                    return None;
                }
                sorted.sort_by(f64::total_cmp);
                match stat {
                    Stat::Median => Some(detail_percentile(&sorted, 50.0)),
                    Stat::Pctile(k) => Some(detail_percentile(&sorted, f64::from(k))),
                    Stat::Iqr => {
                        Some(detail_percentile(&sorted, 75.0) - detail_percentile(&sorted, 25.0))
                    }
                    _ => unreachable!(),
                }
            }
            Some(ws) => {
                let mut sorted: Vec<(f64, f64)> = if let Some(xs) = finite_f64 {
                    group.iter().map(|&r| (xs[r], ws[r])).collect()
                } else {
                    group
                        .iter()
                        .filter_map(|&r| number(r).map(|x| (x, ws[r])))
                        .collect()
                };
                let wsum: f64 = sorted.iter().map(|p| p.1).sum();
                if sorted.is_empty() || wsum == 0.0 {
                    return None;
                }
                sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                match stat {
                    Stat::Median => Some(collapse_percentile(&sorted, wsum, 50.0)),
                    Stat::Pctile(k) => Some(collapse_percentile(&sorted, wsum, f64::from(k))),
                    Stat::Iqr => Some(
                        collapse_percentile(&sorted, wsum, 75.0)
                            - collapse_percentile(&sorted, wsum, 25.0),
                    ),
                    _ => unreachable!(),
                }
            }
        };
    }

    // Fast path: unweighted all-finite `Double` slice (`&[f64]`, zero missingness checks).
    if let (None, Some(xs)) = (weights, finite_f64) {
        let count = group.len();
        let n = count as f64;
        if stat == Stat::Count {
            return Some(n);
        }
        let mut xsum = 0.0_f64;
        for &r in group {
            xsum += xs[r];
        }
        return match stat {
            Stat::Sum | Stat::RawSum => Some(xsum),
            Stat::Mean => (count > 0).then(|| xsum / n),
            Stat::Sd | Stat::SeMean => {
                if count < 2 {
                    return None;
                }
                let m = xsum / n;
                let mut ss = 0.0_f64;
                for &r in group {
                    let d = xs[r] - m;
                    ss += d * d;
                }
                let var = ss / (n - 1.0);
                if var < 0.0 {
                    return None;
                }
                let s = var.sqrt();
                Some(if stat == Stat::SeMean {
                    s / n.sqrt()
                } else {
                    s
                })
            }
            Stat::SeBinomial => (count > 0).then(|| xsum / n).and_then(|p| {
                let v = p * (1.0 - p) / n;
                (v >= 0.0).then(|| v.sqrt())
            }),
            Stat::SePoisson => (count > 0).then(|| xsum / n).and_then(|m| {
                let v = m / n;
                (v >= 0.0).then(|| v.sqrt())
            }),
            _ => unreachable!("handled above or row-picking"),
        };
    }

    // General zero-allocation streaming pass (unweighted with missings or non-Double, or weighted).
    let mut count = 0usize;
    let mut wsum = 0.0_f64;
    let mut wxsum = 0.0_f64;
    let mut xsum = 0.0_f64;
    match weights {
        None => {
            for &r in group {
                if let Some(x) = number(r) {
                    count += 1;
                    xsum += x;
                }
            }
            wsum = count as f64;
            wxsum = xsum;
        }
        Some(ws) => {
            if let Some(xs) = finite_f64 {
                count = group.len();
                for &r in group {
                    let x = xs[r];
                    let w = ws[r];
                    wsum += w;
                    wxsum += x * w;
                    xsum += x;
                }
            } else {
                for &r in group {
                    if let Some(x) = number(r) {
                        let w = ws[r];
                        count += 1;
                        wsum += w;
                        wxsum += x * w;
                        xsum += x;
                    }
                }
            }
        }
    }

    let n = count as f64;
    let mean = (count > 0).then(|| wxsum / wsum);
    let size = match kind {
        Some(WeightKind::Frequency) => wsum,
        _ => n,
    };
    let compute_sd = || -> Option<f64> {
        let m = mean?;
        let mut ss = 0.0_f64;
        match weights {
            None => {
                for &r in group {
                    if let Some(x) = number(r) {
                        let d = x - m;
                        ss += d * d;
                    }
                }
            }
            Some(ws) => {
                if let Some(xs) = finite_f64 {
                    for &r in group {
                        let d = xs[r] - m;
                        ss += ws[r] * d * d;
                    }
                } else {
                    for &r in group {
                        if let Some(x) = number(r) {
                            let d = x - m;
                            ss += ws[r] * d * d;
                        }
                    }
                }
            }
        }
        let var = match kind {
            None => (n >= 2.0).then(|| ss / (n - 1.0))?,
            Some(WeightKind::Analytic) => (n >= 2.0).then(|| n / (n - 1.0) * ss / wsum)?,
            Some(_) => (wsum > 1.0).then(|| ss / (wsum - 1.0))?,
        };
        (var >= 0.0).then(|| var.sqrt())
    };

    match stat {
        Stat::Count => Some(match kind {
            None | Some(WeightKind::Analytic) => n,
            Some(_) => wsum,
        }),
        Stat::Sum => Some(if count == 0 {
            0.0
        } else {
            match kind {
                None => xsum,
                Some(WeightKind::Analytic) => n * mean.unwrap_or(0.0),
                Some(_) => wxsum,
            }
        }),
        Stat::RawSum => Some(xsum),
        Stat::Percent => unreachable!("percent needs the all-group total (exec_collapse)"),
        Stat::Mean => mean,
        Stat::Sd => compute_sd(),
        Stat::SeMean => compute_sd().map(|s| s / size.sqrt()),
        Stat::SeBinomial => mean.and_then(|p| {
            let v = p * (1.0 - p) / size;
            (v >= 0.0).then(|| v.sqrt())
        }),
        Stat::SePoisson => mean.and_then(|m| {
            let v = m / size;
            (v >= 0.0).then(|| v.sqrt())
        }),
        Stat::Median | Stat::Pctile(_) | Stat::Iqr => unreachable!("handled above"),
        Stat::Max | Stat::Min | Stat::First | Stat::Last | Stat::FirstNm | Stat::LastNm => {
            unreachable!("row-picking statistics are gathered from the source column")
        }
    }
}

/// The weights of the rows in `mask`, with 0 for the other rows. A row whose weight is missing or
/// zero leaves the mask, a negative one is `r(402)` (except `iweight`), and an `fweight` that is
/// not whole `r(401)`.
pub(super) fn weights_of_rows(
    session: &StataSession,
    spec: &WeightSpec,
    mask: &mut [bool],
) -> Result<Vec<f64>, SessionError> {
    let ast = parse_expr(&spec.expr)?;
    let numbers = RowNumbers::new(session, &ast, Some(mask));
    let mut weights = vec![0.0_f64; mask.len()];
    for (row, (keep, weight)) in mask.iter_mut().zip(&mut weights).enumerate() {
        if !*keep {
            continue;
        }
        let StataNum::Finite(w) = numbers.at(row)? else {
            *keep = false;
            continue;
        };
        if w < 0.0 && spec.kind != WeightKind::Importance {
            return Err(SessionError::runtime(402, "negative weights encountered"));
        }
        if spec.kind == WeightKind::Frequency && w.fract() != 0.0 {
            return Err(SessionError::runtime(
                401,
                "may not use noninteger frequency weights",
            ));
        }
        *keep = w != 0.0;
        *weight = w;
    }
    Ok(weights)
}

/// `collapse clist [if] [in] [weight] [, by(varlist) cw fast]`.
fn exec_collapse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_raw: Option<String> = None;
    let mut casewise = false;
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            ("by", Some(arg)) => by_raw = Some(arg.to_string()),
            ("cw", None) | ("fast", None) => casewise |= opt.name == "cw",
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let (body, weight) = extract_weight_clause(main)?;
    let (clist, if_expr, in_range) = extract_if_in(&body)?;
    let ds = session.dataset();
    let items = parse_clist(ds, &join_range_spacing(&clist))?;
    let by_vars = match &by_raw {
        Some(raw) => resolve_varlist(ds, raw, false)?,
        None => Vec::new(),
    };
    let by_set: HashSet<&str> = by_vars.iter().map(String::as_str).collect();
    let mut targets: HashSet<&str> = HashSet::new();
    for item in &items {
        if by_set.contains(item.target.as_str()) {
            return Err(SessionError::syntax(format!(
                "{} may not be both a target and a by() variable",
                item.target
            )));
        }
        if !targets.insert(item.target.as_str()) {
            return Err(SessionError::syntax(format!(
                "{} specified as a target more than once",
                item.target
            )));
        }
        if by_set.contains(item.source.as_str()) {
            return Err(SessionError::syntax(format!(
                "{} may not be both a source and a by() variable",
                item.source
            )));
        }
    }
    for item in &items {
        let source = ds.variable(&item.source).expect("resolved source");
        if source.storage_type().is_string() && !item.stat.allows_string() {
            return Err(SessionError::type_mismatch(format!(
                "{}: string variable not allowed with ({})",
                item.source,
                item.stat.label()
            )));
        }
        if let Some(spec) = &weight
            && !item.stat.weight_allowed(spec.kind)
        {
            return Err(SessionError::runtime(
                135,
                format!(
                    "{} not allowed with ({})",
                    spec.kind.stata_name(),
                    item.stat.label()
                ),
            ));
        }
    }

    let n_obs = ds.n_obs();
    let kind = weight.as_ref().map(|spec| spec.kind);
    let threads = session.processors();
    let (weights_buf, groups) = if weight.is_none() && !casewise {
        // Zero-alloc unweighted fast path: skip `vec![1.0_f64; n_obs]`, `Vec<bool>` mask, and
        // `(0..n_obs)` index buffer when `if`/`in` are absent.
        let sel = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
        let ds = session.dataset();
        let groups = match sel {
            RowSelection::All(n) => {
                if n == 0 {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                if by_vars.is_empty() {
                    RowGroups::from_single((0..n).collect())
                } else {
                    let by_idx = resolve_col_indices(ds, &by_vars);
                    ds.group_all_rows_sorted_with_threads(&by_idx, threads)
                }
            }
            RowSelection::Range(start, end) => {
                if start >= end {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                let sample_rows: Vec<usize> = (start..end).collect();
                if by_vars.is_empty() {
                    RowGroups::from_single(sample_rows)
                } else {
                    let by_idx = resolve_col_indices(ds, &by_vars);
                    ds.group_rows_sorted_with_threads(&by_idx, &sample_rows, threads)
                }
            }
            RowSelection::Indexed(rows) => {
                let slice = rows.as_slice();
                if slice.is_empty() {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                if by_vars.is_empty() {
                    RowGroups::from_single(slice.to_vec())
                } else {
                    let by_idx = resolve_col_indices(ds, &by_vars);
                    ds.group_rows_sorted_with_threads(&by_idx, slice, threads)
                }
            }
            RowSelection::Vec(sample_rows) => {
                if sample_rows.is_empty() {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                if by_vars.is_empty() {
                    RowGroups::from_single(sample_rows)
                } else {
                    let by_idx = resolve_col_indices(ds, &by_vars);
                    ds.group_rows_sorted_with_threads(&by_idx, &sample_rows, threads)
                }
            }
            RowSelection::Mask(mask) => {
                let sample_rows: Vec<usize> = (0..n_obs).filter(|&row| mask[row]).collect();
                if sample_rows.is_empty() {
                    return Err(SessionError::runtime(2000, "no observations"));
                }
                if by_vars.is_empty() {
                    RowGroups::from_single(sample_rows)
                } else {
                    let by_idx = resolve_col_indices(ds, &by_vars);
                    ds.group_rows_sorted_with_threads(&by_idx, &sample_rows, threads)
                }
            }
        };
        (None, groups)
    } else {
        let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
        let weights_buf = match &weight {
            Some(spec) => Some(weights_of_rows(session, spec, &mut mask)?),
            None => None,
        };
        let ds = session.dataset();
        if casewise {
            let sources: Vec<&ColumnData> = items
                .iter()
                .map(|item| ds.variable(&item.source).expect("resolved").data())
                .collect();
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep && sources.iter().any(|col| cell_is_missing_at(col, row)) {
                    *keep = false;
                }
            }
        }
        let sample_rows: Vec<usize> = (0..n_obs).filter(|&row| mask[row]).collect();
        if sample_rows.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        let groups = if by_vars.is_empty() {
            RowGroups::from_single(sample_rows)
        } else {
            let by_idx = resolve_col_indices(ds, &by_vars);
            ds.group_rows_sorted_with_threads(&by_idx, &sample_rows, threads)
        };
        (weights_buf, groups)
    };
    let ds = session.dataset();
    let weights = weights_buf.as_deref();
    let n_groups = groups.len();
    let first_rows: Vec<Option<usize>> = (0..n_groups).map(|g| Some(groups.first_row(g))).collect();

    let mut vars: Vec<StataVariable> = ds
        .variables()
        .iter()
        .filter(|v| by_set.contains(v.name.as_str()))
        .map(|v| var_like(v, gather_column(v.data(), &first_rows)))
        .collect();
    #[cfg(not(target_arch = "wasm32"))]
    let use_par_collapse = threads > 1
        && crate::parallel::is_worth_threads(
            groups.total_rows(),
            crate::parallel::PARALLEL_COLLAPSE_THRESHOLD,
        );
    #[cfg(target_arch = "wasm32")]
    let use_par_collapse = false;

    let item_sources: Vec<(&CollapseItem, &StataVariable)> = items
        .iter()
        .map(|item| (item, ds.variable(&item.source).expect("resolved source")))
        .collect();
    let build_item_var = |item: &CollapseItem,
                          source: &StataVariable,
                          par_groups: bool|
     -> Result<StataVariable, SessionError> {
        let col = source.data();
        let data = if item.stat.picks_row() {
            let pick_group = |group: &[usize]| -> Option<usize> {
                let nonmissing = || {
                    group
                        .iter()
                        .copied()
                        .filter(|&r| !cell_is_missing_at(col, r))
                };
                match item.stat {
                    Stat::First => group.first().copied(),
                    Stat::Last => group.last().copied(),
                    Stat::FirstNm => nonmissing().next().or_else(|| group.first().copied()),
                    Stat::LastNm => nonmissing().next_back().or_else(|| group.last().copied()),
                    Stat::Min => nonmissing()
                        .min_by(|&a, &b| col.cmp_rows(a, b))
                        .or_else(|| group.iter().copied().min_by(|&a, &b| col.cmp_rows(a, b))),
                    Stat::Max => nonmissing()
                        .max_by(|&a, &b| col.cmp_rows(a, b))
                        .or_else(|| group.iter().copied().max_by(|&a, &b| col.cmp_rows(a, b))),
                    _ => unreachable!("only row-picking statistics enter picks_row()"),
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            let picks: Vec<Option<usize>> = if par_groups && n_groups > 1 {
                use rayon::prelude::*;
                groups.par_iter().map(pick_group).collect()
            } else {
                groups.iter().map(pick_group).collect()
            };
            #[cfg(target_arch = "wasm32")]
            let picks: Vec<Option<usize>> = {
                let _ = par_groups;
                groups.iter().map(pick_group).collect()
            };
            gather_column(col, &picks)
        } else {
            let ty = item.stat.result_type(source.storage_type(), kind);
            let mut out = ColumnData::empty_of_type(ty, n_groups);
            let finite_f64 = col.as_finite_f64_slice();
            if item.stat == Stat::Percent {
                let group_weight_sum = |group: &[usize]| -> f64 {
                    match (weights, finite_f64) {
                        (None, Some(_)) => group.len() as f64,
                        (None, None) => group
                            .iter()
                            .filter(|&&r| col.get_num(r).and_then(StataNum::finite).is_some())
                            .count() as f64,
                        (Some(ws), Some(_)) => group.iter().map(|&r| ws[r]).sum(),
                        (Some(ws), None) => group
                            .iter()
                            .filter_map(|&r| {
                                col.get_num(r).and_then(StataNum::finite).map(|_| ws[r])
                            })
                            .sum(),
                    }
                };
                #[cfg(not(target_arch = "wasm32"))]
                let parts: Vec<f64> = if par_groups && n_groups > 1 {
                    use rayon::prelude::*;
                    groups.par_iter().map(group_weight_sum).collect()
                } else {
                    groups.iter().map(group_weight_sum).collect()
                };
                #[cfg(target_arch = "wasm32")]
                let parts: Vec<f64> = groups.iter().map(group_weight_sum).collect();
                // Use identical group-subtotal denominator ordering across all processor counts
                // so `collapse (percent)` is bit-for-bit identical for `threads == 1` and `> 1`.
                let total: f64 = parts.iter().sum();
                for (gi, part) in parts.into_iter().enumerate() {
                    let stat_value = (total > 0.0).then(|| 100.0 * part / total);
                    let value = stat_value.map_or(
                        StataNum::Missing(crate::session::StataMissing::Dot),
                        StataNum::from_f64,
                    );
                    out.set_value(gi, StataValue::Numeric(value))?;
                }
            } else {
                let eval_group = |group: &[usize]| -> Option<f64> {
                    eval_collapse_numeric_group(item.stat, col, finite_f64, group, weights, kind)
                };
                #[cfg(not(target_arch = "wasm32"))]
                let stat_vals: Vec<Option<f64>> = if par_groups && n_groups > 1 {
                    use rayon::prelude::*;
                    groups.par_iter().map(eval_group).collect()
                } else {
                    groups.iter().map(eval_group).collect()
                };
                #[cfg(target_arch = "wasm32")]
                let stat_vals: Vec<Option<f64>> = groups.iter().map(eval_group).collect();
                for (gi, stat_value) in stat_vals.into_iter().enumerate() {
                    let value = stat_value.map_or(
                        StataNum::Missing(crate::session::StataMissing::Dot),
                        StataNum::from_f64,
                    );
                    out.set_value(gi, StataValue::Numeric(value))?;
                }
            }
            out
        };
        let mut var = StataVariable::with_metadata(
            item.target.clone(),
            None,
            source.display_format.clone(),
            None,
            data,
        );
        let raw_label =
            crate::byte_text::text_to_bytes(&format!("({}) {}", item.stat.label(), item.source))
                .into_owned();
        var.set_label_bytes(Some(raw_label));
        Ok(var)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let ran_par_collapse = if use_par_collapse {
        use rayon::prelude::*;
        if let Some(built) = crate::parallel::try_run_in_pool(threads, || {
            item_sources
                .par_iter()
                .map(|&(item, source)| build_item_var(item, source, true))
                .collect::<Vec<Result<StataVariable, SessionError>>>()
        }) {
            for res in built {
                vars.push(res?);
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_par_collapse = {
        let _ = use_par_collapse;
        false
    };
    if !ran_par_collapse {
        for &(item, source) in &item_sources {
            vars.push(build_item_var(item, source, false)?);
        }
    }

    // Black-box Stata 19.5: `collapse` without `by()` drops `_dta[*]` characteristics and the
    // dataset label and leaves `c(changed) == 0`; `collapse ..., by(...)` keeps `_dta[*]`,
    // `by`-variable characteristics, and the dataset label and marks the dataset dirty.
    let mut chars = Characteristics::default();
    if !by_vars.is_empty() {
        chars = ds.shared_characteristics();
        chars.keep_targets(|target| target == CHAR_TARGET_DTA || by_set.contains(target));
    }
    // Black-box Stata 19.5: a panel or time variable that a statistic reads is no longer declared, even
    // if a result has its name. `xtset` then names a temporary variable.
    let lost: Vec<&str> = [CHAR_TS_PANEL, CHAR_TS_VAR]
        .into_iter()
        .filter(|&key| {
            let declared = ds.characteristic(CHAR_TARGET_DTA, key);
            !by_vars.is_empty() && items.iter().any(|item| declared == Some(&item.source))
        })
        .collect();
    let mut collapsed = Assembly {
        n_obs: n_groups,
        vars,
        // Stata keeps the dataset label only when collapsing by() groups.
        label: if by_vars.is_empty() {
            None
        } else {
            ds.dataset_label_raw_bytes().map(<[u8]>::to_vec)
        },
        value_labels: ds.shared_value_labels(),
        chars,
        sort_keys: by_vars.clone(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    if by_vars.is_empty() {
        collapsed.mark_clean();
    }
    for key in lost {
        let name = session.allocate_tempvar();
        collapsed.set_characteristic(CHAR_TARGET_DTA, key, name);
    }
    session.set_dataset(collapsed);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// reshape
// ---------------------------------------------------------------------------------------------

/// One `reshape` stub: `inc` or `inc@r` (prefix, suffix, optional `atwl` replacement for `@`).
struct Stub {
    raw: String,
    prefix: String,
    suffix: String,
    atwl: String,
}

impl Stub {
    fn parse(raw: &str) -> Result<Self, SessionError> {
        Self::parse_with_atwl(raw, "")
    }

    fn parse_with_atwl(raw: &str, atwl: &str) -> Result<Self, SessionError> {
        let (prefix, suffix) = match raw.split_once('@') {
            Some((p, s)) if !s.contains('@') => (p, s),
            Some(_) => {
                return Err(SessionError::syntax(format!(
                    "{raw}: at most one @ allowed"
                )));
            }
            None => (raw, ""),
        };
        Ok(Self {
            raw: raw.to_string(),
            prefix: prefix.to_string(),
            suffix: suffix.to_string(),
            atwl: atwl.to_string(),
        })
    }

    fn long_name(&self) -> String {
        // Black-box Stata 19.5: a stub without an explicit `@` has an implicit trailing `@`, so
        // `reshape xij inc, atwl(_)` names the long variable `inc_` while `_dta[ReS_Xij]` keeps
        // `"inc"` and `wide_name` restores `inc1`, `inc2`, ...
        format!("{}{}{}", self.prefix, self.atwl, self.suffix)
    }

    fn wide_name(&self, j: &JValue) -> String {
        format!("{}{}{}", self.prefix, j.text(), self.suffix)
    }

    fn wide_name_with_text(&self, j_text: &str) -> String {
        format!("{}{}{}", self.prefix, j_text, self.suffix)
    }
}

/// A `j` value: integer (numeric `j`) or string (`string` option).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum JValue {
    Num(i64),
    Str(String),
}

impl JValue {
    fn text(&self) -> String {
        match self {
            Self::Num(v) => v.to_string(),
            Self::Str(s) => s.clone(),
        }
    }
}

struct ReshapeArgs {
    stubs: Vec<Stub>,
    /// Raw stub text before splitting, used by direct `reshape wide <varlist>, ...` to expand
    /// wildcards (`*`, `?`, `~`), dash ranges (`a-b`), and grouping parentheses.
    raw_stubs_text: String,
    /// `true` when loaded from `_dta[ReS_*]` characteristics by bare `reshape long` / `wide`
    /// (black-box Stata 19.5: stepwise `reshape xij` + bare `reshape wide` does not expand
    /// wildcards).
    from_chars: bool,
    i_raw: Option<String>,
    j_name: Option<String>,
    string: bool,
    /// Explicit `j(varname values)` value list, unquoted, in the order given.
    j_list: Option<Vec<String>>,
    /// Unexpanded raw `j(var values)` tokens deferred from `parse_reshape_args` so `ReS_i` is
    /// stamped before `expand_reshape_j_values` rejects invalid ranges (matching Stata 19.5).
    j_raw_tokens: Option<Vec<String>>,
    /// Legacy v.1 mode (`reshape groups`/`vars`/`cons`): drops variables outside `cons`/`j`/`vars`
    /// and preserves `_dta[ReS_ver] = "v.1"`.
    legacy_v1: bool,
    /// Replacement string for `@` in long variable names (`reshape xij ..., atwl(chars)`).
    atwl: String,
    /// Optional explicit invariant variable whitelist from `reshape xi` (`_dta[Res_Xi]`).
    /// When `Some`, bare `reshape long`/`wide` validates these variables exist and drops any
    /// non-`i`/non-`j`/non-`xij` variables not listed here, persisting `_dta[Res_Xi]`.
    xi_vars: Option<Vec<String>>,
    /// The algorithm named by option `favor()`.
    favor: Option<&'static str>,
}

/// A single explicit or auto-discovered `j` slot pairing its typed [`JValue`] with its raw
/// surface spelling (preserving leading zeros and duplicates under `favor memory`, e.g.
/// `j(t 01 1 2)` -> `[(1, "01"), (1, "1"), (2, "2")]`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct JSlot {
    value: JValue,
    text: String,
}

impl ReshapeArgs {
    /// A value list is numeric only when every value is an integer (black-box: `j(t a b)` or
    /// `j(t 1/3 7)` silently make `t` a string variable).
    fn list_is_string(&self) -> bool {
        self.string
            || self
                .j_list
                .as_ref()
                .is_some_and(|list| list.iter().any(|v| v.parse::<i64>().is_err()))
    }

    /// The listed `j` values as sorted, deduplicated [`JValue`]s.
    fn listed_values(&self) -> Option<Vec<JValue>> {
        let string = self.list_is_string();
        let list = self.j_list.as_ref()?;
        let set: BTreeSet<JValue> = list
            .iter()
            .map(|v| match v.parse::<i64>() {
                Ok(n) if !string => JValue::Num(n),
                _ => JValue::Str(v.clone()),
            })
            .collect();
        Some(set.into_iter().collect())
    }

    /// The listed `j` slots for `favor memory` (exact user-listed order, preserving each token's
    /// raw spelling and duplicates) or `favor speed` (sorted by [`JValue`], deduplicated,
    /// canonical).
    fn listed_slots(&self, favor_memory: bool) -> Option<Vec<JSlot>> {
        let string = self.list_is_string();
        let list = self.j_list.as_ref()?;
        if favor_memory {
            Some(
                list.iter()
                    .map(|tok| match tok.parse::<i64>() {
                        Ok(n) if !string => JSlot {
                            value: JValue::Num(n),
                            text: tok.clone(),
                        },
                        _ => JSlot {
                            value: JValue::Str(tok.clone()),
                            text: tok.clone(),
                        },
                    })
                    .collect(),
            )
        } else {
            Some(
                self.listed_values()?
                    .into_iter()
                    .map(|value| {
                        let text = value.text();
                        JSlot { value, text }
                    })
                    .collect(),
            )
        }
    }

    /// Whether explicit `j(var values)` contains duplicate values (including mixed spellings
    /// such as `01 1` that resolve to the same integer).
    fn has_duplicate_listed_values(&self) -> bool {
        let Some(raw) = self.j_list.as_ref() else {
            return false;
        };
        let Some(dedup) = self.listed_values() else {
            return false;
        };
        raw.len() != dedup.len()
    }
}

/// Split `reshape`'s `main, options` tail, falling back to splitting at the first comma outside
/// quotes when `split_options` saw no comma only because `main` contained an unclosed `(` (e.g.
/// `reshape wide z9 (b1, i(id) j(t)` — black-box Stata 19.5 still parses `, i(id) j(t)` and
/// stamps `_dta[ReS_Xij] = "z9 (b1"`).
fn split_reshape_options(tail: &str) -> (&str, &str) {
    let (main, opts_raw) = split_options(tail);
    if !opts_raw.is_empty() {
        return (main, opts_raw);
    }
    let bytes = tail.as_bytes();
    let mut in_dq = false;
    let mut compound_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_dq && bytes[i] == b'`' && i + 1 < bytes.len() && bytes[i + 1] == b'"' {
            compound_depth += 1;
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i] == b'"' && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
            compound_depth -= 1;
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_dq = !in_dq;
            i += 1;
            continue;
        }
        if !in_dq && compound_depth == 0 {
            match bytes[i] {
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b',' if paren_depth > 0 => {
                    return (&tail[..i], tail[i + 1..].trim());
                }
                _ => {}
            }
        }
        i += 1;
    }
    (main, opts_raw)
}

fn parse_reshape_args(tail: &str) -> Result<ReshapeArgs, SessionError> {
    let (main, opts_raw) = split_reshape_options(tail);
    let raw_stubs_text = main
        .trim_matches(|c: char| c.is_ascii_whitespace())
        .to_string();
    let stubs: Vec<Stub> = raw_stubs_text
        .split(|c: char| c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .map(Stub::parse)
        .collect::<Result<_, _>>()?;
    let mut args = ReshapeArgs {
        stubs,
        raw_stubs_text,
        from_chars: false,
        i_raw: None,
        j_name: None,
        string: false,
        j_list: None,
        j_raw_tokens: None,
        legacy_v1: false,
        atwl: String::new(),
        xi_vars: None,
        favor: None,
    };
    let opts = parse_options(opts_raw)?;
    if opts.iter().filter(|opt| opt.name == "favor").count() > 1 {
        return Err(SessionError::option_not_allowed("favor"));
    }
    for opt in opts {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            ("i", Some(arg)) => args.i_raw = Some(arg.to_string()),
            ("j", Some(arg)) => {
                let words = split_quoted_tokens(arg)?;
                let name = words
                    .first()
                    .ok_or_else(|| SessionError::syntax("j() requires a variable name"))?;
                if words.len() > 1 {
                    args.j_raw_tokens = Some(words[1..].to_vec());
                }
                args.j_name = Some(name.clone());
            }
            (name, None) if opt_is(name, "string", 3) => args.string = true,
            ("favor", Some(arg)) => {
                args.favor = match unquote_stata_string(arg)?.trim() {
                    "" => None,
                    "memory" => Some("memory"),
                    "speed" => Some("speed"),
                    other if other.contains(' ') => {
                        return Err(SessionError::runtime(103, "option favor() invalid"));
                    }
                    _ => return Err(SessionError::syntax("option favor() invalid")),
                }
            }
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    if args.stubs.is_empty() {
        return Err(SessionError::syntax("reshape: stub list required"));
    }
    Ok(args)
}

/// Read stored `_dta[ReS_*]` characteristics for bare `reshape long` / `reshape wide`.
fn load_reshape_args_from_chars(session: &StataSession) -> Result<ReshapeArgs, SessionError> {
    let ds = session.dataset();
    let get = |k: &str| {
        ds.characteristic(CHAR_TARGET_DTA, k)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let Some(i_raw) = get("ReS_i") else {
        return Err(SessionError::runtime(111, "reshape i not defined"));
    };
    let Some(j_name) = get("ReS_j") else {
        return Err(SessionError::runtime(111, "reshape j not defined"));
    };
    let Some(xij_raw) = get("ReS_Xij") else {
        return Err(SessionError::runtime(111, "reshape xij not defined"));
    };
    let atwl = get("ReS_atwl").unwrap_or_default();
    let stubs: Vec<Stub> = xij_raw
        .split_whitespace()
        .map(|s| Stub::parse_with_atwl(s, &atwl))
        .collect::<Result<_, _>>()?;
    if stubs.is_empty() {
        return Err(SessionError::runtime(111, "reshape xij not defined"));
    }
    let j_list =
        get("ReS_jv").map(|s| s.split_whitespace().map(str::to_string).collect::<Vec<_>>());
    let string = match get("ReS_str").as_deref() {
        Some("1") => true,
        Some("0") => false,
        // Black-box Stata 19.5: another value matters only where the data are long.
        _ if session.dataset().variable(&j_name).is_none() => false,
        Some(other) => match other.parse::<f64>() {
            Ok(0.0) => false,
            Ok(_) => return Err(SessionError::type_mismatch("type mismatch")),
            Err(_) => return Err(SessionError::runtime(111, format!("{other} not found"))),
        },
        None => return Err(SessionError::syntax("invalid syntax")),
    };
    let legacy_v1 = get("ReS_ver").is_some_and(|s| s == "v.1");
    let xi_vars =
        get("Res_Xi").map(|s| s.split_whitespace().map(str::to_string).collect::<Vec<_>>());
    Ok(ReshapeArgs {
        stubs,
        raw_stubs_text: xij_raw,
        from_chars: true,
        i_raw: Some(i_raw),
        j_name: Some(j_name),
        string,
        j_list,
        j_raw_tokens: None,
        legacy_v1,
        atwl,
        xi_vars,
        favor: None,
    })
}

/// Expand `j()` / `reshape j` / `reshape groups` value tokens using Stata's `-` range-operator
/// tokenization (black-box Stata 19.5):
/// - Every `-` inside a token is split into its own `"-"` token (`80-82` -> `["80", "-", "82"]`,
///   `-2` -> `["-", "2"]`, `-2 -1` -> `["-", "2", "-", "1"]`, `a-b` -> `["a", "-", "b"]`).
/// - Whenever a token is followed by `"-"` (`lhs - rhs`), both operands must be nonnegative
///   integers (`r(7)` otherwise, including `a-b`, `1-a`, `a-1`, `1-`), and `lo <= hi` (`r(198)`
///   on descending ranges such as `3-1` or `2 - 1` inside `-2 -1`).
fn expand_reshape_j_values(tokens: &[String]) -> Result<Vec<String>, SessionError> {
    let mut flat: Vec<String> = Vec::new();
    for raw in tokens {
        let tok = unquote_stata_string(raw)?;
        let mut start = 0usize;
        for (idx, ch) in tok.char_indices() {
            if ch == '-' {
                if idx > start {
                    flat.push(tok[start..idx].to_string());
                }
                flat.push("-".to_string());
                start = idx + 1;
            }
        }
        if start < tok.len() {
            flat.push(tok[start..].to_string());
        }
    }
    let mut out = Vec::new();
    let mut k = 0usize;
    while k < flat.len() {
        if k + 1 < flat.len() && flat[k + 1] == "-" {
            let lhs = &flat[k];
            let Some(rhs) = flat.get(k + 2) else {
                return Err(SessionError::runtime(
                    7,
                    format!("'{lhs}' found where integer expected"),
                ));
            };
            if lhs.is_empty() || !lhs.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SessionError::runtime(
                    7,
                    format!("'{lhs}' found where integer expected"),
                ));
            }
            if rhs.is_empty() || !rhs.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SessionError::runtime(
                    7,
                    format!("'{rhs}' found where integer expected"),
                ));
            }
            let lo = lhs.parse::<u64>().map_err(|_| {
                SessionError::runtime(7, format!("'{lhs}' found where integer expected"))
            })?;
            let hi = rhs.parse::<u64>().map_err(|_| {
                SessionError::runtime(7, format!("'{rhs}' found where integer expected"))
            })?;
            if lo >= hi || hi - lo > 100_000 {
                return Err(SessionError::syntax(format!("invalid range `{lo}-{hi}`")));
            }
            // Black-box Stata 19.5: strictly ascending `lo < hi` preserves leading zeros on `lhs`
            // (e.g. `01-03` -> `"01 2 3"`).
            out.push(lhs.clone());
            for v in (lo + 1)..=hi {
                out.push(v.to_string());
            }
            k += 3;
        } else {
            out.push(flat[k].clone());
            k += 1;
        }
    }
    Ok(out)
}

fn is_reshape_meta_char(name: &str) -> bool {
    // Black-box Stata 19.5: `_dta[ReS_favor]` survives `reshape clear`, `reshape long`, and
    // `reshape wide`.
    (name.starts_with("ReS_") && name != "ReS_favor") || name == "Res_Xi"
}

/// Whether `reshape` uses the pre-Stata-19 (`favor memory`) algorithm vs Stata 19's `favor speed`
/// algorithm. Explicit `_dta[ReS_favor]` overrides `c(userversion)`; otherwise `c(userversion) < 19`
/// or `c(version) <= 10` selects `favor memory`.
fn reshape_uses_favor_memory(session: &StataSession) -> bool {
    match session
        .dataset()
        .characteristic(CHAR_TARGET_DTA, "ReS_favor")
        .map(str::trim)
    {
        Some("memory") => true,
        Some("speed") => false,
        _ => session.user_version_num() < 19.0 || session.version_num() <= 10.0,
    }
}

/// Keeps the choice of option `favor()` as `reshape favor` does, and returns whether the algorithm is
/// `favor memory`. Black-box Stata 19.5: it is kept along with `_dta[ReS_j]`, whatever fails later.
fn keep_favor(session: &mut StataSession, favor: Option<&str>) -> bool {
    if let Some(favor) = favor {
        write_partial_reshape_chars(session, &[("ReS_favor", favor.to_string())], false);
    }
    reshape_uses_favor_memory(session)
}

/// Resolve a single variable token that may contain Stata's `~` single-variable wildcard (works
/// even under `set varabbrev off`), else exact / prefix-abbreviated match via
/// [`abbreviated_variable_index`].
fn resolve_reshape_wide_single_var(
    dataset: &StataDataset,
    tok: &str,
) -> Result<usize, SessionError> {
    if tok.contains('~') {
        let pat = tok.replace('~', "*");
        let mut found: Option<usize> = None;
        for (idx, var) in dataset.variables().iter().enumerate() {
            if crate::commands::wildcard_match(&pat, &var.name) {
                if found.is_some() {
                    return Err(SessionError::runtime(
                        111,
                        format!("{tok} ambiguous abbreviation"),
                    ));
                }
                found = Some(idx);
            }
        }
        let Some(idx) = found else {
            return Err(SessionError::runtime(
                111,
                format!("variable {tok} not found"),
            ));
        };
        if tok.contains('*') || tok.contains('?') {
            return Err(SessionError::runtime(101, format!("{tok} invalid name")));
        }
        return Ok(idx);
    }
    abbreviated_variable_index(dataset, tok)
}

/// Split a direct `reshape wide` stub varlist into top-level (`in_paren == false`) and
/// single-level `(...)` (`in_paren == true`) segments without merging dashes across parenthesis
/// boundaries (matching Stata 19.5: `(a1 - b1)`, `(a1)b1`, `(a1)(b1)`, and `a1 ()` are valid,
/// whereas `a1(b1)`, `a1-(b1)`, `((a1))`, `(a1`, and stray `)` fail Pass 1 and are classified by
/// `classify_reshape_wide_varlist_error`).
fn split_reshape_wide_paren_segments(raw: &str) -> Result<Vec<(String, bool)>, ()> {
    let mut segments: Vec<(String, bool)> = Vec::new();
    let mut cur = String::new();
    let mut in_paren = false;
    let mut prev_char: Option<char> = None;
    for ch in raw.chars() {
        match ch {
            '(' => {
                if in_paren || prev_char.is_some_and(|c| !c.is_ascii_whitespace() && c != ')') {
                    return Err(());
                }
                if !cur.trim().is_empty() {
                    segments.push((std::mem::take(&mut cur), false));
                } else {
                    cur.clear();
                }
                in_paren = true;
            }
            ')' => {
                if !in_paren {
                    return Err(());
                }
                if !cur.trim().is_empty() {
                    segments.push((std::mem::take(&mut cur), true));
                } else {
                    cur.clear();
                }
                in_paren = false;
            }
            _ => cur.push(ch),
        }
        prev_char = Some(ch);
    }
    if in_paren {
        return Err(());
    }
    if !cur.trim().is_empty() {
        segments.push((cur, false));
    }
    Ok(segments)
}

/// Join whitespace around `-` inside a single varlist segment ONLY when both the left-hand and
/// right-hand tokens exist inside that segment (so `a1 - b1`, `a1- b1`, `a1 -b1` join to `a1-b1`,
/// while trailing `a1 - ` or leading ` - b1` stays separate and fails Pass 1 cleanly).
fn tokenize_reshape_wide_segment(
    seg: &str,
    favor_memory: bool,
    is_last_top_level: bool,
) -> Result<Vec<String>, SessionError> {
    let raw_tokens: Vec<&str> = seg.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut idx = 0usize;
    while idx < raw_tokens.len() {
        let tok = raw_tokens[idx];
        if tok == "-" {
            let Some(prev) = out.last_mut() else {
                return Err(SessionError::syntax("invalid varlist"));
            };
            let Some(&next) = raw_tokens.get(idx + 1) else {
                return Err(if favor_memory && is_last_top_level {
                    SessionError::runtime(111, "invalid varlist")
                } else {
                    SessionError::syntax("invalid varlist")
                });
            };
            if prev.contains('-') || next.starts_with('-') {
                return Err(SessionError::syntax("invalid varlist"));
            }
            prev.push('-');
            prev.push_str(next);
            idx += 2;
        } else if tok.ends_with('-') && tok.len() > 1 {
            if tok[..tok.len() - 1].contains('-') {
                return Err(SessionError::syntax("invalid varlist"));
            }
            let Some(&next) = raw_tokens.get(idx + 1) else {
                return Err(if favor_memory && is_last_top_level {
                    SessionError::runtime(111, format!("variable {tok} not found"))
                } else {
                    SessionError::syntax("invalid varlist")
                });
            };
            if next.starts_with('-') {
                return Err(SessionError::syntax("invalid varlist"));
            }
            out.push(format!("{tok}{next}"));
            idx += 2;
        } else if tok.starts_with('-') && tok.len() > 1 {
            let Some(prev) = out.last_mut() else {
                return Err(SessionError::syntax("invalid varlist"));
            };
            if prev.contains('-') || tok[1..].contains('-') {
                return Err(SessionError::syntax("invalid varlist"));
            }
            prev.push_str(tok);
            idx += 1;
        } else {
            out.push(tok.to_string());
            idx += 1;
        }
    }
    Ok(out)
}

/// Whether `ident` is a Stata storage-type keyword (`byte`, `int`, `long`, `float`, `double`,
/// `strL`, or `str1`..`str2045` including leading-zero spellings `str01`..`str02045`) or `using` —
/// rejected in `reshape wide` varlists with `r(101)` (always under `favor memory`, or when
/// uniquely abbreviating a variable under `favor speed`).
fn is_reshape_type_or_using_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "byte" | "int" | "long" | "float" | "double" | "strL" | "using"
    ) || ident.strip_prefix("str").is_some_and(|digits| {
        !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && digits
                .parse::<u16>()
                .is_ok_and(|w| (1..=crate::dataset::MAX_FIXED_STR_WIDTH).contains(&w))
    })
}

/// Whether `ident` is a keyword that `reshape wide` rejects rather than expanding as a variable
/// prefix abbreviation (`byte`..`str2045`, `using`, `in`, `with`, `if`). System names (`_b`,
/// `_cons`, `_n`, `_N`, `_pi`, `_pred`, `_rc`) and `str2046+` behave as ordinary variable names
/// in `reshape wide` (abbreviating `<name>_a` in direct varlists).
fn is_reshape_wide_forbidden_keyword(ident: &str) -> bool {
    is_reshape_type_or_using_keyword(ident) || matches!(ident, "if" | "in" | "with")
}

/// Classify a forbidden Stata keyword (`is_reshape_wide_forbidden_keyword`) appearing as a
/// `reshape wide` stub name (black-box Stata 19.5):
/// - Type keywords (`byte`..`str2045`) and `using`: `r(101)` under `favor memory`; under
///   `favor speed`, `r(101)` when uniquely abbreviating a variable else `r(111)`.
/// - `in` and `with`: `r(198)` under `favor memory`; under `favor speed`, `r(198)` when uniquely
///   abbreviating a variable else `r(111)`.
/// - `if`: `r(198)` when uniquely abbreviating a variable else `r(111)` (and deferred past
///   constancy `r(9)` under `favor memory` by the caller).
fn classify_reserved_reshape_stub(
    dataset: &StataDataset,
    ident: &str,
    favor_memory: bool,
) -> Option<SessionError> {
    if is_reshape_type_or_using_keyword(ident) {
        if favor_memory || abbreviated_variable_index(dataset, ident).is_ok() {
            return Some(SessionError::runtime(101, format!("{ident} invalid name")));
        }
        return Some(SessionError::runtime(
            111,
            format!("variable {ident} not found"),
        ));
    }
    if matches!(ident, "in" | "with") {
        if favor_memory || abbreviated_variable_index(dataset, ident).is_ok() {
            return Some(SessionError::syntax(format!("{ident} invalid name")));
        }
        return Some(SessionError::runtime(
            111,
            format!("variable {ident} not found"),
        ));
    }
    if ident == "if" {
        return Some(if abbreviated_variable_index(dataset, ident).is_ok() {
            SessionError::syntax(format!("{ident} invalid name"))
        } else {
            SessionError::runtime(111, format!("variable {ident} not found"))
        });
    }
    None
}

/// Pass-2 black-box error classifier for direct `reshape wide <varlist>` (and `@`/stepwise stub
/// lists): scans whitespace-delimited tokens left-to-right (respecting `set varabbrev`), returning
/// `Some(err)` on the first token-level syntax/lookup error or `None` if every token is a valid
/// identifier or unique variable abbreviation.
fn classify_reshape_wide_varlist_error_opt(
    dataset: &StataDataset,
    raw: &str,
) -> Option<SessionError> {
    for tok in raw
        .split(|c: char| c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
    {
        let mut ident_end = 0usize;
        for (byte_idx, ch) in tok.char_indices() {
            let valid = if byte_idx == 0 {
                ch.is_ascii_alphabetic() || ch == '_' || (!ch.is_ascii() && ch.is_alphabetic())
            } else {
                ch.is_ascii_alphanumeric() || ch == '_' || !ch.is_ascii()
            };
            if valid {
                ident_end = byte_idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if ident_end == 0 {
            return Some(SessionError::syntax(format!("invalid varlist `{tok}`")));
        }
        let ident = &tok[..ident_end];
        let tail = &tok[ident_end..];
        if ident.chars().count() > 32 {
            return Some(SessionError::syntax(format!("{ident} invalid name")));
        }
        if tail.is_empty() {
            if is_reshape_wide_forbidden_keyword(ident) {
                return classify_reserved_reshape_stub(dataset, ident, false);
            }
            if !crate::commands::is_valid_stata_name_syntax(ident) {
                return Some(SessionError::syntax(format!("{ident} invalid name")));
            }
            if let Err(err) = abbreviated_variable_index(dataset, ident) {
                return Some(err);
            }
        } else if matches!(tail.chars().next(), Some('*' | '?' | '~' | '-' | '(' | ')')) {
            if let Err(err) = abbreviated_variable_index(dataset, ident) {
                return Some(err);
            }
            return Some(SessionError::runtime(
                101,
                format!("invalid varlist `{tok}`"),
            ));
        } else {
            return Some(SessionError::syntax(format!("{tok} invalid name")));
        }
    }
    None
}

fn classify_reshape_wide_varlist_error(dataset: &StataDataset, raw: &str) -> SessionError {
    classify_reshape_wide_varlist_error_opt(dataset, raw)
        .unwrap_or_else(|| SessionError::syntax(format!("invalid varlist `{}`", raw.trim())))
}

/// Classify an identifier immediately followed by `(` under `favor memory` (`if(bar)` -> `r(111)`,
/// `if(a1)` -> `r(198)`, `in(...)`/`with(...)` -> `r(198)`, any other `ident(...)` -> `r(101)`).
fn classify_ident_lparen_mem(dataset: &StataDataset, ident: &str, tail: &str) -> SessionError {
    if ident.chars().count() > 32 {
        return SessionError::syntax(format!("{ident} invalid name"));
    }
    if matches!(ident, "in" | "with") {
        return SessionError::syntax(format!("invalid varlist `{ident}{tail}`"));
    }
    if ident == "if" {
        if let Some(after_open) = tail.strip_prefix('(') {
            let inner = after_open
                .split_once(')')
                .map_or(after_open, |(inside, _)| inside)
                .trim();
            if !inner.is_empty()
                && crate::commands::is_valid_stata_name_syntax(inner)
                && abbreviated_variable_index(dataset, inner).is_err()
            {
                return SessionError::runtime(111, format!("variable {inner} not found"));
            }
        }
        return SessionError::syntax(format!("invalid varlist `{ident}{tail}`"));
    }
    SessionError::runtime(101, format!("invalid varlist `{ident}{tail}`"))
}

/// Whether `name` contains a factor/time-series `.` under `favor memory` (`r(101)`):
/// `.a1`, `(.a1)`, and `(a1).b` are `r(198)`, whereas `a.b`, `1.a1`, `(a.b)`, `((a.b))`,
/// `(.a.b)`, `((.a1))`, `a.`, `..a`, and `a1).b` are `r(101)`.
fn has_factor_dot_mem(name: &str) -> bool {
    if name.starts_with('(') {
        if let Some(close_idx) = name.find(')')
            && !name[1..close_idx].contains('(')
            && !name[1..close_idx].contains('.')
        {
            // Closed parenthesized group `(a1)` followed by `.b` -> `r(198)`, not `r(101)`.
            return false;
        }
        if name.as_bytes().get(1) == Some(&b'.') && !name[2..].contains('.') {
            // Single leading `(` immediately followed by leading `.` (`(.a1)`) -> `r(198)`.
            return false;
        }
    }
    name.as_bytes()
        .get(1..)
        .is_some_and(|rest| rest.contains(&b'.'))
}

/// Validate a paren-free top-level prefix segment under `favor memory` (used by
/// [`classify_reshape_wide_paren_error_mem`] before a delimiter so wildcards, dash ranges, and
/// closed paren groups expand left-to-right just like Stata's `unab`).
fn validate_wide_prefix_chunk_mem(
    dataset: &StataDataset,
    chunk: &str,
    is_last_top_level: bool,
) -> Result<(), SessionError> {
    let tokens = tokenize_reshape_wide_segment(chunk, true, is_last_top_level)?;
    let vars = dataset.variables();
    for tok in tokens {
        if tok == "_all" || tok == "*" {
            continue;
        }
        if let Some((start_name, end_name)) = tok.split_once('-') {
            if start_name.is_empty()
                || end_name.is_empty()
                || end_name.contains('-')
                || start_name.contains('*')
                || start_name.contains('?')
                || end_name.contains('*')
                || end_name.contains('?')
            {
                return Err(SessionError::syntax(format!("invalid varlist `{tok}`")));
            }
            let s_idx = resolve_reshape_wide_single_var(dataset, start_name)?;
            let e_idx = resolve_reshape_wide_single_var(dataset, end_name)?;
            if s_idx > e_idx {
                return Err(SessionError::runtime(
                    111,
                    format!("variables out of order in `{tok}`"),
                ));
            }
            continue;
        }
        if tok.contains('~') {
            let _ = resolve_reshape_wide_single_var(dataset, &tok)?;
            continue;
        }
        if tok.contains('*') || tok.contains('?') {
            if !vars
                .iter()
                .any(|v| crate::commands::wildcard_match(&tok, &v.name))
            {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {tok} not found"),
                ));
            }
            continue;
        }
        if is_reshape_wide_forbidden_keyword(&tok) {
            if let Some(err) = classify_reserved_reshape_stub(dataset, &tok, true) {
                return Err(err);
            }
            return Err(SessionError::syntax(format!("{tok} invalid name")));
        }
        if !crate::commands::is_valid_stata_name_syntax(&tok) {
            return Err(if has_factor_dot_mem(&tok) {
                SessionError::runtime(101, format!("{tok} invalid name"))
            } else {
                SessionError::syntax(format!("{tok} invalid name"))
            });
        }
        let _ = resolve_reshape_wide_single_var(dataset, &tok)?;
    }
    Ok(())
}

/// Classify a parenthesis-structure failure (e.g. `foo(bar)`, `a1(b1)`, `if(bar)`, `a* (b1`,
/// `a1-b1 (b1`, `(a1) z9 (b1`, `a1-(b1)`, `a1)`) under `favor memory`, scanning left-to-right
/// with valid wildcards, ranges, and closed paren groups expanded first.
fn classify_reshape_wide_paren_error_mem(dataset: &StataDataset, raw: &str) -> SessionError {
    let mut rest = raw.trim_start_matches(|c: char| c.is_ascii_whitespace());
    while !rest.is_empty() {
        if rest.starts_with('(') {
            if let Some(close_pos) = rest[1..].find(')')
                && !rest[1..=close_pos].contains('(')
            {
                let inner = rest[1..=close_pos].trim_matches(|c: char| c.is_ascii_whitespace());
                if !inner.is_empty()
                    && let Err(err) = validate_wide_prefix_chunk_mem(dataset, inner, false)
                {
                    return err;
                }
                rest = rest[close_pos + 2..].trim_start_matches(|c: char| c.is_ascii_whitespace());
                continue;
            }
            return SessionError::syntax(format!("invalid varlist `{}`", raw.trim()));
        }
        if rest.starts_with(')') {
            return SessionError::syntax(format!("invalid varlist `{}`", raw.trim()));
        }
        let Some(delim_pos) = rest.find(['(', ')']) else {
            if let Err(err) = validate_wide_prefix_chunk_mem(dataset, rest, true) {
                return err;
            }
            break;
        };
        let before = &rest[..delim_pos];
        let delim = rest.as_bytes()[delim_pos];
        if before.ends_with(|c: char| c.is_ascii_whitespace()) {
            let trimmed_before = before.trim_matches(|c: char| c.is_ascii_whitespace());
            if let Err(err) = validate_wide_prefix_chunk_mem(dataset, trimmed_before, false) {
                return err;
            }
            rest = &rest[delim_pos..];
            continue;
        }
        let split_at = before
            .char_indices()
            .rev()
            .find(|&(_, ch)| ch.is_ascii_whitespace())
            .map_or(0, |(ws, ch)| ws + ch.len_utf8());
        let prefix = before[..split_at].trim_matches(|c: char| c.is_ascii_whitespace());
        if !prefix.is_empty()
            && let Err(err) = validate_wide_prefix_chunk_mem(dataset, prefix, false)
        {
            return err;
        }
        let attached = &before[split_at..];
        if attached.ends_with('-') {
            return SessionError::syntax(format!("invalid varlist `{}`", raw.trim()));
        }
        let mut ident_end = 0usize;
        for (byte_idx, ch) in attached.char_indices() {
            let valid = if byte_idx == 0 {
                ch.is_ascii_alphabetic() || ch == '_' || !ch.is_ascii()
            } else {
                ch.is_ascii_alphanumeric() || ch == '_' || !ch.is_ascii()
            };
            if valid {
                ident_end = byte_idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if ident_end == attached.len() && ident_end > 0 {
            if delim == b'(' {
                return classify_ident_lparen_mem(dataset, attached, &rest[delim_pos..]);
            }
            if let Err(err) = abbreviated_variable_index(dataset, attached) {
                return err;
            }
            return SessionError::runtime(
                101,
                format!("invalid varlist `{attached}{}`", &rest[delim_pos..]),
            );
        }
        return SessionError::syntax(format!("invalid varlist `{}`", raw.trim()));
    }
    SessionError::syntax(format!("invalid varlist `{}`", raw.trim()))
}

/// Resolve a single `order` token produced by `favor speed` `reshape wide` (`j_list[0..p]`)
/// against the materialized wide dataset's variable list, respecting `set varabbrev`.
fn resolve_wide_order_token(vars: &[StataVariable], tok: &str) -> Result<usize, SessionError> {
    let lookup_name = |name: &str| -> Result<usize, SessionError> {
        if let Some(idx) = vars.iter().position(|v| v.name == name) {
            return Ok(idx);
        }
        let mut found: Option<usize> = None;
        if !name.is_empty() && crate::commands::varabbrev_enabled() {
            for (idx, var) in vars.iter().enumerate() {
                if var.name.starts_with(name) {
                    if found.is_some() {
                        return Err(SessionError::runtime(
                            111,
                            format!("{name} ambiguous abbreviation"),
                        ));
                    }
                    found = Some(idx);
                }
            }
        }
        found.ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
    };
    let mut ident_end = 0usize;
    for (byte_idx, ch) in tok.char_indices() {
        let valid = if byte_idx == 0 {
            ch.is_ascii_alphabetic() || ch == '_' || !ch.is_ascii()
        } else {
            ch.is_ascii_alphanumeric() || ch == '_' || !ch.is_ascii()
        };
        if valid {
            ident_end = byte_idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if ident_end == 0 {
        return Err(SessionError::syntax(format!("{tok} invalid name")));
    }
    let ident = &tok[..ident_end];
    let tail = &tok[ident_end..];
    if ident.chars().count() > 32 {
        return Err(SessionError::syntax(format!("{ident} invalid name")));
    }
    if tail.is_empty() {
        if is_reshape_wide_forbidden_keyword(ident) {
            let _ = lookup_name(ident)?;
            return Err(if is_reshape_type_or_using_keyword(ident) {
                SessionError::runtime(101, format!("{ident} invalid name"))
            } else {
                SessionError::syntax(format!("{ident} invalid name"))
            });
        }
        return lookup_name(ident);
    }
    let _ = lookup_name(ident)?;
    Err(
        if matches!(tail.chars().next(), Some('*' | '?' | '~' | '-' | '(' | ')')) {
            SessionError::runtime(101, format!("invalid varlist `{tok}`"))
        } else {
            SessionError::syntax(format!("{tok} invalid name"))
        },
    )
}

/// Widen a string display format during `favor memory` `reshape wide` overwrites when the
/// promoted storage type differs from the long variable's type, preserving both left (`%-`) and
/// center (`%~`) justification flags (black-box Stata 19.5).
fn widen_reshape_string_format(format: &str, target: StataStorageType) -> String {
    if !target.is_string() {
        return format.to_string();
    }
    let default = target.default_format();
    if format.starts_with("%-") {
        default.replacen('%', "%-", 1)
    } else if format.starts_with("%~") {
        default.replacen('%', "%~", 1)
    } else {
        default
    }
}

/// Expand a direct `reshape wide <varlist>, ...` stub list (when no `@` placeholder is present),
/// supporting `*`, `?`, `~`, `_all`, dash ranges (`a-b`, `a - b` with abbreviated endpoints),
/// grouping parentheses, and prefix abbreviations — preserving duplicates so overlapping tokens
/// (e.g. `x* x1`, `a_1-a_2 a_2-a_3`) record the expanded duplicate list in `_dta[ReS_Xij]` and
/// fail with `r(110)` like Stata 19.5.
/// Returns `Err((err, clear_xij))` where `clear_xij` is `true` when the raw varlist reduced to
/// empty grouping parentheses (e.g. `()`), matching Stata's empty `_dta[ReS_Xij]`.
fn expand_reshape_wide_varlist(
    dataset: &StataDataset,
    raw: &str,
    favor_memory: bool,
) -> Result<Vec<String>, (SessionError, bool)> {
    let Ok(segments) = split_reshape_wide_paren_segments(raw) else {
        let err = if favor_memory {
            classify_reshape_wide_paren_error_mem(dataset, raw)
        } else {
            classify_reshape_wide_varlist_error(dataset, raw)
        };
        return Err((err, false));
    };
    if segments.is_empty() {
        return Err((SessionError::syntax("reshape: stub list required"), true));
    }
    let vars = dataset.variables();
    let mut out = Vec::new();
    let n_segs = segments.len();
    for (seg_idx, (seg, in_paren)) in segments.into_iter().enumerate() {
        let is_last_top_level = !in_paren && seg_idx + 1 == n_segs;
        let tokens = match tokenize_reshape_wide_segment(&seg, favor_memory, is_last_top_level) {
            Ok(tokens) => tokens,
            Err(mem_err) => {
                let err = if favor_memory {
                    mem_err
                } else {
                    classify_reshape_wide_varlist_error(dataset, raw)
                };
                return Err((err, false));
            }
        };
        let n_tokens = tokens.len();
        for tok in tokens {
            if tok == "_all" || tok == "*" {
                out.extend(vars.iter().map(|v| v.name.clone()));
                continue;
            }
            if let Some((start_name, end_name)) = tok.split_once('-') {
                if start_name.is_empty()
                    || end_name.is_empty()
                    || end_name.contains('-')
                    || start_name.contains('*')
                    || start_name.contains('?')
                    || end_name.contains('*')
                    || end_name.contains('?')
                {
                    let err = if favor_memory {
                        SessionError::syntax(format!("invalid varlist `{tok}`"))
                    } else {
                        classify_reshape_wide_varlist_error(dataset, raw)
                    };
                    return Err((err, false));
                }
                let s_idx = match resolve_reshape_wide_single_var(dataset, start_name) {
                    Ok(idx) => idx,
                    Err(mem_err) => {
                        let err = if favor_memory {
                            mem_err
                        } else {
                            classify_reshape_wide_varlist_error(dataset, raw)
                        };
                        return Err((err, false));
                    }
                };
                let e_idx = match resolve_reshape_wide_single_var(dataset, end_name) {
                    Ok(idx) => idx,
                    Err(mem_err) => {
                        let err = if favor_memory {
                            mem_err
                        } else {
                            classify_reshape_wide_varlist_error(dataset, raw)
                        };
                        return Err((err, false));
                    }
                };
                if s_idx > e_idx {
                    let err = if favor_memory {
                        SessionError::runtime(111, format!("variables out of order in `{tok}`"))
                    } else {
                        classify_reshape_wide_varlist_error(dataset, raw)
                    };
                    return Err((err, false));
                }
                for var in &vars[s_idx..=e_idx] {
                    out.push(var.name.clone());
                }
                continue;
            }
            if tok.contains('~') {
                let idx = match resolve_reshape_wide_single_var(dataset, &tok) {
                    Ok(idx) => idx,
                    Err(mem_err) => {
                        let err = if favor_memory {
                            mem_err
                        } else {
                            classify_reshape_wide_varlist_error(dataset, raw)
                        };
                        return Err((err, false));
                    }
                };
                out.push(vars[idx].name.clone());
                continue;
            }
            if tok.contains('*') || tok.contains('?') {
                let mut matched = false;
                for var in vars {
                    if crate::commands::wildcard_match(&tok, &var.name) {
                        out.push(var.name.clone());
                        matched = true;
                    }
                }
                if !matched {
                    let err = if favor_memory {
                        SessionError::runtime(111, format!("variable {tok} not found"))
                    } else {
                        classify_reshape_wide_varlist_error(dataset, raw)
                    };
                    return Err((err, false));
                }
                continue;
            }
            if is_reshape_wide_forbidden_keyword(&tok) {
                if favor_memory
                    && !in_paren
                    && n_segs == 1
                    && n_tokens == 1
                    && tok == "if"
                    && abbreviated_variable_index(dataset, "if").is_ok()
                {
                    // Black-box Stata 19.5: under `favor memory`, bare single-token
                    // `reshape wide if` when `if_a` exists stamps `_dta[ReS_Xij] = "if"` and
                    // defers `r(198)` until after the constancy check (`r(9)` takes precedence
                    // when another variable varies); `(if)`, `a1 if`, and `if a1` fail upfront.
                    out.push(tok);
                    continue;
                }
                let err = if favor_memory {
                    classify_reserved_reshape_stub(dataset, &tok, true)
                        .unwrap_or_else(|| SessionError::syntax(format!("{tok} invalid name")))
                } else {
                    classify_reshape_wide_varlist_error(dataset, raw)
                };
                return Err((err, false));
            }
            if !crate::commands::is_valid_stata_name_syntax(&tok) {
                let err = if favor_memory {
                    if tok
                        .as_bytes()
                        .get(1..)
                        .is_some_and(|rest| rest.contains(&b'.'))
                    {
                        SessionError::runtime(101, format!("{tok} invalid name"))
                    } else {
                        SessionError::syntax(format!("{tok} invalid name"))
                    }
                } else {
                    classify_reshape_wide_varlist_error(dataset, raw)
                };
                return Err((err, false));
            }
            let idx = match resolve_reshape_wide_single_var(dataset, &tok) {
                Ok(idx) => idx,
                Err(mem_err) => {
                    let err = if favor_memory {
                        mem_err
                    } else {
                        classify_reshape_wide_varlist_error(dataset, raw)
                    };
                    return Err((err, false));
                }
            };
            out.push(vars[idx].name.clone());
        }
    }
    if out.is_empty() {
        return Err((classify_reshape_wide_varlist_error(dataset, raw), false));
    }
    Ok(out)
}

/// Replace every `_dta[ReS_*]` (and `_dta[Res_Xi]`) characteristic with the description of this
/// reshape.
#[allow(clippy::too_many_arguments)]
fn set_reshape_chars(
    chars: &mut BTreeMap<(String, String), Vec<u8>>,
    i_vars: &[String],
    j_name: &str,
    string: bool,
    stubs: &[Stub],
    j_texts: &[String],
    j_list: Option<&[String]>,
    legacy_v1: bool,
    write_xij_meta: bool,
    atwl: &str,
    xi_vars: Option<&[String]>,
) {
    chars.retain(|(target, name), _| !(target == CHAR_TARGET_DTA && is_reshape_meta_char(name)));
    let mut put = |name: String, value: String| {
        chars.insert(
            (CHAR_TARGET_DTA.to_string(), name),
            crate::byte_text::text_to_bytes(&value).into_owned(),
        );
    };
    if let Some(list) = j_list {
        put("ReS_jv".into(), list.join(" "));
    }
    put(
        "ReS_ver".into(),
        if legacy_v1 { "v.1" } else { "v.2" }.into(),
    );
    put("ReS_i".into(), i_vars.join(" "));
    put("ReS_j".into(), j_name.to_string());
    put("ReS_str".into(), if string { "1" } else { "0" }.into());
    if !atwl.is_empty() {
        put("ReS_atwl".into(), atwl.to_string());
    }
    if let Some(xi) = xi_vars
        && !xi.is_empty()
    {
        put("Res_Xi".into(), xi.join(" "));
    }
    put(
        "ReS_Xij".into(),
        stubs
            .iter()
            .map(|s| s.raw.as_str())
            .collect::<Vec<_>>()
            .join(" "),
    );
    if !legacy_v1 && write_xij_meta {
        put("ReS_Xij_n".into(), stubs.len().to_string());
        for (k, stub) in stubs.iter().enumerate() {
            put(format!("ReS_Xij_long{}", k + 1), stub.long_name());
            put(
                format!("ReS_Xij_wide{}", k + 1),
                j_texts
                    .iter()
                    .map(|jt| stub.wide_name_with_text(jt))
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
    }
}

fn stubs_text(stubs: &[Stub]) -> String {
    stubs
        .iter()
        .map(|s| s.raw.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Stata records the reshape specification in `_dta[ReS_*]` while validating it, so a reshape
/// that fails validation leaves these partial characteristics behind (`clear` first removes
/// every older `ReS_*`).
fn write_partial_reshape_chars(
    session: &mut StataSession,
    entries: &[(&str, String)],
    clear: bool,
) {
    let ds = session.dataset_mut();
    if clear {
        ds.characteristics_mut()
            .retain(|(target, name), _| !(target == CHAR_TARGET_DTA && is_reshape_meta_char(name)));
    }
    for (name, value) in entries {
        if value.is_empty() {
            ds.characteristics_mut()
                .remove(&(CHAR_TARGET_DTA.to_string(), (*name).to_string()));
        } else {
            let raw = crate::byte_text::text_to_bytes(value).into_owned();
            ds.set_characteristic_bytes(CHAR_TARGET_DTA, *name, raw);
        }
    }
}

/// The characteristic of the data in which `reshape wide` keeps the label of the variable `name`,
/// if that has fewer bytes than the longest name of a program.
fn long_label_char(name: &str) -> Option<String> {
    let kept = format!("__XijVarLab{name}");
    (kept.len() < 32).then_some(kept)
}

/// The label of the variable `name` as `reshape wide` keeps it for names that are too long.
fn numbered_label_text(name: &str, label: &[u8]) -> Vec<u8> {
    [name.as_bytes(), b" ", label].concat()
}

/// What `reshape wide` notes in the characteristics of the data for `reshape long`: the variable
/// labels of `j` and of the variables that it takes apart, and the value label of a numeric `j`.
fn note_reshape_labels(
    ds: &StataDataset,
    j_var: &StataVariable,
    long_vars: &[&StataVariable],
) -> Vec<(String, Vec<u8>)> {
    let mut notes = Vec::new();
    // Without a label of `j`, one from an earlier `reshape wide` stays.
    if let Some(label) = j_var.label_raw_bytes() {
        notes.push(("__JVarLab".to_string(), label.to_vec()));
    }
    let mut numbered = 0;
    for var in long_vars {
        let Some(label) = var.label_raw_bytes() else {
            continue;
        };
        notes.push(long_label_char(&var.name).map_or_else(
            || {
                numbered += 1;
                let name = format!("__XijVarLab{numbered}");
                (name, numbered_label_text(&var.name, label))
            },
            |name| (name, label.to_vec()),
        ));
    }
    if numbered > 0 {
        let total = numbered.to_string().into_bytes();
        notes.push(("__XijVarLabTotal".to_string(), total));
    }
    if let Some(name) = &j_var.value_label_name {
        notes.push(("__JValLabName".to_string(), name.clone().into_bytes()));
        let mut texts = Vec::new();
        let first_missing =
            crate::commands::vars_egen::label_key(StataNum::Missing(StataMissing::Dot));
        let codes = ds.value_labels().get(name).into_iter().flatten();
        let codes = codes.map(|(code, _)| code);
        for code in codes.filter(|code| Some(**code) < first_missing) {
            if let Some(text) = ds.value_label_entry_bytes(name, *code) {
                texts.extend_from_slice(format!(" {code} `\"").as_bytes());
                texts.extend_from_slice(text);
                texts.extend_from_slice(b"\"' ");
            }
        }
        if !texts.is_empty() {
            notes.push(("__JValLab".to_string(), texts));
        }
    }
    notes
}

/// Notes the labels as soon as `reshape wide` has seen that `j` has no missing values, so that they
/// stay when it stops later. A variable that does not exist ends the list; with `favor memory` it
/// means that nothing is noted.
fn keep_reshape_labels(
    session: &mut StataSession,
    j_name: &str,
    long_names: impl Iterator<Item = String>,
    favor_memory: bool,
) {
    let ds = session.dataset();
    let j_var = ds.variable(j_name);
    let Some(j_var) = j_var.filter(|j| !has_missing(ds, j)) else {
        return;
    };
    let long_vars: Vec<_> = long_names.map(|name| ds.variable(&name)).collect();
    if favor_memory && long_vars.iter().any(Option::is_none) {
        return;
    }
    let long_vars: Vec<_> = long_vars.into_iter().map_while(|var| var).collect();
    let notes = note_reshape_labels(ds, j_var, &long_vars);
    let ds = session.dataset_mut();
    for (name, value) in notes {
        ds.set_characteristic_bytes(CHAR_TARGET_DTA, name, value);
    }
}

fn has_missing(ds: &StataDataset, var: &StataVariable) -> bool {
    (0..ds.n_obs()).any(|row| Cell::of(var.data(), row).is_missing())
}

/// Takes the variable label of `name` out of what `reshape wide` noted.
fn take_long_label(chars: &mut BTreeMap<(String, String), Vec<u8>>, name: &str) -> Option<Vec<u8>> {
    let key = |name: String| (CHAR_TARGET_DTA.to_string(), name);
    if let Some(kept) = long_label_char(name) {
        return chars.remove(&key(kept));
    }
    let start = numbered_label_text(name, b"");
    let total = chars.get(&key("__XijVarLabTotal".to_string()))?;
    let total: usize = std::str::from_utf8(total).ok()?.trim().parse().ok()?;
    let found = (1..=total)
        .map(|number| key(format!("__XijVarLab{number}")))
        .find(|key| chars.get(key).is_some_and(|text| text.starts_with(&start)))?;
    Some(chars.remove(&found)?.split_off(start.len()))
}

/// The value label of `j` from the text that `reshape wide` noted.
fn parse_j_value_label(noted: &[u8]) -> BTreeMap<i32, Vec<u8>> {
    let tokens = split_quoted_tokens(&crate::byte_text::bytes_to_text(noted)).unwrap_or_default();
    let pairs = tokens.chunks_exact(2);
    pairs
        .filter_map(|pair| {
            let text = unquote_stata_string(&pair[1]).ok()?;
            let text = crate::byte_text::text_to_bytes(&text).into_owned();
            Some((pair[0].parse().ok()?, text))
        })
        .filter(|(_, text)| !text.is_empty())
        .collect()
}

/// The names of the value labels that the variables of `ds` with `stays` have. `reshape` drops the
/// others.
fn attached_value_labels(ds: &StataDataset, stays: impl Fn(&str) -> bool) -> HashSet<String> {
    let names = ds.variables().iter();
    names
        .filter(|var| stays(&var.name))
        .filter_map(|var| var.value_label_name.clone())
        .collect()
}

/// Under `favor speed`, variables lose value labels that are not defined.
fn detach_undefined_value_labels(ds: &mut StataDataset) -> Result<(), SessionError> {
    let undefined = |var: &&StataVariable| {
        let label = var.value_label_name.as_ref();
        label.is_some_and(|label| !ds.value_labels().contains_key(label))
    };
    let vars = ds.variables().iter().filter(undefined);
    let names: Vec<String> = vars.map(|var| var.name.clone()).collect();
    for name in names {
        ds.set_variable_value_label(&name, None)?;
    }
    Ok(())
}

fn drop_unattached_value_labels(ds: &mut StataDataset, attached: &HashSet<String>) {
    let mut names = ds.value_labels().keys();
    if names.any(|name| !attached.contains(name)) {
        ds.retain_value_labels(|name| attached.contains(name));
    }
}

/// `reshape long|wide|i|j|xij|xi|clear|query|error|groups|vars|cons ...`.
fn exec_reshape(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let size = |ds: &StataDataset| (ds.n_obs(), ds.variables().len());
    let (clean, before) = (!session.dataset().is_dirty(), size(session.dataset()));
    let done = run_reshape(session, rest);
    // Black-box Stata 19.5: what `reshape` keeps in characteristics is no change of the data.
    let command = rest.trim_start().to_ascii_lowercase();
    let reshapes = command.starts_with("long") || command.starts_with("wide");
    if clean && (done.is_err() || !reshapes) && size(session.dataset()) == before {
        session.dataset_mut().mark_clean();
    }
    done
}

fn run_reshape(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim_start();
    let (sub, tail) = match trimmed.find(|c: char| c.is_whitespace() || c == ',') {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };
    let lower = sub.to_ascii_lowercase();
    match lower.as_str() {
        "long" => {
            let args = if tail.trim().is_empty() {
                let args = load_reshape_args_from_chars(session)?;
                let ds = session.dataset();
                // With a variable `j`, the data are long already.
                if let Some(j_var) = args.j_name.as_deref().and_then(|j| ds.variable(j)) {
                    if j_var.storage_type().is_string() != args.string {
                        return Err(SessionError::type_mismatch("type mismatch"));
                    }
                    if has_missing(ds, j_var) {
                        let message = format!("variable {} contains missing values", j_var.name);
                        return Err(SessionError::runtime(498, message));
                    }
                    let padded = |row| match Cell::of(j_var.data(), row) {
                        Cell::Str(text) => text.starts_with(b" ") || text.ends_with(b" "),
                        Cell::Num(_) => false,
                    };
                    if (0..ds.n_obs()).any(padded) {
                        let message = format!(
                            "variable {} has values with leading or trailing blanks",
                            j_var.name
                        );
                        return Err(SessionError::runtime(498, message));
                    }
                    for name in args.i_raw.iter().flat_map(|i| i.split_whitespace()) {
                        if ds.variable(name).is_none() {
                            let message = format!("variable {name} not found");
                            return Err(SessionError::runtime(111, message));
                        }
                    }
                    session.write_output_line("(data already long)");
                    return Ok(());
                }
                args
            } else {
                let (main, _) = split_options(tail);
                if main.trim().is_empty() {
                    return Err(SessionError::syntax(
                        "options not allowed on bare reshape long",
                    ));
                }
                parse_reshape_args(tail)?
            };
            reshape_long(session, args)
        }
        "wide" => {
            let args = if tail.trim().is_empty() {
                load_reshape_args_from_chars(session)?
            } else {
                let (main, _) = split_options(tail);
                if main.trim().is_empty() {
                    return Err(SessionError::syntax(
                        "options not allowed on bare reshape wide",
                    ));
                }
                parse_reshape_args(tail)?
            };
            reshape_wide(session, args)
        }
        "i" => exec_reshape_i(session, tail),
        "j" => exec_reshape_j(session, tail),
        "xij" => exec_reshape_xij(session, tail),
        "xi" => exec_reshape_xi(session, tail),
        "clear" => exec_reshape_clear(session, tail),
        "favor" => exec_reshape_favor(session, tail),
        s if s.len() >= 3 && "error".starts_with(s) => exec_reshape_error(session, tail),
        s if !s.is_empty() && "query".starts_with(s) => exec_reshape_query(session, tail),
        s if !s.is_empty() && "groups".starts_with(s) => exec_reshape_legacy_groups(session, tail),
        s if !s.is_empty() && "vars".starts_with(s) => exec_reshape_legacy_vars(session, tail),
        s if !s.is_empty() && "cons".starts_with(s) => exec_reshape_legacy_cons(session, tail),
        "" => Err(SessionError::syntax("reshape: subcommand required")),
        other => Err(SessionError::syntax(format!(
            "reshape: invalid subcommand `{other}`"
        ))),
    }
}

/// Black-box Stata 19.5: mixing stepwise v.2 (`i`/`j`/`xij`/`xi`) and legacy v.1
/// (`groups`/`vars`/`cons`) without `reshape clear` returns `r(198)`.
fn ensure_reshape_ver(session: &StataSession, expected_ver: &str) -> Result<(), SessionError> {
    if let Some(cur) = session
        .dataset()
        .characteristic(CHAR_TARGET_DTA, "ReS_ver")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && cur != expected_ver
    {
        return Err(SessionError::syntax(
            "reshape: cannot mix old and new syntax; type reshape clear first",
        ));
    }
    Ok(())
}

fn exec_reshape_i(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.2")?;
    let (main, opts_raw) = split_options(tail);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on reshape i"));
    }
    let trimmed = main.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("reshape i: varlist required"));
    }
    let vars = resolve_varlist(session.dataset(), trimmed, false)?;
    write_partial_reshape_chars(
        session,
        &[("ReS_ver", "v.2".to_string()), ("ReS_i", vars.join(" "))],
        false,
    );
    Ok(())
}

fn exec_reshape_j(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.2")?;
    let (main, opts_raw) = split_options(tail);
    let mut string_opt = false;
    for opt in parse_options(opts_raw)? {
        if opt.arg.is_none() && opt_is(&opt.name, "string", 3) {
            string_opt = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let tokens = split_quoted_tokens(main.trim())?;
    let Some(first) = tokens.first() else {
        return Err(SessionError::syntax("reshape j: variable name required"));
    };
    let j_name = unquote_stata_string(first)?;
    if !is_valid_stata_varname(&j_name) {
        return Err(SessionError::syntax(format!("{j_name} invalid name")));
    }
    let j_vals = if tokens.len() > 1 {
        expand_reshape_j_values(&tokens[1..])?
    } else {
        Vec::new()
    };
    let is_str = string_opt || j_vals.iter().any(|v| v.parse::<i64>().is_err());
    if let Some(j_var) = session.dataset().variable(&j_name) {
        let j_is_string = j_var.storage_type().is_string();
        if j_is_string != is_str {
            return Err(SessionError::type_mismatch(if j_is_string {
                format!("variable {j_name} is string; specify string option")
            } else {
                format!("variable {j_name} is numeric; string option not allowed")
            }));
        }
    }
    write_partial_reshape_chars(
        session,
        &[
            ("ReS_ver", "v.2".to_string()),
            ("ReS_j", j_name),
            ("ReS_jv", j_vals.join(" ")),
            ("ReS_str", if is_str { "1" } else { "0" }.to_string()),
        ],
        false,
    );
    Ok(())
}

fn exec_reshape_xij(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.2")?;
    let (main, opts_raw) = split_options(tail);
    let mut atwl = String::new();
    for opt in parse_options(opts_raw)? {
        if opt.name == "atwl" {
            let arg = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("atwl() requires an argument"))?;
            atwl = unquote_stata_string(arg.trim())?;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let stubs: Vec<Stub> = main
        .split_whitespace()
        .map(|s| Stub::parse_with_atwl(s, &atwl))
        .collect::<Result<_, _>>()?;
    if stubs.is_empty() {
        return Err(SessionError::syntax("reshape xij: stub list required"));
    }
    write_partial_reshape_chars(
        session,
        &[
            ("ReS_ver", "v.2".to_string()),
            ("ReS_Xij", stubs_text(&stubs)),
            ("ReS_atwl", atwl),
        ],
        false,
    );
    Ok(())
}

fn exec_reshape_xi(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.2")?;
    let (main, opts_raw) = split_options(tail);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on reshape xi"));
    }
    let trimmed = main.trim();
    let xi_val = if trimmed.is_empty() {
        String::new()
    } else {
        let vars = resolve_varlist(session.dataset(), trimmed, false)?;
        vars.join(" ")
    };
    // Black-box Stata 19.5: `reshape xi <varlist>` persists `_dta[Res_Xi]` (lowercase `s`) and
    // restricts bare `reshape long`/`wide` to keep only `i`, `j`, `xij`, and `Res_Xi`; empty
    // `reshape xi` clears `_dta[Res_Xi]`.
    write_partial_reshape_chars(
        session,
        &[("ReS_ver", "v.2".to_string()), ("Res_Xi", xi_val)],
        false,
    );
    Ok(())
}

/// `reshape favor [memory | speed]`: Stata 18/19 performance preference persisted in
/// `_dta[ReS_favor]`; stamps `_dta[ReS_ver] = "v.2"` (blocking subsequent legacy v.1 mixing),
/// sanitizes non-canonical `_dta[ReS_favor]` values on bare `reshape favor`, rejects legacy
/// `ReS_ver == "v.1"` (`r(198)`), rejects options (`r(198)`), rejects 2+ args (`r(103)`), and
/// rejects unknown preferences (`r(198)`).
fn exec_reshape_favor(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.2")?;
    let (main, opts_raw) = split_options(tail);
    if !opts_raw.trim().is_empty() || main.len() != tail.len() {
        return Err(SessionError::syntax("options not allowed on reshape favor"));
    }
    let tokens: Vec<&str> = main.split_whitespace().collect();
    match tokens.as_slice() {
        [] => {
            let ds = session.dataset_mut();
            ds.set_characteristic_bytes(CHAR_TARGET_DTA, "ReS_ver", b"v.2".to_vec());
            let canonical = matches!(
                ds.characteristic(CHAR_TARGET_DTA, "ReS_favor")
                    .map(str::trim),
                Some("memory" | "speed")
            );
            if !canonical {
                ds.remove_characteristic(CHAR_TARGET_DTA, "ReS_favor");
            }
            Ok(())
        }
        ["memory"] => {
            let ds = session.dataset_mut();
            ds.set_characteristic_bytes(CHAR_TARGET_DTA, "ReS_ver", b"v.2".to_vec());
            ds.set_characteristic_bytes(CHAR_TARGET_DTA, "ReS_favor", b"memory".to_vec());
            Ok(())
        }
        ["speed"] => {
            let ds = session.dataset_mut();
            ds.set_characteristic_bytes(CHAR_TARGET_DTA, "ReS_ver", b"v.2".to_vec());
            ds.set_characteristic_bytes(CHAR_TARGET_DTA, "ReS_favor", b"speed".to_vec());
            Ok(())
        }
        [_] => Err(SessionError::syntax(format!(
            "reshape favor: invalid preference `{}`",
            tokens[0]
        ))),
        _ => Err(SessionError::runtime(103, "too many arguments")),
    }
}

fn exec_reshape_clear(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    if !tail.trim().is_empty() {
        return Err(SessionError::syntax(
            "reshape clear does not accept arguments or options",
        ));
    }
    write_partial_reshape_chars(session, &[], true);
    Ok(())
}

fn exec_reshape_query(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    if !tail.trim().is_empty() {
        return Err(SessionError::syntax(
            "reshape query does not accept arguments or options",
        ));
    }
    let ds = session.dataset();
    let get = |k: &str| {
        ds.characteristic(CHAR_TARGET_DTA, k)
            .unwrap_or("")
            .trim()
            .to_string()
    };
    let i_str = get("ReS_i");
    let j_str = get("ReS_j");
    let jv_str = get("ReS_jv");
    let xij_str = get("ReS_Xij");
    session.write_output_line(&format!(
        "i:   {}",
        if i_str.is_empty() {
            "<not set>"
        } else {
            &i_str
        }
    ));
    session.write_output_line(&format!(
        "j:   {} {}",
        if j_str.is_empty() {
            "<not set>"
        } else {
            &j_str
        },
        jv_str
    ));
    session.write_output_line(&format!(
        "xij: {}",
        if xij_str.is_empty() {
            "<not set>"
        } else {
            &xij_str
        }
    ));
    Ok(())
}

fn exec_reshape_error(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.2")?;
    if !tail.trim().is_empty() {
        return Err(SessionError::syntax(
            "reshape error does not accept arguments or options",
        ));
    }
    // Stata's `reshape error` diagnoses uniqueness / missing-i issues and returns rc 0.
    let Ok(args) = load_reshape_args_from_chars(session) else {
        session.write_output_line("(reshape not configured)");
        return Ok(());
    };
    let ds = session.dataset();
    let i_raw = args.i_raw.as_deref().unwrap_or("");
    let Ok(i_vars) = resolve_varlist(ds, i_raw, false) else {
        return Ok(());
    };
    let j_name = args.j_name.as_deref().unwrap_or("");
    if ds.variable(j_name).is_some() {
        let mut keys = i_vars.clone();
        keys.push(j_name.to_string());
        let idxs = resolve_col_indices(ds, &keys);
        let groups = ds.group_all_rows_sorted_with_threads(&idxs, session.processors());
        let dups: usize = groups.iter().filter(|g| g.len() > 1).count();
        session.write_output_line(&format!(
            "i ({}) indicates the top-level grouping; {} duplicate (i, j) groups",
            i_vars.join(" "),
            dups
        ));
    } else {
        let idxs = resolve_col_indices(ds, &i_vars);
        let groups = ds.group_all_rows_sorted_with_threads(&idxs, session.processors());
        let dups: usize = groups.iter().filter(|g| g.len() > 1).count();
        session.write_output_line(&format!(
            "i ({}) indicates the top-level grouping; {} duplicate i groups",
            i_vars.join(" "),
            dups
        ));
    }
    Ok(())
}

/// Legacy `reshape groups jvar values [, string]` (`ReS_ver = "v.1"`).
fn exec_reshape_legacy_groups(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.1")?;
    let (main, opts_raw) = split_options(tail);
    let mut string_opt = false;
    for opt in parse_options(opts_raw)? {
        if opt.arg.is_none() && opt_is(&opt.name, "string", 3) {
            string_opt = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let tokens = split_quoted_tokens(main.trim())?;
    if tokens.len() < 2 {
        return Err(SessionError::syntax(
            "reshape groups: variable name and values required",
        ));
    }
    let j_name = unquote_stata_string(&tokens[0])?;
    if !is_valid_stata_varname(&j_name) {
        return Err(SessionError::syntax(format!("{j_name} invalid name")));
    }
    let j_vals = expand_reshape_j_values(&tokens[1..])?;
    let is_str = string_opt || j_vals.iter().any(|v| v.parse::<i64>().is_err());
    if let Some(j_var) = session.dataset().variable(&j_name) {
        let j_is_string = j_var.storage_type().is_string();
        if j_is_string != is_str {
            return Err(SessionError::type_mismatch(if j_is_string {
                format!("variable {j_name} is string; specify string option")
            } else {
                format!("variable {j_name} is numeric; string option not allowed")
            }));
        }
    }
    write_partial_reshape_chars(
        session,
        &[
            ("ReS_ver", "v.1".to_string()),
            ("ReS_j", j_name),
            ("ReS_jv", j_vals.join(" ")),
            ("ReS_str", if is_str { "1" } else { "0" }.to_string()),
        ],
        false,
    );
    Ok(())
}

/// Legacy `reshape vars stubs` (`ReS_ver = "v.1"`).
fn exec_reshape_legacy_vars(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.1")?;
    let (main, opts_raw) = split_options(tail);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on reshape vars"));
    }
    let stubs: Vec<Stub> = main
        .split_whitespace()
        .map(Stub::parse)
        .collect::<Result<_, _>>()?;
    if stubs.is_empty() {
        return Err(SessionError::syntax("reshape vars: stub list required"));
    }
    write_partial_reshape_chars(
        session,
        &[
            ("ReS_ver", "v.1".to_string()),
            ("ReS_Xij", stubs_text(&stubs)),
        ],
        false,
    );
    Ok(())
}

/// Legacy `reshape cons varnames` (`ReS_ver = "v.1"`): expands `varlist` via `resolve_varlist`
/// (`r(111)` when a variable does not exist, `r(198)` when empty or options are given).
fn exec_reshape_legacy_cons(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    ensure_reshape_ver(session, "v.1")?;
    let (main, opts_raw) = split_options(tail);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on reshape cons"));
    }
    let trimmed = main.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("reshape cons: variable list required"));
    }
    let resolved_vars = resolve_varlist(session.dataset(), trimmed, false)?;
    write_partial_reshape_chars(
        session,
        &[
            ("ReS_ver", "v.1".to_string()),
            ("ReS_i", resolved_vars.join(" ")),
        ],
        false,
    );
    Ok(())
}

/// `reshape wide ... j(t values)`: validates explicit `j()` values under `favor speed`.
/// Rejects duplicate explicit `j()` values (`r(3200)`), invalid listed wide variable names
/// (`r(198)`), and collisions with surviving variables (`i_vars` or retained `others`) or across
/// stubs (`r(110)`).
fn check_listed_wide_names(
    args: &ReshapeArgs,
    surviving_vars: &HashSet<&str>,
    favor_memory: bool,
) -> Result<(), SessionError> {
    if favor_memory {
        return Ok(());
    }
    if args.has_duplicate_listed_values() {
        return Err(SessionError::runtime(3200, "duplicate j values"));
    }
    let Some(listed) = args.listed_values() else {
        return Ok(());
    };
    let mut seen_listed: HashSet<String> = HashSet::new();
    for j in &listed {
        for stub in &args.stubs {
            let wide = stub.wide_name(j);
            if !is_valid_stata_varname(&wide) {
                return Err(SessionError::syntax(format!(
                    "{wide} invalid variable name"
                )));
            }
            if surviving_vars.contains(wide.as_str()) || !seen_listed.insert(wide.clone()) {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {wide} already defined"),
                ));
            }
        }
    }
    Ok(())
}

/// Grouping key for rows during `reshape wide`: listed `j` values produce wide columns, while
/// unlisted `j` values (including fractional numeric or embedded-space string `j` when explicit
/// `j(var values)` is given) still participate in `(i, j)` uniqueness and invariant-constancy
/// checks across all rows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum WideRowJKey {
    Listed(JValue),
    UnlistedNum(u64),
    UnlistedStr(String),
}

/// The key of one value of the `j()` variable `j_name`; `listed` are the values that `j()` names.
fn wide_row_j_key(
    cell: Cell,
    listed: Option<&HashSet<JValue>>,
    j_name: &str,
) -> Result<WideRowJKey, SessionError> {
    if cell.is_missing() {
        return Err(SessionError::runtime(
            498,
            format!("variable {j_name} contains missing values"),
        ));
    }
    Ok(match cell {
        Cell::Str(bytes) => {
            let text = crate::byte_text::bytes_to_text(&bytes).into_owned();
            if text != text.trim() {
                return Err(SessionError::runtime(
                    498,
                    format!("variable {j_name} contains leading or trailing spaces"),
                ));
            }
            if let Some(set) = listed {
                let cand = JValue::Str(text);
                if set.contains(&cand) {
                    if cand.text().bytes().any(|b| b.is_ascii_whitespace()) {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {j_name} contains embedded spaces"),
                        ));
                    }
                    WideRowJKey::Listed(cand)
                } else {
                    let JValue::Str(raw_str) = cand else {
                        unreachable!();
                    };
                    WideRowJKey::UnlistedStr(raw_str)
                }
            } else {
                if text.bytes().any(|b| b.is_ascii_whitespace()) {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {j_name} contains embedded spaces"),
                    ));
                }
                WideRowJKey::Listed(JValue::Str(text))
            }
        }
        Cell::Num(n) => {
            let v = n.finite().expect("nonmissing");
            if let Some(set) = listed {
                if v.fract() == 0.0 {
                    let cand = JValue::Num(v as i64);
                    if set.contains(&cand) {
                        WideRowJKey::Listed(cand)
                    } else {
                        let norm = if v == 0.0 { 0.0 } else { v };
                        WideRowJKey::UnlistedNum(norm.to_bits())
                    }
                } else {
                    let norm = if v == 0.0 { 0.0 } else { v };
                    WideRowJKey::UnlistedNum(norm.to_bits())
                }
            } else {
                if v.fract() != 0.0 {
                    return Err(SessionError::syntax(format!(
                        "variable {j_name} takes on noninteger values"
                    )));
                }
                WideRowJKey::Listed(JValue::Num(v as i64))
            }
        }
    })
}

/// Whether rows `a` and `b` of `col` hold the same value.
fn same_cell(col: &ColumnData, a: usize, b: usize) -> bool {
    match col {
        ColumnData::Str(col) => col.bytes_at(a) == col.bytes_at(b),
        ColumnData::StrL(values) => values[a].as_bytes() == values[b].as_bytes(),
        _ => Cell::of(col, a) == Cell::of(col, b),
    }
}

fn smallest_integer_type(values: &[JValue]) -> StataStorageType {
    let nums = values.iter().filter_map(|j| match j {
        JValue::Num(v) => Some(*v),
        JValue::Str(_) => None,
    });
    let (lo, hi) = nums.fold((0_i64, 0_i64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    if lo >= -127 && hi <= 100 {
        StataStorageType::Byte
    } else if lo >= -32_767 && hi <= 32_740 {
        StataStorageType::Int
    } else if lo >= -2_147_483_647 && hi <= 2_147_483_620 {
        StataStorageType::Long
    } else {
        StataStorageType::Double
    }
}

fn reshape_long(session: &mut StataSession, mut args: ReshapeArgs) -> Result<(), SessionError> {
    let i_raw = args
        .i_raw
        .as_deref()
        .ok_or_else(|| SessionError::syntax("option i() required"))?;
    let i_vars = resolve_varlist(session.dataset(), i_raw, false)?;
    let j_name = args.j_name.clone().unwrap_or_else(|| "_j".to_string());
    if !is_valid_stata_varname(&j_name) {
        return Err(SessionError::syntax(format!("{j_name} invalid name")));
    }
    if session.dataset().variable(&j_name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {j_name} already defined"),
        ));
    }
    if let Some(ref xi) = args.xi_vars {
        for v in xi {
            if session.dataset().variable(v).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {v} not found"),
                ));
            }
            if i_vars.iter().any(|iv| iv == v) {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {v} already defined"),
                ));
            }
        }
    }
    write_partial_reshape_chars(
        session,
        &[
            (
                "ReS_ver",
                if args.legacy_v1 { "v.1" } else { "v.2" }.to_string(),
            ),
            ("ReS_i", i_vars.join(" ")),
            ("ReS_atwl", args.atwl.clone()),
            (
                "Res_Xi",
                args.xi_vars.as_deref().unwrap_or_default().join(" "),
            ),
        ],
        true,
    );
    if let Some(tokens) = args.j_raw_tokens.take() {
        args.j_list = Some(expand_reshape_j_values(&tokens)?);
    }
    write_partial_reshape_chars(
        session,
        &[
            ("ReS_j", j_name.clone()),
            (
                "ReS_str",
                if args.list_is_string() { "1" } else { "0" }.to_string(),
            ),
            ("ReS_Xij", stubs_text(&args.stubs)),
            (
                "ReS_jv",
                args.j_list.as_deref().unwrap_or_default().join(" "),
            ),
        ],
        false,
    );
    let favor_memory = keep_favor(session, args.favor);
    let string_j = args.list_is_string();
    let listed_slots = args.listed_slots(favor_memory);
    let ds = session.dataset();
    let i_set: HashSet<&str> = i_vars.iter().map(String::as_str).collect();
    let xi_set_early: Option<HashSet<&str>> = args
        .xi_vars
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());

    // Validate target long variable names (syntax, collisions with `i()`/`j()`/`xi`, duplicate
    // target names across stubs). Under `favor speed` with auto-discovered `j`, Stata also rejects
    // any stub whose `@`-stripped base name (`prefix + suffix`) already exists in the dataset
    // before scanning `j`, while allowing `atwl()`-substituted `long_name` to match a wide
    // variable consumed by the reshape (validated post-Phase-2 below).
    let mut seen_long_names: HashSet<String> = HashSet::new();
    for stub in &args.stubs {
        let long_name = stub.long_name();
        if !is_valid_stata_varname(&long_name) {
            return Err(SessionError::syntax(format!("{long_name} invalid name")));
        }
        if long_name == j_name
            || i_set.contains(long_name.as_str())
            || xi_set_early
                .as_ref()
                .is_some_and(|set| set.contains(long_name.as_str()))
            || !seen_long_names.insert(long_name.clone())
        {
            return Err(SessionError::runtime(
                110,
                format!("variable {long_name} already defined"),
            ));
        }
        if !favor_memory && listed_slots.is_none() {
            let base_name = format!("{}{}", stub.prefix, stub.suffix);
            if ds.variable(&base_name).is_some() {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {base_name} already defined"),
                ));
            }
        }
    }

    // Phase 1: discover `j` slots (either explicit `j(var values)` preserving per-slot raw
    // spellings under `favor memory`, or scanned from matching prefix+middle+suffix variable
    // names). Black-box Stata 19.5: when multiple stubs overlap (e.g. `x x2` or `x x_` or
    // `x@ x@y`), each variable is attributed to the LAST stub in command order that matches it
    // with a valid `j` middle (numeric digits in numeric mode, non-empty in string mode).
    let j_slots: Vec<JSlot> = if let Some(slots) = listed_slots {
        slots
    } else {
        let mut discovered: BTreeSet<JValue> = BTreeSet::new();
        let mut saw_candidate = false;
        for var in ds.variables() {
            let name = var.name.as_str();
            for stub in args.stubs.iter().rev() {
                if name.len() <= stub.prefix.len() + stub.suffix.len()
                    || !name.starts_with(&stub.prefix)
                    || !name.ends_with(&stub.suffix)
                {
                    continue;
                }
                let middle = &name[stub.prefix.len()..name.len() - stub.suffix.len()];
                saw_candidate = true;
                if args.string {
                    discovered.insert(JValue::Str(middle.to_string()));
                    break;
                } else if middle.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(v) = middle.parse::<i64>()
                {
                    discovered.insert(JValue::Num(v));
                    break;
                }
            }
        }
        if discovered.is_empty() {
            if saw_candidate {
                return Err(SessionError::runtime(
                    498,
                    format!("{j_name}: j values are not numeric; specify string option"),
                ));
            }
            return Err(SessionError::runtime(
                111,
                format!(
                    "variable {} not found (no xij variables)",
                    args.stubs.first().map_or("", |s| s.raw.as_str())
                ),
            ));
        }
        discovered
            .into_iter()
            .map(|value| {
                let text = value.text();
                JSlot { value, text }
            })
            .collect()
    };

    // Phase 2: bind each `(stub, slot)` strictly by its per-slot wide variable name. Under
    // `favor memory`, explicit spellings (e.g. `j(t 01 1 2)`) bind `x01`, `x1`, `x2` separately
    // and every wide name must be a valid Stata variable name (`r(198)` otherwise); under
    // `favor speed`, numeric `j` uses canonical integer spelling (`x1`, `x2`) and invalid wide
    // names are treated as missing wide columns.
    if favor_memory {
        for stub in &args.stubs {
            for slot in &j_slots {
                let wide = stub.wide_name_with_text(&slot.text);
                if !is_valid_stata_varname(&wide) {
                    return Err(SessionError::syntax(format!("{wide} invalid name")));
                }
            }
        }
    }
    let mut stub_vars: Vec<Vec<Option<&StataVariable>>> = Vec::with_capacity(args.stubs.len());
    for stub in &args.stubs {
        let mut found = Vec::with_capacity(j_slots.len());
        for slot in &j_slots {
            let wide = stub.wide_name_with_text(&slot.text);
            found.push(ds.variable(&wide));
        }
        stub_vars.push(found);
    }

    // Post-Phase-2 existing-variable and sequential-stub collision check (black-box Stata 19.5):
    // Variables dropped by `reshape xi` or legacy `v.1` (`!survives_as_other`) do not collide with
    // `stub.long_name()`.
    // - Under `favor memory`, stubs are validated in command order: a surviving `stub[k].long_name()`
    //   may exist in `ds` iff an earlier stub `i < k` consumes it, AND `stub[k].long_name()` must
    //   not collide with any later stub `m > k`'s wide name for any slot.
    // - Under `favor speed`, a surviving `stub.long_name()` may exist in `ds` iff ANY stub
    //   consumes it as a wide variable for `j_slots`.
    let survives_as_other = |name: &str| -> bool {
        !args.legacy_v1 && xi_set_early.as_ref().is_none_or(|set| set.contains(name))
    };
    if favor_memory {
        let mut consumed_so_far: HashSet<&str> = HashSet::new();
        for (k, (stub, found)) in args.stubs.iter().zip(&stub_vars).enumerate() {
            let long_name = stub.long_name();
            let exists_unconsumed = ds.variable(&long_name).is_some()
                && survives_as_other(&long_name)
                && !consumed_so_far.contains(long_name.as_str());
            let collides_later_wide = args.stubs[k + 1..].iter().any(|later| {
                j_slots
                    .iter()
                    .any(|slot| later.wide_name_with_text(&slot.text) == long_name)
            });
            if exists_unconsumed || collides_later_wide {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {long_name} already defined"),
                ));
            }
            consumed_so_far.extend(found.iter().flatten().map(|v| v.name.as_str()));
        }
    } else {
        let all_consumed: HashSet<&str> = stub_vars
            .iter()
            .flat_map(|found| found.iter().flatten().map(|v| v.name.as_str()))
            .collect();
        for stub in &args.stubs {
            let long_name = stub.long_name();
            if ds.variable(&long_name).is_some()
                && survives_as_other(&long_name)
                && !all_consumed.contains(long_name.as_str())
            {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {long_name} already defined"),
                ));
            }
        }
    }

    let mut long_types = Vec::with_capacity(args.stubs.len());
    for (stub, found) in args.stubs.iter().zip(&stub_vars) {
        let mut types = found.iter().flatten().map(|v| v.storage_type());
        let Some(first) = types.next() else {
            long_types.push(if favor_memory {
                StataStorageType::Byte
            } else {
                StataStorageType::Float
            });
            continue;
        };
        let ty = types
            .try_fold(first, promote_storage_types)
            .ok_or_else(|| {
                SessionError::syntax(format!(
                    "variable {}: string and numeric xij variables may not be combined",
                    stub.raw
                ))
            })?;
        long_types.push(ty);
    }
    let i_idx = resolve_col_indices(ds, &i_vars);
    let i_groups = ds.group_all_rows_sorted_with_threads(&i_idx, session.processors());
    if i_groups.is_empty() && !favor_memory {
        return Err(SessionError::runtime(3301, "no observations"));
    }
    if i_groups.iter().any(|g| g.len() > 1) {
        // Under `favor speed`, Stata detects duplicates by sorting on i() in place; under
        // `favor memory`, it preserves the original dataset order and `: sortedby`.
        if !favor_memory {
            crate::commands::data::exec_sort(session, &i_vars.join(" "))?;
        }
        return Err(SessionError::runtime(
            9,
            format!(
                "variable {} does not uniquely identify the observations",
                i_vars.join(" ")
            ),
        ));
    }
    let n_j = j_slots.len();
    // Output rows in `reshape long` are always sorted by `(i_vars..., j_name)`. Under
    // `favor memory`, Stata transforms `j_last` in place and appends earlier slices in reverse
    // order (`n_j-1`, `n_j-2`, ..., `0`) before sorting, so tied `j` spellings (e.g. `001 01 1`)
    // appear in reverse listed order (`1`, `01`, `001`).
    let mut row_slot_indices: Vec<usize> = if favor_memory {
        (0..n_j).rev().collect()
    } else {
        (0..n_j).collect()
    };
    if favor_memory {
        row_slot_indices.sort_by(|&a, &b| j_slots[a].value.cmp(&j_slots[b].value));
    }
    let wide_rows: Vec<usize> = (0..i_groups.len()).map(|g| i_groups.first_row(g)).collect();
    let n_long = wide_rows.len() * n_j;
    // Stata sorts the wide data by `i()`, the values of `j()`, and the long data.
    session.skip_sort(if n_j > 1 { n_j } else { 0 });
    if !ds.rows_in_order(&i_idx, session.processors()) {
        session.skip_sort(ds.n_obs() + n_long);
    }
    let src_rows: Vec<Option<usize>> = wide_rows
        .iter()
        .flat_map(|&r| std::iter::repeat_n(Some(r), n_j))
        .collect();

    let mut chars = ds.all_characteristics_raw_bytes();
    let mut vars: Vec<StataVariable> = Vec::new();
    for name in &i_vars {
        let var = ds.variable(name).expect("resolved");
        vars.push(var_like(var, gather_column(var.data(), &src_rows)));
    }
    let j_data = if string_j {
        let j_bytes: Vec<Vec<u8>> = j_slots
            .iter()
            .map(|slot| crate::byte_text::text_to_bytes(&slot.value.text()).into_owned())
            .collect();
        let width = if n_long == 0 {
            32
        } else {
            j_bytes
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(1)
                .clamp(1, usize::from(crate::dataset::MAX_FIXED_STR_WIDTH))
        };
        let mut col = crate::dataset::FixedStrColumn::with_capacity(
            u16::try_from(width).expect("clamped width"),
            n_long,
        );
        for row in 0..n_long {
            col.push_clipped_bytes(&j_bytes[row_slot_indices[row % n_j]]);
        }
        ColumnData::Str(col)
    } else {
        let j_vals_only: Vec<JValue> = j_slots.iter().map(|s| s.value.clone()).collect();
        let ty = if n_long == 0 {
            StataStorageType::Double
        } else {
            smallest_integer_type(&j_vals_only)
        };
        let mut col = ColumnData::empty_of_type(ty, n_long);
        for row in 0..n_long {
            if let JValue::Num(v) = j_slots[row_slot_indices[row % n_j]].value {
                col.set_value(row, StataValue::Numeric(StataNum::from_f64(v as f64)))?;
            }
        }
        col
    };
    let mut j_var = StataVariable::new(j_name.clone(), j_data);
    if favor_memory && !string_j {
        j_var.display_format = "%10.0g".to_string();
    }
    if let Some(j_label_raw) = chars.remove(&(CHAR_TARGET_DTA.to_string(), "__JVarLab".to_string()))
    {
        j_var.set_label_bytes(Some(j_label_raw));
    }
    let mut j_value_label = None;
    if !string_j {
        let mut take = |name: &str| chars.remove(&(CHAR_TARGET_DTA.to_string(), name.to_string()));
        if let Some(name) = take("__JValLabName") {
            let name = crate::byte_text::bytes_to_text(&name).into_owned();
            j_value_label = Some((name, take("__JValLab")));
        }
    }
    vars.push(j_var);
    let mut wide_names: HashSet<&str> = HashSet::new();
    let var_pos: HashMap<&str, usize> = ds
        .variables()
        .iter()
        .enumerate()
        .map(|(i, v)| (v.name.as_str(), i))
        .collect();
    let mut built_stubs: Vec<((usize, usize, usize), StataVariable)> =
        Vec::with_capacity(args.stubs.len());
    let orig_chars_by_var: HashMap<String, Vec<(String, Vec<u8>)>> = {
        let mut map: HashMap<String, Vec<(String, Vec<u8>)>> = HashMap::new();
        for ((t, cname), val) in &chars {
            if t != CHAR_TARGET_DTA {
                map.entry(t.clone())
                    .or_default()
                    .push((cname.clone(), val.clone()));
            }
        }
        map
    };
    let mut propagated_long_chars: Vec<((String, String), Vec<u8>)> = Vec::new();
    for si in 0..args.stubs.len() {
        let stub = &args.stubs[si];
        let found = &stub_vars[si];
        let ty = &long_types[si];
        let casted: Vec<Option<ColumnData>> = found
            .iter()
            .map(|opt_v| opt_v.map(|v| cast_column(v.data(), *ty)).transpose())
            .collect::<Result<_, _>>()?;
        let mut col = ColumnData::empty_of_type(*ty, n_long);
        for (row, src) in src_rows.iter().enumerate() {
            if let (Some(source), Some(r)) = (&casted[row_slot_indices[row % n_j]], src) {
                col.set_value(row, source.get(*r).expect("row in range"))?;
            }
        }
        let meta_src = if favor_memory {
            found.last().and_then(|opt_v| *opt_v)
        } else {
            found.iter().rev().flatten().copied().next()
        };
        let long_name = stub.long_name();
        let label_raw = take_long_label(&mut chars, &long_name);
        // Black-box Stata 19.5: `reshape long` merges non-note characteristics from wide stub
        // variables in listed slot order onto the long variable (later overwrites earlier on
        // collision), appends and deduplicates `note0`/`note1`.. notes in reverse listed slot
        // order under `favor memory` (forward sorted slot order under `favor speed`), and drops
        // consumed wide variables' characteristics (except those retained by `i()` or `Res_Xi`).
        let mut merged_stub_chars: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut merged_notes_map: BTreeMap<(String, String), Vec<u8>> = BTreeMap::new();
        for wvar in found.iter().flatten() {
            if let Some(entries) = orig_chars_by_var.get(&wvar.name) {
                for (cname, val) in entries {
                    if !is_note_char_name(cname) {
                        merged_stub_chars.insert(cname.clone(), val.clone());
                    }
                }
            }
        }
        let note_wvars: Vec<&StataVariable> = if favor_memory {
            found.iter().rev().flatten().copied().collect()
        } else {
            found.iter().flatten().copied().collect()
        };
        for wvar in note_wvars {
            if let Some(entries) = orig_chars_by_var.get(&wvar.name) {
                let mut wvar_note_chars: BTreeMap<(String, String), Vec<u8>> = BTreeMap::new();
                for (cname, val) in entries {
                    if is_note_char_name(cname) {
                        wvar_note_chars.insert((long_name.clone(), cname.clone()), val.clone());
                    }
                }
                if !wvar_note_chars.is_empty() {
                    merge_notes_into(&mut merged_notes_map, &long_name, &wvar_note_chars);
                }
            }
        }
        for (cname, val) in merged_stub_chars {
            propagated_long_chars.push(((long_name.clone(), cname), val));
        }
        for (k, val) in merged_notes_map {
            propagated_long_chars.push((k, val));
        }
        let long_fmt = match meta_src {
            Some(v) if favor_memory && ty.is_string() && *ty != v.storage_type() => {
                widen_string_format(&v.display_format, *ty)
            }
            Some(v) => v.display_format.clone(),
            None => ty.default_format(),
        };
        let mut long_var = StataVariable::with_metadata(
            long_name,
            None,
            long_fmt,
            meta_src.and_then(|v| v.value_label_name.clone()),
            col,
        );
        long_var.set_label_bytes(label_raw);
        let sort_key = found
            .last()
            .and_then(|opt_v| *opt_v)
            .and_then(|v| var_pos.get(v.name.as_str()).copied())
            .map_or((1usize, 0usize, si), |pos| (0usize, 0usize, pos));
        wide_names.extend(found.iter().flatten().map(|v| v.name.as_str()));
        built_stubs.push((sort_key, long_var));
    }
    let xi_set: Option<HashSet<&str>> = args
        .xi_vars
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    // Black-box Stata 19.5: under `favor memory` (`c(userversion) < 19`, `c(version) <= 10`, or
    // explicit `reshape favor memory`), each reshaped stub that has a wide variable at `j_last`
    // takes that variable's dataset position (interleaved with unchanged variables), stubs
    // missing at `j_last` follow in stub order, and `reshape xi` columns that were consumed at
    // `j_last` (but survive in an earlier slice) are appended at the end (or omitted completely
    // if consumed in every `j` slot); under `favor speed`, reshaped stubs appear in command order
    // before unchanged variables.
    let consumed_in_all_slots = |name: &str| -> bool {
        n_j > 0
            && (0..n_j).all(|slot_idx| {
                stub_vars
                    .iter()
                    .any(|found| found[slot_idx].is_some_and(|w| w.name == name))
            })
    };
    let keep_long_other = |name: &str| -> bool {
        if i_set.contains(name) {
            return false;
        }
        match &xi_set {
            // Black-box Stata 19.5: explicit `_dta[Res_Xi]` retains listed variables even if they
            // also matched a wide stub column, except under `favor memory` when consumed in every
            // `j` slot (no slice retains the column).
            Some(set) => set.contains(name) && !(favor_memory && consumed_in_all_slots(name)),
            None => !wide_names.contains(name),
        }
    };
    chars.retain(|(t, _), _| {
        t == CHAR_TARGET_DTA
            || i_set.contains(t.as_str())
            || (!args.legacy_v1 && keep_long_other(t.as_str()))
    });
    for (k, v) in propagated_long_chars {
        chars.insert(k, v);
    }
    if args.legacy_v1 {
        // Legacy v.1 mode (`reshape groups`/`vars`/`cons`): keep only `i`, `j`, and stubs.
        vars.extend(built_stubs.into_iter().map(|(_, v)| v));
    } else if favor_memory {
        let mut interleaved: Vec<((usize, usize, usize), StataVariable)> = built_stubs;
        for (pos, var) in ds.variables().iter().enumerate() {
            if !keep_long_other(var.name.as_str()) {
                continue;
            }
            // Black-box Stata 19.5: under `favor memory`, when `reshape xi` retains a wide stub
            // column (e.g. `x1`), rows belonging to any `j` slot where it was consumed into a
            // stub have it set to missing while surviving slots keep its wide value. Columns
            // consumed at `j_last` are appended after all `j_last` columns/stubs in reverse-slice
            // append order.
            let (sort_key, col) = if wide_names.contains(var.name.as_str()) {
                let consumed_at_last = n_j > 0
                    && stub_vars
                        .iter()
                        .any(|found| found[n_j - 1].is_some_and(|w| w.name == var.name));
                let key = if consumed_at_last {
                    let first_append_rank = (0..n_j - 1)
                        .rev()
                        .enumerate()
                        .find(|&(_, slot_idx)| {
                            !stub_vars
                                .iter()
                                .any(|found| found[slot_idx].is_some_and(|w| w.name == var.name))
                        })
                        .map_or(n_j, |(rank, _)| rank);
                    (2usize, first_append_rank, pos)
                } else {
                    (0usize, 0usize, pos)
                };
                let masked_rows: Vec<Option<usize>> = src_rows
                    .iter()
                    .enumerate()
                    .map(|(row, &src)| {
                        let slot_idx = row_slot_indices[row % n_j];
                        let consumed_in_slot = stub_vars
                            .iter()
                            .any(|found| found[slot_idx].is_some_and(|w| w.name == var.name));
                        if consumed_in_slot { None } else { src }
                    })
                    .collect();
                (key, gather_column(var.data(), &masked_rows))
            } else {
                ((0usize, 0usize, pos), gather_column(var.data(), &src_rows))
            };
            interleaved.push((sort_key, var_like(var, col)));
        }
        interleaved.sort_by_key(|(key, _)| *key);
        vars.extend(interleaved.into_iter().map(|(_, v)| v));
    } else {
        vars.extend(built_stubs.into_iter().map(|(_, v)| v));
        for var in ds.variables() {
            if !keep_long_other(var.name.as_str()) {
                continue;
            }
            vars.push(var_like(var, gather_column(var.data(), &src_rows)));
        }
    }
    let long_j_texts: Vec<String> = j_slots.iter().map(|s| s.text.clone()).collect();
    set_reshape_chars(
        &mut chars,
        &i_vars,
        &j_name,
        string_j,
        &args.stubs,
        &long_j_texts,
        args.j_list.as_deref(),
        args.legacy_v1,
        true,
        &args.atwl,
        args.xi_vars.as_deref(),
    );
    let mut sort_keys = i_vars.clone();
    sort_keys.push(j_name.clone());
    let stored_name_vars: Vec<(String, String)> = ds
        .stored_samples()
        .keys()
        .map(|name| {
            let var_name = session
                .stored_estimates()
                .get(name)
                .map_or_else(|| format!("_est_{name}"), |s| s.effective_sample_var());
            (name.clone(), var_name)
        })
        .collect();
    let mut long = Assembly {
        n_obs: n_long,
        vars,
        label: ds.dataset_label_raw_bytes().map(<[u8]>::to_vec),
        value_labels: ds.shared_value_labels(),
        chars: chars.into(),
        sort_keys: sort_keys.clone(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    for (name, mask) in masks_from_physical(&long, &stored_name_vars) {
        long.set_stored_sample_tristate(name, &mask)?;
    }
    long.set_sort_keys(sort_keys);
    if !favor_memory {
        detach_undefined_value_labels(&mut long)?;
        // Those of the wide variables stay, even if no long variable has them, but not those of
        // variables that `reshape xi` leaves out.
        let stays = |name: &str| {
            let is_listed = |set: &HashSet<&str>| set.contains(name);
            i_set.contains(name)
                || wide_names.contains(name)
                || xi_set.as_ref().is_none_or(is_listed)
        };
        drop_unattached_value_labels(&mut long, &attached_value_labels(ds, stays));
    }
    if let Some((name, noted)) = j_value_label {
        long.set_variable_value_label(&j_name, Some(name.clone()))?;
        // One of that name that is still there stays as it is.
        let noted = noted.filter(|_| !long.value_labels().contains_key(&name));
        // A new definition also widens the formats of other variables that have the label.
        let only_var = noted.is_none().then_some(j_name.as_str());
        if let Some(noted) = noted {
            long.define_value_label_raw(name.clone(), parse_j_value_label(&noted));
        }
        crate::commands::vars_egen::fix_label_formats(&mut long, &name, only_var);
    }
    session.set_dataset(long);
    Ok(())
}

fn reshape_wide(session: &mut StataSession, mut args: ReshapeArgs) -> Result<(), SessionError> {
    let i_raw = args
        .i_raw
        .as_deref()
        .ok_or_else(|| SessionError::syntax("option i() required"))?;
    let j_raw = args
        .j_name
        .clone()
        .ok_or_else(|| SessionError::syntax("option j() required"))?;
    let i_vars = resolve_varlist(session.dataset(), i_raw, false)?;
    let j_name = if session.dataset().variable(&j_raw).is_some() {
        j_raw
    } else {
        let resolved = resolve_varlist(session.dataset(), &j_raw, false)?;
        if resolved.len() != 1 {
            return Err(SessionError::runtime(
                111,
                format!("variable {j_raw} not found"),
            ));
        }
        resolved.into_iter().next().expect("len == 1")
    };
    if let Some(ref xi) = args.xi_vars {
        for v in xi {
            if session.dataset().variable(v).is_none() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {v} not found"),
                ));
            }
            if i_vars.iter().any(|iv| iv == v) {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {v} already defined"),
                ));
            }
        }
    }
    write_partial_reshape_chars(
        session,
        &[
            (
                "ReS_ver",
                if args.legacy_v1 { "v.1" } else { "v.2" }.to_string(),
            ),
            ("ReS_i", i_vars.join(" ")),
            ("ReS_atwl", args.atwl.clone()),
            (
                "Res_Xi",
                args.xi_vars.as_deref().unwrap_or_default().join(" "),
            ),
        ],
        true,
    );
    if let Some(tokens) = args.j_raw_tokens.take() {
        args.j_list = Some(expand_reshape_j_values(&tokens)?);
    }
    let effective_string = args.list_is_string();
    let j_is_string = session
        .dataset()
        .variable(&j_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {j_name} not found")))?
        .storage_type()
        .is_string();
    if j_is_string != effective_string {
        return Err(SessionError::type_mismatch(if j_is_string {
            format!("variable {j_name} is string; specify string option")
        } else {
            format!("variable {j_name} is numeric; string option not allowed")
        }));
    }
    let favor_memory = keep_favor(session, args.favor);
    // Direct `reshape wide <varlist>, ...` (without `@` placeholders or `atwl()`) expands full
    // Stata varlists: wildcards (`*`, `?`, `~`), `_all`, dash ranges (`a-b` / `a - b` with
    // abbreviated endpoints), grouping parentheses, and unique prefix abbreviations. Stepwise
    // `reshape xij` + bare `reshape wide` (`from_chars == true`) and any stub list containing `@`
    // match stub long names literally.
    if !args.from_chars && args.atwl.is_empty() && !args.raw_stubs_text.contains('@') {
        match expand_reshape_wide_varlist(session.dataset(), &args.raw_stubs_text, favor_memory) {
            Ok(expanded) => {
                args.stubs = expanded
                    .into_iter()
                    .map(|name| Stub {
                        raw: name.clone(),
                        prefix: name,
                        suffix: String::new(),
                        atwl: String::new(),
                    })
                    .collect();
            }
            Err((err, clear_xij)) => {
                let names = args.raw_stubs_text.split_whitespace();
                keep_reshape_labels(session, &j_name, names.map(str::to_string), favor_memory);
                write_partial_reshape_chars(
                    session,
                    &[
                        ("ReS_j", j_name),
                        (
                            "ReS_str",
                            if effective_string { "1" } else { "0" }.to_string(),
                        ),
                        (
                            "ReS_Xij",
                            if clear_xij {
                                String::new()
                            } else {
                                args.raw_stubs_text.clone()
                            },
                        ),
                        (
                            "ReS_jv",
                            args.j_list.as_deref().unwrap_or_default().join(" "),
                        ),
                    ],
                    false,
                );
                return Err(err);
            }
        }
    }
    write_partial_reshape_chars(
        session,
        &[
            ("ReS_j", j_name.clone()),
            (
                "ReS_str",
                if effective_string { "1" } else { "0" }.to_string(),
            ),
            ("ReS_Xij", stubs_text(&args.stubs)),
            (
                "ReS_jv",
                args.j_list.as_deref().unwrap_or_default().join(" "),
            ),
        ],
        false,
    );
    let long_names = args.stubs.iter().map(Stub::long_name);
    keep_reshape_labels(session, &j_name, long_names, favor_memory);
    // Validate non-expanded stubs (`@`, `atwl()`, or stepwise `from_chars`):
    // - Under `favor speed`: scan all stub long names with Pass-2 first (`c*` -> `r(101)`,
    //   `a*` -> `r(111)`, `(a1@)`/`1bad@`/`a.b@` -> `r(198)`), then fail missing exact column
    //   (that abbreviated another column like `alpha` -> `alpha_one`) with `r(3500)`.
    // - Under `favor memory`: invalid syntax (`(a1@)`/`1bad@`/`.a1@` -> `r(198)`, non-leading
    //   `.` like `a.b@` -> `r(101)`, dash range ascending -> `r(198)` vs descending/missing ->
    //   `r(111)`, 1-match `c*` -> `r(198)`, 0/2+-match globs -> `r(111)`) fails upfront; a
    //   missing exact stub (including `if` or `_cons`/`_n` system names) that uniquely
    //   abbreviates an existing column is deferred until after `N == 0` / constancy (`r(9)`
    //   takes precedence) and then fails only when at least one listed `j` value is observed.
    let mut deferred_if_err_mem: Option<SessionError> = None;
    let mut deferred_stub_err_mem: Option<SessionError> = None;
    {
        let ds = session.dataset();
        if !favor_memory {
            for stub in &args.stubs {
                let name = stub.long_name();
                if ds.variable(&name).is_none()
                    && let Some(err) = classify_reshape_wide_varlist_error_opt(ds, &name)
                {
                    return Err(err);
                }
            }
            for stub in &args.stubs {
                let name = stub.long_name();
                if ds.variable(&name).is_none() {
                    return Err(SessionError::runtime(
                        3500,
                        format!("variable {name} not found"),
                    ));
                }
            }
        } else {
            for stub in &args.stubs {
                let name = stub.long_name();
                if ds.variable(&name).is_some() {
                    continue;
                }
                if is_reshape_wide_forbidden_keyword(&name)
                    && let Some(err) = classify_reserved_reshape_stub(ds, &name, true)
                {
                    if name == "if" && abbreviated_variable_index(ds, &name).is_ok() {
                        if deferred_if_err_mem.is_none() {
                            deferred_if_err_mem = Some(err);
                        }
                        continue;
                    }
                    return Err(err);
                }
                if !crate::commands::is_valid_stata_name_syntax(&name) {
                    if has_factor_dot_mem(&name) {
                        return Err(SessionError::runtime(101, format!("{name} invalid name")));
                    }
                    // Identifier immediately followed by `(` or `)` (e.g. `foo(bar)@`, `a1(b1)@`,
                    // `foo(a-b)@`, `if(bar)@`, `in(bar)@`) checked before dash-range splitting.
                    let mut ident_end = 0usize;
                    for (byte_idx, ch) in name.char_indices() {
                        let valid = if byte_idx == 0 {
                            ch.is_ascii_alphabetic() || ch == '_' || !ch.is_ascii()
                        } else {
                            ch.is_ascii_alphanumeric() || ch == '_' || !ch.is_ascii()
                        };
                        if valid {
                            ident_end = byte_idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    if ident_end > 0 {
                        let ident = &name[..ident_end];
                        let tail = &name[ident_end..];
                        if tail.starts_with('(') {
                            return Err(classify_ident_lparen_mem(ds, ident, tail));
                        }
                        if tail.starts_with(')') {
                            return Err(SessionError::runtime(101, format!("{name} invalid name")));
                        }
                    }
                    if name.starts_with('(') {
                        return Err(SessionError::syntax(format!("{name} invalid name")));
                    }
                    if let Some((lhs, rhs)) = name.split_once('-') {
                        if lhs.is_empty() || rhs.contains('-') {
                            return Err(SessionError::syntax(format!("{name} invalid name")));
                        }
                        if lhs.contains('*') || lhs.contains('?') {
                            if !ds
                                .variables()
                                .iter()
                                .any(|v| crate::commands::wildcard_match(lhs, &v.name))
                            {
                                return Err(SessionError::runtime(
                                    111,
                                    format!("variable {lhs} not found"),
                                ));
                            }
                            return Err(SessionError::syntax(format!("{name} invalid name")));
                        }
                        if !lhs.contains('~') && !crate::commands::is_valid_stata_name_syntax(lhs) {
                            return Err(SessionError::syntax(format!("{name} invalid name")));
                        }
                        if rhs.is_empty() {
                            return Err(SessionError::runtime(
                                111,
                                format!("variable {name} not found"),
                            ));
                        }
                        if rhs.contains('*')
                            || rhs.contains('?')
                            || (!rhs.contains('~')
                                && !crate::commands::is_valid_stata_name_syntax(rhs))
                        {
                            return Err(SessionError::syntax(format!("{name} invalid name")));
                        }
                        return Err(
                            match (
                                resolve_reshape_wide_single_var(ds, lhs),
                                resolve_reshape_wide_single_var(ds, rhs),
                            ) {
                                (Ok(s_idx), Ok(e_idx)) if s_idx <= e_idx => {
                                    SessionError::syntax(format!("{name} invalid name"))
                                }
                                _ => {
                                    SessionError::runtime(111, format!("variable {name} not found"))
                                }
                            },
                        );
                    }
                    if (name.contains('*') || name.contains('?'))
                        && !ds
                            .variables()
                            .iter()
                            .any(|v| crate::commands::wildcard_match(&name, &v.name))
                    {
                        return Err(SessionError::runtime(
                            111,
                            format!("variable {name} not found"),
                        ));
                    }
                    return Err(match classify_reshape_wide_varlist_error_opt(ds, &name) {
                        Some(err) if err.rc() == 101 => {
                            SessionError::syntax(format!("{name} invalid name"))
                        }
                        Some(err) => err,
                        None => SessionError::syntax(format!("{name} invalid name")),
                    });
                }
                if abbreviated_variable_index(ds, &name).is_err() {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {name} not found"),
                    ));
                }
                if deferred_stub_err_mem.is_none() {
                    deferred_stub_err_mem = Some(SessionError::runtime(
                        111,
                        format!("variable {name} not found"),
                    ));
                }
            }
        }
    }
    if session.dataset().n_obs() == 0 {
        if args.j_list.is_none() {
            return Err(SessionError::runtime(
                if favor_memory { 498 } else { 3200 },
                "no observations",
            ));
        }
        let (has_n0_extra, extra_sort_order, surviving_owned) = {
            let ds = session.dataset();
            let i_set_n0: HashSet<&str> = i_vars.iter().map(String::as_str).collect();
            let long_names_n0: Vec<String> = args
                .stubs
                .iter()
                .map(Stub::long_name)
                .filter(|n| ds.variable(n).is_some())
                .collect();
            let removed_n0: HashSet<&str> = std::iter::once(j_name.as_str())
                .chain(long_names_n0.iter().map(String::as_str))
                .collect();
            let xi_set_n0: Option<HashSet<&str>> = args
                .xi_vars
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            let others_names: Vec<String> = if args.legacy_v1 {
                Vec::new()
            } else {
                ds.variables()
                    .iter()
                    .filter(|v| {
                        if i_set_n0.contains(v.name.as_str()) {
                            return false;
                        }
                        match &xi_set_n0 {
                            Some(set) => set.contains(v.name.as_str()),
                            None => !removed_n0.contains(v.name.as_str()),
                        }
                    })
                    .map(|v| v.name.clone())
                    .collect()
            };
            let has_extra = !args.legacy_v1
                && (!others_names.is_empty()
                    || ds.variables().iter().any(|v| {
                        !i_set_n0.contains(v.name.as_str()) && !removed_n0.contains(v.name.as_str())
                    }));
            let mut order = i_vars.clone();
            order.extend(others_names.iter().cloned());
            order.push(j_name.clone());
            let surviving: HashSet<String> = i_vars.iter().cloned().chain(others_names).collect();
            (has_extra, order, surviving)
        };
        if has_n0_extra {
            if !favor_memory {
                crate::commands::data::exec_sort(session, &extra_sort_order.join(" "))?;
            }
            return Err(SessionError::runtime(9, "no observations"));
        }
        if !favor_memory {
            let mut ij_order = i_vars.clone();
            ij_order.push(j_name.clone());
            crate::commands::data::exec_sort(session, &ij_order.join(" "))?;
            let surviving_refs: HashSet<&str> =
                surviving_owned.iter().map(String::as_str).collect();
            check_listed_wide_names(&args, &surviving_refs, false)?;
            return Err(SessionError::runtime(3200, "no observations"));
        }
    }
    let ds = session.dataset();
    let j_var = ds.variable(&j_name).expect("checked above");
    let found_long_vars: Vec<Option<&StataVariable>> = args
        .stubs
        .iter()
        .map(|stub| ds.variable(&stub.long_name()))
        .collect();
    let removed: HashSet<&str> = std::iter::once(j_name.as_str())
        .chain(found_long_vars.iter().flatten().map(|v| v.name.as_str()))
        .collect();
    let i_set: HashSet<&str> = i_vars.iter().map(String::as_str).collect();
    let xi_set: Option<HashSet<&str>> = args
        .xi_vars
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    let others: Vec<&StataVariable> = if args.legacy_v1 {
        Vec::new()
    } else {
        ds.variables()
            .iter()
            .filter(|v| {
                if i_set.contains(v.name.as_str()) {
                    return false;
                }
                match &xi_set {
                    // Black-box Stata 19.5: explicit `_dta[Res_Xi]` includes listed `j`/`xij`
                    // variables in the constancy check (`r(9)` if varying, retained if constant).
                    Some(set) => set.contains(v.name.as_str()),
                    None => !removed.contains(v.name.as_str()),
                }
            })
            .collect()
    };
    let surviving_vars: HashSet<&str> = i_set
        .iter()
        .copied()
        .chain(others.iter().map(|v| v.name.as_str()))
        .collect();
    let listed_filter: Option<HashSet<JValue>> =
        args.listed_values().map(|vals| vals.into_iter().collect());
    // The rows of each value of `j()`. The first row that is not allowed decides the error.
    let j_groups = StataDataset::group_variables_all_rows_sorted_with_threads(
        ds.variables(),
        ds.n_obs(),
        &resolve_col_indices(ds, std::slice::from_ref(&j_name)),
        session.processors(),
    );
    let mut groups_of_key: HashMap<WideRowJKey, Vec<usize>> = HashMap::new();
    let mut first_error: Option<(usize, SessionError)> = None;
    for (at, rows) in j_groups.iter().enumerate() {
        let cell = Cell::of(j_var.data(), rows[0]);
        match wide_row_j_key(cell, listed_filter.as_ref(), &j_name) {
            Ok(key) => groups_of_key.entry(key).or_default().push(at),
            Err(err) => {
                if first_error.as_ref().is_none_or(|(row, _)| rows[0] < *row) {
                    first_error = Some((rows[0], err));
                }
            }
        }
    }
    if let Some((_, err)) = first_error {
        return Err(err);
    }
    let rows_of_key = |key: &WideRowJKey| {
        let groups = groups_of_key.get(key).into_iter().flatten();
        groups.flat_map(|&at| j_groups.group(at).iter().copied())
    };
    let j_values: Vec<JValue> = groups_of_key
        .keys()
        .filter_map(|k| match k {
            WideRowJKey::Listed(j) => Some(j.clone()),
            WideRowJKey::UnlistedNum(_) | WideRowJKey::UnlistedStr(_) => None,
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let i_idx = resolve_col_indices(ds, &i_vars);
    let groups = ds.group_all_rows_sorted_with_threads(&i_idx, session.processors());
    let mut group_of_row = vec![0; ds.n_obs()];
    for (at, group) in groups.iter().enumerate() {
        for &row in group {
            group_of_row[row] = at;
        }
    }
    let mut last_key = vec![usize::MAX; groups.len()];
    let duplicate = groups_of_key.keys().enumerate().any(|(at, key)| {
        rows_of_key(key).any(|row| std::mem::replace(&mut last_key[group_of_row[row]], at) == at)
    });
    // Under `favor speed`, Stata detects both rc-9 conditions by sorting in place; under
    // `favor memory`, it preserves the original dataset order and `: sortedby`.
    if duplicate {
        if !favor_memory {
            let mut order = i_vars.clone();
            order.push(j_name.clone());
            crate::commands::data::exec_sort(session, &order.join(" "))?;
        }
        return Err(SessionError::runtime(
            9,
            format!(
                "values of variable {j_name} not unique within {}",
                i_vars.join(" ")
            ),
        ));
    }
    let not_constant = others.iter().find(|var| {
        let differs = |group: &[usize]| {
            let (first, rest) = group.split_first().expect("not empty");
            rest.iter().any(|&row| !same_cell(var.data(), row, *first))
        };
        groups.iter().any(differs)
    });
    if let Some(var) = not_constant {
        let message = format!(
            "variable {} not constant within {}",
            var.name,
            i_vars.join(" ")
        );
        if !favor_memory {
            let mut order = i_vars.clone();
            order.extend(others.iter().map(|v| v.name.clone()));
            order.push(j_name.clone());
            crate::commands::data::exec_sort(session, &order.join(" "))?;
        }
        return Err(SessionError::runtime(9, message));
    }
    let observed_set: HashSet<&JValue> = j_values.iter().collect();
    if favor_memory {
        // Under `favor memory`, `if`/`if@` syntax error (`r(198)`) fires right after constancy
        // even when `observed_set` is empty (including `N == 0` `legacy_v1`), `j_name` is dropped
        // on `N > 0` even when `observed_set` is empty (`reshape xi <j_name>` -> `r(111)`), while
        // missing exact stubs and `xij` stubs only fail when at least one listed `j` is observed.
        if let Some(err) = deferred_if_err_mem {
            return Err(err);
        }
        if ds.n_obs() > 0 && others.iter().any(|v| v.name == j_name) {
            return Err(SessionError::runtime(
                111,
                format!("variable {j_name} not found"),
            ));
        }
        if !observed_set.is_empty() {
            if let Some(err) = deferred_stub_err_mem {
                return Err(err);
            }
            if let Some(var) = others.iter().find(|v| removed.contains(v.name.as_str())) {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {} not found", var.name),
                ));
            }
        }
    }
    // Stata sorts by `i()`, by `i()` and `j()`, by `j()` and `i()`, each time from the order of the
    // data, and the values of `j()`.
    let i_keys = resolve_col_indices(ds, &i_vars);
    let j_key = resolve_col_indices(ds, std::slice::from_ref(&j_name));
    session.inner_sort(&i_keys);
    session.inner_sort(&[i_keys.as_slice(), &j_key].concat());
    session.inner_sort(&[j_key.as_slice(), &i_keys].concat());
    session.skip_sort(if observed_set.len() > 1 {
        observed_set.len()
    } else {
        0
    });
    if args.j_list.is_some() {
        check_listed_wide_names(&args, &surviving_vars, favor_memory)?;
    }
    // Build per-slot wide columns and `_dta[ReS_Xij_wide*]` lists:
    // - Under `favor memory`, explicit `j()` preserves exact user-listed order and distinct
    //   spellings (`01` and `1` create distinct columns `x01` and `x1`) while deduplicating
    //   identical spellings on first sight (`b a b` creates `xb xa` while keeping `"xb xa xb"`
    //   in `ReS_Xij_wide*`).
    // - Under `favor speed` with explicit `j(var values)`, Stata 19.5 materializes only the
    //   longest common prefix `P = sorted_listed[..p]` matching `j_values[..p]` (storing those
    //   canonical wide columns in `_dta[ReS_Xij_wide*]`), then reorders columns via `j_list[..p]`
    //   against the materialized wide dataset (respecting `set varabbrev` and surviving `others`).
    let wide_char_slots: Vec<JSlot> = if favor_memory {
        if let Some(listed_slots) = args.listed_slots(true) {
            if observed_set.is_empty() {
                listed_slots
            } else {
                listed_slots
                    .into_iter()
                    .filter(|slot| observed_set.contains(&slot.value))
                    .collect()
            }
        } else {
            j_values
                .iter()
                .map(|j| JSlot {
                    value: j.clone(),
                    text: j.text(),
                })
                .collect()
        }
    } else if let Some(sorted_listed) = args.listed_values() {
        let p = sorted_listed
            .iter()
            .zip(&j_values)
            .take_while(|(l, o)| l == o)
            .count();
        if j_values.is_empty() && sorted_listed.len() == 1 && ds.n_obs() > 0 {
            // Black-box Stata 19.5; two such values give data without any `xij`.
            let message = "no observation has the listed value of j";
            return Err(SessionError::runtime(3202, message));
        }
        sorted_listed
            .into_iter()
            .take(p)
            .map(|j| {
                let text = j.text();
                JSlot { value: j, text }
            })
            .collect()
    } else {
        j_values
            .iter()
            .map(|j| JSlot {
                value: j.clone(),
                text: j.text(),
            })
            .collect()
    };
    let wide_col_slots: Vec<JSlot> = if observed_set.is_empty() {
        Vec::new()
    } else if favor_memory {
        let mut seen_texts: HashSet<String> = HashSet::new();
        wide_char_slots
            .iter()
            .filter(|slot| seen_texts.insert(slot.text.clone()))
            .cloned()
            .collect()
    } else {
        wide_char_slots.clone()
    };

    // Validate generated wide variable names:
    // - Under `favor memory`, stubs are checked sequentially in command order (`reshape wide x x1`
    //   returns `r(110)` when `x` generates `x1` before later stub `x1` is consumed, whereas
    //   `reshape wide x1 x` succeeds); collisions with `i()` or across stubs return `r(110)`,
    //   while collisions with existing constant `others` / `xi` columns overwrite them (`rc = 0`).
    // - Under `favor speed`, collisions with any surviving variable (`i()` or `others`) or across
    //   stubs return `r(110)`.
    let mut seen_wide: HashSet<String> = HashSet::new();
    if favor_memory {
        for (k, stub) in args.stubs.iter().enumerate() {
            let later_longs: HashSet<String> =
                args.stubs[k + 1..].iter().map(Stub::long_name).collect();
            for slot in &wide_col_slots {
                let wide = stub.wide_name_with_text(&slot.text);
                if !is_valid_stata_varname(&wide) {
                    return Err(SessionError::syntax(format!(
                        "{wide} invalid variable name"
                    )));
                }
                if i_set.contains(wide.as_str())
                    || later_longs.contains(&wide)
                    || !seen_wide.insert(wide.clone())
                {
                    return Err(SessionError::runtime(
                        110,
                        format!("variable {wide} already defined"),
                    ));
                }
            }
        }
    } else {
        for slot in &wide_col_slots {
            for stub in &args.stubs {
                let wide = stub.wide_name_with_text(&slot.text);
                if !is_valid_stata_varname(&wide) {
                    return Err(SessionError::syntax(format!(
                        "{wide} invalid variable name"
                    )));
                }
                if surviving_vars.contains(wide.as_str()) || !seen_wide.insert(wide.clone()) {
                    return Err(SessionError::runtime(
                        110,
                        format!("variable {wide} already defined"),
                    ));
                }
            }
        }
    }

    let first_rows: Vec<Option<usize>> = groups.iter().map(|g| Some(g[0])).collect();
    let mut chars = ds.all_characteristics_raw_bytes();
    let mut vars: Vec<StataVariable> = Vec::new();
    for name in &i_vars {
        let var = ds.variable(name).expect("resolved");
        vars.push(var_like(var, gather_column(var.data(), &first_rows)));
    }
    // Black-box Stata 19.5: under `favor memory` (`c(userversion) < 19`, `c(version) <= 10`, or
    // explicit `reshape favor memory`), `reshape wide` orders wide stubs within each `j` by their
    // original dataset column position; under `favor speed`, stubs keep command-argument order.
    let mut ordered_stubs: Vec<(&Stub, &StataVariable)> = if wide_col_slots.is_empty() {
        Vec::new()
    } else {
        args.stubs
            .iter()
            .zip(found_long_vars.iter())
            .map(|(stub, lv)| (stub, lv.expect("validated above")))
            .collect()
    };
    if favor_memory {
        let var_pos: HashMap<&str, usize> = ds
            .variables()
            .iter()
            .enumerate()
            .map(|(i, v)| (v.name.as_str(), i))
            .collect();
        ordered_stubs
            .sort_by_key(|(_, lv)| var_pos.get(lv.name.as_str()).copied().unwrap_or(usize::MAX));
    }
    let others_by_name: HashMap<&str, &StataVariable> =
        others.iter().map(|v| (v.name.as_str(), *v)).collect();
    let long_var_chars: Vec<Vec<(String, Vec<u8>)>> = ordered_stubs
        .iter()
        .map(|(_, lv)| {
            let keep_on_surviving = surviving_vars.contains(lv.name.as_str());
            let keys: Vec<(String, String)> = chars
                .keys()
                .filter(|(t, _)| t == &lv.name)
                .cloned()
                .collect();
            keys.into_iter()
                .filter_map(|k| {
                    let val = if keep_on_surviving {
                        chars.get(&k).cloned()
                    } else {
                        chars.remove(&k)
                    };
                    val.map(|v| (k.1, v))
                })
                .collect()
        })
        .collect();
    chars.retain(|(t, _), _| t == CHAR_TARGET_DTA || surviving_vars.contains(t.as_str()));
    for slot in &wide_col_slots {
        let mut rows: Vec<Option<usize>> = vec![None; groups.len()];
        for row in rows_of_key(&WideRowJKey::Listed(slot.value.clone())) {
            rows[group_of_row[row]] = Some(row);
        }
        for ((stub, long_var), lv_chars) in ordered_stubs.iter().zip(&long_var_chars) {
            let wide_name = stub.wide_name_with_text(&slot.text);
            if favor_memory && others_by_name.contains_key(wide_name.as_str()) {
                let old_note_keys: Vec<(String, String)> = chars
                    .keys()
                    .filter(|(t, cname)| t == &wide_name && is_note_char_name(cname))
                    .cloned()
                    .collect();
                let mut old_notes: BTreeMap<(String, String), Vec<u8>> = BTreeMap::new();
                for k in old_note_keys {
                    if let Some(val) = chars.remove(&k) {
                        old_notes.insert(k, val);
                    }
                }
                let mut merged_notes: BTreeMap<(String, String), Vec<u8>> = BTreeMap::new();
                for (cname, val) in lv_chars {
                    if is_note_char_name(cname) {
                        merged_notes.insert((wide_name.clone(), cname.clone()), val.clone());
                    } else {
                        chars.insert((wide_name.clone(), cname.clone()), val.clone());
                    }
                }
                merge_notes_into(&mut merged_notes, &wide_name, &old_notes);
                for (k, val) in merged_notes {
                    chars.insert(k, val);
                }
            } else {
                for (cname, val) in lv_chars {
                    chars.insert((wide_name.clone(), cname.clone()), val.clone());
                }
            }
            let gathered = gather_column(long_var.data(), &rows);
            let (col_data, display_format) = if favor_memory
                && let Some(old_var) = others_by_name.get(wide_name.as_str())
                && let Some(promoted) =
                    promote_storage_types(old_var.storage_type(), long_var.storage_type())
            {
                let data = if promoted == gathered.storage_type() {
                    gathered
                } else {
                    cast_column(&gathered, promoted)?
                };
                let fmt = if promoted.is_string() && promoted != long_var.storage_type() {
                    widen_reshape_string_format(&long_var.display_format, promoted)
                } else {
                    long_var.display_format.clone()
                };
                (data, fmt)
            } else {
                (gathered, long_var.display_format.clone())
            };
            let mut var = StataVariable::with_metadata(
                wide_name,
                None,
                display_format,
                long_var.value_label_name.clone(),
                col_data,
            );
            let raw_label =
                crate::byte_text::text_to_bytes(&format!("{} {}", slot.text, long_var.name))
                    .into_owned();
            var.set_label_bytes(Some(raw_label));
            vars.push(var);
        }
    }
    for var in &others {
        if favor_memory && seen_wide.contains(&var.name) {
            continue;
        }
        vars.push(var_like(var, gather_column(var.data(), &first_rows)));
    }
    let stored_name_vars: Vec<(String, String)> = ds
        .stored_samples()
        .keys()
        .map(|name| {
            let var_name = session
                .stored_estimates()
                .get(name)
                .map_or_else(|| format!("_est_{name}"), |s| s.effective_sample_var());
            (name.clone(), var_name)
        })
        .collect();
    let ds_label = ds.dataset_label_raw_bytes().map(<[u8]>::to_vec);
    let ds_value_labels = ds.shared_value_labels();
    // Black-box Stata 19.5 (`favor speed` with explicit `j(var values)` and `p > 0`): reorder
    // wide columns after `i_vars` using the first `p` raw tokens of `j_list`. If any token fails
    // to resolve against the materialized wide dataset, Stata leaves that pre-`order` wide
    // dataset in memory with empty `: sortedby` and empty `ReS_Xij_wide*` and returns the error.
    if !favor_memory
        && !wide_col_slots.is_empty()
        && let Some(raw_j_list) = args.j_list.as_deref()
    {
        let p = wide_col_slots.len();
        let mut order_indices: Vec<usize> = Vec::with_capacity(p * args.stubs.len());
        let mut order_err: Option<SessionError> = None;
        'order_scan: for raw_tok in raw_j_list.iter().take(p) {
            for stub in &args.stubs {
                let cand = stub.wide_name_with_text(raw_tok);
                match resolve_wide_order_token(&vars, &cand) {
                    Ok(idx) => order_indices.push(idx),
                    Err(err) => {
                        order_err = Some(err);
                        break 'order_scan;
                    }
                }
            }
        }
        if let Some(err) = order_err {
            let mut wide = Assembly {
                n_obs: groups.len(),
                vars,
                label: ds_label,
                value_labels: ds_value_labels,
                chars: chars.into(),
                sort_keys: Vec::new(),
                active_sample: None,
                stored_samples: StoredSamples::default(),
            }
            .build()?;
            for (name, mask) in masks_from_physical(&wide, &stored_name_vars) {
                wide.set_stored_sample_tristate(name, &mask)?;
            }
            session.set_dataset(wide);
            return Err(err);
        }
        let mut placed = vec![false; vars.len()];
        let mut perm: Vec<usize> = Vec::with_capacity(vars.len());
        placed[..i_vars.len()].fill(true);
        perm.extend(0..i_vars.len());
        for idx in order_indices {
            if !placed[idx] {
                placed[idx] = true;
                perm.push(idx);
            }
        }
        for (idx, is_placed) in placed.into_iter().enumerate() {
            if !is_placed {
                perm.push(idx);
            }
        }
        let mut slots: Vec<Option<StataVariable>> = vars.into_iter().map(Some).collect();
        vars = perm
            .into_iter()
            .map(|idx| slots[idx].take().expect("unique permutation index"))
            .collect();
    }
    let wide_char_j_texts: Vec<String> = wide_char_slots.into_iter().map(|s| s.text).collect();
    let write_xij_meta = favor_memory || !wide_char_j_texts.is_empty();
    set_reshape_chars(
        &mut chars,
        &i_vars,
        &j_name,
        effective_string,
        &args.stubs,
        &wide_char_j_texts,
        args.j_list.as_deref(),
        args.legacy_v1,
        write_xij_meta,
        &args.atwl,
        args.xi_vars.as_deref(),
    );
    let mut wide = Assembly {
        n_obs: groups.len(),
        vars,
        label: ds_label,
        value_labels: ds_value_labels,
        chars: chars.into(),
        sort_keys: i_vars.clone(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    for (name, mask) in masks_from_physical(&wide, &stored_name_vars) {
        wide.set_stored_sample_tristate(name, &mask)?;
    }
    wide.set_sort_keys(i_vars);
    let attached = if favor_memory {
        // Those that only another label language has stay too.
        let names = crate::commands::io::attached_value_label_names(&wide);
        names.into_iter().map(str::to_string).collect()
    } else {
        detach_undefined_value_labels(&mut wide)?;
        attached_value_labels(&wide, |_| true)
    };
    drop_unattached_value_labels(&mut wide, &attached);
    session.set_dataset(wide);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// isid / expand / contract / fillin / joinby
// ---------------------------------------------------------------------------------------------

/// Split `varlist using filename` at a top-level `using` word.
pub(crate) fn split_using(main: &str) -> Result<(String, Option<String>), SessionError> {
    let tokens = split_quoted_tokens(main)?;
    match tokens.iter().position(|t| t == "using") {
        Some(idx) => {
            if idx + 2 != tokens.len() {
                return Err(SessionError::syntax("using requires exactly one filename"));
            }
            Ok((tokens[..idx].join(" "), Some(tokens[idx + 1].clone())))
        }
        None => Ok((main.trim().to_string(), None)),
    }
}

/// Smallest integer storage type holding every value of `values` (Stata `compress` ranges).
fn compressed_integer_column(values: &[f64]) -> ColumnData {
    let (lo, hi) = values
        .iter()
        .fold((0.0_f64, 0.0_f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let ty = if lo >= -127.0 && hi <= f64::from(MAX_STATA_BYTE) {
        StataStorageType::Byte
    } else if lo >= -32_767.0 && hi <= f64::from(MAX_STATA_INT) {
        StataStorageType::Int
    } else if lo >= -2_147_483_647.0 && hi <= f64::from(MAX_STATA_LONG) {
        StataStorageType::Long
    } else {
        StataStorageType::Double
    };
    let mut col = ColumnData::empty_of_type(ty, values.len());
    for (row, &v) in values.iter().enumerate() {
        col.set_value(row, StataValue::Numeric(StataNum::from_f64(v)))
            .expect("compressed type holds the value");
    }
    col
}

/// `isid varlist [using filename] [, sort missok]`: `r(459)` when a variable has missing
/// values (unless `missok`) or the variables do not uniquely identify the observations; `sort`
/// sorts the data in memory by `varlist` when they do.
fn exec_isid(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (mut sort, mut missok) = (false, false);
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            ("sort", None) => sort = true,
            ("missok", None) => missok = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let (varlist, using) = split_using(main)?;
    let using_ds = match &using {
        Some(raw) => Some(load_using_file(session, raw)?),
        None => None,
    };
    let ds = using_ds.as_ref().unwrap_or_else(|| session.dataset());
    let vars = resolve_varlist(ds, &varlist, false)?;
    if !missok {
        for name in &vars {
            let col = ds.variable(name).expect("resolved").data();
            if col.has_any_missing() {
                return Err(SessionError::runtime(
                    459,
                    format!("variable {name} should never be missing"),
                ));
            }
        }
    }
    let col_idx = resolve_col_indices(ds, &vars);
    let threads = session.processors();
    let groups = ds.group_all_rows_sorted_with_threads(&col_idx, threads);
    session.inner_sort_of(ds, &col_idx);
    if (0..groups.len()).any(|i| groups.group_len(i) > 1) {
        return Err(SessionError::runtime(
            459,
            format!(
                "variable{} {} do{} not uniquely identify the observations",
                if vars.len() > 1 { "s" } else { "" },
                vars.join(" "),
                if vars.len() > 1 { "" } else { "es" }
            ),
        ));
    }
    if sort && using_ds.is_none() {
        // The data go back to their order after the check, and are sorted again.
        session.inner_sort(&col_idx);
        let ds_mut = session.dataset_mut();
        if ds_mut.n_obs() <= 1 || groups.is_identity() {
            ds_mut.mark_identity_sort();
        } else {
            ds_mut.permute_rows_unchecked_with_threads(groups.row_order(), threads);
        }
        ds_mut.record_verified_sort(&col_idx);
        ds_mut.set_sort_keys(vars);
    }
    Ok(())
}

#[inline]
fn expand_extra_copies(v: StataNum) -> usize {
    match v {
        StataNum::Finite(x) => {
            let n = (x + 0.5).floor();
            if n > 1.0 {
                (n - 1.0).min(1e9) as usize
            } else {
                0
            }
        }
        StataNum::Missing(_) => 0,
    }
}

/// `expand [=]exp [if] [in] [, generate(newvar)]`: each selected observation gets
/// `round(exp) - 1` copies appended at the end of the data (values below 1 or missing keep the
/// observation once); `generate()` flags originals `0` and copies `1`.
fn exec_expand(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut generate: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            (name, Some(arg)) if opt_is(name, "generate", 1) && generate.is_none() => {
                generate = Some(arg.trim().to_string());
            }
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let (body, if_expr, in_range) = extract_if_in(main)?;
    let body = body.trim();
    if body.is_empty() {
        return Err(SessionError::runtime(100, "=exp required"));
    }
    let exp = body.strip_prefix('=').unwrap_or(body).trim();
    if exp.is_empty() {
        return Err(SessionError::syntax("expand requires an expression"));
    }
    if let Some(name) = &generate {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
        if session.dataset().variable(name).is_some() {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let ast = parse_expr(exp)?;
    let n_obs = session.dataset().n_obs();

    let created = if let Some(bound) = BoundNumExpr::compile(&ast, session, None, false) {
        if let BoundNumExpr::Const(v) = bound {
            let k = expand_extra_copies(v);
            if k == 0 || selection.is_empty() {
                0
            } else if matches!(selection, RowSelection::All(_)) {
                let threads = session.processors();
                session
                    .dataset_mut()
                    .expand_uniform_in_place_with_threads(k, threads)?
            } else {
                let add_count = selection.count().checked_mul(k).ok_or_else(|| {
                    SessionError::runtime(198, "expanded observation count overflow")
                })?;
                n_obs.checked_add(add_count).ok_or_else(|| {
                    SessionError::runtime(198, "expanded observation count overflow")
                })?;
                let mut rows = Vec::new();
                rows.try_reserve_exact(add_count).map_err(|_| {
                    SessionError::runtime(
                        198,
                        "expanded observation count exceeds available memory",
                    )
                })?;
                selection.for_each_row(|row| rows.extend(std::iter::repeat_n(row, k)));
                let c = rows.len();
                if c > 0 {
                    let threads = session.processors();
                    session
                        .dataset_mut()
                        .append_copies_with_threads(&rows, threads)?;
                }
                c
            }
        } else {
            let ctx = BoundEvalCtx::from_session(session);
            let mut total_extra = 0usize;
            let mut rows = Vec::new();
            selection.try_for_each_row(|row| {
                let k = expand_extra_copies(bound.eval_pure(&ctx, row));
                if k > 0 {
                    total_extra = total_extra.checked_add(k).ok_or_else(|| {
                        SessionError::runtime(198, "expanded observation count overflow")
                    })?;
                    n_obs.checked_add(total_extra).ok_or_else(|| {
                        SessionError::runtime(198, "expanded observation count overflow")
                    })?;
                    rows.try_reserve(k).map_err(|_| {
                        SessionError::runtime(
                            198,
                            "expanded observation count exceeds available memory",
                        )
                    })?;
                    rows.extend(std::iter::repeat_n(row, k));
                }
                Ok::<_, SessionError>(())
            })?;
            let c = rows.len();
            if c > 0 {
                let threads = session.processors();
                session
                    .dataset_mut()
                    .append_copies_with_threads(&rows, threads)?;
            }
            c
        }
    } else {
        let mut total_extra = 0usize;
        let mut rows = Vec::new();
        selection.try_for_each_row(|row| {
            let v = eval_expr(&ast, session, Some(row))?.as_num()?;
            let k = expand_extra_copies(v);
            if k > 0 {
                total_extra = total_extra.checked_add(k).ok_or_else(|| {
                    SessionError::runtime(198, "expanded observation count overflow")
                })?;
                n_obs.checked_add(total_extra).ok_or_else(|| {
                    SessionError::runtime(198, "expanded observation count overflow")
                })?;
                rows.try_reserve(k).map_err(|_| {
                    SessionError::runtime(
                        198,
                        "expanded observation count exceeds available memory",
                    )
                })?;
                rows.extend(std::iter::repeat_n(row, k));
            }
            Ok::<_, SessionError>(())
        })?;
        let c = rows.len();
        if c > 0 {
            let threads = session.processors();
            session
                .dataset_mut()
                .append_copies_with_threads(&rows, threads)?;
        }
        c
    };
    // Black-box Stata 19.5: the new observations are not in `e(sample)`; a stored estimation set
    // keeps the copied marks.
    if created > 0
        && let Some(mut sample) = session.e_sample().map(<[bool]>::to_vec)
    {
        sample[n_obs..].fill(false);
        session.set_e_sample(Some(sample))?;
    }
    if let Some(name) = generate {
        let mut flag_cells = Vec::with_capacity(n_obs + created);
        flag_cells.resize(n_obs, PackedByte::finite(0));
        flag_cells.resize(n_obs + created, PackedByte::finite(1));
        let flags = ColumnData::Byte(PackedCol::from_vec_no_missing(flag_cells));
        let mut var = StataVariable::new(name, flags);
        var.label = Some("Expanded observation type".to_string());
        let ds = session.dataset_mut();
        // Black-box Stata 19.5: a value label `_merge` that exists (of `merge`, say) keeps its
        // texts, and the new variable gets none.
        if !ds.value_labels().contains_key("_merge") {
            var.value_label_name = Some("_merge".to_string());
            ds.define_value_label(
                "_merge",
                BTreeMap::from([
                    (0, "Original observation".to_string()),
                    (1, "Duplicated observation".to_string()),
                ]),
            );
        }
        ds.add_variable_unchecked_valid(var)?;
        // Black-box Stata 19.5: with `generate()` the sort order goes even if nothing was added.
        ds.set_sort_keys(Vec::new());
    }
    let noun = if created == 1 {
        "observation"
    } else {
        "observations"
    };
    session.write_output_line(&format!(
        "({} {noun} created)",
        format_stata_number(created as f64)
    ));
    Ok(())
}

/// `sample # [if] [in] [, count by(varlist)]`, also behind `by`: keep a random `#` percent (or
/// `#` observations) of the selected observations, in each group, and all the others.
///
/// Black-box Stata 19.5: every observation draws `runiform()` twice, first all of them once, then
/// all again (kept as `float` while `c(userversion)` is below 14); the data are sorted by group,
/// selected observations first, and by the draws, and the first `floor(n * (# / 100) + 0.5)` (or
/// `#`) selected ones of each group stay. `r(N)` is the number of selected observations.
/// `sample 100` and a count that is not below `_N` do nothing. Below version 7 there is one draw,
/// and no `count`.
fn exec_sample(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (mut count, mut by) = (false, None);
    for opt in parse_options(opts_raw)? {
        match (opt.name.as_str(), opt.arg.as_deref()) {
            (name, None) if opt_is(name, "count", 1) && !count => count = true,
            ("by", Some(arg)) if by.is_none() => by = Some(arg.trim().to_string()),
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let (body, weight) = extract_weight_clause(main)?;
    let (size_text, if_expr, in_range) = extract_if_in(&body)?;
    let size_text = size_text.trim();
    if weight.is_some() || size_text.starts_with('=') {
        return Err(SessionError::runtime(101, "weights and =exp not allowed"));
    }
    let is_old = session.version_num() < 7.0;
    if is_old && count {
        return Err(SessionError::syntax("option count not allowed"));
    }
    let mut by_vars = match by.as_deref() {
        None | Some("") => Vec::new(),
        Some(list) => resolve_varlist(session.dataset(), list, false)?,
    };
    // `by varlist:` only names the groups: `_n`, `_N` and subscripts in `if` stay those of the
    // whole data, so the context is taken off here (the dispatcher puts back its own).
    if let Some(context) = session.set_by_group_context(None) {
        if by.is_some() {
            return Err(SessionError::runtime(
                190,
                "by varlist: and by() option may not be combined",
            ));
        }
        by_vars = context.by_vars().to_vec();
    }
    if is_old && !by_vars.is_empty() {
        return Err(SessionError::not_implemented(
            "sample, by() below version 7",
        ));
    }

    // Black-box Stata 19.5: errors in `if` and `in` come before those in the number, also when
    // `sample` then does nothing (which draws nothing either, whatever `if` calls).
    let generator = session.rng_state();
    let selected = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    // The number is evaluated first, but only a literal is taken.
    if size_text.is_empty() {
        return Err(SessionError::syntax("invalid syntax"));
    }
    let value = eval_expr(&parse_expr(size_text)?, session, None)?.as_num()?;
    let is_literal = match count {
        true => size_text.parse::<i64>().is_ok(),
        false => size_text.parse::<f64>().is_ok(),
    };
    let StataNum::Finite(size) = value else {
        return Err(SessionError::runtime(7, "number expected"));
    };
    if !is_literal {
        let kind = if count { "integer" } else { "number" };
        return Err(SessionError::runtime(
            7,
            format!("'{size_text}' found where {kind} expected"),
        ));
    }
    if !count && !(0.0..=100.0).contains(&size) {
        return Err(SessionError::syntax(format!(
            "{size_text}: # must be between 0 and 100 without option count"
        )));
    }
    let n_obs = session.dataset().n_obs();
    if (!count && size == 100.0) || (count && size >= n_obs as f64) {
        session.set_rng_state(generator);
        return Ok(());
    }

    let n_selected = selected.iter().filter(|&&is_in| is_in).count();
    let results = session.r_returns_mut();
    results.clear();
    results.set_scalar("N", StataScalar::Float(n_selected as f64));
    if n_selected == 0 {
        return Ok(());
    }
    // Old do-files keep the draws as `float`, so that some tie and the second draw decides.
    let is_float = session.user_version_num() < 14.0;
    let draw = || -> Result<Vec<f64>, SessionError> {
        let draws = (0..n_obs).map(|_| checked_draw(session.rng_uniform()));
        draws
            .map(|draw| draw.map(|u| if is_float { f64::from(u as f32) } else { u }))
            .collect()
    };
    let first = draw()?;
    let second = if is_old { first.clone() } else { draw()? };
    if in_range.is_some() && !by_vars.is_empty() {
        return Err(SessionError::runtime(
            190,
            "in may not be combined with by()",
        ));
    }

    let dataset = session.dataset();
    let keys: Vec<usize> = (by_vars.iter())
        .filter_map(|name| dataset.variable_index(name))
        .collect();
    let threads = session.processors();
    // Draws are never negative: their bits sort like the numbers and leave the top bit for the
    // rows that are not selected. Few rows draw the same number and need the second draw.
    let key = |row: usize| (u64::from(!selected[row]) << 63) | first[row].to_bits();
    let mut order: Vec<(u64, u32)> = Vec::new();
    let mut rows = Vec::with_capacity(n_obs);
    for group in &dataset.group_all_rows_sorted_with_threads(&keys, threads) {
        order.clear();
        order.extend(group.iter().map(|&row| {
            let number = u32::try_from(row).expect("less than 2^32 observations");
            (key(row), number)
        }));
        sort_key_row_pairs_with_threads(&mut order, false, 1);
        for ties in order.chunk_by_mut(|a, b| a.0 == b.0) {
            ties.sort_by(|a, b| second[a.1 as usize].total_cmp(&second[b.1 as usize]));
        }
        let n_in = order.partition_point(|&(key, _)| key >> 63 == 0);
        let n_kept = match count {
            true => size,
            false => (n_in as f64 * (size / 100.0) + 0.5).floor(),
        };
        let kept = &order[..n_in.min(n_kept.max(0.0) as usize)];
        rows.extend(kept.iter().map(|&(_, row)| row as usize));
        rows.extend(order[n_in..].iter().map(|&(_, row)| row as usize));
    }
    let columns: Vec<&ColumnData> = (keys.iter())
        .map(|&k| dataset.variables()[k].data())
        .collect();
    session.inner_sort_by(n_obs, |a, b| {
        let by_group = columns.iter().map(|column| column.cmp_rows(a, b));
        let by_group = by_group.fold(Ordering::Equal, Ordering::then);
        by_group.then_with(|| key(a).cmp(&key(b)))
    });
    let deleted = n_obs - rows.len();
    let mut kept = dataset.select_rows_with_threads(&rows, threads)?;
    kept.set_sort_keys(by_vars);
    session.set_dataset(kept);
    session.write_output_line(&format!(
        "({deleted} observation{} deleted)",
        if deleted == 1 { "" } else { "s" }
    ));
    Ok(())
}

/// `contract varlist [if] [in] [fw] [, freq() cfreq() percent() cpercent() float format()
/// zero nomiss]`: replace the data with one observation per distinct combination of
/// `varlist` and its (cumulative) frequency and percentage.
///
/// Black-box Stata 19.5: observations with a zero frequency weight leave the sample before
/// the groups are formed, so a combination seen only with zero weight is not listed and its
/// values do not enter `zero`'s cross product; an all-zero sample is `r(2000)`. `zero` needs
/// at least two variables (`r(102)` otherwise).
fn exec_contract(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut freq = "_freq".to_string();
    let (mut cfreq, mut percent, mut cpercent) = (None, None, None);
    let (mut float, mut zero, mut nomiss) = (false, false, false);
    let mut pct_format = "%8.2f".to_string();
    let long = ["freq", "cfreq", "percent", "cpercent", "zero"];
    for opt in parse_options(opts_raw)? {
        // One letter is enough, two for the cumulative ones (black-box Stata 19.5).
        let short = |full: &&&str| {
            opt.name.len() > usize::from(full.starts_with('c')) && full.starts_with(&opt.name)
        };
        let name = long.iter().find(short).copied();
        match (name.unwrap_or(&opt.name), opt.arg.as_deref()) {
            ("freq", Some(arg)) => freq = arg.trim().to_string(),
            ("cfreq", Some(arg)) => cfreq = Some(arg.trim().to_string()),
            ("percent", Some(arg)) => percent = Some(arg.trim().to_string()),
            ("cpercent", Some(arg)) => cpercent = Some(arg.trim().to_string()),
            ("float", None) => float = true,
            ("format", Some(arg)) => pct_format = arg.trim().to_string(),
            ("zero", None) => zero = true,
            ("nomiss", None) => nomiss = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    let (body, weight) =
        crate::estimation::sample::extract_weight_clause_with_default(main, WeightKind::Frequency)?;
    if let Some(spec) = &weight
        && spec.kind != WeightKind::Frequency
    {
        return Err(SessionError::runtime(
            101,
            format!("{} not allowed", spec.kind.stata_name()),
        ));
    }
    let (varlist, if_expr, in_range) = extract_if_in(&body)?;
    let vars = resolve_varlist(session.dataset(), &varlist, false)?;
    if zero && vars.len() < 2 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    let new_names: Vec<&String> = std::iter::once(&freq)
        .chain(cfreq.iter())
        .chain(percent.iter())
        .chain(cpercent.iter())
        .collect();
    for name in &new_names {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
        if vars.contains(name) {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let n_obs = ds.n_obs();
    let weights_buf = match &weight {
        Some(spec) => Some(weights_of_rows(session, spec, &mut mask)?),
        None => None,
    };
    let ds = session.dataset();
    let weights = weights_buf.as_deref();
    let col_idx = resolve_col_indices(ds, &vars);
    if nomiss {
        let cols: Vec<&ColumnData> = col_idx.iter().map(|&i| ds.variables()[i].data()).collect();
        for (row, keep) in mask.iter_mut().enumerate() {
            if *keep && cols.iter().any(|col| cell_is_missing_at(col, row)) {
                *keep = false;
            }
        }
    }
    if !mask.iter().any(|&k| k) {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let kept_rows: Vec<usize> = (0..n_obs).filter(|&r| mask[r]).collect();
    let groups = ds.group_rows_sorted_with_threads(&col_idx, &kept_rows, session.processors());
    let group_weight = |g: &[usize]| -> f64 {
        match weights {
            Some(ws) => g.iter().map(|&r| ws[r]).sum(),
            None => g.len() as f64,
        }
    };
    let mut out_vars: Vec<StataVariable> = Vec::new();
    let freqs: Vec<f64>;
    if zero {
        let cols: Vec<&ColumnData> = col_idx.iter().map(|&i| ds.variables()[i].data()).collect();
        // Every combination of the distinct values of each variable, in sorted order.
        let distinct: Vec<Vec<usize>> = (0..vars.len())
            .map(|k| {
                let mut reps: BTreeMap<Cell, usize> = BTreeMap::new();
                for group in &groups {
                    reps.entry(Cell::of(cols[k], group[0])).or_insert(group[0]);
                }
                reps.into_values().collect()
            })
            .collect();
        let counts: BTreeMap<Vec<Cell>, f64> = groups
            .iter()
            .map(|g| {
                let key: Vec<Cell> = cols.iter().map(|col| Cell::of(col, g[0])).collect();
                (key, group_weight(g))
            })
            .collect();
        let mut cells: Vec<(Vec<usize>, f64)> = Vec::new();
        let mut index = vec![0usize; vars.len()];
        'outer: loop {
            let reps: Vec<usize> = index.iter().zip(&distinct).map(|(&i, d)| d[i]).collect();
            let key: Vec<Cell> = reps
                .iter()
                .enumerate()
                .map(|(k, &r)| Cell::of(cols[k], r))
                .collect();
            cells.push((reps, counts.get(&key).copied().unwrap_or(0.0)));
            for k in (0..vars.len()).rev() {
                index[k] += 1;
                if index[k] < distinct[k].len() {
                    continue 'outer;
                }
                index[k] = 0;
            }
            break;
        }
        for (k, name) in vars.iter().enumerate() {
            let src = ds.variable(name).expect("resolved");
            let picks: Vec<Option<usize>> = cells.iter().map(|c| Some(c.0[k])).collect();
            out_vars.push(var_like(src, gather_column(src.data(), &picks)));
        }
        freqs = cells.iter().map(|c| c.1).collect();
        // `contract, zero` is `contract` and then `fillin`.
        let sizes: Vec<usize> = distinct.iter().map(Vec::len).collect();
        let keys: Vec<usize> = (0..vars.len()).collect();
        let last: Vec<Cell> = groups
            .iter()
            .last()
            .map(|group| cols.iter().map(|col| Cell::of(col, group[0])).collect())
            .unwrap_or_default();
        let last = cells.iter().position(|(reps, _)| {
            let cell = cols.iter().zip(reps).map(|(col, &row)| Cell::of(col, row));
            cell.eq(last.iter().cloned())
        });
        let present: Vec<Option<usize>> = groups.iter().map(|group| Some(group[0])).collect();
        let columns = vars.iter().filter_map(|name| ds.variable(name));
        let contracted = sort_keys(
            present.len(),
            columns.map(|var| var_like(var, gather_column(var.data(), &present))),
        );
        count_fillin_sorts(
            session,
            &contracted,
            &keys,
            &sizes,
            present.len(),
            last.unwrap_or(0),
        );
    } else {
        // Zero per-group allocations: all variables share the single representative row per group.
        let picks: Vec<Option<usize>> = (0..groups.len())
            .map(|g| Some(groups.first_row(g)))
            .collect();
        for name in &vars {
            let src = ds.variable(name).expect("resolved");
            out_vars.push(var_like(src, gather_column(src.data(), &picks)));
        }
        freqs = groups.iter().map(group_weight).collect();
    }
    let total: f64 = freqs.iter().sum();
    let n_out = freqs.len();
    let mut freq_var = StataVariable::new(freq.clone(), compressed_integer_column(&freqs));
    freq_var.display_format = "%12.0g".to_string();
    out_vars.push(freq_var);
    let cumulative: Vec<f64> = freqs
        .iter()
        .scan(0.0, |acc, f| {
            *acc += f;
            Some(*acc)
        })
        .collect();
    if let Some(name) = &cfreq {
        let mut var = StataVariable::new(name.clone(), compressed_integer_column(&cumulative));
        var.display_format = "%10.0g".to_string();
        var.label = Some("Cumulative frequency".to_string());
        out_vars.push(var);
    }
    let pct_column = |values: Vec<f64>| -> ColumnData {
        if float {
            ColumnData::Float(
                values
                    .into_iter()
                    .map(|v| StataNum::from_f64(v).to_packed_float())
                    .collect(),
            )
        } else {
            ColumnData::Double(
                values
                    .into_iter()
                    .map(PackedDouble::from_f64_lossy)
                    .collect(),
            )
        }
    };
    if let Some(name) = &percent {
        let values = freqs.iter().map(|f| 100.0 * f / total).collect();
        let mut var = StataVariable::new(name.clone(), pct_column(values));
        var.display_format = pct_format.clone();
        var.label = Some("Percent".to_string());
        out_vars.push(var);
    }
    if let Some(name) = &cpercent {
        let values = cumulative.iter().map(|f| 100.0 * f / total).collect();
        let mut var = StataVariable::new(name.clone(), pct_column(values));
        var.display_format = pct_format.clone();
        var.label = Some("Cumulative percent".to_string());
        out_vars.push(var);
    }
    let kept: HashSet<&str> = vars.iter().map(String::as_str).collect();
    let mut chars = ds.shared_characteristics();
    chars.keep_targets(|target| target == CHAR_TARGET_DTA || kept.contains(target));
    let source_path = ds.source_path().map(str::to_string);
    let file_date = ds.file_date().map(str::to_string);
    let mut contracted = Assembly {
        n_obs: n_out,
        vars: out_vars,
        label: ds.dataset_label_raw_bytes().map(<[u8]>::to_vec),
        value_labels: ds.shared_value_labels(),
        chars,
        sort_keys: vars.clone(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    contracted.set_source_path(source_path);
    contracted.set_file_date(file_date);
    session.set_dataset(contracted);
    Ok(())
}

/// `fillin varlist`: add observations for every missing combination of the values of
/// `varlist` (other variables missing), flag them in `_fillin`, and sort by `varlist`.
fn exec_fillin(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if let Some(opt) = parse_options(opts_raw)?.first() {
        return Err(SessionError::option_not_allowed(&opt.name));
    }
    let ds = session.dataset();
    let vars = resolve_varlist(ds, main, false)?;
    if ds.variable("_fillin").is_some() {
        return Err(SessionError::runtime(
            110,
            "variable _fillin already defined",
        ));
    }
    let n_obs = ds.n_obs();
    let threads = session.processors();
    let key_indices = resolve_col_indices(ds, &vars);
    // The combinations are numbered in sort order, the last variable running fastest. Of every
    // variable: the first row of each of its values.
    let mut n_combinations = usize::from(n_obs > 0);
    let mut combination = vec![0usize; n_obs];
    let mut values: Vec<Vec<usize>> = Vec::with_capacity(vars.len());
    for &key in &key_indices {
        let groups = ds.group_all_rows_sorted_with_threads(&[key], threads);
        n_combinations = n_combinations
            .checked_mul(groups.len())
            .filter(|&n| n <= 2_147_483_620)
            .ok_or_else(|| SessionError::runtime(901, "no room to add more observations"))?;
        for (value, rows) in groups.iter().enumerate() {
            for &row in rows {
                combination[row] = combination[row] * groups.len() + value;
            }
        }
        values.push((0..groups.len()).map(|g| groups.first_row(g)).collect());
    }
    // Final order: every (existing or added) row sorted by its key; existing rows stay in their
    // original order within a key. A slot below `n_obs` is that row, a slot above it is the added
    // combination `slot - n_obs`.
    let groups = ds.group_all_rows_sorted_with_threads(&key_indices, threads);
    let sizes: Vec<usize> = values.iter().map(Vec::len).collect();
    let last = groups.iter().last().map_or(0, |rows| combination[rows[0]]);
    count_fillin_sorts(session, ds, &key_indices, &sizes, groups.len(), last);
    let mut slots: Vec<usize> = Vec::with_capacity(n_obs + n_combinations - groups.len());
    let mut next = 0;
    for rows in &groups {
        let present = combination[rows[0]];
        slots.extend((next..present).map(|added| n_obs + added));
        slots.extend_from_slice(rows);
        next = present + 1;
    }
    slots.extend((next..n_combinations).map(|added| n_obs + added));
    let mut out_vars: Vec<StataVariable> = Vec::new();
    for var in ds.variables() {
        let key_pos = vars.iter().position(|v| v == &var.name);
        let faster: usize = key_pos.map_or(1, |k| values[k + 1..].iter().map(Vec::len).product());
        let picks: Vec<Option<usize>> = slots
            .iter()
            .map(|&slot| match key_pos {
                _ if slot < n_obs => Some(slot),
                Some(k) => Some(values[k][(slot - n_obs) / faster % values[k].len()]),
                None => None,
            })
            .collect();
        out_vars.push(var_like(var, gather_column(var.data(), &picks)));
    }
    out_vars.push(StataVariable::new(
        "_fillin",
        byte_column(slots.iter().map(|&slot| i8::from(slot >= n_obs))),
    ));
    let source_path = ds.source_path().map(str::to_string);
    let file_date = ds.file_date().map(str::to_string);
    let mut filled = Assembly {
        n_obs: slots.len(),
        vars: out_vars,
        label: ds.dataset_label_raw_bytes().map(<[u8]>::to_vec),
        value_labels: ds.shared_value_labels(),
        chars: ds.shared_characteristics(),
        sort_keys: vars.clone(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    filled.set_source_path(source_path);
    filled.set_file_date(file_date);
    session.set_dataset(filled);
    Ok(())
}

/// The sorts inside `fillin` of `data`: by each variable for its values (`sizes`: how many), by all
/// of them, and for the combinations and the merge with them. `present` combinations have rows,
/// `last` is the number of the last one of these.
fn count_fillin_sorts(
    session: &StataSession,
    data: &StataDataset,
    keys: &[usize],
    sizes: &[usize],
    present: usize,
    last: usize,
) {
    for key in keys {
        session.inner_sort_of(data, std::slice::from_ref(key));
    }
    session.inner_sort_of(data, keys);
    let mut combined = 1;
    for (k, &size) in sizes.iter().enumerate() {
        let before = combined;
        combined *= size;
        if k > 0 && before > 1 && size > 1 {
            let in_order = before == 2;
            session.skip_sort(if in_order { 2 } else { 3 } * combined);
        }
    }
    // The missing combinations are added at the end, where they may belong.
    let added = combined - present;
    if added > 0 && last >= present {
        session.skip_sort(data.n_obs() + added);
    }
}

/// `joinby [varlist] using filename [, unmatched(none|both|master|using) _merge(varname)
/// update replace nolabel nonotes]`: every pairwise combination of master and using
/// observations sharing the key values.
///
/// Black-box Stata 19.5: the result keeps the order of the master, unmatched observations
/// included, and its `sortedby`: unmatched using observations go last unless the master is sorted,
/// when they are sorted in. (Stata randomizes the order of using observations with equal keys; here
/// they keep the order of the using data.)
fn exec_joinby(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (mut keep_master, mut keep_using) = (false, false);
    let mut merge_opt = None;
    let (mut update, mut replace, mut nolabel) = (false, false, false);
    for opt in parse_options(opts_raw)? {
        match (opt.raw_name.as_str(), opt.arg.as_deref()) {
            (name, Some(arg)) if opt_is(name, "unmatched", 3) => {
                let arg = arg.trim().to_ascii_lowercase();
                let kinds = ["none", "both", "master", "using"];
                match kinds.iter().find(|kind| kind.starts_with(arg.as_str())) {
                    Some(kind) => {
                        keep_master = matches!(*kind, "both" | "master");
                        keep_using = matches!(*kind, "both" | "using");
                    }
                    None => {
                        return Err(SessionError::syntax(format!("unmatched({arg}) invalid")));
                    }
                }
            }
            ("_merge", Some(arg)) => {
                merge_opt = Some(arg.trim().to_string()).filter(|name| !name.is_empty());
            }
            ("update", None) => update = true,
            ("replace", None) => replace = true,
            (name, None) if opt_is(name, "nolabel", 3) => nolabel = true,
            _ => return Err(SessionError::option_not_allowed(&opt.name)),
        }
    }
    if replace && !update {
        return Err(SessionError::syntax("replace requires update"));
    }
    let (varlist, using) = split_using(main)?;
    let using_raw = using.ok_or_else(|| SessionError::syntax("using required"))?;
    let using_ds = load_using_file(session, &using_raw)?;
    let master = session.dataset();
    if using_ds.n_obs() == 0 {
        let rc = if varlist.trim().is_empty() { 198 } else { 111 };
        return Err(SessionError::runtime(rc, "using data have no observations"));
    }
    let keys: Vec<String> = if varlist.trim().is_empty() {
        master
            .variables()
            .iter()
            .filter(|v| using_ds.variable(&v.name).is_some())
            .map(|v| v.name.clone())
            .collect()
    } else {
        resolve_varlist(master, &varlist, false)?
    };
    if keys.is_empty() {
        return Err(SessionError::runtime(
            111,
            "no common variables; specify varlist",
        ));
    }
    for name in &keys {
        let Some(uvar) = using_ds.variable(name) else {
            return Err(SessionError::runtime(
                111,
                format!("variable {name} not found in using data"),
            ));
        };
        let mvar = master.variable(name).expect("resolved");
        if mvar.storage_type().is_string() != uvar.storage_type().is_string() {
            return Err(SessionError::runtime(
                106,
                format!("variable {name} is str in one dataset and numeric in the other"),
            ));
        }
    }
    // `_merge()` asks for the variable even when no unmatched observation is kept.
    let make_merge = keep_master || keep_using || merge_opt.is_some();
    let named = merge_opt.is_some();
    let merge_name = merge_opt.unwrap_or_else(|| "_merge".to_string());
    if make_merge {
        if !is_valid_stata_varname(&merge_name) {
            return Err(SessionError::syntax(format!("{merge_name} invalid name")));
        }
        let in_using = using_ds.variable(&merge_name).is_some();
        if in_using || master.variable(&merge_name).is_some() {
            let rc = if named && !in_using { 198 } else { 110 };
            return Err(SessionError::runtime(
                rc,
                format!("variable {merge_name} already defined"),
            ));
        }
    }
    let threads = session.processors();
    let sorted_groups = |ds: &StataDataset| {
        ds.group_all_rows_sorted_with_threads(&resolve_col_indices(ds, &keys), threads)
    };
    let (master_groups, using_groups) = (sorted_groups(master), sorted_groups(&using_ds));
    let columns: Vec<(&ColumnData, &ColumnData)> = resolve_col_indices(master, &keys)
        .into_iter()
        .zip(resolve_col_indices(&using_ds, &keys))
        .map(|(m, u)| (master.variables()[m].data(), using_ds.variables()[u].data()))
        .collect();
    let cmp = |m: usize, u: usize| {
        columns
            .iter()
            .map(|(master, using)| master.cmp_cross_rows(m, using, u))
            .find(|ord| ord.is_ne())
            .unwrap_or(Ordering::Equal)
    };
    session.inner_sort_of(master, &resolve_col_indices(master, &keys));
    session.inner_sort_of(&using_ds, &resolve_col_indices(&using_ds, &keys));
    // For every master row the group of using rows with its key. Both lists of groups are in key
    // order.
    let mut partner: Vec<Option<usize>> = vec![None; master.n_obs()];
    let mut using_matched = vec![false; using_groups.len()];
    let mut u = 0;
    for rows in &master_groups {
        while u < using_groups.len() && cmp(rows[0], using_groups.first_row(u)).is_gt() {
            u += 1;
        }
        if u < using_groups.len() && cmp(rows[0], using_groups.first_row(u)).is_eq() {
            using_matched[u] = true;
            for &row in rows {
                partner[row] = Some(u);
            }
        }
    }
    // (master row, using row, _merge code)
    let mut pairs: Vec<(Option<usize>, Option<usize>, i8)> = Vec::new();
    for (row, partner) in partner.into_iter().enumerate() {
        match partner {
            Some(u) => {
                pairs.extend(
                    using_groups
                        .group(u)
                        .iter()
                        .map(|&u| (Some(row), Some(u), 3)),
                );
            }
            None if keep_master => pairs.push((Some(row), None, 1)),
            None => {}
        }
    }
    if keep_using {
        let unmatched = using_groups.iter().zip(using_matched);
        for (rows, _) in unmatched.filter(|(_, matched)| !matched) {
            pairs.extend(rows.iter().map(|&u| (None, Some(u), 2)));
        }
    }
    let master_rows: Vec<Option<usize>> = pairs.iter().map(|p| p.0).collect();
    let using_rows: Vec<Option<usize>> = pairs.iter().map(|p| p.1).collect();
    let key_set: HashSet<&str> = keys.iter().map(String::as_str).collect();
    let mut out_vars: Vec<StataVariable> = Vec::new();
    for mvar in master.variables() {
        let Some(uvar) = using_ds.variable(&mvar.name) else {
            out_vars.push(var_like(mvar, gather_column(mvar.data(), &master_rows)));
            continue;
        };
        // Common variable: promote, then take master values, filling from using a key where the
        // master row is absent and, with `update`, any variable there, where the master value is
        // missing, or always when the using value is nonmissing (`update replace`).
        let ty =
            promote_storage_types(mvar.storage_type(), uvar.storage_type()).ok_or_else(|| {
                SessionError::runtime(
                    106,
                    format!(
                        "variable {} is str in one dataset and numeric in the other",
                        mvar.name
                    ),
                )
            })?;
        let m = cast_column(&gather_column(mvar.data(), &master_rows), ty)?;
        let u = cast_column(&gather_column(uvar.data(), &using_rows), ty)?;
        let is_key = key_set.contains(mvar.name.as_str());
        let take_using: Vec<bool> = pairs
            .iter()
            .enumerate()
            .map(|(i, p)| match (p.0, p.1) {
                (None, Some(_)) => is_key || update,
                (Some(_), Some(_)) if !is_key && update => {
                    let u_missing = Cell::of(&u, i).is_missing();
                    let m_missing = Cell::of(&m, i).is_missing();
                    !u_missing && (m_missing || replace)
                }
                _ => false,
            })
            .collect();
        let data = choose_rows(&m, &u, &take_using)?;
        let mut out = var_like(mvar, data);
        if out.storage_type() != mvar.storage_type() {
            out.display_format = widen_string_format(&mvar.display_format, out.storage_type());
        }
        out_vars.push(out);
    }
    if make_merge {
        let mut var =
            StataVariable::new(merge_name.clone(), byte_column(pairs.iter().map(|p| p.2)));
        // As wide as the longest text of `__MERGE`.
        var.display_format = if update { "%41.0g" } else { "%29.0g" }.to_string();
        var.value_label_name = Some("__MERGE".to_string());
        out_vars.push(var);
    }
    for uvar in using_ds.variables() {
        if master.variable(&uvar.name).is_none() {
            out_vars.push(var_like(uvar, gather_column(uvar.data(), &using_rows)));
        }
    }
    let mut value_labels = master.shared_value_labels();
    if !nolabel {
        value_labels.add_missing(&using_ds.shared_value_labels());
    }
    // Stata defines `__MERGE` whether or not `_merge` is created (but not for an empty
    // result); its texts depend on `update`.
    if !pairs.is_empty() {
        let entries: &[(i32, &str)] = if update {
            &[
                (1, "only in master data"),
                (2, "only in using data"),
                (3, "in both, master agrees with using data"),
                (4, "in both, missing in master data updated"),
                (5, "in both, master disagrees with using data"),
                (9999, "signature"),
            ]
        } else {
            &[
                (1, "only in master data"),
                (2, "only in using data"),
                (3, "both in master and using data"),
                (9999, "signature"),
            ]
        };
        let texts = entries.iter().map(|(code, text)| (*code, text.to_string()));
        value_labels.define("__MERGE", texts.collect());
    }
    let mut chars = master.shared_characteristics();
    add_characteristics(
        &mut chars,
        &using_ds.shared_characteristics(),
        false,
        |_| true,
    );
    // The combinations are sorted three times, or once with single rows of the using data.
    if using_groups.len() < using_groups.total_rows() {
        session.skip_sort(3 * pairs.len());
    } else if !pairs.is_sorted_by(|a, b| a.1 <= b.1) {
        session.skip_sort(pairs.len());
    }
    let sort_keys = master.sort_keys().to_vec();
    let mut joined = Assembly {
        n_obs: pairs.len(),
        vars: out_vars,
        label: master.dataset_label_raw_bytes().map(<[u8]>::to_vec),
        value_labels,
        chars,
        sort_keys: Vec::new(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    if !sort_keys.is_empty() {
        // Rows of a sorted master are in order already, except those `update` changed.
        if update || pairs.last().is_some_and(|p| p.0.is_none()) {
            let cols = resolve_col_indices(&joined, &sort_keys);
            let groups = joined.group_all_rows_sorted_with_threads(&cols, threads);
            joined.permute_rows(groups.row_order())?;
        }
        joined.set_sort_keys(sort_keys);
    }
    session.set_dataset(joined);
    Ok(())
}

/// `cross using filename`: form every pairwise combination of observations in master and using
/// (black-box verified against StataNow/SE 19.5).
///
/// - Outer loop is `using`, inner loop is `master` (`N = N_master * N_using`).
/// - Master variables win unconditionally on name collisions when both datasets are non-empty.
/// - Empty `using` (`N_using == 0`) leaves master completely unchanged; empty `master`
///   (`N_master == 0`, `N_using > 0`) takes `N_using` rows (filling compatible overlapping
///   variables from `using` and leaving master-only or type-mismatched overlapping variables
///   missing).
/// - Clears `sortedby`, preserves `r()`, preserves master dataset label, merges `_dta`
///   characteristics (master wins), and appends non-overlapping using variables and their
///   metadata.
fn exec_cross(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Err(SessionError::runtime(100, "using required"));
    }
    let (main, opts_raw) = split_options(trimmed);
    if !opts_raw.trim().is_empty() || main.len() != trimmed.len() {
        return Err(SessionError::runtime(101, "options not allowed"));
    }
    let tokens = split_quoted_tokens(main.trim())?;
    let Some(using_idx) = tokens.iter().position(|t| t == "using") else {
        return Err(SessionError::runtime(101, "using required"));
    };
    if using_idx > 0 {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let Some(first_tok) = tokens.get(using_idx + 1) else {
        return Err(SessionError::syntax("cross: filename required"));
    };
    if !(first_tok.starts_with('"') || first_tok.starts_with("`\"")) && first_tok.contains('[') {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    if let Some(extra) = tokens.get(using_idx + 2) {
        let is_if = extra.eq_ignore_ascii_case("if")
            || (extra.len() > 2
                && extra[..2].eq_ignore_ascii_case("if")
                && matches!(
                    extra.as_bytes()[2],
                    b'(' | b'[' | b'!' | b'~' | b'-' | b'+' | b'"' | b'`'
                ));
        let is_in = extra.eq_ignore_ascii_case("in")
            || (extra.len() > 2
                && extra[..2].eq_ignore_ascii_case("in")
                && matches!(extra.as_bytes()[2], b'-' | b'/'));
        if is_if || is_in || extra.starts_with('[') {
            return Err(SessionError::runtime(
                101,
                format!("{extra} not allowed on cross"),
            ));
        }
        return Err(SessionError::syntax("cross: invalid syntax"));
    }
    let using_ds = load_using_file(session, first_tok)?;

    let master = session.dataset();
    let n_m = master.n_obs();
    let n_u = using_ds.n_obs();
    if n_u == 0 {
        return Err(SessionError::runtime(111, "no observations in using data"));
    }

    let (n_out, out_vars): (usize, Vec<StataVariable>) = if n_m == 0 {
        let using_rows: Vec<Option<usize>> = (0..n_u).map(Some).collect();
        let missing_rows: Vec<Option<usize>> = vec![None; n_u];
        let mut vars = Vec::with_capacity(master.variables().len() + using_ds.variables().len());
        for mvar in master.variables() {
            if let Some(uvar) = using_ds.variable(&mvar.name)
                && let Some(ty) = promote_storage_types(mvar.storage_type(), uvar.storage_type())
            {
                let data = cast_column(&gather_column(uvar.data(), &using_rows), ty)?;
                let mut out = var_like(mvar, data);
                if out.storage_type() != mvar.storage_type() {
                    out.display_format =
                        widen_string_format(&mvar.display_format, out.storage_type());
                }
                vars.push(out);
            } else {
                vars.push(var_like(mvar, gather_column(mvar.data(), &missing_rows)));
            }
        }
        for uvar in using_ds.variables() {
            if master.variable(&uvar.name).is_none() {
                vars.push(var_like(uvar, gather_column(uvar.data(), &using_rows)));
            }
        }
        (n_u, vars)
    } else {
        let n_out = n_m
            .checked_mul(n_u)
            .ok_or_else(|| SessionError::runtime(900, "cross: too many observations"))?;
        session.skip_sort(2 * n_out);
        let mut master_rows = Vec::with_capacity(n_out);
        let mut using_rows = Vec::with_capacity(n_out);
        for u in 0..n_u {
            for m in 0..n_m {
                master_rows.push(Some(m));
                using_rows.push(Some(u));
            }
        }
        let mut vars = Vec::with_capacity(master.variables().len() + using_ds.variables().len());
        for mvar in master.variables() {
            vars.push(var_like(mvar, gather_column(mvar.data(), &master_rows)));
        }
        for uvar in using_ds.variables() {
            if master.variable(&uvar.name).is_none() {
                vars.push(var_like(uvar, gather_column(uvar.data(), &using_rows)));
            }
        }
        (n_out, vars)
    };

    let mut value_labels = master.shared_value_labels();
    value_labels.add_missing(&using_ds.shared_value_labels());
    let mut chars = master.shared_characteristics();
    add_characteristics(
        &mut chars,
        &using_ds.shared_characteristics(),
        false,
        |_| true,
    );
    let master_source_path = master.source_path().map(str::to_string);
    let master_file_date = master.file_date().map(str::to_string);
    let mut crossed = Assembly {
        n_obs: n_out,
        vars: out_vars,
        label: master.dataset_label_raw_bytes().map(<[u8]>::to_vec),
        value_labels,
        chars,
        sort_keys: Vec::new(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    crossed.set_source_path(master_source_path);
    crossed.set_file_date(master_file_date);
    session.set_dataset(crossed);
    Ok(())
}

/// Execute `xpose, clear [format varname promote]` (black-box verified against StataNow/SE 19.5).
fn exec_xpose(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    if !main_raw.trim().is_empty() {
        return Err(SessionError::syntax("xpose does not accept a varlist"));
    }
    let mut clear = false;
    let mut keep_varname = false;
    let mut promote = false;
    let mut keep_format = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "clear" {
            clear = true;
        } else if !l.is_empty() && "varname".starts_with(&l) {
            keep_varname = true;
        } else if !l.is_empty() && "promote".starts_with(&l) {
            promote = true;
        } else if !l.is_empty() && "format".starts_with(&l) {
            keep_format = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    if !clear {
        return Err(SessionError::runtime(198, "option clear required"));
    }

    let old_ds = session.dataset();
    let old_n = old_ds.n_obs();
    let varname_idx = old_ds
        .variable_index("_varname")
        .filter(|&idx| old_ds.variables()[idx].storage_type().is_string());

    // Source variables to become rows in the transposed dataset (excluding string `_varname`).
    let src_indices: Vec<usize> = (0..old_ds.n_vars())
        .filter(|&i| Some(i) != varname_idx)
        .collect();
    let new_n = src_indices.len();

    // Determine target numeric storage type (`double` when `promote` and any numeric source is
    // `double`/`long`, else `float`) and widest numeric display format if `format` was requested.
    let mut use_double = false;
    let mut widest_fmt: Option<(usize, String)> = None;
    for &si in &src_indices {
        let v = &old_ds.variables()[si];
        let st = v.storage_type();
        if promote && matches!(st, StataStorageType::Double | StataStorageType::Long) {
            use_double = true;
        }
        if keep_format && !st.is_string() {
            let w: usize = v
                .display_format
                .trim_start_matches('%')
                .trim_start_matches('-')
                .split('.')
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(9);
            if widest_fmt.as_ref().is_none_or(|(bw, _)| w > *bw) {
                widest_fmt = Some((w, v.display_format.clone()));
            }
        }
    }
    let target_storage = if use_double {
        StataStorageType::Double
    } else {
        StataStorageType::Float
    };
    let target_fmt = widest_fmt.map(|(_, f)| f).unwrap_or_else(|| {
        if use_double {
            "%10.0g".to_string()
        } else {
            "%9.0g".to_string()
        }
    });

    // Determine new column names: from `_varname` when present and valid/unique, else `v1..vN`.
    let mut new_col_names: Vec<String> = Vec::with_capacity(old_n);
    let mut used_names: HashSet<String> = HashSet::new();
    for r in 0..old_n {
        let cand = varname_idx
            .and_then(|vi| old_ds.variables()[vi].data().get(r))
            .and_then(|val| match val {
                StataValue::Str(s) => Some(s),
                StataValue::StrBytes(b) => Some(crate::byte_text::bytes_to_text(&b).into_owned()),
                StataValue::StrL(l) => {
                    Some(crate::byte_text::bytes_to_text(l.as_bytes()).into_owned())
                }
                _ => None,
            })
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && is_valid_stata_varname(s) && !used_names.contains(s));
        let name = cand.unwrap_or_else(|| {
            let mut k = r + 1;
            loop {
                let n = format!("v{k}");
                if !used_names.contains(&n) {
                    break n;
                }
                k += 1;
            }
        });
        used_names.insert(name.clone());
        new_col_names.push(name);
    }

    let mut out_vars: Vec<StataVariable> = Vec::with_capacity(old_n + usize::from(keep_varname));
    for (r, col_name) in new_col_names.into_iter().enumerate() {
        let mut col = ColumnData::empty_of_type(target_storage, new_n);
        for (new_row, &si) in src_indices.iter().enumerate() {
            let src_var = &old_ds.variables()[si];
            if !src_var.storage_type().is_string()
                && let Some(num) = src_var.data().get_num(r)
            {
                col.set_value(new_row, StataValue::Numeric(num))?;
            }
        }
        let mut var = StataVariable::new(col_name, col);
        var.display_format = target_fmt.clone();
        out_vars.push(var);
    }

    if keep_varname {
        let names: Vec<String> = src_indices
            .iter()
            .map(|&si| old_ds.variables()[si].name.clone())
            .collect();
        let width = names.iter().map(String::len).max().unwrap_or(1).max(8);
        let mut col = ColumnData::empty_of_type(StataStorageType::Str(width as u16), new_n);
        for (new_row, nm) in names.into_iter().enumerate() {
            col.set_value(new_row, StataValue::Str(nm))?;
        }
        let mut var = StataVariable::new("_varname".to_string(), col);
        var.display_format = format!("%{}s", width.max(9));
        out_vars.push(var);
    }

    let mut new_ds = StataDataset::new();
    new_ds.set_obs(new_n)?;
    for var in out_vars {
        new_ds.add_variable(var)?;
    }
    session.set_dataset(new_ds);
    Ok(())
}

/// Execute Stata `[D] separate varname [if] [in], by(byvar | exp)
/// [generate(stubname) veryshortlabel shortlabel sequential missing]`.
pub fn exec_separate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // `if` and `by()` read the `r()` from before the command, which even a failing one clears.
    let done = separate(session, rest);
    if done.is_err() {
        session.r_returns_mut().clear();
    }
    done
}

#[allow(clippy::too_many_lines)]
fn separate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (var_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), var_raw.trim(), false)?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if vars.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let src_name = vars[0].clone();

    let mut by_spec: Option<String> = None;
    let mut gen_stub: Option<String> = None;
    let mut shortlabel = false;
    let mut veryshortlabel = false;
    let mut sequential = false;
    let mut include_missing = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "by" {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::runtime(198, "option by() required"))?;
            by_spec = Some(arg.to_string());
        } else if !l.is_empty() && "generate".starts_with(&l) {
            let arg = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("generate() requires a stubname"))?;
            gen_stub = Some(arg.to_string());
        } else if l.len() >= 5 && "shortlabel".starts_with(&l) {
            opt.no_arg()?;
            shortlabel = true;
        } else if l.len() >= 9 && "veryshortlabel".starts_with(&l) {
            opt.no_arg()?;
            veryshortlabel = true;
        } else if l.len() >= 3 && "sequential".starts_with(&l) {
            opt.no_arg()?;
            sequential = true;
        } else if l.len() >= 4 && "missing".starts_with(&l) {
            opt.no_arg()?;
            include_missing = true;
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }
    let Some(by_raw) = by_spec else {
        return Err(SessionError::runtime(198, "option by() required"));
    };
    let stub = gen_stub.unwrap_or_else(|| src_name.clone());
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();
    if !mask.iter().any(|&k| k) {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let src_var = session
        .dataset()
        .variable(&src_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {src_name} not found")))?
        .clone();
    // Black-box Stata 19.5: `separate` labels always use the source variable's NAME (`v, g == 0`),
    // never its variable label.
    let src_base_label = src_name.clone();

    // Determine whether `by(...)` names an existing single variable or a general expression.
    let single_by_var = if !by_raw.contains([
        '=', '!', '<', '>', '&', '|', '+', '-', '*', '/', '(', ')', '"',
    ]) {
        match resolve_varlist(session.dataset(), &by_raw, false) {
            Ok(v) if v.len() > 1 => {
                return Err(SessionError::runtime(103, "too many variables specified"));
            }
            Ok(v) if v.len() == 1 => Some(v[0].clone()),
            _ => None,
        }
    } else {
        None
    };

    let by_index = single_by_var
        .as_ref()
        .and_then(|name| session.dataset().variable_index(name));
    // Build `(group_name, group_label, member_mask)` triples in Stata order.
    let mut groups: Vec<(String, String, Vec<bool>)> = Vec::new();
    if let Some(by_var_name) = single_by_var {
        let by_var = session
            .dataset()
            .variable(&by_var_name)
            .expect("validated")
            .clone();
        let val_labels = by_var
            .value_label_name
            .as_deref()
            .and_then(|ln| session.dataset().value_labels().get(ln))
            .cloned();
        let mut used = mask.clone();
        if !include_missing {
            by_var.data().unselect_missing(&mut used);
        }
        let by = by_index.expect("validated");
        let data = session.dataset();
        let levels = data.column_levels(by, &used, session.processors());
        let mut distinct: Vec<Cell> = (levels.first_rows.iter())
            .map(|&row| Cell::of(by_var.data(), row))
            .collect();
        if distinct.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        let mut codes: Vec<u32> = (0..).take(distinct.len()).collect();
        // Black-box Stata 19.5: empty strings (`""`) are string missing values and sort AFTER all
        // non-missing string values with suffix `_` (matching numeric missing values `.` -> `_`).
        if matches!(&distinct[0], Cell::Str(text) if text.is_empty()) {
            distinct.rotate_left(1);
            codes.rotate_left(1);
        }
        // Black-box Stata 19.5: missing values ALWAYS receive `_` / `_a`..`_z` suffixes (even
        // with `sequential` or when non-missing values are negative/non-integer/`>=9999`), while
        // non-missing groups use their numeric value suffixes iff `!sequential` and every
        // non-missing distinct value is an integer in `0..=9998` producing a valid varname
        // (otherwise sequential `1..=k`).
        let missing_suffix_for = |c: &Cell| -> Option<String> {
            match c {
                Cell::Num(StataNum::Missing(m)) => {
                    let suf = match m {
                        crate::session::StataMissing::Dot => "_".to_string(),
                        ext => format!("_{}", ext.as_str().trim_start_matches('.')),
                    };
                    Some(suf)
                }
                Cell::Str(s) if s.is_empty() => Some("_".to_string()),
                _ => None,
            }
        };
        let nonmiss_value_suffix_for = |c: &Cell| -> Option<String> {
            match c {
                Cell::Num(StataNum::Finite(v))
                    if v.is_finite() && *v >= 0.0 && v.fract() == 0.0 && *v < 9999.0 =>
                {
                    let suf = format!("{}", *v as i64);
                    is_valid_stata_varname(&format!("{stub}{suf}")).then_some(suf)
                }
                _ => None,
            }
        };
        let use_value_suffix = !sequential
            && distinct
                .iter()
                .filter(|c| !c.is_missing())
                .all(|c| nonmiss_value_suffix_for(c).is_some());
        let mut nonmiss_seq = 0usize;
        for (key, code) in distinct.iter().zip(codes) {
            let suffix = if let Some(msuf) = missing_suffix_for(key) {
                msuf
            } else if use_value_suffix {
                nonmiss_value_suffix_for(key)
                    .ok_or_else(|| SessionError::runtime(198, format!("{stub} invalid name")))?
            } else {
                nonmiss_seq += 1;
                format!("{nonmiss_seq}")
            };
            let new_name = format!("{stub}{suffix}");
            if !is_valid_stata_varname(&new_name) {
                return Err(SessionError::runtime(
                    198,
                    format!("{new_name} invalid name"),
                ));
            }
            if session.dataset().variable(&new_name).is_some()
                || groups.iter().any(|(n, _, _)| n == &new_name)
            {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {new_name} already defined"),
                ));
            }
            let val_text = match key {
                Cell::Num(StataNum::Finite(v)) => {
                    if v.fract() == 0.0
                        && let Some(lbl) = val_labels.as_ref().and_then(|m| m.get(&(*v as i32)))
                    {
                        lbl.clone()
                    } else {
                        let t = key.text();
                        if let Some(rest) = t.strip_prefix("0.") {
                            format!(".{rest}")
                        } else if let Some(rest) = t.strip_prefix("-0.") {
                            format!("-.{rest}")
                        } else {
                            t
                        }
                    }
                }
                _ => key.text(),
            };
            let label = if veryshortlabel {
                val_text
            } else if shortlabel {
                format!("{by_var_name} == {val_text}")
            } else {
                format!("{src_base_label}, {by_var_name} == {val_text}")
            };
            let gmask = levels.codes.iter().map(|&of_row| of_row == code).collect();
            groups.push((new_name, label, gmask));
        }
    } else {
        // Expression form `by(exp)`: must evaluate strictly to 0, 1, or missing (Stata r(9)
        // "assertion is false" on any other value).
        let expr = crate::runtime::expr::parse_expr(&by_raw)?;
        let mut false_mask = vec![false; n_obs];
        let mut true_mask = vec![false; n_obs];
        let mut miss_mask = vec![false; n_obs];
        let mut any_false = false;
        let mut any_true = false;
        let mut any_miss = false;
        for (row, &keep) in mask.iter().enumerate() {
            if !keep {
                continue;
            }
            let v = crate::runtime::expr::eval_expr(&expr, session, Some(row))?;
            match v.as_num()? {
                StataNum::Missing(_) => {
                    miss_mask[row] = true;
                    any_miss = true;
                }
                StataNum::Finite(0.0) => {
                    false_mask[row] = true;
                    any_false = true;
                }
                StataNum::Finite(1.0) => {
                    true_mask[row] = true;
                    any_true = true;
                }
                StataNum::Finite(_) => {
                    return Err(SessionError::runtime(9, "assertion is false"));
                }
            }
        }
        let mut specs: Vec<(usize, String, Vec<bool>)> = Vec::new();
        if any_false {
            let lbl = if veryshortlabel || shortlabel {
                format!("!({by_raw})")
            } else {
                format!("{src_base_label}, !({by_raw})")
            };
            specs.push((0, lbl, false_mask));
        }
        if any_true {
            let lbl = if veryshortlabel || shortlabel {
                by_raw.clone()
            } else {
                format!("{src_base_label}, {by_raw}")
            };
            specs.push((1, lbl, true_mask));
        }
        if include_missing && any_miss {
            let lbl = if veryshortlabel || shortlabel {
                format!("missing({by_raw})")
            } else {
                format!("{src_base_label}, missing({by_raw})")
            };
            specs.push((2, lbl, miss_mask));
        }
        if specs.is_empty() {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        for (seq_i, (code, label, gmask)) in specs.into_iter().enumerate() {
            let suffix = if sequential { seq_i + 1 } else { code };
            let new_name = format!("{stub}{suffix}");
            if !is_valid_stata_varname(&new_name) {
                return Err(SessionError::runtime(
                    198,
                    format!("{new_name} invalid name"),
                ));
            }
            if session.dataset().variable(&new_name).is_some()
                || groups.iter().any(|(n, _, _)| n == &new_name)
            {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {new_name} already defined"),
                ));
            }
            groups.push((new_name, label, gmask));
        }
    }

    match by_index {
        Some(by) => session.inner_sort_of_sample(&mask, &[by]),
        None => {
            let mut group = vec![usize::MAX; n_obs];
            for (number, (_, _, rows)) in groups.iter().enumerate() {
                for row in (0..n_obs).filter(|&row| rows[row]) {
                    group[row] = number;
                }
            }
            session.inner_sort_by(n_obs, |a, b| (mask[a], group[a]).cmp(&(mask[b], group[b])));
        }
    }
    let mut created_names = Vec::with_capacity(groups.len());
    for (new_name, label, gmask) in groups {
        let numbers = src_var.data().numbers_where(|row| gmask[row]);
        let mut col = numbers.unwrap_or_else(|| {
            let mut col = ColumnData::empty_of_type(src_var.storage_type(), n_obs);
            for (row, _) in gmask.iter().enumerate().filter(|(_, on)| **on) {
                if let Some(v) = src_var.data().get(row) {
                    let _ = col.set_value(row, v);
                }
            }
            col
        });
        // Black-box Stata 19.5: `separate` losslessly compresses newly created variables
        // (matching Stata `compress`: integer-valued floats/doubles narrow to byte/int/long,
        // fixed strings narrow to tightest `str#`, while fractional doubles remain `double`).
        if let Some(target_ty) = compress_variable_type(&col, src_var.storage_type())
            && target_ty != src_var.storage_type()
        {
            if matches!(target_ty, StataStorageType::Str(_)) {
                let mut narrowed = ColumnData::empty_of_type(target_ty, n_obs);
                for r in 0..n_obs {
                    if let Some(v) = col.get(r) {
                        let _ = narrowed.set_value(r, v);
                    }
                }
                col = narrowed;
            } else {
                col = cast_column(&col, target_ty)?;
            }
        }
        let mut new_var = StataVariable::new(new_name.clone(), col);
        new_var.display_format = src_var.display_format.clone();
        new_var.value_label_name = src_var.value_label_name.clone();
        new_var.set_label_bytes(Some(crate::byte_text::text_to_bytes(&label).into_owned()));
        session.dataset_mut().add_variable(new_var)?;
        created_names.push(new_name);
    }

    session.r_returns_mut().clear();
    session
        .r_returns_mut()
        .set_macro("varlist", created_names.join(" "));
    Ok(())
}

/// Tightest lossless storage type for `col` (following Stata `compress` rules: never
/// demotes `double` to `float`, narrows integer-only numeric columns to `byte`/`int`/`long`,
/// and narrows fixed `str#` columns to the tightest length `>= 1`).
fn compress_variable_type(col: &ColumnData, orig_ty: StataStorageType) -> Option<StataStorageType> {
    if let StataStorageType::Str(width) = orig_ty {
        let mut max_len = 1usize;
        for r in 0..col.len() {
            if let Some(v) = col.get(r) {
                let len = match v {
                    StataValue::Str(s) => s.len(),
                    StataValue::StrBytes(b) => b.len(),
                    _ => 0,
                };
                max_len = max_len.max(len);
            }
        }
        let target = u16::try_from(max_len).unwrap_or(width).min(width);
        return Some(StataStorageType::Str(target));
    }
    if !orig_ty.is_numeric() {
        return None;
    }
    let Some(range) = col.whole_range() else {
        return Some(orig_ty);
    };
    let candidate = match range {
        None | Some((-127.., ..=100)) => StataStorageType::Byte,
        Some((-32_767.., ..=32_740)) => StataStorageType::Int,
        Some(_) => StataStorageType::Long,
    };
    let byte_width = |t: StataStorageType| match t {
        StataStorageType::Byte => 1usize,
        StataStorageType::Int => 2,
        StataStorageType::Long | StataStorageType::Float => 4,
        StataStorageType::Double => 8,
        _ => usize::MAX,
    };
    if byte_width(candidate) < byte_width(orig_ty) {
        Some(candidate)
    } else {
        Some(orig_ty)
    }
}

/// Expand Stata new-varlist hyphenated stubs (`v1-v3` -> `v1 v2 v3`) inside `stack, into(...)`.
fn expand_newvar_range_tokens(raw: &str) -> Result<Vec<String>, SessionError> {
    let mut out = Vec::new();
    for tok in raw.split_whitespace() {
        if let Some((lhs, rhs)) = tok.split_once('-') {
            if lhs.is_empty() || rhs.is_empty() || rhs.contains('-') {
                return Err(SessionError::syntax(format!("{tok} invalid name")));
            }
            fn split_num(s: &str) -> Option<(&str, usize)> {
                let d_start = s
                    .rfind(|c: char| !c.is_ascii_digit())
                    .map_or(0, |idx| idx + 1);
                if d_start >= s.len() {
                    return None;
                }
                let n = s[d_start..].parse::<usize>().ok()?;
                Some((&s[..d_start], n))
            }
            if let (Some((lp, ln)), Some((rp, rn))) = (split_num(lhs), split_num(rhs))
                && !lp.is_empty()
                && lp == rp
                && ln <= rn
                && rn - ln <= 10_000
            {
                for k in ln..=rn {
                    let nm = format!("{lp}{k}");
                    if !is_valid_stata_varname(&nm) {
                        return Err(SessionError::syntax(format!("{nm} invalid name")));
                    }
                    out.push(nm);
                }
                continue;
            }
            return Err(SessionError::syntax(format!("{tok} invalid name")));
        }
        if !is_valid_stata_varname(tok) {
            return Err(SessionError::syntax(format!("{tok} invalid name")));
        }
        out.push(tok.to_string());
    }
    Ok(out)
}

fn widen_numeric_type(a: StataStorageType, b: StataStorageType) -> StataStorageType {
    use StataStorageType::{Byte, Double, Float, Int, Long};
    match (a, b) {
        (Double, _) | (_, Double) => Double,
        (Float, Long) | (Long, Float) => Double,
        (Float, _) | (_, Float) => Float,
        (Long, _) | (_, Long) => Long,
        (Int, _) | (_, Int) => Int,
        _ => Byte,
    }
}

/// Execute `[D] stack varlist [if] [in], {into(newvars) | group(#)} [clear wide]`.
pub fn exec_stack(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (body, opts_str) = split_options(rest);
    let (varlist_part, if_expr, in_range) = extract_if_in(body)?;
    if varlist_part.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }

    // Expand each varlist token independently so repeated variables (e.g. `stack id x id y`)
    // keep their positions, matching Stata's `[D] stack`.
    let mut vars = Vec::new();
    for tok in varlist_part.split_whitespace() {
        let expanded = resolve_varlist(session.dataset(), tok, false)?;
        vars.extend(expanded);
    }
    if vars.len() < 2 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    if vars.iter().any(|v| v == "_stack") {
        return Err(SessionError::runtime(
            110,
            "variable _stack already defined",
        ));
    }

    let mut into_names: Option<Vec<String>> = None;
    let mut group_count: Option<usize> = None;
    let mut clear_seen = false;
    let mut wide = false;

    for tok in parse_options(opts_str)? {
        match tok.raw_name.as_str() {
            "i" | "in" | "int" | "into" => {
                if into_names.is_some() {
                    return Err(SessionError::syntax(
                        "option into() specified more than once",
                    ));
                }
                let raw = tok
                    .arg
                    .ok_or_else(|| SessionError::syntax("stack: into() requires variable names"))?;
                let names = expand_newvar_range_tokens(&raw)?;
                if names.is_empty() {
                    return Err(SessionError::syntax(
                        "stack: into() requires variable names",
                    ));
                }
                into_names = Some(names);
            }
            "g" | "gr" | "gro" | "grou" | "group" => {
                if group_count.is_some() {
                    return Err(SessionError::syntax(
                        "option group() specified more than once",
                    ));
                }
                let raw = tok
                    .arg
                    .ok_or_else(|| SessionError::syntax("stack: group() requires an integer"))?;
                let g: usize =
                    raw.trim().parse().ok().filter(|&v| v >= 2).ok_or_else(|| {
                        SessionError::syntax(format!("stack: invalid group({raw})"))
                    })?;
                group_count = Some(g);
            }
            "clear" => {
                if tok.arg.is_some() {
                    return Err(SessionError::syntax("option clear() not allowed"));
                }
                if clear_seen {
                    return Err(SessionError::syntax(
                        "option clear specified more than once",
                    ));
                }
                clear_seen = true;
            }
            "wi" | "wid" | "wide" => {
                if tok.arg.is_some() {
                    return Err(SessionError::syntax("option wide() not allowed"));
                }
                if wide {
                    return Err(SessionError::syntax("option wide specified more than once"));
                }
                wide = true;
            }
            _ => {
                return Err(SessionError::option_not_allowed(&tok.raw_name));
            }
        }
    }

    let (target_names, n_groups, n_cols) = match (into_names, group_count) {
        (Some(_), Some(_)) => {
            return Err(SessionError::syntax(
                "stack: into() and group() may not be combined",
            ));
        }
        (None, None) => {
            return Err(SessionError::syntax(
                "stack: either into() or group() is required",
            ));
        }
        (Some(names), None) => {
            let k = names.len();
            if !vars.len().is_multiple_of(k) {
                return Err(SessionError::runtime(
                    198,
                    format!(
                        "stack: number of variables ({}) must be a multiple of into() ({k})",
                        vars.len()
                    ),
                ));
            }
            let g = vars.len() / k;
            if g < 2 {
                return Err(SessionError::runtime(
                    198,
                    "stack: at least 2 groups are required",
                ));
            }
            (names, g, k)
        }
        (None, Some(g)) => {
            if !vars.len().is_multiple_of(g) {
                return Err(SessionError::runtime(
                    198,
                    format!(
                        "stack: number of variables ({}) must be a multiple of group({g})",
                        vars.len()
                    ),
                ));
            }
            let k = vars.len() / g;
            let names: Vec<String> = vars[..k].to_vec();
            (names, g, k)
        }
    };

    // Validate distinct target names and disallow `_stack` collision.
    let mut target_set = HashSet::new();
    for n in &target_names {
        if n == "_stack" {
            return Err(SessionError::runtime(
                110,
                "variable _stack already defined",
            ));
        }
        if !target_set.insert(n.as_str()) {
            return Err(SessionError::runtime(
                110,
                format!("variable {n} already defined"),
            ));
        }
    }

    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let selected_rows: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(r, &keep)| keep.then_some(r))
        .collect();
    let n_sel = selected_rows.len();
    let total_rows = n_sel * n_groups;

    let ds = session.dataset();
    let mut new_vars: Vec<StataVariable> = Vec::new();

    // 1. `_stack` indicator (1..=n_groups): Stata creates `int` (or `long` when > 32,740 groups).
    let stack_ty = if n_groups <= 32_740 {
        StataStorageType::Int
    } else {
        StataStorageType::Long
    };
    let mut stack_col = ColumnData::empty_of_type(stack_ty, total_rows);
    for g in 0..n_groups {
        let g_val = StataValue::Numeric(StataNum::Finite((g + 1) as f64));
        for i in 0..n_sel {
            let _ = stack_col.set_value(g * n_sel + i, g_val.clone());
        }
    }
    new_vars.push(StataVariable::new("_stack".to_string(), stack_col));

    // 2. Stacked target columns. Black-box Stata 19.5: the first variable in column `s` sets the
    // string-vs-numeric kind; groups of the opposite kind contribute missing/empty values (no
    // r(109)), value labels are dropped, and display formats use the first variable's storage-type
    // default format (`byte`/`int` -> `%8.0g`, `float` -> `%9.0g`, etc.).
    let mut col_merged_types: Vec<StataStorageType> = Vec::with_capacity(n_cols);
    for s in 0..n_cols {
        let first_var = ds.variable(&vars[s]).expect("resolved");
        let is_str = first_var.storage_type().is_string();
        let mut merged_ty = first_var.storage_type();
        for g in 1..n_groups {
            let src = ds.variable(&vars[g * n_cols + s]).expect("resolved");
            let ty = src.storage_type();
            if ty.is_string() != is_str {
                continue;
            }
            merged_ty = if is_str {
                match (merged_ty, ty) {
                    (StataStorageType::StrL, _) | (_, StataStorageType::StrL) => {
                        StataStorageType::StrL
                    }
                    (StataStorageType::Str(a), StataStorageType::Str(b)) => {
                        StataStorageType::Str(a.max(b))
                    }
                    _ => merged_ty,
                }
            } else {
                widen_numeric_type(merged_ty, ty)
            };
        }
        col_merged_types.push(merged_ty);
        let mut col = ColumnData::empty_of_type(merged_ty, total_rows);
        for g in 0..n_groups {
            let src = ds.variable(&vars[g * n_cols + s]).expect("resolved");
            if src.storage_type().is_string() != is_str {
                continue;
            }
            for (i, &orig_row) in selected_rows.iter().enumerate() {
                if let Some(val) = src.data().get(orig_row) {
                    let _ = col.set_value(g * n_sel + i, val);
                }
            }
        }
        let mut var = StataVariable::new(target_names[s].clone(), col);
        var.display_format = first_var.storage_type().default_format();
        new_vars.push(var);
    }

    // 3. Optional `wide`: preserve each unique original variable not colliding with `_stack` or
    // `target_names`, filled ONLY in the FIRST group where that original variable appeared
    // (black-box Stata 19.5: `stack a b a c, into(x y) wide` leaves `a` missing in group 2).
    if wide {
        let mut emitted: HashSet<String> = HashSet::new();
        emitted.insert("_stack".to_string());
        for n in &target_names {
            emitted.insert(n.clone());
        }
        for orig_name in &vars {
            if !emitted.insert(orig_name.clone()) {
                continue;
            }
            let src = ds.variable(orig_name).expect("resolved");
            let mut wide_ty = src.storage_type();
            let mut first_g_found: Option<usize> = None;
            for g in 0..n_groups {
                for s in 0..n_cols {
                    if vars[g * n_cols + s] == *orig_name && first_g_found.is_none() {
                        first_g_found = Some(g);
                        if col_merged_types[s].is_string() == wide_ty.is_string() {
                            wide_ty = col_merged_types[s];
                        }
                    }
                }
            }
            let mut col = ColumnData::empty_of_type(wide_ty, total_rows);
            if let Some(first_g) = first_g_found {
                for (i, &orig_row) in selected_rows.iter().enumerate() {
                    if let Some(val) = src.data().get(orig_row) {
                        let _ = col.set_value(first_g * n_sel + i, val);
                    }
                }
            }
            let var = StataVariable::new(orig_name.clone(), col);
            new_vars.push(var);
        }
    }

    let mut dta_chars = ds.shared_characteristics();
    dta_chars.keep_targets(|target| target == CHAR_TARGET_DTA);
    let stacked = Assembly {
        n_obs: total_rows,
        vars: new_vars,
        label: ds.dataset_label_raw_bytes().map(<[u8]>::to_vec),
        value_labels: ValueLabels::default(),
        chars: dta_chars,
        sort_keys: Vec::new(),
        active_sample: None,
        stored_samples: StoredSamples::default(),
    }
    .build()?;
    session.set_dataset(stacked);
    Ok(())
}

/// The line `-> g = 1, h = a` in front of the results of the group that starts at `row`, as
/// `display` takes it.
///
/// Black-box Stata 19.5: values stand in their format or as their value label without the blanks
/// around it. A string that is wider than 40 columns ends in `..`, and `display` reads its
/// directives.
#[must_use]
pub fn by_group_header(ds: &StataDataset, by_vars: &[String], row: usize) -> String {
    let part = |name: &String| {
        let var = ds.variable(name)?;
        let value = var.data().get(row)?;
        let text = match &value {
            StataValue::Numeric(number) => match lookup_value_label(ds, var, *number) {
                Some(label) => without_directives(display_text(label).trim_ascii()),
                None => format_cell(*number, &var.display_format).trim().to_string(),
            },
            text => {
                let text = String::from_utf8_lossy(text.as_bytes_if_string()?);
                let width = screen_width(&text).min(40);
                fit_cell(&text, width, true)
            }
        };
        Some(format!("{name} = {text}"))
    };
    let parts: Vec<String> = by_vars.iter().filter_map(part).collect();
    format!("-> {}", parts.join(", "))
}

/// `text` for `display`, which is to print its braces.
fn without_directives(text: &str) -> String {
    let brace = |ch: char| match ch {
        '{' => "{c -(}".to_string(),
        '}' => "{c )-}".to_string(),
        ch => ch.to_string(),
    };
    text.chars().map(brace).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite_values(col: &ColumnData) -> Vec<Option<f64>> {
        (0..col.len())
            .map(|r| match col.get_num(r) {
                Some(StataNum::Finite(v)) => Some(v),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn append_source_ordinals_use_the_smallest_type_with_finite_room() {
        let ordinals: Vec<usize> = (0..=100).collect();
        let col = source_ordinal_column(&ordinals, 100);
        assert_eq!(col.storage_type(), StataStorageType::Byte);
        assert_eq!(col.get_num(100), Some(StataNum::Finite(100.0)));

        // 101 is `.` in a byte, so 101 files need an int.
        let ordinals: Vec<usize> = (0..=101).collect();
        let col = source_ordinal_column(&ordinals, 101);
        assert_eq!(col.storage_type(), StataStorageType::Int);
        assert_eq!(col.get_num(101), Some(StataNum::Finite(101.0)));

        let ordinals: Vec<usize> = (0..=130).collect();
        let col = source_ordinal_column(&ordinals, 130);
        assert_eq!(col.storage_type(), StataStorageType::Int);
        let values = finite_values(&col);
        assert_eq!(
            values[127..=130].to_vec(),
            vec![Some(127.0), Some(128.0), Some(129.0), Some(130.0)]
        );
        assert!(values.iter().enumerate().all(|(i, v)| *v == Some(i as f64)));

        let boundaries = [
            (32_740, StataStorageType::Int),
            (32_741, StataStorageType::Long),
            (2_147_483_620, StataStorageType::Long),
            (2_147_483_621, StataStorageType::Double),
        ];
        for (max_id, ty) in boundaries {
            let col = source_ordinal_column(&[0, max_id], max_id);
            assert_eq!(col.storage_type(), ty, "{max_id}");
            assert_eq!(col.get_num(1), Some(StataNum::Finite(max_id as f64)));
        }
    }

    /// Black-box Stata 19.5 (saved `.dta` value-label tables): `merge` keeps a `_merge` value
    /// label the master already defines (partial, extra values, also under `generate()`), and
    /// otherwise defines the standard label even when the using data brings its own `_merge`.
    #[test]
    fn merge_keeps_an_existing_master_merge_label() {
        let dir = std::env::temp_dir().join(format!(
            "rustata-merge-label-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut session = StataSession::new(&dir);
        session
            .run_script(
                "clear\nset obs 2\ngen id = cond(_n==1, 1, 3)\ngen u = id*10\nsave u_plain, replace\nlabel define _merge 1 \"U one\" 7 \"U seven\"\nsave u_lab, replace\n",
            )
            .unwrap();
        let master = "clear\nset obs 2\ngen id = _n\ngen m = _n\n";
        let merge_label = |session: &StataSession| -> Vec<(i32, String)> {
            session
                .dataset()
                .value_labels()
                .get("_merge")
                .expect("a _merge value label")
                .iter()
                .map(|(k, v)| (*k, v.clone()))
                .collect()
        };
        let own = |pairs: &[(i32, &str)]| -> Vec<(i32, String)> {
            pairs.iter().map(|(k, v)| (*k, (*v).to_string())).collect()
        };
        let standard = own(&[
            (1, "Master only (1)"),
            (2, "Using only (2)"),
            (3, "Matched (3)"),
            (4, "Missing updated (4)"),
            (5, "Nonmissing conflict (5)"),
        ]);

        // A: a partial master label is kept as is.
        session
            .run_script(&format!(
                "{master}label define _merge 1 \"foo\" 2 \"bar\"\nmerge 1:1 id using u_plain\n"
            ))
            .unwrap();
        assert_eq!(merge_label(&session), own(&[(1, "foo"), (2, "bar")]));

        // B: a master label with an extra value is kept as is.
        session
            .run_script(&format!(
                "{master}label define _merge 1 \"x1\" 2 \"x2\" 3 \"x3\" 4 \"x4\" 5 \"x5\" 9 \"nine\"\nmerge 1:1 id using u_plain\n"
            ))
            .unwrap();
        assert_eq!(
            merge_label(&session),
            own(&[
                (1, "x1"),
                (2, "x2"),
                (3, "x3"),
                (4, "x4"),
                (5, "x5"),
                (9, "nine")
            ])
        );

        // C: no existing label defines the standard one.
        session
            .run_script(&format!("{master}merge 1:1 id using u_plain\n"))
            .unwrap();
        assert_eq!(merge_label(&session), standard);

        // D: a using `_merge` label never wins.
        session
            .run_script(&format!("{master}merge 1:1 id using u_lab\n"))
            .unwrap();
        assert_eq!(merge_label(&session), standard);

        // E: generate() attaches the kept master label to the new variable.
        session
            .run_script(&format!(
                "{master}label define _merge 1 \"foo\" 2 \"bar\"\nmerge 1:1 id using u_plain, generate(mm)\n"
            ))
            .unwrap();
        assert_eq!(merge_label(&session), own(&[(1, "foo"), (2, "bar")]));
        assert_eq!(
            session
                .dataset()
                .variable("mm")
                .and_then(|v| v.value_label_name.clone())
                .as_deref(),
            Some("_merge")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_generate_keeps_every_ordinal_past_one_hundred_files() {
        let dir = std::env::temp_dir().join(format!(
            "rustata-append-gen-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut session = StataSession::new(&dir);
        session
            .run_script(
                "clear\nset obs 1\ngen x = 1\nforvalues i = 1/130 {\nquietly replace x = `i'\nquietly save \"f`i'\", replace\n}\n",
            )
            .unwrap();
        let mut script = String::from("clear\nset obs 1\ngen x = 0\nappend using");
        for i in 1..=130 {
            script.push_str(&format!(" f{i}"));
        }
        script.push_str(", generate(src)\n");
        session.run_script(&script).unwrap();
        let ds = session.dataset();
        let src = ds.variable("src").unwrap();
        assert_eq!(src.storage_type(), StataStorageType::Int);
        let values = finite_values(src.data());
        assert_eq!(values.len(), 131);
        for (row, v) in values.iter().enumerate() {
            assert_eq!(*v, Some(row as f64), "row {row}");
        }
        assert_eq!(src.display_format, "%20.0g");
        let labels = ds.value_labels().get("_append").unwrap();
        assert_eq!(
            labels.get(&130).map(String::as_str),
            Some("Appended dataset 130")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
