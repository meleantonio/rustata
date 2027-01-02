//! Native SSC data-management helpers: `unique`, `distinct`, `ereplace`, `winsor`,
//! `winsor2`, `renvars`, and `mat2txt`.
//!
//! Every behaviour is implemented from the packages' public documentation and pinned by
//! black-box differential execution against StataNow/SE 19.5 running the reference SSC
//! packages (`crates/rustata-stata-test/tests/community_parity/community_helpers_parity.rs`). No package source
//! was read. Highlights of the black-box contract:
//!
//! - `unique varlist`: counts distinct combinations over the `if`/`in` sample (missing values
//!   are ordinary values), leaving `r(N)` (sample size) and `r(sum) = r(unique)` (the overall
//!   count, also with `by()`). `by(varlist)` writes each by-group's count to one observation of
//!   the group in a new `float` variable (`gen()` or `_Unique`); `r()` is posted before a name
//!   clash fails with `r(110)`.
//! - `distinct [varlist]`: per-variable (or `joint`) distinct counts, excluding missing values
//!   unless `missing`; `r(N)` / `r(ndistinct)` describe the last variable (or the joint list)
//!   whatever `minimum()` / `maximum()` filter from the display.
//! - `ereplace`: runs the native `egen` engine into a temporary variable and `replace`s the
//!   target inside the `if`/`in` sample (storage promotion as `replace`; position, label and
//!   format kept), leaving `r(N)` = missing values the `egen` call generated.
//! - `winsor` (Cox): `gen()` plus exactly one of `p()` / `h()`; the `h = floor(p N)` lowest and
//!   highest values are pulled to the `(h+1)`th order statistics; the new variable keeps the
//!   source type and format and is labelled `"<var>, Winsorized fraction <p>"`.
//! - `winsor2` (Lian): `cuts(1 99)` percentiles by Stata's `_pctile` rule; new variables keep
//!   the source type (default format), copy the source label (or name), and are missing
//!   outside the sample; `trim` sets the tails missing. `by()` computes thresholds per group in
//!   the source storage type and writes `float` variables.
//! - `renvars`: atomic batch renames (`\` lists or one transformation option); every new name
//!   is validated and collisions are `r(110)` before any variable changes; `test` changes
//!   nothing.
//! - `mat2txt`: a tab-delimited matrix dump with stripes, through the workspace write policy.

use std::collections::BTreeMap;
use std::io::Write as _;

use crate::commands::data_glue::detail_percentile;
use crate::commands::vars_egen::{group_index, key_groups};
use crate::commands::{
    ParsedOption, RowSelection, eval_row_mask, eval_row_selection, extract_if_in,
    is_valid_stata_varname, parse_options, resolve_varlist, split_options, unquote_stata_string,
};
use crate::dataset::{
    ColumnData, StataDataset, StataNum, StataStorageType, StataValue, StataVariable,
};
use crate::runtime::expr::{eval_expr, parse_expr};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession, WriteMode,
};

/// Command words routed to [`exec_community_helper`].
#[must_use]
pub fn is_community_helper(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "unique" | "distinct" | "ereplace" | "winsor" | "winsor2" | "renvars" | "mat2txt" | "cem"
    )
}

/// Execute one of the native SSC helpers.
pub fn exec_community_helper(
    session: &mut StataSession,
    command: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match command {
        "unique" => exec_unique(session, rest),
        "distinct" => exec_distinct(session, rest),
        "ereplace" => exec_ereplace(session, rest),
        "winsor" => exec_winsor(session, rest),
        "winsor2" => exec_winsor2(session, rest),
        "renvars" => exec_renvars(session, rest),
        "mat2txt" => exec_mat2txt(session, rest),
        "cem" => exec_cem(session, rest),
        other => Err(SessionError::not_implemented(format!(
            "{other} (commands::community_helpers)"
        ))),
    }
}

// =============================================================================================
// Shared helpers
// =============================================================================================

/// Hashable, totally ordered cell key: missing numerics sort after every finite value (`.` <
/// `.a` < ... < `.z`), strings compare bytewise.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum CellKey {
    Num(OrdF64),
    Missing(u8),
    Str(Vec<u8>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct OrdF64(f64);

impl Eq for OrdF64 {}

impl std::hash::Hash for OrdF64 {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let v = if self.0 == 0.0 { 0.0 } else { self.0 };
        v.to_bits().hash(state);
    }
}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

fn missing_ordinal(tag: StataMissing) -> u8 {
    let text = tag.as_str();
    if text == "." {
        0
    } else {
        text.as_bytes().get(1).map_or(0, |b| b - b'a' + 1)
    }
}

fn cell_key(value: Option<StataValue>) -> CellKey {
    match value {
        Some(StataValue::Numeric(StataNum::Finite(v))) => {
            CellKey::Num(OrdF64(if v == 0.0 { 0.0 } else { v }))
        }
        Some(StataValue::Numeric(StataNum::Missing(tag))) => CellKey::Missing(missing_ordinal(tag)),
        Some(other) => CellKey::Str(other.as_bytes_if_string().unwrap_or_default().to_vec()),
        None => CellKey::Missing(0),
    }
}

fn cell_is_missing(key: &CellKey) -> bool {
    match key {
        CellKey::Missing(_) => true,
        CellKey::Str(bytes) => bytes.is_empty(),
        CellKey::Num(_) => false,
    }
}

fn column_keys(ds: &StataDataset, name: &str) -> Result<Vec<CellKey>, SessionError> {
    let var = ds
        .variable(name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
    Ok((0..ds.n_obs())
        .map(|row| cell_key(var.data().get(row)))
        .collect())
}

/// Numeric cells of `name` (`None` for missing).
fn numeric_values(ds: &StataDataset, name: &str) -> Result<Vec<Option<f64>>, SessionError> {
    let var = ds
        .variable(name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))?;
    if var.storage_type().is_string() {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    Ok((0..ds.n_obs())
        .map(|row| match var.data().get_num(row) {
            Some(StataNum::Finite(v)) => Some(v),
            _ => None,
        })
        .collect())
}

/// A numeric column of `storage` from `values`, coercing as Stata stores into that type
/// (integer types truncate toward zero, `float` rounds to single precision).
fn numeric_column(storage: StataStorageType, values: &[Option<f64>]) -> ColumnData {
    let num = |v: &Option<f64>| match v {
        Some(x) => StataNum::from_f64(*x),
        None => StataNum::Missing(StataMissing::Dot),
    };
    match storage {
        StataStorageType::Byte => {
            ColumnData::Byte(values.iter().map(|v| num(v).to_packed_byte()).collect())
        }
        StataStorageType::Int => {
            ColumnData::Int(values.iter().map(|v| num(v).to_packed_int()).collect())
        }
        StataStorageType::Long => {
            ColumnData::Long(values.iter().map(|v| num(v).to_packed_long()).collect())
        }
        StataStorageType::Float => {
            ColumnData::Float(values.iter().map(|v| num(v).to_packed_float()).collect())
        }
        _ => ColumnData::Double(values.iter().map(|v| num(v).to_packed_double()).collect()),
    }
}

/// `value` as stored in `storage` and read back as a double.
fn stored_as(storage: StataStorageType, value: f64) -> Option<f64> {
    use crate::dataset::TypedNum;
    let num = StataNum::from_f64(value);
    match storage {
        StataStorageType::Byte => match num.to_byte() {
            TypedNum::Finite(v) => Some(f64::from(v)),
            TypedNum::Missing(_) => None,
        },
        StataStorageType::Int => match num.to_int() {
            TypedNum::Finite(v) => Some(f64::from(v)),
            TypedNum::Missing(_) => None,
        },
        StataStorageType::Long => match num.to_long() {
            TypedNum::Finite(v) => Some(f64::from(v)),
            TypedNum::Missing(_) => None,
        },
        StataStorageType::Float => match num.to_float() {
            TypedNum::Finite(v) => Some(f64::from(v)),
            TypedNum::Missing(_) => None,
        },
        _ => Some(value),
    }
}

/// Stata's compact rendering of a number inside labels and messages (`.1`, `2.5`, `-3`).
fn stata_number_text(v: f64) -> String {
    crate::session::format_macro_number(v)
}

fn opt_matches(name: &str, full: &str, min_len: usize) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.len() >= min_len && full.starts_with(lower.as_str())
}

fn option_text(opt: &ParsedOption) -> String {
    let raw = opt.arg.as_deref().unwrap_or("").trim();
    if raw.starts_with('"') || raw.starts_with("`\"") {
        unquote_stata_string(raw).unwrap_or_else(|_| raw.to_string())
    } else {
        raw.to_string()
    }
}

fn reject_option(opt: &ParsedOption) -> SessionError {
    SessionError::option_not_allowed(&opt.name)
}

// =============================================================================================
// unique
// =============================================================================================

fn exec_unique(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_raw: Option<String> = None;
    let mut gen_name: Option<String> = None;
    let mut detail = false;
    for opt in parse_options(opts_raw)? {
        if opt_matches(&opt.name, "by", 2) && opt.arg.is_some() {
            by_raw = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "generate", 3) && opt.arg.is_some() {
            gen_name = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "detail", 1) && opt.arg.is_none() {
            detail = true;
        } else {
            return Err(reject_option(&opt));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    if varlist_raw.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let vars = resolve_varlist(session.dataset(), &varlist_raw, false)?;
    let by_vars = match &by_raw {
        Some(raw) => resolve_varlist(session.dataset(), raw, false)?,
        None => Vec::new(),
    };
    let target = if by_vars.is_empty() {
        None
    } else {
        let name = gen_name.clone().unwrap_or_else(|| "_Unique".to_string());
        if !is_valid_stata_varname(&name) {
            return Err(SessionError::runtime(198, format!("{name} invalid name")));
        }
        Some(name)
    };
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let groups = key_groups(session, &[], &vars, &mask, true)?;
    let n_sample = groups.total_rows();
    let n_unique = groups.len();

    let label = vars.join(" ");
    session.write_output_line(&format!(
        "Number of unique values of {label} is  {n_unique}"
    ));
    session.write_output_line(&format!("Number of records is  {n_sample}"));
    if detail {
        let mut per: Vec<f64> = groups.iter().map(|rows| rows.len() as f64).collect();
        per.sort_by(f64::total_cmp);
        if let (Some(min), Some(max)) = (per.first(), per.last()) {
            let mean = per.iter().sum::<f64>() / per.len() as f64;
            session.write_output_line(&format!(
                "Records per unique value: min {} mean {} max {}",
                stata_number_text(*min),
                stata_number_text(mean),
                stata_number_text(*max)
            ));
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(n_sample as f64));
    r.set_scalar("sum", StataScalar::from_f64(n_unique as f64));
    r.set_scalar("unique", StataScalar::from_f64(n_unique as f64));

    let Some(target) = target else {
        return Ok(());
    };
    if session.dataset().variable_index(&target).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("{target} already defined"),
        ));
    }
    // One observation per by-group receives the group's count: the first observation of the
    // group in `(by-vars, varlist)` order (ties in original order), also outside the sample.
    let n_obs = session.dataset().n_obs();
    let (by_group, n_by_groups) = group_index(session.dataset(), &by_vars, session.processors())?;
    let mut counts = vec![0usize; n_by_groups];
    for rows in &key_groups(session, &by_vars, &vars, &mask, true)? {
        counts[by_group[rows[0]]] += 1;
    }
    let mut values: Vec<Option<f64>> = vec![None; n_obs];
    for rows in &key_groups(session, &by_vars, &vars, &vec![true; n_obs], true)? {
        let count = std::mem::take(&mut counts[by_group[rows[0]]]);
        if count > 0 {
            values[rows[0]] = Some(count as f64);
        }
    }
    let column = numeric_column(StataStorageType::Float, &values);
    session
        .dataset_mut()
        .add_variable(StataVariable::new(target, column))
}

// =============================================================================================
// distinct
// =============================================================================================

fn exec_distinct(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut missing = false;
    let mut joint = false;
    let mut abbrev: usize = 16;
    let mut minimum: Option<f64> = None;
    let mut maximum: Option<f64> = None;
    for opt in parse_options(opts_raw)? {
        let num = |opt: &ParsedOption| -> Result<f64, SessionError> {
            option_text(opt)
                .parse::<f64>()
                .map_err(|_| SessionError::syntax(format!("option {}() invalid", opt.name)))
        };
        if opt_matches(&opt.name, "missing", 1) && opt.arg.is_none() {
            missing = true;
        } else if opt_matches(&opt.name, "joint", 1) && opt.arg.is_none() {
            joint = true;
        } else if opt_matches(&opt.name, "abbrev", 1) && opt.arg.is_some() {
            abbrev = num(&opt)?.max(5.0) as usize;
        } else if opt_matches(&opt.name, "minimum", 3) && opt.arg.is_some() {
            minimum = Some(num(&opt)?);
        } else if opt_matches(&opt.name, "maximum", 3) && opt.arg.is_some() {
            maximum = Some(num(&opt)?);
        } else {
            return Err(reject_option(&opt));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), &varlist_raw, true)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let shown =
        |n: usize| minimum.is_none_or(|m| n as f64 >= m) && maximum.is_none_or(|m| n as f64 <= m);
    let mut lines = vec![
        String::new(),
        format!("{:>width$} |        Observations", "", width = abbrev),
        format!("{:>width$} |      total   distinct", "", width = abbrev),
        format!("{}-+----------------------", "-".repeat(abbrev)),
    ];
    let abbreviate = |name: &str| -> String {
        if name.chars().count() <= abbrev {
            name.to_string()
        } else {
            let head: String = name.chars().take(abbrev.saturating_sub(1)).collect();
            format!("{head}~")
        }
    };
    let (n_last, d_last) = if joint {
        let groups = key_groups(session, &[], &vars, &mask, missing)?;
        let (n, d) = (groups.total_rows(), groups.len());
        if shown(d) {
            lines.push(format!(
                "{:>width$} | {n:>10} {d:>10}",
                "(jointly)",
                width = abbrev
            ));
        }
        (n, d)
    } else {
        let mut last = (0usize, 0usize);
        for name in &vars {
            let groups = key_groups(session, &[], std::slice::from_ref(name), &mask, missing)?;
            last = (groups.total_rows(), groups.len());
            if shown(last.1) {
                lines.push(format!(
                    "{:>width$} | {:>10} {:>10}",
                    abbreviate(name),
                    last.0,
                    last.1,
                    width = abbrev
                ));
            }
        }
        last
    };
    for line in lines {
        session.write_output_line(&line);
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(n_last as f64));
    r.set_scalar("ndistinct", StataScalar::from_f64(d_last as f64));
    Ok(())
}

// =============================================================================================
// ereplace
// =============================================================================================

fn exec_ereplace(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let Some(eq) = main.find('=') else {
        return Err(SessionError::syntax("ereplace requires `varname = fcn()`"));
    };
    let lhs: Vec<&str> = main[..eq].split_whitespace().collect();
    let (type_token, target) = match lhs.as_slice() {
        [name] => (None, *name),
        [ty, name] => {
            if StataStorageType::parse(ty).is_none() {
                return Err(SessionError::syntax(format!("invalid storage type {ty:?}")));
            }
            (Some(*ty), *name)
        }
        _ => return Err(SessionError::syntax("expected `[type] varname`")),
    };
    let target = resolve_varlist(session.dataset(), target, false)?
        .into_iter()
        .next()
        .ok_or_else(|| SessionError::syntax("varname required"))?;
    let rhs = &main[eq + 1..];
    let (_, if_expr, in_range) = extract_if_in(rhs)?;
    let temp = session.allocate_tempvar();
    let mut egen_cmd = String::new();
    if let Some(ty) = type_token {
        egen_cmd.push_str(ty);
        egen_cmd.push(' ');
    }
    egen_cmd.push_str(&temp);
    egen_cmd.push_str(" = ");
    egen_cmd.push_str(rhs.trim());
    if !opts_raw.trim().is_empty() {
        egen_cmd.push_str(", ");
        egen_cmd.push_str(opts_raw.trim());
    }
    let was_enabled = session.output_enabled();
    session.set_output_enabled(false);
    let egen_result = crate::commands::vars_egen::exec_vars_command(session, "egen", &egen_cmd);
    session.set_output_enabled(was_enabled);
    egen_result?;

    let mut replace_cmd = format!("{target} = {temp}");
    if let Some(cond) = &if_expr {
        replace_cmd.push_str(" if ");
        replace_cmd.push_str(cond);
    }
    if let Some(range) = &in_range {
        replace_cmd.push_str(&format!(" in {}", render_in_range(range)));
    }
    let missing_generated = session.dataset().variable(&temp).map_or(0, |var| {
        (0..var.data().len())
            .filter(|&row| var.data().get_num(row).is_none_or(StataNum::is_missing))
            .count()
    });
    let replaced = crate::commands::data::exec_replace(session, &replace_cmd);
    session.dataset_mut().remove_variable(&temp)?;
    replaced?;
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(missing_generated as f64));
    Ok(())
}

fn render_in_range(range: &crate::commands::InRange) -> String {
    use crate::commands::InBound;
    let bound = |b: InBound| match b {
        InBound::First => "f".to_string(),
        InBound::Last => "l".to_string(),
        InBound::Index(i) => i.to_string(),
    };
    format!("{}/{}", bound(range.start), bound(range.end))
}

// =============================================================================================
// winsor (Cox)
// =============================================================================================

fn exec_winsor(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut gen_name: Option<String> = None;
    let mut p: Option<f64> = None;
    let mut h: Option<f64> = None;
    let mut highonly = false;
    let mut lowonly = false;
    for opt in parse_options(opts_raw)? {
        if opt_matches(&opt.name, "generate", 3) && opt.arg.is_some() {
            gen_name = Some(option_text(&opt));
        } else if opt.name.eq_ignore_ascii_case("p") && opt.arg.is_some() {
            p = Some(parse_number_option(&opt)?);
        } else if opt.name.eq_ignore_ascii_case("h") && opt.arg.is_some() {
            h = Some(parse_number_option(&opt)?);
        } else if opt_matches(&opt.name, "highonly", 4) && opt.arg.is_none() {
            highonly = true;
        } else if opt_matches(&opt.name, "lowonly", 3) && opt.arg.is_none() {
            lowonly = true;
        } else {
            return Err(reject_option(&opt));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), &varlist_raw, false)?;
    if vars.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let source = vars[0].clone();
    let Some(gen_name) = gen_name else {
        return Err(SessionError::syntax("option generate() required"));
    };
    if !is_valid_stata_varname(&gen_name) {
        return Err(SessionError::runtime(
            198,
            format!("{gen_name} invalid name"),
        ));
    }
    if session.dataset().variable_index(&gen_name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("{gen_name} already defined"),
        ));
    }
    if p.is_some() == h.is_some() {
        return Err(SessionError::syntax("specify one of p() or h()"));
    }
    if let Some(p) = p
        && !(p > 0.0 && p < 0.5)
    {
        return Err(SessionError::syntax("p() should be between 0 and 0.5"));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let var = ds.variable(&source).expect("resolved variable");
    let storage = var.storage_type();
    let format = var.display_format.clone();
    let keys = column_keys(ds, &source)?;
    let mut sample: Vec<(CellKey, usize)> = keys
        .iter()
        .enumerate()
        .filter(|(row, key)| mask[*row] && !cell_is_missing(key))
        .map(|(row, key)| (key.clone(), row))
        .collect();
    let n = sample.len();
    let tail = match (p, h) {
        (Some(p), _) => (p * n as f64).floor(),
        (_, Some(h)) => h,
        _ => unreachable!("validated above"),
    };
    if tail < 1.0 || tail.fract() != 0.0 || 2.0 * tail >= n as f64 {
        return Err(SessionError::syntax(format!(
            "cannot winsorize {} value(s) in each tail of {n} observations",
            stata_number_text(tail)
        )));
    }
    let tail = tail as usize;
    sample.sort();
    let lo = sample[tail].0.clone();
    let hi = sample[n - 1 - tail].0.clone();
    // `highonly` leaves the low tail alone and `lowonly` the high tail.
    let clamp_low = !highonly;
    let clamp_high = !lowonly;
    let clamp = |key: &CellKey| -> CellKey {
        if clamp_low && *key < lo {
            lo.clone()
        } else if clamp_high && *key > hi {
            hi.clone()
        } else {
            key.clone()
        }
    };
    let new_keys: Vec<Option<CellKey>> = keys
        .iter()
        .enumerate()
        .map(|(row, key)| (mask[row] && !cell_is_missing(key)).then(|| clamp(key)))
        .collect();
    let column = match storage {
        StataStorageType::Str(_) | StataStorageType::StrL => {
            let raw_cells: Vec<&[u8]> = new_keys
                .iter()
                .map(|k| match k {
                    Some(CellKey::Str(bytes)) => bytes.as_slice(),
                    _ => &[],
                })
                .collect();
            let max_len = raw_cells.iter().map(|b| b.len()).max().unwrap_or(0);
            if matches!(storage, StataStorageType::StrL)
                || max_len > usize::from(crate::dataset::MAX_FIXED_STR_WIDTH)
            {
                ColumnData::StrL(
                    raw_cells
                        .into_iter()
                        .map(|b| match std::str::from_utf8(b) {
                            Ok(s) => crate::dataset::StrLValue::Text(s.to_string()),
                            Err(_) => crate::dataset::StrLValue::Binary(b.to_vec()),
                        })
                        .collect(),
                )
            } else {
                let width =
                    u16::try_from(max_len.max(1)).unwrap_or(crate::dataset::MAX_FIXED_STR_WIDTH);
                let width = match storage {
                    StataStorageType::Str(w) => w.max(width),
                    _ => width,
                };
                let mut col = crate::dataset::FixedStrColumn::with_capacity(width, raw_cells.len());
                for b in raw_cells {
                    col.push_clipped_bytes(b);
                }
                ColumnData::Str(col)
            }
        }
        _ => {
            let values: Vec<Option<f64>> = new_keys
                .iter()
                .map(|k| match k {
                    Some(CellKey::Num(v)) => Some(v.0),
                    _ => None,
                })
                .collect();
            numeric_column(storage, &values)
        }
    };
    let mut label = match (p, h) {
        (Some(p), _) => format!("{source}, Winsorized fraction {}", stata_number_text(p)),
        (_, Some(h)) => format!("{source}, Winsorized extreme {}", stata_number_text(h)),
        _ => unreachable!("validated above"),
    };
    if lowonly {
        label.push_str(", low only");
    } else if highonly {
        label.push_str(", high only");
    }
    let variable = StataVariable::with_metadata(gen_name, Some(label), format, None, column);
    session.dataset_mut().add_variable(variable)?;
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(n as f64));
    Ok(())
}

fn parse_number_option(opt: &ParsedOption) -> Result<f64, SessionError> {
    option_text(opt)
        .parse::<f64>()
        .map_err(|_| SessionError::syntax(format!("option {}() invalid", opt.name)))
}

// =============================================================================================
// winsor2 (Lian)
// =============================================================================================

struct Winsor2Spec {
    suffix: Option<String>,
    replace: bool,
    trim: bool,
    cuts: (f64, f64),
    by_vars: Vec<String>,
    label: bool,
}

fn exec_winsor2(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut spec = Winsor2Spec {
        suffix: None,
        replace: false,
        trim: false,
        cuts: (1.0, 99.0),
        by_vars: Vec::new(),
        label: false,
    };
    let mut by_raw: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        if opt_matches(&opt.name, "suffix", 1) && opt.arg.is_some() {
            spec.suffix = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "replace", 7) && opt.arg.is_none() {
            spec.replace = true;
        } else if opt_matches(&opt.name, "trim", 4) && opt.arg.is_none() {
            spec.trim = true;
        } else if opt_matches(&opt.name, "cuts", 1) && opt.arg.is_some() {
            let numbers: Vec<String> = option_text(&opt)
                .split_whitespace()
                .map(str::to_string)
                .collect();
            if numbers.len() < 2 {
                return Err(SessionError::runtime(
                    122,
                    "invalid numlist has too few elements",
                ));
            }
            if numbers.len() > 2 {
                return Err(SessionError::runtime(
                    123,
                    "invalid numlist has too many elements",
                ));
            }
            let parse = |s: &str| {
                s.parse::<f64>()
                    .map_err(|_| SessionError::runtime(121, format!("invalid numlist {s}")))
            };
            let (lo, hi) = (parse(&numbers[0])?, parse(&numbers[1])?);
            for v in [lo, hi] {
                if !(0.0..=100.0).contains(&v) {
                    return Err(SessionError::runtime(
                        125,
                        "invalid numlist has elements outside of allowed range",
                    ));
                }
            }
            spec.cuts = (lo, hi);
        } else if opt_matches(&opt.name, "by", 2) && opt.arg.is_some() {
            by_raw = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "label", 3) && opt.arg.is_none() {
            spec.label = true;
        } else {
            return Err(reject_option(&opt));
        }
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), &varlist_raw, false)?;
    if let Some(raw) = &by_raw {
        spec.by_vars = resolve_varlist(session.dataset(), raw, false)?;
    }
    if spec.replace && spec.suffix.is_some() {
        return Err(SessionError::syntax(
            "suffix() and replace may not be combined",
        ));
    }
    for name in &vars {
        if session
            .dataset()
            .variable(name)
            .is_some_and(|v| v.storage_type().is_string())
        {
            return Err(SessionError::type_mismatch(format!(
                "{name} is a string variable"
            )));
        }
    }
    let (low, high) = spec.cuts;
    if low > high {
        // Black-box winsor2: reversed cuts fail with r(111).
        return Err(SessionError::runtime(111, "cuts() must be ascending"));
    }
    if low == 0.0 && high == 100.0 {
        session.write_output_line("cuts(0 100) leaves the variables unchanged");
        return Ok(());
    }
    let suffix = spec
        .suffix
        .clone()
        .unwrap_or_else(|| if spec.trim { "_tr" } else { "_w" }.to_string());
    if !spec.replace {
        for name in &vars {
            let target = format!("{name}{suffix}");
            if !is_valid_stata_varname(&target) {
                return Err(SessionError::runtime(198, format!("{target} invalid name")));
            }
            if session.dataset().variable_index(&target).is_some() {
                // Black-box winsor2: an existing target variable fails with r(111).
                return Err(SessionError::runtime(
                    111,
                    format!("{target} already exists"),
                ));
            }
        }
    }
    let sample = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    if spec.by_vars.is_empty() {
        for name in &vars {
            winsor2_plain(session, name, &suffix, &spec, &sample)?;
        }
    } else {
        let mask = sample.into_mask(session.dataset().n_obs());
        for name in &vars {
            winsor2_by(session, name, &suffix, &spec, &mask)?;
        }
    }
    Ok(())
}

fn winsor2_label(session: &StataSession, name: &str, spec: &Winsor2Spec) -> String {
    let base = session
        .dataset()
        .variable(name)
        .and_then(|v| v.label.clone())
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| name.to_string());
    if spec.label {
        let kind = if spec.trim { "Trim" } else { "Winsor" };
        format!(
            "{base}-{kind}(p{},p{})",
            stata_number_text(spec.cuts.0),
            stata_number_text(spec.cuts.1)
        )
    } else {
        base
    }
}

/// Write `column` either into a new variable `name + suffix` (default format) or back into `name`
/// (`replace`), with `label`.
fn winsor2_store(
    session: &mut StataSession,
    name: &str,
    suffix: &str,
    spec: &Winsor2Spec,
    column: ColumnData,
    label: String,
) -> Result<(), SessionError> {
    if spec.replace {
        let ds = session.dataset_mut();
        ds.replace_variable_data(name, column)?;
        ds.set_variable_label(name, Some(label))?;
        return Ok(());
    }
    let mut variable = StataVariable::new(format!("{name}{suffix}"), column);
    variable.label = Some(label);
    session.dataset_mut().add_variable_unchecked_valid(variable)
}

fn winsor2_plain(
    session: &mut StataSession,
    name: &str,
    suffix: &str,
    spec: &Winsor2Spec,
    sample: &RowSelection,
) -> Result<(), SessionError> {
    let cells = session
        .dataset()
        .variable(name)
        .expect("resolved variable")
        .data();
    let storage = cells.storage_type();
    let n_obs = session.dataset().n_obs();
    // Of one group of many the numbers are read by themselves.
    let count = sample.count();
    let is_small = !spec.replace && count < n_obs / 4;
    let original = match is_small {
        true => Vec::new(),
        false => numeric_values(session.dataset(), name)?,
    };
    let number = |row: usize| match is_small {
        true => cells.get_num(row).and_then(StataNum::finite),
        false => original[row],
    };
    let mut sorted: Vec<f64> = Vec::with_capacity(count);
    sample.for_each_row(|row| sorted.extend(number(row)));
    sorted.sort_by(f64::total_cmp);
    let (low, high) = spec.cuts;
    let label = winsor2_label(session, name, spec);
    // What the variable gets outside of the sample.
    let others = || match spec.replace {
        true => original.clone(),
        false => vec![None; n_obs],
    };
    if sorted.is_empty() {
        let column = numeric_column(storage, &others());
        session.r_returns_mut().clear();
        return winsor2_store(session, name, suffix, spec, column, label);
    }
    let lo = (low > 0.0).then(|| detail_percentile(&sorted, low));
    let hi = (high < 100.0).then(|| detail_percentile(&sorted, high));
    let cut = |x: f64| match (lo, hi) {
        (Some(l), _) if x < l => (!spec.trim).then_some(l),
        (_, Some(h)) if x > h => (!spec.trim).then_some(h),
        _ => Some(x),
    };
    let column = if is_small {
        // The other rows are missing in one go.
        let mut column = ColumnData::empty_of_type(storage, n_obs);
        for row in sample.rows() {
            if let Some(value) = number(row).and_then(cut) {
                column.set_value(row, StataValue::Numeric(StataNum::from_f64(value)))?;
            }
        }
        column
    } else {
        let mut values = others();
        sample.for_each_row(|row| values[row] = number(row).and_then(cut));
        numeric_column(storage, &values)
    };
    winsor2_store(session, name, suffix, spec, column, label)?;
    let r = session.r_returns_mut();
    r.clear();
    if low > 0.0 && high < 100.0 {
        r.set_scalar("r1", StataScalar::from_f64(lo.expect("nonempty sample")));
        r.set_scalar("r2", StataScalar::from_f64(hi.expect("nonempty sample")));
    } else {
        // One open end: Stata's `summarize` of the sample is the last `r()` left behind.
        let n = sorted.len() as f64;
        let sum: f64 = sorted.iter().sum();
        let mean = sum / n;
        let var = if sorted.len() > 1 {
            sorted.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
        } else {
            f64::NAN
        };
        let num = |x: f64| {
            if x.is_finite() {
                StataScalar::from_f64(x)
            } else {
                StataScalar::Missing(StataMissing::Dot)
            }
        };
        r.set_scalar("N", StataScalar::from_f64(n));
        r.set_scalar("sum_w", StataScalar::from_f64(n));
        r.set_scalar("mean", num(mean));
        r.set_scalar("Var", num(var));
        r.set_scalar("sd", num(var.sqrt()));
        r.set_scalar("min", num(sorted[0]));
        r.set_scalar("max", num(sorted[sorted.len() - 1]));
        r.set_scalar("sum", num(sum));
    }
    Ok(())
}

fn winsor2_by(
    session: &mut StataSession,
    name: &str,
    suffix: &str,
    spec: &Winsor2Spec,
    mask: &[bool],
) -> Result<(), SessionError> {
    let storage = session
        .dataset()
        .variable(name)
        .expect("resolved variable")
        .storage_type();
    let original = numeric_values(session.dataset(), name)?;
    let touse: Vec<bool> = original
        .iter()
        .zip(mask)
        .map(|(v, &m)| m && v.is_some())
        .collect();
    let groups = key_groups(session, &[], &spec.by_vars, &touse, true)?;
    // The working copy is a `float` (`replace` keeps the source type).
    let work_storage = if spec.replace {
        storage
    } else {
        StataStorageType::Float
    };
    let mut values: Vec<Option<f64>> = if spec.replace {
        original.clone()
    } else {
        vec![None; original.len()]
    };
    let (low, high) = spec.cuts;
    let mut sorted: Vec<f64> = Vec::new();
    for rows in &groups {
        sorted.clear();
        sorted.extend(rows.iter().filter_map(|&row| original[row]));
        sorted.sort_by(f64::total_cmp);
        // Thresholds are held in the source storage type (an integer source truncates).
        let lo = (low > 0.0)
            .then(|| detail_percentile(&sorted, low))
            .and_then(|v| stored_as(storage, v));
        let hi = (high < 100.0)
            .then(|| detail_percentile(&sorted, high))
            .and_then(|v| stored_as(storage, v));
        for &row in rows {
            let x = original[row].and_then(|v| stored_as(work_storage, v));
            values[row] = x.and_then(|x| match (lo, hi) {
                (Some(l), _) if x < l => (!spec.trim).then_some(l),
                (_, Some(h)) if x > h => (!spec.trim).then_some(h),
                _ => Some(x),
            });
        }
    }
    let label = winsor2_label(session, name, spec);
    let column = numeric_column(work_storage, &values);
    winsor2_store(session, name, suffix, spec, column, label)?;
    let excluded = touse.iter().filter(|t| !**t).count();
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(excluded as f64));
    Ok(())
}

// =============================================================================================
// renvars
// =============================================================================================

#[derive(Debug, Clone)]
enum RenameTransform {
    List(Vec<String>),
    Upper,
    Lower,
    Prefix(String),
    Postfix(String),
    Subst(String, String),
    PreSub(String, String),
    PostSub(String, String),
    PreDrop(usize),
    PostDrop(usize),
    Trim(usize),
    Map(String),
}

fn exec_renvars(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut transforms: Vec<RenameTransform> = Vec::new();
    let mut display = false;
    let mut test = false;
    let mut symbol = "@".to_string();
    let pair = |opt: &ParsedOption| -> Result<(String, String), SessionError> {
        let text = option_text(opt);
        let tokens = crate::commands::split_quoted_tokens(&text)?;
        let unq = |s: &str| unquote_stata_string(s).unwrap_or_else(|_| s.to_string());
        match tokens.as_slice() {
            [a] => Ok((unq(a), String::new())),
            [a, b] => Ok((unq(a), unq(b))),
            _ => Err(SessionError::syntax(format!(
                "option {}() requires one or two strings",
                opt.name
            ))),
        }
    };
    let count = |opt: &ParsedOption| -> Result<usize, SessionError> {
        let v = parse_number_option(opt)?;
        if v < 1.0 || v.fract() != 0.0 {
            return Err(SessionError::syntax(format!(
                "option {}() invalid",
                opt.name
            )));
        }
        Ok(v as usize)
    };
    for opt in parse_options(opts_raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let has_arg = opt.arg.is_some();
        let transform = match lower.as_str() {
            "upper" if !has_arg => RenameTransform::Upper,
            "lower" if !has_arg => RenameTransform::Lower,
            "prefix" if has_arg => RenameTransform::Prefix(option_text(&opt)),
            "postfix" | "suffix" if has_arg => RenameTransform::Postfix(option_text(&opt)),
            "subst" if has_arg => {
                let (a, b) = pair(&opt)?;
                RenameTransform::Subst(a, b)
            }
            "presub" if has_arg => {
                let (a, b) = pair(&opt)?;
                RenameTransform::PreSub(a, b)
            }
            "postsub" if has_arg => {
                let (a, b) = pair(&opt)?;
                RenameTransform::PostSub(a, b)
            }
            name if has_arg && opt_matches(name, "predrop", 4) => {
                RenameTransform::PreDrop(count(&opt)?)
            }
            name if has_arg && opt_matches(name, "postdrop", 5) => {
                RenameTransform::PostDrop(count(&opt)?)
            }
            "trim" if has_arg => RenameTransform::Trim(count(&opt)?),
            // The reference `renvars` rejects `trimend()` (rc 198) although its help lists it.
            "map" if has_arg => RenameTransform::Map(opt.arg.clone().unwrap_or_default()),
            "symbol" if has_arg => {
                symbol = option_text(&opt);
                continue;
            }
            name if !has_arg && opt_matches(name, "display", 1) => {
                display = true;
                continue;
            }
            "test" if !has_arg => {
                test = true;
                continue;
            }
            _ => return Err(reject_option(&opt)),
        };
        transforms.push(transform);
    }
    let (old_raw, new_raw) = match main.split_once('\\') {
        Some((old, new)) => (old, Some(new)),
        None => (main, None),
    };
    if let Some(new_raw) = new_raw {
        if !transforms.is_empty() {
            return Err(SessionError::syntax(
                "a transformation option may not be combined with a new varlist",
            ));
        }
        transforms.push(RenameTransform::List(
            new_raw.split_whitespace().map(str::to_string).collect(),
        ));
    }
    if transforms.len() != 1 {
        return Err(SessionError::syntax(
            "specify exactly one transformation (a \\ new varlist or one option)",
        ));
    }
    let old = resolve_varlist(session.dataset(), old_raw, true)?;
    let transform = transforms.pop().expect("exactly one transform");
    let new: Vec<String> = match &transform {
        RenameTransform::List(names) => {
            if names.len() != old.len() {
                return Err(SessionError::syntax(format!(
                    "{} old name(s) but {} new name(s)",
                    old.len(),
                    names.len()
                )));
            }
            names.clone()
        }
        other => old
            .iter()
            .map(|name| apply_rename(session, other, name, &symbol))
            .collect::<Result<_, _>>()?,
    };
    // Validate everything before renaming anything (atomic).
    for name in &new {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::runtime(198, format!("{name} invalid name")));
        }
    }
    let changes: Vec<(String, String)> = old
        .iter()
        .zip(&new)
        .filter(|(o, n)| o != n)
        .map(|(o, n)| (o.clone(), n.clone()))
        .collect();
    let mut seen = std::collections::HashSet::new();
    for (_, n) in &changes {
        if session.dataset().variable_index(n).is_some() || !seen.insert(n.clone()) {
            return Err(SessionError::runtime(110, format!("{n} already defined")));
        }
    }
    if display || test {
        for (o, n) in &changes {
            session.write_output_line(&format!("{o:>32} -> {n}"));
        }
    }
    if test {
        session.write_output_line("(test mode: no variables renamed)");
        return Ok(());
    }
    for (o, n) in &changes {
        session.dataset_mut().rename_variable(o, n)?;
    }
    Ok(())
}

fn apply_rename(
    session: &StataSession,
    transform: &RenameTransform,
    name: &str,
    symbol: &str,
) -> Result<String, SessionError> {
    let chars: Vec<char> = name.chars().collect();
    Ok(match transform {
        RenameTransform::List(_) => unreachable!("handled by the caller"),
        RenameTransform::Upper => name.to_uppercase(),
        RenameTransform::Lower => name.to_lowercase(),
        RenameTransform::Prefix(p) => format!("{p}{name}"),
        RenameTransform::Postfix(p) => format!("{name}{p}"),
        RenameTransform::Subst(a, b) => {
            if a.is_empty() {
                name.to_string()
            } else {
                name.replace(a.as_str(), b)
            }
        }
        RenameTransform::PreSub(a, b) => match name.strip_prefix(a.as_str()) {
            Some(rest) if !a.is_empty() => format!("{b}{rest}"),
            _ => name.to_string(),
        },
        RenameTransform::PostSub(a, b) => match name.strip_suffix(a.as_str()) {
            Some(rest) if !a.is_empty() => format!("{rest}{b}"),
            _ => name.to_string(),
        },
        RenameTransform::PreDrop(k) => chars.iter().skip(*k).collect(),
        RenameTransform::PostDrop(k) => chars.iter().take(chars.len().saturating_sub(*k)).collect(),
        RenameTransform::Trim(k) => chars.iter().take(*k).collect(),
        RenameTransform::Map(expr) => {
            let source = expr.replace(symbol, name);
            let ast = parse_expr(&source)?;
            match eval_expr(&ast, session, None)? {
                value @ (StataValue::Str(_) | StataValue::StrBytes(_) | StataValue::StrL(_)) => {
                    crate::byte_text::bytes_to_text(value.as_bytes_if_string().unwrap_or_default())
                        .into_owned()
                }
                StataValue::Numeric(_) => {
                    return Err(SessionError::type_mismatch(
                        "map() must evaluate to a string",
                    ));
                }
            }
        }
    })
}

// =============================================================================================
// mat2txt
// =============================================================================================

fn exec_mat2txt(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !main.trim().is_empty() {
        return Err(SessionError::syntax("mat2txt takes options only"));
    }
    let mut matrix_name: Option<String> = None;
    let mut saving: Option<String> = None;
    let mut replace = false;
    let mut append = false;
    let mut title: Option<String> = None;
    let mut note: Option<String> = None;
    let mut formats: Vec<String> = Vec::new();
    for opt in parse_options(opts_raw)? {
        if opt_matches(&opt.name, "matrix", 3) && opt.arg.is_some() {
            matrix_name = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "saving", 3) && opt.arg.is_some() {
            saving = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "replace", 7) && opt.arg.is_none() {
            replace = true;
        } else if opt_matches(&opt.name, "append", 6) && opt.arg.is_none() {
            append = true;
        } else if opt_matches(&opt.name, "title", 5) && opt.arg.is_some() {
            title = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "note", 4) && opt.arg.is_some() {
            note = Some(option_text(&opt));
        } else if opt_matches(&opt.name, "format", 3) && opt.arg.is_some() {
            formats = option_text(&opt)
                .split_whitespace()
                .map(str::to_string)
                .collect();
        } else {
            return Err(reject_option(&opt));
        }
    }
    let Some(matrix_name) = matrix_name else {
        return Err(SessionError::syntax("option matrix() required"));
    };
    let Some(saving) = saving else {
        return Err(SessionError::syntax("option saving() required"));
    };
    let matrix = lookup_matrix(session, &matrix_name)?;
    if formats.is_empty() {
        formats.push("%10.0g".to_string());
    }
    for fmt in &formats {
        if crate::runtime::expr_ext::format_display(StataNum::Finite(0.0), fmt).is_none() {
            return Err(SessionError::runtime(120, format!("invalid %format {fmt}")));
        }
    }
    let stripe = |(eq, name): &(String, String)| {
        if eq.is_empty() {
            name.clone()
        } else {
            format!("{eq}:{name}")
        }
    };
    let mut text = String::new();
    if let Some(title) = &title {
        text.push_str(title);
        text.push('\n');
    }
    text.push('\t');
    for col in &matrix.col_stripes {
        text.push_str(&stripe(col));
        text.push('\t');
    }
    text.push('\n');
    for (i, row_stripe) in matrix.row_stripes.iter().enumerate() {
        text.push_str(&stripe(row_stripe));
        text.push('\t');
        for j in 0..matrix.cols {
            let fmt = formats
                .get(j)
                .unwrap_or_else(|| formats.last().expect("nonempty"));
            let value = match matrix.values[i * matrix.cols + j] {
                MatrixCell::Finite(v) => StataNum::Finite(v),
                MatrixCell::Missing(tag) => StataNum::Missing(tag),
            };
            text.push_str(&format_cell(value, fmt));
            text.push('\t');
        }
        text.push('\n');
    }
    if let Some(note) = &note {
        text.push_str(note);
        text.push('\n');
    }
    let mode = if append {
        WriteMode::Append
    } else if replace {
        WriteMode::Truncate
    } else {
        WriteMode::CreateNew
    };
    write_confined(session, &saving, text.as_bytes(), mode)?;
    Ok(())
}

/// Format one numeric cell right-aligned in `fmt`'s width (missing values included).
pub(crate) fn format_cell(value: StataNum, fmt: &str) -> String {
    let fmt = &fit_e_format(fmt);
    let text =
        crate::runtime::expr_ext::format_display(value, fmt).unwrap_or_else(|| match value {
            StataNum::Missing(tag) => tag.as_str().to_string(),
            StataNum::Finite(v) => stata_number_text(v),
        });
    let width = fmt
        .trim_start_matches('%')
        .trim_start_matches(['-', '~', '0'])
        .split(['.', 'f', 'g', 'e', 'c'])
        .next()
        .and_then(|w| w.parse::<usize>().ok())
        .unwrap_or(0);
    if text.len() < width && !fmt.starts_with("%-") {
        format!("{text:>width$}")
    } else {
        text
    }
}

/// Stata narrows the decimals of a `%w.de` format that cannot hold them: a sign slot, one digit,
/// the point and a 4-character exponent leave `w - 7` decimals (`%8.3e` prints `-3.0e+00` and
/// ` 6.0e+10`).
fn fit_e_format(fmt: &str) -> String {
    let Some(body) = fmt.strip_prefix('%').and_then(|b| b.strip_suffix('e')) else {
        return fmt.to_string();
    };
    let (flag, body) = body
        .strip_prefix('-')
        .map_or(("", body), |rest| ("-", rest));
    let Some((w, d)) = body.split_once('.') else {
        return fmt.to_string();
    };
    match (w.parse::<usize>(), d.parse::<usize>()) {
        (Ok(w), Ok(d)) if w >= 7 && d > w - 7 => format!("%{flag}{w}.{}e", w - 7),
        _ => fmt.to_string(),
    }
}

fn lookup_matrix(session: &StataSession, name: &str) -> Result<StataMatrix, SessionError> {
    let trimmed = name.trim();
    let found = if let Some(inner) = trimmed.strip_prefix("e(").and_then(|s| s.strip_suffix(')')) {
        session.e_returns().get_matrix(inner).cloned()
    } else if let Some(inner) = trimmed.strip_prefix("r(").and_then(|s| s.strip_suffix(')')) {
        session.r_returns().get_matrix(inner).cloned()
    } else {
        session.matrix(trimmed).cloned()
    };
    found.ok_or_else(|| SessionError::runtime(111, format!("matrix {trimmed} not found")))
}

/// Write `bytes` to the user path `raw` through the workspace write policy (`CreateNew`
/// refuses an existing file with `r(602)`).
pub(crate) fn write_confined(
    session: &mut StataSession,
    raw: &str,
    bytes: &[u8],
    mode: WriteMode,
) -> Result<std::path::PathBuf, SessionError> {
    let path = session.resolve_write_path(raw)?;
    if let Some(mem_fs) = session.memory_fs() {
        let res = match mode {
            WriteMode::CreateNew => mem_fs.write_bytes(&path, bytes, false, false),
            WriteMode::Truncate => mem_fs.write_bytes(&path, bytes, true, false),
            WriteMode::Append => mem_fs.append_bytes(&path, bytes),
        };
        res.map_err(|err| match err.kind() {
            std::io::ErrorKind::AlreadyExists => {
                SessionError::runtime(602, format!("file {} already exists", path.display()))
            }
            _ => SessionError::IoError {
                message: format!("could not write {}: {err}", path.display()),
                rc: 603,
            },
        })?;
        return Ok(path);
    }
    let mut opened = session
        .open_write_confined(&path, mode)
        .map_err(|err| crate::session::confined_open_error(&err, &path))?;
    opened
        .file
        .write_all(bytes)
        .map_err(|err| SessionError::IoError {
            message: format!("could not write {}: {err}", path.display()),
            rc: 603,
        })?;
    Ok(opened.path)
}

// =============================================================================================
// cem (Iacus, King & Porro — Coarsened Exact Matching)
// =============================================================================================

#[derive(Debug, Clone)]
enum CemCutSpec {
    Auto(String),
    Exact,
    EqualBins(usize),
    Explicit(Vec<f64>),
}

type CemHeadParsed = (Vec<(String, Option<String>)>, String);

/// Split `cem` main clause into `(var_specs, if_in_tail)` while preserving parenthesized
/// cutpoints `(scott)`, `(#0)`, `(0 0.5 1)` attached to preceding variable names.
fn parse_cem_head(main: &str) -> Result<CemHeadParsed, SessionError> {
    let bytes = main.as_bytes();
    let mut i = 0usize;
    let mut items: Vec<(String, Option<String>)> = Vec::new();
    let mut tail_start = main.len();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'(' {
            let start = i + 1;
            let mut depth = 1usize;
            i += 1;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'(' {
                    depth += 1;
                } else if bytes[i] == b')' {
                    depth -= 1;
                }
                i += 1;
            }
            if depth != 0 {
                return Err(SessionError::syntax("unmatched '(' in cem"));
            }
            let inner = main[start..i - 1].trim().to_string();
            let Some(last) = items.last_mut() else {
                return Err(SessionError::syntax(
                    "cutpoint specification without variable",
                ));
            };
            last.1 = Some(inner);
            continue;
        }
        let word_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'(' {
            i += 1;
        }
        let word = &main[word_start..i];
        if matches!(word, "if" | "in") {
            tail_start = word_start;
            break;
        }
        items.push((word.to_string(), None));
    }
    Ok((items, main[tail_start..].trim().to_string()))
}

fn parse_cem_cut_spec(raw: Option<&str>, default_auto: &str) -> Result<CemCutSpec, SessionError> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(CemCutSpec::Auto(default_auto.to_ascii_lowercase()));
    };
    let lower = text.to_ascii_lowercase();
    if matches!(lower.as_str(), "scott" | "sturges" | "fd" | "ss") {
        return Ok(CemCutSpec::Auto(lower));
    }
    if let Some(num_str) = text.strip_prefix('#') {
        let k: usize = num_str
            .trim()
            .parse()
            .map_err(|_| SessionError::syntax(format!("invalid cem cutpoint spec ({text})")))?;
        if k == 0 {
            return Ok(CemCutSpec::Exact);
        }
        return Ok(CemCutSpec::EqualBins(k));
    }
    let mut vals: Vec<f64> = Vec::new();
    for tok in text.replace(',', " ").split_whitespace() {
        let v: f64 = tok
            .parse()
            .map_err(|_| SessionError::syntax(format!("invalid cem cutpoint {tok}")))?;
        vals.push(v);
    }
    if vals.is_empty() {
        return Ok(CemCutSpec::Auto(default_auto.to_ascii_lowercase()));
    }
    vals.sort_by(f64::total_cmp);
    vals.dedup();
    Ok(CemCutSpec::Explicit(vals))
}

/// Upper bound on automatic or explicit `cem` cutpoints to prevent unbounded allocation/OOM
/// on extreme outliers (`fd`/`scott`) or huge `(#k)` arguments.
const MAX_CEM_CUTPOINTS: usize = 100_000;

fn compute_auto_cutpoints(vals: &[f64], method: &str) -> Result<Vec<f64>, SessionError> {
    if vals.is_empty() {
        return Ok(Vec::new());
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let min_v = sorted[0];
    let max_v = sorted[n - 1];
    let range = max_v - min_v;
    if range <= 0.0 || !range.is_finite() || n <= 1 {
        return Ok(vec![min_v]);
    }
    let nf = n as f64;
    let bins_from_width = |h: f64| -> Result<usize, SessionError> {
        if h > 0.0 && h.is_finite() {
            let ratio = (range / h).floor();
            if !ratio.is_finite() || ratio > (MAX_CEM_CUTPOINTS as f64) {
                return Err(SessionError::runtime(
                    198,
                    format!("cem {method} cutpoint count exceeds limit ({MAX_CEM_CUTPOINTS})"),
                ));
            }
            Ok((ratio as usize).max(1))
        } else {
            Ok((nf.log2().ceil() as usize).max(1))
        }
    };
    let n_bins: usize = match method {
        "scott" => {
            let mean = sorted.iter().sum::<f64>() / nf;
            let var = sorted.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (nf - 1.0);
            let sd = var.sqrt();
            let h = 3.5 * sd * nf.powf(-1.0 / 3.0);
            bins_from_width(h)?
        }
        "fd" => {
            let q25 = detail_percentile(&sorted, 25.0);
            let q75 = detail_percentile(&sorted, 75.0);
            let iqr = q75 - q25;
            let h = 2.0 * iqr * nf.powf(-1.0 / 3.0);
            bins_from_width(h)?
        }
        "ss" => {
            let max_k = n.clamp(2, 30);
            let mut best_k = 2usize;
            let mut best_cost = f64::INFINITY;
            for k in 2..=max_k {
                let h = range / (k as f64);
                let mut counts = vec![0usize; k];
                for &v in &sorted {
                    let b = (((v - min_v) / h).floor() as usize).min(k - 1);
                    counts[b] += 1;
                }
                let mean_c = nf / (k as f64);
                let var_c = counts
                    .iter()
                    .map(|&c| {
                        let d = (c as f64) - mean_c;
                        d * d
                    })
                    .sum::<f64>()
                    / (k as f64);
                let cost = (2.0 * mean_c - var_c) / (h * h);
                if cost < best_cost {
                    best_cost = cost;
                    best_k = k;
                }
            }
            best_k
        }
        // Default: Sturges (`ceil(log2(N))` bins, `ceil(log2(N)) + 1` cutpoints).
        _ => (nf.log2().ceil() as usize).max(1),
    };
    let n_cuts = n_bins
        .checked_add(1)
        .filter(|&c| c <= MAX_CEM_CUTPOINTS + 1)
        .ok_or_else(|| {
            SessionError::runtime(
                198,
                format!("cem {method} cutpoint count exceeds limit ({MAX_CEM_CUTPOINTS})"),
            )
        })?;
    let step = range / (n_bins as f64);
    Ok((0..n_cuts)
        .map(|i| {
            if i == 0 {
                min_v
            } else if i + 1 == n_cuts {
                max_v
            } else {
                min_v + (i as f64) * step
            }
        })
        .collect())
}

fn bin_numeric_value(v: f64, cuts: &[f64]) -> i64 {
    if cuts.len() <= 1 {
        return 0;
    }
    // `cuts` are ascending endpoints `[c_0, c_1, ..., c_m]`.
    // Bins: `< c_0` -> 0, `[c_k, c_{k+1})` -> k + 1, `x == c_m` -> `m`, `x > c_m` -> `m + 1`.
    if v < cuts[0] {
        return 0;
    }
    let last_idx = cuts.len() - 1;
    if v > cuts[last_idx] {
        return (last_idx + 1) as i64;
    }
    let idx = cuts.partition_point(|&c| c <= v);
    idx.min(last_idx) as i64
}

fn weighted_quantile(pairs: &[(f64, f64)], p: f64) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    if p <= 0.0 {
        return sorted[0].0;
    }
    if p >= 100.0 {
        return sorted[sorted.len() - 1].0;
    }
    let total_w: f64 = sorted.iter().map(|(_, w)| *w).sum();
    if total_w <= 0.0 {
        return sorted[0].0;
    }
    let target = (p / 100.0) * total_w;
    let mut cum = 0.0;
    for &(v, w) in &sorted {
        cum += w;
        if cum >= target - 1e-12 {
            return v;
        }
    }
    sorted[sorted.len() - 1].0
}

#[allow(clippy::too_many_lines)]
fn exec_cem(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main_raw, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    let mut treatment_var: Option<String> = None;
    let mut autocuts = "sturges".to_string();
    let mut l1_breaks = "scott".to_string();
    let mut k2k = false;
    let mut showbreaks = false;
    let mut noprint = false;
    for opt in &opts {
        let lower = opt.name.to_ascii_lowercase();
        let has_arg = opt.arg.is_some();
        match lower.as_str() {
            "treatment" | "tr" | "tre" | "trea" | "treat" | "treatm" | "treatme" | "treatmen"
                if has_arg =>
            {
                let v = opt.arg.as_deref().unwrap_or("").trim();
                let resolved = resolve_varlist(session.dataset(), v, false)?;
                if resolved.len() != 1 {
                    return Err(SessionError::syntax(
                        "treatment() requires a single variable",
                    ));
                }
                treatment_var = Some(resolved[0].clone());
            }
            "autocuts" | "auto" if has_arg => {
                autocuts = opt
                    .arg
                    .as_deref()
                    .unwrap_or("sturges")
                    .trim()
                    .to_ascii_lowercase();
            }
            "breaks" if has_arg => {
                l1_breaks = opt
                    .arg
                    .as_deref()
                    .unwrap_or("scott")
                    .trim()
                    .to_ascii_lowercase();
            }
            "k2k" => k2k = true,
            "showbreaks" | "show" => showbreaks = true,
            "noprint" => noprint = true,
            "minstrata" | "eval" | "imb" | "noimbal" | "l1" => {}
            _ => {
                return Err(SessionError::option_not_allowed(&opt.name));
            }
        }
    }

    let (raw_items, if_in_tail) = parse_cem_head(main_raw)?;
    if raw_items.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let mut var_specs: Vec<(String, CemCutSpec)> = Vec::new();
    for (pat, cut_raw) in &raw_items {
        let resolved = resolve_varlist(session.dataset(), pat, false)?;
        let spec = parse_cem_cut_spec(cut_raw.as_deref(), &autocuts)?;
        for v in resolved {
            var_specs.push((v, spec.clone()));
        }
    }
    let var_names: Vec<String> = var_specs.iter().map(|(v, _)| v.clone()).collect();

    let (_, if_expr, in_range) = extract_if_in(&if_in_tail)?;
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let n_obs = session.dataset().n_obs();

    // Exclude missing treatment observations from the CEM sample.
    let treat_vals: Option<Vec<Option<f64>>> = if let Some(tvar) = &treatment_var {
        let var = session
            .dataset()
            .variable(tvar)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {tvar} not found")))?;
        if var.storage_type().is_string() {
            return Err(SessionError::type_mismatch(format!(
                "{tvar} is a string variable"
            )));
        }
        let mut out = vec![None; n_obs];
        for r in 0..n_obs {
            match var.data().get_num(r) {
                Some(StataNum::Finite(v)) => out[r] = Some(v),
                _ => {
                    if mask[r] {
                        mask[r] = false;
                    }
                }
            }
        }
        Some(out)
    } else {
        None
    };

    // Build per-variable coarsened cell keys over the sample.
    let mut var_cutpoints: Vec<(String, Vec<f64>)> = Vec::with_capacity(var_specs.len());
    let mut var_bins: Vec<Vec<CellKey>> = Vec::with_capacity(var_specs.len());
    for (vname, spec) in &var_specs {
        let var = session
            .dataset()
            .variable(vname)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {vname} not found")))?;
        let data = var.data();
        if var.storage_type().is_string() || matches!(spec, CemCutSpec::Exact) {
            let mut col_keys = Vec::with_capacity(n_obs);
            for (r, &in_sample) in mask.iter().enumerate().take(n_obs) {
                col_keys.push(if in_sample {
                    match data.get(r) {
                        Some(StataValue::Numeric(StataNum::Missing(_))) | None => {
                            CellKey::Num(OrdF64(f64::NEG_INFINITY))
                        }
                        other => cell_key(other),
                    }
                } else {
                    CellKey::Missing(0)
                });
            }
            var_cutpoints.push((vname.clone(), Vec::new()));
            var_bins.push(col_keys);
            continue;
        }
        let mut fin_vals: Vec<f64> = Vec::new();
        for (r, &in_sample) in mask.iter().enumerate().take(n_obs) {
            if in_sample && let Some(StataNum::Finite(v)) = data.get_num(r) {
                fin_vals.push(v);
            }
        }
        let cuts = match spec {
            CemCutSpec::Auto(m) => compute_auto_cutpoints(&fin_vals, m)?,
            CemCutSpec::EqualBins(k) => {
                if *k > MAX_CEM_CUTPOINTS {
                    return Err(SessionError::runtime(
                        198,
                        format!("cem (#{k}) cutpoint count exceeds limit ({MAX_CEM_CUTPOINTS})"),
                    ));
                }
                if fin_vals.is_empty() {
                    Vec::new()
                } else {
                    let min_v = fin_vals.iter().copied().fold(f64::INFINITY, f64::min);
                    let max_v = fin_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    if *k <= 1 || max_v <= min_v {
                        vec![min_v]
                    } else {
                        let step = (max_v - min_v) / ((*k - 1) as f64);
                        (0..*k)
                            .map(|j| {
                                if j == 0 {
                                    min_v
                                } else if j + 1 == *k {
                                    max_v
                                } else {
                                    min_v + (j as f64) * step
                                }
                            })
                            .collect()
                    }
                }
            }
            CemCutSpec::Explicit(c) => c.clone(),
            CemCutSpec::Exact => unreachable!(),
        };
        let mut col_keys = Vec::with_capacity(n_obs);
        for (r, &in_sample) in mask.iter().enumerate().take(n_obs) {
            if !in_sample {
                col_keys.push(CellKey::Missing(0));
            } else {
                match data.get_num(r) {
                    Some(StataNum::Finite(v)) => {
                        col_keys.push(CellKey::Num(OrdF64(bin_numeric_value(v, &cuts) as f64)));
                    }
                    Some(StataNum::Missing(_)) | None => {
                        // Black-box Stata 19.5 `cem`: missing covariate values form a dedicated
                        // stratum bin that sorts BEFORE finite bins in `cem_strata` ordering.
                        col_keys.push(CellKey::Num(OrdF64(-1.0)));
                    }
                }
            }
        }
        var_cutpoints.push((vname.clone(), cuts));
        var_bins.push(col_keys);
    }

    // Group in-sample observations into lexicographically ordered strata `1..=n_strata`.
    let mut strata_map: BTreeMap<Vec<CellKey>, Vec<usize>> = BTreeMap::new();
    for r in 0..n_obs {
        if !mask[r] {
            continue;
        }
        let key: Vec<CellKey> = var_bins.iter().map(|col| col[r].clone()).collect();
        strata_map.entry(key).or_default().push(r);
    }
    let n_strata = strata_map.len();
    let mut strata_col: Vec<Option<f64>> = vec![None; n_obs];
    let mut strata_rows: Vec<Vec<usize>> = Vec::with_capacity(n_strata);
    for (idx, (_, rows)) in strata_map.into_iter().enumerate() {
        let sid = (idx + 1) as f64;
        for &r in &rows {
            strata_col[r] = Some(sid);
        }
        strata_rows.push(rows);
    }
    let strata_storage = if n_strata <= i16::MAX as usize {
        StataStorageType::Int
    } else {
        StataStorageType::Long
    };

    // No treatment(): coarsen only (no further fallible work; safe to publish outputs now).
    let Some(tvals) = treat_vals else {
        publish_cem_outputs(session, strata_storage, &strata_col, None, None)?;
        if showbreaks && !noprint {
            session.write_output_line("Cutpoints:");
            for (vname, cuts) in &var_cutpoints {
                session.write_output_line(&format!("{vname}: {} cutpoints", cuts.len()));
            }
        }
        let rr = session.r_returns_mut();
        rr.clear();
        rr.set_scalar("n_strata", StataScalar::from_f64(n_strata as f64));
        rr.set_macro("L1_breaks", l1_breaks);
        rr.set_macro("varlist", var_names.join(" "));
        rr.set_macro("cem_call", rest.trim());
        return Ok(());
    };

    // Distinct treatment groups (ascending) across in-sample observations only.
    let mut group_set: Vec<f64> = tvals
        .iter()
        .enumerate()
        .filter_map(|(r, v)| mask[r].then_some(*v).flatten())
        .collect();
    group_set.sort_by(f64::total_cmp);
    group_set.dedup();
    let n_groups = group_set.len();
    let group_idx = |v: f64| -> usize {
        group_set
            .iter()
            .position(|&g| g == v)
            .expect("group collected above")
    };

    let mut matched_col: Vec<Option<f64>> = vec![None; n_obs];
    let mut weights_col: Vec<Option<f64>> = vec![None; n_obs];
    for r in 0..n_obs {
        if mask[r] {
            matched_col[r] = Some(0.0);
            weights_col[r] = Some(0.0);
        }
    }

    let mut all_counts = vec![0usize; n_groups];
    let mut matched_counts = vec![0usize; n_groups];
    let mut n_mstrata = 0usize;
    let mut stratum_group_rows: Vec<Vec<Vec<usize>>> = Vec::new();
    for rows in &strata_rows {
        let mut by_g: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
        for &r in rows {
            let g = group_idx(tvals[r].expect("in-sample treatment finite"));
            all_counts[g] += 1;
            by_g[g].push(r);
        }
        let is_matched = n_groups >= 2 && by_g.iter().all(|v| !v.is_empty());
        if is_matched {
            n_mstrata += 1;
            if k2k && n_groups == 2 && by_g[0].len() != by_g[1].len() {
                // Black-box Stata 19.5 `cem, k2k`: for each unbalanced matched stratum (in
                // ascending `cem_strata` order; balanced strata consume zero draws), draw an
                // `n_t x n_c` row-major `runiform()` matrix and sequentially match each unit of
                // the smaller group to its minimum-distance unused partner in the larger group.
                let n_c = by_g[0].len();
                let n_t = by_g[1].len();
                let mut dist = Vec::with_capacity(n_t * n_c);
                session.check_rng()?;
                for _ in 0..(n_t * n_c) {
                    dist.push(session.rng_uniform());
                }
                let mut used_t = vec![false; n_t];
                let mut used_c = vec![false; n_c];
                if n_t < n_c {
                    for (ti, used_slot) in used_t.iter_mut().enumerate().take(n_t) {
                        *used_slot = true;
                        let row_off = ti * n_c;
                        let mut best_val = f64::INFINITY;
                        let mut best_c = 0usize;
                        for ci in 0..n_c {
                            if !used_c[ci] && dist[row_off + ci] < best_val {
                                best_val = dist[row_off + ci];
                                best_c = ci;
                            }
                        }
                        used_c[best_c] = true;
                    }
                } else {
                    for ci in 0..n_c {
                        used_c[ci] = true;
                        let mut best_val = f64::INFINITY;
                        let mut best_t = 0usize;
                        for ti in 0..n_t {
                            if !used_t[ti] && dist[ti * n_c + ci] < best_val {
                                best_val = dist[ti * n_c + ci];
                                best_t = ti;
                            }
                        }
                        used_t[best_t] = true;
                    }
                }
                let kept_c: Vec<usize> = by_g[0]
                    .iter()
                    .enumerate()
                    .filter_map(|(ci, &r)| used_c[ci].then_some(r))
                    .collect();
                let kept_t: Vec<usize> = by_g[1]
                    .iter()
                    .enumerate()
                    .filter_map(|(ti, &r)| used_t[ti].then_some(r))
                    .collect();
                by_g[0] = kept_c;
                by_g[1] = kept_t;
            }
            for g in 0..n_groups {
                matched_counts[g] += by_g[g].len();
                for &r in &by_g[g] {
                    matched_col[r] = Some(1.0);
                }
            }
            stratum_group_rows.push(by_g);
        }
    }

    // Black-box Stata 19.5 `cem ... if ..., k2k`: when `if` excludes rows whose treatment values
    // belong to the two binary treatment groups (and no excluded row has a missing treatment
    // value), Stata also runs `k2k` on the `cem_strata == .` bucket after `1..=n_strata`,
    // advancing `c(rngstate)` by `n_t_out * n_c_out` draws and marking pruned out-of-sample rows
    // `cem_matched = 0, cem_weights = 0` (kept ones keep `cem_matched = ., cem_weights = 1`).
    if k2k && n_groups == 2 {
        let mut out_c: Vec<usize> = Vec::new();
        let mut out_t: Vec<usize> = Vec::new();
        let mut out_has_other = false;
        for (r, &in_sample) in mask.iter().enumerate().take(n_obs) {
            if !in_sample {
                match tvals[r] {
                    Some(v) if v == group_set[0] => out_c.push(r),
                    Some(v) if v == group_set[1] => out_t.push(r),
                    _ => out_has_other = true,
                }
            }
        }
        if !out_has_other && !out_c.is_empty() && !out_t.is_empty() {
            if out_t.len() == out_c.len() {
                for &r in out_c.iter().chain(out_t.iter()) {
                    weights_col[r] = Some(1.0);
                }
            } else {
                let n_c = out_c.len();
                let n_t = out_t.len();
                let mut dist = Vec::with_capacity(n_t * n_c);
                session.check_rng()?;
                for _ in 0..(n_t * n_c) {
                    dist.push(session.rng_uniform());
                }
                let mut used_t = vec![false; n_t];
                let mut used_c = vec![false; n_c];
                if n_t < n_c {
                    for (ti, used_slot) in used_t.iter_mut().enumerate().take(n_t) {
                        *used_slot = true;
                        let row_off = ti * n_c;
                        let mut best_val = f64::INFINITY;
                        let mut best_c = 0usize;
                        for ci in 0..n_c {
                            if !used_c[ci] && dist[row_off + ci] < best_val {
                                best_val = dist[row_off + ci];
                                best_c = ci;
                            }
                        }
                        used_c[best_c] = true;
                    }
                } else {
                    for ci in 0..n_c {
                        used_c[ci] = true;
                        let mut best_val = f64::INFINITY;
                        let mut best_t = 0usize;
                        for ti in 0..n_t {
                            if !used_t[ti] && dist[ti * n_c + ci] < best_val {
                                best_val = dist[ti * n_c + ci];
                                best_t = ti;
                            }
                        }
                        used_t[best_t] = true;
                    }
                }
                for (ci, &r) in out_c.iter().enumerate() {
                    if used_c[ci] {
                        weights_col[r] = Some(1.0);
                    } else {
                        matched_col[r] = Some(0.0);
                        weights_col[r] = Some(0.0);
                    }
                }
                for (ti, &r) in out_t.iter().enumerate() {
                    if used_t[ti] {
                        weights_col[r] = Some(1.0);
                    } else {
                        matched_col[r] = Some(0.0);
                        weights_col[r] = Some(0.0);
                    }
                }
            }
        }
    }

    let n_matched: usize = matched_counts.iter().sum();

    // Compute weights and L1 imbalance when treatment has exactly 2 groups.
    // All fallible cutpoint calculations complete BEFORE mutating dataset `cem_*` variables so
    // a failed `cem` never corrupts prior results.
    let mut l1_overall: Option<f64> = None;
    let mut imbal_matrix: Option<StataMatrix> = None;
    if n_groups == 2 {
        let m_c = matched_counts[0] as f64;
        let m_t = matched_counts[1] as f64;
        for by_g in &stratum_group_rows {
            let nc_s = by_g[0].len() as f64;
            let nt_s = by_g[1].len() as f64;
            let w_c = if k2k || m_t == 0.0 || nc_s == 0.0 {
                1.0
            } else {
                (m_c / m_t) * (nt_s / nc_s)
            };
            for &r in &by_g[0] {
                weights_col[r] = Some(w_c);
            }
            for &r in &by_g[1] {
                weights_col[r] = Some(1.0);
            }
        }

        // Compute L1 imbalance using `l1_breaks` over the matched sample.
        let mut l1_bins_per_var: Vec<Vec<CellKey>> = Vec::with_capacity(var_names.len());
        let mut imbal_vals: Vec<MatrixCell> = Vec::with_capacity(var_names.len() * 7);
        for vname in &var_names {
            let var = session.dataset().variable(vname).expect("resolved");
            let data = var.data();
            let mut fin_matched = Vec::new();
            let mut c_pairs: Vec<(f64, f64)> = Vec::new();
            let mut t_pairs: Vec<(f64, f64)> = Vec::new();
            if !var.storage_type().is_string() {
                for r in 0..n_obs {
                    if mask[r]
                        && let Some(StataNum::Finite(v)) = data.get_num(r)
                        && let Some(w) = weights_col[r]
                        && w > 0.0
                    {
                        fin_matched.push(v);
                        if group_idx(tvals[r].expect("finite")) == 0 {
                            c_pairs.push((v, w));
                        } else {
                            t_pairs.push((v, w));
                        }
                    }
                }
            }
            let cuts = compute_auto_cutpoints(&fin_matched, &l1_breaks)?;
            let mut col_l1 = vec![CellKey::Missing(0); n_obs];
            let mut c_hist: BTreeMap<CellKey, f64> = BTreeMap::new();
            let mut t_hist: BTreeMap<CellKey, f64> = BTreeMap::new();
            let mut c_wsum = 0.0;
            let mut t_wsum = 0.0;
            for r in 0..n_obs {
                if mask[r]
                    && let Some(w) = weights_col[r]
                    && w > 0.0
                {
                    let k = if var.storage_type().is_string() {
                        cell_key(data.get(r))
                    } else {
                        match data.get_num(r) {
                            Some(StataNum::Finite(v)) => {
                                CellKey::Num(OrdF64(bin_numeric_value(v, &cuts) as f64))
                            }
                            _ => CellKey::Missing(1),
                        }
                    };
                    col_l1[r] = k.clone();
                    if group_idx(tvals[r].expect("finite")) == 0 {
                        *c_hist.entry(k).or_insert(0.0) += w;
                        c_wsum += w;
                    } else {
                        *t_hist.entry(k).or_insert(0.0) += w;
                        t_wsum += w;
                    }
                }
            }
            l1_bins_per_var.push(col_l1);
            let mut uni_l1 = 0.0;
            if c_wsum > 0.0 && t_wsum > 0.0 {
                let mut keys: Vec<CellKey> = c_hist.keys().chain(t_hist.keys()).cloned().collect();
                keys.sort();
                keys.dedup();
                for k in keys {
                    let pc = c_hist.get(&k).copied().unwrap_or(0.0) / c_wsum;
                    let pt = t_hist.get(&k).copied().unwrap_or(0.0) / t_wsum;
                    uni_l1 += (pt - pc).abs();
                }
                uni_l1 *= 0.5;
            }
            let wmean = |ps: &[(f64, f64)]| -> f64 {
                let ws: f64 = ps.iter().map(|(_, w)| *w).sum();
                if ws > 0.0 {
                    ps.iter().map(|(v, w)| v * w).sum::<f64>() / ws
                } else {
                    0.0
                }
            };
            let diff_mean = wmean(&t_pairs) - wmean(&c_pairs);
            let q0 = weighted_quantile(&t_pairs, 0.0) - weighted_quantile(&c_pairs, 0.0);
            let q25 = weighted_quantile(&t_pairs, 25.0) - weighted_quantile(&c_pairs, 25.0);
            let q50 = weighted_quantile(&t_pairs, 50.0) - weighted_quantile(&c_pairs, 50.0);
            let q75 = weighted_quantile(&t_pairs, 75.0) - weighted_quantile(&c_pairs, 75.0);
            let q100 = weighted_quantile(&t_pairs, 100.0) - weighted_quantile(&c_pairs, 100.0);
            for stat in [uni_l1, diff_mean, q0, q25, q50, q75, q100] {
                imbal_vals.push(MatrixCell::Finite(stat));
            }
        }
        // Multivariate L1 over joint `l1_breaks` grid.
        let mut c_joint: BTreeMap<Vec<CellKey>, f64> = BTreeMap::new();
        let mut t_joint: BTreeMap<Vec<CellKey>, f64> = BTreeMap::new();
        let mut c_tot = 0.0;
        let mut t_tot = 0.0;
        for r in 0..n_obs {
            if mask[r]
                && let Some(w) = weights_col[r]
                && w > 0.0
            {
                let key: Vec<CellKey> = l1_bins_per_var.iter().map(|c| c[r].clone()).collect();
                if group_idx(tvals[r].expect("finite")) == 0 {
                    *c_joint.entry(key).or_insert(0.0) += w;
                    c_tot += w;
                } else {
                    *t_joint.entry(key).or_insert(0.0) += w;
                    t_tot += w;
                }
            }
        }
        let mut mv_l1 = 0.0;
        if c_tot > 0.0 && t_tot > 0.0 {
            let mut keys: Vec<Vec<CellKey>> =
                c_joint.keys().chain(t_joint.keys()).cloned().collect();
            keys.sort();
            keys.dedup();
            for k in keys {
                let pc = c_joint.get(&k).copied().unwrap_or(0.0) / c_tot;
                let pt = t_joint.get(&k).copied().unwrap_or(0.0) / t_tot;
                mv_l1 += (pt - pc).abs();
            }
            mv_l1 *= 0.5;
        }
        l1_overall = Some(mv_l1);
        imbal_matrix = Some(StataMatrix {
            rows: var_names.len(),
            cols: 7,
            row_stripes: var_names
                .iter()
                .map(|v| (String::new(), v.clone()))
                .collect(),
            col_stripes: ["L1", "mean", "min", "25%", "50%", "75%", "max"]
                .iter()
                .map(|c| (String::new(), (*c).to_string()))
                .collect(),
            values: imbal_vals,
            notes: Default::default(),
        });
    }

    let groups_mat = StataMatrix {
        rows: n_groups,
        cols: 1,
        row_stripes: (1..=n_groups)
            .map(|i| (String::new(), format!("r{i}")))
            .collect(),
        col_stripes: vec![(String::new(), "c1".to_string())],
        values: group_set.iter().map(|&g| MatrixCell::Finite(g)).collect(),
        notes: Default::default(),
    };
    let mut match_vals = Vec::with_capacity(3 * n_groups);
    for &cnt in all_counts.iter().take(n_groups) {
        match_vals.push(MatrixCell::Finite(cnt as f64));
    }
    for &cnt in matched_counts.iter().take(n_groups) {
        match_vals.push(MatrixCell::Finite(cnt as f64));
    }
    for g in 0..n_groups {
        match_vals.push(MatrixCell::Finite(
            (all_counts[g] - matched_counts[g]) as f64,
        ));
    }
    let match_table = StataMatrix {
        rows: 3,
        cols: n_groups,
        row_stripes: ["All", "Matched", "Unmatched"]
            .iter()
            .map(|r| (String::new(), (*r).to_string()))
            .collect(),
        col_stripes: group_set
            .iter()
            .map(|&g| {
                (
                    String::new(),
                    if g.fract() == 0.0 {
                        format!("{g:.0}")
                    } else {
                        format!("{g}")
                    },
                )
            })
            .collect(),
        values: match_vals,
        notes: Default::default(),
    };

    // All fallible computations succeeded; atomically replace `cem_*` dataset variables without
    // ever dropping the dataset down to zero variables (which would reset `_N` to 0).
    publish_cem_outputs(
        session,
        strata_storage,
        &strata_col,
        Some(&matched_col),
        (n_groups == 2).then_some(weights_col.as_slice()),
    )?;

    if showbreaks && !noprint {
        session.write_output_line("Cutpoints:");
        for (vname, cuts) in &var_cutpoints {
            session.write_output_line(&format!("{vname}: {} cutpoints", cuts.len()));
        }
    }
    if !noprint {
        session.write_output_line("Matching Summary:");
        session.write_output_line("-----------------");
        session.write_output_line(&format!("Number of strata: {n_strata}"));
        session.write_output_line(&format!("Number of matched strata: {n_mstrata}"));
    }

    let rr = session.r_returns_mut();
    rr.clear();
    rr.set_scalar("n_strata", StataScalar::from_f64(n_strata as f64));
    rr.set_scalar("n_groups", StataScalar::from_f64(n_groups as f64));
    rr.set_scalar("n_mstrata", StataScalar::from_f64(n_mstrata as f64));
    rr.set_scalar("n_matched", StataScalar::from_f64(n_matched as f64));
    if let Some(l1) = l1_overall {
        rr.set_scalar("L1", StataScalar::from_f64(l1));
    }
    rr.set_macro("L1_breaks", l1_breaks);
    rr.set_macro("varlist", var_names.join(" "));
    if let Some(tvar) = treatment_var {
        rr.set_macro("treatment", tvar);
    }
    rr.set_macro("cem_call", rest.trim());
    rr.set_matrix("groups", groups_mat);
    rr.set_matrix("match_table", match_table);
    if let Some(imbal) = imbal_matrix {
        rr.set_matrix("imbal", imbal);
    }
    Ok(())
}

/// Publish `cem_strata` (and optional `cem_matched` / `cem_weights`) while replacing any prior
/// `cem_*` columns without ever emptying the dataset (which would reset `_N` to 0 when only
/// `cem_*` variables remain).
fn publish_cem_outputs(
    session: &mut StataSession,
    strata_storage: StataStorageType,
    strata_col: &[Option<f64>],
    matched_col: Option<&[Option<f64>]>,
    weights_col: Option<&[Option<f64>]>,
) -> Result<(), SessionError> {
    let ds = session.dataset_mut();
    let mut tmp = "__cem_tmp".to_string();
    while ds.variable(&tmp).is_some() {
        tmp.push('_');
    }
    ds.add_variable(StataVariable::new(
        &tmp,
        numeric_column(strata_storage, strata_col),
    ))?;
    for old in ["cem_strata", "cem_matched", "cem_weights"] {
        if ds.variable(old).is_some() {
            let _ = ds.remove_variable(old);
        }
    }
    ds.rename_variable(&tmp, "cem_strata")?;
    if let Some(mcol) = matched_col {
        ds.add_variable(StataVariable::new(
            "cem_matched",
            numeric_column(StataStorageType::Double, mcol),
        ))?;
    }
    if let Some(wcol) = weights_col {
        ds.add_variable(StataVariable::new(
            "cem_weights",
            numeric_column(StataStorageType::Double, wcol),
        ))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_as_truncates_integers_and_rounds_floats() {
        assert_eq!(stored_as(StataStorageType::Int, 7.5), Some(7.0));
        assert_eq!(stored_as(StataStorageType::Int, -7.5), Some(-7.0));
        assert_eq!(
            stored_as(StataStorageType::Float, 1.1),
            Some(f64::from(1.1f32))
        );
        assert_eq!(stored_as(StataStorageType::Double, 1.1), Some(1.1));
    }

    #[test]
    fn rename_transforms_follow_renvars_options() {
        let session = StataSession::new(std::env::temp_dir());
        let check = |t: RenameTransform, name: &str| apply_rename(&session, &t, name, "@").unwrap();
        assert_eq!(check(RenameTransform::Upper, "ab1"), "AB1");
        assert_eq!(check(RenameTransform::Prefix("p_".into()), "x"), "p_x");
        assert_eq!(
            check(RenameTransform::PreSub("p_".into(), "q_".into()), "p_x"),
            "q_x"
        );
        assert_eq!(
            check(RenameTransform::PostSub("_s".into(), "_z".into()), "x_s"),
            "x_z"
        );
        assert_eq!(check(RenameTransform::PreDrop(2), "q_x1"), "x1");
        assert_eq!(check(RenameTransform::PostDrop(2), "x1_s_t"), "x1_s");
        assert_eq!(check(RenameTransform::Trim(3), "abcdef"), "abc");
        assert_eq!(
            check(RenameTransform::Map("\"new_\" + \"@\"".into()), "dd"),
            "new_dd"
        );
    }

    #[test]
    fn format_cell_right_aligns_missing() {
        assert_eq!(
            format_cell(StataNum::Missing(StataMissing::Dot), "%9.2f"),
            "        ."
        );
        assert_eq!(format_cell(StataNum::Finite(2.5), "%9.2f"), "     2.50");
    }

    #[test]
    fn format_cell_narrows_e_formats_like_stata() {
        assert_eq!(format_cell(StataNum::Finite(-3.0), "%8.3e"), "-3.0e+00");
        assert_eq!(format_cell(StataNum::Finite(6e10), "%8.3e"), " 6.0e+10");
        assert_eq!(fit_e_format("%10.3e"), "%10.3e");
        assert_eq!(fit_e_format("%9.2f"), "%9.2f");
    }
}
