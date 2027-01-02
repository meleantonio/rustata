//! `statsby` groupwise statistics collection prefix command.
//!
//! Executes `statsby [exp_list] [if] [in], by(varlist[, missing]) [options] : command` across
//! sorted `by()` groups, reusing [`super::bootstrap`]'s `exp_list` parser/evaluator spine and
//! [`super::rolling`]'s rollback-guarded output builder.

use crate::commands::{
    eval_row_mask, extract_if_in, parse_options, resolve_varlist, resolve_varlist_repeats,
    split_options, split_options_relocated,
};
use crate::dataset::{
    ColumnData, FixedStrColumn, PackedByte, PackedDouble, PackedFloat, PackedInt, PackedLong,
    StataDataset, StataStorageType, StataValue, StataVariable, StrLValue,
};
use crate::estimation::bootstrap::{
    ExpItem, SavingSpec, canonical_bootstrap_cmdname, evaluate_stats, find_top_level,
    name_expressions, parse_exp_list, parse_saving, stat_var_label,
};
use crate::estimation::result::{is_level_option, parse_level_option};
use crate::estimation::rolling::{f64_to_column, save_rolling_dataset};
use crate::estimation::sample::{extract_raw_weight_clause, refuse_random_weight};
use crate::estimation::simulate::{first_form_title, group_list, group_stats, leading_quote};
use crate::runtime::expr::{Expr, parse_expr};
use crate::runtime::{is_own_program, peel_prefixes, split_command_word};
use crate::session::inner_sorts::sort_keys;
use crate::session::{SessionError, StataScalar, StataSession};
use std::cell::Cell;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
struct StatsbyOptions {
    /// Empty without `by()`: all rows are one group then.
    by_raw: String,
    missing: bool,
    clear: bool,
    saving: Option<SavingSpec>,
    total: bool,
    noisily: bool,
    level: Option<f64>,
}

fn opt_matches(lower: &str, full: &str, min_len: usize) -> bool {
    lower.len() >= min_len && full.starts_with(lower)
}

fn parse_statsby_options(raw: &str) -> Result<StatsbyOptions, SessionError> {
    let mut by_raw = String::new();
    let mut missing = false;
    let mut clear = false;
    let mut saving: Option<SavingSpec> = None;
    let mut total = false;
    let mut noisily = false;
    let mut level = None;

    for opt in parse_options(raw)? {
        let lower = opt.name.to_ascii_lowercase();
        let arg = opt.arg.as_deref();
        if lower == "by" && arg.is_some() {
            let text = arg.unwrap_or_default().trim();
            let (vars_part, sub_part) = split_options(text);
            if vars_part.trim().is_empty() && !text.is_empty() {
                return Err(SessionError::runtime(102, "too few variables specified"));
            }
            for sub in parse_options(sub_part)? {
                let sl = sub.name.to_ascii_lowercase();
                if opt_matches(&sl, "missing", 1) {
                    missing = true;
                } else {
                    return Err(SessionError::runtime(
                        198,
                        format!("option {} not allowed in by()", sub.name),
                    ));
                }
            }
            by_raw = vars_part.trim().to_string();
        } else if lower == "clear" {
            clear = true;
        } else if opt_matches(&lower, "saving", 2) {
            saving = Some(parse_saving(arg.unwrap_or_default())?);
        } else if opt_matches(&lower, "total", 3) {
            total = true;
        } else if opt_matches(&lower, "noisily", 3) {
            noisily = true;
        } else if lower == "nodots"
            || lower == "dots"
            || lower == "noheader"
            || lower == "nolegend"
            || lower == "verbose"
            || lower == "trace"
            || opt_matches(&lower, "basepop", 4)
        {
            // Display / verbosity options accepted as no-ops in batch mode.
        } else if is_level_option(&opt.name) && opt.arg.is_some() && level.is_none() {
            if arg.is_some_and(|text| !text.trim().is_empty()) {
                level = Some(parse_level_option(arg)?);
            }
        } else if opt_matches(&lower, "subsets", 3) {
            return Err(SessionError::not_implemented(
                "statsby, subsets is not implemented",
            ));
        } else {
            return Err(SessionError::option_not_allowed(&opt.name));
        }
    }

    // The total is the only group already.
    total &= !by_raw.is_empty();
    Ok(StatsbyOptions {
        by_raw,
        missing,
        clear,
        saving,
        total,
        noisily,
        level,
    })
}

/// `statsby`'s own `level()` becomes the last option of the command, or of the prefix before it.
/// `version 15:` and `quietly` stay in front, and `mixed y x || id:` takes it in its last equation.
fn with_level(command: &str, level: f64) -> Result<String, SessionError> {
    let mut rest = peel_prefixes(command).1;
    let mut colon = find_outside(rest, ':');
    while let Some(at) = colon
        && matches!(
            rest.split_whitespace().next(),
            Some("version" | "versio" | "versi" | "vers")
        )
    {
        rest = peel_prefixes(&rest[at + 1..]).1;
        colon = find_outside(rest, ':');
    }
    let start = command.len() - rest.len();
    let mut end = colon.map_or(command.len(), |at| start + at);
    if split_equations(&command[start..end]).len() > 1 {
        end = command.len();
    }
    let equations = split_equations(&command[start..end]);
    let mut has_own = false;
    for equation in &equations {
        for own in parse_options(&split_options_relocated(equation)?.1)? {
            if is_level_option(&own.name) {
                if has_own || parse_level_option(own.arg.as_deref())? != level {
                    return Err(SessionError::runtime(
                        198,
                        "level() repeated or not that of statsby",
                    ));
                }
                has_own = true;
            }
        }
    }
    if has_own {
        return Ok(command.to_string());
    }
    let last = equations.last().copied().unwrap_or_default();
    let (before, after) = (&command[..end - last.len()], &command[end..]);
    let (main, options) = split_options_relocated(last)?;
    let (main, options) = (main.trim_end(), options.trim());
    Ok(format!("{before}{main}, {options} level({level}) {after}"))
}

/// The text with its strings, compound ones included, blotted out byte by byte.
pub(super) fn mask_strings(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut masked = bytes.to_vec();
    let (mut depth, mut plain) = (0usize, false);
    for i in 0..bytes.len() {
        depth += usize::from(!plain && bytes[i..].starts_with(b"`\""));
        let quote = depth == 0 && bytes[i] == b'"';
        if depth > 0 || plain || quote {
            masked[i] = b'_';
        }
        plain ^= quote;
        if bytes[..=i].ends_with(b"\"'") {
            depth = depth.saturating_sub(1);
        }
    }
    String::from_utf8_lossy(&masked).into_owned()
}

/// Position of the first `target` outside parentheses and strings.
fn find_outside(text: &str, target: char) -> Option<usize> {
    find_top_level(&mask_strings(text), target)
}

/// The equations of `mixed y x || id: x`. A `||` inside quotes or parentheses is text.
pub(super) fn split_equations(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut start, mut from) = (0, 0);
    while let Some(at) = find_outside(&text[from..], '|').map(|at| from + at) {
        from = at + 1;
        if text[from..].starts_with('|') {
            from += 1;
            parts.push(&text[start..at]);
            start = from;
        }
    }
    parts.push(&text[start..]);
    parts
}

pub(super) fn cell_is_missing(var: &StataVariable, row: usize) -> bool {
    if var.storage_type().is_string() {
        match var.data().get(row) {
            Some(StataValue::Str(s)) => s.is_empty(),
            Some(StataValue::StrBytes(b)) => b.is_empty(),
            Some(StataValue::StrL(v)) => v.as_bytes().is_empty(),
            _ => true,
        }
    } else {
        var.data()
            .get_num(row)
            .is_none_or(|n| matches!(n, crate::dataset::StataNum::Missing(_)))
    }
}

fn build_by_column(
    template: &StataVariable,
    src_ds: &StataDataset,
    sample_rows: &[Option<usize>],
) -> StataVariable {
    let col = match template.storage_type() {
        StataStorageType::Byte => ColumnData::Byte(
            sample_rows
                .iter()
                .map(|r| {
                    match r.and_then(|idx| src_ds.variable(&template.name)?.data().get_num(idx)) {
                        Some(n) => n.to_packed_byte(),
                        None => PackedByte::MISSING_DOT,
                    }
                })
                .collect(),
        ),
        StataStorageType::Int => ColumnData::Int(
            sample_rows
                .iter()
                .map(|r| {
                    match r.and_then(|idx| src_ds.variable(&template.name)?.data().get_num(idx)) {
                        Some(n) => n.to_packed_int(),
                        None => PackedInt::MISSING_DOT,
                    }
                })
                .collect(),
        ),
        StataStorageType::Long => ColumnData::Long(
            sample_rows
                .iter()
                .map(|r| {
                    match r.and_then(|idx| src_ds.variable(&template.name)?.data().get_num(idx)) {
                        Some(n) => n.to_packed_long(),
                        None => PackedLong::MISSING_DOT,
                    }
                })
                .collect(),
        ),
        StataStorageType::Float => ColumnData::Float(
            sample_rows
                .iter()
                .map(|r| {
                    match r.and_then(|idx| src_ds.variable(&template.name)?.data().get_num(idx)) {
                        Some(n) => n.to_packed_float(),
                        None => PackedFloat::MISSING_DOT,
                    }
                })
                .collect(),
        ),
        StataStorageType::Double => ColumnData::Double(
            sample_rows
                .iter()
                .map(|r| {
                    match r.and_then(|idx| src_ds.variable(&template.name)?.data().get_num(idx)) {
                        Some(n) => n.to_packed_double(),
                        None => PackedDouble::MISSING_DOT,
                    }
                })
                .collect(),
        ),
        StataStorageType::Str(width) => {
            let mut out = FixedStrColumn::with_capacity(width, sample_rows.len());
            for r in sample_rows {
                match r.and_then(|idx| src_ds.variable(&template.name)?.data().get(idx)) {
                    Some(StataValue::Str(s)) => out.push_bytes(s.as_bytes()),
                    Some(StataValue::StrBytes(b)) => out.push_bytes(&b),
                    Some(StataValue::StrL(v)) => out.push_bytes(v.as_bytes()),
                    _ => out.push_clipped_bytes(&[]),
                }
            }
            ColumnData::Str(out)
        }
        StataStorageType::StrL => ColumnData::StrL(
            sample_rows
                .iter()
                .map(
                    |r| match r.and_then(|idx| src_ds.variable(&template.name)?.data().get(idx)) {
                        Some(StataValue::Str(s)) => StrLValue::Text(s),
                        Some(StataValue::StrBytes(b)) => match String::from_utf8(b) {
                            Ok(s) => StrLValue::Text(s),
                            Err(err) => StrLValue::Binary(err.into_bytes()),
                        },
                        Some(StataValue::StrL(v)) => v,
                        _ => StrLValue::Text(String::new()),
                    },
                )
                .collect(),
        ),
    };
    StataVariable::with_metadata(
        template.name.clone(),
        template.label.clone(),
        template.display_format.clone(),
        template.value_label_name.clone(),
        col,
    )
}

/// What the command gets for a group that has a part of a time series only.
#[derive(Clone, Copy, PartialEq)]
enum CutGroups {
    /// The rows of the group. They do not count as sorted: a lag stops with r(5).
    Rows,
    /// The rows of the group, as after `keep if`: lags are missing at its edges.
    Kept,
    /// All rows of its series, or of the data, with an `if` that selects the group.
    Marked,
    /// The same with an `in`, which a program without `if` may take.
    Ranges,
}

/// What the command runs on: a group, all groups, or all of the data without `if` and `in`.
#[derive(Clone, Copy, PartialEq)]
enum Sample {
    Group,
    Total,
    Bare,
}

/// The time series of `tsset` data, one for each panel.
struct Series {
    rows: Vec<Vec<usize>>,
    of_row: Vec<usize>,
}

impl Series {
    fn new(data: &StataDataset) -> Self {
        let all: Vec<usize> = (0..data.n_obs()).collect();
        let panel = data.ts_panel().and_then(|name| data.variable_index(name));
        let rows = match (data.ts_var(), panel) {
            (None, _) => Vec::new(),
            (Some(_), None) => vec![all],
            (Some(_), Some(panel)) => {
                let panels = data.group_rows_sorted_with_threads(&[panel], &all, 1);
                panels.iter().map(<[usize]>::to_vec).collect()
            }
        };
        let mut of_row = vec![0; data.n_obs()];
        for (series, rows) in rows.iter().enumerate() {
            rows.iter().for_each(|&row| of_row[row] = series);
        }
        Self { rows, of_row }
    }

    /// The series that have some of `rows`, and how many.
    fn touched(&self, rows: &[usize]) -> BTreeMap<usize, usize> {
        let mut counts = BTreeMap::new();
        if !self.rows.is_empty() {
            for &row in rows {
                *counts.entry(self.of_row[row]).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Whether `rows` have a part of a series only.
    fn cut_by(&self, rows: &[usize]) -> bool {
        let mut touched = self.touched(rows).into_iter();
        touched.any(|(series, count)| count < self.rows[series].len())
    }

    /// All rows of the series that `rows` touch, in the order of the data.
    fn around(&self, rows: &[usize]) -> Vec<usize> {
        let touched = self.touched(rows).into_keys();
        let mut all: Vec<usize> = touched.flat_map(|s| self.rows[s].iter().copied()).collect();
        all.sort_unstable();
        all
    }
}

/// Black-box Stata 19.5: data without a time variable are sorted by the group, the rows of none last,
/// once the command has run on all of them: in the order they were sorted in if it took an `in`, else
/// they are sorted back then. `place` gets the new places of the rows.
fn sort_by_group(
    session: &StataSession,
    data: &mut StataDataset,
    place: &mut [usize],
    kept: &[bool],
    by: &[usize],
    takes_in: bool,
) {
    let before = data.sort_keys().to_vec();
    let sorted = before.iter().filter_map(|name| data.variable_index(name));
    let sorted: Vec<usize> = sorted.collect();
    let left_out = |kept: &bool| PackedByte::from_raw((!kept).into());
    let left_out = ColumnData::Byte(kept.iter().map(left_out).collect());
    let left_out = (kept.contains(&false)).then(|| StataVariable::new("", left_out));
    let by = by.iter().chain(sorted.iter().filter(|_| takes_in));
    let by = by.map(|&i| data.variables()[i].clone());
    let by = sort_keys(kept.len(), left_out.into_iter().chain(by));
    let mut sort = |keys: &StataDataset, indices: &[usize], data: &mut StataDataset| {
        if let Some(order) = session.sort_order_of(keys, indices, 0, kept.len(), false) {
            data.permute_rows_unchecked_with_threads(&order, session.processors());
            let mut moved = vec![0; order.len()];
            (order.iter().enumerate()).for_each(|(new, &old)| moved[old] = new);
            place.iter_mut().for_each(|row| *row = moved[*row]);
        }
    };
    sort(&by, &(0..by.variables().len()).collect::<Vec<_>>(), data);
    data.set_sort_keys(Vec::new());
    if !takes_in && !sorted.is_empty() {
        sort(&data.clone(), &sorted, data);
        data.set_sort_keys(before);
    }
}

/// Common commands that look at the rows of their sample only, with their shortest abbreviations.
const ROW_COMMANDS: [(&str, usize); 12] = [
    ("regress", 3),
    ("areg", 4),
    ("summarize", 2),
    ("tabulate", 2),
    ("tabstat", 7),
    ("correlate", 3),
    ("count", 3),
    ("mean", 4),
    ("logit", 4),
    ("logistic", 8),
    ("probit", 4),
    ("poisson", 7),
];

/// Whether `command`, without its prefixes, may use other periods than those of its sample: all
/// but the [`ROW_COMMANDS`], and those with a time-series operator (`L.x`, `cD2.x`, `L(1/3).x`).
pub(super) fn looks_at_other_periods(command: &str) -> bool {
    let text = mask_strings(command);
    let mut words = text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    let name = words.next().unwrap_or_default();
    let known = ROW_COMMANDS
        .iter()
        .any(|(full, min)| opt_matches(name, full, *min));
    let operator = |at: usize| {
        let mut before = text[..at].rsplit(|c: char| !c.is_ascii_alphanumeric());
        let word = before.next().unwrap_or_default();
        text[..at].ends_with(')') || word.contains(|c: char| "lfdsLFDS".contains(c))
    };
    !known || text.match_indices('.').any(|(at, _)| operator(at))
}

/// Whether the weight `[aw=exp]` may depend on the place of a row or on other rows: with `_n`,
/// `_N` or `w[_n-1]`. Stata counts on all of the data then, not in the group. `sum(w)` is left
/// out: most commands add up the rows of their sample only.
pub(super) fn weight_reads_rows(weight: &str) -> bool {
    let weight = mask_strings(weight.trim_end_matches(']'));
    let expression = weight.split_once('=').map_or("", |(_, exp)| exp);
    let mut words = expression.split(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    expression.contains('[')
        || expression.contains("c(")
        || words.any(|word| matches!(word, "_n" | "_N"))
}

/// Whether an expression of the list reads the data: `x`, `x[3]` or `_N`, not only results.
pub(super) fn list_reads_rows(data: &StataDataset, items: &[ExpItem]) -> bool {
    fn reads(data: &StataDataset, expr: &Expr) -> bool {
        match expr {
            Expr::Num(_) | Expr::Str(_) | Expr::Coef(_) => false,
            Expr::Ident(name) => name == "_N" || resolve_varlist(data, name, false).is_ok(),
            Expr::TsVar { .. } | Expr::Subscript { .. } => true,
            Expr::Call { name, args } => match (name.as_str(), &args[..]) {
                ("c", [Expr::Ident(what)]) => what == "N",
                ("e" | "r" | "s" | "c" | "scalar" | "return", _) => false,
                _ => args.iter().any(|arg| reads(data, arg)),
            },
            Expr::Unary { expr, .. } => reads(data, expr),
            Expr::Binary { left, right, .. } => reads(data, left) || reads(data, right),
        }
    }
    items.iter().any(|item| match item {
        ExpItem::Expr { text, .. } => parse_expr(text).is_ok_and(|expr| reads(data, &expr)),
        ExpItem::Blanket { .. } => false,
    })
}

/// The panel and time variables of `tsset` data, or `None` if there is no time variable or one of them
/// has been dropped.
fn time_keys(data: &StataDataset) -> Option<Vec<usize>> {
    data.ts_var()?;
    let keys = data.ts_panel().into_iter().chain(data.ts_var());
    keys.map(|name| data.variable_index(name)).collect()
}

/// Black-box Stata 19.5: once a command that takes an `in` has run on all of them, `tsset` data are
/// sorted by their panel and time, where other data are sorted by the group ([`sort_by_group`]).
fn sort_by_time(
    session: &StataSession,
    data: &mut StataDataset,
    place: &mut [usize],
    keys: &[usize],
) {
    if let Some(order) = session.sort_order_of(data, keys, 0, place.len(), false) {
        data.permute_rows_unchecked_with_threads(&order, session.processors());
        (order.iter().enumerate()).for_each(|(new, &old)| place[old] = new);
    }
    let name = |&key: &usize| data.variables()[key].name.clone();
    data.set_sort_keys(keys.iter().map(name).collect());
}

/// Reads the programs that `command` calls by name from their files, as [`split_prefixes`] knows
/// those in memory only.
pub(super) fn load_programs(session: &mut StataSession, command: &str) -> Result<(), SessionError> {
    let mut rest = peel_prefixes(command).1;
    loop {
        let name = split_command_word(rest).0;
        if matches!(name, "eststo" | "_eststo") || is_own_program(session, name)? {
            return Ok(());
        }
        match find_outside(rest, ':') {
            Some(colon) if split_equations(&rest[..colon]).len() == 1 => {
                rest = peel_prefixes(&rest[colon + 1..]).1;
            }
            _ => return Ok(()),
        }
    }
}

/// Where the command itself starts behind its prefixes, the prefixes without `capture`, `quietly`
/// and `noisily`, which Stata drops, and where the text starts that stays as it is: all of it for
/// `eststo:`, what follows the first colon for a program.
pub(super) fn split_prefixes(session: &StataSession, command: &str) -> (usize, String, usize) {
    let mut others = String::new();
    let mut rest = peel_prefixes(command).1;
    let mut fixed = command.len();
    // A colon after `||` belongs to an equation.
    while let Some(colon) = find_outside(rest, ':')
        && split_equations(&rest[..colon]).len() == 1
    {
        let start = command.len() - rest.len();
        let name = split_command_word(rest).0;
        if matches!(name, "eststo" | "_eststo") {
            fixed = start;
            break;
        }
        if session.program(name).is_some() {
            fixed = start + colon;
            break;
        }
        others.push_str(&rest[..=colon]);
        others.push(' ');
        rest = peel_prefixes(&rest[colon + 1..]).1;
    }
    (command.len() - rest.len(), others, fixed)
}

/// Execute `statsby [exp_list] [if] [in], by(varlist[, missing]) [options] : command`.
pub fn exec_statsby(
    session: &mut StataSession,
    rest: &str,
    run: &mut dyn FnMut(&mut StataSession, &str) -> Result<(), SessionError>,
) -> Result<(), SessionError> {
    // `statsby "command" list, options` is the form of older versions.
    let colon = find_outside(rest, ':');
    let (head, command) = match (colon, leading_quote(rest.trim_start())) {
        (Some(colon), _) => (&rest[..colon], &rest[colon + 1..]),
        (None, Some((command, list))) => (list, command),
        (None, None) => {
            let text = "statsby requires a command after the `:` separator";
            return Err(SessionError::syntax(text));
        }
    };
    let old = colon.is_none();
    let mut command = command.trim().to_string();
    if command.is_empty() {
        return Err(SessionError::syntax("statsby requires a command"));
    }
    // Black-box Stata 19.5: a colon outside parentheses ends the command, so `if f=="yes":yn`
    // loses its label and compares with the text.
    load_programs(session, &command)?;
    let prefixes = split_prefixes(session, &command).1;
    let cuts_condition = |(at, _): (usize, &str)| {
        let text = prefixes[..at].trim_end();
        text.trim_end_matches('\'').ends_with('"')
            && !extract_if_in(text).is_ok_and(|(_, condition, _)| condition.is_none())
    };
    if mask_strings(&prefixes)
        .match_indices(':')
        .any(cuts_condition)
    {
        return Err(SessionError::runtime(109, "type mismatch"));
    }

    let comma = find_outside(head, ',').unwrap_or(head.len());
    let (main_head, opts_text) = (&head[..comma], head.get(comma + 1..).unwrap_or(""));
    let (exp_text, if_expr, in_range) = extract_if_in(main_head)?;
    let opts = parse_statsby_options(opts_text)?;
    let exp_text = group_list(&exp_text)?;
    if old {
        let (main, _) = split_options_relocated(&command)?;
        let weight = extract_raw_weight_clause(&mask_strings(&main)).1;
        if if_expr.is_some() || in_range.is_some() || weight.is_some() {
            return Err(SessionError::runtime(101, "if, in and weights not allowed"));
        }
        if extract_if_in(&main)?.2.is_some() && time_keys(session.dataset()).is_none() {
            let what = "statsby \"command in ...\" for data without a time variable";
            return Err(SessionError::not_implemented(what));
        }
        if exp_text.trim().is_empty() || find_top_level(&exp_text, '/').is_some() {
            return Err(SessionError::runtime(198, "expression list invalid"));
        }
    }
    let first_form = old.then_some(&*exp_text);
    if let Some(level) = opts.level {
        command = with_level(&command, level)?;
    }

    // 1. Dirty-dataset guard (`r(4)`) when replacing memory without `clear` or `saving()`.
    if !opts.clear && opts.saving.is_none() && session.dataset().is_dirty() {
        return Err(SessionError::runtime(
            4,
            "no; dataset in memory has changed since last saved",
        ));
    }

    // 2. Fail-fast `saving()` existence check when `replace` is omitted.
    if let Some(save_spec) = &opts.saving
        && !save_spec.replace
    {
        let mut resolved = session.lexical_path(&save_spec.path);
        if resolved.extension().is_none() {
            resolved = resolved.with_extension("dta");
        }
        let resolved = session.authorize_path(&resolved, crate::session::PathAccess::Write)?;
        if session.fs_exists(&resolved) {
            return Err(SessionError::runtime(
                602,
                format!("file {} already exists", resolved.display()),
            ));
        }
    }

    let by_vars = match &*opts.by_raw {
        "" => Vec::new(),
        by => resolve_varlist_repeats(session.dataset(), by)?,
    };
    if let Some(name) = (1..by_vars.len()).find(|&i| by_vars[..i].contains(&by_vars[i])) {
        let text = format!("variable {} already defined", by_vars[name]);
        return Err(SessionError::runtime(110, text));
    }
    let mut parsed_items = parse_exp_list(&exp_text)?;
    name_expressions(&mut parsed_items, "_stat")?;
    let statsby_mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    // Extract any `if`/`in` qualifiers on the subcommand itself and evaluate them on the
    // ORIGINAL dataset (preserving `_n`, `_N`, and `in f/l` observation-relative semantics)
    // before slicing per `by()` group.
    // One equation of `mixed y x || id: x` can have them. Behind `eststo:` they stay where they
    // are, and count in the group alone.
    let (start, prefixes, fixed) = split_prefixes(session, &command);
    let stored = start == fixed;
    let (own_text, behind) = (&command[start..fixed], &command[fixed..]);
    let mut cmd_mask = vec![true; session.dataset().n_obs()];
    let mut in_mask = eval_row_mask(session, None, in_range.as_ref())?;
    let mut seen = (false, false);
    let mut equations = Vec::new();
    let mut weight_reads = false;
    for equation in split_equations(own_text) {
        let (main, options) = split_options_relocated(equation)?;
        // The weight is found with the strings hidden; `|| id:if` gets the blank it lacks.
        let hidden = mask_strings(&main);
        let weight = extract_raw_weight_clause(&hidden).1;
        let weight = weight.unwrap_or_default();
        let expression = weight.split_once('=').map_or("", |(_, exp)| exp);
        refuse_random_weight(expression.trim_end_matches(']'))?;
        weight_reads |= weight_reads_rows(&weight);
        let (main, tail) = main.split_at(hidden.find(&weight).unwrap_or(0));
        let (weight, tail) = tail.split_at(weight.len());
        let mut main = format!("{main} {tail}");
        if let (false, Some(colon)) = (equations.is_empty(), find_outside(&main, ':')) {
            main.insert(colon + 1, ' ');
        }
        let (base, if_expr, in_range) = extract_if_in(&main)?;
        let own = (if_expr.is_some(), in_range.is_some());
        if seen.0 && own.0 || seen.1 && own.1 {
            return Err(SessionError::runtime(198, "if or in repeated"));
        }
        seen = (seen.0 || own.0, seen.1 || own.1);
        let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
        cmd_mask.iter_mut().zip(mask).for_each(|(a, b)| *a &= b);
        let mask = eval_row_mask(session, None, in_range.as_ref())?;
        in_mask.iter_mut().zip(mask).for_each(|(a, b)| *a &= b);
        let options = match options.trim() {
            "" => String::new(),
            options => format!(", {options}"),
        };
        equations.push((base.trim().to_string(), format!(" {weight}{options}")));
    }
    if command[start..].is_empty() || !stored && equations[0].0.is_empty() {
        return Err(SessionError::syntax("statsby requires a command"));
    }
    // The command with other qualifiers, in its first equation.
    let with_qualifiers = |qualifiers: &str| {
        let texts = equations.iter().enumerate().map(|(i, (base, tail))| {
            let qualifiers = if i == 0 { qualifiers } else { "" };
            format!("{base}{qualifiers}{tail}")
        });
        let text = texts.collect::<Vec<_>>().join(" || ");
        format!("{prefixes}{text}{behind}")
    };
    // That for a group or for `total`. In front of a colon Stata writes the comma of the options
    // for a group even where there are none.
    let prefixed = !stored && !behind.is_empty();
    let changed = seen.0 || seen.1 || prefixed;
    let sample_command = |qualifiers: &str, total: bool| match qualifiers {
        "" if !changed => format!("{prefixes}{}", &command[start..]),
        _ if prefixed && !total && equations[0].1.trim().is_empty() => {
            with_qualifiers(&format!("{qualifiers} , "))
        }
        _ => with_qualifiers(qualifiers),
    };
    seen = (seen.0 || if_expr.is_some(), seen.1 || in_range.is_some());

    let by_indices: Vec<usize> = by_vars
        .iter()
        .map(|name| {
            session
                .dataset()
                .variable_index(name)
                .expect("resolved by var")
        })
        .collect();
    // `total` evaluates over all observations matching the combined `if`/`in` mask, including
    // observations with missing `by()` values even when `by(, missing)` was not specified.
    let mut total_rows: Vec<usize> = (0..session.dataset().n_obs())
        .filter(|&row| statsby_mask[row] && cmd_mask[row])
        .collect();
    let mut kept_rows: Vec<usize> = total_rows
        .iter()
        .copied()
        .filter(|&row| {
            if opts.missing {
                return true;
            }
            !by_vars
                .iter()
                .any(|name| cell_is_missing(session.dataset().variable(name).expect("by var"), row))
        })
        .collect();
    if kept_rows.is_empty() && (!opts.total || total_rows.is_empty()) {
        return Err(SessionError::runtime(2000, "no observations"));
    }

    let mut kept = vec![false; session.dataset().n_obs()];
    kept_rows.iter().for_each(|&row| kept[row] = true);
    // A program may ignore its `if` or ask for `_N`, so it always gets all of the data. So does a
    // command whose weight counts the rows, and a list that reads the data, where `total` comes
    // before the sort.
    let name = split_command_word(&command[start..]).0;
    let is_program = session.program(name).is_some();
    let list_reads = list_reads_rows(session.dataset(), &parsed_items);
    let needs_all = is_program || weight_reads || opts.total && list_reads;
    let unsorted = session.dataset().clone();
    let mut original = unsorted.clone();
    let use_double = opts.saving.as_ref().is_some_and(|s| s.double);
    let threads = session.processors();
    let mut groups = unsorted.group_rows_sorted_with_threads(&by_indices, &kept_rows, threads);
    session.materialize_deferred_esample();
    let orig_est_snapshot = session.estimation_snapshot();
    // What a program leaves in `e()` is cleared, as it may fit nothing for some of the groups. So is
    // what `eststo` and other prefixes leave.
    let keeps_fit = !is_program && !stored && !prefixed;
    let older = session.e_returns();
    let older_model = older.macros.get("cmd").is_some_and(|cmd| !cmd.is_empty())
        && (older.get_matrix("b").is_some() || session.e_sample().is_some());
    let mut has_fits = false;
    let marker = (0..).map(|i| format!("__statsby_{i}"));
    let mut marker = marker.skip_while(|name| original.variable_index(name).is_some());
    let marker = marker.next().unwrap_or_default();
    let inside = format!(" if {marker}");
    // The qualifiers that the command has itself, or `statsby` for it.
    let own = seen.0 || seen.1;
    let mut own_qualifiers = String::new();
    if seen.0 {
        own_qualifiers.push_str(&inside);
    }
    if let (true, Some(first)) = (seen.1, in_mask.iter().position(|kept| *kept)) {
        let last = first + in_mask.iter().filter(|kept| **kept).count();
        own_qualifiers.push_str(&format!(" in {}/{last}", first + 1));
    }
    // The fit of the last group stays, so its sample is looked up too.
    let reads_sample = Cell::new(exp_text.contains("e(sample)"));
    // Run `command` on `rows` of `original`, those of `marked` marked. The expressions then read
    // all of these data.
    let mut run_on = |session: &mut StataSession,
                      original: &StataDataset,
                      command: &str,
                      rows: &[usize],
                      sorted: bool,
                      marked: Option<&[usize]>| {
        let mut data = if rows.len() == original.n_obs() && rows.is_sorted() {
            original.clone()
        } else {
            original.select_rows_when_read(rows.to_vec())?
        };
        if sorted {
            data.set_sort_keys(original.sort_keys().to_vec());
        }
        if let Some(marked) = marked {
            let inside = |row| PackedByte::from_raw(marked.binary_search(row).is_ok().into());
            let inside = ColumnData::Byte(rows.iter().map(inside).collect());
            data.add_variable(StataVariable::with_metadata(
                &marker, None, "", None, inside,
            ))?;
        }
        let output = session.output_enabled();
        session.set_dataset(data);
        session.r_returns_mut().clear();
        session.e_returns_mut().clear();
        session.set_output_enabled(opts.noisily && output);
        let result = run(session, command);
        session.set_output_enabled(output);
        let results = session.e_returns();
        has_fits |= !results.scalars.is_empty()
            || !results.macros.is_empty()
            || !results.matrices.is_empty();
        let mut sample = None;
        if reads_sample.get() {
            session.materialize_deferred_esample();
            let kept = session.e_sample().filter(|kept| kept.len() == rows.len());
            sample = kept.map(|kept| {
                let mut all = vec![false; original.n_obs()];
                rows.iter().zip(kept).for_each(|(&row, k)| all[row] = *k);
                all
            });
        }
        session.set_dataset(original.clone());
        // The marks of an older model stay as long as nothing has been fitted.
        if reads_sample.get() && (has_fits || !keeps_fit && sample.is_some()) {
            session.set_e_sample(sample)?;
        }
        result
    };
    // Stata runs the command on all of the data, `if` in the group. The rows of the group alone
    // give the same and are fewer, unless they cut a time series and the command looks at the
    // periods around them.
    let mut series = Series::new(&unsorted);
    let time = time_keys(&unsorted);
    let sorted = unsorted.sort_keys();
    let in_order = |keys: &Vec<usize>| {
        keys.len() <= sorted.len()
            && (keys.iter().zip(sorted)).all(|(&key, name)| unsorted.variables()[key].name == *name)
    };
    let out_of_order = time.as_ref().is_some_and(|keys| !in_order(keys));
    // Data that are not in the order of the time stop a command with lags.
    let any_cut = out_of_order
        || groups.iter().any(|rows| series.cut_by(rows))
        || opts.total && series.cut_by(&total_rows);
    let other_periods =
        prefixed || needs_all || any_cut && (stored || looks_at_other_periods(&command[start..]));
    // Black-box Stata 19.5: an older model stays, and without a list of expressions Stata takes its
    // coefficients for those of a program without any, and for all that is behind `eststo:`.
    let old_model = (is_program || stored) && session.e_returns().get_matrix("b").is_some();

    let run_result: Result<(StataDataset, bool, Option<Vec<usize>>), SessionError> = (|| {
        if parsed_items.is_empty() {
            session.r_returns_mut().clear();
        }
        // Stata finds out on all of the data whether the command takes an `if`: with `in 1/N`,
        // else with an `if` alone, else without both, and then the other groups are dropped.
        // `eststo` in front takes neither. Groups that follow one another from the first row on
        // (in `tsset` data, those with missing `by()` values last) get an `in`; so do they
        // from the bare command if there is an `in` already, and the total then gets the qualifiers that did not work.
        let mut cut_groups = CutGroups::Rows;
        let mut bare = false;
        let mut takes_in = !stored;
        let all: Vec<usize> = (0..unsorted.n_obs()).collect();
        let in_all = total_rows.clone();
        if other_periods {
            cut_groups = CutGroups::Kept;
            takes_in = false;
            let mut trials = vec![(format!(" in 1/{}", all.len()), true)];
            if own {
                trials[0].0.insert_str(0, &inside);
            }
            if !seen.1 {
                trials.push((inside.clone(), false));
            }
            if stored {
                trials.clear();
            }
            for (qualifiers, with_in) in trials {
                let trial = with_qualifiers(&qualifiers);
                match run_on(session, &unsorted, &trial, &all, true, Some(&in_all)) {
                    Err(error) if error.ends_repetitions() => return Err(error),
                    Err(_) => {}
                    Ok(()) => {
                        cut_groups = CutGroups::Marked;
                        takes_in = with_in;
                        break;
                    }
                }
            }
            if cut_groups == CutGroups::Kept {
                run_on(session, &unsorted, &with_qualifiers(""), &all, true, None)?;
                bare = own && !stored;
                takes_in = bare && seen.1;
            }
        }
        // A program sees the order of the groups, and so do the data that stay in memory.
        let mut place = all.clone();
        let stay = !opts.clear && opts.saving.is_some();
        let by_time = time.as_ref().filter(|_| takes_in && !by_vars.is_empty());
        let sorts = !by_vars.is_empty()
            && by_time.is_none()
            && (needs_all || stay || list_reads || time.is_some());
        if let Some(keys) = by_time {
            sort_by_time(session, &mut original, &mut place, keys);
        } else if sorts {
            sort_by_group(
                session,
                &mut original,
                &mut place,
                &kept,
                &by_indices,
                takes_in,
            );
        } else if !by_vars.is_empty() {
            session.inner_sort_of_kept(&kept, &by_vars);
        }
        if sorts || by_time.is_some() {
            series = Series::new(&original);
            for rows in [&mut kept_rows, &mut total_rows] {
                rows.iter_mut().for_each(|row| *row = place[*row]);
                rows.sort_unstable();
            }
            groups = original.group_rows_sorted_with_threads(&by_indices, &kept_rows, threads);
        }
        if by_time.is_some() {
            // The sorts by the group and back leave the data as they are, but not the order of ties
            // in later sorts.
            let in_order = (groups.iter().flatten().copied()).eq(0..kept_rows.len());
            let left_out = usize::from((1..all.len()).contains(&kept_rows.len()));
            let sorts = if in_order { left_out } else { 3 };
            (0..sorts).for_each(|_| session.skip_sort(all.len()));
        }
        let by_columns = by_vars.iter().filter_map(|v| original.variable(v));
        let by_columns: Vec<_> = by_columns.collect();
        if other_periods && takes_in {
            // Sorted data have one group behind the other, wherever missing values stand.
            let unnamed = |rows: &[usize]| by_columns.iter().any(|v| cell_is_missing(v, rows[0]));
            let named = groups.iter().filter(|rows| !unnamed(rows)).flatten();
            let in_order = || {
                kept_rows.last() < Some(&kept_rows.len()) && named.zip(&all).all(|(a, b)| a == b)
            };
            if sorts || in_order() {
                cut_groups = CutGroups::Ranges;
            }
        }
        let selects = matches!(cut_groups, CutGroups::Marked | CutGroups::Ranges);
        let mut run_rows = |session: &mut StataSession, rows: &[usize], sample: Sample| {
            let total = sample == Sample::Total;
            if total && (bare || needs_all) {
                let command = sample_command(&own_qualifiers, total);
                return run_on(session, &unsorted, &command, &all, true, Some(&in_all));
            }
            if sample == Sample::Bare {
                let command = with_qualifiers("");
                return run_on(session, &original, &command, &all, true, Some(rows));
            }
            let cut = series.cut_by(rows) || needs_all;
            if !cut || !selects {
                let sorted = !cut || cut_groups == CutGroups::Kept;
                let command = sample_command("", total);
                return run_on(session, &original, &command, rows, sorted, None);
            }
            let around = if needs_all {
                all.clone()
            } else {
                series.around(rows)
            };
            let mut qualifiers = inside.clone();
            let before = around.partition_point(|row| *row < rows[0]);
            let range = &around[before..before + rows.len()];
            if cut_groups == CutGroups::Ranges && range == rows {
                qualifiers = format!(" in {}/{}", before + 1, before + rows.len());
            }
            let command = sample_command(&qualifiers, total);
            run_on(session, &original, &command, &around, true, Some(rows))
        };

        // Probe on the first group (or full `total_rows` sample when `total` is set) so command
        // validation and `exp_list` resolution succeed even for commands that only converge
        // cleanly within a single group (e.g., `mle_gomp_est` in `estimate_gompertz2`).
        // The run on all of the data above has done this already. Where all groups fail, the full
        // sample decides whether they are missing or `statsby` stops, then the bare command.
        let mut on_all = other_periods;
        if !other_periods {
            let full = std::iter::once((total_rows.as_slice(), Sample::Total));
            let samples = groups.iter().map(|rows| (rows, Sample::Group));
            // The names that no list gives come from all of the data in Stata.
            let is_blanket = |item: &ExpItem| matches!(item, ExpItem::Blanket { .. });
            let unnamed = parsed_items.is_empty() || parsed_items.iter().any(is_blanket);
            let first = full.clone().filter(|_| opts.total || unnamed);
            let last = own.then_some((all.as_slice(), Sample::Bare));
            let mut result = Ok(());
            for (rows, sample) in first.chain(samples).chain(full).chain(last) {
                result = run_rows(session, rows, sample);
                on_all = sample != Sample::Group;
                match &result {
                    Err(error) if !error.ends_repetitions() => {}
                    _ => break,
                }
            }
            result?;
        }

        let mut stats = group_stats(session, &parsed_items, old_model, first_form);
        // A level that the first group lacks may be there in all of the data.
        let full = std::iter::once((total_rows.as_slice(), Sample::Total));
        let samples = groups.iter().map(|rows| (rows, Sample::Group));
        for (rows, sample) in full.chain(samples) {
            if stats.is_ok() || on_all {
                break;
            }
            match run_rows(session, rows, sample) {
                Err(error) if error.ends_repetitions() => return Err(error),
                Err(_) => {}
                Ok(()) => {
                    stats = group_stats(session, &parsed_items, old_model, first_form);
                    on_all = sample == Sample::Total;
                }
            }
        }
        let stats = stats?;

        let total_slots = groups.len() + usize::from(opts.total);
        let mut out_sample_rows: Vec<Option<usize>> = Vec::with_capacity(total_slots);
        let mut out_values: Vec<Option<Vec<f64>>> = Vec::with_capacity(total_slots);

        let mut run_subset = |rows: &[usize], rep_row: Option<usize>| -> Result<(), SessionError> {
            if session.cancel_token().is_cancelled() {
                return Err(SessionError::interrupted());
            }
            let sample = match rep_row {
                Some(_) => Sample::Group,
                None => Sample::Total,
            };
            let res = run_rows(session, rows, sample);
            // The total has missing `by()` values, or those of the first row where it fails.
            out_sample_rows.push(rep_row.or(res.is_err().then_some(place[0])));
            if rep_row.is_none()
                && res.is_ok()
                && by_columns.iter().any(|v| v.storage_type().is_string())
            {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            match res {
                Ok(()) => {
                    let vals: Vec<f64> = evaluate_stats(session, &stats)
                        .into_iter()
                        .map(|v| {
                            if !v.is_finite() {
                                f64::NAN
                            } else if use_double {
                                v
                            } else {
                                f64::from(v as f32)
                            }
                        })
                        .collect();
                    out_values.push(Some(vals));
                }
                Err(err) if err.ends_repetitions() => return Err(err),
                Err(_) => out_values.push(None),
            }
            Ok(())
        };

        // Stata runs `total` first, and groups with an `in` in the order of the data.
        let mut runs: Vec<&[usize]> = groups.iter().collect();
        if opts.total {
            reads_sample.set(reads_sample.get() || keeps_fit && runs.is_empty());
            run_subset(&total_rows, None)?;
        }
        if cut_groups == CutGroups::Ranges {
            runs.sort_by_key(|rows| rows[0]);
        }
        for (i, rows) in runs.iter().enumerate() {
            reads_sample.set(reads_sample.get() || keeps_fit && i + 1 == runs.len());
            run_subset(rows, Some(rows[0]))?;
        }
        let last_worked = matches!(out_values.last(), Some(Some(_)));

        let mut out_ds = StataDataset::new();
        out_ds.set_obs(out_sample_rows.len())?;
        let cmdname = match old {
            true => first_form_title(&command),
            false => canonical_bootstrap_cmdname(split_command_word(&command[start..]).0),
        };
        out_ds.set_dataset_label(Some(format!("statsby: {cmdname}")));

        for name in &by_vars {
            let tmpl = original.variable(name).expect("by var");
            if let Some(vl_name) = &tmpl.value_label_name
                && let Some(vl) = original.value_labels().get(vl_name)
            {
                out_ds.define_value_label(vl_name.clone(), vl.clone());
            }
            let col_var = build_by_column(tmpl, &original, &out_sample_rows);
            out_ds.add_variable(col_var)?;
        }

        let stat_storage = if use_double {
            StataStorageType::Double
        } else {
            StataStorageType::Float
        };
        for (j, stat) in stats.iter().enumerate() {
            let col_vals: Vec<f64> = out_values
                .iter()
                .map(|row| {
                    row.as_ref()
                        .and_then(|vals| vals.get(j).copied())
                        .unwrap_or(f64::NAN)
                })
                .collect();
            let v = StataVariable::with_metadata(
                stat.var.clone(),
                Some(stat_var_label(stat)),
                "",
                None,
                f64_to_column(stat_storage, &col_vals),
            );
            out_ds.add_variable(v)?;
        }
        let keys: Vec<usize> = (0..by_vars.len()).collect();
        if let Some(order) = session.sort_order_of(&out_ds, &keys, 0, out_ds.n_obs(), true) {
            out_ds = out_ds.select_rows(&order)?;
        }

        // Only the file counts as sorted.
        if let Some(save_spec) = &opts.saving {
            out_ds.set_sort_keys(by_vars.clone());
            save_rolling_dataset(session, save_spec, &out_ds)?;
            out_ds.set_sort_keys(Vec::new());
        }
        // The total ran on the data as they were before the sort.
        let moved = (runs.is_empty() && (bare || needs_all)).then_some(place);
        Ok((out_ds, last_worked, moved))
    })();

    let n_groups = groups.len();
    let (out_ds, last_worked, moved) = match run_result {
        Ok(done) => done,
        Err(err) => {
            session.set_dataset(unsorted);
            session.restore_estimation_snapshot(orig_est_snapshot);
            return Err(err);
        }
    };

    let mut last_sample = session.e_sample().map(<[bool]>::to_vec);
    if let (Some(sample), Some(place)) = (&mut last_sample, moved) {
        let before = std::mem::replace(sample, vec![false; place.len()]);
        (place.iter().zip(before)).for_each(|(&row, kept)| sample[row] = kept);
    }
    let stays = !opts.clear && opts.saving.is_some();
    session.set_dataset(if stays { original } else { out_ds });
    session.r_returns_mut().clear();
    let results = session.r_returns_mut();
    results.set_scalar("N_groups", StataScalar::Float(n_groups as f64));
    if !by_vars.is_empty() {
        results.set_macro("by", by_vars.join(" "));
    }
    // The fit of the last group stays. A command that fits nothing leaves the model from before,
    // and the marks of its sample have moved with the rows.
    let keeps_fit = keeps_fit && session.program(name).is_none();
    if keeps_fit && has_fits && last_worked {
        if !session.e_returns().macros.is_empty() {
            session.e_returns_mut().set_macro("cmdline", command);
        }
        session.set_e_sample(last_sample.filter(|_| stays))?;
    } else if has_fits || !keeps_fit || !older_model {
        session.clear_estimation();
    } else {
        session.restore_estimation_snapshot(orig_est_snapshot);
        session.set_e_sample(last_sample.filter(|_| stays))?;
    }
    Ok(())
}
