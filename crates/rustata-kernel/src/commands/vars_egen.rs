//! Variable-level data-preparation commands: `egen` (16 functions), `encode`/`decode`,
//! `destring`/`tostring`, `recode`, `duplicates`, `label`, `order`, `format`, `compress`,
//! `recast`, `tabulate`, and `summarize` with `detail` and/or weights.
//!
//! Every behavior here is pinned by black-box differential execution against Stata/SE 19.5
//! (`crates/rustata-stata-test/tests/data_parity/vars_egen_ts.rs`). Highlights:
//!
//! - `egen` creates `float` results by default (`tag()` is `byte`), honors an explicit type,
//!   `if`/`in`, and `by(varlist)` or a `by`/`bysort` prefix (the `row*()` functions reject `by`
//!   with `_rc = 190`); unknown functions are `_rc = 133`. Observations outside `if`/`in` are
//!   missing (`tag()` gives `0`). `total()`/`sum()` of only missing values is `0` unless
//!   `missing` is given; `group()`/`tag()` skip groups with a missing key unless `missing`.
//! - Percentiles (`summarize, detail`, `egen pctile()`/`median()`) use Stata's
//!   weighted-empirical rule: with `P = W*p/100`, the `p`th percentile is
//!   `(x(i) + x(i+1)) / 2` when the cumulative weight `W(i)` equals `P`, else the first `x(i)`
//!   whose cumulative weight exceeds `P`.
//! - `summarize` with `aweight`s reports `r(N)` as the observation count, `r(sum_w)`/`r(sum)` on
//!   the raw weights, and `r(Var) = sum(w(x - mean)^2) / sum(w) * N / (N - 1)`; `fweight`s
//!   replicate observations. `detail` rejects `pweight`/`iweight` with `_rc = 101`.
//!
//! Functions and options outside the enumerated scope return an explicit `_rc = 199`.

mod concat;
mod modes;
mod rows;
mod sorts;
mod whole;

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use crate::byte_text::text_to_bytes;
use crate::commands::by_group::ByGroup;
use crate::commands::column_numbers::{Lists, Work, in_turn};
use crate::commands::data::required_numeric_type_for_int_promotion;
use crate::commands::data_glue::{
    detail_percentile, interpolated_centile, place_percentiles, select_percentile,
    weighted_percentile,
};
use crate::commands::destring::{Ignored, TextNumbers};
use crate::commands::fisher_exact::{ExactError, exact_p, one_sided_p};
use crate::commands::inspect::{
    CellRow, SummarizeCol, SummaryStyle, SummaryTable, print_detail, resolve_summarize_columns,
};
use crate::commands::stats::reads_results;
use crate::commands::{
    InRange, ParsedOption, RowSelection, eval_row_mask, eval_row_selection, extract_if_in,
    is_confirmed_name, is_valid_stata_varname, parse_options, resolve_varlist,
    resolve_varlist_repeats, split_options, split_quoted_tokens, starts_quote,
    unquote_stata_string,
};
use crate::dataset::types::stata_f64_sort_key;
use crate::dataset::{
    ColumnData, ColumnLevels, FixedStrColumn, FxBuildHasher, MAX_FIXED_STR_WIDTH, MAX_STATA_DOUBLE,
    PackedByte, PackedCol, PackedDouble, PackedFloat, PackedInt, PackedLong, PackedNum, RowGroups,
    StataDataset, StataNum, StataStorageType, StataValue, StataVariable, StrLValue,
    sort_key_row_pairs_with_threads, sort_numbers,
};
use crate::estimation::estimates::with_changed_flag_kept;
use crate::estimation::sample::{
    WeightKind, WeightSpec, extract_weight_clause, refuse_random_sample,
};
use crate::runtime::expr::{
    BoundEvalCtx, BoundNumExpr, ByGroupContext, DenseRows, Expr, FLAT_BLOCK_LEN, eval_expr,
    expr_counts_rows, expr_may_read, parse_expr,
};
use crate::runtime::expr_ext::{
    format_parsed, move_row_captures, parse_display_format, stata_number,
};
use crate::runtime::str_expr::before_nul;
use crate::session::column_summary::compensated_sums;
use crate::session::inner_sorts::Run;
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
    format_stata_number,
};

/// Module path embedded in this module's `_rc = 199` diagnostics.
pub const STUB_MODULE: &str = "commands::vars_egen";

/// Command words (already lowercased, full or abbreviated) routed to [`exec_vars_command`].
#[must_use]
pub fn is_vars_command(cmd_lower: &str) -> bool {
    matches!(
        cmd_lower,
        "egen"
            | "en"
            | "enc"
            | "enco"
            | "encod"
            | "encode"
            | "dec"
            | "deco"
            | "decod"
            | "decode"
            | "destring"
            | "tostring"
            | "recode"
            | "la"
            | "lab"
            | "labe"
            | "label"
            | "duplicates"
            | "ta"
            | "tab"
            | "tabu"
            | "tabul"
            | "tabula"
            | "tabulat"
            | "tabulate"
            | "tab1"
            | "tab2"
            | "tabi"
            | "order"
            | "aorder"
            | "move"
            | "form"
            | "forma"
            | "format"
            | "compress"
            | "recast"
            | "mvdecode"
            | "mvencode"
            | "insobs"
            | "ipolate"
            | "mkspline"
            | "numlabel"
            | "labelbook"
            | "uselabel"
    )
}

/// Execute a variable-level data-preparation command.
pub fn exec_vars_command(
    session: &mut StataSession,
    command: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match command {
        "egen" => exec_egen(session, rest),
        "en" | "enc" | "enco" | "encod" | "encode" => exec_encode(session, rest),
        "dec" | "deco" | "decod" | "decode" => exec_decode(session, rest),
        "destring" => exec_destring(session, rest),
        "tostring" => exec_tostring(session, rest),
        "recode" => exec_recode(session, rest),
        "la" | "lab" | "labe" | "label" => exec_label(session, rest),
        "duplicates" => exec_duplicates(session, rest),
        "ta" | "tab" | "tabu" | "tabul" | "tabula" | "tabulat" | "tabulate" => {
            exec_tabulate(session, rest)
        }
        "tab1" => exec_tab1(session, rest),
        "tab2" => exec_tab2(session, rest),
        "tabi" => exec_tabi(session, rest),
        "order" => exec_order(session, rest),
        "aorder" => exec_aorder(session, rest),
        "move" => exec_move(session, rest),
        "form" | "forma" | "format" => exec_format(session, rest),
        "compress" => exec_compress(session, rest),
        "recast" => exec_recast(session, rest),
        "mvdecode" => exec_mvdecode(session, rest),
        "mvencode" => exec_mvencode(session, rest),
        "insobs" => exec_insobs(session, rest),
        "ipolate" => exec_ipolate(session, rest),
        "mkspline" => exec_mkspline(session, rest),
        "numlabel" => exec_numlabel(session, rest),
        "labelbook" => exec_labelbook(session, rest),
        "uselabel" => exec_uselabel(session, rest),
        _ => Err(SessionError::not_implemented(format!(
            "{command} ({STUB_MODULE}::exec_vars_command)"
        ))),
    }
}

// =============================================================================================
// Shared helpers
// =============================================================================================

const MISSING: StataNum = StataNum::Missing(StataMissing::Dot);

fn opt_matches(name: &str, full: &str, min_len: usize) -> bool {
    name.len() >= min_len && full.starts_with(name)
}

pub(crate) fn value_is_missing(v: &StataValue) -> bool {
    match v {
        StataValue::Numeric(n) => n.is_missing(),
        other => other.as_bytes_if_string().is_some_and(<[u8]>::is_empty),
    }
}

fn value_text(v: &StataValue) -> String {
    match v.as_bytes_if_string() {
        Some(b) => String::from_utf8_lossy(b).into_owned(),
        None => String::new(),
    }
}

/// Evaluate `exp` on every row selected by `mask` (or all rows when `mask` is `None`).
fn eval_numeric_exp_opt(
    session: &StataSession,
    exp: &str,
    mask: Option<&[bool]>,
) -> Result<Vec<StataNum>, SessionError> {
    let ast = parse_expr(exp)?;
    let n_obs = session.dataset().n_obs();
    let len = mask.map_or(n_obs, <[bool]>::len);
    if let Some(bound) = crate::runtime::expr::BoundNumExpr::compile(&ast, session, None, true) {
        let has_rng = bound.has_rng();
        if !has_rng {
            let ctx = BoundEvalCtx::from_session(session);
            return Ok(bound.eval_pure_vec(&ctx, mask, session.processors()));
        }
        let out = session.with_dataset_ref_and_rng_mut(|ds, rng, by_ctx| {
            let ctx = crate::runtime::expr::BoundEvalCtx {
                cols: crate::runtime::expr::ColumnView::All(ds.variables()),
                n_obs,
                by_ctx,
                e_sample: ds.live_sample(),
            };
            let mut out = vec![MISSING; len];
            match mask {
                Some(mask) => {
                    for (row, &on) in mask.iter().enumerate() {
                        if on {
                            out[row] = bound.eval_with_rng(&ctx, rng, row);
                        }
                    }
                }
                None => {
                    for (row, dst) in out.iter_mut().enumerate() {
                        *dst = bound.eval_with_rng(&ctx, rng, row);
                    }
                }
            }
            out
        });
        return Ok(out);
    }
    let mut out = Vec::with_capacity(len);
    let mut any_on = false;
    for row in 0..len {
        if mask.is_some_and(|m| !m[row]) {
            out.push(MISSING);
            continue;
        }
        any_on = true;
        let v = eval_expr(&ast, session, Some(row))?;
        if v.is_string() {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
        out.push(v.as_num()?);
    }
    if !any_on && len > 0 {
        // Still type-check the expression (Stata evaluates it even when no row is selected).
        let probe = session.without_drawing(|| eval_expr(&ast, session, Some(0)))?;
        if probe.is_string() {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
    }
    Ok(out)
}

/// The values of `exp` in `rows` alone, or `None` if other rows matter to them: `exp` draws random
/// numbers, or has to be evaluated row by row and may fail in one of them.
fn numeric_exp_in_rows(session: &StataSession, exp: &str, rows: &[usize]) -> Option<Vec<StataNum>> {
    let ast = parse_expr(exp).ok()?;
    let bound = BoundNumExpr::compile(&ast, session, None, true)?;
    if bound.has_rng() {
        return None;
    }
    if let BoundNumExpr::Const(value) = bound {
        return Some(vec![value; rows.len()]);
    }
    let ctx = BoundEvalCtx::from_session(session);
    let columns = bound.prepare_cols(&ctx);
    let mut block = [0.0; FLAT_BLOCK_LEN];
    let mut values = Vec::with_capacity(rows.len());
    for rows in rows.chunks(FLAT_BLOCK_LEN) {
        let block = &mut block[..rows.len()];
        bound.eval_rows_packed_prepared(&columns, &ctx, rows, block);
        let block = block.iter().map(|&raw| PackedDouble::from_raw(raw));
        values.extend(block.map(PackedDouble::to_stata_num));
    }
    Some(values)
}

/// Evaluate `exp` on every row selected by `mask` (unselected rows are missing).
fn eval_numeric_exp(
    session: &StataSession,
    exp: &str,
    mask: &[bool],
) -> Result<Vec<StataNum>, SessionError> {
    eval_numeric_exp_opt(session, exp, Some(mask))
}

/// The values that `f`, which evaluates `expr`, gives for the data as `by by_vars:` sees them:
/// sorted by group, with the rows of a group in the order `sort` gives them. `f` gets the row of the
/// data that stands in each row (`None`: the data are sorted already); its values are returned in
/// the order of the data.
fn within_groups<T: Copy>(
    session: &mut StataSession,
    by_vars: &[String],
    expr: &Expr,
    f: impl FnOnce(&StataSession, Option<&[usize]>) -> Result<Vec<T>, SessionError>,
) -> Result<Vec<T>, SessionError> {
    let threads = session.processors();
    let data = session.dataset();
    let keys: Vec<usize> = by_vars
        .iter()
        .filter_map(|name| data.variable_index(name))
        .collect();
    // The caller counts the sort, see `sorts::count_egen_sorts`.
    let rows = data.n_obs();
    let order = session.without_sort_numbers(|session| session.sort_order(&keys, 0, rows, false));
    let unsorted = match &order {
        Some(order) => {
            let mut sorted = session.dataset().clone();
            // `tin()` reads the time variable without naming it.
            let settings = [sorted.ts_panel(), sorted.ts_var()];
            let unread: Vec<String> = sorted
                .variables()
                .iter()
                .map(|var| &var.name)
                .filter(|&name| !by_vars.contains(name) && !settings.contains(&Some(name.as_str())))
                .filter(|name| !expr_may_read(expr, name))
                .cloned()
                .collect();
            sorted.remove_variables(&unread)?;
            sorted.clear_stored_samples();
            sorted.permute_rows_unchecked_with_threads(order, threads);
            move_row_captures(session, order.iter().copied().zip(0..));
            Some(std::mem::replace(session.dataset_mut(), sorted))
        }
        None => None,
    };
    let values = ByGroupContext::from_contiguous_keys(session, by_vars).and_then(|context| {
        let previous = session.set_by_group_context(Some(context));
        // It names rows of the data in their own order.
        let restriction = session.set_row_restriction(None);
        let values = f(session, order.as_deref());
        session.set_row_restriction(restriction);
        session.set_by_group_context(previous);
        values
    });
    if let Some(unsorted) = unsorted {
        *session.dataset_mut() = unsorted;
    }
    if let Some(order) = &order {
        move_row_captures(session, (0..).zip(order.iter().copied()));
    }
    let mut values = values?;
    if let Some(order) = order {
        let sorted = values.clone();
        for (value, row) in sorted.into_iter().zip(order) {
            values[row] = value;
        }
    }
    Ok(values)
}

/// `source` as an expression, if it counts rows, see [`expr_counts_rows`].
fn row_counting_expr(source: &str) -> Option<Expr> {
    parse_expr(source).ok().filter(expr_counts_rows)
}

/// Group index per row for `by_vars` (rows with identical values share an index; indices are
/// assigned in sorted key order). Returns a single group when `by_vars` is empty.
pub(crate) fn group_index(
    ds: &StataDataset,
    by_vars: &[String],
    threads: usize,
) -> Result<(Vec<usize>, usize), SessionError> {
    let n = ds.n_obs();
    if by_vars.is_empty() {
        return Ok((vec![0; n], usize::from(n > 0)));
    }
    let groups = ds.group_all_rows_sorted_with_threads(&indices_of(ds, by_vars)?, threads);
    let n_groups = groups.len();
    let mut ids = vec![0usize; n];
    for (g_idx, group) in groups.iter().enumerate() {
        for &row in group {
            ids[row] = g_idx;
        }
    }
    Ok((ids, n_groups))
}

/// [`group_index`] for `rows` alone, which rise.
fn group_index_in_rows(
    ds: &StataDataset,
    by_vars: &[String],
    rows: &[usize],
    threads: usize,
) -> Result<(Vec<usize>, usize), SessionError> {
    let mut ids = vec![0; rows.len()];
    if by_vars.is_empty() {
        return Ok((ids, usize::from(!rows.is_empty())));
    }
    let groups = ds.group_rows_sorted_with_threads(&indices_of(ds, by_vars)?, rows, threads);
    for (number, group) in groups.iter().enumerate() {
        for row in group {
            ids[rows.binary_search(row).expect("a row of the list")] = number;
        }
    }
    Ok((ids, groups.len()))
}

/// The positions of the variables `names`.
fn indices_of(ds: &StataDataset, names: &[String]) -> Result<Vec<usize>, SessionError> {
    let index = |name: &String| {
        ds.variable_index(name)
            .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
    };
    names.iter().map(index).collect()
}

/// Parse `[type] newvar` from the left side of an assignment.
fn parse_typed_newvar(lhs: &str) -> Result<(Option<StataStorageType>, String), SessionError> {
    let tokens: Vec<&str> = lhs.split_whitespace().collect();
    let (ty, name) = match tokens.as_slice() {
        [name] => (None, *name),
        [ty, name] => {
            let parsed = StataStorageType::parse(ty)
                .ok_or_else(|| SessionError::syntax(format!("invalid storage type {ty:?}")))?;
            (Some(parsed), *name)
        }
        _ => return Err(SessionError::syntax("expected `[type] newvar`")),
    };
    if !is_valid_stata_varname(name) {
        return Err(SessionError::runtime(198, format!("{name} invalid name")));
    }
    Ok((ty, name.to_string()))
}

fn ensure_new_var(ds: &StataDataset, name: &str) -> Result<(), SessionError> {
    if ds.variable_index(name).is_some() {
        return Err(SessionError::runtime(
            110,
            format!("variable {name} already defined"),
        ));
    }
    Ok(())
}

/// Build a numeric column of `storage` from `values`.
pub(crate) fn numeric_column(
    storage: StataStorageType,
    values: &[StataNum],
) -> Result<ColumnData, SessionError> {
    fn cells<P: PackedNum>(values: &[StataNum]) -> PackedCol<P> {
        let cells = values.iter().map(|&value| P::from_stata_num(value));
        cells.collect::<Vec<P>>().into()
    }
    Ok(match storage {
        StataStorageType::Byte => ColumnData::Byte(cells(values)),
        StataStorageType::Int => ColumnData::Int(cells(values)),
        StataStorageType::Long => ColumnData::Long(cells(values)),
        StataStorageType::Float => ColumnData::Float(cells(values)),
        StataStorageType::Double => ColumnData::Double(cells(values)),
        StataStorageType::Str(_) | StataStorageType::StrL => {
            if !values.is_empty() {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            ColumnData::empty_of_type(storage, 0)
        }
    })
}

/// A numeric column of `n_obs` rows with `values` in `rows` and `.` in all others.
fn numeric_column_in_rows(
    storage: StataStorageType,
    n_obs: usize,
    rows: &[usize],
    values: &[StataNum],
) -> Result<ColumnData, SessionError> {
    let mut col = ColumnData::empty_of_type(storage, n_obs);
    for (&row, value) in rows.iter().zip(values) {
        col.set_value(row, StataValue::Numeric(*value))?;
    }
    Ok(col)
}

/// Smallest Stata integer type (`byte`/`int`/`long`) holding every finite value, or `None`
/// when a value is non-integer or out of `long` range.
pub(crate) fn smallest_integer_type(values: &[StataNum]) -> Option<StataStorageType> {
    let mut ty = StataStorageType::Byte;
    for v in values {
        let StataNum::Finite(x) = *v else {
            continue;
        };
        if x.fract() != 0.0 {
            return None;
        }
        let needed = if (-127.0..=100.0).contains(&x) {
            StataStorageType::Byte
        } else if (-32_767.0..=32_740.0).contains(&x) {
            StataStorageType::Int
        } else if (-2_147_483_647.0..=2_147_483_620.0).contains(&x) {
            StataStorageType::Long
        } else {
            return None;
        };
        if type_rank(needed) > type_rank(ty) {
            ty = needed;
        }
    }
    Some(ty)
}

fn type_rank(ty: StataStorageType) -> u8 {
    match ty {
        StataStorageType::Byte => 0,
        StataStorageType::Int => 1,
        StataStorageType::Long => 2,
        StataStorageType::Float => 3,
        StataStorageType::Double => 4,
        _ => 5,
    }
}

pub(crate) fn add_numeric_var(
    session: &mut StataSession,
    name: &str,
    storage: StataStorageType,
    values: &[StataNum],
    label: Option<String>,
) -> Result<(), SessionError> {
    let col = numeric_column(storage, values)?;
    let mut var = StataVariable::new(name, col);
    var.label = label.filter(|l| !l.is_empty());
    session.dataset_mut().add_variable(var)
}

/// Like [`add_numeric_var`], for the functions whose values replace a variable of the requested
/// type: values that do not fit promote the type but keep the requested type's display format.
fn add_promoted_var(
    session: &mut StataSession,
    name: &str,
    storage: StataStorageType,
    values: &[StataNum],
    label: Option<String>,
) -> Result<(), SessionError> {
    let col = numeric_column(promoted_in_place(storage, values), values)?;
    add_promoted_column(session, name, storage, col, label)
}

fn add_promoted_column(
    session: &mut StataSession,
    name: &str,
    storage: StataStorageType,
    col: ColumnData,
    label: Option<String>,
) -> Result<(), SessionError> {
    let mut var = StataVariable::new(name, col);
    var.display_format = storage.default_format();
    var.label = label.filter(|l| !l.is_empty());
    session.dataset_mut().add_variable(var)
}

/// Label the variable `name` with `text`. Black-box Stata 19.5: a text of more than 80 characters
/// becomes a note, and the label is `see notes`, after `vars` when both fit.
fn label_or_note(
    session: &mut StataSession,
    name: &str,
    text: String,
    vars: &str,
) -> Result<(), SessionError> {
    let ds = session.dataset_mut();
    let fits = |label: &String| label.chars().count() <= 80;
    let label = if fits(&text) {
        text
    } else {
        ds.set_characteristic(name, "note0", "1");
        ds.set_characteristic(name, "note1", text);
        Some(format!("{vars}: see notes"))
            .filter(|label| !vars.is_empty() && fits(label))
            .unwrap_or_else(|| "see notes".to_string())
    };
    ds.set_variable_label(name, Some(label))
}

fn report_missing_count(session: &mut StataSession, n: usize) {
    if n > 0 {
        session.write_output_line(&format!(
            "({n} missing value{} generated)",
            if n == 1 { "" } else { "s" }
        ));
    }
}

fn report_missing_generated(session: &mut StataSession, values: &[StataNum]) {
    let n = values.iter().filter(|v| v.is_missing()).count();
    report_missing_count(session, n);
}

/// Unweighted percentile of ascending `sorted` values.
fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    (!sorted.is_empty()).then(|| detail_percentile(sorted, p))
}

fn scalar_or_missing(v: Option<f64>) -> StataScalar {
    match v {
        Some(x) if x.is_finite() => StataScalar::from_f64(x),
        _ => StataScalar::Missing(StataMissing::Dot),
    }
}

// =============================================================================================
// egen
// =============================================================================================

/// Parsed `egen` invocation.
struct EgenCall {
    storage: Option<StataStorageType>,
    newvar: String,
    func: String,
    args: String,
    if_expr: Option<String>,
    in_range_raw: Option<String>,
    has_in: bool,
    all_selected: bool,
    mask: Vec<bool>,
    /// The `in` range alone (`None` when no `in` clause was given, meaning every row).
    in_mask: Option<Vec<bool>>,
    /// The rows of `mask`, if they are few and the function can do with these alone.
    few_rows: Option<Vec<usize>>,
    by_vars: Vec<String>,
    by_from_option: bool,
    opts: Vec<ParsedOption>,
    /// The argument expression evaluated over the sample, computed once and shared by the
    /// generated variable and the `r()` results (a stochastic argument such as `runiform()`
    /// must draw exactly once per selected observation, as in Stata).
    values: std::cell::RefCell<Option<Vec<StataNum>>>,
    /// The same in `few_rows` alone.
    few_values: std::cell::RefCell<Option<Vec<StataNum>>>,
    /// What a function without groups has read instead of these.
    whole: std::cell::OnceCell<whole::Whole>,
}

/// What [`EgenCall::sample`] finds.
struct Sample<'a> {
    /// The rows of the lists below, `None` for all.
    rows: Option<&'a [usize]>,
    values: Vec<StataNum>,
    /// The number of the group of each row.
    ids: Vec<usize>,
    n_groups: usize,
}

impl EgenCall {
    /// `few_rows` and [`Self::values`] in them, or `None` if all rows have to be gone through.
    fn few_values(&self, session: &StataSession) -> Option<(&[usize], Vec<StataNum>)> {
        let rows = self.few_rows.as_deref()?;
        if self.values.borrow().is_some() {
            return None;
        }
        if let Some(values) = self.few_values.borrow().as_ref() {
            return Some((rows, values.clone()));
        }
        let values = numeric_exp_in_rows(session, &self.args, rows)?;
        // Like `values`, for `post_egen_returns`.
        if self.by_vars.is_empty() {
            *self.few_values.borrow_mut() = Some(values.clone());
        }
        Some((rows, values))
    }

    /// The argument expression over the sample (evaluated on first use only), missing outside
    /// it.
    ///
    /// Black-box Stata 19.5 (seed 666, 18 observations): `total/sum/mean/sd/min/max/count`
    /// evaluate the expression for every observation of the `in` range (all observations
    /// without `in`), whatever the `if` condition (`egen m = mean(runiform()) if g == 1` draws
    /// 18 times, `in 4/9` draws 6, `if g == 1 in 4/12` draws 9), while `median()` and
    /// `pctile()` evaluate it only on the observations satisfying both `if` and `in`.
    fn values(&self, session: &StataSession) -> Result<Vec<StataNum>, SessionError> {
        if let Some(values) = self.values.borrow().as_ref() {
            return Ok(values.clone());
        }
        let draw_mask: Option<&[bool]> = if matches!(self.func.as_str(), "median" | "pctile") {
            (!self.all_selected).then_some(self.mask.as_slice())
        } else {
            self.in_mask.as_deref()
        };
        let mut values = eval_numeric_exp_opt(session, &self.args, draw_mask)?;
        self.only_selected(&mut values);
        // Only cache a clone when `post_egen_returns` will actually read `self.values` again
        // (ungrouped stat functions); grouped calls discard `r()` immediately.
        if self.by_vars.is_empty() {
            *self.values.borrow_mut() = Some(values.clone());
        }
        Ok(values)
    }

    /// The argument and the group of each row: in `few_rows` alone, or else in all rows with the
    /// values of `all`, which are missing outside the sample.
    fn sample(
        &self,
        session: &StataSession,
        all: impl FnOnce(&Self) -> Result<Vec<StataNum>, SessionError>,
    ) -> Result<Sample<'_>, SessionError> {
        let (data, threads) = (session.dataset(), session.processors());
        if let Some((rows, values)) = self.few_values(session) {
            let (ids, n_groups) = group_index_in_rows(data, &self.by_vars, rows, threads)?;
            return Ok(Sample {
                rows: Some(rows),
                values,
                ids,
                n_groups,
            });
        }
        let values = all(self)?;
        let (ids, n_groups) = group_index(data, &self.by_vars, threads)?;
        Ok(Sample {
            rows: None,
            values,
            ids,
            n_groups,
        })
    }

    /// The new column from the `values` for the rows of a [`Sample`].
    fn column(
        &self,
        rows: Option<&[usize]>,
        storage: StataStorageType,
        values: &[StataNum],
    ) -> Result<ColumnData, SessionError> {
        match rows {
            Some(rows) => numeric_column_in_rows(storage, self.mask.len(), rows, values),
            None => numeric_column(storage, values),
        }
    }

    fn only_selected(&self, values: &mut [StataNum]) {
        if !self.all_selected {
            for (value, &on) in values.iter_mut().zip(&self.mask) {
                if !on {
                    *value = MISSING;
                }
            }
        }
    }

    /// Black-box Stata 19.5: `_n`, `_N`, `x[_n-1]` and `sum()` in the argument count the rows of
    /// the group in these functions (`by id: egen base = total(y * (_n == 1))`), and those of the
    /// dataset in `median()`, `pctile()` and `rank()`.
    fn evaluate_within_groups(&self, session: &mut StataSession) -> Result<(), SessionError> {
        let in_groups = matches!(
            self.func.as_str(),
            "total" | "sum" | "mean" | "sd" | "min" | "max" | "count" | "std" | "pc"
        );
        if self.by_vars.is_empty() || !in_groups {
            return Ok(());
        }
        let Some(expr) = row_counting_expr(&self.args) else {
            return Ok(());
        };
        let mut values = within_groups(session, &self.by_vars, &expr, |session, order| {
            // `sum()` leaves out the rows that are not selected in these two only.
            let selected = matches!(self.func.as_str(), "min" | "max").then(|| match order {
                Some(order) => order.iter().map(|&row| self.mask[row]).collect(),
                None => self.mask.clone(),
            });
            eval_numeric_exp_opt(session, &self.args, selected.as_deref())
        })?;
        self.only_selected(&mut values);
        *self.values.borrow_mut() = Some(values);
        Ok(())
    }

    fn flag(&self, full: &str, min_len: usize) -> bool {
        self.opts
            .iter()
            .any(|o| opt_matches(&o.name, full, min_len))
    }

    fn arg(&self, full: &str, min_len: usize) -> Option<&str> {
        self.opts
            .iter()
            .find(|o| opt_matches(&o.name, full, min_len))
            .and_then(|o| o.arg.as_deref())
    }
}

/// Execute `egen [type] newvar = fcn(arguments) [if] [in] [, options]`.
fn exec_egen(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    let Some(eq) = main.find('=') else {
        return Err(SessionError::syntax("egen requires `newvar = fcn()`"));
    };
    let (storage, newvar) = parse_typed_newvar(&main[..eq])?;
    let rhs = main[eq + 1..].trim();
    let (call, if_expr, in_range) = extract_if_in(rhs)?;
    let call = call.trim();
    let Some(open) = call.find('(') else {
        return Err(SessionError::syntax("egen requires fcn(arguments)"));
    };
    if !call.ends_with(')') {
        return Err(SessionError::syntax("egen requires fcn(arguments)"));
    }
    // Black-box Stata 19.5: function names are case-sensitive (`MEAN(x)` is r(133)).
    let func = call[..open].trim().to_string();
    // Pre-Stata 9 names (still accepted by Stata 19.5; `neqany()` counts like `anycount()`).
    let func = match func.as_str() {
        "eqany" => "anymatch".to_string(),
        "neqany" => "anycount".to_string(),
        "rmiss" => "rowmiss".to_string(),
        "robs" => "rownonmiss".to_string(),
        "rmean" => "rowmean".to_string(),
        "rsum" => "rowtotal".to_string(),
        "rmin" => "rowmin".to_string(),
        "rmax" => "rowmax".to_string(),
        "rsd" => "rowsd".to_string(),
        "rfirst" => "rowfirst".to_string(),
        "rlast" => "rowlast".to_string(),
        _ => func,
    };
    let mut args = call[open + 1..call.len() - 1].trim().to_string();
    ensure_new_var(session.dataset(), &newvar)?;

    let mut by_vars = Vec::new();
    let mut by_from_option = false;
    let mut kept_opts = Vec::new();
    for opt in opts {
        if opt.name == "by" {
            let raw = opt.arg.clone().unwrap_or_default();
            // An empty `by()` (e.g. `by(`by')` with an empty macro) is the same as no by().
            if raw.trim().is_empty() {
                continue;
            }
            by_vars = resolve_varlist(session.dataset(), &raw, false)?;
            by_from_option = true;
        } else {
            kept_opts.push(opt);
        }
    }
    if let Some(ctx) = session.by_group_context() {
        if by_from_option {
            return Err(SessionError::runtime(
                190,
                "by() may not be combined with by:",
            ));
        }
        by_vars = ctx.by_vars().to_vec();
    }
    let kept_opts = normalize_egen_options(&func, kept_opts)?;
    if !by_vars.is_empty() && matches!(func.as_str(), "tag" | "group" | "diff" | "ends") {
        return Err(SessionError::runtime(
            190,
            format!("egen ... {func}() may not be combined with by"),
        ));
    }
    if func == "count" && egen_argument_is_string(session, &args) {
        args = format!("cond(({args}) != \"\", 1, .)");
    }
    let before = session.rng_state();
    // Black-box Stata 19.5: under a `by:` prefix and with `by()`, `_n`/`_N` in the `if` qualifier
    // evaluate within each by-group (e.g. `bysort g: egen s = seq() if _n != 3`). With `in`, which
    // only `by()` allows, they count the rows of the dataset.
    let counting = if_expr
        .as_deref()
        .filter(|_| by_from_option && in_range.is_none())
        .and_then(row_counting_expr);
    let selection = match counting {
        Some(expr) => {
            let holds = within_groups(session, &by_vars, &expr, |session, _| {
                eval_row_mask(session, if_expr.as_deref(), None)
            })?;
            let mut mask = eval_row_mask(session, None, None)?;
            for (on, holds) in mask.iter_mut().zip(holds) {
                *on &= holds;
            }
            RowSelection::Mask(mask)
        }
        None => eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?,
    };
    // These draw random numbers in `if` once. Others compute from one sample and fill another, and
    // with groups the data are sorted first (black-box).
    let once = [
        "median",
        "pctile",
        "rank",
        "mode",
        "tag",
        "group",
        "cut",
        "seq",
        "rowmean",
        "rowmin",
        "rowmax",
        "rowmedian",
        "rowpctile",
        "anycount",
        "anymatch",
        "anyvalue",
    ];
    if !by_vars.is_empty() || !once.contains(&func.as_str()) {
        refuse_random_sample(session, &before, &format!("egen, {func}()"))?;
    }
    let saved_ctx = session.set_by_group_context(None);
    let in_mask = if in_range.is_some() {
        eval_row_mask(session, None, in_range.as_ref()).map(Some)
    } else {
        Ok(None)
    };
    session.set_by_group_context(saved_ctx);
    let in_mask = in_mask?;
    let n_obs = session.dataset().n_obs();
    let reads_its_rows_only = matches!(
        func.as_str(),
        "total"
            | "sum"
            | "mean"
            | "sd"
            | "min"
            | "max"
            | "count"
            | "median"
            | "pctile"
            | "rank"
            | "std"
    ) && storage.is_none_or(|storage| !storage.is_string());
    if n_obs == 0 && (reads_its_rows_only || matches!(func.as_str(), "mode" | "pc")) {
        // Black-box Stata 19.5: the argument is read without any observation, too. There are no
        // groups then, and most functions end without their variable.
        let argument = parse_expr(&args)?;
        let value = crate::commands::data::probe_expr_side_effect_free(session, &argument, None)?;
        if func != "mode" {
            value.as_num()?;
            if !by_vars.is_empty() {
                return Err(SessionError::runtime(
                    111,
                    format!("variable {newvar} not found"),
                ));
            }
        }
    }
    let few_rows = selection.few_rows(n_obs).filter(|_| reads_its_rows_only);
    let mask = match selection {
        RowSelection::Mask(mask) => mask,
        other => other.to_mask(n_obs),
    };
    // Derive `all_selected` from the resolved mask so active session row restrictions are always
    // honored alongside `if` and `in`.
    let all_selected = mask.iter().all(|&m| m);

    let in_range_raw = in_range.as_ref().map(|r| {
        let fmt_b = |b: crate::commands::InBound| match b {
            crate::commands::InBound::First => "f".to_string(),
            crate::commands::InBound::Last => "l".to_string(),
            crate::commands::InBound::Index(i) => i.to_string(),
        };
        if r.start == r.end {
            fmt_b(r.start)
        } else {
            format!("{}/{}", fmt_b(r.start), fmt_b(r.end))
        }
    });
    let call = EgenCall {
        storage,
        newvar,
        func,
        args,
        if_expr,
        in_range_raw,
        has_in: in_range.is_some(),
        all_selected,
        mask,
        in_mask,
        few_rows,
        by_vars,
        by_from_option,
        opts: kept_opts,
        values: std::cell::RefCell::new(None),
        few_values: std::cell::RefCell::new(None),
        whole: std::cell::OnceCell::new(),
    };
    let saved_ctx = session.set_by_group_context(None);
    let result = call
        .evaluate_within_groups(session)
        .and_then(|()| run_egen(session, &call));
    session.set_by_group_context(saved_ctx);
    let ran_ado = result?;
    if ran_ado {
        return Ok(());
    }
    sorts::count_egen_sorts(session, &call);
    post_egen_returns(session, &call)
}

/// The options each `egen` function takes: `(name, shortest abbreviation, takes an argument)`.
/// `None` for functions that read their options themselves.
fn egen_function_options(func: &str) -> Option<&'static [(&'static str, usize, bool)]> {
    Some(match func {
        "total" | "sum" | "rowtotal" | "tag" => &[("missing", 1, false)],
        "min" | "max" => &[("missing", 4, false)],
        "mean" | "sd" | "count" | "rowmean" | "rowsd" | "rowmax" | "rowmin" | "rowfirst"
        | "rowlast" | "rowmedian" | "rowmiss" => &[],
        "rownonmiss" => &[("strok", 1, false)],
        "rowpctile" => &[("p", 1, true)],
        "pctile" => &[("p", 1, true), ("autotype", 8, false)],
        "median" => &[("autotype", 8, false)],
        "rank" => &[
            ("field", 1, false),
            ("track", 1, false),
            ("unique", 1, false),
        ],
        "std" => &[("mean", 1, true), ("sd", 1, true), ("std", 2, true)],
        "anycount" | "anymatch" | "anyvalue" => &[("values", 1, true)],
        "cut" => &[
            ("at", 2, true),
            ("group", 1, true),
            ("icodes", 2, false),
            ("label", 1, false),
        ],
        "group" => &[
            ("missing", 1, false),
            ("label", 1, false),
            ("label", 1, true),
            ("autotype", 8, false),
            ("lname", 2, true),
            ("truncate", 1, true),
        ],
        "concat" => &[
            ("decode", 1, false),
            ("format", 1, true),
            ("maxlength", 4, true),
            ("punct", 1, true),
        ],
        "mode" => &[
            ("minmode", 3, false),
            ("maxmode", 3, false),
            ("missing", 4, false),
            ("nummode", 1, true),
        ],
        "seq" => &[("from", 1, true), ("to", 1, true), ("block", 1, true)],
        _ => return None,
    })
}

/// Check the options of `func` and give them their full names. Option names are case-sensitive,
/// may be given once, and a flag may be negated with `no`.
fn normalize_egen_options(
    func: &str,
    opts: Vec<ParsedOption>,
) -> Result<Vec<ParsedOption>, SessionError> {
    let Some(table) = egen_function_options(func) else {
        return Ok(opts);
    };
    let mut out: Vec<ParsedOption> = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for mut opt in opts {
        let find = |name: &str, takes_arg: bool| {
            let mut matching = table.iter().filter(|(_, _, arg)| *arg == takes_arg);
            matching.find(|(full, min, _)| opt_matches(name, full, *min))
        };
        let given = find(&opt.raw_name, opt.arg.is_some());
        let negated = opt.raw_name.strip_prefix("no");
        let negated = negated.filter(|_| given.is_none() && opt.arg.is_none());
        let full = match given.or_else(|| find(negated?, false)) {
            Some((full, ..)) if !seen.contains(full) => *full,
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed",
                    opt.name
                )));
            }
        };
        seen.push(full);
        if given.is_some() {
            opt.name = full.to_string();
            out.push(opt);
        }
    }
    Ok(out)
}

/// Whether the `egen` argument is a string expression.
fn egen_argument_is_string(session: &StataSession, args: &str) -> bool {
    let row = (session.dataset().n_obs() > 0).then_some(0);
    parse_expr(args)
        .and_then(|ast| crate::commands::data::probe_expr_side_effect_free(session, &ast, row))
        .is_ok_and(|value| value.is_string())
}

/// The `r()` results `egen` leaves behind (black-box verified against StataNow/SE 19.5):
///
/// - `group()`, and a by-group `total/sum/mean/min/max/count/sd/std/median/pctile`: `r()` holds
///   no scalars;
/// - `total/sum/mean/min/max` (no by-group): `summarize, meanonly` of the argument over the
///   sample (`N sum_w sum`, plus `mean min max` when `N > 0`);
/// - `sd`, `std`: the full `summarize` set (`N sum_w mean Var sd min max sum`);
/// - `count`: `r(N)`, the nonmissing count; `median` / `pctile`: `r(r1)`, the statistic;
/// - `min` / `max` with `missing`: nothing;
/// - every other implemented function: `r(N)`, the number of missing values generated.
fn post_egen_returns(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    let grouped = !call.by_vars.is_empty();
    let func = call.func.as_str();
    let is_stat = matches!(
        func,
        "total" | "sum" | "mean" | "min" | "max" | "count" | "sd" | "std" | "median" | "pctile"
    );
    let autotyped = call.flag("autotype", 8);
    if (func == "group" && !autotyped)
        || (matches!(func, "min" | "max") && call.flag("missing", 7))
        || (is_stat && grouped)
    {
        session.r_returns_mut().clear();
        return Ok(());
    }
    if !is_stat {
        let new_variable = session.dataset().variable(&call.newvar);
        let missing = new_variable.map_or(0, |v| v.data().count_missing());
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("N", StataScalar::from_f64(missing as f64));
        return Ok(());
    }
    let xs: std::borrow::Cow<'_, [f64]> = match (call.whole.get(), call.few_values(session)) {
        (Some(whole), _) => (&whole.numbers).into(),
        (None, Some((_, values))) => {
            let numbers = values.into_iter().filter_map(StataNum::finite);
            numbers.collect::<Vec<_>>().into()
        }
        (None, None) => {
            let values = call.values(session)?;
            let selected = values.iter().zip(&call.mask).filter(|(_, on)| **on);
            let numbers = selected.filter_map(|(value, _)| value.finite());
            numbers.collect::<Vec<_>>().into()
        }
    };
    let n = xs.len() as f64;
    let nothing: f64 = std::iter::empty::<f64>().sum();
    let none = (nothing, f64::INFINITY, f64::NEG_INFINITY);
    let (sum, min, max) = match func {
        "count" | "median" | "pctile" => none,
        _ => xs.iter().fold(none, |(sum, min, max), &x| {
            (sum + x, f64::min(min, x), f64::max(max, x))
        }),
    };
    let mean = sum / n;
    let [min, max] = [min, max].map(|end| Some(end).filter(|_| !xs.is_empty()));
    let num = |x: Option<f64>| {
        x.map_or(
            StataScalar::Missing(StataMissing::Dot),
            StataScalar::from_f64,
        )
    };
    let r = session.r_returns_mut();
    r.clear();
    match func {
        "count" => r.set_scalar("N", StataScalar::from_f64(n)),
        "median" | "pctile" => {
            let p = if func == "median" {
                50.0
            } else {
                call.arg("p", 1)
                    .and_then(|raw| raw.trim().parse::<f64>().ok())
                    .unwrap_or(50.0)
            };
            let percentile = (!xs.is_empty()).then(|| select_percentile(&mut xs.into_owned(), p));
            r.set_scalar("r1", num(percentile));
        }
        "sd" | "std" if !xs.is_empty() => {
            let var = (xs.len() >= 2)
                .then(|| xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0));
            r.set_scalar("N", StataScalar::from_f64(n));
            r.set_scalar("sum_w", StataScalar::from_f64(n));
            r.set_scalar("mean", StataScalar::from_f64(mean));
            r.set_scalar("Var", num(var));
            r.set_scalar("sd", num(var.map(f64::sqrt)));
            r.set_scalar("min", num(min));
            r.set_scalar("max", num(max));
            r.set_scalar("sum", StataScalar::from_f64(sum));
        }
        _ => {
            r.set_scalar("N", StataScalar::from_f64(n));
            r.set_scalar("sum_w", StataScalar::from_f64(n));
            r.set_scalar("sum", StataScalar::from_f64(sum));
            if !xs.is_empty() {
                r.set_scalar("mean", StataScalar::from_f64(mean));
                r.set_scalar("min", num(min));
                r.set_scalar("max", num(max));
            }
        }
    }
    Ok(())
}

/// Returns `Ok(true)` when delegated to an external `_g<fcn>.ado` program (which manages its own
/// `r()` results), or `Ok(false)` when handled natively.
fn run_egen(session: &mut StataSession, call: &EgenCall) -> Result<bool, SessionError> {
    match call.func.as_str() {
        "total" | "sum" => egen_group_stat(session, call, GroupStat::Total).map(|()| false),
        "mean" => egen_group_stat(session, call, GroupStat::Mean).map(|()| false),
        "sd" => egen_group_stat(session, call, GroupStat::Sd).map(|()| false),
        "min" => egen_group_stat(session, call, GroupStat::Min).map(|()| false),
        "max" => egen_group_stat(session, call, GroupStat::Max).map(|()| false),
        "count" => egen_group_stat(session, call, GroupStat::Count).map(|()| false),
        "pctile" => {
            egen_group_stat(session, call, GroupStat::Pctile(egen_percent(call)?)).map(|()| false)
        }
        "median" => egen_group_stat(session, call, GroupStat::Pctile(50.0)).map(|()| false),
        "tag" => egen_tag(session, call).map(|()| false),
        "group" => egen_group(session, call).map(|()| false),
        "rank" => egen_rank(session, call).map(|()| false),
        "rowtotal" | "rowmean" | "rowmiss" | "rownonmiss" | "rowmax" | "rowmin" | "rowsd"
        | "rowfirst" | "rowlast" | "rowmedian" | "rowpctile" => {
            egen_row(session, call).map(|()| false)
        }
        "anycount" | "anymatch" | "anyvalue" => egen_any(session, call).map(|()| false),
        "cut" => egen_cut(session, call).map(|()| false),
        "std" => egen_std(session, call).map(|()| false),
        "concat" => concat::egen_concat(session, call).map(|()| false),
        "seq" => egen_seq(session, call).map(|()| false),
        "fill" => egen_fill(session, call).map(|()| false),
        "mode" => modes::egen_mode(session, call).map(|()| false),
        "pc" => egen_pc(session, call).map(|()| false),
        other => {
            // Black-box Stata 19.5: unknown / community `egen` functions dispatch to `_g<fcn>.ado`
            // on `adopath` (e.g. `_gnvals.ado`, `_gxtile.ado`), passing `<type> <tmpvar> = (<args>)
            // [if ...] [in ...] [, <opts> by(<byvars>)]`, then renaming `<tmpvar>` to `<newvar>`.
            let ado_name = format!("_g{other}");
            let available = session.program(&ado_name).is_some()
                || crate::runtime::ado_loader::try_autoload_scoped(
                    session,
                    &ado_name,
                    crate::runtime::ado_loader::AdoSearchScope::All,
                    false,
                )?;
            if available {
                exec_egen_external_ado(session, call, &ado_name)?;
                return Ok(true);
            }
            if matches!(
                other,
                "diff" | "ends" | "iqr" | "kurt" | "ma" | "mad" | "mdev" | "mtr" | "skew"
            ) {
                return Err(SessionError::not_implemented(format!(
                    "egen {}() ({STUB_MODULE})",
                    call.func
                )));
            }
            Err(SessionError::runtime(
                133,
                format!("unknown egen function {other}()"),
            ))
        }
    }
}

/// The `p(#)` option of `pctile()` and `rowpctile()`, 50 by default.
fn egen_percent(call: &EgenCall) -> Result<f64, SessionError> {
    match call.arg("p", 1) {
        Some(raw) => raw
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|p| *p > 0.0 && *p < 100.0)
            .ok_or_else(|| SessionError::syntax(format!("p({raw}) invalid"))),
        None => Ok(50.0),
    }
}

fn storage_type_keyword(st: Option<StataStorageType>) -> String {
    match st {
        None | Some(StataStorageType::Float) => "float".to_string(),
        Some(StataStorageType::Byte) => "byte".to_string(),
        Some(StataStorageType::Int) => "int".to_string(),
        Some(StataStorageType::Long) => "long".to_string(),
        Some(StataStorageType::Double) => "double".to_string(),
        Some(StataStorageType::Str(n)) => format!("str{n}"),
        Some(StataStorageType::StrL) => "strL".to_string(),
    }
}

fn exec_egen_external_ado(
    session: &mut StataSession,
    call: &EgenCall,
    ado_name: &str,
) -> Result<(), SessionError> {
    let type_kw = storage_type_keyword(call.storage);
    let tmpvar = session.allocate_tempvar();
    // Stata `egen` is `sortpreserve`: preserve original row order and `sortedby` across external
    // `_g<fcn>.ado` calls (which may sort internally).
    let prev_sort = session.dataset().sort_keys().to_vec();
    let n_obs = session.dataset().n_obs();
    let seq_var = session.allocate_tempvar();
    if n_obs > 0 {
        let seq_col = ColumnData::Long(PackedCol::from(
            (0..n_obs)
                .map(|i| PackedLong::finite((i + 1) as i32))
                .collect::<Vec<_>>(),
        ));
        session
            .dataset_mut()
            .add_variable(StataVariable::new(seq_var.clone(), seq_col))?;
    }

    let mut cmd = format!("{ado_name} {type_kw} {tmpvar} = ({})", call.args);
    if let Some(ref if_e) = call.if_expr {
        cmd.push_str(" if ");
        cmd.push_str(if_e);
    }
    if let Some(ref in_r) = call.in_range_raw {
        cmd.push_str(" in ");
        cmd.push_str(in_r);
    }
    let mut opt_parts: Vec<String> = Vec::new();
    if !call.by_vars.is_empty() {
        opt_parts.push(format!("by({})", call.by_vars.join(" ")));
    }
    for opt in &call.opts {
        match &opt.arg {
            Some(arg) => opt_parts.push(format!("{}({arg})", opt.name)),
            None => opt_parts.push(opt.name.clone()),
        }
    }
    if !opt_parts.is_empty() {
        cmd.push_str(", ");
        cmd.push_str(&opt_parts.join(" "));
    }
    let run_res = session.eval(&cmd);
    if n_obs > 0 && session.dataset().variable(&seq_var).is_some() {
        if session.dataset().n_obs() == n_obs {
            let _ = session
                .without_sort_numbers(|session| session.eval(&format!("quietly sort {seq_var}")));
            session.dataset_mut().set_sort_keys(prev_sort);
        }
        let _ = session.dataset_mut().remove_variable(&seq_var);
    }
    if let Err(err) = run_res {
        let _ = session.dataset_mut().remove_variable(&tmpvar);
        return Err(err);
    }
    if session.dataset().variable(&tmpvar).is_none() {
        return Err(SessionError::runtime(
            111,
            format!("egen {ado_name} did not create variable {}", call.newvar),
        ));
    }
    session
        .dataset_mut()
        .rename_variable(&tmpvar, &call.newvar)?;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum GroupStat {
    Total,
    Mean,
    Sd,
    Min,
    Max,
    Count,
    Pctile(f64),
}

enum EgenNumSource<'a> {
    FiniteF64(&'a [f64]),
    Column(&'a ColumnData),
    /// Numbers and missing values above [`MAX_STATA_DOUBLE`].
    Packed(&'a [f64]),
    BoundExpr(&'a BoundNumExpr, BoundEvalCtx<'a>),
    Computed(&'a [StataNum]),
}

/// The sum of the numbers in the rows of `group` and how many there are.
fn packed_sum(values: &[f64], group: &[usize]) -> (f64, usize) {
    let (mut sum, mut count) = (0.0, 0);
    for &row in group {
        let value = values[row];
        let is_number = value <= MAX_STATA_DOUBLE;
        sum += if is_number { value } else { 0.0 };
        count += usize::from(is_number);
    }
    (sum, count)
}

impl EgenNumSource<'_> {
    #[inline]
    fn finite_at(&self, row: usize) -> Option<f64> {
        match self {
            Self::FiniteF64(xs) => Some(xs[row]),
            Self::Column(col) => col.get_num(row).and_then(StataNum::finite),
            Self::Packed(xs) => Some(xs[row] + 0.0).filter(|x| *x <= MAX_STATA_DOUBLE),
            Self::BoundExpr(bound, ctx) => bound.eval_pure(ctx, row).finite(),
            Self::Computed(vals) => vals[row].finite(),
        }
    }

    fn num_at(&self, row: usize) -> StataNum {
        match self {
            Self::FiniteF64(xs) => StataNum::from_f64(xs[row]),
            Self::Column(col) => col.get_num(row).unwrap_or(MISSING),
            Self::Packed(xs) => PackedDouble::from_raw(xs[row]).to_stata_num(),
            Self::BoundExpr(bound, ctx) => bound.eval_pure(ctx, row),
            Self::Computed(vals) => vals[row],
        }
    }
}

fn build_egen_packed_col<P: PackedNum + Send + Sync>(
    n_obs: usize,
    groups: &RowGroups,
    results: &[(StataNum, usize)],
    mask: &[bool],
    all_selected: bool,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] use_par: bool,
    #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] threads: usize,
) -> PackedCol<P> {
    if n_obs == 0 {
        return PackedCol::new();
    }
    let packed_vals: Vec<P> = results.iter().map(|&(v, _)| P::from_stata_num(v)).collect();
    if groups.len() == 1 && groups.total_rows() == n_obs {
        let value = packed_vals[0];
        return PackedCol::from(match all_selected {
            true => vec![value; n_obs],
            false => {
                let cell = |&on: &bool| if on { value } else { P::MISSING_DOT };
                mask.iter().map(cell).collect()
            }
        });
    }
    #[cfg(not(target_arch = "wasm32"))]
    if use_par && groups.len() > 1 && groups.len() < u32::MAX as usize {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
        if let Some(data) = crate::parallel::try_run_in_pool(threads, || {
            let row_to_gid: Vec<AtomicU32> = (0..n_obs)
                .into_par_iter()
                .map(|_| AtomicU32::new(u32::MAX))
                .collect();
            groups.par_iter().enumerate().for_each(|(g_idx, group)| {
                let g = g_idx as u32;
                if all_selected {
                    for &row in group {
                        row_to_gid[row].store(g, AtomicOrdering::Relaxed);
                    }
                } else {
                    for &row in group {
                        if mask[row] {
                            row_to_gid[row].store(g, AtomicOrdering::Relaxed);
                        }
                    }
                }
            });
            row_to_gid
                .into_par_iter()
                .map(|a| {
                    let g = a.into_inner();
                    if g == u32::MAX {
                        P::MISSING_DOT
                    } else {
                        packed_vals[g as usize]
                    }
                })
                .collect::<Vec<P>>()
        }) {
            return PackedCol::from(data);
        }
    }

    let mut data = vec![P::MISSING_DOT; n_obs];
    if all_selected {
        for (g_idx, group) in groups.iter().enumerate() {
            let val = packed_vals[g_idx];
            for &row in group {
                data[row] = val;
            }
        }
    } else {
        for (g_idx, group) in groups.iter().enumerate() {
            let val = packed_vals[g_idx];
            for &row in group {
                if mask[row] {
                    data[row] = val;
                }
            }
        }
    }
    PackedCol::from(data)
}

fn egen_group_stat(
    session: &mut StataSession,
    call: &EgenCall,
    stat: GroupStat,
) -> Result<(), SessionError> {
    let missing_opt = call.flag("missing", 1);
    // With `missing`, `min()` and `max()` also look at missing values.
    let with_missing = missing_opt && matches!(stat, GroupStat::Min | GroupStat::Max);
    if !with_missing && let Some(read) = whole::Whole::read(session, call) {
        let whole = call.whole.get_or_init(|| read);
        let rows = call.mask.len();
        let groups = match rows {
            0 => RowGroups::empty(),
            _ => RowGroups::from_identity(rows, vec![0, rows]),
        };
        let results = [whole.statistic(stat, missing_opt)];
        let results = &results[..groups.len()];
        return add_statistic(session, call, &groups, results, call.all_selected, false);
    }
    // Direct-column & fused pure-expression fast path: for grouped calls
    // (where `post_egen_returns` never re-evaluates `call.values(session)` after `call.newvar` is
    // added), read a plain numeric variable directly from `ColumnData`, and compute a pure
    // `BoundNumExpr` in blocks of rows before the groups read the values: row by row, in the order
    // of the groups, it costs several times as much. Only a few forms, whose packed values are not
    // exact, are still read row by row, once (`GroupStat::Sd` reads twice). Ungrouped calls
    // evaluate and cache `call.values(session)` up front so adding `call.newvar` cannot shadow or
    // make an abbreviated input variable name ambiguous.
    let evaluated = call.values.borrow().is_some();
    let compiled_grouped_bound: Option<BoundNumExpr> = if !call.by_vars.is_empty() && !evaluated {
        parse_expr(&call.args)
            .ok()
            .and_then(|ast| BoundNumExpr::compile(&ast, session, None, false))
    } else {
        None
    };
    let direct_col_idx: Option<usize> = match &compiled_grouped_bound {
        Some(BoundNumExpr::Col(idx)) => Some(*idx),
        _ => None,
    };
    let fused_bound: Option<&BoundNumExpr> = match &compiled_grouped_bound {
        Some(bound)
            if direct_col_idx.is_none()
                && !bound.has_rng()
                && (bound.packed_is_exact() || !matches!(stat, GroupStat::Sd)) =>
        {
            Some(bound)
        }
        _ => None,
    };
    // Without groups the values of few rows stand in a list of their own, and the one group holds
    // the positions in it. With groups the source is read in these rows only.
    let ungrouped = call.by_vars.is_empty();
    let (few_rows, computed_values) = if direct_col_idx.is_some() || fused_bound.is_some() {
        (call.few_rows.as_deref(), None)
    } else if let Some((rows, values)) = ungrouped.then(|| call.few_values(session)).flatten() {
        (Some(rows), Some(values))
    } else {
        (None, Some(call.values(session)?))
    };

    let threads = session.processors();
    let n_obs = call.mask.len();
    let mask = call.mask.as_slice();
    // The groups of few rows hold no others.
    let all_selected = call.all_selected || few_rows.is_some();
    #[cfg(not(target_arch = "wasm32"))]
    let use_par = threads > 1
        && crate::parallel::is_worth_threads(
            few_rows.map_or(n_obs, <[usize]>::len),
            crate::parallel::PARALLEL_EGEN_THRESHOLD,
        );
    #[cfg(target_arch = "wasm32")]
    let use_par = false;

    // Build flat CSR sorted row groups directly so each group reduces its rows in exact ascending
    // row order (100% bit-for-bit identical to `threads == 1` even under catastrophic
    // cancellation, zero per-group `Vec<usize>` heap allocations, and clean multi-core scaling).
    let ds = session.dataset();
    let groups: RowGroups = if ungrouped {
        RowGroups::from_single((0..few_rows.map_or(n_obs, <[usize]>::len)).collect())
    } else {
        let by = indices_of(ds, &call.by_vars)?;
        match few_rows {
            Some(rows) => ds.group_rows_sorted_with_threads(&by, rows, threads),
            None => ds.group_all_rows_sorted_with_threads(&by, threads),
        }
    };
    let packed_values = fused_bound
        .filter(|bound| bound.packed_is_exact() && !matches!(bound, BoundNumExpr::Const(_)))
        .map(|bound| {
            let ctx = BoundEvalCtx::from_session(session);
            match few_rows {
                Some(rows) => bound.packed_values_in(&ctx, rows),
                None => {
                    let rows = DenseRows {
                        first: 0,
                        end: n_obs,
                        mask: (!all_selected).then_some(mask),
                        whole_from: bound.whole_from(),
                    };
                    bound.packed_values(&ctx, rows, threads)
                }
            }
        });
    let source = match (direct_col_idx, fused_bound, computed_values.as_deref()) {
        (Some(idx), _, _) => {
            let col = ds.variables()[idx].data();
            match (col.as_finite_f64_slice(), col) {
                (Some(xs), _) => EgenNumSource::FiniteF64(xs),
                (None, ColumnData::Double(cells)) => {
                    EgenNumSource::Packed(PackedDouble::as_raw_f64_slice(cells))
                }
                (None, col) => EgenNumSource::Column(col),
            }
        }
        _ if packed_values.is_some() => match &packed_values {
            Some((values, 0)) => EgenNumSource::FiniteF64(values),
            Some((values, _)) => EgenNumSource::Packed(values),
            None => unreachable!("asked before"),
        },
        (None, Some(bound), _) => {
            EgenNumSource::BoundExpr(bound, BoundEvalCtx::from_session(session))
        }
        (None, None, Some(vals)) => EgenNumSource::Computed(vals),
        (None, None, None) => unreachable!("computed_values populated when no fast source"),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let n_groups = groups.len();

    let eval_group = |group: &[usize]| -> (StataNum, usize) {
        if let (EgenNumSource::FiniteF64(xs), true) = (&source, all_selected) {
            let selected = group.len();
            if selected == 0 {
                return (MISSING, 0);
            }
            let out = match stat {
                GroupStat::Total | GroupStat::Mean | GroupStat::Count => {
                    let mut sum = 0.0_f64;
                    for &row in group {
                        sum += xs[row];
                    }
                    match stat {
                        GroupStat::Total => Some(sum),
                        GroupStat::Mean => Some(sum / (selected as f64)),
                        GroupStat::Count => Some(selected as f64),
                        _ => unreachable!(),
                    }
                }
                GroupStat::Min => {
                    let mut ext = xs[group[0]];
                    for &row in &group[1..] {
                        ext = ext.min(xs[row]);
                    }
                    Some(ext)
                }
                GroupStat::Max => {
                    let mut ext = xs[group[0]];
                    for &row in &group[1..] {
                        ext = ext.max(xs[row]);
                    }
                    Some(ext)
                }
                GroupStat::Sd => (selected >= 2).then(|| {
                    let n = selected as f64;
                    let mut sum = 0.0_f64;
                    for &row in group {
                        sum += xs[row];
                    }
                    let mean = sum / n;
                    let mut ss = 0.0_f64;
                    for &row in group {
                        let d = xs[row] - mean;
                        ss += d * d;
                    }
                    (ss / (n - 1.0)).sqrt()
                }),
                GroupStat::Pctile(p) => {
                    let mut numbers: Vec<f64> = group.iter().map(|&r| xs[r]).collect();
                    Some(select_percentile(&mut numbers, p))
                }
            };
            return (out.map_or(MISSING, StataNum::from_f64), selected);
        }

        match stat {
            GroupStat::Total | GroupStat::Mean | GroupStat::Count => {
                let mut sum = 0.0_f64;
                let mut count = 0usize;
                let mut selected = 0usize;
                if let (EgenNumSource::Packed(values), true) = (&source, all_selected) {
                    (sum, count) = packed_sum(values, group);
                    selected = group.len();
                } else {
                    for &row in group {
                        if !all_selected && !mask[row] {
                            continue;
                        }
                        selected += 1;
                        if let Some(x) = source.finite_at(row) {
                            sum += x;
                            count += 1;
                        }
                    }
                }
                if selected == 0 {
                    return (MISSING, 0);
                }
                let out = match stat {
                    GroupStat::Total => {
                        if count == 0 && missing_opt {
                            None
                        } else {
                            Some(sum)
                        }
                    }
                    GroupStat::Mean => (count > 0).then(|| sum / (count as f64)),
                    GroupStat::Count => Some(count as f64),
                    _ => unreachable!(),
                };
                (out.map_or(MISSING, StataNum::from_f64), selected)
            }
            // `missing`: missing values take part, above every number (`.` < `.a` < ... < `.z`).
            GroupStat::Min | GroupStat::Max if missing_opt => {
                let selected = || {
                    group
                        .iter()
                        .copied()
                        .filter(|&row| all_selected || mask[row])
                };
                let values = selected().map(|row| source.num_at(row));
                let order = |a: &StataNum, b: &StataNum| cmp_stata_num(*a, *b);
                let out = match stat {
                    GroupStat::Min => values.min_by(order),
                    _ => values.max_by(order),
                };
                (out.unwrap_or(MISSING), selected().count())
            }
            GroupStat::Min | GroupStat::Max => {
                let mut ext = if matches!(stat, GroupStat::Min) {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                let mut has_fin = false;
                let mut selected = 0usize;
                for &row in group {
                    if !all_selected && !mask[row] {
                        continue;
                    }
                    selected += 1;
                    if let Some(x) = source.finite_at(row) {
                        if !has_fin {
                            ext = x;
                            has_fin = true;
                        } else if matches!(stat, GroupStat::Min) {
                            ext = ext.min(x);
                        } else {
                            ext = ext.max(x);
                        }
                    }
                }
                let val = if has_fin {
                    StataNum::from_f64(ext)
                } else {
                    MISSING
                };
                (val, selected)
            }
            GroupStat::Sd => {
                let mut sum = 0.0_f64;
                let mut count = 0usize;
                let mut selected = 0usize;
                for &row in group {
                    if !all_selected && !mask[row] {
                        continue;
                    }
                    selected += 1;
                    if let Some(x) = source.finite_at(row) {
                        sum += x;
                        count += 1;
                    }
                }
                if selected == 0 || count < 2 {
                    return (MISSING, selected);
                }
                let n = count as f64;
                let mean = sum / n;
                let mut ss = 0.0_f64;
                for &row in group {
                    if !all_selected && !mask[row] {
                        continue;
                    }
                    if let Some(x) = source.finite_at(row) {
                        let d = x - mean;
                        ss += d * d;
                    }
                }
                (StataNum::from_f64((ss / (n - 1.0)).sqrt()), selected)
            }
            GroupStat::Pctile(p) => {
                let mut xs = Vec::with_capacity(group.len());
                let mut selected = 0usize;
                for &row in group {
                    if !all_selected && !mask[row] {
                        continue;
                    }
                    selected += 1;
                    if let Some(x) = source.finite_at(row) {
                        xs.push(x);
                    }
                }
                let value = match xs.is_empty() {
                    true => MISSING,
                    false => StataNum::from_f64(select_percentile(&mut xs, p)),
                };
                (value, selected)
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let results: Vec<(StataNum, usize)> = if use_par && n_groups > 1 {
        use rayon::prelude::*;
        crate::parallel::try_run_in_pool(threads, || groups.par_iter().map(eval_group).collect())
            .unwrap_or_else(|| groups.iter().map(eval_group).collect())
    } else {
        groups.iter().map(eval_group).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let results: Vec<(StataNum, usize)> = {
        let _ = use_par;
        groups.iter().map(eval_group).collect()
    };

    let groups = match few_rows {
        Some(rows) if ungrouped => RowGroups::from_single(rows.to_vec()),
        _ => groups,
    };
    add_statistic(session, call, &groups, &results, all_selected, use_par)
}

/// Adds the new variable. `results` are the value of each of the `groups` and the number of its
/// rows that are in the sample, which are all of them if `all_selected`.
fn add_statistic(
    session: &mut StataSession,
    call: &EgenCall,
    groups: &RowGroups,
    results: &[(StataNum, usize)],
    all_selected: bool,
    use_par: bool,
) -> Result<(), SessionError> {
    let threads = session.processors();
    let (mask, n_obs) = (call.mask.as_slice(), call.mask.len());
    let nonmissing_selected: usize = results
        .iter()
        .filter(|(v, _)| !v.is_missing())
        .map(|&(_, sel)| sel)
        .sum();
    let n_missing = n_obs - nonmissing_selected;

    // `autotype`: the smallest integer type holding the results, else `double`.
    let autotype = call.flag("autotype", 8);
    let storage = if autotype {
        let values: Vec<StataNum> = results.iter().map(|(value, _)| *value).collect();
        smallest_integer_type(&values).unwrap_or(StataStorageType::Double)
    } else {
        call.storage.unwrap_or(session.default_numeric_type())
    };
    let col = match storage {
        StataStorageType::Byte => ColumnData::Byte(build_egen_packed_col::<PackedByte>(
            n_obs,
            groups,
            results,
            mask,
            all_selected,
            use_par,
            threads,
        )),
        StataStorageType::Int => ColumnData::Int(build_egen_packed_col::<PackedInt>(
            n_obs,
            groups,
            results,
            mask,
            all_selected,
            use_par,
            threads,
        )),
        StataStorageType::Long => ColumnData::Long(build_egen_packed_col::<PackedLong>(
            n_obs,
            groups,
            results,
            mask,
            all_selected,
            use_par,
            threads,
        )),
        StataStorageType::Float => ColumnData::Float(build_egen_packed_col::<PackedFloat>(
            n_obs,
            groups,
            results,
            mask,
            all_selected,
            use_par,
            threads,
        )),
        StataStorageType::Double => ColumnData::Double(build_egen_packed_col::<PackedDouble>(
            n_obs,
            groups,
            results,
            mask,
            all_selected,
            use_par,
            threads,
        )),
        _ => {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
    };
    let mut var = StataVariable::new(&call.newvar, col);
    if autotype {
        var.display_format = "%10.0g".to_string();
    }
    session.dataset_mut().add_variable_unchecked_valid(var)?;
    report_missing_count(session, n_missing);
    Ok(())
}

fn egen_std(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    let number = |full: &str, default: f64| -> Result<f64, SessionError> {
        match call.arg(full, full.len()) {
            Some(raw) => raw
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| SessionError::syntax(format!("{full}({raw}) invalid"))),
            None => Ok(default),
        }
    };
    let target_mean = number("mean", 0.0)?;
    if call.arg("sd", 2).is_some() && call.arg("std", 3).is_some() {
        return Err(SessionError::syntax(
            "only one of sd() and std() is allowed",
        ));
    }
    let target_sd = number("sd", number("std", 1.0)?)?;
    if target_sd <= 0.0 {
        return Err(SessionError::runtime(125, "sd() must be positive"));
    }
    let Sample {
        rows,
        values,
        ids,
        n_groups,
    } = call.sample(session, |call| call.values(session))?;
    let numbers = values.iter().zip(&ids);
    let numbers = numbers.filter_map(|(value, &group)| Some((group, value.finite()?)));
    let members = ByGroup::new(n_groups, numbers);
    let moments: Vec<Option<(f64, f64)>> = members
        .iter()
        .map(|xs| {
            (xs.len() >= 2).then(|| {
                let n = xs.len() as f64;
                let mean = xs.iter().sum::<f64>() / n;
                let ss: f64 = xs.iter().map(|x| (x - mean) * (x - mean)).sum();
                (mean, (ss / (n - 1.0)).sqrt())
            })
        })
        .collect();
    let out: Vec<StataNum> = values
        .iter()
        .zip(&ids)
        .map(|(value, &group)| match (value, moments[group]) {
            (StataNum::Finite(x), Some((mean, sd))) => {
                StataNum::from_f64((x - mean) / sd * target_sd + target_mean)
            }
            _ => MISSING,
        })
        .collect();
    let storage = call.storage.unwrap_or(session.default_numeric_type());
    let std_label_bytes = crate::byte_text::truncate_label_bytes(
        format!("Standardized values of {}", call.args.trim()).as_bytes(),
        80,
    );
    let col = call.column(rows, storage, &out)?;
    let mut var = StataVariable::new(call.newvar.as_str(), col);
    var.set_label_bytes(Some(std_label_bytes));
    session.dataset_mut().add_variable(var)?;
    let missing = call.mask.len() - out.iter().filter(|value| !value.is_missing()).count();
    report_missing_count(session, missing);
    Ok(())
}

/// Key columns for `tag()`/`group()`: `(name, column)`.
fn key_columns<'a>(
    ds: &'a StataDataset,
    vars: &[String],
) -> Result<Vec<&'a StataVariable>, SessionError> {
    vars.iter()
        .map(|name| {
            ds.variable(name)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
        })
        .collect()
}

fn row_has_missing_key(cols: &[&StataVariable], row: usize) -> bool {
    cols.iter().any(|v| match v.data().str_bytes_at(row) {
        Some(text) => text.is_empty(),
        None => v.data().get_num(row).is_none_or(StataNum::is_missing),
    })
}

/// Groups of equal `by_vars` and `vars` among the rows of `mask`, without those with a missing
/// value in `vars` unless `missing`. Groups are in Stata's sort order, their rows in data order.
pub(crate) fn key_groups(
    session: &StataSession,
    by_vars: &[String],
    vars: &[String],
    mask: &[bool],
    missing: bool,
) -> Result<RowGroups, SessionError> {
    let ds = session.dataset();
    let cols = key_columns(ds, vars)?;
    let used: Vec<bool> = (0..ds.n_obs())
        .map(|row| mask[row] && (missing || !row_has_missing_key(&cols, row)))
        .collect();
    let keys: Vec<String> = by_vars.iter().chain(vars).cloned().collect();
    duplicate_groups(ds, &keys, &used, session.processors())
}

fn egen_tag(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    let vars = resolve_varlist_repeats(session.dataset(), &call.args)?;
    let missing_opt = call.flag("missing", 1);
    let groups = key_groups(session, &call.by_vars, &vars, &call.mask, missing_opt)?;
    let mut out = vec![StataNum::Finite(0.0); session.dataset().n_obs()];
    for g in 0..groups.len() {
        out[groups.first_row(g)] = StataNum::Finite(1.0);
    }
    let label = truncate_chars(&format!("tag({})", vars.join(" ")), 80);
    add_numeric_var(
        session,
        &call.newvar,
        StataStorageType::Byte,
        &out,
        Some(label),
    )
}

/// The labelling options of `group()`: `(value label name, replace it, characters per value)`.
///
/// Black-box Stata 19.5: `label` names the label after the new variable, `label(name[, replace
/// truncate(#)])` names it, `lname(name)` names and replaces it, and `truncate(#)` needs `label` or
/// `lname()`. `label()` is ignored.
type EgenGroupLabel = (String, bool, Option<usize>);

fn egen_group_label(call: &EgenCall) -> Result<Option<EgenGroupLabel>, SessionError> {
    let label = call.opts.iter().find(|o| o.name == "label");
    let label_arg = label.and_then(|o| o.arg.as_deref()).map(str::trim);
    let lname = call.arg("lname", 5).map(str::trim);
    let lname = lname.filter(|name| !name.is_empty());
    let mut truncate = call.arg("truncate", 8).map(str::to_string);
    if label_arg.is_some() && (lname.is_some() || truncate.is_some()) {
        return Err(SessionError::syntax(
            "label() may not be combined with lname() or truncate()",
        ));
    }
    let (name, replace) = match (label_arg, lname, label) {
        (Some(""), ..) => return Ok(None),
        (Some(arg), ..) => {
            let (name, sub) = split_options(arg);
            let mut replace = false;
            for opt in parse_options(sub)? {
                match (opt.raw_name.as_str(), opt.arg) {
                    ("replace", None) if !replace => replace = true,
                    (name, Some(chars))
                        if truncate.is_none() && opt_matches(name, "truncate", 1) =>
                    {
                        truncate = Some(chars);
                    }
                    _ => {
                        return Err(SessionError::syntax(format!(
                            "option {} not allowed",
                            opt.name
                        )));
                    }
                }
            }
            let name = match name.split_whitespace().collect::<Vec<_>>()[..] {
                [] => call.newvar.as_str(),
                [name] => name,
                _ => return Err(SessionError::runtime(103, "too many names specified")),
            };
            (name.to_string(), replace)
        }
        (None, Some(name), _) => (name.to_string(), true),
        (None, None, Some(_)) => (call.newvar.clone(), false),
        (None, None, None) => {
            return match truncate {
                Some(_) => Err(SessionError::syntax("truncate() requires label or lname()")),
                None => Ok(None),
            };
        }
    };
    if !crate::commands::is_valid_stata_name_syntax(&name) {
        let rc = if name.contains(' ') { 103 } else { 198 };
        return Err(SessionError::runtime(rc, format!("{name} invalid name")));
    }
    let chars = truncate
        .map(|raw| match raw.trim().parse::<f64>() {
            Ok(n) if n >= 1.0 && n.fract() == 0.0 => Ok(n as usize),
            Ok(_) => Err(SessionError::runtime(125, "truncate() invalid")),
            Err(_) => Err(SessionError::runtime(121, "invalid numlist")),
        })
        .transpose()?;
    Ok(Some((name, replace, chars)))
}

fn egen_group(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    let vars = resolve_varlist_repeats(session.dataset(), &call.args)?;
    let missing_opt = call.flag("missing", 1);
    let label_spec = egen_group_label(call)?;
    let want_label = label_spec.is_some();
    // Stata drops the value label of a temporary variable with the variable when the program ends;
    // one that is still here belongs to an earlier use of the name (`__000000`).
    if let Some((name, false, _)) = &label_spec
        && !name.starts_with("__0")
        && session.dataset().value_labels().contains_key(name)
    {
        return Err(SessionError::runtime(
            110,
            format!("label {name} already defined"),
        ));
    }
    let ds = session.dataset();
    let cols = key_columns(ds, &vars)?;
    let groups = key_groups(session, &[], &vars, &call.mask, missing_opt)?;
    let mut out = vec![MISSING; ds.n_obs()];
    let mut labels: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
    for (g, rows) in groups.iter().enumerate() {
        let number = g as u32 + 1;
        if want_label {
            let mut joined = Vec::new();
            for (i, v) in cols.iter().enumerate() {
                if i > 0 {
                    joined.push(b' ');
                }
                let chars = label_spec.as_ref().and_then(|(_, _, chars)| *chars);
                joined.extend_from_slice(&group_value_text(ds, v, rows[0], chars));
            }
            // A blank text is no label at all.
            if joined.iter().any(|&b| b != b' ') {
                labels.insert(number as i32, joined);
            }
        }
        for &row in rows {
            out[row] = StataNum::Finite(f64::from(number));
        }
    }
    let storage = if call.flag("autotype", 8) {
        smallest_integer_type(&out).unwrap_or(StataStorageType::Double)
    } else {
        call.storage.unwrap_or(session.default_numeric_type())
    };
    add_numeric_var(session, &call.newvar, storage, &out, None)?;
    let label = format!("group({})", vars.join(" "));
    label_or_note(session, &call.newvar, label, "")?;
    if let Some((lname, ..)) = label_spec {
        let ds = session.dataset_mut();
        ds.define_value_label_raw(lname.clone(), labels);
        ds.set_variable_value_label(&call.newvar, Some(lname.clone()))?;
        fix_label_formats(ds, &lname, Some(&call.newvar));
    }
    report_missing_generated(session, &out);
    Ok(())
}

/// Raw bytes of a key value as `egen group(), label` stores it: the raw value label when one
/// applies, else the number in `%9.0g`-like general format, or the string bytes themselves.
///
/// `truncate(chars)` cuts strings and value labels, never a plain number, and drops the blanks
/// around the cut text. A value label with nothing left gives the number instead.
fn group_value_text(
    ds: &StataDataset,
    var: &StataVariable,
    row: usize,
    chars: Option<usize>,
) -> Vec<u8> {
    let (text, number) = match var.data().get(row) {
        Some(StataValue::Numeric(v)) => {
            let number = match v {
                StataNum::Finite(x) => format_stata_number(x),
                StataNum::Missing(m) => StataScalar::Missing(m).to_string(),
            };
            match lookup_value_label_bytes(ds, var, v) {
                Some(label) => (label.to_vec(), number.into_bytes()),
                None => return number.into_bytes(),
            }
        }
        Some(other) => match other.as_bytes_if_string() {
            Some(text) => (text[before_nul(text)].to_vec(), Vec::new()),
            None => return Vec::new(),
        },
        None => return Vec::new(),
    };
    let Some(chars) = chars else { return text };
    let cut = truncate_chars(&String::from_utf8_lossy(&text), chars);
    match cut.trim_matches(' ') {
        "" => number,
        cut => cut.as_bytes().to_vec(),
    }
}

fn egen_seq(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    if !call.args.trim().is_empty() {
        return Err(SessionError::runtime(101, "varlist not allowed"));
    }
    let parse_seq_int = |raw: &str| -> Option<i64> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        if let Ok(v) = s.parse::<i64>() {
            return Some(v);
        }
        let f = s.parse::<f64>().ok()?;
        if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
            Some(f as i64)
        } else {
            None
        }
    };
    let from: i64 = match call.arg("from", 1) {
        Some(raw) => parse_seq_int(raw)
            .ok_or_else(|| SessionError::runtime(198, format!("from({raw}) invalid")))?,
        None => 1,
    };
    let to: Option<i64> = match call.arg("to", 1) {
        Some(raw) => Some(raw.trim().parse::<i64>().map_err(|_| {
            SessionError::runtime(7, format!("'{raw}' found where integer expected"))
        })?),
        None => None,
    };
    let block: usize = match call.arg("block", 1) {
        Some(raw) => {
            let b = parse_seq_int(raw)
                .ok_or_else(|| SessionError::runtime(198, format!("block({raw}) invalid")))?;
            if b <= 0 {
                return Err(SessionError::runtime(498, "block() must be >= 1"));
            }
            usize::try_from(b)
                .map_err(|_| SessionError::runtime(198, format!("block({raw}) invalid")))?
        }
        None => 1,
    };
    let n_obs = session.dataset().n_obs();
    let (ids, n_groups) = group_index(session.dataset(), &call.by_vars, session.processors())?;
    let mut group_counts = vec![0usize; n_groups];
    let mut out = vec![MISSING; n_obs];
    let mut min_val = i64::MAX;
    let mut max_val = i64::MIN;
    let mut any_val = false;
    for (row, &on) in call.mask.iter().enumerate() {
        if !on {
            continue;
        }
        let g = ids[row];
        let k = group_counts[g];
        group_counts[g] += 1;
        let step_idx = (k / block) as i64;
        // Black-box Stata 19.5: when `to()` is omitted, Stata defaults `to = _N` (dataset
        // observation count) and wraps between `from` and `to` (counting down if `from > _N`).
        let t = to.unwrap_or(n_obs as i64);
        let dir = if t >= from { 1 } else { -1 };
        let span = (t - from).abs() + 1;
        let val = from + dir * (step_idx % span);
        min_val = min_val.min(val);
        max_val = max_val.max(val);
        any_val = true;
        out[row] = StataNum::Finite(val as f64);
    }
    // Black-box Stata 19.5: `seq()` ignores a requested type. It starts as `byte` and widens to
    // the smallest type that holds the sequence, keeping the `%8.0g` format of `byte`.
    let storage =
        if !any_val || ((-127..=100).contains(&min_val) && (-127..=100).contains(&max_val)) {
            StataStorageType::Byte
        } else if (-32_767..=32_740).contains(&min_val) && (-32_767..=32_740).contains(&max_val) {
            StataStorageType::Int
        } else if (-2_147_483_647..=2_147_483_620).contains(&min_val)
            && (-2_147_483_647..=2_147_483_620).contains(&max_val)
        {
            StataStorageType::Long
        } else {
            StataStorageType::Double
        };
    let mut var = StataVariable::new(&call.newvar, numeric_column(storage, &out)?);
    var.display_format = StataStorageType::Byte.default_format();
    session.dataset_mut().add_variable(var)?;
    report_missing_generated(session, &out);
    Ok(())
}

/// Promote an integer storage type when `egen fill()` produces a value that overflows it or has
/// a fractional part (matching Stata's `replace` promotion ladder: `byte` -> `int` -> `long` ->
/// `double`, fractional on `byte`/`int` -> `float`, fractional on `long` -> `double`; `float`
/// and `double` never widen).
fn promote_fill_storage(cur: StataStorageType, x: f64) -> StataStorageType {
    if !x.is_finite() {
        return cur;
    }
    let is_int = x.fract() == 0.0;
    match cur {
        StataStorageType::Byte => {
            if !is_int {
                StataStorageType::Float
            } else if (-127.0..=100.0).contains(&x) {
                StataStorageType::Byte
            } else if (-32_767.0..=32_740.0).contains(&x) {
                StataStorageType::Int
            } else if (-2_147_483_647.0..=2_147_483_620.0).contains(&x) {
                StataStorageType::Long
            } else {
                StataStorageType::Double
            }
        }
        StataStorageType::Int => {
            if !is_int {
                StataStorageType::Float
            } else if (-32_767.0..=32_740.0).contains(&x) {
                StataStorageType::Int
            } else if (-2_147_483_647.0..=2_147_483_620.0).contains(&x) {
                StataStorageType::Long
            } else {
                StataStorageType::Double
            }
        }
        StataStorageType::Long => {
            if is_int && (-2_147_483_647.0..=2_147_483_620.0).contains(&x) {
                StataStorageType::Long
            } else {
                StataStorageType::Double
            }
        }
        StataStorageType::Float | StataStorageType::Double => cur,
        _ => cur,
    }
}

/// `egen [type] newvar = fill(numlist)`: black-box verified against StataNow/SE 19.5.
///
/// Disallows `by:`/`by()`, `if`, `in`, and any options; requires `2 <= k <= _N` non-missing
/// elements in `numlist`. With period `m = ceil(k / 2)` and `step = vals[m] - vals[0]` (stored
/// at `session.default_numeric_type()` precision), observation `i` receives
/// `vals[i % m] + floor(i / m) * step`.
fn egen_fill(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    if !call.by_vars.is_empty() || call.by_from_option {
        return Err(SessionError::runtime(190, "by() not allowed with fill()"));
    }
    if call.if_expr.is_some() || call.has_in {
        return Err(SessionError::syntax(
            "if/in qualifiers not allowed with fill()",
        ));
    }
    if let Some(opt) = call.opts.first() {
        return Err(SessionError::syntax(format!(
            "option {} not allowed",
            opt.name
        )));
    }
    if matches!(
        call.storage,
        Some(StataStorageType::Str(_) | StataStorageType::StrL)
    ) {
        return Err(SessionError::type_mismatch("type mismatch"));
    }
    let n_obs = session.dataset().n_obs();
    if n_obs == 0 {
        return Err(SessionError::syntax("cannot fill() with 0 observations"));
    }
    let args = call.args.trim();
    if args.is_empty() {
        return Err(SessionError::syntax("fill() requires a numlist"));
    }
    let mut vals: Vec<f64> = Vec::new();
    crate::runtime::control_flow::visit_numlist(
        args,
        crate::runtime::control_flow::NUMLIST_MAX_ELEMENTS,
        &mut |item| match item {
            crate::runtime::control_flow::NumlistItem::Num(v) => {
                if StataNum::from_f64(v).is_missing() {
                    return Err(SessionError::runtime(
                        127,
                        "missing value not allowed in fill()",
                    ));
                }
                vals.push(v);
                Ok(())
            }
            crate::runtime::control_flow::NumlistItem::Missing(_) => Err(SessionError::runtime(
                127,
                "missing value not allowed in fill()",
            )),
        },
    )?;
    if vals.len() < 2 {
        return Err(SessionError::runtime(
            122,
            "invalid numlist has too few elements",
        ));
    }
    if vals.len() > n_obs {
        return Err(SessionError::syntax("too many elements in fill()"));
    }
    let period = vals.len().div_ceil(2);
    let initial_storage = call
        .storage
        .unwrap_or_else(|| session.default_numeric_type());
    let mut storage = initial_storage;
    // Black-box Stata 19.5: `egen fill()` stores the seed prefix `vals[0..=period]` into the
    // variable (auto-promoting integer storage types on overflow/fractional values), computes the
    // `period` adjacent steps `d[j] = D(sv[j + 1] - sv[j])` (where `D` rounds to `f32` iff
    // `set type` is `float`, regardless of the target column type), keeps `sv[0..period]` in rows
    // `0..period`, and fills `i >= period` via `x[i] = store(x[i - 1] + d[(i - 1) % period])`.
    for &v in &vals[..=period] {
        storage = promote_fill_storage(storage, v);
    }
    let store_val = |st: StataStorageType, v: f64| -> Option<f64> {
        if !v.is_finite() {
            return None;
        }
        match st {
            StataStorageType::Float => StataNum::from_f64(v)
                .to_packed_float()
                .to_stata_num()
                .finite(),
            StataStorageType::Double => StataNum::from_f64(v)
                .to_packed_double()
                .to_stata_num()
                .finite(),
            _ => Some(v),
        }
    };
    let stored_seeds: Vec<Option<f64>> = vals[..=period]
        .iter()
        .map(|&v| store_val(storage, v))
        .collect();
    let default_is_float = matches!(session.default_numeric_type(), StataStorageType::Float);
    let diffs: Vec<Option<f64>> = (0..period)
        .map(|j| match (stored_seeds[j], stored_seeds[j + 1]) {
            (Some(a), Some(b)) => {
                let d = b - a;
                if default_is_float {
                    StataNum::from_f64(d)
                        .to_packed_float()
                        .to_stata_num()
                        .finite()
                } else {
                    StataNum::from_f64(d).finite()
                }
            }
            _ => None,
        })
        .collect();
    let mut vals_out: Vec<Option<f64>> = Vec::with_capacity(n_obs);
    for &seed in &stored_seeds[..period] {
        vals_out.push(seed);
    }
    for i in period..n_obs {
        let next = match (vals_out[i - 1], diffs[(i - 1) % period]) {
            (Some(prev), Some(st_val)) => {
                let sum = prev + st_val;
                if StataNum::from_f64(sum).is_missing() {
                    None
                } else {
                    storage = promote_fill_storage(storage, sum);
                    store_val(storage, sum)
                }
            }
            _ => None,
        };
        vals_out.push(next);
    }
    let out: Vec<StataNum> = vals_out
        .into_iter()
        .map(|opt| opt.map_or(MISSING, StataNum::from_f64))
        .collect();
    let col = numeric_column(storage, &out)?;
    let n_missing = (0..n_obs)
        .filter(|&row| col.get(row).is_none_or(|v| value_is_missing(&v)))
        .count();
    let mut var = StataVariable::new(&call.newvar, col);
    // Stata allocates the variable at the requested/default storage type (setting its default
    // display format) and then promotes storage during `replace` without changing the format.
    var.display_format = initial_storage.default_format().to_string();
    session.dataset_mut().add_variable(var)?;
    report_missing_count(session, n_missing);
    Ok(())
}

/// Sorts the members of a group by their keys, equal ones as they are. Only a single group is worth
/// several threads: many groups are shared out among them.
fn sort_keys_of_group(members: &mut [(u64, u32)], alone: bool, threads: usize) {
    #[cfg(not(target_arch = "wasm32"))]
    if alone
        && threads > 1
        && crate::parallel::is_worth_threads(
            members.len(),
            crate::parallel::PARALLEL_SORT_THRESHOLD,
        )
    {
        let sort = || sort_key_row_pairs_with_threads(members, true, threads);
        if crate::parallel::try_run_in_pool(threads, sort).is_some() {
            return;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (alone, threads);
    sort_key_row_pairs_with_threads(members, false, 1);
}

fn egen_rank(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    let Sample {
        rows,
        values,
        ids,
        n_groups,
    } = call.sample(session, |call| {
        eval_numeric_exp(session, &call.args, &call.mask)
    })?;
    let field = call.flag("field", 1);
    let track = call.flag("track", 1);
    let unique = call.flag("unique", 1);
    if u8::from(field) + u8::from(track) + u8::from(unique) > 1 {
        return Err(SessionError::syntax(
            "only one of field, track, and unique may be specified",
        ));
    }
    if u32::try_from(values.len()).is_err() {
        return Err(SessionError::runtime(901, "too many observations"));
    }
    // A key that is in the order of the numbers, and the place of the row.
    let numbers = (0..).zip(values.iter().zip(&ids));
    let numbers = numbers.filter_map(|(place, (value, &group))| {
        let key = stata_f64_sort_key(value.finite()?);
        Some((group, (key, place)))
    });
    let mut members: ByGroup<(u64, u32)> = ByGroup::new(n_groups, numbers);
    let threads = session.processors();
    members.for_each_group(threads, |members| {
        sort_keys_of_group(members, n_groups == 1, threads);
        let n = members.len();
        let mut first = 0;
        // The rank takes the place of the key.
        for equal in members.chunk_by_mut(|a, b| a.0 == b.0) {
            let behind = first + equal.len();
            for (place, member) in equal.iter_mut().enumerate() {
                let rank = if unique {
                    (first + place + 1) as f64
                } else if field {
                    (n - behind + 1) as f64
                } else if track {
                    (first + 1) as f64
                } else {
                    (first + 1 + behind) as f64 / 2.0
                };
                member.0 = rank.to_bits();
            }
            first = behind;
        }
    });
    let mut out = vec![MISSING; values.len()];
    for &(rank, place) in members.members() {
        out[place as usize] = StataNum::Finite(f64::from_bits(rank));
    }
    let storage = call.storage.unwrap_or(session.default_numeric_type());
    let opt_word = if field {
        "field "
    } else if track {
        "track "
    } else if unique {
        "unique "
    } else {
        ""
    };
    let has_by = !call.by_vars.is_empty();
    let pad = if call.if_expr.is_some() {
        2
    } else if call.has_in {
        3
    } else if !opt_word.is_empty() || has_by {
        4
    } else {
        6
    };
    let mut label = format!("{opt_word}rank of ({}){}", call.args, " ".repeat(pad));
    if has_by {
        label.push_str("by ");
        label.push_str(&call.by_vars.join(" "));
    }
    let _ = call.by_from_option;
    let col = call.column(rows, promoted_in_place(storage, &out), &out)?;
    add_promoted_column(session, &call.newvar, storage, col, Some(label))?;
    let missing = call.mask.len() - out.iter().filter(|value| !value.is_missing()).count();
    report_missing_count(session, missing);
    Ok(())
}

fn egen_row(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    if !call.by_vars.is_empty() {
        return Err(SessionError::runtime(
            190,
            format!("egen ... {}() may not be combined with by", call.func),
        ));
    }
    let vars = resolve_varlist_repeats(session.dataset(), &call.args)?;
    let percent = egen_percent(call)?;
    let ds = session.dataset();
    let strok = call.flag("strok", 3);
    let allow_strings = call.func == "rowmiss" || (call.func == "rownonmiss" && strok);
    let mut cols: Vec<&ColumnData> = Vec::with_capacity(vars.len());
    for name in &vars {
        let var = ds.variable(name).expect("resolved");
        if var.storage_type().is_string() && !allow_strings {
            return Err(SessionError::type_mismatch(format!(
                "{name} is a string variable"
            )));
        }
        cols.push(var.data());
    }
    let requested = call.storage.unwrap_or(session.default_numeric_type());
    if let Some(values) = rows::RowValues::new(call, &cols, percent, requested) {
        let (column, missing) = values.column(ds.n_obs(), session.processors());
        let mut var = StataVariable::new(&call.newvar, column);
        var.display_format = requested.default_format();
        session.dataset_mut().add_variable(var)?;
        report_missing_count(session, missing);
        return Ok(());
    }
    if let Some((storage, out)) = stepwise_row_values(call, &cols, requested)? {
        return add_row_variable(session, call, storage, requested, &out);
    }
    // Only a type of text is left.
    let out = vec![MISSING; ds.n_obs()];
    add_row_variable(session, call, requested, requested, &out)
}

/// Add the variable of a row function: its type may have been promoted, its display format is
/// still that of the requested type.
fn add_row_variable(
    session: &mut StataSession,
    call: &EgenCall,
    storage: StataStorageType,
    requested: StataStorageType,
    out: &[StataNum],
) -> Result<(), SessionError> {
    let mut var = StataVariable::new(&call.newvar, numeric_column(storage, out)?);
    var.display_format = requested.default_format();
    session.dataset_mut().add_variable(var)?;
    report_missing_generated(session, out);
    Ok(())
}

/// The row functions that build their variable one argument at a time, and the storage type they
/// end with. Black-box Stata 19.5: every step is stored in the type so far (`float` sums round
/// after each addition). The first argument (the last one of `rowfirst()`) is cast to the
/// requested type, so a `byte`, `int`, or `long` cuts off fractions and loses large values; each
/// further argument promotes the type when the result does not fit. `rowmin()` starts from missing
/// values instead. A row without any value gets the missing value of the first argument from
/// `rowlast()`, and that of the last one from `rowfirst()` and `rowmax()`. `None` for the
/// functions that only cast their result.
fn stepwise_row_values(
    call: &EgenCall,
    cols: &[&ColumnData],
    mut storage: StataStorageType,
) -> Result<Option<(StataStorageType, Vec<StataNum>)>, SessionError> {
    let func = call.func.as_str();
    if !["rowtotal", "rowmax", "rowmin", "rowfirst", "rowlast"].contains(&func) {
        return Ok(None);
    }
    let zero_missing = func == "rowtotal" && !call.flag("missing", 1);
    let keeps_code = !matches!(func, "rowtotal" | "rowmin");
    let argument = |col: &ColumnData, row: usize| match col.get_num(row) {
        _ if !call.mask[row] => MISSING,
        Some(value) if keeps_code || !value.is_missing() => value,
        _ if zero_missing => StataNum::Finite(0.0),
        _ => MISSING,
    };
    let mut cols = cols.to_vec();
    if func == "rowfirst" {
        cols.reverse();
    }
    let mut acc = vec![MISSING; call.mask.len()];
    for (step, col) in cols.iter().enumerate() {
        for (row, value) in acc.iter_mut().enumerate() {
            let new = argument(col, row);
            *value = match (*value, new) {
                _ if step == 0 => new,
                (StataNum::Finite(a), StataNum::Finite(b)) => StataNum::from_f64(match func {
                    "rowtotal" => a + b,
                    "rowmax" => a.max(b),
                    "rowmin" => a.min(b),
                    _ => b,
                }),
                (old @ StataNum::Finite(_), _) => old,
                (old, _) if zero_missing || (new.is_missing() && func != "rowmax") => old,
                _ => new,
            };
        }
        if step > 0 || func == "rowmin" {
            storage = promoted_in_place(storage, &acc);
        }
        match storage {
            StataStorageType::Double => {}
            StataStorageType::Float => {
                for value in &mut acc {
                    *value = value.to_packed_float().to_stata_num();
                }
            }
            _ => {
                let stored = numeric_column(storage, &acc)?;
                for (row, value) in acc.iter_mut().enumerate() {
                    *value = stored.get_num(row).unwrap_or(MISSING);
                }
            }
        }
    }
    Ok(Some((storage, acc)))
}

/// `egen newvar = anycount(varlist) | anymatch(varlist) | anyvalue(varname), values(numlist)`
fn egen_any(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    if !call.by_vars.is_empty() {
        return Err(SessionError::runtime(
            190,
            format!("egen ... {}() may not be combined with by", call.func),
        ));
    }
    let vals_raw = call
        .arg("values", 1)
        .ok_or_else(|| SessionError::syntax("values() option required"))?;
    let targets = parse_numlist(vals_raw)?;
    if targets.is_empty() {
        return Err(SessionError::syntax("values() option required"));
    }
    if targets.iter().any(|x| x.fract() != 0.0) {
        return Err(SessionError::runtime(
            126,
            "values() has noninteger elements",
        ));
    }
    let vars = resolve_varlist_repeats(session.dataset(), &call.args)?;
    if call.func == "anyvalue" && vars.len() != 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let ds = session.dataset();
    let mut cols: Vec<&ColumnData> = Vec::with_capacity(vars.len());
    for name in &vars {
        let var = ds.variable(name).expect("resolved");
        if var.storage_type().is_string() {
            return Err(SessionError::type_mismatch(format!(
                "{name} is a string variable"
            )));
        }
        cols.push(var.data());
    }
    let n_obs = ds.n_obs();
    let is_value = call.func == "anyvalue";
    let mut out = vec![
        if is_value {
            MISSING
        } else {
            StataNum::Finite(0.0)
        };
        n_obs
    ];
    for (row, slot) in out.iter_mut().enumerate() {
        if !call.mask[row] {
            continue;
        }
        if is_value {
            if let Some(StataNum::Finite(x)) = cols[0].get_num(row)
                && targets.contains(&x)
            {
                *slot = StataNum::from_f64(x);
            }
        } else {
            let mut cnt = 0usize;
            for col in &cols {
                if let Some(StataNum::Finite(x)) = col.get_num(row)
                    && targets.contains(&x)
                {
                    cnt += 1;
                }
            }
            *slot = if call.func == "anymatch" {
                StataNum::Finite(if cnt > 0 { 1.0 } else { 0.0 })
            } else {
                StataNum::Finite(cnt as f64)
            };
        }
    }
    // The indicator and the count ignore a requested type.
    let storage = call.storage.filter(|_| is_value).unwrap_or_else(|| {
        if is_value {
            session.default_numeric_type()
        } else if call.func == "anymatch" || vars.len() <= 100 {
            StataStorageType::Byte
        } else {
            StataStorageType::Int
        }
    });
    let vals_label: Vec<String> = targets.iter().map(|v| format!("{v:.0}")).collect();
    let names = vars.join(" ");
    let var_label = if is_value {
        // `anyvalue()` shows `values()` as typed (`1/3 5`), the other two the expanded list.
        let typed: Vec<&str> = vals_raw.split_whitespace().collect();
        format!("{} if {}", vars[0], typed.join(" "))
    } else {
        format!("{names} == {}", vals_label.join(" "))
    };
    add_promoted_var(session, &call.newvar, storage, &out, None)?;
    label_or_note(session, &call.newvar, var_label, &names)?;
    report_missing_generated(session, &out);
    Ok(())
}

/// Parse a numeric numlist (`0 10 20`, `0(10)30`, `1/4`).
pub(crate) fn parse_numlist(raw: &str) -> Result<Vec<f64>, SessionError> {
    const MAX_NUMLIST_LEN: usize = 16_384;
    let mut out = Vec::new();
    let cleaned = raw.replace(',', " ");
    for tok in cleaned.split_whitespace() {
        if let Some((a, b)) = tok.split_once('/') {
            let a: f64 = a.parse().map_err(|_| numlist_err(raw))?;
            let b: f64 = b.parse().map_err(|_| numlist_err(raw))?;
            if !a.is_finite() || !b.is_finite() {
                return Err(numlist_err(raw));
            }
            if b + 1e-9 >= a {
                let span = b - a;
                if !span.is_finite() || span > (MAX_NUMLIST_LEN as f64) {
                    return Err(SessionError::runtime(
                        123,
                        format!("numlist too long in {raw:?}"),
                    ));
                }
                let mut k = 0usize;
                loop {
                    let x = a + (k as f64);
                    if x > b + 1e-9 || (k > 0 && x == a + ((k - 1) as f64)) {
                        break;
                    }
                    if out.len() >= MAX_NUMLIST_LEN {
                        return Err(SessionError::runtime(
                            123,
                            format!("numlist too long in {raw:?}"),
                        ));
                    }
                    out.push(x);
                    k += 1;
                }
            }
        } else if let (Some(open), true) = (tok.find('('), tok.ends_with(')') || tok.contains(')'))
        {
            let close = tok.find(')').ok_or_else(|| numlist_err(raw))?;
            let start: f64 = tok[..open].parse().map_err(|_| numlist_err(raw))?;
            let step: f64 = tok[open + 1..close].parse().map_err(|_| numlist_err(raw))?;
            let end: f64 = tok[close + 1..].parse().map_err(|_| numlist_err(raw))?;
            if !start.is_finite() || !step.is_finite() || !end.is_finite() || step == 0.0 {
                return Err(numlist_err(raw));
            }
            let est_steps = (end - start) / step;
            if est_steps >= 0.0 && (!est_steps.is_finite() || est_steps > (MAX_NUMLIST_LEN as f64))
            {
                return Err(SessionError::runtime(
                    123,
                    format!("numlist too long in {raw:?}"),
                ));
            }
            let mut k = 0usize;
            loop {
                let x = start + (k as f64) * step;
                if !((step > 0.0 && x <= end + 1e-9) || (step < 0.0 && x >= end - 1e-9)) {
                    break;
                }
                if k > 0 && x == start + ((k - 1) as f64) * step {
                    break;
                }
                if out.len() >= MAX_NUMLIST_LEN {
                    return Err(SessionError::runtime(
                        123,
                        format!("numlist too long in {raw:?}"),
                    ));
                }
                out.push(x);
                k += 1;
            }
        } else {
            let val: f64 = tok.parse().map_err(|_| numlist_err(raw))?;
            if !val.is_finite() {
                return Err(numlist_err(raw));
            }
            if out.len() >= MAX_NUMLIST_LEN {
                return Err(SessionError::runtime(
                    123,
                    format!("numlist too long in {raw:?}"),
                ));
            }
            out.push(val);
        }
    }
    Ok(out)
}

fn numlist_err(raw: &str) -> SessionError {
    SessionError::runtime(121, format!("invalid numlist {raw:?}"))
}

/// `x` as a new variable of the default type holds it: .7 is .69999999 and 2e38 is missing unless
/// `set type double` is in effect.
fn in_default_type(session: &StataSession, x: StataNum) -> StataNum {
    match session.default_numeric_type() {
        StataStorageType::Float => x.to_packed_float().to_stata_num(),
        _ => x,
    }
}

/// Whether the argument of `cut()` is one variable: `x`, `(x)`, `L.x`, `c.x`, `1.x`, `c.x#c.z`.
/// A name that is not a variable is r(111), and a text variable r(109).
fn is_cut_variable(session: &StataSession, arg: &str) -> Result<bool, SessionError> {
    let mut inner = arg.trim();
    while let Some(rest) = inner.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        inner = rest.trim();
    }
    let names = |text: &str| {
        let (operators, name) = text.rsplit_once('.').unwrap_or(("", text));
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '.';
        operators.chars().all(plain) && is_confirmed_name(name)
    };
    if inner.contains(char::is_whitespace) && inner.split_whitespace().all(names) {
        let text = format!("variable {arg} not found");
        return Err(SessionError::runtime(111, text));
    }
    let data = session.dataset();
    for term in inner.split('#') {
        if !names(term) {
            return Ok(false);
        }
        let name = term.rsplit('.').next().unwrap_or(term);
        match crate::dataset::ts_ops::resolve_ts_base_var_index(data, name) {
            Ok(at) if !data.variables()[at].storage_type().is_string() => {}
            Ok(_) if name.len() == inner.len() => {
                return Err(SessionError::type_mismatch("type mismatch"));
            }
            Err(error) if session.scalar(name).is_none() && name != "_cons" => return Err(error),
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// The rows of the variable that `cut()` divides, or nothing if its argument is not a variable.
/// Black-box Stata 19.5: it copies them into a variable of the default type first.
fn cut_values(session: &StataSession, arg: &str) -> Result<Option<Vec<StataNum>>, SessionError> {
    if !is_cut_variable(session, arg)? {
        // Names and types are checked before the options, without a draw of random numbers.
        let ast = parse_expr(arg)?;
        let numbers = crate::runtime::expr::BoundNumExpr::compile(&ast, session, None, true);
        if numbers.is_none() && session.dataset().n_obs() > 0 {
            eval_expr(&ast, session, Some(0))?.as_num()?;
        }
        return Ok(None);
    }
    let mut values = eval_numeric_exp_opt(session, arg, None)?;
    for value in &mut values {
        *value = in_default_type(session, *value);
    }
    Ok(Some(values))
}

/// A name for the value labels of `newvar`: its own, or if a label has that name, its own with
/// another last letter (black-box: `nea`, `neb`, ... for `new`). The other label stays as it is.
fn free_label_name(session: &StataSession, newvar: &str) -> Result<String, SessionError> {
    let taken = |name: &str| session.dataset().value_labels().contains_key(name);
    let last = newvar.char_indices().last();
    let stem = last.map_or("", |(at, _)| &newvar[..at]);
    let letters = ('a'..='z').chain('0'..='9').chain('A'..='Z');
    let free = std::iter::once(newvar.to_string())
        .chain(letters.map(|c| format!("{stem}{c}")))
        .find(|name| !taken(name));
    match free {
        // `0` is no name.
        Some(name) if name.starts_with(|c: char| c.is_ascii_digit()) => {
            Err(SessionError::syntax(format!("{name} invalid name")))
        }
        Some(name) => Ok(name),
        None => {
            let text = format!("label {newvar} already defined");
            Err(SessionError::runtime(180, text))
        }
    }
}

fn egen_cut(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    if !call.by_vars.is_empty() {
        return Err(SessionError::runtime(
            190,
            "egen ... cut() may not be combined with by",
        ));
    }
    let values = cut_values(session, &call.args)?;
    let icodes = call.flag("icodes", 6);
    let want_label = call.flag("label", 5);
    let at = call
        .arg("at", 2)
        .filter(|list| !list.trim().is_empty())
        .map(crate::runtime::ado_loader::ascending_numlist)
        .transpose()?;
    let Some(values) = values else {
        return Err(SessionError::syntax(format!("{} invalid name", call.args)));
    };
    let ngroups = call
        .arg("group", 5)
        .map(|g| {
            g.trim()
                .parse::<f64>()
                .ok()
                .filter(|k| k.fract() == 0.0 && (2.0..=values.len() as f64 + 1.0).contains(k))
                .map(|k| k as usize)
                .ok_or_else(|| SessionError::syntax(format!("group({g}) invalid")))
        })
        .transpose()?;
    let selected = || {
        let rows = values.iter().zip(&call.mask);
        rows.filter_map(|(v, &on)| if on { v.finite() } else { None })
    };
    let (breaks, codes) = match (at, ngroups) {
        (Some(_), Some(_)) | (None, None) => {
            return Err(SessionError::syntax("egen cut() requires at() or group()"));
        }
        // `at()` yields left endpoints unless `icodes`/`label` ask for 0-based codes.
        (Some(breaks), None) => (breaks, icodes || want_label),
        // `group(#)` always yields codes; breaks are the minimum of all rows, selected or not, the
        // interior percentiles, and the maximum plus one.
        (None, Some(k)) => {
            let mut sorted: Vec<f64> = selected().collect();
            sorted.sort_by(f64::total_cmp);
            let Some(&highest) = sorted.last() else {
                return Err(SessionError::runtime(2000, "no observations"));
            };
            let lowest = values.iter().filter_map(|v| v.finite());
            let mut breaks = vec![lowest.fold(f64::INFINITY, f64::min)];
            let inner = (1..k).filter_map(|g| percentile(&sorted, 100.0 * g as f64 / k as f64));
            let inner = inner.map(|at| in_default_type(session, StataNum::Finite(at)));
            breaks.extend(inner.filter_map(StataNum::finite));
            breaks.push(highest + 1.0);
            (breaks, true)
        }
    };
    let mut out = vec![MISSING; values.len()];
    for (row, slot) in out.iter_mut().enumerate() {
        let (true, StataNum::Finite(x)) = (call.mask[row], values[row]) else {
            continue;
        };
        let above = breaks.partition_point(|&at| at <= x);
        // Above 2^53 the maximum plus one is the maximum, which then is a group of its own.
        if above > 0 && (above < breaks.len() || ngroups.is_some()) {
            *slot = StataNum::from_f64(if codes {
                (above - 1) as f64
            } else {
                breaks[above - 1]
            });
        }
    }
    let label_name = want_label.then(|| free_label_name(session, &call.newvar));
    let label_name = label_name.transpose()?;
    let storage = call.storage.unwrap_or(session.default_numeric_type());
    add_promoted_var(session, &call.newvar, storage, &out, None)?;
    if let Some(name) = label_name {
        let text = |at: f64| {
            let shown = crate::runtime::expr_ext::format_display(StataNum::from_f64(at), "%9.0g");
            format!("{}-", shown.unwrap_or_default().trim())
        };
        let labels: BTreeMap<i32, String> = (0..).zip(breaks.iter().map(|&at| text(at))).collect();
        let data = session.dataset_mut();
        data.define_value_label(name.clone(), labels);
        data.set_variable_value_label(&call.newvar, Some(name))?;
    }
    report_missing_generated(session, &out);
    Ok(())
}

// =============================================================================================
// summarize (detail and/or weights)
// =============================================================================================

/// True when `summarize` needs this module: `detail` or a weight clause.
#[must_use]
pub fn summarize_needs_extended(rest: &str) -> bool {
    let (main, opts_raw) = split_options(rest);
    let detail = parse_options(opts_raw)
        .is_ok_and(|opts| opts.iter().any(|o| opt_matches(&o.name, "detail", 1)));
    detail || main.contains('[')
}

/// The weight of every selected row. A missing one is the number that Stata stores for it: sums
/// of weights order the levels of `ib(freq).g`, and two missing ones are above a single one.
/// Only the selected rows are evaluated.
fn row_weights(
    session: &StataSession,
    weight: &WeightSpec,
    selection: &RowSelection,
) -> Result<Vec<(usize, f64)>, SessionError> {
    let ast = parse_expr(&weight.expr)?;
    let bound = BoundNumExpr::compile(&ast, session, None, false);
    let ctx = BoundEvalCtx::from_session(session);
    let mut out = Vec::new();
    let mut err: Option<SessionError> = None;
    selection.for_each_row(|row| {
        if err.is_some() {
            return;
        }
        let value = match &bound {
            Some(b) => Ok(b.eval_pure(&ctx, row)),
            None => eval_expr(&ast, session, Some(row)).and_then(|v| v.as_num()),
        };
        match value {
            Ok(StataNum::Finite(x)) if x < 0.0 => {
                err = Some(SessionError::runtime(402, "negative weights encountered"));
            }
            Ok(StataNum::Finite(x)) if weight.kind == WeightKind::Frequency && x.fract() != 0.0 => {
                err = Some(SessionError::runtime(
                    401,
                    "may not use noninteger frequency weights",
                ));
            }
            Ok(StataNum::Finite(x)) => out.push((row, x)),
            Ok(StataNum::Missing(tag)) => out.push((row, PackedDouble::missing(tag).raw())),
            Err(e) => err = Some(e),
        }
    });
    err.map_or(Ok(out), Err)
}

/// Execute `summarize [varlist] [if] [in] [weight] [, detail meanonly format]`.
pub fn exec_summarize_extended(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // The columns of `L.g` in `i.L.g` or `L(1/2)g#h` last as long as the command.
    crate::dataset::ts_ops::with_ts_columns(session, true, |session| {
        summarize_extended(session, rest)
    })
}

fn summarize_extended(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    let mut detail = false;
    let mut meanonly = false;
    let mut style = SummaryStyle::default();
    for opt in &opts {
        if opt_matches(&opt.name, "detail", 1) {
            detail = true;
        } else if opt_matches(&opt.name, "meanonly", 4) {
            meanonly = true;
        } else if !style.read(opt)? && !opt_matches(&opt.name, "display", 4) {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    if detail && meanonly {
        return Err(SessionError::syntax(
            "options detail and meanonly may not be combined",
        ));
    }
    let (body, weight) = extract_weight_clause(main)?;
    if let Some(w) = &weight
        && detail
        && matches!(w.kind, WeightKind::Probability | WeightKind::Importance)
    {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    if let Some(w) = &weight
        && w.kind == WeightKind::Probability
    {
        return Err(SessionError::runtime(101, "pweights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let selection = eval_row_selection(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = weight.as_ref().map(|w| row_weights(session, w, &selection));
    // An unknown variable is reported before a bad weight.
    let by_row = weights.as_ref().and_then(|w| w.as_deref().ok());
    let sum_cols = resolve_summarize_columns(session, &varlist_raw, &selection, by_row)?;
    let mut sel_weights = weights.transpose()?;
    if let Some(rows) = &mut sel_weights {
        rows.retain(|&(_, w)| w > 0.0 && w < PackedDouble::MISSING_DOT.raw());
    }
    let kind = weight.as_ref().map(|w| w.kind);

    let emit_output = !meanonly && session.output_enabled();
    // `detail` sorts the numbers of each variable, seen or not.
    let sum_cols = if emit_output || detail {
        &sum_cols[..]
    } else {
        &sum_cols[sum_cols.len().saturating_sub(1)..]
    };
    let data = session.dataset();
    let columns: Vec<Option<&ColumnData>> = sum_cols.iter().map(|item| item.column(data)).collect();
    let rows = (sel_weights.as_ref()).map_or_else(|| selection.count(), Vec::len);
    let work = Work {
        numbers: sum_cols.len() * rows,
        shared_from: 1 << 18,
        held: rows,
    };
    let need = summary_need(detail, meanonly);
    let summaries = in_turn(session.processors(), sum_cols.len(), &work, |lists, k| {
        let is_read = emit_output || k + 1 == sum_cols.len();
        let values = match &sum_cols[k] {
            SummarizeCol::Virtual { values, .. } => values.as_slice(),
            SummarizeCol::Var(_) => &[],
        };
        if let Some((weights, kind)) = sel_weights.as_deref().zip(kind) {
            let pairs = if let Some(column) = columns[k] {
                lists.weighted(column, weights)
            } else {
                lists.weighted.clear();
                lists.weighted.extend(with_weights(values, weights));
                &mut lists.weighted
            };
            let sorted = values_behind_sort(detail, pairs.iter().map(|pair| pair.0));
            let stats =
                is_read.then(|| detail_stats(Numbers::Weighted(pairs, kind), need, emit_output));
            (sorted, stats)
        } else {
            let numbers = if let Some(column) = columns[k] {
                lists.plain(column, &selection)
            } else {
                lists.plain.clear();
                lists
                    .plain
                    .extend(values.iter().filter_map(|(_, value)| *value));
                &mut lists.plain
            };
            let sorted = values_behind_sort(detail, numbers.iter().copied());
            let stats = is_read.then(|| detail_stats(Numbers::Plain(numbers), need, emit_output));
            (sorted, stats)
        }
    });
    let mut table = (emit_output && !detail && !sum_cols.is_empty())
        .then(|| SummaryTable::new(session, style, has_weight_column(kind)));
    let mut last: Option<DetailStats> = None;
    for (item, (sorted, stats)) in sum_cols.iter().zip(summaries) {
        session.skip_sort(sorted);
        let Some(stats) = stats else { continue };
        let (name, row) = (item.name(), item.row());
        if row == CellRow::Hidden {
        } else if let Some(table) = &mut table {
            table.row(session, name, row, stats.counts(kind), stats.shown());
        } else if emit_output {
            print_detail(session, style, name, &stats);
        }
        last = Some(stats);
    }
    post_summarize_extended_r(session, last, kind, detail, meanonly);
    Ok(())
}

/// The numbers that a sort of `values` takes if `detail` asks for one, as
/// [`StataSession::inner_value_sort`] counts them.
fn values_behind_sort(detail: bool, values: impl Iterator<Item = f64>) -> usize {
    if detail {
        Run::of(values).numbers_of_sort()
    } else {
        0
    }
}

/// The values of a factor term that are not missing, with the weights of their rows. Both lists
/// rise with the rows.
fn with_weights<'a>(
    values: &'a [(usize, Option<f64>)],
    weights: &'a [(usize, f64)],
) -> impl Iterator<Item = (f64, f64)> + 'a {
    let mut left = weights.iter().peekable();
    values.iter().filter_map(move |&(row, value)| {
        while left.next_if(|(other, _)| *other < row).is_some() {}
        let (_, weight) = left.next_if(|(other, _)| *other == row)?;
        Some((value?, *weight))
    })
}

/// Fast single-variable weighted/unweighted summarize directly over a pre-resolved column and
/// `RowSelection` (used by cached loop templates in `stmt_cache.rs`, `OPT-23`).
pub(crate) fn exec_summarize_single_bound(
    session: &mut StataSession,
    var_idx: usize,
    weight_col: Option<(usize, WeightKind)>,
    selection: &RowSelection,
    detail: bool,
    meanonly: bool,
) -> Result<(), SessionError> {
    let emit_output = !meanonly && session.output_enabled();
    let kind = weight_col.map(|(_, k)| k);
    let mut lists = Lists::default();
    let pairs = &mut lists.weighted;
    let mut err: Option<SessionError> = None;
    {
        let vars = session.dataset().variables();
        let var = &vars[var_idx];
        let is_num = var.storage_type().is_numeric();
        let col = var.data();
        match weight_col {
            Some((w_idx, w_kind)) => {
                let w_col = vars[w_idx].data();
                selection.for_each_row(|row| {
                    if err.is_some() {
                        return;
                    }
                    if let Some(StataNum::Finite(w)) = w_col.get_num(row) {
                        if w < 0.0 {
                            err = Some(SessionError::runtime(402, "negative weights encountered"));
                            return;
                        }
                        if w_kind == WeightKind::Frequency && w.fract() != 0.0 {
                            err = Some(SessionError::runtime(
                                401,
                                "may not use noninteger frequency weights",
                            ));
                            return;
                        }
                        if w > 0.0
                            && is_num
                            && let Some(StataNum::Finite(x)) = col.get_num(row)
                        {
                            pairs.push((x, w));
                        }
                    }
                });
            }
            None => {
                lists.plain(col, selection);
            }
        }
    }
    if let Some(e) = err {
        return Err(e);
    }
    let need = summary_need(detail, meanonly);
    let (sorted, stats) = if let Some(kind) = kind {
        let pairs = &mut lists.weighted[..];
        let sorted = values_behind_sort(detail, pairs.iter().map(|pair| pair.0));
        let numbers = Numbers::Weighted(pairs, kind);
        (sorted, detail_stats(numbers, need, emit_output))
    } else {
        let numbers = &mut lists.plain[..];
        let sorted = values_behind_sort(detail, numbers.iter().copied());
        let numbers = Numbers::Plain(numbers);
        (sorted, detail_stats(numbers, need, emit_output))
    };
    session.skip_sort(sorted);
    if emit_output {
        let name = session.dataset().variables()[var_idx].name.clone();
        let style = SummaryStyle::default();
        if detail {
            print_detail(session, style, &name, &stats);
        } else {
            let mut table = SummaryTable::new(session, style, has_weight_column(kind));
            let counts = stats.counts(kind);
            table.row(session, &name, CellRow::Numbers, counts, stats.shown());
        }
    }
    post_summarize_extended_r(session, Some(stats), kind, detail, meanonly);
    Ok(())
}

fn post_summarize_extended_r(
    session: &mut StataSession,
    last: Option<DetailStats>,
    kind: Option<WeightKind>,
    detail: bool,
    meanonly: bool,
) {
    let rr = session.r_returns_mut();
    rr.clear();
    let stats = last.unwrap_or_else(|| {
        let need = summary_need(detail, meanonly);
        detail_stats(Numbers::Plain(&mut []), need, false)
    });
    rr.set_scalar("N", StataScalar::from_f64(stats.counts(kind)[0]));
    rr.set_scalar("sum_w", StataScalar::from_f64(stats.sum_w));
    if stats.count > 0 {
        rr.set_scalar("mean", scalar_or_missing(stats.mean));
        if !meanonly {
            rr.set_scalar("Var", scalar_or_missing(stats.var));
            rr.set_scalar("sd", scalar_or_missing(stats.var.map(f64::sqrt)));
        }
        rr.set_scalar("min", scalar_or_missing(stats.min));
        rr.set_scalar("max", scalar_or_missing(stats.max));
        rr.set_scalar("sum", StataScalar::from_f64(stats.sum));
        if detail {
            rr.set_scalar("skewness", scalar_or_missing(stats.skewness));
            rr.set_scalar("kurtosis", scalar_or_missing(stats.kurtosis));
            for (p, v) in &stats.pctiles {
                rr.set_scalar(format!("p{p}"), scalar_or_missing(*v));
            }
        }
    } else {
        rr.set_scalar("sum", StataScalar::Float(0.0));
    }
}

const DETAIL_PCTILES: [u32; 9] = [1, 5, 10, 25, 50, 75, 90, 95, 99];

/// Moments and percentiles of one column (`summarize`, `tabstat`).
pub(crate) struct DetailStats {
    count: usize,
    pub(crate) n: f64,
    pub(crate) sum_w: f64,
    pub(crate) sum: f64,
    pub(crate) mean: Option<f64>,
    pub(crate) var: Option<f64>,
    pub(crate) min: Option<f64>,
    pub(crate) max: Option<f64>,
    pub(crate) skewness: Option<f64>,
    pub(crate) kurtosis: Option<f64>,
    pub(crate) pctiles: Vec<(u32, Option<f64>)>,
    /// The first and the last four of the sorted values.
    pub(crate) ends: Vec<f64>,
}

impl DetailStats {
    /// The observations and the sum of the weights. Black-box Stata 19.5: `iweight`s do not count
    /// as observations.
    fn counts(&self, kind: Option<WeightKind>) -> [f64; 2] {
        let is_importance = kind == Some(WeightKind::Importance);
        let n = if is_importance {
            self.count as f64
        } else {
            self.n
        };
        [n, self.sum_w]
    }

    /// The numbers of a row of the table of `summarize`.
    fn shown(&self) -> [Option<f64>; 4] {
        [self.mean, self.var.map(f64::sqrt), self.min, self.max]
    }
}

fn has_weight_column(kind: Option<WeightKind>) -> bool {
    kind.is_some_and(|kind| kind != WeightKind::Frequency)
}

/// The moments that [`detail_stats`] computes; each includes the ones before.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub(crate) enum Moments {
    Mean,
    Variance,
    /// Skewness and kurtosis.
    Shape,
}

/// What [`detail_stats`] computes besides count, sum, mean and range.
#[derive(Clone, Copy)]
pub(crate) struct Need<'a> {
    pub(crate) moments: Moments,
    pub(crate) percentiles: &'a [u32],
}

impl Need<'_> {
    /// All of `summarize, detail`.
    pub(crate) const DETAIL: Self = Self {
        moments: Moments::Shape,
        percentiles: &DETAIL_PCTILES,
    };

    pub(crate) const VARIANCE: Self = Self {
        moments: Moments::Variance,
        percentiles: &[],
    };
}

fn summary_need(detail: bool, meanonly: bool) -> Need<'static> {
    match (detail, meanonly) {
        (true, _) => Need::DETAIL,
        (false, true) => Need {
            moments: Moments::Mean,
            percentiles: &[],
        },
        (false, false) => Need::VARIANCE,
    }
}

/// The numbers of a variable for [`detail_stats`], which may change their order.
pub(crate) enum Numbers<'a> {
    /// Each counts once.
    Plain(&'a mut [f64]),
    /// With their weights.
    Weighted(&'a mut [(f64, f64)], WeightKind),
}

/// Black-box Stata 19.5 (every bit of the count, sum, mean and variance over 180 samples): the
/// products are rounded, their sum is compensated and rounded once. `tabstat` and
/// `summarize, detail` agree in every bit.
pub(crate) fn detail_stats(numbers: Numbers<'_>, need: Need<'_>, need_ends: bool) -> DetailStats {
    match numbers {
        Numbers::Plain(values) => {
            let once = values.iter().map(|&x| (x, 1.0));
            let mut stats = moments_of(once, values.len(), None, need.moments);
            if !need.percentiles.is_empty() {
                place_percentiles(values, need.percentiles, need_ends);
                let known = |p: &u32| {
                    let value =
                        (!values.is_empty()).then(|| detail_percentile(values, f64::from(*p)));
                    (*p, value)
                };
                stats.pctiles = need.percentiles.iter().map(known).collect();
                if need_ends {
                    stats.ends = ends_of(values.len(), |place| values[place]);
                }
            }
            stats
        }
        // Stata's boundary tolerance applies only when a weight was given.
        Numbers::Weighted(pairs, kind) => {
            let weighted = pairs.iter().copied();
            let mut stats = moments_of(weighted, pairs.len(), Some(kind), need.moments);
            if !need.percentiles.is_empty() {
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let percentile = |p: u32| weighted_percentile(pairs, stats.sum_w, f64::from(p));
                let known = |p: &u32| (*p, Some(percentile(*p)).filter(|x| !x.is_nan()));
                stats.pctiles = need.percentiles.iter().map(known).collect();
                if need_ends {
                    stats.ends = ends_of(pairs.len(), |place| pairs[place].0);
                }
            }
            stats
        }
    }
}

/// The first and the last four of `count` sorted values, or all of up to eight.
fn ends_of(count: usize, value: impl Fn(usize) -> f64) -> Vec<f64> {
    let behind = count.saturating_sub(4).max(4.min(count));
    (0..4.min(count)).chain(behind..count).map(value).collect()
}

/// All but the percentiles, from values with their weights (1 where `kind` is `None`).
#[inline(always)]
fn moments_of(
    pairs: impl Iterator<Item = (f64, f64)> + Clone,
    count: usize,
    kind: Option<WeightKind>,
    moments: Moments,
) -> DetailStats {
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    let [sum, sum_of_w] = compensated_sums(pairs.clone().map(|(x, w)| {
        min_v = if x < min_v { x } else { min_v };
        max_v = if x > max_v { x } else { max_v };
        [x * w, w]
    }));
    let sum_w = kind.map_or(count as f64, |_| sum_of_w);
    let n = match kind {
        Some(WeightKind::Frequency | WeightKind::Importance) => sum_w,
        _ => count as f64,
    };
    let mean = (count > 0 && sum_w > 0.0).then(|| sum / sum_w);
    // Weighted means of powers of the deviation from the mean. One observation has no spread,
    // though `x * w / w` may miss `x` by a bit.
    let powers = mean.filter(|_| n > 1.0).map(|mu| {
        let square = |x: f64, w: f64| w * (x - mu) * (x - mu);
        match moments {
            Moments::Mean => [None; 3],
            Moments::Variance => {
                let [m2] = compensated_sums(pairs.map(|(x, w)| [square(x, w)]));
                [Some(m2 / sum_w), None, None]
            }
            Moments::Shape => compensated_sums(pairs.map(|(x, w)| {
                let square = square(x, w);
                let cube = square * (x - mu);
                [square, cube, cube * (x - mu)]
            }))
            .map(|sum| Some(sum / sum_w)),
        }
    });
    let [m2, m3, m4] = powers.unwrap_or_default();
    let var = m2.map(|m2| m2 * (n / (n - 1.0)));
    let shape = m2.filter(|m2| *m2 > 0.0);
    let skewness = shape.zip(m3).map(|(m2, m3)| m3 / m2.powf(1.5));
    let kurtosis = shape.zip(m4).map(|(m2, m4)| m4 / (m2 * m2));
    DetailStats {
        count,
        n,
        sum_w,
        sum,
        mean,
        var,
        min: (count > 0).then_some(min_v),
        max: (count > 0).then_some(max_v),
        skewness,
        kurtosis,
        pctiles: Vec::new(),
        ends: Vec::new(),
    }
}

// =============================================================================================
// Value labels: `label data|variable|define|values|copy|drop|dir|list`
// =============================================================================================

/// Value-label code of system missing `.` (`.a` = `+1`, …, `.z` = `+26` = `2147483647`).
const FIRST_MISSING_CODE: i32 = 2_147_483_621;

fn missing_label_code(m: StataMissing) -> i32 {
    let tag = m.as_str().as_bytes();
    if tag.len() < 2 {
        FIRST_MISSING_CODE
    } else {
        FIRST_MISSING_CODE + i32::from(tag[1] - b'a') + 1
    }
}

fn label_code_text(code: i32) -> String {
    if code >= FIRST_MISSING_CODE {
        let idx = code - FIRST_MISSING_CODE;
        if idx == 0 {
            ".".to_string()
        } else {
            format!(".{}", char::from(b'a' + u8::try_from(idx - 1).unwrap_or(0)))
        }
    } else {
        code.to_string()
    }
}

/// Integer key under which `v` is looked up in a value label.
pub(crate) fn label_key(v: StataNum) -> Option<i32> {
    match v {
        StataNum::Finite(x)
            if x.fract() == 0.0 && x >= -2_147_483_647.0 && x < f64::from(FIRST_MISSING_CODE) =>
        {
            Some(x as i32)
        }
        StataNum::Finite(_) => None,
        StataNum::Missing(m) => Some(missing_label_code(m)),
    }
}

/// As much of a label as `decode` and `egen, concat()` keep: at most `max` bytes, and no part of a
/// letter.
fn first_bytes_of_label(text: &[u8], max: usize) -> &[u8] {
    let len = match std::str::from_utf8(text) {
        Ok(text) => text.floor_char_boundary(max),
        Err(_) => text.len().min(max),
    };
    &text[..len]
}

pub(crate) fn lookup_value_label<'a>(
    ds: &'a StataDataset,
    var: &StataVariable,
    v: StataNum,
) -> Option<&'a str> {
    let name = var.value_label_name.as_deref()?;
    let key = label_key(v)?;
    ds.value_labels().get(name)?.get(&key).map(String::as_str)
}

fn lookup_value_label_bytes<'a>(
    ds: &'a StataDataset,
    var: &StataVariable,
    v: StataNum,
) -> Option<&'a [u8]> {
    let name = var.value_label_name.as_deref()?;
    let key = label_key(v)?;
    ds.value_label_entry_bytes(name, key)
}

/// Parse a code in `label define`: an integer or an extended missing value `.a`–`.z`.
fn parse_label_code(tok: &str) -> Result<i32, SessionError> {
    if let Some(m) = StataMissing::parse_tag(tok) {
        if matches!(m, StataMissing::Dot) {
            return Err(SessionError::runtime(198, "may not label ."));
        }
        return Ok(missing_label_code(m));
    }
    let x: f64 = tok
        .parse()
        .map_err(|_| SessionError::runtime(198, format!("{tok} invalid value")))?;
    if x.fract() != 0.0 || !(-2_147_483_647.0..f64::from(FIRST_MISSING_CODE)).contains(&x) {
        return Err(SessionError::runtime(
            198,
            "may not label noninteger values",
        ));
    }
    Ok(x as i32)
}

/// Text argument decoded from kernel-escaped `byte_text` into exact raw bytes for dataset
/// metadata storage (so valid UTF-8 including literal `U+10FF41` stays plain UTF-8 and raw
/// non-UTF-8 bytes round-trip losslessly).
fn text_argument_bytes(raw: &str) -> Result<Vec<u8>, SessionError> {
    let t = raw.trim();
    let unquoted = if t.starts_with('"') || t.starts_with("`\"") {
        unquote_stata_string(t)?
    } else {
        t.to_string()
    };
    Ok(crate::byte_text::text_to_bytes(&unquoted).into_owned())
}

fn label_max_len(ds: &StataDataset, name: &str) -> usize {
    let raw = ds.value_label_raw_bytes_map(name);
    ds.value_labels()
        .get(name)
        .and_then(|m| {
            m.iter()
                .map(|(code, text)| raw.and_then(|r| r.get(code)).map_or(text.len(), Vec::len))
                .max()
        })
        .unwrap_or(0)
}

/// A `%W.D` or `%W,D` format with a `g`, `f`, or `e` conversion widened to `width` when narrower. Black-box
/// Stata 19.5: the widened format loses the `-` (left) and `0` (zero fill) flags.
pub(crate) fn widened_label_format(fmt: &str, width: usize) -> Option<String> {
    let body = fmt.strip_prefix('%')?;
    let body = body.strip_prefix('-').unwrap_or(body);
    let (w, decimals) = body.split_at(body.find(['.', ','])?);
    let tail = &decimals[1..];
    let conv = tail.trim_start_matches(|c: char| c.is_ascii_digit());
    if conv.len() == tail.len() || !matches!(conv, "g" | "gc" | "f" | "fc" | "e") {
        return None;
    }
    let w: usize = w.parse().ok()?;
    (width > w).then(|| format!("%{width}{decimals}"))
}

/// Widen the display formats of numeric variables using value label `label_name` so the
/// longest label fits (Stata's default "fix" behavior of `label define` / `label values`).
pub(crate) fn fix_label_formats(ds: &mut StataDataset, label_name: &str, only_var: Option<&str>) {
    // The label is read only when a variable uses it: label files define it line by line first.
    let mut width = None;
    let targets: Vec<(String, String)> = ds
        .variables()
        .iter()
        .filter(|v| {
            v.storage_type().is_numeric()
                && v.value_label_name.as_deref() == Some(label_name)
                && only_var.is_none_or(|o| o == v.name)
        })
        .filter_map(|v| {
            let width = *width.get_or_insert_with(|| label_max_len(ds, label_name));
            widened_label_format(&v.display_format, width).map(|f| (v.name.clone(), f))
        })
        .collect();
    for (name, f) in targets {
        let _ = ds.set_variable_format(&name, f);
    }
}

/// The first word, which a quote ends as well as a blank (`label variable x"text"`), and the rest.
fn split_first_word(s: &str) -> (&str, &str) {
    let t = s.trim_start();
    let ends = |(at, c): (usize, char)| c.is_whitespace() || at > 0 && starts_quote(&t[at..]);
    match t.char_indices().find(|&end| ends(end)).map(|(at, _)| at) {
        Some(i) => (&t[..i], t[i..].trim()),
        None => (t, ""),
    }
}

fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn exec_label(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (sub, tail) = split_first_word(rest);
    let sub_l = sub.to_ascii_lowercase();
    if sub_l.is_empty() {
        return Err(SessionError::syntax("label: subcommand required"));
    }
    if opt_matches(&sub_l, "data", 2) {
        let bytes = text_argument_bytes(tail)?;
        let truncated = crate::byte_text::truncate_label_bytes(&bytes, 80);
        session
            .dataset_mut()
            .set_dataset_label_bytes((!truncated.is_empty()).then_some(truncated));
        return Ok(());
    }
    if opt_matches(&sub_l, "variable", 3) {
        return label_variable(session, tail);
    }
    if opt_matches(&sub_l, "define", 2) {
        return label_define(session, tail);
    }
    if opt_matches(&sub_l, "values", 3) {
        return label_values(session, tail);
    }
    match sub_l.as_str() {
        "copy" => label_copy(session, tail),
        "drop" => label_drop(session, tail),
        "dir" => label_dir(session),
        "l" | "li" | "lis" | "list" => label_list(session, tail),
        "lang" | "langu" | "langua" | "languag" | "language" => label_language(session, tail),
        "save" => label_save(session, tail),
        _ => Err(SessionError::syntax(format!(
            "invalid label subcommand {sub}"
        ))),
    }
}

fn label_variable(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (var_tok, text_raw) = split_first_word(tail);
    if var_tok.is_empty() {
        return Err(SessionError::runtime(100, "varname required"));
    }
    let vars = resolve_varlist(session.dataset(), var_tok, false)?;
    if vars.len() != 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let bytes = text_argument_bytes(text_raw)?;
    let truncated = crate::byte_text::truncate_label_bytes(&bytes, 80);
    let ds = session.dataset_mut();
    // Black-box Stata 19.5: the label that the variable has already leaves `c(changed)` at 0.
    let var = ds.variable(&vars[0]);
    if var
        .and_then(StataVariable::label_raw_bytes)
        .unwrap_or_default()
        == truncated
    {
        return Ok(());
    }
    ds.set_variable_label_bytes(&vars[0], (!truncated.is_empty()).then_some(truncated))
}

/// Split `label define` tokens allowing a numeric value immediately adjacent to a quote
/// (`1"single_never"`, `2"<750"`, `1`"text"'`), as Stata 19.5 accepts. A quote that is never
/// closed ends with the input.
fn split_label_define_tokens(input: &str) -> Result<Vec<String>, SessionError> {
    Ok(crate::commands::split_tokens(input, true).0)
}

fn label_define(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let opts = parse_options(opts_raw)?;
    let (mut add, mut modify, mut replace, mut nofix) = (false, false, false, false);
    for o in &opts {
        match o.name.to_ascii_lowercase().as_str() {
            "add" => add = true,
            "modify" => modify = true,
            "replace" => replace = true,
            "nofix" => nofix = true,
            other => {
                return Err(SessionError::syntax(format!("option {other} not allowed")));
            }
        }
    }
    if replace && (add || modify) {
        return Err(SessionError::syntax(
            "options add and modify not allowed with replace",
        ));
    }
    let tokens = split_label_define_tokens(main)?;
    let Some((name, pairs)) = tokens.split_first() else {
        return Err(SessionError::syntax("label name required"));
    };
    if !crate::commands::is_valid_stata_name_syntax(name) {
        return Err(SessionError::runtime(198, format!("{name} invalid name")));
    }
    if pairs.len() % 2 != 0 {
        return Err(SessionError::syntax(
            "label define requires value \"text\" pairs",
        ));
    }
    let existing = session.dataset().value_labels().get(name.as_str());
    if existing.is_some() && !(add || modify || replace) {
        return Err(SessionError::runtime(
            110,
            format!("label {name} already defined"),
        ));
    }
    // Check every pair before the label changes: a refused statement leaves it as it was.
    // Black-box Stata 19.5: only a code that had a text before the command is r(180). One that is
    // given twice takes the last text, and an empty text takes away the text that the code has.
    let mut edits = Vec::with_capacity(pairs.len() / 2);
    for pair in pairs.chunks(2) {
        let code = parse_label_code(&pair[0])?;
        let bytes = text_argument_bytes(&pair[1])?;
        if !modify
            && !replace
            && !bytes.is_empty()
            && existing.is_some_and(|m| m.contains_key(&code))
        {
            return Err(SessionError::runtime(
                180,
                format!(
                    "invalid attempt to modify label; {} already labeled",
                    label_code_text(code)
                ),
            ));
        }
        edits.push((code, bytes));
    }
    let ds = session.dataset_mut();
    if replace {
        ds.define_value_label(name.as_str(), BTreeMap::new());
    }
    ds.edit_value_label(name, edits);
    if !nofix {
        fix_label_formats(ds, name, None);
    }
    Ok(())
}

fn label_values(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let opts = parse_options(opts_raw)?;
    let mut nofix = false;
    for o in &opts {
        if o.name.eq_ignore_ascii_case("nofix") {
            nofix = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                o.name
            )));
        }
    }
    let tokens: Vec<&str> = main.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let (var_toks, lname) = if tokens.len() == 1 {
        (&tokens[..], None)
    } else {
        let last = tokens[tokens.len() - 1];
        (
            &tokens[..tokens.len() - 1],
            (last != ".").then(|| last.to_string()),
        )
    };
    let vars = resolve_varlist(session.dataset(), &var_toks.join(" "), false)?;
    for v in &vars {
        if session
            .dataset()
            .variable(v)
            .is_some_and(|var| var.storage_type().is_string())
        {
            return Err(SessionError::runtime(181, "may not label strings"));
        }
    }
    let ds = session.dataset_mut();
    for v in &vars {
        // Black-box Stata 19.5: attaching the label a variable already has leaves its format, and
        // `c(changed)`.
        let attached = ds.variable(v).and_then(|var| var.value_label_name.clone());
        if attached == lname {
            continue;
        }
        ds.set_variable_value_label(v, lname.clone())?;
        if let Some(l) = &lname
            && !nofix
        {
            fix_label_formats(ds, l, Some(v));
        }
    }
    Ok(())
}

fn label_copy(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let opts = parse_options(opts_raw)?;
    let mut replace = false;
    for o in &opts {
        if o.name.eq_ignore_ascii_case("replace") {
            replace = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                o.name
            )));
        }
    }
    let tokens: Vec<&str> = main.split_whitespace().collect();
    let [from, to] = tokens.as_slice() else {
        return Err(SessionError::syntax("label copy requires two label names"));
    };
    let Some(map) = session.dataset().value_labels().get(*from).cloned() else {
        return Err(SessionError::runtime(
            111,
            format!("value label {from} not found"),
        ));
    };
    let raw_map = session
        .dataset()
        .value_label_raw_bytes_map(from)
        .cloned()
        .unwrap_or_default();
    if session.dataset().value_labels().contains_key(*to) && !replace {
        return Err(SessionError::runtime(
            110,
            format!("label {to} already defined"),
        ));
    }
    session
        .dataset_mut()
        .define_value_label_with_bytes(*to, map, raw_map);
    Ok(())
}

fn label_drop(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let names: Vec<&str> = tail.split_whitespace().collect();
    if names.is_empty() {
        return Err(SessionError::syntax(
            "label drop requires label names or _all",
        ));
    }
    if names.contains(&"_all") {
        // Black-box Stata 19.5: this leaves `c(changed)` alone, unlike `label drop name`.
        with_changed_flag_kept(session, |session| {
            session.dataset_mut().clear_value_labels();
        });
        return Ok(());
    }
    for n in &names {
        if !session.dataset().value_labels().contains_key(*n) {
            return Err(SessionError::runtime(
                111,
                format!("value label {n} not found"),
            ));
        }
    }
    let ds = session.dataset_mut();
    for n in names {
        ds.remove_value_label(n);
    }
    Ok(())
}

fn label_dir(session: &mut StataSession) -> Result<(), SessionError> {
    let names: Vec<String> = session.dataset().value_labels().keys().cloned().collect();
    for n in &names {
        session.write_output_line(n);
    }
    let rr = session.r_returns_mut();
    rr.clear();
    rr.set_macro("names", names.join(" "));
    Ok(())
}

fn label_list(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let names: Vec<String> = if tail.trim().is_empty() {
        session.dataset().value_labels().keys().cloned().collect()
    } else {
        tail.split_whitespace().map(str::to_string).collect()
    };
    for n in &names {
        if !session.dataset().value_labels().contains_key(n.as_str()) {
            return Err(SessionError::runtime(
                111,
                format!("value label {n} not found"),
            ));
        }
    }
    let mut last: Option<BTreeMap<i32, String>> = None;
    for n in &names {
        let map = session.dataset().value_labels()[n.as_str()].clone();
        session.write_output_line(&format!("{n}:"));
        for (code, text) in &map {
            session.write_output_line(&format!("{:>12} {text}", label_code_text(*code)));
        }
        last = Some(map);
    }
    let rr = session.r_returns_mut();
    rr.clear();
    if let Some(map) = last {
        let finite: Vec<i32> = map
            .keys()
            .copied()
            .filter(|k| *k < FIRST_MISSING_CODE)
            .collect();
        rr.set_scalar("k", StataScalar::from_f64(map.len() as f64));
        if let (Some(min), Some(max)) = (finite.iter().min(), finite.iter().max()) {
            rr.set_scalar("min", StataScalar::from_f64(f64::from(*min)));
            rr.set_scalar("max", StataScalar::from_f64(f64::from(*max)));
        }
        let hasemiss = map.keys().any(|k| *k > FIRST_MISSING_CODE);
        rr.set_scalar(
            "hasemiss",
            StataScalar::from_f64(if hasemiss { 1.0 } else { 0.0 }),
        );
    }
    Ok(())
}

/// `label language [langname] [, new copy rename delete]`
///
/// Follows Stata's characteristic-backed multilingual label storage:
/// `_dta[_lang_c]` holds the active language (default `"default"`), `_dta[_lang_list]` holds the
/// space-separated defined languages, and inactive language `<L>` stores its dataset label in
/// `_dta[_lang_v_<L>]`, variable labels in `<var>[_lang_v_<L>]`, and value-label attachments in
/// `<var>[_lang_l_<L>]`.
fn label_language(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let opts = parse_options(opts_raw)?;
    let (mut opt_new, mut opt_copy, mut opt_rename, mut opt_delete) = (false, false, false, false);
    for o in &opts {
        let lower = o.name.to_ascii_lowercase();
        if o.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {}() not allowed",
                o.name
            )));
        }
        match lower.as_str() {
            "new" => opt_new = true,
            "copy" => opt_copy = true,
            "rename" => opt_rename = true,
            "delete" => opt_delete = true,
            _ => {
                return Err(SessionError::syntax(format!(
                    "option {} not allowed",
                    o.name
                )));
            }
        }
    }
    let tokens: Vec<&str> = main.split_whitespace().collect();
    if tokens.len() > 1 {
        return Err(SessionError::syntax("too many language names specified"));
    }
    let target = tokens.first().copied();

    // Read current language and defined language list from dataset characteristics.
    let current = session
        .dataset()
        .characteristic("_dta", "_lang_c")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();
    let mut langs: Vec<String> = session
        .dataset()
        .characteristic("_dta", "_lang_list")
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default();
    if langs.is_empty() {
        langs.push(current.clone());
    } else if !langs.iter().any(|l| l == &current) {
        langs.insert(0, current.clone());
    }

    // Query form: `label language` with no language name.
    // Black-box Stata 19.5: querying `label language` initializes `_dta[_lang_c]` and
    // `_dta[_lang_list]` to `"default"` when absent.
    let Some(name) = target else {
        if opt_new || opt_copy || opt_rename || opt_delete {
            return Err(SessionError::syntax("language name required"));
        }
        let ds = session.dataset_mut();
        if ds.characteristic("_dta", "_lang_c").is_none() {
            ds.set_characteristic("_dta", "_lang_c", current.clone());
        }
        if ds.characteristic("_dta", "_lang_list").is_none() {
            ds.set_characteristic("_dta", "_lang_list", langs.join(" "));
        }
        session.write_output_line("");
        session.write_output_line("Language for variable and value labels");
        session.write_output_line("--------------------------------------");
        if langs.len() == 1 {
            session.write_output_line(&format!(
                "    In this dataset, value and variable labels have been defined in only one language:  {current}"
            ));
        } else {
            session.write_output_line("    Available languages:");
            for l in &langs {
                session.write_output_line(&format!("            {l}"));
            }
            session.write_output_line(&format!("    Currently set is: . label language {current}"));
        }
        let rr = session.r_returns_mut();
        rr.clear();
        rr.set_scalar("k", StataScalar::from_f64(langs.len() as f64));
        rr.set_macro("languages", langs.join(" "));
        rr.set_macro("language", current);
        return Ok(());
    };

    // Helper closures to stash active labels into `<lang>` characteristics and restore them.
    let stash_active_into = |ds: &mut crate::dataset::StataDataset, lang: &str| {
        let v_key = format!("_lang_v_{lang}");
        let l_key = format!("_lang_l_{lang}");
        if let Some(d_bytes) = ds.dataset_label_raw_bytes().map(<[u8]>::to_vec) {
            ds.set_characteristic_bytes("_dta", &v_key, d_bytes);
        } else {
            ds.remove_characteristic("_dta", &v_key);
        }
        let var_snapshot: Vec<(String, Option<Vec<u8>>, Option<String>)> = ds
            .variables()
            .iter()
            .map(|v| {
                (
                    v.name.clone(),
                    v.label_raw_bytes().map(<[u8]>::to_vec),
                    v.value_label_name.clone(),
                )
            })
            .collect();
        for (vname, vlab, vval) in var_snapshot {
            if let Some(bytes) = vlab {
                ds.set_characteristic_bytes(&vname, &v_key, bytes);
            } else {
                ds.remove_characteristic(&vname, &v_key);
            }
            if let Some(vl) = vval {
                ds.set_characteristic(&vname, &l_key, vl);
            } else {
                ds.remove_characteristic(&vname, &l_key);
            }
        }
    };

    let restore_from =
        |ds: &mut crate::dataset::StataDataset, lang: &str| -> Result<(), SessionError> {
            let v_key = format!("_lang_v_{lang}");
            let l_key = format!("_lang_l_{lang}");
            let d_bytes = ds
                .characteristic_raw_bytes("_dta", &v_key)
                .map(<[u8]>::to_vec);
            ds.remove_characteristic("_dta", &v_key);
            ds.set_dataset_label_bytes(d_bytes);
            let var_names: Vec<String> = ds.variables().iter().map(|v| v.name.clone()).collect();
            for vname in var_names {
                let vlab = ds
                    .characteristic_raw_bytes(&vname, &v_key)
                    .map(<[u8]>::to_vec);
                ds.remove_characteristic(&vname, &v_key);
                ds.set_variable_label_bytes(&vname, vlab)?;
                let vval = ds
                    .characteristic(&vname, &l_key)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                ds.remove_characteristic(&vname, &l_key);
                let is_str = ds
                    .variable(&vname)
                    .is_some_and(|v| v.storage_type().is_string());
                if !is_str {
                    ds.set_variable_value_label(&vname, vval)?;
                }
            }
            Ok(())
        };

    let purge_lang_chars = |ds: &mut crate::dataset::StataDataset, lang: &str| {
        let v_key = format!("_lang_v_{lang}");
        let l_key = format!("_lang_l_{lang}");
        ds.remove_characteristic("_dta", &v_key);
        let var_names: Vec<String> = ds.variables().iter().map(|v| v.name.clone()).collect();
        for vname in var_names {
            ds.remove_characteristic(&vname, &v_key);
            ds.remove_characteristic(&vname, &l_key);
        }
    };

    let mode_count = usize::from(opt_new) + usize::from(opt_rename) + usize::from(opt_delete);
    if mode_count > 1 || (opt_copy && !opt_new) {
        return Err(SessionError::syntax("invalid combination of options"));
    }

    if opt_new {
        if langs.iter().any(|l| l == name) {
            return Err(SessionError::runtime(
                110,
                format!("language {name} already exists"),
            ));
        }
        let ds = session.dataset_mut();
        stash_active_into(ds, &current);
        langs.push(name.to_string());
        ds.set_characteristic("_dta", "_lang_c", name.to_string());
        ds.set_characteristic("_dta", "_lang_list", langs.join(" "));
        if !opt_copy {
            ds.set_dataset_label_bytes(None);
            let var_names: Vec<String> = ds.variables().iter().map(|v| v.name.clone()).collect();
            for vname in var_names {
                ds.set_variable_label_bytes(&vname, None)?;
                let is_str = ds
                    .variable(&vname)
                    .is_some_and(|v| v.storage_type().is_string());
                if !is_str {
                    ds.set_variable_value_label(&vname, None)?;
                }
            }
        }
        session.write_output_line(&format!("(language {name} now current language)"));
        return Ok(());
    }

    if opt_rename {
        if name != current && langs.iter().any(|l| l == name) {
            return Err(SessionError::runtime(
                110,
                format!("language {name} already exists"),
            ));
        }
        for l in &mut langs {
            if l == &current {
                *l = name.to_string();
            }
        }
        let ds = session.dataset_mut();
        ds.set_characteristic("_dta", "_lang_c", name.to_string());
        ds.set_characteristic("_dta", "_lang_list", langs.join(" "));
        session.write_output_line(&format!("(language {current} renamed {name})"));
        return Ok(());
    }

    if opt_delete {
        if !langs.iter().any(|l| l == name) {
            return Err(SessionError::runtime(
                111,
                format!("language {name} not defined"),
            ));
        }
        if langs.len() <= 1 {
            return Err(SessionError::runtime(
                119,
                format!("language {name} is the only language defined; it may not be deleted"),
            ));
        }
        langs.retain(|l| l != name);
        let ds = session.dataset_mut();
        if name == current {
            let next_lang = langs[0].clone();
            restore_from(ds, &next_lang)?;
            ds.set_characteristic("_dta", "_lang_c", next_lang);
        } else {
            purge_lang_chars(ds, name);
        }
        ds.set_characteristic("_dta", "_lang_list", langs.join(" "));
        return Ok(());
    }

    // Switch to an existing language.
    if !langs.iter().any(|l| l == name) {
        return Err(SessionError::runtime(
            111,
            format!("language {name} not defined"),
        ));
    }
    if name == current {
        let ds = session.dataset_mut();
        if ds.characteristic("_dta", "_lang_c").is_none() {
            ds.set_characteristic("_dta", "_lang_c", current.clone());
        }
        if ds.characteristic("_dta", "_lang_list").is_none() {
            ds.set_characteristic("_dta", "_lang_list", langs.join(" "));
        }
        return Ok(());
    }
    let ds = session.dataset_mut();
    stash_active_into(ds, &current);
    restore_from(ds, name)?;
    ds.set_characteristic("_dta", "_lang_c", name.to_string());
    ds.set_characteristic("_dta", "_lang_list", langs.join(" "));
    Ok(())
}

// =============================================================================================
// encode / decode
// =============================================================================================

struct ConvertOpts {
    generate: Option<String>,
    replace: bool,
    flags: Vec<String>,
    args: Vec<(String, String)>,
}

impl ConvertOpts {
    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    fn is_given(&self, name: &str) -> bool {
        match name {
            "generate" => self.generate.is_some(),
            "replace" => self.replace,
            name => self.flag(name) || self.arg(name).is_some(),
        }
    }

    fn arg(&self, name: &str) -> Option<&str> {
        self.args
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Parse options against `(canonical name, min abbreviation, takes argument)` specs.
fn parse_convert_opts(
    raw: &str,
    specs: &[(&str, usize, bool)],
) -> Result<ConvertOpts, SessionError> {
    let mut out = ConvertOpts {
        generate: None,
        replace: false,
        flags: Vec::new(),
        args: Vec::new(),
    };
    for o in parse_options(raw)? {
        let lower = o.name.to_ascii_lowercase();
        let Some((name, _, takes_arg)) = specs
            .iter()
            .find(|(full, min, _)| opt_matches(&lower, full, *min))
        else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                o.name
            )));
        };
        if out.is_given(name) {
            return Err(SessionError::syntax(format!("option {name} repeated")));
        }
        if *takes_arg != o.arg.is_some() {
            return Err(SessionError::syntax(format!(
                "option {} incorrectly specified",
                o.name
            )));
        }
        match (*name, *takes_arg) {
            ("generate", _) => {
                out.generate = Some(
                    o.arg
                        .ok_or_else(|| SessionError::syntax("generate() requires a name"))?
                        .trim()
                        .to_string(),
                );
            }
            ("replace", _) => out.replace = true,
            // Its blanks can count.
            ("ignore", true) => {
                let argument = o.raw_arg.or(o.arg).unwrap_or_default();
                out.args.push(("ignore".to_string(), argument));
            }
            (n, true) => out.args.push((n.to_string(), o.arg.unwrap_or_default())),
            (n, false) => out.flags.push(n.to_string()),
        }
    }
    Ok(out)
}

fn single_var(ds: &StataDataset, raw: &str) -> Result<String, SessionError> {
    let vars = resolve_varlist(ds, raw, false)?;
    match vars.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err(SessionError::runtime(100, "varname required")),
        _ => Err(SessionError::runtime(103, "too many variables specified")),
    }
}

fn string_format_for_width(width: usize) -> String {
    format!("%{}s", width.max(9))
}

fn exec_encode(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_convert_opts(
        opts_raw,
        &[
            ("generate", 1, true),
            ("label", 1, true),
            ("noextend", 5, false),
        ],
    )?;
    let (main, if_expr, in_range) = extract_if_in(main)?;
    let src = single_var(session.dataset(), &main)?;
    let gen_name = opts
        .generate
        .clone()
        .ok_or_else(|| SessionError::runtime(198, "option generate() required"))?;
    let ds = session.dataset();
    let var = ds.variable(&src).expect("resolved");
    if var.storage_type().is_numeric() {
        return Err(SessionError::runtime(
            107,
            format!("{src} is not a string variable"),
        ));
    }
    if !is_valid_stata_varname(&gen_name) {
        return Err(SessionError::runtime(
            198,
            format!("{gen_name} invalid name"),
        ));
    }
    ensure_new_var(ds, &gen_name)?;
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let column = ds.variable_index(&src).expect("resolved");
    let var = &ds.variables()[column];
    var.data().unselect_missing(&mut mask);
    let levels = ds.column_levels(column, &mask, session.processors());
    let sample = levels.codes.iter().zip(&mask).filter(|(_, on)| **on);
    session.inner_value_sort(sample.map(|(code, _)| *code));
    let src_var = var.clone();
    let lname = opts
        .arg("label")
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(&gen_name)
        .to_string();
    let mut map = ds.value_labels().get(&lname).cloned().unwrap_or_default();
    let mut raw_map = ds
        .value_label_raw_bytes_map(&lname)
        .cloned()
        .unwrap_or_default();
    let mut by_bytes: HashMap<Vec<u8>, i32> = HashMap::new();
    for &code in map.keys() {
        if let Some(entry_bytes) = ds.value_label_entry_bytes(&lname, code) {
            by_bytes.entry(entry_bytes.to_vec()).or_insert(code);
        }
    }
    let mut level_codes = Vec::with_capacity(levels.first_rows.len());
    let mut next = map
        .keys()
        .copied()
        .filter(|k| *k < FIRST_MISSING_CODE)
        .max()
        .map_or(1, |m| m + 1);
    // Texts that are the same up to a zero byte follow each other and are one level.
    let mut last: Option<&[u8]> = None;
    for &row in &levels.first_rows {
        let bytes = var.data().str_bytes_at(row).unwrap_or_default();
        let bytes = &bytes[before_nul(bytes)];
        if bytes.is_empty() {
            level_codes.push(PackedLong::MISSING_DOT);
            continue;
        }
        if let (Some(code), true) = (level_codes.last().copied(), last == Some(bytes)) {
            level_codes.push(code);
            continue;
        }
        last = Some(bytes);
        if let Some(&code) = by_bytes.get(bytes) {
            level_codes.push(StataNum::Finite(f64::from(code)).to_packed_long());
            continue;
        }
        if opts.flag("noextend") {
            return Err(SessionError::runtime(
                459,
                format!("there are values of {src} not presently labeled in {lname}"),
            ));
        }
        level_codes.push(StataNum::Finite(f64::from(next)).to_packed_long());
        match std::str::from_utf8(bytes) {
            Ok(text) => {
                map.insert(next, text.to_string());
                raw_map.remove(&next);
            }
            Err(_) => {
                map.insert(next, String::from_utf8_lossy(bytes).into_owned());
                raw_map.insert(next, bytes.to_vec());
            }
        }
        next += 1;
    }
    let any_text = last.is_some();
    let code_of = |&level: &u32| level_codes.get(level as usize).copied();
    let cells = levels
        .codes
        .iter()
        .map(|level| code_of(level).unwrap_or(PackedLong::MISSING_DOT))
        .collect();
    let col = ColumnData::Long(PackedCol::from_vec_with_hint(cells, None));
    let mut new_var = StataVariable::new(gen_name.as_str(), col);
    new_var.display_format = "%8.0g".to_string();
    new_var.copy_label_from(&src_var);
    new_var.value_label_name = Some(lname.clone());
    let ds = session.dataset_mut();
    ds.define_value_label_with_bytes(lname.clone(), map, raw_map);
    ds.add_variable(new_var)?;
    fix_label_formats(ds, &lname, Some(&gen_name));
    if !any_text {
        // Black-box Stata 19.5: without any text the variable keeps the format of a `long`.
        ds.set_variable_format(&gen_name, "%12.0g")?;
    }
    Ok(())
}

fn exec_decode(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_convert_opts(opts_raw, &[("generate", 1, true), ("maxlength", 4, true)])?;
    let (main, if_expr, in_range) = extract_if_in(main)?;
    let src = single_var(session.dataset(), &main)?;
    let gen_name = opts
        .generate
        .clone()
        .ok_or_else(|| SessionError::runtime(198, "option generate() required"))?;
    let maxlen: usize = match opts.arg("maxlength") {
        Some(raw) => raw
            .trim()
            .parse()
            .ok()
            .filter(|n| *n >= 1)
            .ok_or_else(|| SessionError::runtime(198, "maxlength() invalid"))?,
        None => 32_000,
    };
    let ds = session.dataset();
    let var = ds.variable(&src).expect("resolved");
    if var.storage_type().is_string() {
        return Err(SessionError::runtime(
            108,
            format!("{src} is not a numeric variable"),
        ));
    }
    let Some(lname) = var.value_label_name.as_deref() else {
        return Err(SessionError::runtime(182, format!("{src} not labeled")));
    };
    if !ds.value_labels().contains_key(lname) {
        return Err(SessionError::runtime(
            111,
            format!("value label {lname} not found"),
        ));
    }
    if !is_valid_stata_varname(&gen_name) {
        return Err(SessionError::runtime(
            198,
            format!("{gen_name} invalid name"),
        ));
    }
    ensure_new_var(ds, &gen_name)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let var = ds.variable(&src).expect("resolved");
    let def_max_len = ds
        .value_labels()
        .get(lname)
        .map(|entries| {
            entries
                .keys()
                .filter_map(|&code| ds.value_label_entry_bytes(lname, code).map(<[u8]>::len))
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    let text_of = |code: i32| -> &[u8] {
        ds.value_label_entry_bytes(lname, code)
            .map_or(&[], |text| first_bytes_of_label(text, maxlen))
    };
    // Many observations share few labels: each label is looked up once.
    let mut texts: HashMap<i32, &[u8], FxBuildHasher> = HashMap::default();
    let values: Vec<&[u8]> = mask
        .iter()
        .enumerate()
        .map(|(row, &on)| {
            if !on {
                return &[][..];
            }
            let value = var.data().get_num(row).unwrap_or(MISSING);
            label_key(value).map_or(&[][..], |code| {
                texts.entry(code).or_insert_with(|| text_of(code))
            })
        })
        .collect();
    // Black-box Stata 19.5: `decode` sizes the generated string variable from the longest
    // defined label in the attached value label (capped by `maxlength()`), even if that value
    // does not occur in the current observations; widths > 2045 promote to `strL` (`%9s`).
    let width = def_max_len
        .min(maxlen)
        .max(values.iter().map(|text| text.len()).max().unwrap_or(0))
        .max(1);
    let col = ColumnData::of_texts(&values, width);
    let mut new_var = StataVariable::new(gen_name.as_str(), col);
    new_var.display_format = if width > usize::from(MAX_FIXED_STR_WIDTH) {
        "%9s".to_string()
    } else {
        string_format_for_width(width)
    };
    new_var.copy_label_from(var);
    session.dataset_mut().add_variable(new_var)
}

// =============================================================================================
// destring / tostring
// =============================================================================================

/// The variables to convert. One that is named twice is converted twice.
fn conversion_sources(
    ds: &StataDataset,
    names: &str,
    empty_means_all: bool,
) -> Result<Vec<String>, SessionError> {
    if names.trim().is_empty() {
        resolve_varlist(ds, names, empty_means_all)
    } else {
        resolve_varlist_repeats(ds, names)
    }
}

/// Resolve target names for `generate(newvarlist)` (one per source) or the sources themselves.
fn conversion_targets(
    session: &StataSession,
    sources: &[String],
    opts: &ConvertOpts,
) -> Result<Vec<String>, SessionError> {
    match (&opts.generate, opts.replace) {
        (Some(_), true) | (None, false) => Err(SessionError::runtime(
            198,
            "must specify either generate or replace option",
        )),
        (None, true) => Ok(sources.to_vec()),
        (Some(g), false) => {
            let names: Vec<String> = g.split_whitespace().map(str::to_string).collect();
            if names.len() != sources.len() {
                return Err(SessionError::runtime(
                    198,
                    "number of new variable names does not match number of variables",
                ));
            }
            for (i, n) in names.iter().enumerate() {
                if !is_valid_stata_varname(n) {
                    return Err(SessionError::runtime(198, format!("{n} invalid name")));
                }
                ensure_new_var(session.dataset(), n)?;
                if names[..i].contains(n) {
                    return Err(SessionError::runtime(110, format!("{n} already defined")));
                }
            }
            Ok(names)
        }
    }
}

fn exec_destring(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_convert_opts(
        opts_raw,
        &[
            ("generate", 1, true),
            ("replace", 7, false),
            ("ignore", 1, true),
            ("force", 5, false),
            ("float", 5, false),
            ("percent", 7, false),
            ("dpcomma", 7, false),
        ],
    )?;
    let sources = conversion_sources(session.dataset(), main, true)?;
    let targets = conversion_targets(session, &sources, &opts)?;
    let reading = TextNumbers {
        ignore: match opts.arg("ignore") {
            Some(argument) => Ignored::read(argument)?,
            None => Ignored::default(),
        },
        force: opts.flag("force"),
        float: opts.flag("float"),
        percent: opts.flag("percent"),
        dpcomma: opts.flag("dpcomma"),
    };
    let verb = if opts.replace { "replace" } else { "generate" };
    let cmd_text = format!("destring {}", rest.trim());
    for (src, target) in sources.iter().zip(&targets) {
        let var = session.dataset().variable(src).expect("resolved");
        if var.storage_type().is_numeric() {
            session.write_output_line(&format!("{src} already numeric; no {verb}"));
            continue;
        }
        let data = var.data();
        let numbers = reading.convert(var.len(), |row| match data {
            ColumnData::Str(texts) => texts.bytes_at(row).into(),
            ColumnData::StrL(texts) => texts[row].as_bytes().into(),
            _ => [].as_slice().into(),
        })?;
        let Some(numbers) = numbers else {
            session.write_output_line(&format!("{src}: contains nonnumeric characters; no {verb}"));
            continue;
        };
        let src_label_bytes = session
            .dataset()
            .variable(src)
            .and_then(|v| v.label_raw_bytes().map(<[u8]>::to_vec));
        let src_chars: Vec<(String, Vec<u8>)> = if opts.replace {
            Vec::new()
        } else {
            session
                .dataset()
                .all_characteristics_raw_bytes()
                .into_iter()
                .filter_map(|((t, name), raw)| (t == *src).then_some((name, raw)))
                .collect()
        };
        let (storage, fmt) = (numbers.storage, numbers.format);
        let ds = session.dataset_mut();
        if opts.replace {
            ds.replace_variable_data(src, numbers.column)?;
            ds.set_variable_format(src, fmt)?;
            session.write_output_line(&format!(
                "{src}: all characters numeric; replaced as {}",
                storage_name(storage)
            ));
        } else {
            let mut new_var = StataVariable::new(target.as_str(), numbers.column);
            new_var.display_format = fmt.to_string();
            new_var.set_label_bytes(src_label_bytes);
            ds.add_variable(new_var)?;
            for (cname, raw) in src_chars {
                ds.set_characteristic_bytes(target.as_str(), cname, raw);
            }
            place_after(ds, src);
            session.write_output_line(&format!(
                "{src}: all characters numeric; {target} generated as {}",
                storage_name(storage)
            ));
        }
        let ds = session.dataset_mut();
        ds.set_characteristic(target.as_str(), "destring", numbers.note);
        let command = crate::byte_text::text_to_bytes(&cmd_text).into_owned();
        ds.set_characteristic_bytes(target.as_str(), "destring_cmd", command);
    }
    Ok(())
}

/// Move the variable at the end to sit immediately after `anchor`.
fn place_after(ds: &mut StataDataset, anchor: &str) {
    if let Some(place) = ds.variable_index(anchor) {
        ds.move_variable(ds.n_vars() - 1, place + 1);
    }
}

fn storage_name(t: StataStorageType) -> String {
    match t {
        StataStorageType::Byte => "byte".into(),
        StataStorageType::Int => "int".into(),
        StataStorageType::Long => "long".into(),
        StataStorageType::Float => "float".into(),
        StataStorageType::Double => "double".into(),
        StataStorageType::Str(w) => format!("str{w}"),
        StataStorageType::StrL => "strL".into(),
    }
}

fn exec_tostring(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_convert_opts(
        opts_raw,
        &[
            ("generate", 1, true),
            ("replace", 7, false),
            ("force", 5, false),
            ("format", 6, true),
            ("usedisplayformat", 1, false),
        ],
    )?;
    let sources = conversion_sources(session.dataset(), main, false)?;
    let targets = conversion_targets(session, &sources, &opts)?;
    let force = opts.flag("force");
    // `format("%2.0f")` is `format(%2.0f)`, and `format("")` the default.
    let format = opts.arg("format").map(str::trim).unwrap_or_default();
    let format = [("`\"", "\"'"), ("\"", "\"")]
        .iter()
        .find_map(|(open, close)| format.strip_prefix(open)?.strip_suffix(close))
        .unwrap_or(format);
    if !format.is_empty() {
        use crate::runtime::expr_ext::DisplayFormat;
        let what = match parse_display_format(format) {
            None => Some("format() option invalid"),
            Some(DisplayFormat::Str { .. }) => Some("use numeric format in format() option"),
            _ if opts.flag("usedisplayformat") => {
                Some("must choose between usedisplayformat and format() options")
            }
            Some(_) => None,
        };
        if let Some(what) = what {
            return Err(SessionError::syntax(what));
        }
    }
    let verb = if opts.replace { "replace" } else { "generate" };
    for (src, target) in sources.iter().zip(&targets) {
        let var = session.dataset().variable(src).expect("resolved");
        if var.storage_type().is_string() {
            session.write_output_line(&format!("{src} already string; no {verb}"));
            continue;
        }
        if opts.replace && !force && var.value_label_name.is_some() {
            session.write_output_line(&format!("{src} has value label; no replace"));
            continue;
        }
        let fmt = match format {
            "" if opts.flag("usedisplayformat") => var.display_format.clone(),
            "" => "%12.0g".to_string(),
            format => format.to_string(),
        };
        let parsed = parse_display_format(&fmt);
        let mut texts = Vec::with_capacity(var.len());
        let mut reversible = true;
        for row in 0..var.len() {
            let v = var.data().get_num(row).unwrap_or(MISSING);
            // A format on the left (`%-9.0g`) fills up with blanks, and they stay.
            let text = parsed.as_ref().and_then(|fmt| format_parsed(v, fmt));
            let text = text.unwrap_or_default().trim_start().to_string();
            if reversible {
                reversible = match (stata_number(text.as_bytes()), v) {
                    (Some(StataNum::Finite(back)), StataNum::Finite(orig)) => back == orig,
                    (Some(StataNum::Missing(a)), StataNum::Missing(b)) => a == b,
                    _ => false,
                };
            }
            texts.push(text);
        }
        if !reversible && !force {
            session.write_output_line(&format!("{src} cannot be converted reversibly; no {verb}"));
            continue;
        }
        let width = texts.iter().map(String::len).max().unwrap_or(0).max(1);
        let col = ColumnData::of_texts(&texts, 1);
        let note = if reversible {
            "converted to string".to_string()
        } else {
            format!("forced to string; {fmt}")
        };
        let src_label_bytes = var.label_raw_bytes().map(<[u8]>::to_vec);
        let src_chars: Vec<(String, Vec<u8>)> = if opts.replace {
            Vec::new()
        } else {
            session
                .dataset()
                .all_characteristics_raw_bytes()
                .into_iter()
                .filter_map(|((t, name), raw)| (t == *src).then_some((name, raw)))
                .collect()
        };
        let was = storage_name(var.storage_type());
        let ds = session.dataset_mut();
        if opts.replace {
            ds.replace_variable_data(src, col)?;
            ds.set_variable_format(src, string_format_for_width(width))?;
            ds.set_variable_value_label(src, None)?;
            session.write_output_line(&format!("{src} was {was} now str{width}"));
        } else {
            let mut new_var = StataVariable::new(target.as_str(), col);
            new_var.display_format = string_format_for_width(width);
            new_var.set_label_bytes(Some(
                src_label_bytes.unwrap_or_else(|| src.as_bytes().to_vec()),
            ));
            ds.add_variable(new_var)?;
            for (cname, raw) in src_chars {
                ds.set_characteristic_bytes(target.as_str(), cname, raw);
            }
            place_after(ds, src);
            session.write_output_line(&format!("{target} generated as str{width}"));
        }
        if !reversible {
            let line = format!("{target} was forced to string; some loss of information");
            session.write_output_line(&line);
        }
        session
            .dataset_mut()
            .set_characteristic(target.as_str(), "tostring", note);
    }
    Ok(())
}

// =============================================================================================
// recode
// =============================================================================================

#[derive(Debug, Clone, Copy)]
enum RangeBound {
    Min,
    Max,
    Value(StataNum),
}

#[derive(Debug, Clone)]
enum RecodeMatch {
    Point(StataNum),
    Range(RangeBound, RangeBound),
    Missing,
    NonMissing,
    Else,
}

impl RecodeMatch {
    const fn is_keyword(&self) -> bool {
        matches!(self, Self::Missing | Self::NonMissing | Self::Else)
    }
}

#[derive(Debug, Clone)]
struct RecodeRule {
    matches: Vec<RecodeMatch>,
    target: StataNum,
    label: Option<Vec<u8>>,
}

fn parse_recode_number(tok: &str) -> Result<StataNum, SessionError> {
    let missing = StataMissing::parse_tag(tok).filter(|_| *tok == tok.to_ascii_lowercase());
    if let Some(m) = missing {
        return Ok(StataNum::Missing(m));
    }
    tok.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map(StataNum::Finite)
        .ok_or_else(|| SessionError::runtime(198, format!("{tok} invalid rule element")))
}

fn parse_range_bound(tok: &str) -> Result<RangeBound, SessionError> {
    match tok {
        "min" => Ok(RangeBound::Min),
        "max" => Ok(RangeBound::Max),
        _ => Ok(RangeBound::Value(parse_recode_number(tok)?)),
    }
}

/// Compare two Stata numeric values in Stata's total order:
/// `Finite(x)` (ordered by `x`) `< Missing(Dot) < Missing(A) < ... < Missing(Z)`.
pub(crate) fn cmp_stata_num(a: StataNum, b: StataNum) -> std::cmp::Ordering {
    match (a, b) {
        (StataNum::Finite(x), StataNum::Finite(y)) => x.total_cmp(&y),
        (StataNum::Finite(_), StataNum::Missing(_)) => std::cmp::Ordering::Less,
        (StataNum::Missing(_), StataNum::Finite(_)) => std::cmp::Ordering::Greater,
        (StataNum::Missing(x), StataNum::Missing(y)) => x.cmp(&y),
    }
}

/// Pad unquoted `=` characters with spaces so `1=2` and `1 = 2` tokenize identically without
/// mutating `=` inside quoted rule labels.
fn pad_unquoted_eq(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len() + 8);
    let mut i = 0usize;
    let mut in_quotes = false;
    let mut compound_depth = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"`\"") {
            compound_depth += 1;
            out.push_str("`\"");
            i += 2;
            continue;
        }
        if compound_depth > 0 && bytes[i..].starts_with(b"\"'") {
            compound_depth -= 1;
            out.push_str("\"'");
            i += 2;
            continue;
        }
        if compound_depth == 0 && bytes[i] == b'"' {
            in_quotes = !in_quotes;
            out.push('"');
            i += 1;
            continue;
        }
        if !in_quotes && compound_depth == 0 && bytes[i] == b'=' {
            out.push_str(" = ");
            i += 1;
            continue;
        }
        let ch = raw[i..].chars().next().expect("valid utf8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn parse_recode_rule(body: &str) -> Result<RecodeRule, SessionError> {
    let tokens = split_quoted_tokens(&pad_unquoted_eq(body))?;
    let eq = tokens
        .iter()
        .position(|t| t == "=")
        .ok_or_else(|| SessionError::runtime(198, format!("invalid rule ({body})")))?;
    let (lhs, rhs) = (&tokens[..eq], &tokens[eq + 1..]);
    if lhs.is_empty() || rhs.is_empty() || rhs.len() > 2 {
        return Err(SessionError::runtime(198, format!("invalid rule ({body})")));
    }
    // Blanks around `/` do not count.
    let mut elements: Vec<String> = Vec::new();
    for tok in lhs {
        match elements.last_mut() {
            Some(last) if last.ends_with('/') || tok.starts_with('/') => last.push_str(tok),
            _ => elements.push(tok.clone()),
        }
    }
    let mut matches = Vec::new();
    for element in &elements {
        let word = recode_word(element);
        matches.push(match word {
            "else" | "*" => RecodeMatch::Else,
            _ if word.len() >= 3 && "missing".starts_with(word) => RecodeMatch::Missing,
            _ if word.len() >= 4 && "nonmissing".starts_with(word) => RecodeMatch::NonMissing,
            "min" | "max" => RecodeMatch::Range(parse_range_bound(word)?, parse_range_bound(word)?),
            _ => match element.split_once('/') {
                Some((a, b)) => RecodeMatch::Range(
                    parse_range_bound(recode_word(a))?,
                    parse_range_bound(recode_word(b))?,
                ),
                None => RecodeMatch::Point(parse_recode_number(word)?),
            },
        });
    }
    if matches.len() > 1 && matches.iter().any(RecodeMatch::is_keyword) {
        return Err(SessionError::syntax("invalid syntax"));
    }
    let target = parse_recode_number(recode_word(&rhs[0]))?;
    let label = match rhs.get(1) {
        Some(t) => Some(text_argument_bytes(t)?),
        None => None,
    };
    Ok(RecodeRule {
        matches,
        target,
        label,
    })
}

/// A word of a rule without the quotes around it: `"-7"` is `-7` (black-box Stata 19.5).
fn recode_word(tok: &str) -> &str {
    [("`\"", "\"'"), ("\"", "\"")]
        .iter()
        .find_map(|(open, close)| tok.strip_prefix(open)?.strip_suffix(close))
        .map_or(tok, str::trim)
}

/// Split `varlist (rule) (rule) …` OR legacy unparenthesized `varlist rule rule …` into the
/// varlist text and rule bodies. Mixing parenthesized and unparenthesized rules is `r(198)`.
fn split_recode_rules(main: &str) -> Result<(String, Vec<String>, bool), SessionError> {
    if let Some(first) = main.find('(') {
        let varlist = main[..first].trim().to_string();
        if varlist.contains('=') {
            return Err(SessionError::runtime(198, "invalid recode rule list"));
        }
        let mut rules = Vec::new();
        let bytes = main.as_bytes();
        let mut i = first;
        while i < bytes.len() {
            if bytes[i].is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if bytes[i] != b'(' {
                return Err(SessionError::runtime(198, "invalid recode rule list"));
            }
            let start = i + 1;
            let mut in_quotes = false;
            i += 1;
            while i < bytes.len() && (in_quotes || bytes[i] != b')') {
                if bytes[i] == b'"' {
                    in_quotes = !in_quotes;
                }
                i += 1;
            }
            if i >= bytes.len() {
                return Err(SessionError::runtime(
                    198,
                    "unmatched parenthesis in recode rule",
                ));
            }
            rules.push(main[start..i].to_string());
            i += 1;
        }
        return Ok((varlist, rules, false));
    }

    // Legacy unparenthesized syntax: `recode varlist val1 [val2 ...] = target [val3 = target2 ...]`
    let tokens = split_quoted_tokens(&pad_unquoted_eq(main))?;
    if tokens.iter().position(|t| t == "=").is_none_or(|at| at < 2) {
        return Err(SessionError::runtime(198, "recode rules required"));
    }
    // Black-box Stata 19.5: unparenthesized legacy `recode` accepts only a single variable.
    let varlist = tokens[0].clone();
    let mut rules = Vec::new();
    let mut pos = 1;
    while pos < tokens.len() {
        let Some(rel_eq) = tokens[pos..].iter().position(|t| t == "=") else {
            return Err(SessionError::runtime(198, "invalid recode rule list"));
        };
        let eq_pos = pos + rel_eq;
        if eq_pos == pos || eq_pos + 1 >= tokens.len() {
            return Err(SessionError::runtime(198, "invalid recode rule"));
        }
        let lhs = tokens[pos..eq_pos].join(" ");
        let rhs = &tokens[eq_pos + 1];
        if rhs == "=" {
            return Err(SessionError::runtime(198, "invalid recode rule"));
        }
        rules.push(format!("{lhs} = {rhs}"));
        pos = eq_pos + 2;
    }
    Ok((varlist, rules, true))
}

/// How many finite values are not exactly representable in `ty`.
fn count_misfits(ty: StataStorageType, values: &[StataNum]) -> usize {
    let fits = |v: &&StataNum| match **v {
        StataNum::Missing(_) => true,
        StataNum::Finite(x) => match ty {
            StataStorageType::Byte => x.fract() == 0.0 && (-127.0..=100.0).contains(&x),
            StataStorageType::Int => x.fract() == 0.0 && (-32_767.0..=32_740.0).contains(&x),
            StataStorageType::Long => {
                x.fract() == 0.0 && (-2_147_483_647.0..=2_147_483_620.0).contains(&x)
            }
            StataStorageType::Float => f64::from(x as f32) == x,
            _ => true,
        },
    };
    values.iter().filter(|v| !fits(v)).count()
}

/// Storage type after an in-place assignment of `values` (Stata `replace` promotion rules: the first value
/// that does not fit decides, and nothing promotes a `float`).
fn promoted_in_place(cur: StataStorageType, values: &[StataNum]) -> StataStorageType {
    values.iter().fold(cur, |cur, value| match value {
        StataNum::Finite(x) => required_numeric_type_for_int_promotion(cur, *x).unwrap_or(cur),
        StataNum::Missing(_) => cur,
    })
}

fn exec_recode(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_convert_opts(
        opts_raw,
        &[
            ("generate", 1, true),
            ("into", 2, true),
            ("prefix", 3, true),
            ("label", 1, true),
            ("copyrest", 4, false),
            ("test", 4, false),
        ],
    )?;
    let (main, if_expr, in_range) = extract_if_in(main)?;
    let (varlist_raw, rule_bodies, is_unparen) = split_recode_rules(&main)?;
    let sources = resolve_varlist(session.dataset(), &varlist_raw, false)?;
    if is_unparen && sources.len() > 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    // Black-box Stata 19.5 looks at the rules last.
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let into = opts.arg("into");
    if opts.generate.is_some() && into.is_some() {
        return Err(SessionError::runtime(
            198,
            "options generate() and into() may not be combined",
        ));
    }
    let gen_spec = opts.generate.as_deref().or(into);
    if gen_spec.is_some() && opts.arg("prefix").is_some() {
        return Err(SessionError::runtime(
            198,
            "option prefix() may not be combined with generate() or into()",
        ));
    }
    let targets: Option<Vec<String>> = if let Some(g) = gen_spec {
        let names: Vec<String> = g.split_whitespace().map(str::to_string).collect();
        if names.len() != sources.len() {
            return Err(SessionError::runtime(
                198,
                "the number of new variables does not match the number of variables to recode",
            ));
        }
        Some(names)
    } else {
        opts.arg("prefix")
            .map(|p| sources.iter().map(|s| format!("{}{s}", p.trim())).collect())
    };
    if let Some(names) = &targets {
        for (i, n) in names.iter().enumerate() {
            if !is_valid_stata_varname(n) {
                return Err(SessionError::runtime(198, format!("{n} invalid name")));
            }
            ensure_new_var(session.dataset(), n)?;
            if names[..i].contains(n) {
                return Err(SessionError::runtime(110, format!("{n} is there twice")));
            }
        }
    }
    let rules: Vec<RecodeRule> = rule_bodies
        .iter()
        .map(|b| parse_recode_rule(b))
        .collect::<Result<_, _>>()?;
    // Black-box Stata 19.5: behind the other rules stands `else`, or `missing`, `nonmissing` or
    // both, each once.
    let first_elements = rules.iter().map(|rule| &rule.matches[0]);
    let keywords: Vec<_> = first_elements.skip_while(|m| !m.is_keyword()).collect();
    use RecodeMatch::{Missing, NonMissing};
    if !matches!(
        keywords[..],
        [] | [_] | [Missing, NonMissing] | [NonMissing, Missing]
    ) {
        let what = "rules with else, missing or nonmissing come last and do not combine";
        return Err(SessionError::syntax(what));
    }
    let rules_only = opts.generate.is_none() && opts.arg("into").or(opts.arg("prefix")).is_none();
    let mut labels = rules.iter().filter(|rule| rule.label.is_some()).peekable();
    if rules_only && labels.peek().is_some() {
        let what = "Rules defining value labels not allowed when overwriting a variable";
        return Err(SessionError::syntax(what));
    }
    // Black-box Stata 19.5: `label()` needs new variables. Several of them share one name of
    // labels, which `label()` has to give. A labelled value is a whole number or `.a` to `.z`.
    if rules_only && opts.arg("label").is_some() {
        let what = "option label() needs generate(), into() or prefix()";
        return Err(SessionError::syntax(what));
    }
    if labels.peek().is_some() && sources.len() > 1 && opts.arg("label").is_none() {
        let what = "rules with labels need option label() for several variables";
        return Err(SessionError::syntax(what));
    }
    let label_names: Vec<&str> = opts.arg("label").unwrap_or("").split_whitespace().collect();
    if let Some(name) = label_names.iter().find(|name| !is_confirmed_name(name)) {
        return Err(SessionError::runtime(7, format!("{name} invalid name")));
    }
    if labels.peek().is_some() && label_names.len() > 1 {
        return Err(SessionError::syntax("option label() names one value label"));
    }
    let labelled = |value| value != MISSING && label_key(value).is_some();
    if labels.any(|rule| !labelled(rule.target) || rule.label.as_ref().is_some_and(Vec::is_empty)) {
        let what = "value labels need a text and a whole number or an extended missing value";
        return Err(SessionError::syntax(what));
    }
    for src in &sources {
        if session
            .dataset()
            .variable(src)
            .is_some_and(|v| v.storage_type().is_string())
        {
            return Err(SessionError::runtime(
                108,
                format!("{src} is not a numeric variable"),
            ));
        }
    }
    let labeled: Vec<(i32, Vec<u8>)> = rules
        .iter()
        .filter_map(|r| {
            r.label
                .as_ref()
                .and_then(|l| label_key(r.target).map(|k| (k, l.clone())))
        })
        .collect();
    let copyrest = opts.flag("copyrest");
    let (mut last_changes, mut last_misfits) = (0usize, None);
    for (idx, src) in sources.iter().enumerate() {
        let var = session.dataset().variable(src).expect("resolved");
        let cur_type = var.storage_type();
        let src_label_bytes = var.label_raw_bytes().map(<[u8]>::to_vec);
        let original: Vec<StataNum> = (0..var.len())
            .map(|row| var.data().get_num(row).unwrap_or(MISSING))
            .collect();
        let finite_in_sample = original
            .iter()
            .zip(&mask)
            .filter_map(|(v, &on)| if on { v.finite() } else { None });
        let (lo, hi) = finite_in_sample.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
            (a.min(x), b.max(x))
        });
        // Black-box Stata 19.5: `recode` on a `float` variable compares rule match values and
        // range bounds at `float` precision (`float(-.66667)` matches rule `-.66667=...`),
        // whereas `double` variables compare at exact `double` precision.
        let stored = |n: StataNum, storage| match n {
            StataNum::Finite(x) if storage == StataStorageType::Float => {
                StataNum::Finite(f64::from(x as f32))
            }
            other => other,
        };
        let match_num = |n| stored(n, cur_type);
        let bound = |b: RangeBound| -> Option<StataNum> {
            match b {
                RangeBound::Min => lo.is_finite().then_some(StataNum::Finite(lo)),
                RangeBound::Max => hi.is_finite().then_some(StataNum::Finite(hi)),
                RangeBound::Value(x) => Some(match_num(x)),
            }
        };
        let generating = targets.is_some();
        let mut result: Vec<StataNum> = original
            .iter()
            .zip(&mask)
            .map(|(&v, &on)| {
                if !on {
                    return if generating && !copyrest { MISSING } else { v };
                }
                let hit = rules.iter().find(|r| {
                    r.matches.iter().any(|m| match m {
                        RecodeMatch::Point(p) => match (match_num(*p), v) {
                            (StataNum::Finite(a), StataNum::Finite(b)) => a == b,
                            (StataNum::Missing(a), StataNum::Missing(b)) => a == b,
                            _ => false,
                        },
                        RecodeMatch::Range(a, b) => match (bound(*a), bound(*b)) {
                            (Some(lb), Some(ub)) => {
                                cmp_stata_num(v, lb) != std::cmp::Ordering::Less
                                    && cmp_stata_num(v, ub) != std::cmp::Ordering::Greater
                            }
                            _ => false,
                        },
                        RecodeMatch::Missing => v.is_missing(),
                        RecodeMatch::NonMissing => !v.is_missing(),
                        RecodeMatch::Else => true,
                    })
                });
                hit.map_or(v, |r| r.target)
            })
            .collect();
        let mut storage = promoted_in_place(cur_type, &result);
        if generating {
            storage = session.default_numeric_type();
        }
        // `0.1` in place of the `0.1` of a `float` is no change.
        let changed = |v, out| v != out && v != stored(out, storage);
        let rows = original.iter().zip(&result).zip(&mask);
        let changed_rows = rows.filter(|((v, out), on)| **on && changed(**v, **out));
        let changes = changed_rows.count();
        // Black-box Stata 19.5: a new variable gets its values through the type of `set type`, and
        // keeps the type of its source if they all fit.
        if generating && cur_type != storage {
            result.iter_mut().for_each(|x| *x = stored(*x, storage));
            let misfits = count_misfits(cur_type, &result);
            last_misfits = Some(misfits);
            if misfits == 0 {
                storage = cur_type;
            }
        }
        let target_name = targets.as_ref().map(|t| t[idx].clone());
        let lname = opts
            .arg("label")
            .map(|s| s.trim().to_string())
            .or_else(|| (!labeled.is_empty()).then(|| target_name.clone().unwrap_or(src.clone())));
        let ds = session.dataset_mut();
        if let Some(name) = &target_name {
            let col = numeric_column(storage, &result)?;
            let mut new_var = StataVariable::new(name.as_str(), col);
            new_var.display_format = "%9.0g".to_string();
            let recode_label = match &src_label_bytes {
                Some(l) => {
                    let mut out = format!("RECODE of {src} (").into_bytes();
                    out.extend_from_slice(l);
                    out.push(b')');
                    out
                }
                None => format!("RECODE of {src}").into_bytes(),
            };
            let recode_label = crate::byte_text::truncate_label_bytes(&recode_label, 80);
            new_var.set_label_bytes(Some(recode_label));
            ds.add_variable(new_var)?;
            session.write_output_line(&format!("({changes} differences between {src} and {name})"));
        } else {
            // Without a change the data stay unchanged for `use` without `clear` too.
            if changes > 0 || storage != cur_type {
                let col = numeric_column(storage, &result)?;
                ds.replace_variable_data(src, col)?;
            }
            session.write_output_line(&format!("({src}: {changes} changes made)"));
        }
        last_changes = changes;
        if let Some(lname) = &lname
            && !labeled.is_empty()
        {
            let ds = session.dataset_mut();
            let mut map = ds
                .all_value_labels_raw_bytes()
                .remove(lname)
                .unwrap_or_default();
            for (k, l) in &labeled {
                map.insert(*k, l.clone());
            }
            ds.define_value_label_raw(lname.clone(), map);
            let var_name = target_name.clone().unwrap_or(src.clone());
            ds.set_variable_value_label(&var_name, Some(lname.clone()))?;
            fix_label_formats(ds, lname, Some(&var_name));
        }
    }
    let rr = session.r_returns_mut();
    rr.clear();
    // Black-box Stata 19.5: the values that did not fit, if a source has another type than `set type`.
    let n = last_misfits.unwrap_or(last_changes);
    rr.set_scalar("N", StataScalar::from_f64(n as f64));
    Ok(())
}

// =============================================================================================
// duplicates
// =============================================================================================

/// Groups of identical key rows among `mask` rows (first-appearance order inside each group).
fn duplicate_groups(
    ds: &StataDataset,
    vars: &[String],
    mask: &[bool],
    threads: usize,
) -> Result<RowGroups, SessionError> {
    let col_indices: Vec<usize> = vars
        .iter()
        .map(|name| {
            ds.variable_index(name)
                .ok_or_else(|| SessionError::runtime(111, format!("variable {name} not found")))
        })
        .collect::<Result<_, _>>()?;
    if mask.iter().all(|&m| m) {
        return Ok(ds.group_all_rows_sorted_with_threads(&col_indices, threads));
    }
    let rows: Vec<usize> = (0..ds.n_obs()).filter(|&r| mask[r]).collect();
    Ok(ds.group_rows_sorted_with_threads(&col_indices, &rows, threads))
}

fn exec_duplicates(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    // `duplicates tag, generate(n)`: the comma ends the word, too.
    let rest = rest.trim_start();
    let (sub, tail) = match rest.find(|c: char| c.is_whitespace() || c == ',') {
        Some(end) => (&rest[..end], rest[end..].trim()),
        None => (rest, ""),
    };
    let sub_l = sub.to_ascii_lowercase();
    let (main, opts_raw) = split_options(tail);
    let (main, if_expr, in_range) = extract_if_in(main)?;
    let opts = parse_convert_opts(
        opts_raw,
        &[
            ("generate", 1, true),
            ("force", 5, false),
            ("sorted", 3, false),
        ],
    )?;
    let explicit_vars = !main.trim().is_empty();
    let vars = resolve_varlist(session.dataset(), &main, true)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let groups = duplicate_groups(session.dataset(), &vars, &mask, session.processors())?;
    let n: usize = groups.total_rows();
    // Called once the options are known to be right.
    let count_sorts = |session: &StataSession| {
        if n == 0 {
            return Err(SessionError::runtime(2000, "no observations"));
        }
        sorts::count_duplicates_sorts(session, &sub_l, &vars, &mask, &groups);
        Ok(())
    };
    match sub_l.as_str() {
        "r" | "re" | "rep" | "repo" | "repor" | "report" => {
            count_sorts(session)?;
            let mut by_copies: BTreeMap<usize, usize> = BTreeMap::new();
            for g in &groups {
                *by_copies.entry(g.len()).or_default() += g.len();
            }
            session.write_output_line("--------------------------------------");
            session.write_output_line("   Copies | Observations       Surplus");
            session.write_output_line("----------+---------------------------");
            for (copies, obs) in &by_copies {
                session.write_output_line(&format!(
                    "{copies:>9} | {obs:>12} {:>13}",
                    obs - obs / copies
                ));
            }
            session.write_output_line("--------------------------------------");
            let rr = session.r_returns_mut();
            rr.clear();
            rr.set_scalar("N", StataScalar::from_f64(n as f64));
            rr.set_scalar("unique_value", StataScalar::from_f64(groups.len() as f64));
            Ok(())
        }
        "e" | "ex" | "exa" | "exam" | "examp" | "exampl" | "example" | "examples" | "l" | "li"
        | "lis" | "list" => {
            count_sorts(session)?;
            if !session.output_enabled() {
                return Ok(());
            }
            let examples = sub_l.starts_with('e');
            for g in groups.iter().filter(|g| g.len() > 1) {
                let shown: &[usize] = if examples { &g[..1] } else { g };
                for &row in shown {
                    let ds = session.dataset();
                    let cells: Vec<String> = vars
                        .iter()
                        .map(|v| {
                            ds.variable(v)
                                .and_then(|var| var.data().get(row))
                                .map(|val| match val {
                                    StataValue::Numeric(StataNum::Finite(x)) => {
                                        format_stata_number(x)
                                    }
                                    StataValue::Numeric(StataNum::Missing(m)) => {
                                        m.as_str().to_string()
                                    }
                                    other => value_text(&other),
                                })
                                .unwrap_or_default()
                        })
                        .collect();
                    let line = format!("{:>6}  {:>5}  {}", g.len(), row + 1, cells.join("  "));
                    session.write_output_line(&line);
                }
            }
            Ok(())
        }
        "t" | "ta" | "tag" => {
            let gen_name = opts
                .generate
                .clone()
                .ok_or_else(|| SessionError::runtime(198, "option generate() required"))?;
            if !is_valid_stata_varname(&gen_name) {
                return Err(SessionError::runtime(
                    198,
                    format!("{gen_name} invalid name"),
                ));
            }
            ensure_new_var(session.dataset(), &gen_name)?;
            count_sorts(session)?;
            let mut values = vec![MISSING; session.dataset().n_obs()];
            for g in &groups {
                for &row in g {
                    values[row] = StataNum::Finite((g.len() - 1) as f64);
                }
            }
            let storage = smallest_integer_type(&values).unwrap_or(StataStorageType::Long);
            let col = numeric_column(storage, &values)?;
            let mut var = StataVariable::new(gen_name.as_str(), col);
            var.display_format = "%12.0g".to_string();
            session.dataset_mut().add_variable(var)
        }
        "d" | "dr" | "dro" | "drop" => {
            if explicit_vars && !opts.flag("force") {
                return Err(SessionError::runtime(
                    198,
                    "force option required with duplicates drop varlist",
                ));
            }
            count_sorts(session)?;
            // `r(N)`: observations examined (the `if`/`in` sample, before dropping).
            let examined: usize = groups.total_rows();
            let mut keep = vec![true; session.dataset().n_obs()];
            let mut dropped = 0usize;
            for g in &groups {
                for &row in &g[1..] {
                    keep[row] = false;
                    dropped += 1;
                }
            }
            if dropped > 0 {
                session.dataset_mut().retain_rows(&keep)?;
            }
            session.write_output_line(&format!(
                "({dropped} observation{} deleted)",
                if dropped == 1 { "" } else { "s" }
            ));
            let rr = session.r_returns_mut();
            rr.clear();
            rr.set_scalar("N", StataScalar::from_f64(examined as f64));
            rr.set_scalar("N_drop", StataScalar::from_f64(dropped as f64));
            Ok(())
        }
        _ => Err(SessionError::syntax(format!(
            "invalid duplicates subcommand {sub}"
        ))),
    }
}

// =============================================================================================
// order / format / compress
// =============================================================================================

/// Natural ("sequential") name ordering: digit runs compare numerically (`x2` < `x10`).
pub(crate) fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0, 0);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let si = i;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            let sj = j;
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let na = a[si..i].trim_start_matches('0');
            let nb = b[sj..j].trim_start_matches('0');
            let o = na.len().cmp(&nb.len()).then_with(|| na.cmp(nb));
            if o != Ordering::Equal {
                return o;
            }
        } else {
            let o = ab[i].cmp(&bb[j]);
            if o != Ordering::Equal {
                return o;
            }
            i += 1;
            j += 1;
        }
    }
    (ab.len() - i).cmp(&(bb.len() - j))
}

/// Legacy `move var1 var2`: relocate `var1` to the position of `var2` (forward moves place
/// `var1` immediately after `var2`; backward moves place `var1` immediately before `var2`).
fn exec_move(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on move"));
    }
    let vars = resolve_varlist(session.dataset(), main, false)?;
    if vars.len() != 2 {
        return Err(SessionError::runtime(
            if vars.len() < 2 { 102 } else { 103 },
            "move requires exactly two variables",
        ));
    }
    let idx0 = session.dataset().variable_index(&vars[0]);
    let idx1 = session.dataset().variable_index(&vars[1]);
    if idx0 == idx1 {
        return Ok(());
    }
    if idx0 < idx1 {
        exec_order(session, &format!("{}, after({})", vars[0], vars[1]))
    } else {
        exec_order(session, &format!("{}, before({})", vars[0], vars[1]))
    }
}

fn exec_order(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let opts = parse_convert_opts(
        opts_raw,
        &[
            ("first", 1, false),
            ("last", 1, false),
            ("before", 1, true),
            ("after", 1, true),
            ("alphabetic", 1, false),
            ("sequential", 3, false),
        ],
    )?;
    let positions = usize::from(opts.flag("first"))
        + usize::from(opts.flag("last"))
        + usize::from(opts.arg("before").is_some())
        + usize::from(opts.arg("after").is_some());
    if positions > 1 {
        return Err(SessionError::runtime(
            198,
            "only one of first, last, before(), or after() allowed",
        ));
    }
    let mut vars = resolve_varlist(session.dataset(), main, false)?;
    if opts.flag("sequential") {
        vars.sort_by(|a, b| natural_cmp(a, b));
    } else if opts.flag("alphabetic") {
        vars.sort();
    }
    // Positions instead of names: wide data are reordered in long loops.
    let ds = session.dataset();
    let position = |name: &String| ds.variable_index(name).expect("resolved");
    let vars: Vec<usize> = vars.iter().map(position).collect();
    let n_vars = ds.n_vars();
    let mut listed = vec![false; n_vars];
    for &idx in &vars {
        listed[idx] = true;
    }
    let anchor = |raw: &str| -> Result<usize, SessionError> {
        let name = single_var(ds, raw)?;
        let idx = position(&name);
        if listed[idx] {
            return Err(SessionError::runtime(
                198,
                format!("{name} may not be in the varlist"),
            ));
        }
        Ok(idx)
    };
    // The variables that are not listed and stand before this position stay in front.
    let split = if opts.flag("last") {
        n_vars
    } else if let Some(b) = opts.arg("before") {
        anchor(b)?
    } else if let Some(a) = opts.arg("after") {
        anchor(a)? + 1
    } else {
        0
    };
    let mut new_order = Vec::with_capacity(n_vars);
    new_order.extend((0..split).filter(|&idx| !listed[idx]));
    new_order.extend(vars);
    new_order.extend((split..n_vars).filter(|&idx| !listed[idx]));
    session.dataset_mut().reorder_variables_by_index(&new_order);
    Ok(())
}

/// `aorder [varlist]`: legacy alphabetical-sequential variable ordering (`order varlist, seq`).
fn exec_aorder(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if !opts_raw.trim().is_empty() {
        return Err(SessionError::syntax("options not allowed on aorder"));
    }
    let vars_raw = main.trim();
    let target = if vars_raw.is_empty() {
        "_all"
    } else {
        vars_raw
    };
    exec_order(session, &format!("{target}, sequential"))
}

// =============================================================================================
// mvdecode / mvencode
// =============================================================================================

fn parse_mv_code(raw: &str) -> Option<StataMissing> {
    StataMissing::parse_tag(raw.trim())
}

fn mv_code_rank(m: StataMissing) -> u8 {
    m.index() as u8
}

enum MvDecodeMatcher {
    Exact(f64),
}

impl MvDecodeMatcher {
    fn matches(&self, v: f64, is_float: bool) -> bool {
        let Self::Exact(t) = *self;
        if is_float {
            let tf = t as f32;
            tf.is_finite() && (v as f32) == tf
        } else {
            (v - t).abs() == 0.0
        }
    }
}

fn parse_mvdecode_lhs(lhs: &str) -> Result<Vec<MvDecodeMatcher>, SessionError> {
    let trimmed = lhs.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("mvdecode: empty rule"));
    }
    // Black-box Stata 19.5: `mvdecode` LHS rules are standard Stata numlists (supporting
    // `a/b` ascending/descending, `a(d)b`, `a[d]b`, `a b to c`, `a b : c`, commas, etc.).
    // Keywords such as `else` are r(121) (invalid numlist). Each expanded value is normalized
    // via Stata's `%15.0g` numlist rendering so fractional steps like `0(.1)40` match Stata.
    let normalized = trimmed.replace(',', " ");
    let vals = crate::runtime::control_flow::expand_numlist(&normalized)
        .map_err(|_| SessionError::runtime(121, format!("invalid numlist `{trimmed}`")))?;
    let mut matchers = Vec::with_capacity(vals.len());
    for v in vals {
        if !v.is_finite() {
            return Err(SessionError::runtime(121, format!("invalid number `{v}`")));
        }
        let snapped = crate::runtime::expr_ext::format_display(StataNum::from_f64(v), "%15.0g")
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|x| x.is_finite())
            .unwrap_or(v);
        matchers.push(MvDecodeMatcher::Exact(snapped));
    }
    Ok(matchers)
}

/// `mvdecode varlist [if] [in], mv(numlist | numlist=mvc [\ numlist=mvc ...] [\ else=mvc])`.
fn exec_mvdecode(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut mv_arg: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "mv" {
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("mv() required"))?;
            mv_arg = Some(a.to_string());
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let mv_spec = mv_arg.ok_or_else(|| SessionError::syntax("option mv() required"))?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    if varlist_raw.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    let branches: Vec<&str> = mv_spec.split('\\').collect();
    let mut rules: Vec<(Vec<MvDecodeMatcher>, StataMissing)> = Vec::new();
    if branches.len() == 1 && !branches[0].contains('=') {
        let matchers = parse_mvdecode_lhs(branches[0])?;
        rules.push((matchers, StataMissing::Dot));
    } else {
        for branch in branches {
            let Some((lhs, rhs)) = branch.split_once('=') else {
                return Err(SessionError::syntax(format!(
                    "mvdecode: invalid mv() rule `{branch}`"
                )));
            };
            let target = parse_mv_code(rhs).ok_or_else(|| {
                SessionError::syntax(format!(
                    "mvdecode: invalid missing value code `{}`",
                    rhs.trim()
                ))
            })?;
            let matchers = parse_mvdecode_lhs(lhs)?;
            rules.push((matchers, target));
        }
    }

    let n_obs = session.dataset().n_obs();
    for vname in &vars {
        let Some(var) = session.dataset().variable(vname) else {
            continue;
        };
        if var.storage_type().is_string() {
            continue;
        }
        let cur_type = var.storage_type();
        let is_float = cur_type == StataStorageType::Float;
        let mut result = Vec::with_capacity(n_obs);
        let mut changes = 0usize;
        for (row, &on) in mask.iter().enumerate().take(n_obs) {
            let cur = var.data().get_num(row).unwrap_or(MISSING);
            let next = if on && let StataNum::Finite(v) = cur {
                if let Some((_, mvc)) = rules
                    .iter()
                    .find(|(ms, _)| ms.iter().any(|m| m.matches(v, is_float)))
                {
                    changes += 1;
                    StataNum::Missing(*mvc)
                } else {
                    cur
                }
            } else {
                cur
            };
            result.push(next);
        }
        if changes > 0 {
            let col = numeric_column(cur_type, &result)?;
            session.dataset_mut().replace_variable_data(vname, col)?;
            session.write_output_line(&format!(
                "{vname:>12}: {changes} missing value{} generated",
                if changes == 1 { "" } else { "s" }
            ));
        }
    }
    Ok(())
}

enum MvEncodeMatcher {
    Code(StataMissing),
    Range { lo: u8, hi: u8 },
    Else,
}

impl MvEncodeMatcher {
    fn matches(&self, m: StataMissing) -> bool {
        let r = mv_code_rank(m);
        match *self {
            Self::Code(c) => m == c,
            Self::Range { lo, hi } => r >= lo && r <= hi,
            Self::Else => true,
        }
    }
}

fn parse_mvencode_lhs(lhs: &str) -> Result<Vec<MvEncodeMatcher>, SessionError> {
    let trimmed = lhs.trim();
    if trimmed.is_empty() {
        return Err(SessionError::syntax("mvencode: empty rule"));
    }
    if trimmed.eq_ignore_ascii_case("else") {
        return Ok(vec![MvEncodeMatcher::Else]);
    }
    let normalized = trimmed.replace(',', " ");
    let mut matchers = Vec::new();
    for tok in normalized.split_whitespace() {
        if let Some((a, b)) = tok.split_once('/') {
            let ma = parse_mv_code(a).ok_or_else(|| {
                SessionError::syntax(format!("mvencode: invalid missing value `{a}`"))
            })?;
            let mb = parse_mv_code(b).ok_or_else(|| {
                SessionError::syntax(format!("mvencode: invalid missing value `{b}`"))
            })?;
            let (lo, hi) = (mv_code_rank(ma), mv_code_rank(mb));
            if lo > hi {
                return Err(SessionError::syntax(format!(
                    "mvencode: invalid range `{tok}`"
                )));
            }
            matchers.push(MvEncodeMatcher::Range { lo, hi });
        } else {
            let m = parse_mv_code(tok).ok_or_else(|| {
                SessionError::syntax(format!("mvencode: invalid missing value `{tok}`"))
            })?;
            matchers.push(MvEncodeMatcher::Code(m));
        }
    }
    Ok(matchers)
}

/// `mvencode varlist [if] [in], mv(# | mvc=# [\ mvc=# ...] [\ else=#]) [override]`.
fn exec_mvencode(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut mv_arg: Option<String> = None;
    let mut override_clash = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "mv" {
            let a = opt
                .arg
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SessionError::syntax("mv() required"))?;
            mv_arg = Some(a.to_string());
        } else if opt_matches(&l, "override", 1) && opt.arg.is_none() {
            override_clash = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let mv_spec = mv_arg.ok_or_else(|| SessionError::syntax("option mv() required"))?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    if varlist_raw.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let vars = resolve_varlist(session.dataset(), varlist_raw.trim(), false)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;

    let branches: Vec<&str> = mv_spec.split('\\').collect();
    let mut rules: Vec<(Vec<MvEncodeMatcher>, f64)> = Vec::new();
    if branches.len() == 1 && !branches[0].contains('=') {
        let val: f64 = branches[0].trim().parse().map_err(|_| {
            SessionError::syntax(format!("mvencode: invalid number `{}`", branches[0]))
        })?;
        if !val.is_finite() {
            return Err(SessionError::syntax("mvencode: finite number required"));
        }
        rules.push((vec![MvEncodeMatcher::Else], val));
    } else {
        for branch in branches {
            let Some((lhs, rhs)) = branch.split_once('=') else {
                return Err(SessionError::syntax(format!(
                    "mvencode: invalid mv() rule `{branch}`"
                )));
            };
            let val: f64 = rhs.trim().parse().map_err(|_| {
                SessionError::syntax(format!("mvencode: invalid number `{}`", rhs.trim()))
            })?;
            if !val.is_finite() {
                return Err(SessionError::syntax("mvencode: finite number required"));
            }
            let matchers = parse_mvencode_lhs(lhs)?;
            rules.push((matchers, val));
        }
    }

    let n_obs = session.dataset().n_obs();
    if !override_clash {
        for vname in &vars {
            let Some(var) = session.dataset().variable(vname) else {
                continue;
            };
            if var.storage_type().is_string() {
                continue;
            }
            let targets: Vec<f64> = rules.iter().map(|(_, v)| *v).collect();
            let is_float = var.storage_type() == StataStorageType::Float;
            for (row, &on) in mask.iter().enumerate().take(n_obs) {
                if !on {
                    continue;
                }
                if let Some(StataNum::Finite(v)) = var.data().get_num(row)
                    && targets.iter().any(|&t| {
                        if is_float {
                            (v as f32) == (t as f32)
                        } else {
                            (v - t).abs() == 0.0
                        }
                    })
                {
                    return Err(SessionError::runtime(
                        9,
                        format!("{vname}: already contains {v}"),
                    ));
                }
            }
        }
    }

    for vname in &vars {
        let Some(var) = session.dataset().variable(vname) else {
            continue;
        };
        if var.storage_type().is_string() {
            continue;
        }
        let cur_type = var.storage_type();
        let mut result = Vec::with_capacity(n_obs);
        let mut changes = 0usize;
        for (row, &on) in mask.iter().enumerate().take(n_obs) {
            let cur = var.data().get_num(row).unwrap_or(MISSING);
            let next = if on && let StataNum::Missing(m) = cur {
                if let Some((_, val)) = rules
                    .iter()
                    .find(|(ms, _)| ms.iter().any(|mat| mat.matches(m)))
                {
                    changes += 1;
                    StataNum::Finite(*val)
                } else {
                    cur
                }
            } else {
                cur
            };
            result.push(next);
        }
        if changes > 0 {
            let storage = promoted_in_place(cur_type, &result);
            let col = numeric_column(storage, &result)?;
            session.dataset_mut().replace_variable_data(vname, col)?;
            session.write_output_line(&format!(
                "{vname:>12}: {changes} missing value{} recoded",
                if changes == 1 { "" } else { "s" }
            ));
        }
    }
    Ok(())
}

fn exec_format(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    use crate::runtime::expr_ext::{DisplayFormat, parse_display_format};
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    let fmt_pos = tokens.iter().position(|t| t.starts_with('%'));
    let Some(fmt_pos) = fmt_pos else {
        let vars = resolve_varlist(session.dataset(), rest, true)?;
        for v in vars {
            let fmt = session
                .dataset()
                .variable(&v)
                .expect("resolved")
                .display_format
                .clone();
            session.write_output_line(&format!("  {v:<12} {fmt}"));
        }
        return Ok(());
    };
    let fmt = tokens[fmt_pos];
    let var_toks: Vec<&str> = tokens
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != fmt_pos)
        .map(|(_, t)| *t)
        .collect();
    let vars = resolve_varlist(session.dataset(), &var_toks.join(" "), false)?;
    let parsed = parse_display_format(fmt)
        .ok_or_else(|| SessionError::runtime(120, format!("{fmt} invalid format")))?;
    let is_str_fmt = matches!(parsed, DisplayFormat::Str { .. });
    for v in &vars {
        let is_str_var = session
            .dataset()
            .variable(v)
            .is_some_and(|var| var.storage_type().is_string());
        if is_str_var != is_str_fmt {
            return Err(SessionError::runtime(
                120,
                format!("{fmt} invalid format for {v}"),
            ));
        }
    }
    let ds = session.dataset_mut();
    for v in &vars {
        ds.set_variable_format(v, fmt)?;
    }
    Ok(())
}

/// `%[-]Ws` narrowed to `max(9, width)` when wider (after `compress` shrinks a string).
fn narrowed_string_format(fmt: &str, width: usize) -> Option<String> {
    let body = fmt.strip_prefix('%')?;
    let (left, body) = match body.strip_prefix('-') {
        Some(b) => ("-", b),
        None => ("", body),
    };
    let digits = body.strip_suffix('s')?;
    let w: usize = digits.parse().ok()?;
    let target = width.max(9);
    (w > target).then(|| format!("%{left}{target}s"))
}

/// The integer type that `compress` gives to a numeric column, if any.
///
/// Black-box Stata 19.5: `compress` only demotes a numeric variable to a strictly narrower integer
/// storage type (`storage_bytes(t) < storage_bytes(cur)`): it never demotes `double` to `float`
/// (even for exact binary fractions) and never demotes `float` to `long` (both are 4 bytes).
fn narrower_integer_type(col: &ColumnData) -> Option<StataStorageType> {
    /// Reads the cells only as far as a narrower type is still possible.
    fn scan<P: PackedNum>(cells: &[P], bytes: usize) -> Option<StataStorageType> {
        let (mut low, mut high) = (0.0_f64, 0.0_f64);
        let mut narrower = Some(StataStorageType::Byte);
        for block in cells.chunks(1024) {
            let mut whole = true;
            for value in block.iter().filter_map(|cell| cell.finite_f64()) {
                // Numbers beyond the range of an `i32` do not come back either: no type holds them.
                whole &= f64::from(value as i32) == value;
                low = low.min(value);
                high = high.max(value);
            }
            let range = [StataNum::Finite(low), StataNum::Finite(high)];
            let holds_all = smallest_integer_type(&range).filter(|_| whole);
            narrower = Some(holds_all.filter(|&ty| storage_bytes(ty) < bytes)?);
        }
        narrower
    }
    let bytes = storage_bytes(col.storage_type());
    match col {
        ColumnData::Int(cells) => scan(cells, bytes),
        ColumnData::Long(cells) => scan(cells, bytes),
        ColumnData::Float(cells) => scan(cells, bytes),
        ColumnData::Double(cells) => scan(cells, bytes),
        // No type is narrower than `byte`.
        ColumnData::Byte(_) | ColumnData::Str(_) | ColumnData::StrL(_) => None,
    }
}

fn exec_compress(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let vars = resolve_varlist(session.dataset(), rest, true)?;
    let mut saved = 0usize;
    for name in &vars {
        let var = session.dataset().variable(name).expect("resolved");
        let cur = var.storage_type();
        match var.data() {
            ColumnData::Str(str_col) => {
                let width = str_col.width();
                let longest = str_col.max_byte_len().max(1);
                if longest < usize::from(width) {
                    let new_w = u16::try_from(longest).unwrap_or(width);
                    let col = ColumnData::Str(str_col.recast_width(new_w));
                    let fmt = var.display_format.clone();
                    saved += (usize::from(width) - longest) * var.len();
                    let ds = session.dataset_mut();
                    ds.recast_variable_data(name, col)?;
                    let after = ds.variable(name).expect("present").display_format.clone();
                    let base = if after == fmt { fmt } else { after };
                    if let Some(f) = narrowed_string_format(&base, longest) {
                        ds.set_variable_format(name, f)?;
                    }
                    session.write_output_line(&format!(
                        "  variable {name} was str{width} now str{new_w}"
                    ));
                }
            }
            ColumnData::StrL(vals) => {
                // Black-box Stata 19.5: `compress` converts a `strL` variable with no embedded NUL
                // byte (with `N > 0` and max byte length <= 2045) to `str#` (`# = max(1, longest)`)
                // whenever fixed-width storage (`N * #`) is strictly smaller than `strL` storage
                // (`32 * n_nonempty + 8 * n_empty + sum_{unique non-empty s}(49 + s.len())`).
                let n = vals.len();
                let mut has_nul = false;
                let mut max_len = 0usize;
                for v in vals {
                    let b = v.as_bytes();
                    if b.contains(&0) {
                        has_nul = true;
                        break;
                    }
                    max_len = max_len.max(b.len());
                }
                if n > 0 && !has_nul && max_len <= usize::from(crate::dataset::MAX_FIXED_STR_WIDTH)
                {
                    let mut uniq: std::collections::HashSet<&[u8]> =
                        std::collections::HashSet::new();
                    let mut uniq_cost: u128 = 0;
                    let mut n_nonempty: u128 = 0;
                    for v in vals {
                        let b = v.as_bytes();
                        if !b.is_empty() {
                            n_nonempty += 1;
                            if uniq.insert(b) {
                                uniq_cost += 49u128 + b.len() as u128;
                            }
                        }
                    }
                    let n_empty = (n as u128) - n_nonempty;
                    let target_w = max_len.max(1);
                    let strl_bytes = 32u128 * n_nonempty + 8u128 * n_empty + uniq_cost;
                    let str_bytes = (n as u128) * (target_w as u128);
                    if strl_bytes > str_bytes {
                        let new_w =
                            u16::try_from(target_w).unwrap_or(crate::dataset::MAX_FIXED_STR_WIDTH);
                        let col = ColumnData::Str(crate::dataset::FixedStrColumn::from_bytes_iter(
                            new_w,
                            vals.iter().map(crate::dataset::StrLValue::as_bytes),
                        ));
                        let fmt = var.display_format.clone();
                        saved += (strl_bytes - str_bytes) as usize;
                        let ds = session.dataset_mut();
                        ds.recast_variable_data(name, col)?;
                        let align = match fmt.as_bytes().get(1) {
                            Some(b'-') => "-",
                            Some(b'~') => "~",
                            _ => "",
                        };
                        if fmt.starts_with('%') && fmt.ends_with('s') {
                            ds.set_variable_format(name, format!("%{align}{}s", target_w.max(9)))?;
                        }
                        session.write_output_line(&format!(
                            "  variable {name} was strL now str{new_w}"
                        ));
                    }
                }
            }
            col => {
                if let Some(t) = narrower_integer_type(col) {
                    let col = crate::dataset::cast_column(col, t)?;
                    saved += (storage_bytes(cur) - storage_bytes(t)) * col.len();
                    session.dataset_mut().recast_variable_data(name, col)?;
                    session.write_output_line(&format!(
                        "  variable {name} was {} now {}",
                        storage_name(cur),
                        storage_name(t)
                    ));
                }
            }
        }
    }
    session.release_spare_room();
    session.write_output_line(&format!("  ({saved} bytes saved)"));
    Ok(())
}

/// `recast type varlist [, force]`: change the storage type of existing variables
/// (black-box Stata/SE 19.5, `mata_parity_recast_command`).
///
/// - `type` is `byte`/`int`/`long`/`float`/`double`/`str1`..`str2045`/`strL`, matched exactly
///   (`BYTE`, `strl`, `str0`, `str2046`, `foo` are `_rc = 109`). The only option is `force`
///   (abbreviations or repeats are `_rc = 198`); `if`/`in` are `_rc = 101`; a missing varlist
///   is `_rc = 100`; an unknown variable is `_rc = 111` before anything changes.
/// - Each variable is retyped on its own. A conversion that would change any value (numeric
///   truncation toward zero, out-of-range values becoming `.`, `float` rounding, `str#` byte
///   truncation) is skipped with a note unless `force` is given; `_rc` stays `0`.
/// - Crossing numeric and string storage is `_rc = 109`, but only after every other listed
///   variable has been retyped.
/// - Extended missing values, numeric display formats, and the declared sort order are kept;
///   a default `%Ws` string format follows the new width. The retype goes through
///   [`StataDataset::recast_variable_data`].
fn exec_recast(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut force = false;
    for opt in opts_raw.split_whitespace() {
        if opt == "force" && !force {
            force = true;
        } else {
            return Err(SessionError::syntax(format!("option {opt} not allowed")));
        }
    }
    let tokens: Vec<&str> = main.split_whitespace().collect();
    if tokens.contains(&"if") {
        return Err(SessionError::runtime(101, "if not allowed"));
    }
    if tokens.contains(&"in") {
        return Err(SessionError::runtime(101, "in range not allowed"));
    }
    if tokens.len() < 2 {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let target = StataStorageType::parse(tokens[0])
        .ok_or_else(|| SessionError::type_mismatch(format!("{} invalid type", tokens[0])))?;
    let vars = resolve_varlist(session.dataset(), &tokens[1..].join(" "), false)?;
    let mut mismatch: Option<String> = None;
    for name in &vars {
        let var = session.dataset().variable(name).expect("resolved");
        let cur = var.storage_type();
        if cur == target {
            continue;
        }
        if cur.is_string() != target.is_string() {
            mismatch.get_or_insert_with(|| name.clone());
            continue;
        }
        let (col, changed) = recast_column(var.data(), target)?;
        let plural = if changed == 1 { "" } else { "s" };
        if changed > 0 && !force {
            session.write_output_line(&format!(
                "{name}:  {changed} value{plural} would be changed; not changed"
            ));
            continue;
        }
        let keys = session.dataset().sort_keys().to_vec();
        let ds = session.dataset_mut();
        ds.recast_variable_data(name, col)?;
        ds.set_sort_keys(keys);
        if changed > 0 {
            session.write_output_line(&format!("{name}:  {changed} value{plural} changed"));
        }
    }
    match mismatch {
        Some(name) => Err(SessionError::type_mismatch(format!(
            "{name}: type mismatch; cannot recast between numeric and string"
        ))),
        None => Ok(()),
    }
}

/// `col` converted to `target` storage of the same kind (numeric or string) with `force`
/// semantics, plus the number of values the conversion changes.
fn recast_column(
    col: &ColumnData,
    target: StataStorageType,
) -> Result<(ColumnData, usize), SessionError> {
    if target.is_numeric() {
        let out = crate::dataset::cast_column(col, target)?;
        let changed = (0..col.len())
            .filter(|&r| {
                let (a, b) = (col.get_num(r), out.get_num(r));
                match (a, b) {
                    (Some(a), Some(b)) => a.cmp_stata(b) != Ordering::Equal,
                    _ => a.is_some() != b.is_some(),
                }
            })
            .count();
        return Ok((out, changed));
    }
    let StataStorageType::Str(width) = target else {
        // `strL` holds every `str#` value unchanged.
        return Ok((crate::dataset::cast_column(col, target)?, 0));
    };
    let bytes: Vec<&[u8]> = match col {
        ColumnData::Str(str_col) => str_col.iter().collect(),
        ColumnData::StrL(values) => values.iter().map(StrLValue::as_bytes).collect(),
        _ => return Err(SessionError::type_mismatch("type mismatch")),
    };
    let mut changed = 0usize;
    let mut out = FixedStrColumn::with_capacity(width, bytes.len());
    let max_b = usize::from(width);
    for &b in &bytes {
        let nul_end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
        let clipped = &b[..nul_end.min(max_b)];
        if clipped != b {
            changed += 1;
        }
        out.push_clipped_bytes(clipped);
    }
    Ok((ColumnData::Str(out), changed))
}

pub(crate) fn storage_bytes(t: StataStorageType) -> usize {
    match t {
        StataStorageType::Byte => 1,
        StataStorageType::Int => 2,
        StataStorageType::Long | StataStorageType::Float => 4,
        StataStorageType::Double => 8,
        StataStorageType::Str(w) => usize::from(w),
        StataStorageType::StrL => 8,
    }
}

// =============================================================================================
// tabulate (one- and two-way)
// =============================================================================================

#[derive(Default)]
struct TabOpts {
    missing: bool,
    generate: Option<String>,
    nolabel: bool,
    nofreq: bool,
    row: bool,
    column: bool,
    cell: bool,
    chi2: bool,
    /// The number of `exact(#)`, 0 without the test.
    exact: usize,
    cramers_v: bool,
    gamma: bool,
    taub: bool,
    lrchi2: bool,
    matcell: Option<String>,
    matrow: Option<String>,
    matcol: Option<String>,
    /// The most frequent category of a one-way table first.
    sort: bool,
}

impl TabOpts {
    /// Whether a test or a measure of association of a two-way table is asked for.
    fn any_statistic(&self) -> bool {
        self.chi2 || self.lrchi2 || self.cramers_v || self.gamma || self.taub || self.exact > 0
    }
}

/// The tests and measures of association of a two-way table need counts. The error of Stata 19.5
/// for a table with other weights, which comes before the weights are checked.
pub(crate) fn weight_without_tests(kind: WeightKind) -> Option<SessionError> {
    match kind {
        WeightKind::Analytic => Some(SessionError::runtime(
            406,
            "tests and measures of association not allowed with aweights",
        )),
        WeightKind::Importance => Some(SessionError::runtime(
            198,
            "tests and measures of association not allowed with iweights",
        )),
        _ => None,
    }
}

fn parse_tab_opts(raw: &str) -> Result<TabOpts, SessionError> {
    let mut t = TabOpts::default();
    for o in parse_options(raw)? {
        let n = o.name.as_str();
        let l = n.to_ascii_lowercase();
        let arg = || {
            o.arg
                .as_deref()
                .map(|s| s.trim().to_string())
                .ok_or_else(|| SessionError::syntax(format!("option {n}() requires an argument")))
        };
        if n == "V" || l == "v" {
            t.cramers_v = true;
        } else if opt_matches(&l, "missing", 1) {
            t.missing = true;
        } else if l == "g" && o.arg.is_none() {
            t.gamma = true;
        } else if opt_matches(&l, "generate", 1) {
            t.generate = Some(arg()?);
        } else if opt_matches(&l, "nolabel", 3) {
            t.nolabel = true;
        } else if opt_matches(&l, "label", 3) {
            t.nolabel = false;
        } else if opt_matches(&l, "nofreq", 3) {
            t.nofreq = true;
        } else if opt_matches(&l, "row", 1) {
            t.row = true;
        } else if opt_matches(&l, "column", 2) {
            t.column = true;
        } else if opt_matches(&l, "freq", 1) {
            t.nofreq = false;
        } else if opt_matches(&l, "cell", 2) {
            t.cell = true;
        } else if opt_matches(&l, "chi2", 2) {
            t.chi2 = true;
        } else if opt_matches(&l, "exact", 1) {
            t.exact = exact_memory(o.arg.as_deref())?;
        } else if opt_matches(&l, "gamma", 2) {
            t.gamma = true;
        } else if opt_matches(&l, "taub", 1) {
            t.taub = true;
        } else if opt_matches(&l, "lrchi2", 2) {
            t.lrchi2 = true;
        } else if opt_matches(&l, "all", 1) {
            t.chi2 = true;
            t.lrchi2 = true;
            t.cramers_v = true;
            t.gamma = true;
            t.taub = true;
        } else if l == "matcell" {
            t.matcell = Some(arg()?);
        } else if l == "matrow" {
            t.matrow = Some(arg()?);
        } else if l == "matcol" {
            t.matcol = Some(arg()?);
        } else if o.raw_name == "sort" && o.arg.is_none() && !t.sort {
            t.sort = true;
        } else if matches!(l.as_str(), "nokey" | "nofreq" | "missing")
            || opt_matches(&l, "expected", 3)
            || opt_matches(&l, "cchi2", 3)
            || opt_matches(&l, "clrchi2", 3)
            || opt_matches(&l, "wrap", 1)
            || opt_matches(&l, "plot", 1)
        {
        } else {
            return Err(SessionError::syntax(format!("option {n} not allowed")));
        }
    }
    Ok(t)
}

/// Distinct categories of one tabulated variable: per-row category index
/// ([`ColumnLevels::NONE`] outside the table) plus one representative row per category
/// (ascending Stata order).
struct TabAxis {
    name: String,
    codes: Vec<u32>,
    reps: Vec<usize>,
}

fn tab_axis(ds: &StataDataset, name: &str, included: &[bool], threads: usize) -> TabAxis {
    let column = ds.variable_index(name).expect("resolved");
    let levels = ds.column_levels(column, included, threads);
    TabAxis {
        name: name.to_string(),
        codes: levels.codes,
        reps: levels.first_rows,
    }
}

/// Category text as the table shows it (value label unless `nolabel`).
fn tab_category_text(ds: &StataDataset, var: &StataVariable, row: usize, nolabel: bool) -> String {
    match var.data().get(row) {
        Some(StataValue::Numeric(v)) => {
            if !nolabel && let Some(l) = lookup_value_label(ds, var, v) {
                return l.to_string();
            }
            match v {
                StataNum::Finite(x) => format_stata_number(x),
                StataNum::Missing(m) => m.as_str().to_string(),
            }
        }
        Some(other) => value_text(&other),
        None => String::new(),
    }
}

/// Category bytes embedded in `tabulate, generate()` variable labels (`var==text`).
fn tab_dummy_label_bytes(ds: &StataDataset, var: &StataVariable, row: usize) -> Vec<u8> {
    match var.data().get(row) {
        Some(StataValue::Numeric(v)) => {
            if let Some(raw) = lookup_value_label_bytes(ds, var, v) {
                return raw.to_vec();
            }
            match v {
                StataNum::Finite(x) => {
                    let fixed = format!("{x:11.4}");
                    if fixed.len() > 11 {
                        let e = format!("{x:.4e}");
                        let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
                        let exp: i32 = exp.parse().unwrap_or(0);
                        let sign = if exp < 0 { '-' } else { '+' };
                        format!("{:>11}", format!("{mant}e{sign}{:02}", exp.abs())).into_bytes()
                    } else {
                        fixed.into_bytes()
                    }
                }
                StataNum::Missing(StataMissing::Dot) => b"      .".to_vec(),
                StataNum::Missing(m) => format!("{:>11}", m.as_str()).into_bytes(),
            }
        }
        Some(other) => other
            .as_bytes_if_string()
            .map(<[u8]>::to_vec)
            .unwrap_or_default(),
        None => Vec::new(),
    }
}

fn column_vector(name_prefix: char, values: &[f64]) -> StataMatrix {
    StataMatrix::new(
        values.len(),
        1,
        (1..=values.len())
            .map(|i| (String::new(), format!("{name_prefix}{i}")))
            .collect(),
        vec![(String::new(), "c1".to_string())],
        values.iter().map(|v| MatrixCell::Finite(*v)).collect(),
    )
}

fn category_values(ds: &StataDataset, axis: &TabAxis) -> Result<Vec<MatrixCell>, SessionError> {
    let var = ds.variable(&axis.name).expect("resolved");
    axis.reps
        .iter()
        .map(|&row| match var.data().get_num(row) {
            Some(StataNum::Finite(x)) => Ok(MatrixCell::Finite(x)),
            Some(StataNum::Missing(m)) => Ok(MatrixCell::Missing(m)),
            None => Err(SessionError::runtime(
                198,
                "matrow()/matcol() not allowed with string variables",
            )),
        })
        .collect()
}

/// `tab1 varlist [if] [in] [weight] [, options]`: run one-way `tabulate` on each variable.
fn exec_tab1(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (body, weight_spec) =
        crate::estimation::sample::extract_weight_clause_with_default(main, WeightKind::Frequency)?;
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = crate::commands::stats::resolve_varlist_as_listed(
        session.dataset(),
        varlist_raw.trim(),
        false,
    )?;
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let tables = vars.into_iter().map(|v| vec![v]).collect();
    tabulate_each(
        session,
        tables,
        if_expr.as_deref(),
        in_range,
        weight_spec,
        opts_raw,
    )
}

/// `tabulate` for each of `tables`, one or two variables, below a line that names them. As in
/// Stata 19.5 all have the same rows: random numbers are drawn once, and `r()` in `if` is that
/// before the command. A weight reads the `r()` of the table before.
fn tabulate_each(
    session: &mut StataSession,
    tables: Vec<Vec<String>>,
    if_expr: Option<&str>,
    in_range: Option<InRange>,
    weight: Option<WeightSpec>,
    options: &str,
) -> Result<(), SessionError> {
    let mut clause = String::new();
    let [mut shown_if, mut shown_in] = [String::new(), String::new()];
    if let Some(condition) = if_expr {
        clause += &format!(" if ({condition})");
        let words: Vec<&str> = condition.split_whitespace().collect();
        let blank = if in_range.is_some() { " " } else { "" };
        shown_if = format!("if {}{blank}", words.join(" "));
    }
    if let Some(range) = in_range {
        let rows = range.resolve(session.dataset().n_obs())?;
        shown_in = format!("in {}/{}", rows.start() + 1, rows.end() + 1);
        clause += &format!(" {shown_in}");
    }
    let keeps_results = if_expr.is_some_and(reads_results);
    if let Some(weight) = weight {
        if keeps_results && tables.len() > 1 && reads_results(&weight.expr) {
            return Err(SessionError::not_implemented(
                "r() in both the condition and the weight of several tables",
            ));
        }
        clause += &format!(" [{}={}]", weight.kind.stata_name(), weight.expr);
    }
    if !options.trim().is_empty() {
        clause += &format!(", {options}");
    }
    // Stata 19.5 shows this error below the line that names the first table, and ends with `_rc` 0.
    let refuses_sort = tables.iter().any(|table| table.len() == 2)
        && parse_options(options)?.iter().any(|o| o.raw_name == "sort");
    let start = session.rng_state();
    let results = keeps_results.then(|| session.r_returns().clone());
    for table in tables {
        session.set_rng_state(start.clone());
        if let Some(results) = &results {
            *session.r_returns_mut() = results.clone();
        }
        session.write_output_line("");
        let name = table.join(" by ");
        session.write_output_line(&format!("-> tabulation of {name} {shown_if} {shown_in}"));
        if refuses_sort {
            session.write_output_line("option sort not allowed");
            return Ok(());
        }
        exec_tabulate(session, &format!("{}{clause}", table.join(" ")))?;
    }
    Ok(())
}

/// `tab2 varlist [if] [in] [weight] [, options]`: run two-way `tabulate` on every pair.
fn exec_tab2(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let main = split_options(rest).0;
    let (body, weight_spec) =
        crate::estimation::sample::extract_weight_clause_with_default(main, WeightKind::Frequency)?;
    if let Some(w) = &weight_spec
        && w.kind != WeightKind::Frequency
    {
        return Err(SessionError::runtime(
            101,
            format!("{}s not allowed", w.kind.stata_name()),
        ));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    let vars = crate::commands::stats::resolve_varlist_as_listed(
        session.dataset(),
        varlist_raw.trim(),
        false,
    )?;
    if vars.len() < 2 {
        return Err(SessionError::runtime(102, "too few variables specified"));
    }
    // `firstonly`, at least `first`: only the tables with the first variable.
    let names = ["first", "firsto", "firston", "firstonl", "firstonly"];
    let others = crate::runtime::ado_support::rename_option(rest, &names, None);
    let opts_raw = split_options(&others).1;
    let first_only = others != rest;
    let mut tables = Vec::new();
    for (at, first) in vars.iter().enumerate() {
        if at > 0 && first_only {
            break;
        }
        let others = vars[at + 1..].iter();
        tables.extend(others.map(|second| vec![first.clone(), second.clone()]));
    }
    tabulate_each(
        session,
        tables,
        if_expr.as_deref(),
        in_range,
        weight_spec,
        opts_raw,
    )
}

fn exec_tabulate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    if crate::commands::stats::tabulate_requests_summarize(opts_raw) {
        return crate::commands::stats::exec_tabulate_summarize(session, main, opts_raw);
    }
    let opts = parse_tab_opts(opts_raw)?;
    let (body, weight) =
        crate::estimation::sample::extract_weight_clause_with_default(main, WeightKind::Frequency)?;
    if let Some(w) = &weight
        && w.kind == WeightKind::Probability
    {
        session.r_returns_mut().clear();
        return Err(SessionError::runtime(101, "pweights not allowed"));
    }
    let (varlist_raw, if_expr, in_range) = extract_if_in(&body)?;
    // Expand each varlist token independently so `tab x x` stays a 2-way cross-tabulation
    // (2x2 diagonal frequency matrix) instead of deduplicating into a 1-way `tab x`.
    let mut vars = Vec::new();
    let joined_vars = crate::commands::join_range_spacing(&varlist_raw);
    for tok in joined_vars.split_whitespace() {
        vars.extend(resolve_varlist(session.dataset(), tok, false)?);
    }
    if vars.is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if vars.len() > 2 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    if opts.sort && vars.len() == 2 {
        return Err(SessionError::option_not_allowed("sort"));
    }
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let mut weights: Option<Vec<f64>> = match &weight {
        Some(w) => {
            let vals = eval_numeric_exp(session, &w.expr, &mask)?;
            if vars.len() == 2
                && opts.any_statistic()
                && let Some(error) = weight_without_tests(w.kind)
            {
                session.r_returns_mut().clear();
                return Err(error);
            }
            let mut out = Vec::with_capacity(vals.len());
            for (row, v) in vals.iter().enumerate() {
                match v.finite() {
                    Some(x) if mask[row] => {
                        if x < 0.0 {
                            return Err(SessionError::runtime(402, "negative weights encountered"));
                        }
                        if w.kind == WeightKind::Frequency && x.fract() != 0.0 {
                            return Err(SessionError::runtime(
                                401,
                                "may not use noninteger frequency weights",
                            ));
                        }
                        // Black-box Stata 19.5: a row with weight zero is not in the table.
                        mask[row] = x > 0.0;
                        out.push(x);
                    }
                    _ => {
                        mask[row] = false;
                        out.push(0.0);
                    }
                }
            }
            Some(out)
        }
        None => None,
    };
    let ds = session.dataset();
    let mut included = mask;
    if !opts.missing {
        for var in vars.iter().filter_map(|v| ds.variable(v)) {
            var.data().unselect_missing(&mut included);
        }
    }
    // aweights are rescaled to sum to the number of observations.
    let is_analytic = weight.is_some_and(|w| w.kind == WeightKind::Analytic);
    let rescaled_to = is_analytic.then(|| included.iter().filter(|&&b| b).count() as f64);
    let mut axes: Vec<TabAxis> = vars
        .iter()
        .map(|v| tab_axis(ds, v, &included, session.processors()))
        .collect();
    if vars.len() == 1 {
        tabulate_oneway(
            session,
            &opts,
            axes.remove(0),
            weights.as_deref(),
            rescaled_to,
        )
    } else {
        if opts.generate.is_some() {
            return Err(SessionError::runtime(
                198,
                "generate() not allowed with two-way tables",
            ));
        }
        if axes[0].reps.is_empty() {
            if !opts.nofreq {
                session.write_output_line("no observations");
            }
            session.r_returns_mut().clear();
            return Ok(());
        }
        if let (Some(n), Some(weights)) = (rescaled_to, &mut weights) {
            let used = weights.iter().zip(&included).filter(|(_, on)| **on);
            let total: f64 = used.map(|(w, _)| *w).sum();
            if total > 0.0 {
                weights.iter_mut().for_each(|w| *w *= n / total);
            }
        }
        tabulate_twoway(session, &opts, &axes, weights.as_deref())
    }
}

/// A frequency in `width` characters, 11 in a one-way and 10 in a two-way table. Black-box Stata
/// 19.5: as many digits as `width` leaves beside the commas if they fit without the zeros at the end,
/// else `%11.0gc` or `%10.0gc`. There are no commas where `total` has too many digits for them.
fn frequency_text(x: f64, width: usize, total: f64) -> String {
    let has_commas = total < 10f64.powi(width as i32 - 2) - 0.5;
    let shown = |x: f64, format: &str| {
        let format = parse_display_format(format).expect("a valid format");
        let text = format_parsed(StataNum::Finite(x), &format).unwrap_or_default();
        text.trim().to_string()
    };
    let with_commas = |text: &str| {
        let (whole, rest) = text.split_at(text.find('.').unwrap_or(text.len()));
        match whole.parse() {
            Ok(whole) if has_commas => shown(whole, "%20.0gc") + rest,
            _ => text.to_string(),
        }
    };
    let fits = |text: &String| text.len() <= width;
    if (1e-4..10f64.powi(width as i32)).contains(&x) {
        let exponent = x.log10().floor() as i32;
        let commas = if has_commas { exponent.max(0) / 3 } else { 0 };
        let digits = width as i32 - 1 - commas - exponent;
        // Without decimals a half is rounded up, not to even.
        let rounded = if digits > 0 { x } else { x.round() };
        let text = format!("{rounded:.*}", digits.max(0) as usize);
        let text = if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.')
        } else {
            &text
        };
        let text = with_commas(text.strip_prefix('0').unwrap_or(text));
        if fits(&text) {
            return text;
        }
    }
    let commas = if has_commas { "c" } else { "" };
    let text = shown(x, &format!("%{width}.0g{commas}"));
    Some(with_commas(&text)).filter(fits).unwrap_or(text)
}

/// With `rescaled_to` the frequencies add up to it. Scaling the sums by `rescaled_to / total`, not
/// each weight, gives the bits of Stata 19.5, and equal sums stay equal for `sort`.
fn tabulate_oneway(
    session: &mut StataSession,
    opts: &TabOpts,
    mut axis: TabAxis,
    weights: Option<&[f64]>,
    rescaled_to: Option<f64>,
) -> Result<(), SessionError> {
    let k = axis.reps.len();
    let mut freq = vec![0.0; k];
    for (row, &c) in axis.codes.iter().enumerate() {
        if c != ColumnLevels::NONE {
            freq[c as usize] += weights.map_or(1.0, |w| w[row]);
        }
    }
    if let Some(n) = rescaled_to {
        // Stata adds the groups in the order in which the rows reach them.
        let mut is_new = vec![true; k];
        let codes = axis.codes.iter().map(|&c| c as usize);
        let first = codes.filter(|&c| c < k && std::mem::take(&mut is_new[c]));
        let total: f64 = first.map(|c| freq[c]).sum();
        if total > 0.0 {
            let scale = n / total;
            freq.iter_mut().for_each(|f| *f *= scale);
        }
    }
    let total: f64 = freq.iter().sum();
    if opts.sort {
        // Equal frequencies stay in the order of the values.
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| freq[b].total_cmp(&freq[a]));
        let mut place = vec![0; k];
        for (to, &from) in (0..).zip(&order) {
            place[from] = to;
        }
        freq = order.iter().map(|&c| freq[c]).collect();
        axis.reps = order.iter().map(|&c| axis.reps[c]).collect();
        for code in axis.codes.iter_mut().filter(|c| **c != ColumnLevels::NONE) {
            *code = place[*code as usize];
        }
    }
    if let Some(stub) = &opts.generate {
        let names: Vec<String> = (1..=k).map(|i| format!("{stub}{i}")).collect();
        for n in &names {
            if !is_valid_stata_varname(n) {
                return Err(SessionError::runtime(198, format!("{n} invalid name")));
            }
            ensure_new_var(session.dataset(), n)?;
        }
        let ds = session.dataset();
        let var = ds.variable(&axis.name).expect("resolved");
        let labels: Vec<Vec<u8>> = axis
            .reps
            .iter()
            .map(|&r| {
                let mut out = format!("{}==", axis.name).into_bytes();
                out.extend_from_slice(&tab_dummy_label_bytes(ds, var, r));
                crate::byte_text::truncate_label_bytes(&out, 80)
            })
            .collect();
        for (c, name) in names.iter().enumerate() {
            let cells = axis.codes.iter().map(|&code| match code {
                ColumnLevels::NONE => PackedByte::MISSING_DOT,
                code => PackedByte::finite(i8::from(code as usize == c)),
            });
            let col = ColumnData::Byte(PackedCol::from_vec_with_hint(cells.collect(), None));
            session
                .dataset_mut()
                .add_variable(StataVariable::new(name, col))?;
            session
                .dataset_mut()
                .set_variable_label_bytes(name, Some(labels[c].clone()))?;
            session.dataset_mut().set_variable_format(name, "%8.0g")?;
        }
    }
    if k == 0 {
        session.write_output_line("no observations");
    } else if !opts.nofreq && session.output_enabled() {
        // `quietly tabulate` is for `r()` and `matcell()`: the lines would take most of the time.
        let ds = session.dataset();
        let var = ds.variable(&axis.name).expect("resolved");
        let number = |x| frequency_text(x, 11, total);
        let mut lines = vec![
            String::new(),
            format!(
                "{:>11} |      Freq.     Percent        Cum.",
                truncate_chars(&axis.name, 11)
            ),
            "------------+-----------------------------------".to_string(),
        ];
        let mut cum = 0.0;
        for (c, &row) in axis.reps.iter().enumerate() {
            cum += freq[c];
            lines.push(format!(
                "{:>11} |{:>11} {:>11.2} {:>11.2}",
                truncate_chars(&tab_category_text(ds, var, row, opts.nolabel), 11),
                number(freq[c]),
                100.0 * freq[c] / total,
                100.0 * cum / total
            ));
        }
        lines.push("------------+-----------------------------------".to_string());
        lines.push(format!(
            "{:>11} |{:>11} {:>11.2}",
            "Total",
            number(total),
            100.0
        ));
        for l in lines {
            session.write_output_line(&l);
        }
    }
    if let Some(m) = opts.matcell.as_ref().filter(|_| k > 0) {
        session.set_matrix(m.clone(), column_vector('r', &freq));
    }
    if let Some(m) = opts.matrow.as_ref().filter(|_| k > 0) {
        let cells = category_values(session.dataset(), &axis)?;
        let mut mat = column_vector('r', &vec![0.0; k]);
        mat.values = cells;
        session.set_matrix(m.clone(), mat);
    }
    let rr = session.r_returns_mut();
    rr.clear();
    rr.set_scalar("N", StataScalar::from_f64(total));
    rr.set_scalar("r", StataScalar::from_f64(k as f64));
    Ok(())
}

/// Association statistics for an `r × c` table of counts. Gamma, tau-b and their standard errors are
/// missing unless one of them is asked for.
struct TwoWayStats {
    chi2: f64,
    p: f64,
    chi2_lr: f64,
    p_lr: f64,
    cramers_v: f64,
    gamma: f64,
    ase_gam: f64,
    taub: f64,
    ase_taub: f64,
}

fn chi2_tail(df: f64, x: f64) -> f64 {
    use statrs::distribution::{ChiSquared, ContinuousCDF};
    if df <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    ChiSquared::new(df).map_or(f64::NAN, |d| d.sf(x.max(0.0)))
}

/// For every cell of a table, in row order: the sum of the cells above and to the left or below and
/// to the right of it (concordant), and that of the cells in the other two corners (discordant).
pub(crate) fn concordance_sums(n: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let c = n.first().map_or(0, Vec::len);
    let mut sums = Vec::with_capacity(n.len() * c);
    // Whole counts below 2^53 in all add up without rounding in any order: running sums give every bit of
    // the sums below, in one pass.
    let whole = n.iter().flatten().all(|v| v.fract() == 0.0)
        && n.iter().flatten().map(|v| v.abs()).sum::<f64>() < 9_007_199_254_740_992.0;
    if whole {
        // Column sums of the rows above and of the rows below the present one.
        let mut above = vec![0.0; c];
        let mut below = vec![0.0; c];
        let add = |sums: &mut [f64], row: &[f64], sign: f64| {
            for (sum, v) in sums.iter_mut().zip(row) {
                *sum += sign * v;
            }
        };
        n.iter().for_each(|row| add(&mut below, row, 1.0));
        for row in n {
            add(&mut below, row, -1.0);
            let (mut above_left, mut below_left) = (0.0, 0.0);
            let mut above_right: f64 = above.iter().sum();
            let mut below_right: f64 = below.iter().sum();
            for (a, b) in above.iter().zip(&below) {
                above_right -= a;
                below_right -= b;
                sums.push((above_left + below_right, above_right + below_left));
                above_left += a;
                below_left += b;
            }
            add(&mut above, row, 1.0);
        }
        return sums;
    }
    for i in 0..n.len() {
        for j in 0..c {
            let (mut concordant, mut discordant) = (0.0, 0.0);
            for (k, row) in n.iter().enumerate().filter(|&(k, _)| k != i) {
                let (left, right) = (&row[..j], &row[j + 1..]);
                let (same, other) = if k < i { (left, right) } else { (right, left) };
                same.iter().for_each(|v| concordant += v);
                other.iter().for_each(|v| discordant += v);
            }
            sums.push((concordant, discordant));
        }
    }
    sums
}

fn two_way_stats(n: &[Vec<f64>], opts: &TabOpts) -> TwoWayStats {
    if !(opts.chi2 || opts.lrchi2 || opts.cramers_v || opts.gamma || opts.taub) {
        // Nobody asks for one of them.
        return TwoWayStats {
            chi2: f64::NAN,
            p: f64::NAN,
            chi2_lr: f64::NAN,
            p_lr: f64::NAN,
            cramers_v: f64::NAN,
            gamma: f64::NAN,
            ase_gam: f64::NAN,
            taub: f64::NAN,
            ase_taub: f64::NAN,
        };
    }
    let r = n.len();
    let c = n.first().map_or(0, Vec::len);
    let total: f64 = n.iter().flatten().sum();
    let rows: Vec<f64> = n.iter().map(|row| row.iter().sum()).collect();
    let cols: Vec<f64> = (0..c).map(|j| n.iter().map(|row| row[j]).sum()).collect();
    let mut chi2 = 0.0;
    let mut g2 = 0.0;
    for i in 0..r {
        for j in 0..c {
            let e = rows[i] * cols[j] / total;
            if e > 0.0 {
                chi2 += (n[i][j] - e).powi(2) / e;
            }
            if n[i][j] > 0.0 {
                g2 += 2.0 * n[i][j] * (n[i][j] / e).ln();
            }
        }
    }
    let df = ((r.max(1) - 1) * (c.max(1) - 1)) as f64;
    let cramers_v = if r == 2 && c == 2 {
        (n[0][0] * n[1][1] - n[0][1] * n[1][0]) / (rows[0] * rows[1] * cols[0] * cols[1]).sqrt()
    } else {
        (chi2 / total / ((r.min(c)).max(2) - 1) as f64).sqrt()
    };
    let mut stats = TwoWayStats {
        chi2,
        p: chi2_tail(df, chi2),
        chi2_lr: g2,
        p_lr: chi2_tail(df, g2),
        cramers_v,
        gamma: f64::NAN,
        ase_gam: f64::NAN,
        taub: f64::NAN,
        ase_taub: f64::NAN,
    };
    if !(opts.gamma || opts.taub) {
        return stats;
    }
    // (row, col, count, concordant sum, discordant sum) per cell.
    let cells: Vec<(usize, usize, f64, f64, f64)> = n
        .iter()
        .enumerate()
        .flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &v)| (i, j, v)))
        .zip(concordance_sums(n))
        .map(|((i, j, v), (ac, dc))| (i, j, v, ac, dc))
        .collect();
    let p_conc: f64 = cells.iter().map(|&(_, _, v, ac, _)| v * ac).sum();
    let q_disc: f64 = cells.iter().map(|&(_, _, v, _, dc)| v * dc).sum();
    stats.gamma = (p_conc - q_disc) / (p_conc + q_disc);
    let s_gam: f64 = cells
        .iter()
        .map(|&(_, _, v, ac, dc)| v * (q_disc * ac - p_conc * dc).powi(2))
        .sum();
    stats.ase_gam = 4.0 / (p_conc + q_disc).powi(2) * s_gam.sqrt();
    let wr = total * total - rows.iter().map(|x| x * x).sum::<f64>();
    let wc = total * total - cols.iter().map(|x| x * x).sum::<f64>();
    let w = (wr * wc).sqrt();
    let taub = (p_conc - q_disc) / w;
    let s_tau: f64 = cells
        .iter()
        .map(|&(i, j, v, ac, dc)| {
            let vij = rows[i] * wc + cols[j] * wr;
            v * (2.0 * w * (ac - dc) + taub * vij).powi(2)
        })
        .sum();
    stats.taub = taub;
    stats.ase_taub = (s_tau - total.powi(3) * taub * taub * (wr + wc).powi(2)).sqrt() / (w * w);
    stats
}

/// Different partial tables that `exact(1)` keeps, in some 300 MB. Stata gives up earlier.
const EXACT_TABLES: usize = 1 << 22;

/// The number of `exact(#)`: 1 without one, and 0 is no test. Black-box Stata 19.5: r(198) unless
/// it is an integer up to 1000.
fn exact_memory(arg: Option<&str>) -> Result<usize, SessionError> {
    let Some(arg) = arg else {
        return Ok(1);
    };
    let number = arg.trim().parse().ok().filter(|memory| *memory <= 1000);
    number.ok_or_else(|| SessionError::syntax(format!("option exact({arg}) invalid")))
}

/// Fisher's exact test of the table `n`: the p-value and, of a 2 x 2 table, the one-sided one.
/// `memory` is the number of `exact(#)`; r(910) if the table needs more, like in Stata.
fn fisher_exact(
    session: &StataSession,
    n: &[Vec<f64>],
    memory: usize,
) -> Result<(f64, Option<f64>), SessionError> {
    let counts = |row: &Vec<f64>| row.iter().map(|v| v.round() as u64).collect();
    let counts: Vec<Vec<u64>> = n.iter().map(counts).collect();
    let cancel = session.cancel_token();
    let limit = EXACT_TABLES * memory.min(16);
    match exact_p(&counts, limit, &|| cancel.is_cancelled()) {
        Ok(p) => Ok((p, one_sided_p(&counts))),
        Err(ExactError::TooLarge) => {
            let text = format!("exceeded memory limits using exact({memory}); try a larger #");
            Err(SessionError::runtime(910, text))
        }
        Err(ExactError::Interrupted) => Err(SessionError::interrupted()),
    }
}

/// One per-cell measure of a two-way table, in Stata's display (and key) order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TabMeasure {
    /// Raw cell count (omitted under `nofreq`).
    Frequency,
    /// `100 * count / row total` (`row`).
    Row,
    /// `100 * count / column total` (`column`).
    Column,
    /// `100 * count / grand total` (`cell`).
    Cell,
}

impl TabMeasure {
    /// Measures requested by `opts`, in display order.
    fn requested(opts: &TabOpts) -> Vec<Self> {
        [
            (!opts.nofreq, Self::Frequency),
            (opts.row, Self::Row),
            (opts.column, Self::Column),
            (opts.cell, Self::Cell),
        ]
        .into_iter()
        .filter_map(|(on, m)| on.then_some(m))
        .collect()
    }

    /// Name shown in the table's key.
    fn key_name(self) -> &'static str {
        match self {
            Self::Frequency => "frequency",
            Self::Row => "row percentage",
            Self::Column => "column percentage",
            Self::Cell => "cell percentage",
        }
    }

    /// Display text (10 columns wide) of `count` in a cell whose row total is `row_total`,
    /// column total is `col_total`, and table total is `total`.
    fn cell_text(self, count: f64, row_total: f64, col_total: f64, total: f64) -> String {
        let percent = |denominator: f64| {
            if denominator > 0.0 {
                format!("{:>10.2}", 100.0 * count / denominator)
            } else {
                format!("{:>10}", ".")
            }
        };
        match self {
            Self::Frequency => format!("{:>10}", frequency_text(count, 10, total)),
            Self::Row => percent(row_total),
            Self::Column => percent(col_total),
            Self::Cell => percent(total),
        }
    }
}

/// Lines of a two-way table for `measures` (Stata layout): a leading blank line, a key box when
/// more than one measure is shown, the column-variable title centered over the category
/// columns, then one line per measure for each row category and for the `Total` row. Each
/// category column is 10 wide plus a separator; rows are separated by rules when more than one
/// measure is shown.
fn render_twoway_table(
    row_name: &str,
    col_name: &str,
    row_labels: &[String],
    col_labels: &[String],
    n: &[Vec<f64>],
    measures: &[TabMeasure],
) -> Vec<String> {
    let mut lines = vec![String::new()];
    if measures.len() > 1 {
        let width = measures
            .iter()
            .map(|m| m.key_name().len())
            .max()
            .unwrap_or(0)
            + 2;
        lines.push(format!("+{}+", "-".repeat(width)));
        lines.push(format!("| {:<w$}|", "Key", w = width - 1));
        lines.push(format!("|{}|", "-".repeat(width)));
        for m in measures {
            let name = m.key_name();
            let left = (width - name.len()) / 2;
            let right = width - name.len() - left;
            lines.push(format!("|{}{name}{}|", " ".repeat(left), " ".repeat(right)));
        }
        lines.push(format!("+{}+", "-".repeat(width)));
        lines.push(String::new());
    }
    let row_totals: Vec<f64> = n.iter().map(|row| row.iter().sum()).collect();
    let col_totals: Vec<f64> = (0..col_labels.len())
        .map(|j| n.iter().map(|row| row[j]).sum())
        .collect();
    let total: f64 = row_totals.iter().sum();
    let area = 11 * col_labels.len();
    let title = truncate_chars(col_name, area);
    let indent = area.saturating_sub(title.chars().count()).div_ceil(2);
    lines.push(format!("{:10} |{}{title}", "", " ".repeat(indent)));
    let header: String = col_labels
        .iter()
        .map(|l| format!("{:>10} ", truncate_chars(l, 10)))
        .collect();
    lines.push(format!(
        "{:>10} |{header}|{:>10}",
        truncate_chars(row_name, 10),
        "Total"
    ));
    let rule = format!("{}+{}+{}", "-".repeat(11), "-".repeat(area), "-".repeat(10));
    lines.push(rule.clone());
    // Every cell's denominators: its row's total (the grand total for the `Total` row), its
    // column's total (the grand total for the `Total` column), and the grand total.
    let block = |lines: &mut Vec<String>, label: &str, counts: &[f64], row_total: f64| {
        for (k, m) in measures.iter().enumerate() {
            let stub = if k == 0 {
                truncate_chars(label, 10)
            } else {
                String::new()
            };
            let cells: String = counts
                .iter()
                .zip(&col_totals)
                .map(|(&count, &col_total)| {
                    format!("{} ", m.cell_text(count, row_total, col_total, total))
                })
                .collect();
            lines.push(format!(
                "{stub:>10} |{cells}|{} ",
                m.cell_text(row_total, row_total, total, total)
            ));
        }
    };
    for (i, label) in row_labels.iter().enumerate() {
        block(&mut lines, label, &n[i], row_totals[i]);
        // A rule closes every row block when several measures are shown, else only the last.
        if measures.len() > 1 || i + 1 == row_labels.len() {
            lines.push(rule.clone());
        }
    }
    block(&mut lines, "Total", &col_totals, total);
    lines
}

fn tabulate_twoway(
    session: &mut StataSession,
    opts: &TabOpts,
    axes: &[TabAxis],
    weights: Option<&[f64]>,
) -> Result<(), SessionError> {
    let (ra, ca) = (&axes[0], &axes[1]);
    let (r, c) = (ra.reps.len(), ca.reps.len());
    let mut n = vec![vec![0.0; c]; r];
    for (row, (&i, &j)) in ra.codes.iter().zip(&ca.codes).enumerate() {
        if i != ColumnLevels::NONE {
            n[i as usize][j as usize] += weights.map_or(1.0, |w| w[row]);
        }
    }
    let total: f64 = n.iter().flatten().sum();
    let measures = TabMeasure::requested(opts);
    if !measures.is_empty() && r > 0 && c > 0 && session.output_enabled() {
        let ds = session.dataset();
        let rv = ds.variable(&ra.name).expect("resolved");
        let cv = ds.variable(&ca.name).expect("resolved");
        let row_labels: Vec<String> = ra
            .reps
            .iter()
            .map(|&row| tab_category_text(ds, rv, row, opts.nolabel))
            .collect();
        let col_labels: Vec<String> = ca
            .reps
            .iter()
            .map(|&row| tab_category_text(ds, cv, row, opts.nolabel))
            .collect();
        let lines =
            render_twoway_table(&ra.name, &ca.name, &row_labels, &col_labels, &n, &measures);
        for l in lines {
            session.write_output_line(&l);
        }
    }
    let stats = (r > 0 && c > 0).then(|| two_way_stats(&n, opts));
    // Black-box Stata 19.5 shows and stores everything else before it stops with r(910).
    let (fisher, failed) = if opts.exact > 0 && r > 0 && c > 0 {
        match fisher_exact(session, &n, opts.exact) {
            Ok(p) => (Some(p), None),
            Err(error) if error.is_interrupted() => return Err(error),
            Err(error) => (None, Some(error)),
        }
    } else {
        (None, None)
    };
    if opts.any_statistic() && (stats.is_some() || fisher.is_some()) {
        // A blank line separates the statistics from the table.
        session.write_output_line("");
    }
    if let Some(s) = &stats {
        if opts.chi2 {
            session.write_output_line(&format!(
                "          Pearson chi2({}) = {:>8.4}   Pr = {:.3}",
                (r - 1) * (c - 1),
                s.chi2,
                s.p
            ));
        }
        if opts.lrchi2 {
            session.write_output_line(&format!(
                "likelihood-ratio chi2({}) = {:>8.4}   Pr = {:.3}",
                (r - 1) * (c - 1),
                s.chi2_lr,
                s.p_lr
            ));
        }
        if opts.cramers_v {
            session.write_output_line(&format!("               Cramér's V = {:>8.4}", s.cramers_v));
        }
        if opts.gamma {
            session.write_output_line(&format!(
                "                    gamma = {:>8.4}  ASE = {:.3}",
                s.gamma, s.ase_gam
            ));
        }
        if opts.taub {
            session.write_output_line(&format!(
                "          Kendall's tau-b = {:>8.4}  ASE = {:.3}",
                s.taub, s.ase_taub
            ));
        }
    }
    if let Some((p2, p1)) = fisher {
        session.write_output_line(&format!(
            "           Fisher's exact =                 {p2:.3}"
        ));
        if let Some(p1) = p1 {
            session.write_output_line(&format!(
                "   1-sided Fisher's exact =                 {p1:.3}"
            ));
        }
    }
    if let Some(m) = &opts.matcell {
        let mat = StataMatrix::new(
            r,
            c,
            (1..=r).map(|i| (String::new(), format!("r{i}"))).collect(),
            (1..=c).map(|j| (String::new(), format!("c{j}"))).collect(),
            n.iter().flatten().map(|v| MatrixCell::Finite(*v)).collect(),
        );
        session.set_matrix(m.clone(), mat);
    }
    if let Some(m) = &opts.matrow {
        let mut mat = column_vector('r', &vec![0.0; r]);
        mat.values = category_values(session.dataset(), ra)?;
        session.set_matrix(m.clone(), mat);
    }
    if let Some(m) = &opts.matcol {
        let mat = StataMatrix::new(
            1,
            c,
            vec![(String::new(), "r1".to_string())],
            (1..=c).map(|j| (String::new(), format!("c{j}"))).collect(),
            category_values(session.dataset(), ca)?,
        );
        session.set_matrix(m.clone(), mat);
    }
    let rr = session.r_returns_mut();
    rr.clear();
    rr.set_scalar("N", StataScalar::from_f64(total));
    rr.set_scalar("r", StataScalar::from_f64(r as f64));
    rr.set_scalar("c", StataScalar::from_f64(c as f64));
    if let Some(s) = &stats {
        if opts.chi2 {
            rr.set_scalar("chi2", StataScalar::from_f64(s.chi2));
            rr.set_scalar("p", StataScalar::from_f64(s.p));
        }
        if opts.lrchi2 {
            rr.set_scalar("chi2_lr", StataScalar::from_f64(s.chi2_lr));
            rr.set_scalar("p_lr", StataScalar::from_f64(s.p_lr));
        }
        if opts.cramers_v {
            rr.set_scalar("CramersV", StataScalar::from_f64(s.cramers_v));
        }
        if opts.gamma {
            rr.set_scalar("gamma", StataScalar::from_f64(s.gamma));
            rr.set_scalar("ase_gam", StataScalar::from_f64(s.ase_gam));
        }
        if opts.taub {
            rr.set_scalar("taub", StataScalar::from_f64(s.taub));
            rr.set_scalar("ase_taub", StataScalar::from_f64(s.ase_taub));
        }
    }
    if let Some((p2, p1)) = fisher {
        rr.set_scalar("p_exact", StataScalar::from_f64(p2));
        if let Some(p1) = p1 {
            rr.set_scalar("p1_exact", StataScalar::from_f64(p1));
        }
    }
    failed.map_or(Ok(()), Err)
}

// =============================================================================================
// Egen mode() / pc(), label save, insobs, ipolate, mkspline, numlabel, labelbook,
// uselabel
// =============================================================================================

fn egen_pc(session: &mut StataSession, call: &EgenCall) -> Result<(), SessionError> {
    let mut prop = false;
    for opt in &call.opts {
        let l = opt.name.to_ascii_lowercase();
        if opt_matches(&l, "prop", 4) && opt.arg.is_none() {
            prop = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let values = call.values(session)?;
    let (ids, n_groups) = group_index(session.dataset(), &call.by_vars, session.processors())?;
    let mut sums = vec![0.0f64; n_groups];
    for (row, &on) in call.mask.iter().enumerate() {
        if let (true, StataNum::Finite(x)) = (on, values[row]) {
            sums[ids[row]] += x;
        }
    }
    let scale = if prop { 1.0 } else { 100.0 };
    let out: Vec<StataNum> = (0..call.mask.len())
        .map(|r| {
            if !call.mask[r] {
                return MISSING;
            }
            match values[r] {
                StataNum::Finite(x) => {
                    let s = sums[ids[r]];
                    if s == 0.0 || !s.is_finite() {
                        MISSING
                    } else {
                        StataNum::from_f64(scale * x / s)
                    }
                }
                StataNum::Missing(_) => MISSING,
            }
        })
        .collect();
    let storage = call.storage.unwrap_or(session.default_numeric_type());
    add_numeric_var(session, &call.newvar, storage, &out, None)?;
    report_missing_generated(session, &out);
    Ok(())
}

/// `label save [lblnames] using filename [, replace]`.
fn label_save(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let mut replace = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "replace" && opt.arg.is_none() {
            replace = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    // Split `<lblnames> using <filename>`.
    let (names_raw, path_raw) =
        split_using_clause(main).ok_or_else(|| SessionError::runtime(100, "using required"))?;
    let path_str = crate::runtime::macros::unquote_stata_literal(path_raw.trim()).trim();
    if path_str.is_empty() {
        return Err(SessionError::syntax("filename required"));
    }
    let path_with_ext = if std::path::Path::new(path_str).extension().is_none() {
        format!("{path_str}.do")
    } else {
        path_str.to_string()
    };
    let names: Vec<String> = if names_raw.trim().is_empty() {
        session.dataset().value_labels().keys().cloned().collect()
    } else {
        names_raw.split_whitespace().map(str::to_string).collect()
    };
    for n in &names {
        if !session.dataset().value_labels().contains_key(n.as_str()) {
            return Err(SessionError::runtime(
                111,
                format!("value label {n} not found"),
            ));
        }
    }
    let mut lines = Vec::new();
    for n in &names {
        if let Some(map) = session.dataset().value_labels().get(n.as_str()) {
            for (&code, text) in map {
                let code_s = label_code_text(code);
                lines.push(format!("label define {n} {code_s} `\"{text}\"', modify"));
            }
        }
    }
    let mut content = lines.join("\n");
    if !content.is_empty() {
        content.push('\n');
    }
    let mode = if replace {
        crate::session::WriteMode::Truncate
    } else {
        crate::session::WriteMode::CreateNew
    };
    let saved = crate::commands::community_helpers::write_confined(
        session,
        &path_with_ext,
        content.as_bytes(),
        mode,
    )?;
    session.write_output_line(&format!("file {} saved", saved.display()));
    Ok(())
}

fn split_using_clause(input: &str) -> Option<(String, String)> {
    let bytes = input.as_bytes();
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes && i + 5 <= bytes.len() && bytes[i..i + 5].eq_ignore_ascii_case(b"using") {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            let next_ok = i + 5 == bytes.len() || bytes[i + 5].is_ascii_whitespace();
            if prev_ok && next_ok {
                return Some((
                    input[..i].trim().to_string(),
                    input[i + 5..].trim().to_string(),
                ));
            }
        }
        i += 1;
    }
    None
}

/// `insobs # [, before(#) after(#)]`: insert `#` missing observations at the end or before/after
/// a 1-based row index.
fn exec_insobs(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let count_str = main.trim();
    let count: usize = count_str.parse().ok().filter(|&n| n >= 1).ok_or_else(|| {
        SessionError::syntax(format!("insobs: invalid observation count `{count_str}`"))
    })?;
    let mut before: Option<usize> = None;
    let mut after: Option<usize> = None;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let parse_idx = |raw: Option<&str>, name: &str| -> Result<usize, SessionError> {
            raw.and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v >= 1)
                .ok_or_else(|| {
                    SessionError::syntax(format!("{name}() requires a positive integer"))
                })
        };
        if opt_matches(&l, "before", 3) {
            before = Some(parse_idx(opt.arg.as_deref(), "before")?);
        } else if opt_matches(&l, "after", 3) {
            after = Some(parse_idx(opt.arg.as_deref(), "after")?);
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    if before.is_some() && after.is_some() {
        return Err(SessionError::syntax(
            "options before() and after() may not be combined",
        ));
    }
    let old_n = session.dataset().n_obs();
    let insert_pos = match (before, after) {
        (Some(b), None) => {
            if b > old_n {
                return Err(SessionError::runtime(198, "obs out of range"));
            }
            b - 1
        }
        (None, Some(a)) => {
            if a > old_n {
                return Err(SessionError::runtime(198, "obs out of range"));
            }
            a
        }
        (None, None) => old_n,
        (Some(_), Some(_)) => unreachable!(),
    };
    let new_n = old_n
        .checked_add(count)
        .ok_or_else(|| SessionError::runtime(198, "insobs: observation count overflow"))?;
    session.dataset_mut().set_obs(new_n)?;
    if insert_pos < old_n {
        let mut perm = Vec::with_capacity(new_n);
        perm.extend(0..insert_pos);
        perm.extend(old_n..new_n);
        perm.extend(insert_pos..old_n);
        session.dataset_mut().permute_rows(&perm)?;
    }
    Ok(())
}

/// `ipolate yvar xvar [if] [in], generate(newvar) [epolate by(varlist)]` (byable). The new `double`
/// is labelled `Interpolation of <yvar> on <xvar>`.
fn exec_ipolate(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let (varlist_raw, if_expr, in_range) = extract_if_in(main)?;
    if varlist_raw.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    if varlist_raw.contains('[') {
        return Err(SessionError::runtime(101, "weights not allowed"));
    }
    let vars = resolve_varlist_repeats(session.dataset(), &varlist_raw)?;
    if vars.len() != 2 {
        return Err(SessionError::runtime(
            if vars.len() < 2 { 102 } else { 103 },
            "ipolate requires exactly two variables (yvar xvar)",
        ));
    }
    let mut gen_name: Option<String> = None;
    let mut by_option: Option<Vec<String>> = None;
    let mut epolate = None;
    for opt in parse_options(opts_raw)? {
        let name = opt.raw_name.as_str();
        let positive = name.strip_prefix("no").unwrap_or(name);
        match opt.arg.as_deref().map(str::trim) {
            Some(arg) if gen_name.is_none() && opt_matches(name, "generate", 1) => {
                if arg.contains(char::is_whitespace) {
                    return Err(SessionError::runtime(101, "generate() takes one name"));
                }
                gen_name = Some(arg.to_string());
            }
            Some(arg) if by_option.is_none() && name == "by" => {
                by_option = Some(if arg.is_empty() {
                    Vec::new()
                } else {
                    resolve_varlist(session.dataset(), arg, false)?
                });
            }
            None if epolate.is_none() && opt_matches(positive, "epolate", 1) => {
                epolate = Some(positive == name);
            }
            _ => return Err(SessionError::syntax(format!("option {name} not allowed"))),
        }
    }
    let epolate = epolate == Some(true);
    let newvar = gen_name
        .filter(|name| !name.is_empty())
        .ok_or_else(|| SessionError::syntax("option generate() required"))?;
    if !is_valid_stata_varname(&newvar) {
        return Err(SessionError::syntax(format!("{newvar} invalid name")));
    }
    ensure_new_var(session.dataset(), &newvar)?;
    let y_var = &vars[0];
    let x_var = &vars[1];
    if session
        .dataset()
        .variable(y_var)
        .unwrap()
        .storage_type()
        .is_string()
        || session
            .dataset()
            .variable(x_var)
            .unwrap()
            .storage_type()
            .is_string()
    {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let by_vars = match (session.by_group_context(), by_option) {
        (Some(_), Some(by)) if !by.is_empty() => {
            return Err(SessionError::runtime(
                190,
                "by() may not be combined with by:",
            ));
        }
        (Some(ctx), _) => ctx.by_vars().to_vec(),
        (None, by) => by.unwrap_or_default(),
    };
    sorts::count_ipolate_sorts(session, &mask, &by_vars, x_var, epolate);
    let (ids, n_groups) = group_index(session.dataset(), &by_vars, session.processors())?;
    let n_obs = session.dataset().n_obs();

    let y_col = session.dataset().variable(y_var).unwrap().data();
    let x_col = session.dataset().variable(x_var).unwrap().data();

    // Per group: average y at each unique finite x where y is finite.
    let mut group_pts: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_groups];
    for row in 0..n_obs {
        if !mask[row] {
            continue;
        }
        if let (Some(StataNum::Finite(xv)), Some(StataNum::Finite(yv))) =
            (x_col.get_num(row), y_col.get_num(row))
        {
            group_pts[ids[row]].push((xv, yv));
        }
    }
    let mut curves: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n_groups);
    for mut pts in group_pts {
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut uniq: Vec<(f64, f64)> = Vec::new();
        let mut i = 0;
        while i < pts.len() {
            let x0 = pts[i].0;
            let mut sum = pts[i].1;
            let mut cnt = 1usize;
            i += 1;
            while i < pts.len() && pts[i].0 == x0 {
                sum += pts[i].1;
                cnt += 1;
                i += 1;
            }
            uniq.push((x0, sum / cnt as f64));
        }
        curves.push(uniq);
    }

    let mut out = vec![MISSING; n_obs];
    for row in 0..n_obs {
        if !mask[row] {
            continue;
        }
        let Some(StataNum::Finite(xv)) = x_col.get_num(row) else {
            continue;
        };
        let curve = &curves[ids[row]];
        if curve.is_empty() {
            continue;
        }
        match curve.binary_search_by(|p| p.0.total_cmp(&xv)) {
            Ok(idx) => {
                out[row] = StataNum::from_f64(curve[idx].1);
            }
            Err(ins) => {
                if ins > 0 && ins < curve.len() {
                    let (x0, y0) = curve[ins - 1];
                    let (x1, y1) = curve[ins];
                    let val = y0 + (xv - x0) / (x1 - x0) * (y1 - y0);
                    out[row] = StataNum::from_f64(val);
                } else if epolate && curve.len() >= 2 {
                    let ((x0, y0), (x1, y1)) = if ins == 0 {
                        (curve[0], curve[1])
                    } else {
                        (curve[curve.len() - 2], curve[curve.len() - 1])
                    };
                    let val = y0 + (xv - x0) / (x1 - x0) * (y1 - y0);
                    out[row] = StataNum::from_f64(val);
                }
            }
        }
    }
    let label = truncate_chars(&format!("Interpolation of {y_var} on {x_var}"), 80);
    add_numeric_var(
        session,
        &newvar,
        StataStorageType::Double,
        &out,
        Some(label),
    )?;
    report_missing_generated(session, &out);
    Ok(())
}

/// `mkspline` — linear piecewise splines (explicit knots, equal-width, or `pctile`) and Harrell
/// restricted cubic splines (`cubic [nknots(#) knots(numlist)]`).
fn exec_mkspline(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut pctile = false;
    let mut marginal = false;
    let mut cubic = false;
    let mut nknots_opt: Option<usize> = None;
    let mut knots_opt: Option<Vec<f64>> = None;
    let mut displayknots = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_matches(&l, "pctile", 3) && opt.arg.is_none() {
            pctile = true;
        } else if opt_matches(&l, "marginal", 4) && opt.arg.is_none() {
            marginal = true;
        } else if opt_matches(&l, "cubic", 3) && opt.arg.is_none() {
            cubic = true;
        } else if opt_matches(&l, "displayknots", 4) && opt.arg.is_none() {
            displayknots = true;
        } else if opt_matches(&l, "nknots", 3) {
            let n = opt
                .arg
                .as_deref()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| (3..=7).contains(&n))
                .ok_or_else(|| SessionError::runtime(198, "nknots() must be between 3 and 7"))?;
            nknots_opt = Some(n);
        } else if opt_matches(&l, "knots", 2) {
            let raw = opt
                .arg
                .as_deref()
                .ok_or_else(|| SessionError::syntax("knots() requires a numlist"))?;
            let ks = crate::runtime::ado_loader::expand_numlist(raw)?;
            if ks.len() < 3 {
                return Err(SessionError::runtime(
                    198,
                    "knots() requires at least 3 knots",
                ));
            }
            knots_opt = Some(ks);
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    let Some((lhs_raw, rhs_raw)) = main.split_once('=') else {
        return Err(SessionError::runtime(100, "= oldvar required"));
    };
    let (oldvar_raw, if_expr, in_range) = extract_if_in(rhs_raw)?;
    let oldvars = resolve_varlist(session.dataset(), &oldvar_raw, false)?;
    if oldvars.len() != 1 {
        return Err(SessionError::runtime(103, "too many variables specified"));
    }
    let oldvar = &oldvars[0];
    if session
        .dataset()
        .variable(oldvar)
        .unwrap()
        .storage_type()
        .is_string()
    {
        return Err(SessionError::runtime(109, "type mismatch"));
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let column = session.dataset().variable(oldvar).unwrap().data();
    // NaN stands for a missing value and for a row that is not chosen.
    let x_vals = column.values_or_nan(&mask);
    let numbers = || x_vals.iter().copied().filter(|x| !x.is_nan());
    if numbers().next().is_none() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let ranked = || {
        let mut sorted: Vec<f64> = numbers().collect();
        sort_numbers(&mut sorted);
        sorted
    };
    let storage = session.default_numeric_type();
    let lhs_toks: Vec<&str> = lhs_raw.split_whitespace().collect();

    if cubic {
        if lhs_toks.len() != 1 {
            return Err(SessionError::syntax(
                "cubic mkspline requires a single stub name",
            ));
        }
        let stub = lhs_toks[0];
        let knots: Vec<f64> = if let Some(mut ks) = knots_opt {
            ks.sort_by(f64::total_cmp);
            ks
        } else {
            let nk = nknots_opt.unwrap_or(5);
            let pcts: &[f64] = match nk {
                3 => &[10.0, 50.0, 90.0],
                4 => &[5.0, 35.0, 65.0, 95.0],
                5 => &[5.0, 27.5, 50.0, 72.5, 95.0],
                6 => &[5.0, 23.0, 41.0, 59.0, 77.0, 95.0],
                7 => &[2.5, 18.33, 34.17, 50.0, 65.83, 81.67, 97.5],
                _ => unreachable!(),
            };
            let sorted = ranked();
            let mut ks: Vec<f64> = pcts
                .iter()
                .map(|&p| interpolated_centile(&sorted, p))
                .collect();
            // Black-box Stata 19.5 (Harrell 2001): clamp outer default knots to the 5th smallest
            // and 5th largest observations whenever the quantile falls beyond them.
            if sorted.len() >= 10 {
                let lo_clamp = sorted[4];
                let hi_clamp = sorted[sorted.len() - 5];
                if let Some(first) = ks.first_mut() {
                    *first = first.max(lo_clamp);
                }
                if let Some(last) = ks.last_mut() {
                    *last = last.min(hi_clamp);
                }
            }
            ks
        };
        let k = knots.len();
        let mut new_names: Vec<String> = (1..k).map(|j| format!("{stub}{j}")).collect();
        for nm in &new_names {
            ensure_new_var(session.dataset(), nm)?;
        }
        let t_first = knots[0];
        let t_last = knots[k - 1];
        let t_prev = knots[k - 2];
        let denom = (t_last - t_first).powi(2);
        let span_last = t_last - t_prev;
        if denom <= 0.0 || span_last <= 0.0 {
            return Err(SessionError::runtime(
                198,
                "knots must be strictly increasing",
            ));
        }
        for (j, nm) in new_names.drain(..).enumerate() {
            let col_vals: Vec<StataNum> = x_vals
                .iter()
                .map(|&x| {
                    if x.is_nan() {
                        return MISSING;
                    }
                    if j == 0 {
                        StataNum::from_f64(x)
                    } else {
                        let tj = knots[j - 1];
                        let p1 = (x - tj).max(0.0).powi(3);
                        let p2 = (x - t_prev).max(0.0).powi(3);
                        let p3 = (x - t_last).max(0.0).powi(3);
                        let w2 = (t_last - tj) / span_last;
                        let w3 = (t_prev - tj) / span_last;
                        StataNum::from_f64((p1 - w2 * p2 + w3 * p3) / denom)
                    }
                })
                .collect();
            add_numeric_var(session, &nm, storage, &col_vals, None)?;
        }
        let knot_cols: Vec<(String, String)> = (1..=k)
            .map(|j| (String::new(), format!("knot{j}")))
            .collect();
        let knot_cells: Vec<MatrixCell> = knots.iter().map(|&v| MatrixCell::Finite(v)).collect();
        let knot_mat = StataMatrix::new(
            1,
            k,
            vec![(String::new(), "r1".to_string())],
            knot_cols,
            knot_cells,
        );
        if displayknots {
            session.write_output_line(&format!(
                "knots: {}",
                knots
                    .iter()
                    .map(|v| format!("{v:.4}"))
                    .collect::<Vec<_>>()
                    .join("  ")
            ));
        }
        let r = session.r_returns_mut();
        r.clear();
        r.set_scalar("N_knots", StataScalar::from_f64(k as f64));
        r.set_matrix("knots", knot_mat);
        return Ok(());
    }

    // Linear piecewise spline: either `stub #` or `v1 k1 v2 k2 ... vk`.
    let (var_names, knots): (Vec<String>, Vec<f64>) = if lhs_toks.len() == 2
        && let Ok(n_bins) = lhs_toks[1].parse::<usize>()
    {
        if n_bins < 2 {
            return Err(SessionError::runtime(198, "number of bins must be >= 2"));
        }
        let stub = lhs_toks[0];
        let names = (1..=n_bins).map(|j| format!("{stub}{j}")).collect();
        let ks: Vec<f64> = if pctile {
            let sorted = ranked();
            (1..n_bins)
                .map(|j| interpolated_centile(&sorted, 100.0 * j as f64 / n_bins as f64))
                .collect()
        } else {
            let lo = numbers().fold(f64::INFINITY, f64::min);
            let hi = numbers().fold(f64::NEG_INFINITY, f64::max);
            (1..n_bins)
                .map(|j| lo + (hi - lo) * (j as f64 / n_bins as f64))
                .collect()
        };
        (names, ks)
    } else {
        if lhs_toks.len() < 3 || lhs_toks.len().is_multiple_of(2) {
            return Err(SessionError::syntax(
                "mkspline expects `newvar1 #1 newvar2 [#2 newvar3 ...] = oldvar`",
            ));
        }
        let mut names = Vec::new();
        let mut ks = Vec::new();
        for (idx, tok) in lhs_toks.iter().enumerate() {
            if idx % 2 == 0 {
                names.push((*tok).to_string());
            } else {
                let k: f64 = tok
                    .parse()
                    .map_err(|_| SessionError::syntax(format!("mkspline: invalid knot `{tok}`")))?;
                if ks.last().is_some_and(|&prev| k < prev) {
                    return Err(SessionError::runtime(198, "knots must be nondecreasing"));
                }
                ks.push(k);
            }
        }
        (names, ks)
    };
    for nm in &var_names {
        ensure_new_var(session.dataset(), nm)?;
    }
    let m = var_names.len();
    for (j, nm) in var_names.iter().enumerate() {
        let col_vals: Vec<StataNum> = x_vals
            .iter()
            .map(|&x| {
                if x.is_nan() {
                    return MISSING;
                }
                let val = if marginal {
                    if j == 0 {
                        x
                    } else {
                        (x - knots[j - 1]).max(0.0)
                    }
                } else if j == 0 {
                    x.min(knots[0])
                } else if j + 1 < m {
                    (x.min(knots[j]) - knots[j - 1]).max(0.0)
                } else {
                    (x - knots[j - 1]).max(0.0)
                };
                StataNum::from_f64(val)
            })
            .collect();
        add_numeric_var(session, nm, storage, &col_vals, None)?;
    }
    if displayknots {
        session.write_output_line(&format!(
            "knots: {}",
            knots
                .iter()
                .map(|v| format!("{v:.4}"))
                .collect::<Vec<_>>()
                .join("  ")
        ));
    }
    let k_lin = knots.len();
    let knot_cols: Vec<(String, String)> = (1..=k_lin)
        .map(|j| (String::new(), format!("knot{j}")))
        .collect();
    let knot_cells: Vec<MatrixCell> = knots.iter().map(|&v| MatrixCell::Finite(v)).collect();
    let knot_mat = StataMatrix::new(
        1,
        k_lin,
        vec![(String::new(), "r1".to_string())],
        knot_cols,
        knot_cells,
    );
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N_knots", StataScalar::from_f64(k_lin as f64));
    r.set_matrix("knots", knot_mat);
    Ok(())
}

/// `tabi r1c1 r1c2 ... \ r2c1 r2c2 ... [, chi2 exact lrchi2 V gamma taub all expected row col cell nofreq nokey replace]`.
///
/// Shares the exact two-way contingency table statistics (`two_way_stats`), general r×c
/// Fisher-Freeman-Halton exact test (`fisher_exact`), and Stata layout formatter
/// (`render_twoway_table`) with `tabulate`.
fn exec_tabi(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut t = TabOpts::default();
    let mut replace = false;
    let mut explicit_test = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if opt_matches(&l, "chi2", 2) {
            t.chi2 = true;
            explicit_test = true;
        } else if opt_matches(&l, "lrchi2", 2) {
            t.lrchi2 = true;
            explicit_test = true;
        } else if opt_matches(&l, "exact", 1) {
            t.exact = exact_memory(opt.arg.as_deref())?;
            explicit_test = true;
        } else if l == "v" {
            t.cramers_v = true;
            explicit_test = true;
        } else if opt_matches(&l, "gamma", 2) {
            t.gamma = true;
            explicit_test = true;
        } else if opt_matches(&l, "taub", 2) {
            t.taub = true;
            explicit_test = true;
        } else if l == "all" {
            t.chi2 = true;
            t.lrchi2 = true;
            t.cramers_v = true;
            t.gamma = true;
            t.taub = true;
            explicit_test = true;
        } else if l == "replace" {
            replace = true;
        } else if opt_matches(&l, "row", 1) {
            t.row = true;
        } else if opt_matches(&l, "column", 2) {
            t.column = true;
        } else if l == "cell" {
            t.cell = true;
        } else if opt_matches(&l, "nofreq", 3) {
            t.nofreq = true;
        } else if opt_matches(&l, "expected", 3)
            || opt_matches(&l, "cchi2", 3)
            || l == "nokey"
            || l == "wrap"
        {
            // Display options accepted.
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }

    let mut rows: Vec<Vec<f64>> = Vec::new();
    for seg in main.split('\\') {
        let vals: Vec<f64> = seg
            .split_whitespace()
            .map(|tok| {
                tok.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0 && (*v - v.round()).abs() < 1e-12)
                    .ok_or_else(|| SessionError::syntax(format!("tabi: invalid count `{tok}`")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !vals.is_empty() {
            rows.push(vals);
        }
    }
    if rows.is_empty() || rows[0].is_empty() {
        return Err(SessionError::syntax("tabi: cell counts required"));
    }
    let n_rows = rows.len();
    let n_cols = rows[0].len();
    if n_rows < 2 || n_cols < 2 || rows.iter().any(|r| r.len() != n_cols) {
        return Err(SessionError::runtime(
            198,
            "tabi: requires at least a 2x2 rectangular table",
        ));
    }
    let total: f64 = rows.iter().flat_map(|r| r.iter()).sum();

    // Black-box Stata 19.5: with no explicit test option, 2x2 runs Fisher's exact test and
    // larger rxc tables run Pearson's chi2.
    if !explicit_test {
        if n_rows == 2 && n_cols == 2 {
            t.exact = 1;
        } else {
            t.chi2 = true;
        }
    }

    if replace {
        let mut r_col = Vec::new();
        let mut c_col = Vec::new();
        let mut p_col = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            for (j, &cnt) in row.iter().enumerate() {
                r_col.push((i + 1) as f64);
                c_col.push((j + 1) as f64);
                p_col.push(cnt);
            }
        }
        let mut ds = StataDataset::with_obs(r_col.len());
        ds.add_variable(StataVariable::new(
            "row",
            ColumnData::from_finite_doubles(r_col),
        ))?;
        ds.add_variable(StataVariable::new(
            "col",
            ColumnData::from_finite_doubles(c_col),
        ))?;
        ds.add_variable(StataVariable::new(
            "pop",
            ColumnData::from_finite_doubles(p_col),
        ))?;
        session.exchange_dataset(ds);
    }

    let row_labels: Vec<String> = (1..=n_rows).map(|i| i.to_string()).collect();
    let col_labels: Vec<String> = (1..=n_cols).map(|j| j.to_string()).collect();
    let measures = TabMeasure::requested(&t);
    for line in render_twoway_table("row", "col", &row_labels, &col_labels, &rows, &measures) {
        session.write_output_line(&line);
    }

    let stats = two_way_stats(&rows, &t);
    session.r_returns_mut().clear();
    let fisher = if t.exact > 0 && total > 0.0 && total <= 1e7 {
        Some(fisher_exact(session, &rows, t.exact)?)
    } else {
        None
    };
    let r_ret = session.r_returns_mut();
    r_ret.set_scalar("N", StataScalar::from_f64(total));
    r_ret.set_scalar("r", StataScalar::from_f64(n_rows as f64));
    r_ret.set_scalar("c", StataScalar::from_f64(n_cols as f64));
    if t.chi2 && total > 0.0 {
        r_ret.set_scalar("chi2", StataScalar::from_f64(stats.chi2));
        r_ret.set_scalar("p", StataScalar::from_f64(stats.p));
    }
    if t.lrchi2 && total > 0.0 {
        r_ret.set_scalar("chi2_lr", StataScalar::from_f64(stats.chi2_lr));
        r_ret.set_scalar("p_lr", StataScalar::from_f64(stats.p_lr));
    }
    if t.cramers_v && total > 0.0 {
        r_ret.set_scalar("CramersV", StataScalar::from_f64(stats.cramers_v));
    }
    if t.gamma && total > 0.0 {
        r_ret.set_scalar("gamma", StataScalar::from_f64(stats.gamma));
        r_ret.set_scalar("ase_gam", StataScalar::from_f64(stats.ase_gam));
    }
    if t.taub && total > 0.0 {
        r_ret.set_scalar("taub", StataScalar::from_f64(stats.taub));
        r_ret.set_scalar("ase_taub", StataScalar::from_f64(stats.ase_taub));
    }
    if let Some((p_two, p_one)) = fisher {
        r_ret.set_scalar("p_exact", StataScalar::from_f64(p_two));
        if let Some(p1) = p_one {
            r_ret.set_scalar("p1_exact", StataScalar::from_f64(p1));
        }
    }
    Ok(())
}

/// `numlabel [lblnames], add|remove [mask("str") force]`.
fn exec_numlabel(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut add = false;
    let mut remove = false;
    let mut mask = "#. ".to_string();
    let mut force = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "add" && opt.arg.is_none() {
            add = true;
        } else if opt_matches(&l, "remove", 3) && opt.arg.is_none() {
            remove = true;
        } else if l == "mask" {
            let m = opt
                .arg
                .as_deref()
                .map(|s| s.trim().trim_matches('"').to_string())
                .unwrap_or_default();
            if !m.contains('#') {
                return Err(SessionError::syntax("mask() must contain #"));
            }
            mask = m;
        } else if l == "force" && opt.arg.is_none() {
            force = true;
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    if add == remove {
        return Err(SessionError::syntax(
            "must specify exactly one of add or remove",
        ));
    }
    let names: Vec<String> = if main.trim().is_empty() {
        session.dataset().value_labels().keys().cloned().collect()
    } else {
        main.split_whitespace().map(str::to_string).collect()
    };
    for n in &names {
        if !session.dataset().value_labels().contains_key(n.as_str()) {
            return Err(SessionError::runtime(
                111,
                format!("value label {n} not found"),
            ));
        }
    }
    for n in names {
        let old_map = session.dataset().value_labels()[n.as_str()].clone();
        let mut new_map = BTreeMap::new();
        for (code, text) in old_map {
            let code_s = label_code_text(code);
            let prefix = mask.replace('#', &code_s);
            let updated = if add {
                if !force && text.starts_with(&prefix) {
                    text
                } else {
                    format!("{prefix}{text}")
                }
            } else {
                text.strip_prefix(&prefix).unwrap_or(&text).to_string()
            };
            new_map.insert(code, updated);
        }
        session.dataset_mut().define_value_label(n, new_map);
    }
    Ok(())
}

/// `labelbook [lblnames] [, ...]`: report value labels and return `r(names)`.
fn exec_labelbook(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        let ok = [
            ("alpha", 1),
            ("length", 3),
            ("list", 2),
            ("problems", 1),
            ("detail", 1),
            ("noheader", 3),
            ("trim", 2),
        ]
        .iter()
        .any(|(full, min)| opt_matches(&l, full, *min));
        if !ok {
            return Err(SessionError::runtime(
                198,
                format!("option {} not allowed", opt.name),
            ));
        }
    }
    let names: Vec<String> = if main.trim().is_empty() {
        session.dataset().value_labels().keys().cloned().collect()
    } else {
        main.split_whitespace().map(str::to_string).collect()
    };
    for n in &names {
        if !session.dataset().value_labels().contains_key(n.as_str()) {
            return Err(SessionError::runtime(
                111,
                format!("value label {n} not found"),
            ));
        }
    }
    for n in &names {
        session.write_output_line(&format!("value label {n}"));
        if let Some(map) = session.dataset().value_labels().get(n.as_str()).cloned() {
            for (code, text) in map {
                session.write_output_line(&format!("  {:>10}  {text}", label_code_text(code)));
            }
        }
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_macro("names", names.join(" "));
    Ok(())
}

/// `uselabel [lblnames] [, clear var]`: replace dataset with a table of value label definitions
/// (`lname`, `value`, `label`, `trunc`).
fn exec_uselabel(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut clear = false;
    for opt in parse_options(opts_raw)? {
        let l = opt.name.to_ascii_lowercase();
        if l == "clear" && opt.arg.is_none() {
            clear = true;
        } else if l == "var" && opt.arg.is_none() {
            // Accepted modifier.
        } else {
            return Err(SessionError::syntax(format!(
                "option {} not allowed",
                opt.name
            )));
        }
    }
    if !clear && session.dataset().is_dirty() && session.dataset().n_vars() > 0 {
        return Err(SessionError::runtime(
            4,
            "no; dataset in memory has changed since last saved",
        ));
    }
    let names: Vec<String> = if main.trim().is_empty() {
        session.dataset().value_labels().keys().cloned().collect()
    } else {
        main.split_whitespace().map(str::to_string).collect()
    };
    for n in &names {
        if !session.dataset().value_labels().contains_key(n.as_str()) {
            return Err(SessionError::runtime(
                111,
                format!("value label {n} not found"),
            ));
        }
    }
    let mut lnames: Vec<String> = Vec::new();
    let mut vals: Vec<StataNum> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    let mut truncs: Vec<StataNum> = Vec::new();
    for n in &names {
        if let Some(map) = session.dataset().value_labels().get(n.as_str()) {
            for (&code, text) in map {
                lnames.push(n.clone());
                if code >= FIRST_MISSING_CODE {
                    let tag = (code - FIRST_MISSING_CODE) as usize;
                    vals.push(StataNum::Missing(
                        StataMissing::ALL
                            .get(tag)
                            .copied()
                            .unwrap_or(StataMissing::Dot),
                    ));
                } else {
                    vals.push(StataNum::from_f64(f64::from(code)));
                }
                let is_trunc = text.len() > 244;
                labels.push(text.chars().take(244).collect());
                truncs.push(StataNum::from_f64(if is_trunc { 1.0 } else { 0.0 }));
            }
        }
    }
    let n_rows = lnames.len();
    let mut ds = StataDataset::with_obs(n_rows);
    let lname_w = lnames
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(1)
        .clamp(1, 32) as u16;
    let label_w = labels
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(1)
        .clamp(1, 244) as u16;
    ds.add_variable(StataVariable::new(
        "lname",
        ColumnData::fixed_strings(lname_w, lnames),
    ))?;
    let val_col = numeric_column(StataStorageType::Long, &vals)?;
    ds.add_variable(StataVariable::new("value", val_col))?;
    ds.add_variable(StataVariable::new(
        "label",
        ColumnData::fixed_strings(label_w, labels),
    ))?;
    let trunc_col = numeric_column(StataStorageType::Byte, &truncs)?;
    ds.add_variable(StataVariable::new("trunc", trunc_col))?;
    session.exchange_dataset(ds);
    Ok(())
}

#[cfg(test)]
mod tabulate_tests {
    use super::*;

    /// Every bit of the sums over all other cells in row order: whole counts, also negative ones and
    /// above 2^53, fractional ones, and rows or columns of zeros.
    #[test]
    fn concordance_sums_equal_the_sums_over_all_cells() {
        let mut state = 7u64;
        let mut draw = |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % below
        };
        for case in 0..300 {
            let (r, c) = (1 + draw(9) as usize, 1 + draw(9) as usize);
            let (zero_row, zero_col) = (draw(12) as usize, draw(12) as usize);
            let mut cell = |i: usize, j: usize| match (case % 6, draw(40)) {
                _ if i == zero_row || j == zero_col => 0.0,
                (_, 0..10) => 0.0,
                (_, 10) => -0.0,
                (0 | 1, x) => x as f64,
                (2, x) => x as f64 - 20.0,
                (3, x) => x as f64 * 1e14,
                (4, x) => x as f64 / 7.0,
                (_, x) => x as f64 * 1e15 + 1.0,
            };
            let n: Vec<Vec<f64>> = (0..r)
                .map(|i| (0..c).map(|j| cell(i, j)).collect())
                .collect();
            let mut expected = Vec::new();
            for i in 0..r {
                for j in 0..c {
                    let (mut concordant, mut discordant) = (0.0, 0.0);
                    for (k, row) in n.iter().enumerate() {
                        for (l, v) in row.iter().enumerate() {
                            if (k > i && l > j) || (k < i && l < j) {
                                concordant += v;
                            }
                            if (k > i && l < j) || (k < i && l > j) {
                                discordant += v;
                            }
                        }
                    }
                    expected.push((concordant.to_bits(), discordant.to_bits()));
                }
            }
            let bits = |(a, d): (f64, f64)| (a.to_bits(), d.to_bits());
            let found: Vec<_> = concordance_sums(&n).into_iter().map(bits).collect();
            assert_eq!(found, expected, "case {case}: {n:?}");
        }
    }

    /// Asymmetric 2x3 table: row totals 3 and 8, column totals 4, 3, 4, grand total 11.
    fn asymmetric() -> (Vec<String>, Vec<String>, Vec<Vec<f64>>) {
        (
            vec!["1".to_string(), "2".to_string()],
            vec!["1".to_string(), "2".to_string(), "3".to_string()],
            vec![vec![1.0, 2.0, 0.0], vec![3.0, 1.0, 4.0]],
        )
    }

    fn render(measures: &[TabMeasure]) -> Vec<String> {
        let (rows, cols, n) = asymmetric();
        render_twoway_table("a", "b", &rows, &cols, &n, measures)
    }

    fn opts(nofreq: bool, row: bool, column: bool, cell: bool) -> TabOpts {
        TabOpts {
            nofreq,
            row,
            column,
            cell,
            ..TabOpts::default()
        }
    }

    #[test]
    fn requested_measures_follow_stata_order() {
        use TabMeasure::{Cell, Column, Frequency, Row};
        assert_eq!(
            TabMeasure::requested(&opts(false, false, false, false)),
            [Frequency]
        );
        assert_eq!(
            TabMeasure::requested(&opts(true, true, false, false)),
            [Row]
        );
        assert_eq!(
            TabMeasure::requested(&opts(false, true, true, true)),
            [Frequency, Row, Column, Cell]
        );
        assert!(TabMeasure::requested(&opts(true, false, false, false)).is_empty());
    }

    #[test]
    fn nofreq_row_shows_only_row_percentages() {
        let lines = render(&[TabMeasure::Row]);
        assert_eq!(
            lines,
            [
                "",
                "           |                b",
                "         a |         1          2          3 |     Total",
                "-----------+---------------------------------+----------",
                "         1 |     33.33      66.67       0.00 |    100.00 ",
                "         2 |     37.50      12.50      50.00 |    100.00 ",
                "-----------+---------------------------------+----------",
                "     Total |     36.36      27.27      36.36 |    100.00 ",
            ]
        );
    }

    #[test]
    fn each_measure_uses_its_own_denominator() {
        let lines = render(&[
            TabMeasure::Frequency,
            TabMeasure::Row,
            TabMeasure::Column,
            TabMeasure::Cell,
        ]);
        let expected = [
            "",
            "+-------------------+",
            "| Key               |",
            "|-------------------|",
            "|     frequency     |",
            "|  row percentage   |",
            "| column percentage |",
            "|  cell percentage  |",
            "+-------------------+",
            "",
            "           |                b",
            "         a |         1          2          3 |     Total",
            "-----------+---------------------------------+----------",
            "         1 |         1          2          0 |         3 ",
            "           |     33.33      66.67       0.00 |    100.00 ",
            "           |     25.00      66.67       0.00 |     27.27 ",
            "           |      9.09      18.18       0.00 |     27.27 ",
            "-----------+---------------------------------+----------",
            "         2 |         3          1          4 |         8 ",
            "           |     37.50      12.50      50.00 |    100.00 ",
            "           |     75.00      33.33     100.00 |     72.73 ",
            "           |     27.27       9.09      36.36 |     72.73 ",
            "-----------+---------------------------------+----------",
            "     Total |         4          3          4 |        11 ",
            "           |     36.36      27.27      36.36 |    100.00 ",
            "           |    100.00     100.00     100.00 |    100.00 ",
            "           |     36.36      27.27      36.36 |    100.00 ",
        ];
        assert_eq!(lines, expected);
    }

    #[test]
    fn column_and_cell_without_frequencies() {
        let lines = render(&[TabMeasure::Column, TabMeasure::Cell]);
        assert_eq!(lines[1], "+-------------------+");
        assert_eq!(lines[4], "| column percentage |");
        assert_eq!(lines[5], "|  cell percentage  |");
        assert_eq!(
            lines[11..].to_vec(),
            [
                "         1 |     25.00      66.67       0.00 |     27.27 ",
                "           |      9.09      18.18       0.00 |     27.27 ",
                "-----------+---------------------------------+----------",
                "         2 |     75.00      33.33     100.00 |     72.73 ",
                "           |     27.27       9.09      36.36 |     72.73 ",
                "-----------+---------------------------------+----------",
                "     Total |    100.00     100.00     100.00 |    100.00 ",
                "           |     36.36      27.27      36.36 |    100.00 ",
            ]
        );
    }

    #[test]
    fn frequencies_use_thousands_separators() {
        for (count, text) in [
            (11.0, "11"),
            (1_000.0, "1,000"),
            (1_234_567.0, "1,234,567"),
            (2.5, "2.5"),
            (1.999_999_999_999_999_6, "2"),
            (38.349_999_904_632_57, "38.3499999"),
            (1_234.567_890_1, "1,234.568"),
        ] {
            assert_eq!(frequency_text(count, 10, 1e7), text);
        }
        assert_eq!(frequency_text(1_000.0, 10, 1e8), "1000");
        assert_eq!(frequency_text(80_000_000.5, 10, 9e7), "80,000,001");
        assert_eq!(frequency_text(1_000.0, 11, 1e8), "1,000");
        assert_eq!(frequency_text(1_234.567_890_1, 11, 1e8), "1,234.56789");
        assert_eq!(frequency_text(1_234.567_891_2, 11, 1e8), "1,234.5679");
    }
}

#[cfg(test)]
mod recast_tests {
    use super::{narrower_integer_type, numeric_column, smallest_integer_type, storage_bytes};
    use crate::dataset::{StataNum, StataStorageType, StataValue};
    use crate::session::{StataMissing, StataSession};

    fn ty(session: &StataSession, name: &str) -> StataStorageType {
        session
            .dataset()
            .variable(name)
            .expect("variable")
            .storage_type()
    }

    fn num(session: &StataSession, name: &str, row: usize) -> StataNum {
        let var = session.dataset().variable(name).expect("variable");
        var.data().get_num(row).expect("numeric row")
    }

    fn bytes(session: &StataSession, name: &str, row: usize) -> Vec<u8> {
        let var = session.dataset().variable(name).expect("variable");
        match var.data().get(row).expect("row") {
            StataValue::Str(s) => s.into_bytes(),
            StataValue::StrBytes(b) => b,
            StataValue::StrL(v) => v.as_bytes().to_vec(),
            StataValue::Numeric(_) => panic!("{name} is numeric"),
        }
    }

    fn rc(session: &mut StataSession, line: &str) -> i32 {
        session.eval(line).map_or_else(|e| e.rc(), |_| 0)
    }

    /// `compress` finds the type that looking at every value gives.
    #[test]
    fn the_narrower_type_holds_every_value() {
        use StataStorageType::{Byte, Double, Float, Int, Long};
        let edges = [
            100.0,
            101.0,
            -127.0,
            -128.0,
            32_740.0,
            32_741.0,
            -32_767.0,
            -32_768.0,
            2_147_483_620.0,
            2_147_483_621.0,
            2_147_483_648.0,
            -2_147_483_647.0,
            -2_147_483_648.0,
            0.5,
            -0.0,
            1e-300,
            1e10,
            1e300,
            -1e300,
            16_777_217.0,
        ];
        for storage in [Byte, Int, Long, Float, Double] {
            for n in [0, 1, 1_023, 1_024, 1_025, 3_000] {
                for (case, &edge) in edges.iter().enumerate() {
                    for others in [
                        StataNum::Finite(3.0),
                        StataNum::Missing(StataMissing::ALL[case]),
                    ] {
                        let mut values = vec![others; n];
                        if let Some(value) = values.get_mut(case * 997 % n.max(1)) {
                            *value = StataNum::Finite(edge);
                        }
                        let col = numeric_column(storage, &values).unwrap();
                        let stored: Vec<StataNum> =
                            (0..n).map(|row| col.get_num(row).unwrap()).collect();
                        let expected = smallest_integer_type(&stored)
                            .filter(|&ty| storage_bytes(ty) < storage_bytes(storage));
                        let found = narrower_integer_type(&col);
                        assert_eq!(found, expected, "{edge} in {n} cells of {storage:?}");
                    }
                }
            }
        }
    }

    /// Black-box Stata 19: narrowing that would change values is skipped (`_rc = 0`) unless
    /// `force`, which truncates toward zero and overflows to `.`; extended missing survives.
    #[test]
    fn numeric_narrowing_needs_force_and_truncates_toward_zero() {
        let mut s = StataSession::new(".");
        s.run_script(
            "set obs 3\ngen double x = -1.7 in 1\nreplace x = 1.7 in 2\nreplace x = -2.2 in 3\n\
             gen double big = 200 * _n\ngen double ok = 100 in 1\nreplace ok = -127 in 2\n\
             replace ok = .a in 3\ngen double f = 0.1\n",
        )
        .unwrap();
        let rev = s.structural_revision();
        assert_eq!(rc(&mut s, "recast long x"), 0);
        assert_eq!(ty(&s, "x"), StataStorageType::Double);
        assert_eq!(
            s.structural_revision(),
            rev,
            "a skipped recast changes nothing"
        );
        assert_eq!(rc(&mut s, "recast long x, force"), 0);
        assert_eq!(ty(&s, "x"), StataStorageType::Long);
        assert!(
            s.structural_revision() > rev,
            "recast is a structural change"
        );
        let got: Vec<f64> = (0..3).filter_map(|r| num(&s, "x", r).finite()).collect();
        assert_eq!(got, vec![-1.0, 1.0, -2.0]);

        s.eval("recast byte big, force").unwrap();
        assert_eq!(ty(&s, "big"), StataStorageType::Byte);
        assert!((0..3).all(|r| num(&s, "big", r).is_missing()));

        s.eval("recast byte ok").unwrap();
        assert_eq!(ty(&s, "ok"), StataStorageType::Byte);
        assert_eq!(num(&s, "ok", 0), StataNum::Finite(100.0));
        assert_eq!(num(&s, "ok", 1), StataNum::Finite(-127.0));
        assert_eq!(num(&s, "ok", 2), StataNum::Missing(StataMissing::A));

        s.eval("recast float f").unwrap();
        assert_eq!(ty(&s, "f"), StataStorageType::Double);
        s.eval("recast float f, force").unwrap();
        assert_eq!(ty(&s, "f"), StataStorageType::Float);
    }

    /// `str#` narrowing truncates bytes only with `force`; `strL` <-> `str#`; a default `%Ws`
    /// format follows the new width.
    #[test]
    fn string_recast_truncates_bytes_and_follows_default_format() {
        let mut s = StataSession::new(".");
        s.run_script(
            "set obs 1\ngen str5 s = \"hello\"\ngen strL l = \"abcdefgh\"\ngen str3 t = \"abc\"\n",
        )
        .unwrap();
        s.eval("recast str3 s").unwrap();
        assert_eq!(ty(&s, "s"), StataStorageType::Str(5));
        s.eval("recast str3 s, force").unwrap();
        assert_eq!(ty(&s, "s"), StataStorageType::Str(3));
        assert_eq!(bytes(&s, "s", 0), b"hel");

        s.eval("recast str3 l").unwrap();
        assert_eq!(ty(&s, "l"), StataStorageType::StrL);
        s.eval("recast str3 l, force").unwrap();
        assert_eq!(ty(&s, "l"), StataStorageType::Str(3));
        assert_eq!(bytes(&s, "l", 0), b"abc");

        s.eval("recast str20 t").unwrap();
        let var = s.dataset().variable("t").unwrap();
        assert_eq!(var.display_format, "%20s");
        s.eval("recast str3 t").unwrap();
        assert_eq!(s.dataset().variable("t").unwrap().display_format, "%9s");
        s.eval("recast strL t").unwrap();
        assert_eq!(ty(&s, "t"), StataStorageType::StrL);
        assert_eq!(bytes(&s, "t", 0), b"abc");
    }

    /// Return codes; numeric <-> string is `_rc = 109` after every other variable is retyped.
    #[test]
    fn recast_return_codes_and_partial_conversion() {
        let mut s = StataSession::new(".");
        s.run_script(
            "set obs 2\ngen double a = 1\ngen str3 q = \"x\"\ngen double b = 2\ngen double c = 3\n",
        )
        .unwrap();
        assert_eq!(rc(&mut s, "recast byte q a b"), 109);
        assert_eq!(ty(&s, "a"), StataStorageType::Byte);
        assert_eq!(ty(&s, "b"), StataStorageType::Byte);
        for (line, want) in [
            ("recast", 100),
            ("recast byte", 100),
            ("recast foo c", 109),
            ("recast BYTE c", 109),
            ("recast strl q", 109),
            ("recast str0 q", 109),
            ("recast str2046 q", 109),
            ("recast str5 c", 109),
            ("recast byte c nosuch", 111),
            ("recast byte c in 1", 101),
            ("recast byte c if c == 3", 101),
            ("recast byte c, f", 198),
            ("recast byte c, force force", 198),
        ] {
            assert_eq!(rc(&mut s, line), want, "{line}");
        }
        assert_eq!(
            ty(&s, "c"),
            StataStorageType::Double,
            "failed recasts change nothing"
        );
    }

    /// The declared sort order survives `recast` (even a forced one).
    #[test]
    fn recast_keeps_sort_order() {
        let mut s = StataSession::new(".");
        s.run_script("set obs 3\ngen double x = _n + 0.5\nsort x\nrecast long x, force\n")
            .unwrap();
        assert_eq!(s.dataset().sort_keys(), ["x".to_string()]);
        assert_eq!(rc(&mut s, "by x: gen byte k = _n"), 0);
    }
}

#[cfg(test)]
mod group_stat_tests {
    use crate::session::StataSession;

    /// A statistic of an expression by group is the one of a variable with its values, and the
    /// expression is not computed row by row.
    #[test]
    fn statistics_of_an_expression_by_group_are_computed_in_blocks() {
        let mut s = StataSession::new(".");
        for rows in [700, 40_000] {
            s.run_script(&format!(
                "clear\nset processors 4\nset obs {rows}\ngen int g = mod(_n * 7919, 53)\n\
                 gen double x = mod(_n * 104729, 1009) / 1009 - .5\n\
                 gen float y = cond(mod(_n, 6) == 2, .a, x * 3)\nreplace x = .z if mod(_n, 97) == 5\n"
            ))
            .unwrap();
            for (place, expr) in ["-y * (y < 0)", "cond(y > 0, x, .)", "y > 0", "x / y - 1"]
                .into_iter()
                .enumerate()
            {
                s.run_script(&format!("gen double v{place} = {expr}\n"))
                    .unwrap();
                for call in [
                    "total(@), by(g)",
                    "total(@), by(g) missing",
                    "mean(@), by(g)",
                    "sd(@), by(g)",
                    "count(@), by(g)",
                    "min(@), by(g)",
                    "max(@), by(g)",
                    "max(@), by(g) missing",
                    "min(@), by(g) missing",
                    "median(@), by(g)",
                    "mean(@) if y != .a, by(g)",
                    "max(@) if g == 3, by(g)",
                    "sd(@) in 20/30, by(g)",
                    "pctile(@) if g != 3, by(g) p(20)",
                ] {
                    let of = |argument: &str| call.replace('@', argument);
                    crate::runtime::expr::EVAL_PURE_ROWS.with(|rows| rows.set(0));
                    s.run_script(&format!("egen double a = {}\n", of(expr)))
                        .unwrap();
                    let one_by_one =
                        crate::runtime::expr::EVAL_PURE_ROWS.with(std::cell::Cell::get);
                    assert_eq!(one_by_one, 0, "{call} of {expr}");
                    s.run_script(&format!("egen double b = {}\n", of(&format!("v{place}"))))
                        .unwrap();
                    let data = s.dataset();
                    let (a, b) = (data.variable("a").unwrap(), data.variable("b").unwrap());
                    assert_eq!(a.data(), b.data(), "{call} of {expr}, {rows} rows");
                    s.run_script("drop a b\n").unwrap();
                }
            }
        }
    }
}

#[cfg(test)]
mod duplicates_tests {
    use crate::session::{StataScalar, StataSession};

    fn r_num(session: &StataSession, name: &str) -> Option<f64> {
        match session.r_returns().get_scalar(name)? {
            StataScalar::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// Black-box Stata 19: `duplicates drop` returns `r(N)` (observations examined, i.e. the
    /// `if`/`in` sample before dropping) and `r(N_drop)`.
    #[test]
    fn duplicates_drop_returns_examined_and_dropped_counts() {
        let mut session = StataSession::new(".");
        session
            .run_script("set obs 12\ngen int v = mod(_n, 4)\ngen int u = mod(_n, 3)\nduplicates drop v if u == 1, force\n")
            .unwrap();
        assert_eq!(r_num(&session, "N"), Some(4.0));
        assert_eq!(r_num(&session, "N_drop"), Some(0.0));
        session
            .run_script("duplicates drop v in 1/5, force\n")
            .unwrap();
        assert_eq!(r_num(&session, "N"), Some(5.0));
        assert_eq!(r_num(&session, "N_drop"), Some(1.0));
        session.run_script("duplicates drop v, force\n").unwrap();
        assert_eq!(r_num(&session, "N"), Some(11.0));
        assert_eq!(r_num(&session, "N_drop"), Some(7.0));
    }

    /// `label define, add` and `modify` edit the label in place: the entries a statement does not
    /// name keep their buffers (a copy of the whole label per line is quadratic in a label file),
    /// and a refused statement changes nothing.
    #[test]
    fn label_define_edits_in_place_after_checking_every_pair() {
        let mut s = StataSession::new(".");
        s.run_script(
            "set obs 2\ngen byte g = 1\nlabel define L 1 \"one\" 2 \"two\"\nlabel values g L\n",
        )
        .unwrap();
        let buffer = |s: &StataSession| s.dataset().value_labels()["L"][&1].as_ptr();
        let before = buffer(&s);
        s.run_script("label define L 3 \"three\", add\n").unwrap();
        s.run_script("label define L 2 \"\" 3 \"tres\" .a \"none\" 7 \"\", modify\n")
            .unwrap();
        assert_eq!(buffer(&s), before, "the untouched entry was copied");
        let texts: Vec<&str> = s.dataset().value_labels()["L"]
            .values()
            .map(String::as_str)
            .collect();
        assert_eq!(texts, ["one", "tres", "", "none"]);

        let unchanged = s.dataset().clone();
        for (line, code) in [
            ("label define L 4 \"four\" 1 \"uno\", add", 180),
            ("label define L 1 \"\" 1 \"uno\", add", 180),
            ("label define L 4 \"four\" 5.5 \"x\", modify", 198),
            ("label define L 4 \"four\" . \"x\", replace", 198),
            ("label define L 4 \"four\"", 110),
        ] {
            assert_eq!(s.eval(line).unwrap_err().rc(), code, "{line}");
            assert!(*s.dataset() == unchanged, "{line} changed the data");
        }
        // The two share the label as long as both are there.
        drop(unchanged);

        // A code given twice takes the last text, an empty text takes away the one it has.
        s.run_script("label define L 4 \"four\" 4 \"fyra\" 6 \"six\" 6 \"\" 7 \"\", add\n")
            .unwrap();
        let labels = &s.dataset().value_labels()["L"];
        assert_eq!(labels[&4], "fyra");
        assert!(!labels.contains_key(&6) && !labels.contains_key(&7));
        assert_eq!(buffer(&s), before, "the untouched entry was copied");
        s.run_script("label define L 4 \"\", modify\n").unwrap();

        // The format of a labeled variable follows the longest text of the whole label.
        let format = |s: &StataSession| s.dataset().variable("g").unwrap().display_format.clone();
        s.run_script("label define L 4 \"fifteen letters\", add nofix\n")
            .unwrap();
        assert_eq!(format(&s), "%8.0g");
        s.run_script("label define L 5 \"five\", add\n").unwrap();
        assert_eq!(format(&s), "%15.0g");

        // Text that is not UTF-8 keeps its bytes until it is replaced.
        s.run_script("label define L 5 \"`=char(200)'\", modify\n")
            .unwrap();
        assert_eq!(
            s.dataset().value_label_entry_bytes("L", 5),
            Some(&[200][..])
        );
        s.run_script("label define L 5 \"five\", modify\n").unwrap();
        assert!(s.dataset().value_label_raw_bytes_map("L").is_none());
        s.run_script("label define L 9 \"nine\", replace\n")
            .unwrap();
        assert_eq!(s.dataset().value_labels()["L"].len(), 1);
    }

    #[test]
    fn label_save_respects_workspace_confinement() {
        let outer = tempfile::tempdir().unwrap();
        let workspace = outer.path().join("ws");
        std::fs::create_dir(&workspace).unwrap();
        let outside = outer.path().join("outside");
        std::fs::create_dir(&outside).unwrap();
        let outside_existing = outside.join("victim.do");
        std::fs::write(&outside_existing, "untouched\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, workspace.join("link_out")).unwrap();

        let mut session = StataSession::new(std::fs::canonicalize(&workspace).unwrap());
        session.set_workspace_policy(
            crate::session::WorkspaceRootPolicy::confined(&workspace).unwrap(),
        );
        session
            .run_script("label define g 1 \"One\" 2 \"Two\"\n")
            .unwrap();

        // Traversal via `..` must fail with r(603).
        let err = session
            .run_script("label save g using \"../escape.do\"\n")
            .unwrap_err();
        assert_eq!(err.rc(), 603);
        assert!(!outer.path().join("escape.do").exists());

        // Absolute outside path (even with `, replace`) must fail with r(603) and not overwrite.
        let err = session
            .run_script(&format!(
                "label save g using \"{}\", replace\n",
                outside_existing.display()
            ))
            .unwrap_err();
        assert_eq!(err.rc(), 603);
        assert_eq!(
            std::fs::read_to_string(&outside_existing).unwrap(),
            "untouched\n"
        );

        // Symlinked directory pointing outside workspace must fail with r(603).
        #[cfg(unix)]
        {
            let err = session
                .run_script("label save g using \"link_out/via_sym.do\", replace\n")
                .unwrap_err();
            assert_eq!(err.rc(), 603);
            assert!(!outside.join("via_sym.do").exists());
        }

        // Valid write inside workspace succeeds; duplicate without `, replace` fails with r(602).
        session
            .run_script("label save g using `\"ok_labels\"'\n")
            .unwrap();
        assert!(workspace.join("ok_labels.do").is_file());
        let err = session
            .run_script("label save g using \"ok_labels\"\n")
            .unwrap_err();
        assert_eq!(err.rc(), 602);
        session
            .run_script("label save g using \"ok_labels\", replace\n")
            .unwrap();
    }
}
