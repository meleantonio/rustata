//! Native `gtools` compatibility aliases: `gcollapse`, `gegen`, `greshape`,
//! `gduplicates`, `glevelsof`, `gunique`, `gdistinct`, `gisid`, `gstats` (`sum`/`tab`/`winsor`)
//! and `fasterxtile`.
//!
//! Every behaviour is implemented from the package's public documentation and pinned by
//! black-box differential execution against StataNow/SE 19.5 running the reference SSC
//! `gtools` package (`crates/rustata-stata-test/tests/data_parity/gtools_parity.rs`). No package source
//! was read. Highlights of the black-box contract:
//!
//! - Every grouped command forms groups over the `if`/`in` (and weight) sample in Stata sort
//!   order of the grouping variables; missing grouping values form their own groups (except
//!   for `tag`/`group`/`glevelsof`/`gunique`/`gdistinct`, which drop observations with a missing
//!   value unless `missing`). The shape of the grouping is posted as `r(J)` (groups),
//!   `r(minJ)` / `r(maxJ)` (smallest / largest group size).
//! - `gcollapse` matches `collapse` statistics (weights included) and adds `nansum`,
//!   `rawnansum`, `nunique`, `nmissing`, `range`, `variance`, `cv`, `skewness`, `kurtosis`,
//!   `geomean`, `gini[|dropneg|keepneg]`, `select#`/`select-#`/`rawselect#`, fractional `p#.#`.
//!   Targets are labelled through `labelformat()` (default `(#stat#) #sourcelabel#`, the
//!   statistic as typed). Counts are `long` (`double` when weighted, when the source feeds
//!   several targets, or when the source is `double`), sums `double`, row-picking statistics
//!   keep the source type and the rest are `float` unless the source is `long`/`double`
//!   (`range` widens `byte`/`int` one step whatever `double`). In an unweighted call
//!   `rawselect±#` picks one position further from the requested end. A `sumcheck` sum of an
//!   integer source inherits the source's characteristics.
//! - `gcollapse ..., merge` writes the statistics back onto the sample rows (new variables at
//!   the end, data order kept). With `replace`, a row-picking statistic is cast into an existing
//!   variable in place; any other statistic stays in place only when its storage type is
//!   unchanged, else the variable is re-created at the end. `wildparse` expands rename-style
//!   `new* = old*` targets; `freq()` adds the unweighted group size.
//! - `gegen` posts `r(N)`/`r(J)`/`r(minJ)`/`r(maxJ)`; results take the default display format
//!   of their storage type and carry no label. Official `egen` functions that `gtools` does not
//!   implement are forwarded to the native `egen` and leave `r()` empty.
//! - `greshape` reshapes like `reshape` but: `long` stores a numeric `j` as `long`, keeps only
//!   the `ReS_Xij_*` characteristics and is unsorted (sorted by `i` when the input was;
//!   `unsorted nochecks` keeps the input order of the `i` blocks); `wide` orders the new
//!   variables stub-major, labels them `"#keyvalue# #stublabel#"` and `xi(drop)` drops the
//!   other variables before reshaping.
//! - `gisid` accepts `if`/`in`, fails with `r(459)` on duplicates or (without `missok`)
//!   missing keys, and posts the key-type footprint (`kvar`, `knum`, `kint`, `kstr`, `kstrL`);
//!   `r(N)`/`r(J)`/`r(minJ)`/`r(maxJ)` are posted only when the sample is not already in key
//!   order.
//! - `glevelsof` renders numbers with C `%.16g` (then `" 0."` -> `" ."`, `"-0."` -> `"-."`) and
//!   supports several variables (levels `"a | b"`, `colseparate()`).
//! - `gstats sum` posts the `summarize, detail` set plus `smallest#`/`largest#`; `gstats
//!   winsor` winsorizes (or `trim`s) at `cuts()` percentiles by group and posts the cut
//!   percentages as `r(cutlow)`/`r(cuthigh)`. `fasterxtile` is `xtile` without a label.
//!
//! Features without a black-box-verified native implementation fail loudly with a named
//! `_rc = 199`: `gcollapse labelprogram()`, `gegen ..., fill()`, `greshape spread|gather`,
//! `greshape long ..., dropmiss`/`match()` other than `num`, `glevelsof ..., gen()`/`numfmt()`,
//! `gstats` subcommands other than `sum`/`tab`/`winsor`, `gstats sum ..., tab` and the options of
//! its table, `gstats tab` outside `quietly` and its statistics (only the groups are counted),
//! `gquantiles`, and `fasterxtile ..., by()`. The bare `gtools` meta-command is not handled
//! here (it stays on the package-mirror companion stub).

mod group_stats;

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use group_stats::{Cells, GroupStat, Ordered, column_of_groups};

use crate::commands::data_glue::{mean_one_percentile, pctile_cuts};
use crate::commands::wrangle::weights_of_rows;
use crate::commands::{
    ParsedOption, eval_row_mask, extract_if_in, is_valid_stata_varname, parse_options,
    resolve_varlist, split_options, unquote_stata_string,
};
use crate::dataset::{
    CHAR_TARGET_DTA, ColumnData, RowGroups, StataDataset, StataNum, StataStorageType, StataValue,
    StataVariable, gather_column,
};
use crate::estimation::sample::{WeightKind, WeightSpec, extract_weight_clause};
use crate::runtime::expr::{ByGroupContext, RowNumbers, parse_expr};
use crate::session::{
    MatrixCell, SessionError, StataMatrix, StataMissing, StataScalar, StataSession,
};

const GTOOLS_COMMANDS: &[&str] = &[
    "gcollapse",
    "gegen",
    "greshape",
    "gduplicates",
    "glevelsof",
    "gunique",
    "gdistinct",
    "gisid",
    "gstats",
    "fasterxtile",
    "gquantiles",
];

/// Command words routed to [`exec_gtools_command`] (the bare `gtools` meta-command is not one).
#[must_use]
pub fn is_gtools_command(cmd_lower: &str) -> bool {
    GTOOLS_COMMANDS.contains(&cmd_lower)
}

/// Execute one native `gtools` alias.
pub fn exec_gtools_command(
    session: &mut StataSession,
    command: &str,
    rest: &str,
) -> Result<(), SessionError> {
    match command {
        "gcollapse" => exec_gcollapse(session, rest),
        "gegen" => exec_gegen(session, rest),
        "greshape" => exec_greshape(session, rest),
        "gduplicates" => exec_gduplicates(session, rest),
        "glevelsof" => exec_glevelsof(session, rest),
        "gunique" => exec_gunique(session, rest),
        "gdistinct" => exec_gdistinct(session, rest),
        "gisid" => exec_gisid(session, rest),
        "gstats" => exec_gstats(session, rest),
        "fasterxtile" => exec_fasterxtile(session, rest),
        "gquantiles" => Err(unsupported("gquantiles")),
        other => Err(SessionError::not_implemented(other)),
    }
}

// =============================================================================================
// Shared helpers
// =============================================================================================

const MISSING: StataNum = StataNum::Missing(StataMissing::Dot);

fn unsupported(feature: &str) -> SessionError {
    SessionError::not_implemented(format!(
        "{feature} (gtools feature without a native Rustata implementation)"
    ))
}

fn opt_is(name: &str, full: &str, min_len: usize) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.len() >= min_len && full.starts_with(lower.as_str())
}

fn opt_text(opt: &ParsedOption) -> String {
    let raw = opt.arg.as_deref().unwrap_or("").trim();
    if raw.starts_with('"') || raw.starts_with("`\"") {
        unquote_stata_string(raw).unwrap_or_else(|_| raw.to_string())
    } else {
        raw.to_string()
    }
}

fn bad_option(opt: &ParsedOption) -> SessionError {
    SessionError::option_not_allowed(&opt.name)
}

/// Performance / reporting switches every `gtools` command accepts without effect here.
fn is_noop_option(opt: &ParsedOption) -> bool {
    let name = opt.name.to_ascii_lowercase();
    matches!(
        name.as_str(),
        "compress"
            | "forcestrl"
            | "benchmark"
            | "bench"
            | "verbose"
            | "v"
            | "hashmethod"
            | "debug"
            | "forceio"
            | "forcemem"
            | "oncollision"
            | "benchmarklevel"
            | "debug_level"
            | "nods"
            | "fast"
            | "_subtract"
            | "_keepgreshape"
    )
}

fn split_first_word(text: &str) -> (&str, &str) {
    let text = text.trim_start();
    match text.find(|c: char| c.is_whitespace() || c == ',') {
        Some(pos) => (&text[..pos], &text[pos..]),
        None => (text, ""),
    }
}

/// `true` when the cell is a numeric missing value or an empty string.
fn cell_missing(col: &ColumnData, row: usize) -> bool {
    match col.get_num(row) {
        Some(n) => n.is_missing(),
        None => col.get(row).is_none_or(|v| v.is_missing()),
    }
}

fn num_at(col: &ColumnData, row: usize) -> StataNum {
    col.get_num(row).unwrap_or(MISSING)
}

/// Hashable identity of a cell (numeric zero signs and missing tags normalised).
#[derive(Clone, PartialEq, Eq, Hash)]
enum CellKey {
    Num(u64),
    Missing(StataMissing),
    Str(Vec<u8>),
}

fn cell_key(col: &ColumnData, row: usize) -> CellKey {
    match col.get(row) {
        Some(StataValue::Numeric(StataNum::Finite(v))) => CellKey::Num(if v == 0.0 {
            0.0_f64.to_bits()
        } else {
            v.to_bits()
        }),
        Some(StataValue::Numeric(StataNum::Missing(tag))) => CellKey::Missing(tag),
        Some(other) => CellKey::Str(other.as_bytes_if_string().unwrap_or_default().to_vec()),
        None => CellKey::Missing(StataMissing::Dot),
    }
}

fn resolve_columns<'a>(ds: &'a StataDataset, names: &[String]) -> Vec<&'a ColumnData> {
    names
        .iter()
        .map(|name| ds.variable(name).expect("resolved variable").data())
        .collect()
}

/// Groups of `rows` by the `by` variables, in Stata sort order of the keys; rows inside a
/// group keep data order. No grouping variables make one group (when `rows` is nonempty).
fn sorted_groups(ds: &StataDataset, by: &[String], rows: &[usize], threads: usize) -> RowGroups {
    if rows.is_empty() {
        return RowGroups::empty();
    }
    let col_indices: Vec<usize> = by
        .iter()
        .map(|name| ds.variable_index(name).expect("resolved variable"))
        .collect();
    let mut groups = ds.group_rows_sorted_with_threads(&col_indices, rows, threads);
    if !rows.windows(2).all(|w| w[0] <= w[1]) {
        groups.sort_each_group_unstable();
    }
    groups
}

/// [`sorted_groups`] of the rows marked in `sample`.
fn groups_of_sample(
    ds: &StataDataset,
    by: &[String],
    sample: &[bool],
    threads: usize,
) -> RowGroups {
    if by.is_empty() || sample.is_empty() || sample.contains(&false) {
        return sorted_groups(ds, by, &rows_of(sample), threads);
    }
    let columns = by
        .iter()
        .map(|name| ds.variable_index(name).expect("resolved variable"));
    ds.group_all_rows_sorted_with_threads(&columns.collect::<Vec<_>>(), threads)
}

fn rows_of(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(row, &on)| on.then_some(row))
        .collect()
}

/// Drop rows where any of `names` is missing.
fn drop_missing_rows(ds: &StataDataset, names: &[String], rows: &mut Vec<usize>) {
    let cols = resolve_columns(ds, names);
    rows.retain(|&row| !cols.iter().any(|col| cell_missing(col, row)));
}

fn scalar(value: Option<f64>) -> StataScalar {
    match value {
        Some(v) if v.is_finite() => StataScalar::from_f64(v),
        _ => StataScalar::Missing(StataMissing::Dot),
    }
}

fn post_group_shape(session: &mut StataSession, groups: &RowGroups) {
    let sizes = groups.iter().map(<[usize]>::len);
    let min = sizes.clone().min();
    let max = sizes.max();
    let r = session.r_returns_mut();
    r.set_scalar("J", StataScalar::from_f64(groups.len() as f64));
    r.set_scalar("minJ", scalar(min.map(|v| v as f64)));
    r.set_scalar("maxJ", scalar(max.map(|v| v as f64)));
}

/// The weights of the rows in `mask` by the rules of [`weights_of_rows`], or 1 without a weight.
fn apply_weights(
    session: &StataSession,
    weight: Option<&WeightSpec>,
    mask: &mut [bool],
) -> Result<Vec<f64>, SessionError> {
    match weight {
        Some(spec) => weights_of_rows(session, spec, mask),
        None => Ok(vec![1.0; mask.len()]),
    }
}

/// A numeric column of `storage`, coercing as Stata stores into that type.
fn num_column(storage: StataStorageType, values: &[StataNum]) -> ColumnData {
    match storage {
        StataStorageType::Byte => {
            ColumnData::Byte(values.iter().map(|v| v.to_packed_byte()).collect())
        }
        StataStorageType::Int => {
            ColumnData::Int(values.iter().map(|v| v.to_packed_int()).collect())
        }
        StataStorageType::Long => {
            ColumnData::Long(values.iter().map(|v| v.to_packed_long()).collect())
        }
        StataStorageType::Float => {
            ColumnData::Float(values.iter().map(|v| v.to_packed_float()).collect())
        }
        _ => ColumnData::Double(values.iter().map(|v| v.to_packed_double()).collect()),
    }
}

fn num_of(value: Option<f64>) -> StataNum {
    value.map_or(MISSING, StataNum::from_f64)
}

/// Smallest integer storage type holding every finite value (`None` when a value is
/// fractional or too large for `long`).
fn smallest_integer_type(values: &[StataNum]) -> Option<StataStorageType> {
    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    for v in values {
        if let StataNum::Finite(x) = v {
            if x.fract() != 0.0 {
                return None;
            }
            lo = lo.min(*x);
            hi = hi.max(*x);
        }
    }
    if lo >= -127.0 && hi <= 100.0 {
        Some(StataStorageType::Byte)
    } else if lo >= -32_767.0 && hi <= 32_740.0 {
        Some(StataStorageType::Int)
    } else if lo >= -2_147_483_647.0 && hi <= 2_147_483_620.0 {
        Some(StataStorageType::Long)
    } else {
        None
    }
}

/// Write `var` into the dataset: replace an existing variable in place (keeping its position)
/// or append a new one.
fn put_variable(ds: &mut StataDataset, var: StataVariable) -> Result<(), SessionError> {
    if ds.variable(&var.name).is_some() {
        let name = var.name.clone();
        ds.replace_variable_data(&name, var.data().clone())?;
        ds.set_variable_format(&name, var.display_format.clone())?;
        ds.set_variable_label(&name, var.label.clone())?;
        ds.set_variable_value_label(&name, var.value_label_name.clone())?;
        Ok(())
    } else {
        ds.add_variable(var)
    }
}

/// C `printf("%.{prec}g")` rendering.
fn c_format_g(v: f64, prec: usize) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if !v.is_finite() {
        return ".".to_string();
    }
    let prec = prec.max(1);
    let sci = format!("{:.*e}", prec - 1, v);
    let (mantissa, exp) = sci.split_once('e').expect("exponent form");
    let exp: i32 = exp.parse().expect("integer exponent");
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= prec as i32 {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exp.abs())
    } else {
        let decimals = usize::try_from(prec as i32 - 1 - exp).unwrap_or(0);
        strip(&format!("{v:.decimals$}"))
    }
}

fn missing_text(n: StataNum) -> String {
    match n {
        StataNum::Finite(v) => c_format_g(v, 16),
        StataNum::Missing(tag) => tag.as_str().to_string(),
    }
}

fn substr_chars(text: &str, start: usize, len: usize) -> String {
    text.chars()
        .skip(start.saturating_sub(1))
        .take(len)
        .collect()
}

fn truncate_label(text: String) -> String {
    if text.len() <= 80 {
        return text;
    }
    let mut end = 80;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn source_label(var: &StataVariable) -> String {
    var.label
        .clone()
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| var.name.clone())
}

// =============================================================================================
// Statistic engine
// =============================================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
enum GiniNeg {
    Truncate,
    Drop,
    Keep,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GStat {
    Mean,
    Median,
    Pct(f64),
    Sum,
    NanSum,
    RawSum,
    RawNanSum,
    Count,
    NMissing,
    NUnique,
    Sd,
    Variance,
    Cv,
    SeMean,
    SeBinomial,
    SePoisson,
    Min,
    Max,
    Range,
    First,
    Last,
    FirstNm,
    LastNm,
    Iqr,
    Percent,
    Skewness,
    Kurtosis,
    GeoMean,
    Gini(GiniNeg),
    Select(i64),
    RawSelect(i64),
}

fn parse_select(text: &str) -> Option<i64> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let k: i64 = text.parse().ok()?;
    (k != 0).then_some(k)
}

impl GStat {
    fn parse(token: &str) -> Option<Self> {
        Some(match token {
            "mean" => Self::Mean,
            "median" => Self::Median,
            "sum" => Self::Sum,
            "nansum" => Self::NanSum,
            "rawsum" => Self::RawSum,
            "rawnansum" => Self::RawNanSum,
            "count" => Self::Count,
            "nmissing" => Self::NMissing,
            "nunique" => Self::NUnique,
            "sd" => Self::Sd,
            "variance" => Self::Variance,
            "cv" => Self::Cv,
            "semean" => Self::SeMean,
            "sebinomial" => Self::SeBinomial,
            "sepoisson" => Self::SePoisson,
            "min" => Self::Min,
            "max" => Self::Max,
            "range" => Self::Range,
            "first" => Self::First,
            "last" => Self::Last,
            "firstnm" => Self::FirstNm,
            "lastnm" => Self::LastNm,
            "iqr" => Self::Iqr,
            "percent" => Self::Percent,
            "skewness" => Self::Skewness,
            "kurtosis" => Self::Kurtosis,
            "geomean" => Self::GeoMean,
            "gini" => Self::Gini(GiniNeg::Truncate),
            "gini|dropneg" => Self::Gini(GiniNeg::Drop),
            "gini|keepneg" => Self::Gini(GiniNeg::Keep),
            _ => {
                if let Some(rest) = token.strip_prefix("rawselect") {
                    return parse_select(rest).map(Self::RawSelect);
                }
                if let Some(rest) = token.strip_prefix("select") {
                    return parse_select(rest).map(Self::Select);
                }
                let rest = token.strip_prefix('p')?;
                if rest.is_empty()
                    || !rest.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                    || rest.bytes().filter(|&b| b == b'.').count() > 1
                {
                    return None;
                }
                let p: f64 = rest.parse().ok()?;
                return (p > 0.0 && p < 100.0).then_some(Self::Pct(p));
            }
        })
    }

    const fn is_rowpick(self) -> bool {
        matches!(
            self,
            Self::Min
                | Self::Max
                | Self::First
                | Self::Last
                | Self::FirstNm
                | Self::LastNm
                | Self::Select(_)
                | Self::RawSelect(_)
        )
    }

    const fn is_counting(self) -> bool {
        matches!(self, Self::Count | Self::NMissing | Self::NUnique)
    }

    const fn is_sum(self) -> bool {
        matches!(
            self,
            Self::Sum | Self::NanSum | Self::RawSum | Self::RawNanSum
        )
    }

    /// `_rc = 135` weight/statistic combinations.
    fn weight_allowed(self, kind: WeightKind) -> bool {
        !matches!(
            (kind, self),
            (
                WeightKind::Probability,
                Self::Sd
                    | Self::Variance
                    | Self::Cv
                    | Self::SeMean
                    | Self::SeBinomial
                    | Self::SePoisson
            ) | (WeightKind::Analytic, Self::SeBinomial | Self::SePoisson)
                | (
                    WeightKind::Importance,
                    Self::SeMean | Self::SeBinomial | Self::SePoisson
                )
        )
    }

    /// `#stat:pretty#` text.
    fn pretty(self) -> String {
        match self {
            Self::Mean => "Mean".into(),
            Self::Median => "Median".into(),
            Self::Sum | Self::NanSum => "Sum".into(),
            Self::RawSum | Self::RawNanSum => "Unweighted sum".into(),
            Self::Count => "Count".into(),
            Self::NMissing => "N Missing".into(),
            Self::NUnique => "N Unique".into(),
            Self::Sd => "St Dev.".into(),
            Self::Variance => "Variance".into(),
            Self::Cv => "Coef. of variation".into(),
            Self::SeMean => "SE Mean".into(),
            Self::SeBinomial => "SE Mean (Binom)".into(),
            Self::SePoisson => "SE Mean (Pois)".into(),
            Self::Min => "Min".into(),
            Self::Max => "Max".into(),
            Self::Range => "Range".into(),
            Self::First => "First".into(),
            Self::Last => "Last".into(),
            Self::FirstNm => "First Non-Miss.".into(),
            Self::LastNm => "Last Non-Miss.".into(),
            Self::Iqr => "IQR".into(),
            Self::Percent => "Percent".into(),
            Self::Skewness => "Skewness".into(),
            Self::Kurtosis => "Kurtosis".into(),
            Self::GeoMean => "Geometric mean".into(),
            Self::Gini(_) => "Gini Coefficient".into(),
            Self::Pct(p) => {
                if p.fract() == 0.0 && (11.0..=13.0).contains(&p) {
                    "th Pctile".into()
                } else {
                    format!("{}{} Pctile", c_format_g(p, 16), ordinal_suffix(p))
                }
            }
            Self::Select(k) | Self::RawSelect(k) => {
                let n = k.unsigned_abs();
                let side = if k > 0 { "Smallest" } else { "Largest" };
                let raw = if matches!(self, Self::RawSelect(_)) {
                    " (Unweighted)"
                } else {
                    ""
                };
                format!("{n}{} {side}{raw}", ordinal_suffix(n as f64))
            }
        }
    }
}

/// `st` for 1, `th` for 11.
pub(crate) fn ordinal_suffix(v: f64) -> &'static str {
    if v.fract() != 0.0 {
        return "th";
    }
    let n = v.abs() as u64;
    match (n % 100, n % 10) {
        (11..=13, _) => "th",
        (_, 1) => "st",
        (_, 2) => "nd",
        (_, 3) => "rd",
        _ => "th",
    }
}

/// `k`-th smallest (`k > 0`) or `|k|`-th largest (`k < 0`) value by cumulative weight.
fn select_value(fin: &[(f64, f64)], k: i64) -> Option<f64> {
    let mut sorted = fin.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    if k < 0 {
        sorted.reverse();
    }
    let target = k.unsigned_abs() as f64;
    let mut cum = 0.0;
    for &(x, w) in &sorted {
        cum += w;
        if cum >= target {
            return Some(x);
        }
    }
    None
}

fn gini(fin: &[(f64, f64)], mode: GiniNeg) -> Option<f64> {
    let mut xs: Vec<(f64, f64)> = fin
        .iter()
        .filter_map(|&(x, w)| match mode {
            GiniNeg::Truncate => Some((x.max(0.0), w)),
            GiniNeg::Drop => (x >= 0.0).then_some((x, w)),
            GiniNeg::Keep => Some((x, w)),
        })
        .collect();
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = xs.iter().map(|p| p.1).sum();
    let mean = xs.iter().map(|(x, w)| x * w).sum::<f64>() / total_w;
    if mean == 0.0 || !mean.is_finite() {
        return None;
    }
    let mut below = 0.0;
    let mut acc = 0.0;
    for &(x, w) in &xs {
        let above = total_w - below - w;
        acc += w * x * (below - above);
        below += w;
    }
    Some(acc / (total_w * total_w * mean))
}

/// Black-box gtools: equal values are in order of their weights.
fn by_value(a: &(f64, f64), b: &(f64, f64)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// The percentile rule of gtools over pairs sorted [`by_value`]; `None` without observations or
/// when the weights add up to zero.
fn percentile(sorted: &[(f64, f64)], p: f64, weighted: bool) -> Option<f64> {
    if weighted {
        mean_one_percentile(sorted, p, 1e-6)
    } else {
        (!sorted.is_empty()).then(|| pctile_cuts(sorted, &[p], false)[0])
    }
}

// =============================================================================================
// gcollapse
// =============================================================================================

struct CollapseItem {
    target: String,
    source: String,
    stat: GStat,
    stat_text: String,
}

fn has_wildcards(text: &str) -> bool {
    text.contains(['*', '?', '~'])
}

/// Match `name` against a `*`/`?` pattern, returning the text each wildcard captured.
fn wild_captures(pattern: &[char], name: &[char]) -> Option<Vec<String>> {
    match pattern.first() {
        None => name.is_empty().then(Vec::new),
        Some('?') => {
            let (&c, rest) = name.split_first()?;
            let mut caps = wild_captures(&pattern[1..], rest)?;
            caps.insert(0, c.to_string());
            Some(caps)
        }
        Some('*') => {
            for take in 0..=name.len() {
                if let Some(mut caps) = wild_captures(&pattern[1..], &name[take..]) {
                    caps.insert(0, name[..take].iter().collect());
                    return Some(caps);
                }
            }
            None
        }
        Some(&c) => {
            let (&first, rest) = name.split_first()?;
            (first == c).then(|| wild_captures(&pattern[1..], rest))?
        }
    }
}

fn parse_gcollapse_clist(
    ds: &StataDataset,
    clist: &str,
    wildparse: bool,
) -> Result<Vec<CollapseItem>, SessionError> {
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
    let mut stat = GStat::Mean;
    let mut stat_text = "mean".to_string();
    let mut items = Vec::new();
    for token in norm.split_whitespace() {
        if let Some(inner) = token.strip_prefix('(') {
            let inner = inner
                .strip_suffix(')')
                .ok_or_else(|| SessionError::syntax("unmatched ( in gcollapse"))?;
            stat = GStat::parse(inner).ok_or_else(|| {
                SessionError::runtime(110, format!("{inner} is not a valid statistic"))
            })?;
            stat_text = inner.to_string();
            continue;
        }
        if let Some((target, source)) = token.split_once('=') {
            if has_wildcards(target) || has_wildcards(source) {
                if !wildparse || !has_wildcards(target) {
                    return Err(SessionError::syntax(format!(
                        "{token}: wildcards in targets require option wildparse"
                    )));
                }
                let tpat: Vec<char> = target.chars().collect();
                let spat: Vec<char> = source.chars().collect();
                let n_wild = |p: &[char]| p.iter().filter(|c| matches!(c, '*' | '?')).count();
                if n_wild(&tpat) != n_wild(&spat) || source.contains('~') || target.contains('~') {
                    return Err(SessionError::syntax(format!(
                        "{token}: target and source wildcards do not match"
                    )));
                }
                let mut matched = false;
                for var in ds.variables() {
                    let name: Vec<char> = var.name.chars().collect();
                    let Some(caps) = wild_captures(&spat, &name) else {
                        continue;
                    };
                    matched = true;
                    let mut caps = caps.into_iter();
                    let new_name: String = tpat
                        .iter()
                        .map(|c| match c {
                            '*' | '?' => caps.next().unwrap_or_default(),
                            other => other.to_string(),
                        })
                        .collect();
                    if !is_valid_stata_varname(&new_name) {
                        return Err(SessionError::syntax(format!("{new_name} invalid name")));
                    }
                    items.push(CollapseItem {
                        target: new_name,
                        source: var.name.clone(),
                        stat,
                        stat_text: stat_text.clone(),
                    });
                }
                if !matched {
                    return Err(SessionError::runtime(
                        111,
                        format!("variable {source} not found"),
                    ));
                }
                continue;
            }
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
                stat_text: stat_text.clone(),
            });
            continue;
        }
        for name in resolve_varlist(ds, token, false)? {
            items.push(CollapseItem {
                target: name.clone(),
                source: name,
                stat,
                stat_text: stat_text.clone(),
            });
        }
    }
    if items.is_empty() {
        return Err(SessionError::syntax("varlist required"));
    }
    Ok(items)
}

fn title_case(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect(),
        None => String::new(),
    }
}

/// Render a `labelformat()` string (`#stat#`, `#Stat#`, `#STAT#`, `#stat:pretty#`,
/// `#sourcelabel#`, `#sourcelabel:start:len#`).
fn render_collapse_label(fmt: &str, item: &CollapseItem, source_label: &str) -> String {
    let token_text = |token: &str| -> Option<String> {
        match token {
            "stat" => Some(item.stat_text.clone()),
            "Stat" => Some(title_case(&item.stat_text)),
            "STAT" => Some(item.stat_text.to_uppercase()),
            "stat:pretty" => Some(item.stat.pretty()),
            "sourcelabel" => Some(source_label.to_string()),
            _ => {
                let spec = token.strip_prefix("sourcelabel:")?;
                let (start, len) = match spec.split_once(':') {
                    Some((a, b)) => (a.trim().parse().ok()?, b.trim().parse().ok()?),
                    None => (spec.trim().parse().ok()?, usize::MAX),
                };
                Some(substr_chars(source_label, start, len))
            }
        }
    };
    let mut out = String::new();
    let mut rest = fmt;
    while let Some(start) = rest.find('#') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        if let Some(end) = after.find('#')
            && let Some(text) = token_text(&after[..end])
        {
            out.push_str(&text);
            rest = &after[end + 1..];
            continue;
        }
        out.push('#');
        rest = after;
    }
    out.push_str(rest);
    truncate_label(out)
}

#[derive(Default)]
struct CollapseFlags {
    merge: bool,
    replace: bool,
    double: bool,
    sumcheck: bool,
    unsorted: bool,
}

fn gcollapse_type(
    stat: GStat,
    source: StataStorageType,
    weighted: bool,
    multi_use: bool,
    flags: &CollapseFlags,
    results: &[StataNum],
) -> StataStorageType {
    use StataStorageType as T;
    if stat.is_rowpick() {
        return source;
    }
    if stat.is_counting() {
        return if flags.double
            || (weighted && stat != GStat::NUnique)
            || multi_use
            || (!flags.merge && source == T::Double)
        {
            T::Double
        } else {
            T::Long
        };
    }
    if stat.is_sum() {
        if flags.sumcheck && !flags.double && source.is_integer() {
            return smallest_integer_type(results).map_or(T::Double, |t| t.max(source));
        }
        return T::Double;
    }
    if stat == GStat::Range {
        return match source {
            T::Byte => T::Int,
            T::Int => T::Long,
            _ => T::Double,
        };
    }
    if flags.double {
        return T::Double;
    }
    if matches!(source, T::Long | T::Double) {
        T::Double
    } else {
        T::Float
    }
}

/// `gcollapse clist [if] [in] [weight] [, options]`.
fn exec_gcollapse(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut flags = CollapseFlags::default();
    let mut by_raw: Option<String> = None;
    let mut casewise = false;
    let mut wildparse = false;
    let mut labelformat = "(#stat#) #sourcelabel#".to_string();
    let mut freq: Option<String> = None;
    let mut rawstat_raw: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "labelprogram" => return Err(unsupported("gcollapse labelprogram()")),
            "by" if opt.arg.is_some() => by_raw = Some(opt_text(&opt)),
            "cw" => casewise = true,
            "merge" => flags.merge = true,
            "replace" => flags.replace = true,
            "wildparse" => wildparse = true,
            "labelformat" if opt.arg.is_some() => labelformat = opt_text(&opt),
            "freq" => match opt.arg.as_deref().map(str::trim) {
                Some(arg) if !arg.is_empty() => freq = Some(arg.to_string()),
                _ => return Err(SessionError::syntax("option freq() requires a name")),
            },
            "rawstat" if opt.arg.is_some() => rawstat_raw = Some(opt_text(&opt)),
            "unsorted" => flags.unsorted = true,
            "double" => flags.double = true,
            "sumcheck" => flags.sumcheck = true,
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (body, weight) = extract_weight_clause(main)?;
    let (clist, if_expr, in_range) = extract_if_in(&body)?;
    let ds = session.dataset();
    let items = parse_gcollapse_clist(ds, &clist, wildparse)?;
    let by_vars = match &by_raw {
        Some(raw) => resolve_varlist(ds, raw, false)?,
        None => Vec::new(),
    };
    let rawstat: HashSet<String> = match &rawstat_raw {
        Some(raw) => resolve_varlist(ds, raw, false)?.into_iter().collect(),
        None => HashSet::new(),
    };
    let by_set: HashSet<&str> = by_vars.iter().map(String::as_str).collect();
    let mut targets: HashSet<&str> = HashSet::new();
    for item in &items {
        if by_set.contains(item.target.as_str()) {
            return Err(SessionError::runtime(
                110,
                format!(
                    "{} may not be both a target and a by() variable",
                    item.target
                ),
            ));
        }
        if !targets.insert(item.target.as_str()) {
            return Err(SessionError::syntax(format!(
                "{} specified as a target more than once",
                item.target
            )));
        }
    }
    if let Some(name) = &freq {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
        if targets.contains(name.as_str()) || by_set.contains(name.as_str()) {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    for item in &items {
        let source = ds.variable(&item.source).expect("resolved source");
        if source.storage_type().is_string() {
            return Err(SessionError::runtime(
                7,
                format!(
                    "{}: string variables not allowed with ({})",
                    item.source, item.stat_text
                ),
            ));
        }
        if let Some(spec) = &weight
            && !rawstat.contains(&item.source)
            && !item.stat.weight_allowed(spec.kind)
        {
            return Err(SessionError::runtime(
                135,
                format!(
                    "{} not allowed with ({})",
                    spec.kind.stata_name(),
                    item.stat_text
                ),
            ));
        }
    }
    if flags.merge {
        let new_names = items
            .iter()
            .map(|i| i.target.as_str())
            .chain(freq.as_deref());
        for name in new_names {
            if ds.variable(name).is_some() && !flags.replace {
                return Err(SessionError::runtime(
                    110,
                    format!("variable {name} already defined"),
                ));
            }
        }
    }

    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = match &weight {
        Some(spec) => Some((weights_of_rows(session, spec, &mut mask)?, spec.kind)),
        None => None,
    };
    let weights = weights
        .as_ref()
        .map(|(weights, kind)| (&weights[..], *kind));
    let threads = session.processors();
    let ds = session.dataset();
    if casewise {
        let sources: Vec<&ColumnData> = items
            .iter()
            .map(|item| ds.variable(&item.source).expect("resolved").data())
            .collect();
        for (row, keep) in mask.iter_mut().enumerate() {
            if *keep && sources.iter().any(|col| cell_missing(col, row)) {
                *keep = false;
            }
        }
    }
    let groups = groups_of_sample(ds, &by_vars, &mask, threads);
    if groups.is_empty() {
        return Err(SessionError::runtime(2000, "no observations"));
    }
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for item in &items {
        *uses.entry(item.source.as_str()).or_default() += 1;
    }

    // Black-box gtools: a `sumcheck` sum of an integer source is built from a copy of the source,
    // so the target inherits the source's characteristics.
    let char_sources: Vec<(String, String)> = items
        .iter()
        .filter(|item| {
            flags.sumcheck
                && item.stat.is_sum()
                && ds
                    .variable(&item.source)
                    .is_some_and(|v| v.storage_type().is_integer())
        })
        .map(|item| (item.target.clone(), item.source.clone()))
        .collect();
    let mut outputs: Vec<(StataVariable, Vec<StataNum>)> = Vec::with_capacity(items.len());
    for item in &items {
        let source = ds.variable(&item.source).expect("resolved source");
        let weights = weights.filter(|_| !rawstat.contains(&item.source));
        let cells = Cells::Column(source.data());
        let results = GroupStat::new(item.stat, cells, weights, &mask).of_groups(&groups, threads);
        let storage = gcollapse_type(
            item.stat,
            source.storage_type(),
            weights.is_some(),
            uses[item.source.as_str()] > 1,
            &flags,
            &results,
        );
        let format = if item.stat.is_counting() {
            "%8.0g".to_string()
        } else {
            source.display_format.clone()
        };
        let label = render_collapse_label(&labelformat, item, &source_label(source));
        let var = StataVariable::with_metadata(
            item.target.clone(),
            Some(label).filter(|l| !l.is_empty()),
            format,
            None,
            ColumnData::empty_of_type(storage, 0),
        );
        outputs.push((var, results));
    }
    if let Some(name) = &freq {
        let counts: Vec<StataNum> = groups
            .iter()
            .map(|g| StataNum::from_f64(g.len() as f64))
            .collect();
        let var = StataVariable::with_metadata(
            name.clone(),
            Some("(freq) ".to_string()),
            "%8.0g",
            None,
            ColumnData::empty_of_type(StataStorageType::Double, 0),
        );
        outputs.push((var, counts));
    }

    if flags.merge {
        let n_obs = ds.n_obs();
        let mut prepared = Vec::with_capacity(outputs.len());
        let rowpick: Vec<bool> = items
            .iter()
            .map(|item| item.stat.is_rowpick())
            .chain(freq.iter().map(|_| false))
            .collect();
        for (meta, results) in outputs {
            let storage = meta.storage_type();
            let var = StataVariable::with_metadata(
                meta.name.clone(),
                meta.label.clone(),
                meta.display_format.clone(),
                None,
                column_of_groups(storage, n_obs, &groups, |i| results[i]),
            );
            prepared.push(var);
        }
        // `replace`: a row-picking statistic is written into the existing variable (cast to
        // its storage type); any other statistic keeps the variable's position only when the
        // storage type is unchanged, else the variable is re-created at the end.
        let ds = session.dataset_mut();
        for (var, pick) in prepared.into_iter().zip(rowpick) {
            match ds.variable(&var.name).map(StataVariable::storage_type) {
                Some(existing) if pick && existing != var.storage_type() => {
                    let values: Vec<StataNum> =
                        (0..n_obs).map(|row| num_at(var.data(), row)).collect();
                    let cast = StataVariable::with_metadata(
                        var.name.clone(),
                        var.label.clone(),
                        var.display_format.clone(),
                        None,
                        num_column(existing, &values),
                    );
                    put_variable(ds, cast)?;
                }
                Some(existing) if existing != var.storage_type() => {
                    ds.remove_variable(&var.name)?;
                    ds.add_variable(var)?;
                }
                _ => put_variable(ds, var)?,
            }
        }
        let chars = ds.all_characteristics_raw_bytes();
        for (target, source) in &char_sources {
            for ((owner, name), value) in &chars {
                if owner == source {
                    ds.set_characteristic_bytes(target.clone(), name.clone(), value.clone());
                }
            }
        }
    } else {
        let first_rows: Vec<Option<usize>> = groups.iter().map(|g| Some(g[0])).collect();
        let mut out = StataDataset::with_obs(groups.len());
        for name in &by_vars {
            let src = ds.variable(name).expect("resolved by variable");
            let mut var = StataVariable::with_metadata(
                src.name.clone(),
                src.label.clone(),
                src.display_format.clone(),
                src.value_label_name.clone(),
                gather_column(src.data(), &first_rows),
            );
            var.copy_label_from(src);
            out.add_variable(var)?;
        }
        for (meta, results) in outputs {
            let storage = meta.storage_type();
            out.add_variable(StataVariable::with_metadata(
                meta.name.clone(),
                meta.label.clone(),
                meta.display_format.clone(),
                None,
                num_column(storage, &results),
            ))?;
        }
        out.set_value_labels(ds.shared_value_labels());
        for ((target, name), value) in ds.all_characteristics_raw_bytes() {
            for (copy_to, _) in char_sources.iter().filter(|(_, src)| *src == target) {
                out.set_characteristic_bytes(copy_to.clone(), name.clone(), value.clone());
            }
            if target == CHAR_TARGET_DTA || by_set.contains(target.as_str()) {
                out.set_characteristic_bytes(target, name, value);
            }
        }
        out.set_dataset_label_bytes(ds.dataset_label_raw_bytes().map(<[u8]>::to_vec));
        if !flags.unsorted {
            out.set_sort_keys(by_vars.clone());
        }
        session.set_dataset(out);
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(groups.total_rows() as f64));
    post_group_shape(session, &groups);
    Ok(())
}

// =============================================================================================
// gegen
// =============================================================================================

/// Official `egen` functions `gtools` forwards to `egen` itself.
const EGEN_FALLBACK: &[&str] = &[
    "anycount",
    "anymatch",
    "anyvalue",
    "concat",
    "cut",
    "diff",
    "ends",
    "fill",
    "mad",
    "mdev",
    "mode",
    "mtr",
    "rank",
    "rowfirst",
    "rowlast",
    "rowmax",
    "rowmean",
    "rowmedian",
    "rowmin",
    "rowmiss",
    "rownonmiss",
    "rowpctile",
    "rowsd",
    "rowtotal",
    "rmean",
    "rsum",
    "seq",
    "std",
];

fn parse_typed_newvar(lhs: &str) -> Result<(Option<StataStorageType>, String), SessionError> {
    let tokens: Vec<&str> = lhs.split_whitespace().collect();
    let (storage, name) = match tokens.as_slice() {
        [name] => (None, *name),
        [ty, name] => {
            let storage = StataStorageType::parse(ty)
                .ok_or_else(|| SessionError::syntax(format!("{ty} invalid storage type")))?;
            (Some(storage), *name)
        }
        _ => {
            return Err(SessionError::syntax(
                "gegen requires `[type] newvar = fcn()`",
            ));
        }
    };
    if !is_valid_stata_varname(name) {
        return Err(SessionError::syntax(format!("{name} invalid name")));
    }
    Ok((storage, name.to_string()))
}

enum GegenFn {
    Stat(GStat),
    Tag,
    Group,
}

/// `gegen [type] newvar = fcn(arguments) [if] [in] [weight] [, options]`.
fn exec_gegen(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let Some(eq) = main.find('=') else {
        return Err(SessionError::syntax("gegen requires `newvar = fcn()`"));
    };
    let rhs = main[eq + 1..].trim();
    let Some(open) = rhs.find('(') else {
        return Err(SessionError::syntax("gegen requires fcn(arguments)"));
    };
    let func = rhs[..open].trim().to_ascii_lowercase();
    if EGEN_FALLBACK.contains(&func.as_str()) {
        crate::commands::vars_egen::exec_vars_command(session, "egen", rest)?;
        session.r_returns_mut().clear();
        return Ok(());
    }
    let opts = parse_options(opts_raw)?;
    let mut prefix = session.set_by_group_context(None);
    let result = gegen_native(session, &mut prefix, main, &opts);
    session.set_by_group_context(prefix);
    result
}

/// `prefix` has the groups of a `by:` prefix. Black-box Stata 19.5: only the argument counts its rows
/// (`_n`, `_N`, `x[_n-1]`) within them; `if`, the weights, and the argument with `by()` do not.
fn gegen_native(
    session: &mut StataSession,
    prefix: &mut Option<ByGroupContext>,
    main: &str,
    opts: &[ParsedOption],
) -> Result<(), SessionError> {
    let prefix_by = prefix.as_ref().map(|groups| groups.by_vars().to_vec());
    let eq = main.find('=').expect("checked by caller");
    let (storage, newvar) = parse_typed_newvar(&main[..eq])?;
    let (rhs, weight) = extract_weight_clause(main[eq + 1..].trim())?;
    let (call, if_expr, in_range) = extract_if_in(&rhs)?;
    let call = call.trim();
    let open = call.find('(').expect("checked by caller");
    if !call.ends_with(')') {
        return Err(SessionError::syntax("gegen requires fcn(arguments)"));
    }
    let func = call[..open].trim().to_ascii_lowercase();
    let args = call[open + 1..call.len() - 1].trim().to_string();

    let mut by_raw: Option<String> = None;
    let mut missing = false;
    let mut replace = false;
    let mut p_opt: Option<f64> = None;
    let mut n_opt: Option<i64> = None;
    let mut counts: Option<String> = None;
    for opt in opts {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "by" if opt.arg.is_some() => by_raw = Some(opt_text(opt)),
            "missing" => missing = true,
            "replace" => replace = true,
            "p" | "n" if opt.arg.is_some() => {
                let text = opt_text(opt);
                let value: f64 = text
                    .parse()
                    .map_err(|_| SessionError::syntax(format!("{text} invalid number")))?;
                if name == "p" {
                    p_opt = Some(value);
                } else {
                    n_opt = Some(value as i64);
                }
            }
            "counts" if opt.arg.is_some() => counts = Some(opt_text(opt)),
            "fill" => return Err(unsupported("gegen fill()")),
            _ if is_noop_option(opt) => {}
            _ => return Err(bad_option(opt)),
        }
    }
    let gfn = match func.as_str() {
        "tag" => GegenFn::Tag,
        "group" => GegenFn::Group,
        "total" | "sum" => GegenFn::Stat(GStat::Sum),
        "skew" | "skewness" => GegenFn::Stat(GStat::Skewness),
        "kurt" | "kurtosis" => GegenFn::Stat(GStat::Kurtosis),
        "pctile" => {
            let p = p_opt.unwrap_or(50.0);
            if !(p > 0.0 && p < 100.0) {
                return Err(SessionError::runtime(110, "p() must be in (0, 100)"));
            }
            GegenFn::Stat(GStat::Pct(p))
        }
        "select" => {
            let k = n_opt
                .filter(|&k| k != 0)
                .ok_or_else(|| SessionError::runtime(110, "select() requires option n(#)"))?;
            GegenFn::Stat(GStat::Select(k))
        }
        "mean" | "median" | "nansum" | "count" | "nmissing" | "nunique" | "sd" | "variance"
        | "cv" | "semean" | "sebinomial" | "sepoisson" | "min" | "max" | "range" | "first"
        | "last" | "firstnm" | "lastnm" | "iqr" | "percent" | "geomean" | "gini" => {
            GegenFn::Stat(GStat::parse(&func).expect("listed statistic"))
        }
        _ => {
            return Err(SessionError::runtime(
                133,
                format!("unknown egen function {func}()"),
            ));
        }
    };
    if prefix_by.is_some() && by_raw.is_some() {
        return Err(SessionError::runtime(
            190,
            "by() may not be combined with by:",
        ));
    }
    if matches!(gfn, GegenFn::Tag | GegenFn::Group) && by_raw.is_some() {
        return Err(SessionError::runtime(
            190,
            format!("{func}() may not be combined with by()"),
        ));
    }
    let ds = session.dataset();
    let by_vars = match (&prefix_by, &by_raw) {
        (Some(vars), _) => vars.clone(),
        (None, Some(raw)) => resolve_varlist(ds, raw, false)?,
        (None, None) => Vec::new(),
    };
    if ds.variable(&newvar).is_some() && !replace {
        return Err(SessionError::runtime(
            110,
            format!("variable {newvar} already defined"),
        ));
    }
    if let Some(name) = &counts {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
        if ds.variable(name).is_some() && !replace {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = match &weight {
        Some(spec) => Some((weights_of_rows(session, spec, &mut mask)?, spec.kind)),
        None => None,
    };
    let weights = weights
        .as_ref()
        .map(|(weights, kind)| (&weights[..], *kind));
    let threads = session.processors();
    let n_obs = session.dataset().n_obs();

    let (column, groups) = match gfn {
        GegenFn::Tag | GegenFn::Group => {
            let ds = session.dataset();
            let mut vars = by_vars.clone();
            vars.extend(resolve_varlist(ds, &args, false)?);
            let groups = if missing {
                groups_of_sample(ds, &vars, &mask, threads)
            } else {
                let mut rows = rows_of(&mask);
                drop_missing_rows(ds, &vars, &mut rows);
                sorted_groups(ds, &vars, &rows, threads)
            };
            let storage = storage.unwrap_or(StataStorageType::Float);
            let column = if matches!(gfn, GegenFn::Tag) {
                let mut values = vec![StataNum::Finite(0.0); n_obs];
                for group in &groups {
                    values[group[0]] = StataNum::Finite(1.0);
                }
                num_column(storage, &values)
            } else {
                column_of_groups(storage, n_obs, &groups, |i| {
                    StataNum::from_f64((i + 1) as f64)
                })
            };
            (column, groups)
        }
        GegenFn::Stat(stat) => {
            if let Some(spec) = &weight
                && !stat.weight_allowed(spec.kind)
            {
                return Err(SessionError::runtime(
                    135,
                    format!("{} not allowed with {func}()", spec.kind.stata_name()),
                ));
            }
            let outside = session.set_by_group_context(prefix.take());
            let source = gegen_source(session, &args);
            *prefix = session.set_by_group_context(outside);
            let source = source?;
            let ds = session.dataset();
            let (cells, source_type, is_expr) = match &source {
                GegenSource::Variable(place) => {
                    let var = &ds.variables()[*place];
                    (Cells::Column(var.data()), var.storage_type(), false)
                }
                GegenSource::Numbers(numbers) => {
                    (Cells::Numbers(numbers), StataStorageType::Float, true)
                }
            };
            let groups = groups_of_sample(ds, &by_vars, &mask, threads);
            let results = GroupStat::new(stat, cells, weights, &mask).of_groups(&groups, threads);
            let default_type = {
                use StataStorageType as T;
                if stat.is_sum() {
                    T::Double
                } else if stat.is_counting() {
                    if weights.is_some() {
                        T::Double
                    } else {
                        T::Long
                    }
                } else if stat.is_rowpick() {
                    source_type
                } else if stat == GStat::Range {
                    match source_type {
                        T::Byte => T::Int,
                        T::Int => T::Long,
                        _ => T::Double,
                    }
                } else if is_expr || source_type == T::Double {
                    T::Double
                } else {
                    T::Float
                }
            };
            let storage = storage.unwrap_or(default_type);
            (
                column_of_groups(storage, n_obs, &groups, |i| results[i]),
                groups,
            )
        }
    };
    let var = StataVariable::new(newvar, column);
    let counts_var = counts.map(|name| {
        let sizes = column_of_groups(StataStorageType::Long, n_obs, &groups, |i| {
            StataNum::from_f64(groups.group_len(i) as f64)
        });
        StataVariable::new(name, sizes)
    });
    let ds = session.dataset_mut();
    put_variable(ds, var)?;
    if let Some(var) = counts_var {
        put_variable(ds, var)?;
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(groups.total_rows() as f64));
    post_group_shape(session, &groups);
    Ok(())
}

/// The argument of `gegen`.
enum GegenSource {
    /// The place of a numeric variable.
    Variable(usize),
    /// The numbers of an expression, rounded as a temporary `float` holds them.
    Numbers(Vec<StataNum>),
}

fn gegen_source(session: &StataSession, args: &str) -> Result<GegenSource, SessionError> {
    let ds = session.dataset();
    let simple = !args.is_empty()
        && args
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '*' || c == '?' || c == '~');
    if simple && let Ok(names) = resolve_varlist(ds, args, false) {
        if names.len() != 1 {
            return Err(SessionError::syntax(format!(
                "{args}: too many variables specified"
            )));
        }
        let var = ds.variable(&names[0]).expect("resolved");
        if var.storage_type().is_string() {
            return Err(SessionError::runtime(
                7,
                format!("{} is a string variable", var.name),
            ));
        }
        let place = ds.variable_index(&names[0]).expect("resolved");
        return Ok(GegenSource::Variable(place));
    }
    let ast = parse_expr(args)?;
    let numbers = RowNumbers::new(session, &ast, None);
    let mut values = Vec::with_capacity(ds.n_obs());
    for row in 0..ds.n_obs() {
        values.push(match numbers.at(row)?.to_float() {
            crate::dataset::TypedNum::Finite(x) => StataNum::from_f64(f64::from(x)),
            crate::dataset::TypedNum::Missing(tag) => StataNum::Missing(tag),
        });
    }
    Ok(GegenSource::Numbers(values))
}

// =============================================================================================
// greshape
// =============================================================================================

fn exec_greshape(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (sub, tail) = split_first_word(rest);
    match sub.to_ascii_lowercase().as_str() {
        "long" => greshape_long(session, tail),
        "wide" => greshape_wide(session, tail),
        "spread" | "gather" => Err(unsupported(&format!("greshape {sub}"))),
        _ => Err(SessionError::syntax(format!(
            "greshape: unknown subcommand {sub}"
        ))),
    }
}

struct ReshapeOpts {
    i_raw: Option<String>,
    j_name: Option<String>,
    string: bool,
    xi_drop: bool,
    labelformat: Option<String>,
    nochecks: bool,
    unsorted: bool,
}

fn parse_reshape_opts(opts_raw: &str, wide: bool) -> Result<ReshapeOpts, SessionError> {
    let mut out = ReshapeOpts {
        i_raw: None,
        j_name: None,
        string: false,
        xi_drop: false,
        labelformat: None,
        nochecks: false,
        unsorted: false,
    };
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "i" | "by" if opt.arg.is_some() => out.i_raw = Some(opt_text(&opt)),
            "j" | "keys" if opt.arg.is_some() => out.j_name = Some(opt_text(&opt)),
            "string" => out.string = true,
            "nochecks" => out.nochecks = true,
            "unsorted" => out.unsorted = true,
            "match" => {
                if opt_text(&opt) != "num" {
                    return Err(unsupported("greshape match() other than num"));
                }
            }
            "dropmiss" => return Err(unsupported("greshape long dropmiss")),
            "xi" if wide => match opt_text(&opt).as_str() {
                "drop" => out.xi_drop = true,
                "keep" => {}
                other => {
                    return Err(SessionError::syntax(format!("xi({other}) not allowed")));
                }
            },
            "labelformat" if wide && opt.arg.is_some() => {
                out.labelformat = Some(opt_text(&opt));
            }
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    Ok(out)
}

/// Keep only the `ReS_Xij_n` / `ReS_Xij_long#` / `ReS_Xij_wide#` reshape characteristics.
fn strip_reshape_chars(ds: &mut StataDataset) {
    let keep = |name: &str| {
        name == "ReS_Xij_n"
            || name
                .strip_prefix("ReS_Xij_long")
                .or_else(|| name.strip_prefix("ReS_Xij_wide"))
                .is_some_and(|k| !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()))
    };
    ds.characteristics_mut().retain(|(target, name), _| {
        !(target == CHAR_TARGET_DTA
            && (name.starts_with("__XijVarLab") || (name.starts_with("ReS_") && !keep(name))))
    });
}

fn greshape_long(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let opts = parse_reshape_opts(opts_raw, false)?;
    let i_raw = opts
        .i_raw
        .ok_or_else(|| SessionError::syntax("option i() required"))?;
    let i_vars = resolve_varlist(session.dataset(), &i_raw, false)?;
    let j_name = opts.j_name.unwrap_or_else(|| "_j".to_string());
    if session.dataset().variable(&j_name).is_some() {
        return Err(SessionError::syntax(format!(
            "variable {j_name} already exists"
        )));
    }
    let before = session.dataset().clone();
    let sorted_by_i = before.sort_keys().len() >= i_vars.len()
        && before.sort_keys()[..i_vars.len()] == i_vars[..];
    let command = format!(
        "long {}, i({}) j({j_name}){}",
        main.trim(),
        i_vars.join(" "),
        if opts.string { " string" } else { "" }
    );
    if let Err(err) = crate::commands::wrangle::exec_wrangle_command(session, "reshape", &command) {
        session.set_dataset(before);
        return Err(err);
    }
    let threads = session.processors();
    let ds = session.dataset_mut();
    if let Some(j) = ds.variable(&j_name)
        && !j.storage_type().is_string()
    {
        let n = ds.n_obs();
        let values: Vec<StataNum> = (0..n).map(|row| num_at(j.data(), row)).collect();
        ds.replace_variable_data(&j_name, num_column(StataStorageType::Long, &values))?;
        ds.set_variable_format(&j_name, "%12.0g")?;
    }
    strip_reshape_chars(ds);
    if opts.unsorted && opts.nochecks {
        // Without the uniqueness check nothing groups the data: `i` blocks keep input order.
        let before_cols = resolve_columns(&before, &i_vars);
        let mut first_seen: HashMap<Vec<CellKey>, usize> = HashMap::new();
        for row in 0..before.n_obs() {
            let key: Vec<CellKey> = before_cols.iter().map(|c| cell_key(c, row)).collect();
            first_seen.entry(key).or_insert(row);
        }
        let cols = resolve_columns(ds, &i_vars);
        let rank: Vec<usize> = (0..ds.n_obs())
            .map(|row| {
                let key: Vec<CellKey> = cols.iter().map(|c| cell_key(c, row)).collect();
                first_seen.get(&key).copied().unwrap_or(usize::MAX)
            })
            .collect();
        let mut perm: Vec<usize> = (0..ds.n_obs()).collect();
        perm.sort_by_key(|&row| rank[row]);
        ds.permute_rows_unchecked_with_threads(&perm, threads);
    }
    ds.set_sort_keys(if sorted_by_i { i_vars } else { Vec::new() });
    session.r_returns_mut().clear();
    Ok(())
}

fn greshape_wide(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let opts = parse_reshape_opts(opts_raw, true)?;
    let i_raw = opts
        .i_raw
        .ok_or_else(|| SessionError::syntax("option i() required"))?;
    let j_name = opts
        .j_name
        .ok_or_else(|| SessionError::syntax("option j() required"))?;
    let before = session.dataset().clone();
    let i_vars = resolve_varlist(&before, &i_raw, false)?;
    let j_var = before
        .variable(&j_name)
        .ok_or_else(|| SessionError::runtime(111, format!("variable {j_name} not found")))?;
    let stubs: Vec<String> = main.split_whitespace().map(str::to_string).collect();
    // Distinct `j` values in sort order, rendered as they appear in the wide names.
    let all_rows: Vec<usize> = (0..before.n_obs()).collect();
    let j_texts: Vec<String> = sorted_groups(
        &before,
        std::slice::from_ref(&j_name),
        &all_rows,
        session.processors(),
    )
    .iter()
    .map(|g| match j_var.data().get(g[0]) {
        Some(StataValue::Numeric(n)) => missing_text(n),
        Some(other) => {
            crate::byte_text::bytes_to_text(other.as_bytes_if_string().unwrap_or_default())
                .into_owned()
        }
        None => String::new(),
    })
    .collect();
    let j_label = source_label(j_var);
    let stub_labels: Vec<String> = stubs
        .iter()
        .map(|stub| {
            let long_name = stub.replace('@', "");
            before
                .variable(&long_name)
                .map_or_else(|| long_name.clone(), source_label)
        })
        .collect();
    if opts.xi_drop {
        let mut keep: HashSet<String> = i_vars.iter().cloned().collect();
        keep.insert(j_name.clone());
        for stub in &stubs {
            keep.insert(stub.replace('@', ""));
        }
        let others: Vec<String> = before
            .variables()
            .iter()
            .map(|v| v.name.clone())
            .filter(|name| !keep.contains(name))
            .collect();
        let ds = session.dataset_mut();
        ds.remove_variables(&others)?;
    }
    let command = format!(
        "wide {}, i({}) j({j_name}){}",
        main.trim(),
        i_vars.join(" "),
        if opts.string { " string" } else { "" }
    );
    if let Err(err) = crate::commands::wrangle::exec_wrangle_command(session, "reshape", &command) {
        session.set_dataset(before);
        return Err(err);
    }
    let labelformat = opts
        .labelformat
        .unwrap_or_else(|| "#keyvalue# #stublabel#".to_string());
    let ds = session.dataset_mut();
    let mut wide_names: Vec<String> = Vec::new();
    for (stub, stub_label) in stubs.iter().zip(&stub_labels) {
        let long_name = stub.replace('@', "");
        for j in &j_texts {
            let wide = if stub.contains('@') {
                stub.replace('@', j)
            } else {
                format!("{stub}{j}")
            };
            if ds.variable(&wide).is_none() {
                continue;
            }
            let label = labelformat
                .replace("#keyvalue#", j)
                .replace("#stublabel#", stub_label)
                .replace("#stubname#", &long_name)
                .replace("#keylabel#", &j_label);
            ds.set_variable_label(&wide, Some(truncate_label(label)))?;
            wide_names.push(wide);
        }
    }
    let wide_set: HashSet<&str> = wide_names.iter().map(String::as_str).collect();
    let i_set: HashSet<&str> = i_vars.iter().map(String::as_str).collect();
    let others: Vec<String> = ds
        .variables()
        .iter()
        .map(|v| v.name.clone())
        .filter(|name| !wide_set.contains(name.as_str()) && !i_set.contains(name.as_str()))
        .collect();
    if opts.xi_drop {
        ds.remove_variables(&others)?;
    }
    let mut order = i_vars.clone();
    order.extend(wide_names.iter().cloned());
    if !opts.xi_drop {
        order.extend(others);
    }
    ds.reorder_variables(&order)?;
    strip_reshape_chars(ds);
    ds.set_sort_keys(Vec::new());
    session.r_returns_mut().clear();
    Ok(())
}

// =============================================================================================
// gduplicates
// =============================================================================================

fn exec_gduplicates(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (sub, _) = split_first_word(rest);
    let sub = sub.to_ascii_lowercase();
    let (_, opts_raw) = split_options(rest);
    let opts = parse_options(opts_raw)?;
    let mut generate: Option<String> = None;
    let mut forwarded: Vec<String> = Vec::new();
    for opt in &opts {
        let name = opt.name.to_ascii_lowercase();
        if opt_is(&name, "generate", 1) && opt.arg.is_some() {
            generate = Some(opt_text(opt));
        }
        if is_noop_option(opt) {
            continue;
        }
        forwarded.push(match &opt.arg {
            Some(arg) => format!("{}({arg})", opt.name),
            None => opt.name.clone(),
        });
    }
    session.r_returns_mut().clear();
    let (main, _) = split_options(rest);
    let command = if forwarded.is_empty() {
        main.to_string()
    } else {
        format!("{main}, {}", forwarded.join(" "))
    };
    crate::commands::vars_egen::exec_vars_command(session, "duplicates", &command)?;
    let unique = session.r_returns_mut().scalars.get("unique_value").cloned();
    let r = session.r_returns_mut();
    r.clear();
    if sub == "report"
        && let Some(value) = unique
    {
        r.set_scalar("unique_value", value);
    }
    if sub == "tag"
        && let Some(name) = generate
    {
        let name = name
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_string();
        if session.dataset().variable(&name).is_some() {
            session.dataset_mut().set_variable_format(&name, "%9.0g")?;
        }
    }
    Ok(())
}

// =============================================================================================
// glevelsof
// =============================================================================================

fn quote_compound(text: &str) -> String {
    format!("`\"{text}\"'")
}

fn level_text(col: &ColumnData, row: usize, clean: bool) -> String {
    match col.get(row) {
        Some(StataValue::Numeric(n)) => missing_text(n),
        Some(other) => {
            let text =
                crate::byte_text::bytes_to_text(other.as_bytes_if_string().unwrap_or_default())
                    .into_owned();
            if clean { text } else { quote_compound(&text) }
        }
        None => String::new(),
    }
}

fn exec_glevelsof(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut local: Option<String> = None;
    let mut sep = " ".to_string();
    let mut colsep = " | ".to_string();
    let mut clean = false;
    let mut missing = false;
    let mut nolocalvar = false;
    let mut silent = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "local" if opt.arg.is_some() => local = Some(opt_text(&opt)),
            "clean" => clean = true,
            "missing" => missing = true,
            "nolocalvar" => nolocalvar = true,
            "silent" => silent = true,
            "unsorted" => {}
            "gen" | "generate" => return Err(unsupported("glevelsof gen()")),
            "numfmt" => return Err(unsupported("glevelsof numfmt()")),
            _ if (name == "s" || opt_is(&name, "separate", 3)) && opt.arg.is_some() => {
                sep = opt.arg.clone().unwrap_or_default().trim().to_string();
            }
            _ if opt_is(&name, "colseparate", 4) && opt.arg.is_some() => {
                colsep = opt.arg.clone().unwrap_or_default().trim().to_string();
            }
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), &varlist, false)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let mut rows = rows_of(&mask);
    if !missing {
        drop_missing_rows(ds, &vars, &mut rows);
    }
    session.r_returns_mut().clear();
    if rows.is_empty() {
        return Ok(());
    }
    let ds = session.dataset();
    let groups = sorted_groups(ds, &vars, &rows, session.processors());
    let cols = resolve_columns(ds, &vars);
    let single_numeric = vars.len() == 1 && !cols[0].storage_type().is_string();
    let levels: Vec<String> = groups
        .iter()
        .map(|g| {
            if vars.len() == 1 {
                level_text(cols[0], g[0], clean)
            } else {
                let inner: Vec<String> = cols
                    .iter()
                    .map(|col| level_text(col, g[0], clean))
                    .collect();
                quote_compound(&inner.join(&colsep))
            }
        })
        .collect();
    let mut joined = levels.join(&sep);
    if single_numeric {
        joined = joined.replace(" 0.", " .").replace("-0.", "-.");
    }
    if !silent && local.is_none() {
        session.write_output_line(&joined);
    }
    if let Some(name) = &local {
        session.set_local_macro(name.clone(), joined.clone());
    }
    let r = session.r_returns_mut();
    r.set_scalar("N", StataScalar::from_f64(rows.len() as f64));
    if !nolocalvar {
        r.set_macro("levels", joined);
        r.set_macro("sep", sep);
        r.set_macro("colsep", colsep);
    }
    post_group_shape(session, &groups);
    Ok(())
}

// =============================================================================================
// gunique / gdistinct / gisid
// =============================================================================================

fn exec_gunique(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut by_raw: Option<String> = None;
    let mut generate: Option<String> = None;
    let mut missing = false;
    let mut replace = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "by" if opt.arg.is_some() => by_raw = Some(opt_text(&opt)),
            _ if opt_is(&name, "generate", 3) && opt.arg.is_some() => {
                generate = Some(opt_text(&opt));
            }
            "missing" => missing = true,
            "replace" => replace = true,
            "detail" | "d" => {}
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let ds = session.dataset();
    let vars = resolve_varlist(ds, &varlist, false)?;
    let by_vars = match &by_raw {
        Some(raw) => resolve_varlist(ds, raw, false)?,
        None => Vec::new(),
    };
    if let Some(name) = &generate {
        if !is_valid_stata_varname(name) {
            return Err(SessionError::syntax(format!("{name} invalid name")));
        }
        if ds.variable(name).is_some() && !replace {
            return Err(SessionError::runtime(
                110,
                format!("variable {name} already defined"),
            ));
        }
    }
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let mut rows = rows_of(&mask);
    if !missing {
        drop_missing_rows(ds, &vars, &mut rows);
    }
    let groups = sorted_groups(ds, &vars, &rows, session.processors());
    session.write_output_line(&format!(
        "N = {}; {} unique values",
        rows.len(),
        groups.len()
    ));
    let generated = match (&generate, by_vars.is_empty()) {
        (Some(name), false) => {
            let ds = session.dataset();
            let cols = resolve_columns(ds, &vars);
            let mut values = vec![MISSING; ds.n_obs()];
            for by_group in &sorted_groups(ds, &by_vars, &rows, session.processors()) {
                let distinct: HashSet<Vec<CellKey>> = by_group
                    .iter()
                    .map(|&row| cols.iter().map(|col| cell_key(col, row)).collect())
                    .collect();
                for &row in by_group {
                    values[row] = StataNum::from_f64(distinct.len() as f64);
                }
            }
            Some(StataVariable::new(
                name.clone(),
                num_column(StataStorageType::Long, &values),
            ))
        }
        _ => None,
    };
    if let Some(var) = generated {
        put_variable(session.dataset_mut(), var)?;
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(rows.len() as f64));
    r.set_scalar("unique", StataScalar::from_f64(groups.len() as f64));
    post_group_shape(session, &groups);
    Ok(())
}

fn exec_gdistinct(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut missing = false;
    let mut joint = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "missing" => missing = true,
            "joint" => joint = true,
            "minimum" | "min" | "maximum" | "max" | "abbrev" | "a" => {}
            _ if opt_is(&name, "abbrev", 1) => {}
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), &varlist, true)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let sample = rows_of(&mask);
    let sets: Vec<(String, Vec<String>)> = if joint {
        vec![("r1".to_string(), vars.clone())]
    } else {
        vars.iter().map(|v| (v.clone(), vec![v.clone()])).collect()
    };
    let mut cells = Vec::with_capacity(sets.len() * 2);
    let mut last: Option<(usize, RowGroups)> = None;
    for (_, names) in &sets {
        let mut rows = sample.clone();
        if !missing {
            drop_missing_rows(ds, names, &mut rows);
        }
        let groups = sorted_groups(ds, names, &rows, session.processors());
        cells.push(MatrixCell::Finite(rows.len() as f64));
        cells.push(MatrixCell::Finite(groups.len() as f64));
        last = Some((rows.len(), groups));
    }
    let matrix = StataMatrix::new(
        sets.len(),
        2,
        sets.iter()
            .map(|(name, _)| (String::new(), name.clone()))
            .collect(),
        vec![
            (String::new(), "N".to_string()),
            (String::new(), "Distinct".to_string()),
        ],
        cells,
    );
    let (n, groups) = last.unwrap_or_else(|| (0, RowGroups::empty()));
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(n as f64));
    r.set_scalar("ndistinct", StataScalar::from_f64(groups.len() as f64));
    r.set_matrix("distinct", matrix);
    post_group_shape(session, &groups);
    Ok(())
}

fn exec_gisid(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut missok = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "missok" => missok = true,
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (varlist, if_expr, in_range) = extract_if_in(main)?;
    let vars = resolve_varlist(session.dataset(), &varlist, false)?;
    let mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let ds = session.dataset();
    let rows = rows_of(&mask);
    let cols = resolve_columns(ds, &vars);
    let has_missing = rows
        .iter()
        .any(|&row| cols.iter().any(|col| cell_missing(col, row)));
    if has_missing && !missok {
        session.r_returns_mut().clear();
        return Err(SessionError::runtime(
            459,
            format!(
                "variable{} {} should never be missing",
                if vars.len() > 1 { "s" } else { "" },
                vars.join(" ")
            ),
        ));
    }
    let groups = sorted_groups(ds, &vars, &rows, session.processors());
    if groups.iter().any(|g| g.len() > 1) {
        session.r_returns_mut().clear();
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
    let types: Vec<StataStorageType> = cols.iter().map(|c| c.storage_type()).collect();
    let kstr = types.iter().filter(|t| t.is_string()).count();
    let kstrl = types
        .iter()
        .filter(|t| matches!(t, StataStorageType::StrL))
        .count();
    let kint = types.iter().filter(|t| t.is_integer()).count();
    let knum = types.iter().filter(|t| t.is_numeric()).count();
    let numeric: Vec<&str> = vars
        .iter()
        .zip(&types)
        .filter(|(_, t)| t.is_numeric())
        .map(|(v, _)| v.as_str())
        .collect();
    let strings: Vec<&str> = vars
        .iter()
        .zip(&types)
        .filter(|(_, t)| t.is_string())
        .map(|(v, _)| v.as_str())
        .collect();
    // Black-box gtools: when the sample rows are already in key order the check is done without
    // grouping and `r(N)`/`r(J)`/`r(minJ)`/`r(maxJ)` stay missing; otherwise they describe the
    // (all-singleton) grouping.
    let in_order = rows.windows(2).all(|pair| {
        cols.iter()
            .map(|col| col.cmp_rows(pair[0], pair[1]))
            .find(|o| o.is_ne())
            .unwrap_or(Ordering::Equal)
            == Ordering::Less
    });
    let shape = (!in_order).then_some(rows.len() as f64);
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("kstrL", StataScalar::from_f64(kstrl as f64));
    r.set_scalar("kstr", StataScalar::from_f64(kstr as f64));
    r.set_scalar("kint", StataScalar::from_f64(kint as f64));
    r.set_scalar("knum", StataScalar::from_f64(knum as f64));
    r.set_scalar("kvar", StataScalar::from_f64(vars.len() as f64));
    r.set_scalar("maxJ", scalar(shape.map(|_| 1.0)));
    r.set_scalar("minJ", scalar(shape.map(|_| 1.0)));
    r.set_scalar("J", scalar(shape));
    r.set_scalar("N", scalar(shape));
    r.set_macro("byvars", vars.join(" "));
    if !numeric.is_empty() {
        r.set_macro("bynum", numeric.join(" "));
    }
    if !strings.is_empty() {
        r.set_macro("bystr", strings.join(" "));
    }
    r.set_matrix(
        "invert",
        StataMatrix::new(
            1,
            vars.len(),
            vec![(String::new(), "r1".to_string())],
            (1..=vars.len())
                .map(|k| (String::new(), format!("c{k}")))
                .collect(),
            vec![MatrixCell::Finite(0.0); vars.len()],
        ),
    );
    Ok(())
}

// =============================================================================================
// gstats sum / tab / winsor
// =============================================================================================

fn exec_gstats(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (sub, tail) = split_first_word(rest);
    match sub.to_ascii_lowercase().as_str() {
        "sum" | "summarize" | "su" => gstats_sum(session, tail),
        "tab" | "tabstat" => gstats_tab(session, tail),
        "winsor" => gstats_winsor(session, tail),
        other => Err(unsupported(&format!("gstats {other}"))),
    }
}

struct SumStats {
    n: f64,
    sum_w: f64,
    sum: f64,
    mean: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    var: Option<f64>,
    skewness: Option<f64>,
    kurtosis: Option<f64>,
    pctiles: Vec<(u32, Option<f64>)>,
    smallest: Vec<Option<f64>>,
    largest: Vec<Option<f64>>,
}

const SUM_PCTILES: [u32; 9] = [1, 5, 10, 25, 50, 75, 90, 95, 99];

fn cumulative_pick(sorted: &[(f64, f64)], k: f64) -> Option<f64> {
    let mut cum = 0.0;
    for &(x, w) in sorted {
        cum += w;
        if cum >= k {
            return Some(x);
        }
    }
    None
}

fn sum_stats(pairs: &[(f64, f64)], kind: Option<WeightKind>) -> SumStats {
    let count = pairs.len() as f64;
    let sum_w: f64 = pairs.iter().map(|p| p.1).sum();
    let wx: f64 = pairs.iter().map(|p| p.0 * p.1).sum();
    let n = match kind {
        Some(WeightKind::Frequency | WeightKind::Importance) => sum_w,
        _ => count,
    };
    let mean = (!pairs.is_empty() && sum_w > 0.0).then(|| wx / sum_w);
    let sum = match kind {
        Some(WeightKind::Analytic) => mean.map_or(0.0, |m| m * count),
        _ => wx,
    };
    let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
    if let Some(mu) = mean {
        for &(x, w) in pairs {
            let d = x - mu;
            m2 += w * d * d;
            m3 += w * d * d * d;
            m4 += w * d * d * d * d;
        }
    }
    let var = match kind {
        Some(WeightKind::Analytic) => (count > 1.0).then(|| m2 / sum_w * count / (count - 1.0)),
        _ => (n > 1.0).then(|| m2 / (n - 1.0)),
    };
    let (skewness, kurtosis) = if !pairs.is_empty() && sum_w > 0.0 && m2 > 0.0 {
        let c2 = m2 / sum_w;
        (
            Some((m3 / sum_w) / c2.powf(1.5)),
            Some((m4 / sum_w) / (c2 * c2)),
        )
    } else {
        (None, None)
    };
    let mut sorted = pairs.to_vec();
    sorted.sort_by(by_value);
    let pctiles = SUM_PCTILES
        .into_iter()
        .map(|p| (p, percentile(&sorted, f64::from(p), kind.is_some())))
        .collect();
    let smallest = (1..=4)
        .map(|k| cumulative_pick(&sorted, f64::from(k)))
        .collect();
    let mut descending = sorted.clone();
    descending.reverse();
    let largest = (1..=4)
        .map(|k| cumulative_pick(&descending, f64::from(k)))
        .collect();
    SumStats {
        n,
        sum_w,
        sum,
        mean,
        min: sorted.first().map(|p| p.0),
        max: sorted.last().map(|p| p.0),
        var,
        skewness,
        kurtosis,
        pctiles,
        smallest,
        largest,
    }
}

fn gstats_sum(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let mut by_raw: Option<String> = None;
    let mut nodetail = false;
    let mut meanonly = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "by" if opt.arg.is_some() => by_raw = Some(opt_text(&opt)),
            "nodetail" => nodetail = true,
            "meanonly" => meanonly = true,
            "tab" | "tabstat" => return Err(unsupported("gstats sum, tab")),
            "detail" | "d" | "noprint" => {}
            // `separator()` and `format` change only the table, which is not printed here.
            "separator" | "format" | "matasave" | "pooled" => {
                return Err(unsupported(&format!("gstats sum, {name}")));
            }
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (body, weight) = extract_weight_clause(main)?;
    if let Some(w) = &weight
        && matches!(w.kind, WeightKind::Probability)
    {
        return Err(SessionError::runtime(101, "pweights not allowed"));
    }
    let (varlist, if_expr, in_range) = extract_if_in(&body)?;
    if varlist.trim().is_empty() {
        return Err(SessionError::runtime(100, "varlist required"));
    }
    let ds = session.dataset();
    let vars = resolve_varlist(ds, &varlist, false)?;
    let by_vars = match &by_raw {
        Some(raw) => resolve_varlist(ds, raw, false)?,
        None => Vec::new(),
    };
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = apply_weights(session, weight.as_ref(), &mut mask)?;
    let kind = weight.as_ref().map(|w| w.kind);
    let ds = session.dataset();
    let rows = rows_of(&mask);
    let groups = sorted_groups(ds, &by_vars, &rows, session.processors());
    let mut last: Option<SumStats> = None;
    for name in &vars {
        let var = ds.variable(name).expect("resolved");
        if var.storage_type().is_string() {
            continue;
        }
        let col = var.data();
        let group_list: Vec<&[usize]> = if groups.is_empty() {
            vec![&[]]
        } else {
            groups.iter().collect()
        };
        for group in group_list {
            let pairs: Vec<(f64, f64)> = group
                .iter()
                .filter_map(|&row| num_at(col, row).finite().map(|x| (x, weights[row])))
                .collect();
            last = Some(sum_stats(&pairs, kind));
        }
    }
    let stats = last.unwrap_or_else(|| sum_stats(&[], kind));
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("N", StataScalar::from_f64(stats.n));
    r.set_scalar("sum_w", StataScalar::from_f64(stats.sum_w));
    r.set_scalar("sum", StataScalar::from_f64(stats.sum));
    r.set_scalar("mean", scalar(stats.mean));
    r.set_scalar("min", scalar(stats.min));
    r.set_scalar("max", scalar(stats.max));
    if !meanonly {
        r.set_scalar("Var", scalar(stats.var));
        r.set_scalar("sd", scalar(stats.var.map(f64::sqrt)));
        if !nodetail {
            for (p, v) in &stats.pctiles {
                r.set_scalar(format!("p{p}"), scalar(*v));
            }
            r.set_scalar("skewness", scalar(stats.skewness));
            r.set_scalar("kurtosis", scalar(stats.kurtosis));
            for (k, v) in stats.smallest.iter().enumerate() {
                r.set_scalar(format!("smallest{}", k + 1), scalar(*v));
            }
            for (k, v) in stats.largest.iter().enumerate() {
                r.set_scalar(format!("largest{}", k + 1), scalar(*v));
            }
        }
    }
    post_group_shape(session, &groups);
    Ok(())
}

fn gstats_tab(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let mut by_raw: Option<String> = None;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "by" if opt.arg.is_some() => by_raw = Some(opt_text(&opt)),
            "s" | "stat" | "stats" | "statistics" | "columns" | "format" | "noseparator"
            | "pretty" | "labelwidth" | "matasave" | "pooled" => {
                return Err(unsupported(&format!("gstats tab, {name}")));
            }
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (body, weight) = extract_weight_clause(main)?;
    let (varlist, if_expr, in_range) = extract_if_in(&body)?;
    let ds = session.dataset();
    resolve_varlist(ds, &varlist, false)?;
    let by_vars = match &by_raw {
        Some(raw) => resolve_varlist(ds, raw, false)?,
        None => Vec::new(),
    };
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    apply_weights(session, weight.as_ref(), &mut mask)?;
    let rows = rows_of(&mask);
    let groups = sorted_groups(session.dataset(), &by_vars, &rows, session.processors());
    // Under `quietly` all that the command leaves is the number and the size of the groups.
    if session.output_enabled() {
        return Err(unsupported("gstats tab: the table of statistics"));
    }
    session.r_returns_mut().clear();
    post_group_shape(session, &groups);
    Ok(())
}

/// `gstats winsor varlist [if] [in] [weight] [, cuts(# #) by() trim gen()|prefix()|suffix()
/// replace label]`.
///
/// Black-box `gtools` under Stata 19.5: a new target takes the source's storage type, while
/// `replace` onto an existing target keeps that target's type (a fractional cutoff written
/// into a `float` target is kept, into an integer target it is truncated, and a value out of
/// the target's range becomes missing); target observations outside the sample become missing.
/// A string target is `r(120)`. Winsorizing a variable in place (`replace` without `gen()`,
/// `prefix()` or `suffix()`) does not combine with `if`/`in`: the sources are relabelled as
/// targets would be, then the command fails with `r(198)` leaving their values alone.
fn gstats_winsor(session: &mut StataSession, tail: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(tail);
    let mut by_raw: Option<String> = None;
    let mut cuts = (1.0_f64, 99.0_f64);
    let mut suffix: Option<String> = None;
    let mut prefix: Option<String> = None;
    let mut generate: Option<Vec<String>> = None;
    let mut replace = false;
    let mut trim = false;
    let mut label = false;
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        match name.as_str() {
            "by" if opt.arg.is_some() => by_raw = Some(opt_text(&opt)),
            "cuts" if opt.arg.is_some() => {
                let parts: Vec<f64> = opt_text(&opt)
                    .split_whitespace()
                    .map(str::parse)
                    .collect::<Result<_, _>>()
                    .map_err(|_| SessionError::syntax("cuts() requires two numbers"))?;
                match parts.as_slice() {
                    [lo, hi] if *lo >= 0.0 && *hi <= 100.0 && lo <= hi => cuts = (*lo, *hi),
                    _ => return Err(SessionError::syntax("cuts() requires two numbers")),
                }
            }
            "suffix" if opt.arg.is_some() => suffix = Some(opt_text(&opt)),
            "prefix" if opt.arg.is_some() => prefix = Some(opt_text(&opt)),
            _ if opt_is(&name, "generate", 3) && opt.arg.is_some() => {
                generate = Some(
                    opt_text(&opt)
                        .split_whitespace()
                        .map(str::to_string)
                        .collect(),
                );
            }
            "replace" => replace = true,
            "trim" => trim = true,
            "label" => label = true,
            _ if is_noop_option(&opt) => {}
            _ => return Err(bad_option(&opt)),
        }
    }
    let (body, weight) = extract_weight_clause(main)?;
    let (varlist, if_expr, in_range) = extract_if_in(&body)?;
    let ds = session.dataset();
    let vars = resolve_varlist(ds, &varlist, false)?;
    let by_vars = match &by_raw {
        Some(raw) => resolve_varlist(ds, raw, false)?,
        None => Vec::new(),
    };
    let targets: Vec<String> = if let Some(names) = &generate {
        if names.len() != vars.len() {
            return Err(SessionError::runtime(
                198,
                "generate() must name one variable per source",
            ));
        }
        names.clone()
    } else if replace && suffix.is_none() && prefix.is_none() {
        vars.clone()
    } else {
        let suffix = suffix.unwrap_or_else(|| {
            if prefix.is_some() {
                String::new()
            } else if trim {
                "_tr".to_string()
            } else {
                "_w".to_string()
            }
        });
        let prefix = prefix.unwrap_or_default();
        vars.iter()
            .map(|v| format!("{prefix}{v}{suffix}"))
            .collect()
    };
    // The label of each target: the source's label (its name when unlabelled), with the cuts
    // under `label`.
    let label_text = |var: &StataVariable| -> String {
        let base_label = source_label(var);
        let text = if label {
            format!(
                "{base_label} - {} (p{}, p{})",
                if trim { "Trimmed" } else { "Winsor" },
                crate::session::format_macro_number(cuts.0),
                crate::session::format_macro_number(cuts.1)
            )
        } else {
            base_label
        };
        truncate_label(text)
    };
    for src in &vars {
        if ds
            .variable(src)
            .expect("resolved")
            .storage_type()
            .is_string()
        {
            return Err(SessionError::type_mismatch("type mismatch"));
        }
    }
    let qualified = if_expr.is_some() || in_range.is_some();
    if qualified && vars.iter().zip(&targets).any(|(src, target)| src == target) {
        // The reference labels the sources before it rejects the in-place sample.
        let relabels: Vec<(String, String)> = vars
            .iter()
            .zip(&targets)
            .filter(|(src, target)| src == target)
            .map(|(src, _)| (src.clone(), label_text(ds.variable(src).expect("resolved"))))
            .collect();
        let ds = session.dataset_mut();
        for (name, text) in relabels {
            ds.set_variable_label(&name, Some(text))?;
        }
        return Err(SessionError::syntax(
            "replace in place may not be combined with if or in",
        ));
    }
    // Storage type of each target: the source's for a new target or in place, an existing
    // target's own type when `replace` overwrites it.
    let mut storage = Vec::with_capacity(vars.len());
    for (src, target) in vars.iter().zip(&targets) {
        let mut kind = ds.variable(src).expect("resolved").storage_type();
        if target != src {
            if !is_valid_stata_varname(target) {
                return Err(SessionError::syntax(format!("{target} invalid name")));
            }
            if let Some(existing) = ds.variable(target) {
                if !replace {
                    return Err(SessionError::runtime(
                        110,
                        format!("variable {target} already defined"),
                    ));
                }
                if existing.storage_type().is_string() {
                    return Err(SessionError::runtime(
                        120,
                        format!("{target} is a string variable; cannot replace it"),
                    ));
                }
                kind = existing.storage_type();
            }
        }
        storage.push(kind);
    }
    let mut mask = eval_row_mask(session, if_expr.as_deref(), in_range.as_ref())?;
    let weights = apply_weights(session, weight.as_ref(), &mut mask)?;
    let weighted = weight.is_some();
    let ds = session.dataset();
    let rows = rows_of(&mask);
    let groups = sorted_groups(ds, &by_vars, &rows, session.processors());
    let mut new_vars = Vec::with_capacity(vars.len());
    for ((src, target), kind) in vars.iter().zip(&targets).zip(storage) {
        let var = ds.variable(src).expect("resolved");
        let col = var.data();
        let in_place = target == src;
        let mut values: Vec<StataNum> = if in_place {
            (0..ds.n_obs()).map(|row| num_at(col, row)).collect()
        } else {
            vec![MISSING; ds.n_obs()]
        };
        for group in &groups {
            let there = group.iter().filter_map(|&row| {
                let x = num_at(col, row).finite()?;
                Some((x, if weighted { weights[row] } else { 1.0 }))
            });
            let ordered = Ordered::of(there, weighted);
            let lo = ordered.percentile(cuts.0);
            // Without an upper cut nothing is too large.
            let hi = ordered.percentile(cuts.1).unwrap_or(f64::INFINITY);
            for &row in group {
                let cell = num_at(col, row);
                values[row] = match (cell, lo) {
                    (StataNum::Finite(x), Some(lo)) => {
                        if trim {
                            if x < lo || x > hi { MISSING } else { cell }
                        } else {
                            StataNum::from_f64(x.clamp(lo, hi))
                        }
                    }
                    // Weights that add up to zero have no percentiles.
                    (StataNum::Finite(_), None) => MISSING,
                    _ => cell,
                };
            }
        }
        new_vars.push(StataVariable::with_metadata(
            target.clone(),
            Some(label_text(var)),
            var.display_format.clone(),
            var.value_label_name.clone(),
            num_column(kind, &values),
        ));
    }
    let ds = session.dataset_mut();
    for var in new_vars {
        put_variable(ds, var)?;
    }
    let r = session.r_returns_mut();
    r.clear();
    r.set_scalar("cutlow", StataScalar::from_f64(cuts.0));
    r.set_scalar("cuthigh", StataScalar::from_f64(cuts.1));
    post_group_shape(session, &groups);
    Ok(())
}

// =============================================================================================
// fasterxtile
// =============================================================================================

fn exec_fasterxtile(session: &mut StataSession, rest: &str) -> Result<(), SessionError> {
    let (main, opts_raw) = split_options(rest);
    let mut forwarded: Vec<String> = Vec::new();
    for opt in parse_options(opts_raw)? {
        let name = opt.name.to_ascii_lowercase();
        if name == "by" {
            return Err(unsupported("fasterxtile by()"));
        }
        if is_noop_option(&opt) || name == "method" {
            continue;
        }
        forwarded.push(match &opt.arg {
            Some(arg) => format!("{}({arg})", opt.name),
            None => opt.name.clone(),
        });
    }
    let command = if forwarded.is_empty() {
        main.to_string()
    } else {
        format!("{main}, {}", forwarded.join(" "))
    };
    crate::commands::data_glue::exec_data_glue_command(session, "xtile", &command)?;
    // Unlike `xtile`, `fasterxtile` leaves the new variable unlabelled.
    let newvar = main
        .split('=')
        .next()
        .and_then(|lhs| lhs.split_whitespace().last())
        .unwrap_or_default()
        .to_string();
    if session.dataset().variable(&newvar).is_some() {
        session.dataset_mut().set_variable_label(&newvar, None)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_format_g_matches_printf() {
        assert_eq!(c_format_g(0.25, 16), "0.25");
        assert_eq!(c_format_g(1e-5, 16), "1e-05");
        assert_eq!(c_format_g(1e20, 16), "1e+20");
        assert_eq!(c_format_g(2.5e15, 16), "2500000000000000");
        assert_eq!(c_format_g(99.9, 16), "99.90000000000001");
        assert_eq!(c_format_g(-10.25, 16), "-10.25");
        assert_eq!(c_format_g(10.0, 16), "10");
    }

    #[test]
    fn pretty_names_follow_gtools() {
        assert_eq!(GStat::Pct(10.0).pretty(), "10th Pctile");
        assert_eq!(GStat::Pct(12.0).pretty(), "th Pctile");
        assert_eq!(GStat::Pct(2.5).pretty(), "2.5th Pctile");
        assert_eq!(GStat::Pct(1.0).pretty(), "1st Pctile");
        assert_eq!(GStat::Select(-3).pretty(), "3rd Largest");
        assert_eq!(GStat::RawSelect(1).pretty(), "1st Smallest (Unweighted)");
    }

    #[test]
    fn wildcard_captures() {
        let pat: Vec<char> = "x*".chars().collect();
        let name: Vec<char> = "x12".chars().collect();
        assert_eq!(wild_captures(&pat, &name), Some(vec!["12".to_string()]));
        let pat: Vec<char> = "?".chars().collect();
        assert_eq!(wild_captures(&pat, &['g']), Some(vec!["g".to_string()]));
        assert_eq!(wild_captures(&pat, &['g', 'h']), None);
    }
}
